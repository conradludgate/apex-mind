//! Incremental inference for the two causal blocks trained by transformer.py.
use super::RenderResult;

const SIZES: [usize; 10] = [
    2400 * 64,
    64 * 192,
    64 * 64,
    64 * 128,
    128 * 64,
    64 * 192,
    64 * 64,
    64 * 128,
    128 * 64,
    64 * 64,
];

#[derive(serde::Deserialize)]
pub(super) struct Transformer {
    weights: [Vec<f32>; 10],
    #[serde(default)]
    gate: Vec<f32>,
    check: Vec<u8>,
    logits: Vec<f32>,
    #[serde(default)]
    gains: Vec<f32>,
}

#[derive(Default)]
pub(super) struct Memory {
    // Store projected keys and values per block for this lap only.
    layers: [Vec<[f32; 128]>; 2],
}

fn project<const N: usize>(x: &[f32], w: &[f32]) -> [f32; N] {
    super::linear(x, w, &[0.; N])
}

fn norm(x: &[f32; 64]) -> [f32; 64] {
    let scale = (x.iter().map(|v| v * v).sum::<f32>() / 64. + 1e-5).sqrt();
    x.map(|v| v / scale)
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x {
        *v /= sum;
    }
}

fn attend(qkv: &[f32; 192], history: &mut Vec<[f32; 128]>, age_scale: f32) -> [f32; 64] {
    history.push(qkv[64..].try_into().unwrap());
    let mut context = [0.; 64];
    for (head, slope) in [0.02, 0.08, 0.25, 1.].into_iter().enumerate() {
        let start = head * 16;
        let mut scores: Vec<f32> = history
            .iter()
            .rev()
            .enumerate()
            .map(|(age, kv)| {
                let dot: f32 = (start..start + 16).map(|j| qkv[j] * kv[j]).sum();
                dot / 4. - slope * age as f32 * age_scale
            })
            .collect();
        softmax(&mut scores);
        for (weight, kv) in scores.iter().zip(history.iter().rev()) {
            for j in start..start + 16 {
                context[j] += weight * kv[64 + j];
            }
        }
    }
    context
}

impl Transformer {
    pub(super) fn forward(&self, memory: &mut Memory, input: &[f32]) -> [f32; 64] {
        self.timed_forward(memory, input, 1.)
    }

    pub(super) fn timed_forward(
        &self,
        memory: &mut Memory,
        input: &[f32],
        age_scale: f32,
    ) -> [f32; 64] {
        let mut x = project::<64>(input, &self.weights[0]);
        for (layer, history) in memory.layers.iter_mut().enumerate() {
            let i = 1 + layer * 4;
            let qkv = project(&norm(&x), &self.weights[i]);
            let context = attend(&qkv, history, age_scale);
            x = super::linear(&context, &self.weights[i + 1], &x);
            let hidden = project::<128>(&norm(&x), &self.weights[i + 2]).map(|v| v.max(0.));
            x = super::linear(&hidden, &self.weights[i + 3], &x);
        }
        project::<64>(&norm(&x), &self.weights[9])
    }

    fn step(&self, memory: &mut Memory, input: &[f32]) -> ([f32; 64], usize, f32) {
        let logits = self.forward(memory, input);
        let best = super::winner(&logits);
        let mut p = logits;
        softmax(&mut p);
        let gain = self.gate[0]
            + (0..64).map(|i| p[i] * self.gate[i + 1]).sum::<f32>()
            + self.gate[65 + best]
            + self.gate[129 + best] * p[best];
        (logits, best + 1, gain)
    }

    pub(super) fn adaptive(
        &self,
        memory: &mut Memory,
        input: &[f32],
        policy: &super::Policy,
    ) -> (usize, u8) {
        let (mut probs, id, _) = self.step(memory, input);
        softmax(&mut probs);
        (id, policy.percent(&probs))
    }

    pub(super) fn message(&self, memory: &mut Memory, input: &[f32], selective: bool) -> usize {
        let (_, id, gain) = self.step(memory, input);
        if selective && gain <= 0. { 0 } else { id }
    }

    pub(super) fn validate(&self, direct: bool) -> RenderResult<()> {
        self.validate_timing(direct, 1.)
    }

    pub(super) fn validate_timing(&self, direct: bool, age_scale: f32) -> RenderResult<()> {
        self.validate_planes(direct, age_scale, 1)
    }

    pub(super) fn validate_planes(
        &self,
        direct: bool,
        age_scale: f32,
        planes: usize,
    ) -> RenderResult<()> {
        let mut sizes = SIZES;
        sizes[0] *= planes;
        if self.weights.each_ref().map(Vec::len) != sizes
            || self.gate.len() != if direct { 0 } else { 193 }
            || self.check.len() != 5 * 2400 * planes
            || self.logits.len() != 5 * 64
            || self.gains.len() != if direct { 0 } else { 5 }
        {
            return Err("unexpected transformer shape".into());
        }
        let mut memory = Memory::default();
        for (i, screen) in self.check.chunks_exact(2400 * planes).enumerate() {
            let input: Vec<_> = screen.iter().map(|&v| v as f32 / 64.).collect();
            let logits = if direct {
                self.timed_forward(&mut memory, &input, age_scale)
            } else {
                let (logits, _, gain) = self.step(&mut memory, &input);
                if !gain.is_finite() || (gain - self.gains[i]).abs() > 0.001 {
                    return Err("transformer gate disagrees with trainer".into());
                }
                logits
            };
            if logits
                .iter()
                .zip(&self.logits[i * 64..])
                .any(|(a, b)| !a.is_finite() || (a - b).abs() > 0.001)
            {
                return Err("incremental transformer disagrees with trainer".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_includes_prior_values_in_this_lap_only() {
        let mut history = Vec::new();
        let mut qkv = [0.; 192];
        qkv[128..].fill(1.);
        assert_eq!(attend(&qkv, &mut history, 1.), [1.; 64]);
        qkv.fill(0.);
        let context = attend(&qkv, &mut history, 1.);
        assert!((context[0] - 1. / (1. + 0.02_f32.exp())).abs() < 1e-6);
        assert!(context[48] < context[0]);
        assert_eq!(attend(&qkv, &mut Vec::new(), 1.), [0.; 64]);
    }

    #[test]
    fn silence_is_optional_and_depends_on_predicted_gain() {
        let mut model = Transformer {
            weights: SIZES.map(|n| vec![0.; n]),
            gate: vec![0.; 193],
            check: vec![0; 5 * 2400],
            logits: vec![0.; 5 * 64],
            gains: vec![0.; 5],
        };
        model.validate(false).unwrap();
        assert!(model.validate(true).is_err());
        let mut memory = Memory::default();
        assert_eq!(model.message(&mut memory, &[0.; 2400], false), 1);
        assert_eq!(model.message(&mut memory, &[0.; 2400], true), 0);
        model.gate[65] = 1.;
        assert_eq!(model.message(&mut memory, &[0.; 2400], true), 1);
        assert_eq!(memory.layers[0].len(), 3);
        assert!(model.validate(false).is_err());
        model.gate.pop();
        assert!(model.validate(false).is_err());
        model.gate.clear();
        model.gains.clear();
        model.validate(true).unwrap();
        assert!(model.validate(false).is_err());
    }
}
