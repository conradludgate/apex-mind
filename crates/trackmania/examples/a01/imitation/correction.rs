//! A learned steering residual. Only rendered views and published plans
//! are inputs. The coach's corrected steering is an offline label.
use super::{Path, RenderResult, fs, linear};

pub(super) fn features(
    now: &[u8; 800],
    previous: &[u8; 800],
    signal: &[f32; 256],
    reactive: f32,
    reference: Option<(f32, f32, &[u8])>,
) -> Vec<f32> {
    let mut x = vec![0.; 653];
    for i in 0..800 {
        let j = i / 80 * 20 + i % 40 / 2;
        x[j] += now[i] as f32 / 256.;
        x[j + 200] += (now[i] as f32 - previous[i] as f32) / 256.;
        if let Some((_, _, view)) = reference {
            x[j + 400] += (now[i] as f32 - view[i] as f32) / 256.;
        }
    }
    x[600..650].copy_from_slice(&signal[4..54]);
    x[650] = reactive;
    if let Some((target, strength, _)) = reference {
        x[651] = target;
        x[652] = strength;
    }
    x
}

#[derive(serde::Deserialize)]
pub(super) struct Network {
    weights: [Vec<f32>; 5],
    memory: Option<[Vec<f32>; 4]>,
    #[serde(skip)]
    states: [[f32; 32]; 2],
    check: Vec<Vec<f32>>,
    expected: Vec<f32>,
}

impl Network {
    pub fn load(path: &Path, recurrent: bool) -> RenderResult<Self> {
        let mut net: Self = serde_json::from_slice(&fs::read(path)?)?;
        if recurrent != net.memory.is_some()
            || net.weights.each_ref().map(Vec::len) != [653 * 64, 64, 64 * 32, 32, 32]
            || net
                .memory
                .as_ref()
                .is_some_and(|m| m.each_ref().map(Vec::len) != [64 * 96, 32 * 96, 96, 32])
            || net.check.len() != 8
            || net.expected.len() != 8
        {
            return Err("unexpected correction network shape".into());
        }
        for (x, y) in std::mem::take(&mut net.check)
            .into_iter()
            .zip(std::mem::take(&mut net.expected))
        {
            if x.len() != 653 {
                return Err("unexpected correction input length".into());
            }
            let actual = net.predict(x);
            if !actual.is_finite() || (actual - y).abs() > 0.0001 {
                return Err("correction disagrees with trainer".into());
            }
        }
        net.states = [[0.; 32]; 2];
        Ok(net)
    }

    pub(super) fn adapt(&mut self, delta: [f32; 32]) -> RenderResult<()> {
        let weights = self.memory.as_mut().ok_or("missing correction GRU")?;
        if delta.iter().any(|x| !x.is_finite() || x.abs() > 1.) {
            return Err("invalid steering update".into());
        }
        for (w, d) in weights[3].iter_mut().zip(delta) {
            *w += d;
        }
        Ok(())
    }

    fn forward(&mut self, x: &[f32], view: usize) -> f32 {
        let [w, b, v, c, out] = &self.weights;
        let h = linear::<64>(x, w, b).map(|n| n.max(0.));
        let g = linear::<32>(&h, v, c).map(|n| n.max(0.));
        let base = linear::<1>(&g, out, &[0.])[0];
        match &self.memory {
            Some(weights) => {
                base + super::gru::project::<32, 96, 1>(weights, &h, &mut self.states[view])[0]
            }
            None => base,
        }
    }

    pub fn predict(&mut self, mut x: Vec<f32>) -> f32 {
        let actual = self.forward(&x, 0);
        for row in x[..600].as_chunks_mut::<20>().0 {
            row.reverse();
        }
        for row in x[600..650].as_chunks_mut::<10>().0 {
            row.reverse();
        }
        x[650] *= -1.;
        x[651] *= -1.;
        (actual - self.forward(&x, 1)) * 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_corrections_keep_separate_recurrent_states() {
        let mut net = Network {
            weights: [
                vec![0.; 653 * 64],
                vec![0.; 64],
                vec![0.; 64 * 32],
                vec![0.; 32],
                vec![0.; 32],
            ],
            memory: Some([
                vec![0.; 64 * 96],
                vec![0.; 32 * 96],
                vec![0.; 96],
                vec![0.; 32],
            ]),
            states: [[0.; 32]; 2],
            check: vec![],
            expected: vec![],
        };
        net.weights[0][0] = 1.;
        let weights = net.memory.as_mut().unwrap();
        weights[0][64] = 1.;
        weights[3][0] = 1.;
        let mut input = vec![0.; 653];
        input[0] = 1.;
        let first = net.predict(input.clone());
        assert_eq!(first, 1_f32.tanh() / 4.);
        assert_eq!(net.predict(vec![0.; 653]), first / 2.);
        net.states = [[0.; 32]; 2];
        input.swap(0, 19);
        assert_eq!(net.predict(input.clone()), -first);
        net.states = [[0.; 32]; 2];
        let mut delta = [0.; 32];
        delta[0] = 0.5;
        net.adapt(delta).unwrap();
        assert_eq!(net.predict(input), -first * 1.5);
        delta[0] = f32::NAN;
        assert!(net.adapt(delta).is_err());
    }

    #[test]
    fn reference_dropout_preserves_motion_and_forecast_error() {
        let mut signal = [0.; 256];
        signal[4] = 0.25;
        let mut now = [0; 800];
        now[0] = 64;
        let with = features(&now, &[0; 800], &signal, 0.5, Some((-1., 0.75, &[32; 800])));
        assert_eq!(with[0], 0.25);
        assert_eq!(with[200], 0.25);
        assert_eq!(with[400], -0.25);
        assert_eq!(with[600], 0.25);
        assert_eq!(with[650..], [0.5, -1., 0.75]);
        let without = features(&now, &[0; 800], &signal, 0.5, None);
        assert_eq!(with[..400], without[..400]);
        assert_eq!(with[600..651], without[600..651]);
        assert_eq!(without[400..600], [0.; 200]);
        assert_eq!(without[651..], [0.; 2]);
    }
}
