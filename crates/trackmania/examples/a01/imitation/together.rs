//! Pipelined continuous messages. One instance per view and episode.
use super::{
    VecDeque,
    transformer::{Memory, Transformer},
};

#[derive(Default)]
pub(super) struct Channel {
    memory: Memory,
    history: VecDeque<Vec<u8>>,
    pending: VecDeque<(usize, [f32; 64])>,
    active: Option<[f32; 64]>,
}

impl Channel {
    pub fn update(
        &mut self,
        net: &Transformer,
        ms: usize,
        features: &[u8],
        trust: Option<&[f32]>,
        world: Option<&super::world::World>,
    ) -> [f32; 256] {
        let summary;
        let frame = if features.len() == 800 {
            features.try_into().unwrap()
        } else {
            summary = super::spatial::summary(features);
            &summary
        };
        if ms.is_multiple_of(100) {
            let previous = self.history.back().map(Vec::as_slice).unwrap_or(features);
            let oldest = self.history.front().map(Vec::as_slice).unwrap_or(features);
            let mut input = vec![0.; 3 * features.len()];
            for (part, screen) in input
                .chunks_exact_mut(features.len())
                .zip([features, previous, oldest])
            {
                for (x, &v) in part.iter_mut().zip(screen) {
                    *x = v as f32 / 64.;
                }
            }
            let mut output = net.timed_forward(&mut self.memory, &input, 1. / 6.);
            for x in &mut output[..32] {
                *x = x.tanh();
            }
            if let Some(world) = world {
                world.choose(frame, &mut output);
            }
            self.pending.push_back((ms + 600, output));
            if self.history.len() == 2 {
                self.history.pop_front();
            }
            self.history.push_back(features.to_vec());
        }
        let mut signal = self.receive(ms, frame);
        if let Some(weights) = trust {
            gate(&mut signal, weights);
        }
        signal
    }

    fn receive(&mut self, ms: usize, frame: &[u8; 800]) -> [f32; 256] {
        while self.pending.front().is_some_and(|p| p.0 <= ms) {
            self.active = self.pending.pop_front().map(|p| p.1);
        }
        let mut signal = [0.; 256];
        if let Some(raw) = self.active {
            for i in 0..32 {
                signal[i] = raw[i];
                signal[32 + i] = -1. / (1. + (-raw[32 + i]).exp());
            }
            for (i, &v) in frame.iter().enumerate() {
                signal[32 + i / 200 * 8 + i % 40 / 5] += v as f32 / 1600.;
            }
        }
        signal
    }
}

fn gate(signal: &mut [f32; 256], weights: &[f32]) {
    let logit = weights[64]
        + signal[..64]
            .iter()
            .zip(weights)
            .map(|(x, w)| x * w)
            .sum::<f32>();
    let trust = 1. / (1. + (-logit).exp());
    for x in &mut signal[..64] {
        *x *= trust;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trust_uses_current_forecast_error() {
        let mut signal = [0.; 256];
        signal[0] = 1.;
        signal[32] = -0.5;
        let mut weights = [0.; 65];
        weights[32] = 2.;
        gate(&mut signal, &weights);
        assert!((signal[0] - 0.26894143).abs() < 1e-6);
        assert_eq!(signal[32], -signal[0] / 2.);
    }

    #[test]
    fn no_early_delivery_and_error_tracks_live_frame() {
        let mut channel = Channel::default();
        channel.pending.push_back((600, [0.; 64]));
        channel.pending.push_back((700, [1.; 64]));
        assert_eq!(channel.receive(580, &[64; 800]), [0.; 256]);
        assert!((channel.receive(600, &[64; 800])[32] - 0.5).abs() < 1e-6);
        assert_eq!(channel.receive(680, &[0; 800])[32], -0.5);
        assert_eq!(channel.receive(700, &[0; 800])[0], 1.);
    }
}
