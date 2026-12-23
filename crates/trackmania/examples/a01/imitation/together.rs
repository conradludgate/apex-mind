//! Pipelined continuous messages. One instance per view and episode.
use super::{
    VecDeque,
    transformer::{Memory, Transformer},
};

#[derive(Default)]
pub(super) struct Channel {
    memory: Memory,
    history: VecDeque<[u8; 800]>,
    pending: VecDeque<(usize, [f32; 64])>,
    active: Option<[f32; 64]>,
}

impl Channel {
    pub fn update(&mut self, net: &Transformer, ms: usize, frame: &[u8; 800]) -> [f32; 256] {
        if ms.is_multiple_of(100) {
            let previous = self.history.back().unwrap_or(frame);
            let oldest = self.history.front().unwrap_or(frame);
            let mut input = [0.; 2400];
            for (part, screen) in input
                .as_chunks_mut::<800>()
                .0
                .iter_mut()
                .zip([frame, previous, oldest])
            {
                for (x, &v) in part.iter_mut().zip(screen) {
                    *x = v as f32 / 64.;
                }
            }
            let output = net.timed_forward(&mut self.memory, &input, 1. / 6.);
            self.pending.push_back((ms + 600, output));
            if self.history.len() == 2 {
                self.history.pop_front();
            }
            self.history.push_back(*frame);
        }
        self.receive(ms, frame)
    }

    fn receive(&mut self, ms: usize, frame: &[u8; 800]) -> [f32; 256] {
        while self.pending.front().is_some_and(|p| p.0 <= ms) {
            self.active = self.pending.pop_front().map(|p| p.1);
        }
        let mut signal = [0.; 256];
        if let Some(raw) = self.active {
            for i in 0..32 {
                signal[i] = raw[i].tanh();
                signal[32 + i] = -1. / (1. + (-raw[32 + i]).exp());
            }
            for (i, &v) in frame.iter().enumerate() {
                signal[32 + i / 200 * 8 + i % 40 / 5] += v as f32 / 1600.;
            }
        }
        signal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_early_delivery_and_error_tracks_live_frame() {
        let mut channel = Channel::default();
        channel.pending.push_back((600, [0.; 64]));
        channel.pending.push_back((700, [1.; 64]));
        assert_eq!(channel.receive(580, &[64; 800]), [0.; 256]);
        assert!((channel.receive(600, &[64; 800])[32] - 0.5).abs() < 1e-6);
        assert_eq!(channel.receive(680, &[0; 800])[32], -0.5);
        assert_eq!(channel.receive(700, &[0; 800])[0], 1f32.tanh());
    }
}
