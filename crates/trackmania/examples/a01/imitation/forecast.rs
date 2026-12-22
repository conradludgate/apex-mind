//! Delayed visual expectations and keyboard intent from one frozen teacher.
use super::{RenderResult, linear, transformer};
use std::{collections::VecDeque, fs, path::Path};

#[derive(serde::Deserialize)]
struct Head {
    weights: Vec<f32>,
    frames: Vec<u8>,
    signals: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Plan {
    keys: [f32; 64],
    road: [f32; 150],
}

fn pool(frame: &[f32]) -> [f32; 50] {
    let mut road = [0.; 50];
    for (i, value) in frame.iter().enumerate() {
        road[i / 160 * 10 + i % 40 / 4] += value / 16.;
    }
    road
}

impl Plan {
    fn signal(&self, phase: usize, now: &[u8; 800], feedback: bool) -> [f32; 256] {
        let mut signal = [0.; 256];
        let slot = phase / 40 * 4;
        for (value, logit) in signal[..4].iter_mut().zip(&self.keys[slot..]) {
            *value = (logit / 2.).tanh();
        }
        if feedback {
            let offset = phase / 300 * 50;
            let fraction = (phase % 300) as f32 / 300.;
            let seen = pool(&now.map(|v| v as f32 / 64.));
            for (i, actual) in seen.into_iter().enumerate() {
                let a = self.road[offset + i];
                let b = self.road[offset + 50 + i];
                signal[4 + i] = actual - (a + fraction * (b - a));
            }
        }
        signal
    }
}

const DELAY: usize = 600;
const BLOCK: usize = 6000;

struct Stream {
    memory: transformer::Memory,
    period: usize,
    next: usize,
    frames: VecDeque<[u8; 800]>,
    pending: VecDeque<(usize, Plan)>,
    active: Option<(usize, Plan)>,
}

impl Stream {
    fn new(period: usize) -> Self {
        Self {
            memory: Default::default(),
            period,
            next: 0,
            frames: VecDeque::new(),
            pending: VecDeque::new(),
            active: None,
        }
    }

    fn advance(
        &mut self,
        ms: usize,
        now: &[u8; 800],
        predict: impl FnOnce(&mut transformer::Memory, &[f32]) -> Plan,
    ) -> Option<(usize, Plan)> {
        self.frames.push_back(*now);
        if self.next <= ms {
            // At 20 Hz odd launches fall between observations. Process the
            // event here using only frames available at its logical timestamp.
            let launch = self.next;
            let input: Vec<_> = [0, 300, 600]
                .into_iter()
                .flat_map(|lag| {
                    let age = ms / 20 - launch.saturating_sub(lag) / 20;
                    &self.frames[self.frames.len() - 1 - age]
                })
                .map(|&v| v as f32 / 64.)
                .collect();
            if self.period != DELAY && launch.is_multiple_of(BLOCK) {
                self.memory = Default::default();
            }
            self.pending
                .push_back((launch + DELAY, predict(&mut self.memory, &input)));
            self.next += self.period;
        }
        if self.frames.len() > 31 {
            self.frames.pop_front();
        }
        while self.pending.front().is_some_and(|(due, _)| *due <= ms) {
            self.active = self.pending.pop_front();
        }
        self.active.map(|(due, plan)| (ms - due, plan))
    }

    fn update(
        &mut self,
        teacher: &transformer::Transformer,
        weights: &[f32],
        ms: usize,
        now: &[u8; 800],
        feedback: bool,
    ) -> [f32; 256] {
        let scale = self.period as f32 / DELAY as f32;
        let active = self.advance(ms, now, |memory, x| {
            let keys = teacher.timed_forward(memory, x, scale);
            let mut features = Vec::with_capacity(211);
            features.extend(keys[..60].iter().map(|v| v / 10.));
            features.extend(x.as_chunks::<800>().0.iter().flat_map(|frame| pool(frame)));
            features.push(1.);
            let road = linear(&features, weights, &[0.; 150]).map(|v| v.clamp(0., 1.));
            Plan { keys, road }
        });
        active.map_or([0.; 256], |(phase, p)| p.signal(phase, now, feedback))
    }
}

pub(super) struct Forecast {
    teacher: transformer::Transformer,
    weights: Vec<f32>,
    views: [Stream; 2],
    pub(super) enable_at: usize,
}

impl Forecast {
    pub(super) fn load(dir: &Path, enable_at: usize, period: usize) -> RenderResult<Self> {
        let teacher: transformer::Transformer =
            serde_json::from_slice(&fs::read(dir.join("direct.json"))?)?;
        teacher.validate_timing(true, period as f32 / DELAY as f32)?;
        let Head {
            weights,
            frames,
            signals,
        } = serde_json::from_slice(&fs::read(dir.join("forecast.json"))?)?;
        if weights.len() != 211 * 150 || frames.len() != 61 * 800 || signals.len() != 61 * 54 {
            return Err("invalid forecast shape".into());
        }
        let mut stream = Stream::new(period);
        for (i, frame) in frames.as_chunks::<800>().0.iter().enumerate() {
            let actual = stream.update(&teacher, &weights, i * 20, frame, true);
            if actual[..54]
                .iter()
                .zip(&signals[i * 54..])
                .any(|(a, b)| !a.is_finite() || (a - b).abs() > 0.001)
            {
                return Err("forecast disagrees with trainer".into());
            }
        }
        Ok(Self {
            teacher,
            weights,
            views: std::array::from_fn(|_| Stream::new(period)),
            enable_at,
        })
    }

    pub(super) fn signal(&mut self, ms: usize, now: &[u8; 800], mirrored: bool) -> [f32; 256] {
        self.views[usize::from(mirrored)].update(
            &self.teacher,
            &self.weights,
            ms,
            now,
            ms >= self.enable_at,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_requests_use_causal_frames_and_keep_exact_due_times() {
        for period in [600, 500, 200, 100, 50, 20] {
            let mut stream = Stream::new(period);
            let mut launch = 0usize;
            for ms in (0..=7200).step_by(20) {
                let now = [(ms / 20 % 64) as u8; 800];
                let active = stream.advance(ms, &now, |_, x| {
                    assert!(launch <= ms && ms < launch + 20);
                    for (i, lag) in [0, 300, 600].into_iter().enumerate() {
                        let index = launch.saturating_sub(lag) / 20;
                        assert_eq!(x[i * 800], (index % 64) as f32 / 64.);
                    }
                    let plan = Plan {
                        keys: [launch as f32; 64],
                        road: [0.; 150],
                    };
                    launch += period;
                    plan
                });
                assert!(stream.pending.len() <= DELAY.div_ceil(period));
                for &(due, plan) in &stream.pending {
                    assert_eq!(due, plan.keys[0] as usize + DELAY);
                    assert!(due > ms);
                }
                if ms < DELAY {
                    assert!(active.is_none());
                } else {
                    let (phase, plan) = active.unwrap();
                    let elapsed = ms - DELAY;
                    assert_eq!(phase, elapsed % period);
                    assert_eq!(plan.keys[0] as usize, elapsed / period * period);
                }
            }
        }
    }

    #[test]
    fn signed_error_tracks_time_and_can_be_ablated_without_changing_intent() {
        let mut plan = Plan {
            keys: [1.; 64],
            road: [0.; 150],
        };
        plan.road[50..100].fill(1.);
        let mut now = [0; 800];
        for row in now.as_chunks_mut::<40>().0.iter_mut().take(4) {
            row[..4].fill(64);
        }
        let signal = plan.signal(150, &now, true);
        assert_eq!(&signal[4..6], &[0.5, -0.5]);
        assert_eq!(plan.signal(300, &now, true)[5], -1.);
        assert_eq!(plan.signal(450, &now, true)[5], -0.5);
        let off = plan.signal(150, &now, false);
        assert_eq!(off[..4], signal[..4]);
        assert_eq!(off[4..], [0.; 252]);
    }
}
