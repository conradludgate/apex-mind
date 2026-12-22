//! Delayed visual expectations and keyboard intent from one frozen teacher.
use super::{Planning, RenderResult, linear, transformer};
use std::{fs, path::Path};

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
    fn signal(&self, ms: usize, now: &[u8; 800], feedback: bool) -> [f32; 256] {
        let mut signal = [0.; 256];
        let slot = ms % 600 / 40 * 4;
        for (value, logit) in signal[..4].iter_mut().zip(&self.keys[slot..]) {
            *value = (logit / 2.).tanh();
        }
        if feedback {
            let offset = ms % 600 / 300 * 50;
            let fraction = (ms % 300) as f32 / 300.;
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

#[derive(Default)]
struct Stream {
    memory: transformer::Memory,
    planning: Planning<Option<Plan>>,
}

impl Stream {
    fn update(
        &mut self,
        teacher: &transformer::Transformer,
        weights: &[f32],
        ms: usize,
        now: &[u8; 800],
        feedback: bool,
    ) -> [f32; 256] {
        let active = self.planning.update(ms, now, |x| {
            let keys = teacher.forward(&mut self.memory, x);
            let mut features = Vec::with_capacity(211);
            features.extend(keys[..60].iter().map(|v| v / 10.));
            features.extend(x.as_chunks::<800>().0.iter().flat_map(|frame| pool(frame)));
            features.push(1.);
            let road = linear(&features, weights, &[0.; 150]).map(|v| v.clamp(0., 1.));
            Some(Plan { keys, road })
        });
        active.map_or([0.; 256], |p| p.signal(ms, now, feedback))
    }
}

pub(super) struct Forecast {
    teacher: transformer::Transformer,
    weights: Vec<f32>,
    views: [Stream; 2],
    pub(super) enable_at: usize,
}

impl Forecast {
    pub(super) fn load(dir: &Path, enable_at: usize) -> RenderResult<Self> {
        let teacher: transformer::Transformer =
            serde_json::from_slice(&fs::read(dir.join("direct.json"))?)?;
        teacher.validate(true)?;
        let Head {
            weights,
            frames,
            signals,
        } = serde_json::from_slice(&fs::read(dir.join("forecast.json"))?)?;
        if weights.len() != 211 * 150 || frames.len() != 61 * 800 || signals.len() != 61 * 54 {
            return Err("invalid forecast shape".into());
        }
        let mut stream = Stream::default();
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
            views: Default::default(),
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
        let signal = plan.signal(750, &now, true);
        assert_eq!(&signal[4..6], &[0.5, -0.5]);
        assert_eq!(plan.signal(900, &now, true)[5], -1.);
        assert_eq!(plan.signal(1050, &now, true)[5], -0.5);
        let off = plan.signal(750, &now, false);
        assert_eq!(off[..4], signal[..4]);
        assert_eq!(off[4..], [0.; 252]);
    }
}
