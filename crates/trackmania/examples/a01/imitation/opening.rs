//! A recalled steering prior. Only the first rendered mask selects a memory.
//! The paired driver still sees every frame and supplies both pedal decisions.
use super::{Path, RenderResult, fs};

#[derive(serde::Deserialize)]
struct Strategy {
    cues: Vec<Vec<u8>>,
    steering: Vec<f32>,
    gain: f32,
    pace: f32,
    influence: f32,
}

pub(super) struct Opening {
    strategies: Vec<Strategy>,
    active: Option<usize>,
}

impl Opening {
    pub(super) fn load(path: &Path) -> RenderResult<Self> {
        let strategies: Vec<Strategy> = serde_json::from_slice(&fs::read(path)?)?;
        for plan in &strategies {
            if plan.cues.is_empty()
                || plan
                    .cues
                    .iter()
                    .any(|c| c.len() != 800 || c.iter().any(|&x| x > 64))
                || plan.steering.is_empty()
                || plan.steering.iter().any(|v| !(-1.0..=1.).contains(v))
                || !(0.0..=3.).contains(&plan.gain)
                || !(0.5..=1.5).contains(&plan.pace)
                || !(0.0..=1.).contains(&plan.influence)
            {
                return Err("invalid opening memory".into());
            }
        }
        Ok(Self {
            strategies,
            active: None,
        })
    }

    pub(super) fn update(&mut self, ms: usize, now: &[u8; 800]) -> Option<(f32, f32)> {
        if ms == 0 {
            self.active = None;
            let mut best = 800. * (64.0_f32 * 0.14).powi(2);
            for (index, strategy) in self.strategies.iter().enumerate() {
                for cue in &strategy.cues {
                    let error = now
                        .iter()
                        .zip(cue)
                        .map(|(&a, &b)| (a as f32 - b as f32).powi(2))
                        .sum::<f32>();
                    if error < best {
                        best = error;
                        self.active = Some(index);
                    }
                }
            }
        }
        // Recall is a System Two decision. No influence before publication.
        if ms < 600 {
            return None;
        }
        let plan = &self.strategies[self.active?];
        let bin = (ms as f32 * plan.pace / 100.) as usize;
        let target = *plan.steering.get(bin)? * plan.gain;
        Some((target.clamp(-1., 1.), plan.influence))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_is_delayed_and_limited_to_the_recognised_scene_and_duration() {
        let mut memory = Opening {
            strategies: vec![Strategy {
                cues: vec![vec![32; 800]],
                steering: vec![0.25; 8],
                gain: 2.,
                pace: 1.,
                influence: 0.9,
            }],
            active: None,
        };
        assert_eq!(memory.update(0, &[32; 800]), None);
        assert_eq!(memory.update(580, &[32; 800]), None);
        assert_eq!(memory.update(600, &[0; 800]), Some((0.5, 0.9)));
        assert_eq!(memory.update(800, &[32; 800]), None);
        assert_eq!(memory.update(0, &[0; 800]), None);
        assert_eq!(memory.update(600, &[32; 800]), None);
    }
}
