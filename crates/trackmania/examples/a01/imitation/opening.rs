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
    reference: Option<Reference>,
}

#[derive(serde::Deserialize)]
struct Reference {
    masks: Vec<Vec<u8>>,
    feedback: f32,
    damping: f32,
    sync: f32,
}

#[derive(Default)]
struct Tracker {
    offset: f32,
    error: f32,
}

impl Tracker {
    fn follow(&mut self, reference: &Reference, nominal: f32, now: &[u8; 800]) -> (f32, f32) {
        // Compare nearby expected views at 100 ms intervals. Limit phase
        // changes to avoid jumping across visually similar corners.
        let phase = nominal + self.offset;
        let middle = phase.round() as usize;
        let mut best = f32::INFINITY;
        let mut index = middle;
        let mut error = 0.;
        for i in middle.saturating_sub(4)..(middle + 5).min(reference.masks.len()) {
            let mask = &reference.masks[i];
            let mut distance = 0.;
            let mut dx = 0.;
            let mut weight = 0.;
            for (row, (a, b)) in now
                .as_chunks::<40>()
                .0
                .iter()
                .zip(mask.as_chunks::<40>().0)
                .enumerate()
            {
                let mut sum = [0.; 4];
                for (x, (&u, &v)) in a.iter().zip(b).enumerate() {
                    let u = u as f32 / 64.;
                    let v = v as f32 / 64.;
                    distance += (u - v).abs();
                    sum[0] += u;
                    sum[1] += v;
                    sum[2] += u * x as f32;
                    sum[3] += v * x as f32;
                }
                if row >= 2 && sum[0] > 3. && sum[1] > 3. {
                    let w = if row < 10 { 2. } else { 1. };
                    dx += w * (sum[2] / sum[0] - sum[3] / sum[1]).clamp(-5., 5.);
                    weight += w;
                }
            }
            distance += 2. * (i as f32 - phase).powi(2);
            if distance < best {
                best = distance;
                index = i;
                error = if weight > 0. { dx / weight } else { 0. };
            }
        }
        self.offset += reference.sync * (index as f32 - phase).clamp(-1., 1.);
        let delta = (error - self.error) * 0.25;
        self.error += delta;
        (
            nominal + self.offset,
            reference.feedback * (self.error + reference.damping * delta),
        )
    }
}

pub(super) struct Opening {
    strategies: Vec<Strategy>,
    active: Option<usize>,
    tracker: Tracker,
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
                || plan.reference.as_ref().is_some_and(|r| {
                    r.masks.len() != plan.steering.len()
                        || r.masks
                            .iter()
                            .any(|m| m.len() != 800 || m.iter().any(|&x| x > 64))
                        || !(0.0..=1.).contains(&r.feedback)
                        || !(0.0..=20.).contains(&r.damping)
                        || !(0.0..=0.2).contains(&r.sync)
                })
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
            tracker: Tracker::default(),
        })
    }

    pub(super) fn observe(&mut self, ms: usize, now: &[u8; 800]) {
        if ms == 0 {
            self.active = None;
            self.tracker = Tracker::default();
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
    }

    pub(super) fn recognised(&self) -> bool {
        self.active.is_some()
    }

    // Nominal views are available only after System Two publishes its plan.
    // This path never reads the hand controller's phase or feedback state.
    pub(super) fn nominal(&self, ms: usize) -> Option<(f32, f32, Option<&[u8]>)> {
        if ms < 600 {
            return None;
        }
        let plan = &self.strategies[self.active?];
        let bin = (ms as f32 * plan.pace / 100.) as usize;
        let command = (*plan.steering.get(bin)? * plan.gain).clamp(-1., 1.);
        let view = plan.reference.as_ref().map(|r| r.masks[bin].as_slice());
        Some((command, plan.influence, view))
    }

    pub(super) fn update(&mut self, ms: usize, now: &[u8; 800]) -> Option<(f32, f32)> {
        self.observe(ms, now);
        // Recall is a System Two decision. No influence before publication.
        if ms < 600 {
            return None;
        }
        let plan = &self.strategies[self.active?];
        let nominal = ms as f32 * plan.pace / 100.;
        let (phase, correction) = match &plan.reference {
            Some(reference) => self.tracker.follow(reference, nominal, now),
            None => (nominal, 0.),
        };
        let target = *plan.steering.get(phase as usize)? * plan.gain + correction;
        Some((target.clamp(-1., 1.), plan.influence))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominal_inputs_are_delayed_and_independent_of_tracker_state() {
        let mut memory = Opening {
            strategies: vec![Strategy {
                cues: vec![vec![12; 800]],
                steering: vec![0.25; 8],
                gain: 2.,
                pace: 1.,
                influence: 0.9,
                reference: Some(Reference {
                    masks: (0..8).map(|v| vec![v; 800]).collect(),
                    feedback: 0.5,
                    damping: 5.,
                    sync: 0.1,
                }),
            }],
            active: None,
            tracker: Tracker::default(),
        };
        memory.observe(0, &[12; 800]);
        assert!(memory.recognised());
        memory.tracker.offset = 1.;
        memory.tracker.error = 5.;
        assert!(memory.nominal(580).is_none());
        let (base, strength, view) = memory.nominal(600).unwrap();
        assert_eq!((base, strength), (0.5, 0.9));
        assert_eq!(view.unwrap(), &[6; 800]);
        assert!(memory.nominal(800).is_none());
        memory.observe(0, &[64; 800]);
        assert!(!memory.recognised());
        assert!(memory.nominal(600).is_none());
    }

    #[test]
    fn tracking_uses_bounded_phase_and_follows_horizontal_error() {
        fn mask(start: usize) -> Vec<u8> {
            let mut m = vec![0; 800];
            for row in m.as_chunks_mut::<40>().0 {
                row[start..start + 12].fill(64);
            }
            m
        }
        let mut reference = Reference {
            masks: vec![mask(3), mask(4), mask(12)],
            feedback: 0.1,
            damping: 0.,
            sync: 0.1,
        };
        let mut tracker = Tracker::default();
        let now = mask(14).try_into().unwrap();
        let (phase, correction) = tracker.follow(&reference, 0., &now);
        assert_eq!(phase, 0.1);
        assert!((correction - 0.05).abs() < 1e-6);
        reference.sync = 0.;
        reference.feedback = 0.;
        assert_eq!(Tracker::default().follow(&reference, 1., &now), (1., 0.));
    }

    #[test]
    fn recall_is_delayed_and_limited_to_the_recognised_scene_and_duration() {
        let mut memory = Opening {
            strategies: vec![Strategy {
                cues: vec![vec![32; 800]],
                steering: vec![0.25; 8],
                gain: 2.,
                pace: 1.,
                influence: 0.9,
                reference: None,
            }],
            active: None,
            tracker: Tracker::default(),
        };
        assert_eq!(memory.update(0, &[32; 800]), None);
        assert_eq!(memory.update(580, &[32; 800]), None);
        assert_eq!(memory.update(600, &[0; 800]), Some((0.5, 0.9)));
        assert_eq!(memory.update(800, &[32; 800]), None);
        assert_eq!(memory.update(0, &[0; 800]), None);
        assert_eq!(memory.update(600, &[32; 800]), None);
    }
}
