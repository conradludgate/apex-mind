//! Evaluate return to a paired undisturbed trajectory. Only the scorer sees poses.
use super::{DELAY_TICKS, TICK_MS, campaign, geometry, run_until, simulate, start};
use crate::{
    RenderResult, camera_renderer,
    imitation::{Cnn, Influence},
};
use std::{cell::Cell, path::Path};

const START: usize = 4000;
const RELEASE: usize = START + 240;
const FEEDBACK: usize = RELEASE + DELAY_TICKS * TICK_MS;
const TIMES: [usize; 3] = [FEEDBACK, FEEDBACK + 1000, FEEDBACK + 2000];

pub(super) fn intervention(options: &[String]) -> (u8, &[String]) {
    match options {
        [rest @ .., flag] if flag == "--force-left" => (4, rest),
        [rest @ .., flag] if flag == "--force-right" => (8, rest),
        _ => (0, options),
    }
}

pub(super) fn disturb(ms: usize, keys: u8, direction: u8) -> u8 {
    override_steering(ms, keys, direction, START, RELEASE)
}

fn override_steering(ms: usize, keys: u8, direction: u8, start: usize, release: usize) -> u8 {
    if direction != 0 && (start..release).contains(&ms) {
        keys & 3 | direction
    } else {
        keys
    }
}

fn separation(reference: &[[f32; 3]; 3], poses: &[[f32; 3]; 3]) -> [f32; 3] {
    std::array::from_fn(|i| {
        (0..3)
            .map(|j| (poses[i][j] - reference[i][j]).powi(2))
            .sum::<f32>()
            .sqrt()
    })
}

pub fn recovery(dir: &Path, args: &[String]) -> RenderResult<()> {
    let [map, count, seed, options @ ..] = args else {
        return Err("usage: a01 --recovery MAP COUNT SEED [--frequency-N | --tracking | --correction | --dagger | --dagger-memory | --rescue | --value-one | --value-multi | --sparse-one | --sparse-multi]".into());
    };
    let model = match super::model_option(options) {
        (None, []) => "predictive",
        (Some(name), [])
            if crate::imitation::frequency(name).is_some()
                || crate::imitation::progress_mode(name) =>
        {
            name
        }
        (Some(name @ ("tracking" | "correction" | "dagger" | "dagger-memory" | "rescue")), []) => {
            name
        }
        _ => return Err("expected a frequency or steering correction model".into()),
    };
    campaign(map).ok_or("invalid map")?;
    let mut seed = seed.parse()?;
    let vertices = geometry(&dir.join("..").join(map))?;
    let render = camera_renderer(&vertices, true, 0.)?;
    // A04 finishes before the two-second probe. Compare positions after
    // one second with each driver's own clean trajectory and full feedback.
    let paired = crate::imitation::progress_mode(model)
        || matches!(
            model,
            "tracking" | "correction" | "dagger" | "dagger-memory" | "rescue"
        );
    let last = if paired { 1 } else { 2 };
    if paired {
        println!("map,trial,lateral_m,forward_mps,steering,initial_m,distance_1s_m,overrides");
    } else {
        println!(
            "map,trial,lateral_m,forward_mps,steering,initial_m,plan_1s_m,error_1s_m,plan_2s_m,error_2s_m"
        );
    }
    for trial in 1..=count.parse::<usize>()? {
        let (x, v) = start(&mut seed);
        let attempt = |direction, enable_at| -> RenderResult<([[f32; 3]; 3], usize)> {
            let mut driver = if paired {
                Cnn::load(dir, model, None, Influence::Embedding(100))?
            } else {
                Cnn::recovery(dir, model, enable_at)?
            };
            let mut overrides = 0;
            let poses = Cell::new([[f32::NAN; 3]; 3]);
            simulate(
                dir,
                &[map, &x.to_string(), &v.to_string()],
                |actions, states| {
                    run_until(
                        actions,
                        states,
                        &render,
                        None,
                        |ms, pose, _| {
                            if let Some(i) = TIMES.iter().position(|&t| t == ms) {
                                let mut sample = poses.get();
                                sample[i].copy_from_slice(&pose[..3]);
                                poses.set(sample);
                            }
                            Ok(())
                        },
                        |ms, pixels| {
                            let intended = driver.keys(ms, pixels, 0);
                            let forced = disturb(ms, intended, direction);
                            overrides += usize::from(intended != forced);
                            forced
                        },
                        TIMES[last] + TICK_MS,
                    )
                },
            )?;
            let sample = poses.get();
            if !sample[..=last].iter().flatten().all(|v| v.is_finite()) {
                return Err("missing recovery observations".into());
            }
            Ok((sample, overrides))
        };
        let (reference, _) = attempt(0, usize::MAX)?;
        for (direction, name) in [(4, "left"), (8, "right")] {
            let (plan, overrides) = attempt(direction, usize::MAX)?;
            if paired {
                let [initial, distance, _] = separation(&reference, &plan);
                println!("{map},{trial},{x},{v},{name},{initial},{distance},{overrides}");
                continue;
            }
            let (feedback, _) = attempt(direction, FEEDBACK)?;
            if plan[0] != feedback[0] {
                return Err("different initial disturbances".into());
            }
            let [initial, a, b] = separation(&reference, &plan);
            let [_, c, d] = separation(&reference, &feedback);
            println!("{map},{trial},{x},{v},{name},{initial},{a},{c},{b},{d}");
        }
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct Challenge {
    seed: u64,
    onset: usize,
    duration: usize,
    direction: u8,
    limit: usize,
    #[serde(default)]
    shared_approach: bool,
    exploration: Option<Vec<[f32; 4]>>,
    guide: Option<[f32; 5]>,
    delta: Option<[f32; 32]>,
    #[serde(default)]
    record_views: bool,
    #[serde(default)]
    sample_rgb: bool,
}

impl Challenge {
    fn valid(&self) -> bool {
        let period = super::FRAME_TICKS * TICK_MS;
        matches!(self.direction, 0 | 4 | 8)
            && (600..=60000).contains(&self.onset)
            && (period..=1000).contains(&self.duration)
            && self.limit <= 60000
            && self.limit > self.onset + self.duration + DELAY_TICKS * TICK_MS
            && self.onset.is_multiple_of(period)
            && self.duration.is_multiple_of(period)
    }

    fn apply(&self, ms: usize, keys: u8) -> u8 {
        override_steering(
            ms,
            keys,
            self.direction,
            self.onset,
            self.onset + self.duration,
        )
    }
}

// A01 only. Nested circles around the first official gate, scored once each.
fn approach_gates(times: &mut Vec<usize>, ms: usize, pose: &[f32; 8]) {
    let distance = (pose[0] - 976.).hypot(pose[2] - 304.);
    while times.len() < 16 && distance <= 800. - 50. * times.len() as f32 {
        times.push(ms);
    }
}

// Batch a map's episodes under one renderer. Each driver and physics run
// starts from scratch. Only the environment knows the intervention schedule.
pub fn challenge(dir: &Path, args: &[String]) -> RenderResult<()> {
    let [map, mode, jobs] = args else {
        return Err("usage: a01 --challenge MAP MODE JSON".into());
    };
    let (_, train) = campaign(map).ok_or("invalid map")?;
    let school = map == "a01" && mode == "school";
    let deep = crate::imitation::supports_map(mode, map) && crate::imitation::deep_mode(mode);
    if !school
        && !deep
        && !crate::imitation::progress_mode(mode)
        && !matches!(mode.as_str(), "dagger" | "dagger-memory" | "rescue")
    {
        return Err("invalid challenge driver".into());
    }
    let jobs: Vec<Challenge> = serde_json::from_str(jobs)?;
    for job in &jobs {
        if !job.valid()
            || job.sample_rgb && !matches!(mode.as_str(), "deep-world" | "deep-adapt")
            || school != job.guide.is_some()
            || job.shared_approach && (map != "a01" || !deep || job.exploration.is_some())
            || job
                .exploration
                .as_ref()
                .is_some_and(|e| !deep || e.len() != job.limit.div_ceil(20))
            || (job.record_views && !deep && !school && mode != "dagger-memory")
            || job.delta.is_some() && (!train || mode != "dagger-memory")
        {
            return Err("invalid challenge or training split".into());
        }
    }
    let vertices = geometry(&dir.join("..").join(map))?;
    let render = camera_renderer(&vertices, true, 0.)?;
    for mut job in jobs {
        use crate::imitation::{Controller, school::Guide};
        let mut approach = job
            .shared_approach
            .then(|| Cnn::load(dir, "deep-base", None, Influence::Embedding(100)))
            .transpose()?;
        let training = job.exploration.is_some();
        let measure_approach = (mode == "deep-curious" && training)
            || (matches!(mode.as_str(), "deep-growth" | "deep-growth-control") && map == "a01");
        let mut driver = if let Some(weights) = job.guide {
            Controller::School(Guide::load(&dir.join("school/guide.bin"), weights)?)
        } else {
            let mut driver = Cnn::load(dir, mode, None, Influence::Embedding(100))?;
            driver.exploration = job.exploration.take().unwrap_or_default();
            if let Some(delta) = job.delta {
                driver.adapt(delta)?;
            }
            Controller::Reactive(Box::new(driver))
        };
        let (x, v) = start(&mut job.seed);
        let mut changes = 0;
        let mut masks = Vec::new();
        let mut rgb = String::new();
        let mut views = Vec::new();
        let mut commands = Vec::new();
        let mut gates = Vec::new();
        let mut samples = Vec::new();
        let splits = simulate(
            dir,
            &[map, &x.to_string(), &v.to_string()],
            |actions, states| {
                run_until(
                    actions,
                    states,
                    &render,
                    None,
                    |ms, pose, _| {
                        if measure_approach {
                            approach_gates(&mut gates, ms, pose);
                        }
                        Ok(())
                    },
                    |ms, pixels| {
                        if job.sample_rgb && ms.is_multiple_of(200) {
                            crate::imitation::vision::sample(pixels, &mut samples);
                        }
                        let record = job.record_views && ms.is_multiple_of(100);
                        if training
                            && matches!(
                                mode.as_str(),
                                "deep-shared"
                                    | "deep-spatial"
                                    | "deep-growth"
                                    | "deep-growth-control"
                            )
                        {
                            const HEX: &[u8] = b"0123456789abcdef";
                            for x in crate::imitation::shared::rgb(pixels) {
                                rgb.push(HEX[(x >> 4) as usize] as char);
                                rgb.push(HEX[(x & 15) as usize] as char);
                            }
                        }
                        // Prime the learner on the exact shared observations.
                        // Its first command at release still incurs the motor delay.
                        let mut keys = driver.keys(ms, pixels, 0);
                        if training || record {
                            let view = match &driver {
                                Controller::Reactive(cnn) => cnn.recorded_view(pixels),
                                _ => super::image(pixels),
                            };
                            if training {
                                masks.extend(view);
                            }
                            if record {
                                views.push(pooled(&view));
                            }
                        }
                        if let Some(base) = &mut approach
                            && ms < job.onset + job.duration
                        {
                            keys = base.keys(ms, pixels, 0);
                        }
                        let applied = job.apply(ms, keys);
                        if (school || deep) && job.record_views {
                            // Post-override intentions enter the 100 ms motor queue.
                            commands.push(applied);
                        }
                        changes += usize::from(applied != keys);
                        applied
                    },
                    job.limit,
                )
            },
        )?;
        let counts = if let Controller::Reactive(cnn) = driver {
            cnn.counts
        } else {
            [0, 0]
        };
        let mut result =
            serde_json::json!({"start":[x,v],"splits":splits,"changes":changes,"frames":counts});
        if measure_approach {
            result["gates"] = serde_json::json!(gates);
        }
        if training {
            if !rgb.is_empty() {
                result["rgb"] = rgb.into();
            }
            result["masks"] = serde_json::json!(masks);
        }
        if job.sample_rgb {
            result["samples"] = serde_json::json!(samples);
        }
        if job.record_views {
            result["views"] = serde_json::json!(views);
            if school || deep {
                result["commands"] = serde_json::json!(commands);
            }
        }
        println!("{result}");
    }
    Ok(())
}

// Preserve the 0..64 mask scale while pooling 2x2 cells.
fn pooled(mask: &[u8; 800]) -> Vec<u16> {
    let mut view = vec![0; 200];
    for (i, &v) in mask.iter().enumerate() {
        view[i / 80 * 20 + (i % 40) / 2] += u16::from(v);
    }
    for v in &mut view {
        *v = (*v + 2) / 4;
    }
    view
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_views_keep_spatial_order_and_mask_scale() {
        let mut mask = [0; 800];
        mask[0] = 64;
        mask[1] = 64;
        mask[40] = 64;
        mask[41] = 64;
        mask[799] = 32;
        let view = pooled(&mask);
        assert_eq!(view.len(), 200);
        assert_eq!(view[0], 64);
        assert_eq!(view[199], 8);
        assert!(view[1..199].iter().all(|v| *v == 0));
    }

    #[test]
    fn backing_up_cannot_repeat_gates() {
        let mut times = vec![];
        for (ms, distance) in [(100, 790.), (200, 820.), (300, 790.), (400, 749.)] {
            let mut pose = [0.; 8];
            pose[0] = 976. - distance;
            pose[2] = 304.;
            approach_gates(&mut times, ms, &pose);
        }
        assert_eq!(times, [100, 400]);
    }

    fn case() -> Challenge {
        Challenge {
            seed: 1,
            onset: 1900,
            duration: 180,
            direction: 8,
            limit: 18000,
            shared_approach: false,
            exploration: None,
            guide: None,
            delta: None,
            record_views: false,
            sample_rgb: false,
        }
    }

    #[test]
    fn random_override_is_frame_aligned_and_keeps_pedals() {
        let mut job = case();
        assert!(job.valid());
        assert_eq!(job.apply(1880, 7), 7);
        assert_eq!(job.apply(1900, 7), 11);
        assert_eq!(job.apply(2060, 7), 11);
        assert_eq!(job.apply(2080, 7), 7);
        job.direction = 0;
        assert_eq!(job.apply(1900, 7), 7);
        job.direction = 2;
        assert!(!job.valid());
        assert!(
            !Challenge {
                onset: 1901,
                ..case()
            }
            .valid()
        );
        assert!(
            !Challenge {
                duration: 0,
                ..case()
            }
            .valid()
        );
        assert!(
            !Challenge {
                limit: 2180,
                ..case()
            }
            .valid()
        );
    }

    #[test]
    fn steering_override_preserves_pedals_and_releases_before_feedback() {
        assert_eq!(disturb(3980, 11, 4), 11);
        assert_eq!(disturb(4000, 11, 4), 7);
        assert_eq!(disturb(4220, 5, 8), 9);
        assert_eq!(disturb(4240, 5, 8), 5);
        assert_eq!(FEEDBACK, 4340);
        assert_eq!(separation(&[[0.; 3]; 3], &[[3., 0., 4.]; 3]), [5.; 3]);
    }
}
