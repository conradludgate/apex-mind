//! Evaluate return to a paired undisturbed trajectory. Only the scorer sees poses.
use super::{DELAY_TICKS, TICK_MS, campaign, geometry, run_until, simulate, start};
use crate::{RenderResult, camera_renderer, imitation::Cnn};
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
    if direction != 0 && (START..RELEASE).contains(&ms) {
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
        return Err("usage: a01 --recovery MAP COUNT SEED [--frequency-N]".into());
    };
    let model = match super::model_option(options) {
        (None, []) => "predictive",
        (Some(name), []) if crate::imitation::frequency(name).is_some() => name,
        _ => return Err("expected --frequency-2, -5, -10, -20 or -50".into()),
    };
    campaign(map).ok_or("invalid map")?;
    let mut seed = seed.parse()?;
    let vertices = geometry(&dir.join("..").join(map))?;
    let render = camera_renderer(&vertices, true, 0.)?;
    println!(
        "map,trial,lateral_m,forward_mps,steering,initial_m,plan_1s_m,error_1s_m,plan_2s_m,error_2s_m"
    );
    for trial in 1..=count.parse::<usize>()? {
        let (x, v) = start(&mut seed);
        let attempt = |direction, enable_at| -> RenderResult<[[f32; 3]; 3]> {
            let mut driver = Cnn::recovery(dir, model, enable_at)?;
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
                        |ms, pixels| disturb(ms, driver.keys(ms, pixels, 0), direction),
                        TIMES[2] + TICK_MS,
                    )
                },
            )?;
            let sample = poses.get();
            if !sample.iter().flatten().all(|v| v.is_finite()) {
                return Err("missing recovery observations".into());
            }
            Ok(sample)
        };
        let reference = attempt(0, usize::MAX)?;
        for (direction, name) in [(4, "left"), (8, "right")] {
            let plan = attempt(direction, usize::MAX)?;
            let feedback = attempt(direction, FEEDBACK)?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
