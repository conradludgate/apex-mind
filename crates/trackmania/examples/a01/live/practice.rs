//! Evaluator-only progress measurement. No route or pose enters the policy.
use super::{RenderResult, campaign, geometry, run, simulate, start};
use crate::{
    camera_renderer,
    imitation::{Cnn, Policy},
};
use std::{cell::Cell, fs, path::Path};

struct Route {
    points: Vec<([f32; 3], f32)>,
}

fn distance(a: &[f32], b: &[f32]) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

impl Route {
    fn load(path: &Path) -> RenderResult<Self> {
        let bytes = fs::read(path)?;
        let (poses, rest) = bytes.as_chunks::<32>();
        if poses.is_empty() || !rest.is_empty() {
            return Err("invalid route pose data".into());
        }
        let mut points: Vec<([f32; 3], f32)> = Vec::new();
        for pose in poses {
            let xyz = std::array::from_fn(|i| {
                f32::from_le_bytes(pose[i * 4..i * 4 + 4].try_into().unwrap())
            });
            let length = points
                .last()
                .map_or(0., |(prev, d)| d + distance(prev, &xyz));
            points.push((xyz, length));
        }
        let total = points.last().unwrap().1;
        if !total.is_finite() || total <= 0. {
            return Err("invalid route length".into());
        }
        Ok(Self { points })
    }

    fn advance(&self, index: usize, pose: &[f32; 8]) -> usize {
        // Reacquire after wide lines while limiting jumps across nearby
        // sections by the displacement from the last matched route point.
        let (last, length) = self.points[index];
        let limit = length + 2. * distance(pose, &last) + 3.;
        let mut best = index;
        let mut closest = 20.;
        for i in index..self.points.len() {
            if self.points[i].1 > limit {
                break;
            }
            let d = distance(pose, &self.points[i].0);
            if d < closest {
                best = i;
                closest = d;
            }
        }
        best
    }
}

pub fn practice(dir: &Path, args: &[String]) -> RenderResult<()> {
    let [map, seed, weights] = args else {
        return Err("usage: a01 --practice MAP SEED WEIGHTS_JSON".into());
    };
    if !matches!(campaign(map), Some((_, true))) {
        return Err("practice requires a training map".into());
    }
    let mut model = Cnn::practice(dir, Policy::parse(weights.as_bytes())?)?;
    let assets = dir.join("..").join(map);
    let route = Route::load(&assets.join("intent/ghost-0.poses"))?;
    let vertices = geometry(&assets)?;
    let render = camera_renderer(&vertices, true, 0.)?;
    let (x, v) = start(&mut seed.parse()?);
    let index = Cell::new(0);
    let mut strengths = Vec::new();
    let splits = simulate(
        dir,
        &[map, &x.to_string(), &v.to_string()],
        |actions, states| {
            run(
                actions,
                states,
                |pose| {
                    index.set(route.advance(index.get(), pose));
                    render(pose)
                },
                None,
                |_, _, _| Ok(()),
                |ms, pixels| {
                    let keys = model.keys(ms, pixels, 0);
                    if ms > 0 && ms.is_multiple_of(600) {
                        strengths.push(model.published().1);
                    }
                    keys
                },
            )
        },
    )?;
    println!(
        "{}",
        serde_json::json!({"progress": route.points[index.get()].1 / route.points.last().unwrap().1,
        "splits": splits, "strengths": strengths, "start": [x,v]})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_reacquires_after_a_detour_without_jumping_at_crossings() {
        let mut points: Vec<_> = (0..100).map(|i| ([i as f32, 0., 0.], i as f32)).collect();
        points.push(([0.1, 0., 0.], 198.));
        let route = Route { points };
        let mut pose = [0.; 8];
        pose[0] = 0.1;
        assert_eq!(route.advance(0, &pose), 0);
        pose[0] = 50.;
        pose[2] = 30.;
        assert_eq!(route.advance(0, &pose), 0);
        pose[2] = 0.;
        assert_eq!(route.advance(0, &pose), 50);
        pose[0] = 40.;
        assert_eq!(route.advance(50, &pose), 50);
    }

    #[test]
    fn cannot_practise_on_test_maps() {
        assert!(
            practice(Path::new("."), &["a13", "7", "[]"].map(String::from))
                .unwrap_err()
                .to_string()
                .contains("training map")
        );
    }
}
