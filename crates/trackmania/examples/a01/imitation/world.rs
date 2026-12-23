//! Compare a fresh intention with a blend of it and a recalled intention.
//! Only the visual key and previous message are needed at inference.
use super::RenderResult;

#[derive(serde::Deserialize)]
pub(super) struct World {
    episodes: Vec<Vec<f32>>,
    dynamics: Vec<Vec<f32>>,
    value: [f32; 32],
}

impl World {
    pub fn validate(&self) -> RenderResult<()> {
        if self.episodes.len() > 1024
            || self.episodes.iter().any(|r| r.len() != 64)
            || self.dynamics.len() != 97
            || self.dynamics.iter().any(|r| r.len() != 32)
        {
            return Err("invalid world model".into());
        }
        Ok(())
    }

    fn score(&self, view: &[f32; 32], intention: &[f32]) -> f32 {
        let mut future = *view;
        for i in 0..32 {
            for (j, x) in future.iter_mut().enumerate() {
                *x += view[i] * self.dynamics[i][j]
                    + intention[i] * self.dynamics[32 + i][j]
                    + view[i] * intention[i] * self.dynamics[64 + i][j];
            }
        }
        future
            .iter()
            .enumerate()
            .map(|(j, x)| (x + self.dynamics[96][j]).clamp(0., 1.) * self.value[j])
            .sum()
    }

    pub fn choose(&self, frame: &[u8; 800], output: &mut [f32; 64]) {
        let mut view = [0.; 32];
        for (i, &v) in frame.iter().enumerate() {
            view[i / 200 * 8 + i % 40 / 5] += v as f32;
        }
        for v in &mut view {
            *v /= 1600.;
        }
        let mut best = f32::INFINITY;
        let mut recall = None;
        for row in &self.episodes {
            let d: f32 = view.iter().zip(row).map(|(a, b)| (a - b).powi(2)).sum();
            if d < best {
                best = d;
                recall = Some(row);
            }
        }
        if let Some(row) = recall {
            let alternative: [f32; 32] =
                std::array::from_fn(|i| 0.65 * output[i] + 0.35 * row[32 + i]);
            if self.score(&view, &alternative) > self.score(&view, output) + 0.0001 {
                output[..32].copy_from_slice(&alternative);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alternative_must_improve_predicted_value() {
        let mut model = World {
            episodes: vec![vec![1.; 64], vec![0.; 64]],
            dynamics: vec![vec![0.; 32]; 97],
            value: [0.; 32],
        };
        model.episodes[1][32] = 0.5;
        model.dynamics[32][0] = 1.;
        let mut message = [0.; 64];
        model.choose(&[0; 800], &mut message);
        assert_eq!(message[0], 0.);
        model.value[0] = 1.;
        model.choose(&[0; 800], &mut message);
        assert_eq!(message[0], 0.175);
        assert_eq!(message[1], 0.);
    }
}
