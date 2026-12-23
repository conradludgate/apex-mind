//! Visual servoing against a successful drive. All measurements come from pixels.
use super::{Path, RenderResult, fs, taps};
const W: usize = 80;
const H: usize = 45;
const SIZE: usize = W * H;

pub fn view(pixels: &[u8]) -> Vec<u8> {
    debug_assert_eq!(pixels.len(), SIZE * 16 * 4);
    let mut out = vec![0; SIZE];
    for (i, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
        if crate::policy::asphalt(pixel) {
            out[i / (W * 16) * W + i % (W * 4) / 4] += 1;
        }
    }
    out
}

fn sample(frame: &[u8], x: f32, y: f32) -> f32 {
    let i = x as usize + W * y as usize;
    let dx = x.fract();
    let dy = y.fract();
    let row = |j: usize| frame[j] as f32 * (1. - dx) + frame[j + 1] as f32 * dx;
    row(i) * (1. - dy) + row(i + W) * dy
}

pub struct Guide {
    frames: Vec<u8>,
    plan: Vec<f32>,
    bias: Vec<f32>,
    state: [f32; 3],
    rate: f32,
    turn: f32,
    residual: f32,
    weights: [f32; 5],
}

impl Guide {
    pub fn load(path: &Path, weights: [f32; 5]) -> RenderResult<Self> {
        if weights.iter().any(|x| !x.is_finite() || x.abs() > 20.) {
            return Err("invalid feedback weights".into());
        }
        Self::from_frames(fs::read(path)?, weights)
    }

    fn from_frames(frames: Vec<u8>, weights: [f32; 5]) -> RenderResult<Self> {
        if !frames.len().is_multiple_of(SIZE + 1) || frames.len() < (SIZE + 1) * 100 {
            return Err("invalid practice trajectory".into());
        }
        let plan: Vec<_> = frames
            .as_chunks::<{ SIZE + 1 }>()
            .0
            .iter()
            .map(|r| match r[SIZE] & 12 {
                4 => -1.,
                8 => 1.,
                _ => 0.,
            })
            .collect();
        let margin: Vec<f32> = frames
            .as_chunks::<{ SIZE + 1 }>()
            .0
            .iter()
            .map(|frame| {
                let mut side = 0.;
                for y in 33..40 {
                    for x in 3..9 {
                        side += frame[y * W + 40 + x] as f32 - frame[y * W + 39 - x] as f32;
                    }
                }
                side / (16. * 42.)
            })
            .collect();
        let bias = (0..margin.len())
            .map(|i| {
                let range = i..(i + 45).min(margin.len());
                margin[range.clone()].iter().sum::<f32>() / range.len() as f32
            })
            .collect();
        Ok(Self {
            bias,
            frames,
            plan,
            state: [0.; 3],
            rate: 1.,
            turn: 0.,
            residual: 0.,
            weights,
        })
    }

    fn frame(&self, i: usize) -> &[u8] {
        &self.frames[i * (SIZE + 1)..][..SIZE]
    }

    fn align(&mut self, now: &[u8]) {
        // Fit lateral shift, yaw (units of 0.02 radians), and time in
        // reference frames. Approximate the visible road by a ground plane.
        let predicted = self.state[2] + self.rate;
        let end = self.plan.len() as f32 - 3.;
        self.state[2] = predicted.clamp(1., end);
        for _ in 0..3 {
            let [side, yaw, time] = self.state;
            let i = time.round() as usize;
            let (a, b, c) = (self.frame(i - 1), self.frame(i), self.frame(i + 1));
            let mut m = [[0f32; 4]; 3];
            for y in (1..H - 1).step_by(2) {
                // Linearise the elevated camera projection in 80 x 45
                // coordinates about the car centre (39.5, 36.2).
                let z = 36.2 - y as f32;
                let scale = 1.54 - 0.0335 * z;
                for x in (1..W - 1).step_by(2) {
                    // Exclude the car and its shadow, which remain centred
                    // in the camera regardless of errors in the driving line.
                    if (30..43).contains(&y) && (31..49).contains(&x) {
                        continue;
                    }
                    let u = x as f32 - 39.5;
                    let tx = (z + 0.0186 * u * u) * 0.02;
                    let ty = u * (1. - 0.0186 * z) * 0.02;
                    let px = x as f32 + scale * side + tx * yaw;
                    let py = y as f32 + ty * yaw;
                    if !(1.0..(W - 2) as f32).contains(&px) || !(1.0..(H - 2) as f32).contains(&py)
                    {
                        continue;
                    }
                    let dt = (sample(c, px, py) - sample(a, px, py)) * 0.5;
                    let error = now[y * W + x] as f32 - sample(b, px, py) - (time - i as f32) * dt;
                    let dx = (sample(b, px + 1., py) - sample(b, px - 1., py)) * 0.5;
                    let dy = (sample(b, px, py + 1.) - sample(b, px, py - 1.)) * 0.5;
                    let row = [scale * dx, tx * dx + ty * dy, dt, error];
                    for j in 0..3 {
                        for k in j..4 {
                            m[j][k] += row[j] * row[k];
                        }
                    }
                }
            }
            // Regularise the normal equations when the road has few visible edges.
            for j in 0..3 {
                m[j][j] += [220., 65., 75.][j];
                let row = m[j];
                for (k, other) in m.iter_mut().enumerate().skip(j + 1) {
                    other[j] = row[k];
                }
            }
            for j in 0..3 {
                let pivot = m[j];
                for (k, row) in m.iter_mut().enumerate() {
                    if k == j {
                        continue;
                    }
                    let factor = row[j] / pivot[j];
                    for (v, p) in row.iter_mut().zip(pivot).skip(j) {
                        *v -= factor * p;
                    }
                }
            }
            for (j, r) in m.iter().enumerate() {
                self.state[j] += 0.8 * (r[3] / r[j]).clamp(-1., 1.);
            }
            self.state[0] = self.state[0].clamp(-10., 10.);
            self.state[1] = self.state[1].clamp(-25., 25.);
            self.state[2] = self.state[2].clamp(1., end);
        }
        self.rate = (self.rate + 0.04 * (self.state[2] - predicted)).clamp(0.25, 1.5);
    }

    pub fn keys(&mut self, ms: usize, pixels: &[u8]) -> u8 {
        let last = self.state[1];
        self.align(&view(pixels));
        if ms < 2000 {
            self.state[2] = self.state[2].clamp(ms as f32 / 20., ms as f32 / 20. + 18.);
            self.rate = 1.;
        }
        self.turn += 0.25 * (self.state[1] - last - self.turn);
        if ms < 600 {
            return 1;
        }
        let [side, yaw, phase] = self.state;
        let [lateral, heading, damping, lead, clearance] = self.weights;
        let side = side - clearance * self.bias[phase as usize];

        let intended = self.plan[((phase + lead).round() as usize).min(self.plan.len() - 1)];
        let steer = intended - lateral * side - heading * (yaw + damping * self.turn);
        let pedals = self.frames[phase as usize * (SIZE + 1) + SIZE] & 3;
        pedals | taps([0., 0., 0., steer], 1., &mut self.residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_preserves_braking_and_ignores_central_occlusion() {
        let mut frames = vec![0; (SIZE + 1) * 120];
        for row in frames.as_chunks_mut::<{ SIZE + 1 }>().0 {
            row[SIZE] = 2 | 8;
            for y in 33..40 {
                row[y * W + 38..y * W + 42].fill(16);
            }
        }
        let mut guide = Guide::from_frames(frames, [1.; 5]).unwrap();
        let pixels = vec![0; SIZE * 64];
        assert_eq!(guide.keys(600, &pixels), 2 | 8);
        assert_eq!(guide.state[..2], [0., 0.]);
    }

    #[test]
    fn incomplete_reference_is_rejected() {
        assert!(Guide::from_frames(vec![0; SIZE * 100], [0.; 5]).is_err());
        assert!(Guide::from_frames(vec![], [0.; 5]).is_err());
    }

    #[test]
    fn featureless_road_keeps_phase_bounded_and_follows_steering() {
        let mut frames = vec![0; (SIZE + 1) * 100];
        for row in frames.as_chunks_mut::<{ SIZE + 1 }>().0 {
            row[SIZE] = 5;
        }
        let mut guide = Guide::from_frames(frames, [0.; 5]).unwrap();
        let pixels = vec![0; SIZE * 64];
        assert_eq!(guide.keys(0, &pixels), 1);
        for ms in (600..3000).step_by(20) {
            assert_eq!(guide.keys(ms, &pixels), 5);
            assert!(guide.state.iter().all(|v| v.is_finite()));
        }
    }
}
