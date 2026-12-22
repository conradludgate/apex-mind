//! System One sees only the current RGBA image and its own steering history.
use super::WIDTH;

const GAS: u8 = 1;
const LEFT: u8 = 4;
const RIGHT: u8 = 8;

#[derive(Default)]
pub struct Driver {
    error: f32,
    residual: f32,
}

// The synthetic asphalt is cool grey, including some variation from fog.
pub(super) fn asphalt(pixel: &[u8]) -> bool {
    let [r, g, b] = [pixel[0] as i32, pixel[1] as i32, pixel[2] as i32];
    (65..120).contains(&r) && (1..=9).contains(&(g - r)) && (3..=13).contains(&(b - g))
}

// Follow contiguous runs up the image. Prefer wide runs near the last
// centre so an adjacent piece of road is less likely to steal the turn.
fn aim(pixels: &[u8]) -> f32 {
    const WIDTH_PX: usize = WIDTH as usize;
    let mut x = WIDTH_PX / 2;
    let mut sum = 0.;
    let mut weight = 0.;
    for y in (8..=82).rev() {
        let mut left = 0;
        let mut best = 0;
        let mut center = x;
        for i in 0..=WIDTH_PX {
            if i == WIDTH_PX || !asphalt(&pixels[(WIDTH_PX * y + i) * 4..]) {
                let width = i - left;
                let mid = (i + left) / 2;
                let score = width.saturating_sub(mid.abs_diff(x) / 2);
                if width > 14 && score > best {
                    best = score;
                    center = mid;
                }
                left = i + 1;
            }
        }
        if best > 0 {
            x = center;
            // Bias the target towards the upcoming bend.
            let w = if y < 24 {
                6.
            } else if y < 51 {
                1.
            } else {
                0.25
            };
            sum += (x as f32 - WIDTH as f32 / 2.) * w;
            weight += w;
        }
    }
    if weight > 0. { sum / weight } else { 0. }
}

impl Driver {
    pub fn keys(&mut self, pixels: &[u8]) -> u8 {
        // Extrapolate the smoothed offset six frames to counter steering lag.
        let prev = self.error;
        self.error += (aim(pixels) - self.error) * 0.45;
        let target = self.error + 6. * (self.error - prev);
        // Convert fractional demand to key taps. Limit carry after a hard turn.
        self.residual = (self.residual * 0.95 + target * 0.026).clamp(-1.5, 1.5);
        if self.residual > 0.5 {
            self.residual -= 1.;
            GAS | RIGHT
        } else if self.residual < -0.5 {
            self.residual += 1.;
            GAS | LEFT
        } else {
            GAS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn follows_visible_road() {
        for (center, expected) in [(110, GAS | LEFT), (160, GAS), (210, GAS | RIGHT)] {
            let mut frame = vec![0; (WIDTH * super::super::HEIGHT * 4) as usize];
            for row in frame.chunks_exact_mut(WIDTH as usize * 4) {
                for pixel in row[(center - 40) * 4..(center + 40) * 4].chunks_exact_mut(4) {
                    pixel.copy_from_slice(&[80, 87, 100, 255]);
                }
            }
            assert_eq!(Driver::default().keys(&frame), expected);
        }
    }
}
