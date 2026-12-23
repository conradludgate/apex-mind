//! Shared RGB features for both the recurrent motor policy and the transformer.
use super::{RenderResult, WIDTH};

pub fn rgb(pixels: &[u8]) -> [u8; 2400] {
    let mut sums = [0u16; 2400];
    for (i, pixel) in pixels
        .as_chunks::<4>()
        .0
        .iter()
        .take(160 * WIDTH as usize)
        .enumerate()
    {
        let cell = (i / WIDTH as usize / 8 * 40 + i % WIDTH as usize / 8) * 3;
        for c in 0..3 {
            sums[cell + c] += u16::from(pixel[c]);
        }
    }
    sums.map(|s| ((s + 32) / 64) as u8)
}

#[derive(serde::Deserialize)]
pub(super) struct Encoder {
    kernel: [[f32; 16]; 12],
    bias: [f32; 16],
    pointwise: [[f32; 4]; 16],
    offset: [f32; 4],
    check: Vec<u8>,
    expected: Vec<u8>,
}

impl Encoder {
    pub fn validate(&self) -> RenderResult<()> {
        let input = self.check.as_slice().try_into()?;
        if self.expected.len() != 800
            || self
                .encode(input)
                .iter()
                .zip(&self.expected)
                .any(|(a, b)| a.abs_diff(*b) > 1)
        {
            return Err("shared encoder disagrees with trainer".into());
        }
        Ok(())
    }

    pub fn encode(&self, input: &[u8; 2400]) -> [u8; 800] {
        let mut features = [0; 800];
        for y in 0..10 {
            for x in 0..20 {
                let mut h = self.bias;
                let start = 2 * y * 40 + 2 * x;
                for (i, w) in self.kernel.iter().enumerate() {
                    let v = f32::from(input[start * 3 + i / 6 * 120 + i % 6]) / 255. - 0.5;
                    for (a, b) in h.iter_mut().zip(w) {
                        *a += v * b;
                    }
                }
                let mut out = self.offset;
                for (v, w) in h.iter().zip(self.pointwise) {
                    for (a, b) in out.iter_mut().zip(w) {
                        *a += v.max(0.) * b;
                    }
                }
                // Pack four channels into each 2x2 tile of the existing interface.
                for (i, v) in out.iter().enumerate() {
                    features[start + i / 2 * 40 + i % 2] = (64. / (1. + (-v).exp())).round() as u8;
                }
            }
        }
        features
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_keeps_channel_order_and_averages_only_the_visible_crop() {
        let mut pixels = vec![255; WIDTH as usize * 180 * 4];
        pixels[..WIDTH as usize * 160 * 4].fill(0);
        for row in pixels.as_chunks_mut::<1280>().0.iter_mut().take(8) {
            for p in row[32..64].as_chunks_mut::<4>().0 {
                p.copy_from_slice(&[17, 75, 190, 255]);
            }
        }
        let input = rgb(&pixels);
        assert_eq!(&input[..6], &[0, 0, 0, 17, 75, 190]);
        assert!(input[6..].iter().all(|&x| x == 0));
    }

    #[test]
    fn convolution_and_feature_packing_keep_tile_boundaries() {
        let mut model = Encoder {
            kernel: [[0.; 16]; 12],
            bias: [0.; 16],
            pointwise: [[0.; 4]; 16],
            offset: [0.; 4],
            check: vec![0; 2400],
            expected: vec![32; 800],
        };
        model.kernel[11][3] = 2.;
        model.pointwise[3][2] = 4.;
        model.validate().unwrap();
        model.check[(40 + 1) * 3 + 2] = 255;
        assert!(model.validate().is_err());
        let mut expected = [32; 800];
        expected[40] = 63;
        assert_eq!(
            model.encode(model.check.as_slice().try_into().unwrap()),
            expected
        );
    }
}
