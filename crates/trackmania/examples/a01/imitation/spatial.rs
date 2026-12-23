//! Explicit channel-major features. Spatial reflection preserves channel identity.
use super::RenderResult;

#[derive(serde::Deserialize)]
pub(super) struct Encoder {
    kernel: [[f32; 32]; 27],
    bias: [f32; 32],
    hidden: [[f32; 32]; 32],
    shift: [f32; 32],
    output: [[f32; 4]; 32],
    offset: [f32; 4],
    check: Vec<u8>,
    expected: Vec<u8>,
}

impl Encoder {
    pub fn validate(&self) -> RenderResult<()> {
        let input = self.check.as_slice().try_into()?;
        if self.expected.len() != 3200
            || self
                .encode(input)
                .iter()
                .zip(&self.expected)
                .any(|(a, b)| a.abs_diff(*b) > 1)
        {
            return Err("spatial CNN diverged from trainer".into());
        }
        Ok(())
    }

    pub fn encode(&self, input: &[u8; 2400]) -> [u8; 3200] {
        let mut features = [0; 3200];
        for i in 0..800 {
            let mut first = self.bias;
            for k in 0..9 {
                let y = i / 40 + k / 3;
                let x = i % 40 + k % 3;
                if !(1..=20).contains(&y) || !(1..=40).contains(&x) {
                    continue;
                }
                let start = ((y - 1) * 40 + x - 1) * 3;
                for c in 0..3 {
                    let v = f32::from(input[start + c]) / 255. - 0.5;
                    for (h, w) in first.iter_mut().zip(&self.kernel[k * 3 + c]) {
                        *h += v * w;
                    }
                }
            }
            let mut second = self.shift;
            for (v, w) in first.iter().zip(&self.hidden) {
                for (h, b) in second.iter_mut().zip(w) {
                    *h += v.max(0.) * b;
                }
            }
            let mut out = self.offset;
            for (v, w) in second.iter().zip(&self.output) {
                for (h, b) in out.iter_mut().zip(w) {
                    *h += v.max(0.) * b;
                }
            }
            for (c, v) in out.iter().enumerate() {
                features[c * 800 + i] = (64. / (1. + (-v).exp())).round() as u8;
            }
        }
        features
    }
}

pub fn summary(features: &[u8]) -> [u8; 800] {
    std::array::from_fn(|i| {
        let sum = (0..4)
            .map(|c| u16::from(features[c * 800 + i]))
            .sum::<u16>();
        ((sum + 2) / 4) as u8
    })
}

pub fn flip(frame: &mut [u8]) {
    for row in frame.as_chunks_mut::<40>().0 {
        row.reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_changes_only_horizontal_position() {
        let mut frame = [0; 3200];
        for c in 0..4 {
            frame[c * 800 + 41] = (c + 1) as u8;
        }
        let original = frame;
        flip(&mut frame);
        for c in 0..4 {
            assert_eq!(frame[c * 800 + 78], (c + 1) as u8);
        }
        assert_eq!(summary(&frame)[78], 3);
        flip(&mut frame);
        assert_eq!(frame, original);
    }

    #[test]
    fn convolution_respects_padding_and_channel_order() {
        let mut model = Encoder {
            kernel: [[0.; 32]; 27],
            bias: [0.; 32],
            hidden: [[0.; 32]; 32],
            shift: [0.; 32],
            output: [[0.; 4]; 32],
            offset: [0.; 4],
            check: vec![0; 2400],
            expected: vec![32; 3200],
        };
        // Read the blue component of the left neighbour.
        model.kernel[11][0] = 2.;
        model.hidden[0][1] = 1.;
        model.output[1][3] = 4.;
        model.validate().unwrap();
        model.check[2] = 255;
        model.check[39 * 3 + 2] = 255;
        assert!(model.validate().is_err());
        model.expected[2401] = 63;
        model.validate().unwrap();
    }
}
