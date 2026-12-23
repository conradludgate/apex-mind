//! Residual key logits from the hidden CNN features, one state per view.
use super::{RenderResult, linear};

#[derive(serde::Deserialize)]
pub(super) struct Gru {
    weights: [Vec<f32>; 4],
    check: Vec<f32>,
    expected: Vec<f32>,
}

impl Gru {
    pub fn validate(&self, width: usize) -> RenderResult<()> {
        if self.weights.each_ref().map(Vec::len) != [width * 384, 128 * 384, 384, 128 * 4]
            || self.check.len() != 16 * width
            || self.expected.len() != 16 * 4
        {
            return Err("unexpected GRU shape".into());
        }
        let mut state = [0.; 128];
        for (input, expected) in self
            .check
            .chunks_exact(width)
            .zip(self.expected.as_chunks::<4>().0)
        {
            let logits = self.step(input, &mut state);
            if logits
                .iter()
                .zip(expected)
                .any(|(a, b)| !a.is_finite() || (a - b).abs() > 0.0001)
            {
                return Err("recurrent prediction disagrees with trainer".into());
            }
        }
        Ok(())
    }

    pub fn step(&self, input: &[f32], state: &mut [f32; 128]) -> [f32; 4] {
        project::<128, 384, 4>(&self.weights, input, state)
    }
}

pub(super) fn project<const H: usize, const G: usize, const O: usize>(
    weights: &[Vec<f32>; 4],
    input: &[f32],
    state: &mut [f32; H],
) -> [f32; O] {
    assert_eq!(G, 3 * H);
    let [w, u, b, out] = weights;
    let x = linear::<G>(input, w, b);
    let a = linear::<G>(state, u, &[0.; G]);
    let gate = |i: usize| 1. / (1. + (-(x[i] + a[i])).exp());
    for (i, h) in state.iter_mut().enumerate() {
        let z = gate(i + H);
        let n = (x[i + 2 * H] + gate(i) * a[i + 2 * H]).tanh();
        *h = z * *h + (1. - z) * n;
    }
    linear(state, out, &[0.; O])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_retains_history_and_is_independent_per_view() {
        let mut model = Gru {
            weights: [
                vec![0.; 384],
                vec![0.; 128 * 384],
                vec![0.; 384],
                vec![0.; 128 * 4],
            ],
            check: vec![0.; 16],
            expected: vec![0.; 16 * 4],
        };
        model.weights[0][256] = 1.;
        model.weights[3][0] = 1.;
        model.validate(1).unwrap();
        let mut h = [0.; 128];
        let first = model.step(&[1.], &mut h);
        assert_eq!(first[0], 1_f32.tanh() / 2.);
        assert_eq!(model.step(&[0.], &mut h)[0], first[0] / 2.);
        assert_eq!(model.step(&[0.], &mut [0.; 128]), [0.; 4]);
        model.expected[4] = 1.;
        assert!(model.validate(1).is_err());
    }
}
