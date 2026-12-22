"""Run with python3 crates/trackmania/test_train.py. No game assets required."""
import unittest

import numpy as np

import train


class TrainingTests(unittest.TestCase):
    def test_gradient_and_neutral_strategy(self):
        rng = np.random.default_rng(5)
        params = [p.astype(float) for p in train.initialize(rng)]
        x = train.patches(rng.random((3, 2, 20, 40)))
        y = rng.integers(0, 2, size=(3, 4))
        gradients = train.gradients(params, x, y)
        self.assertFalse(gradients[2][-256:].any())

        def loss():
            logits = train.forward(params, x)[2]
            return (np.logaddexp(0, logits) - y * logits).sum() / len(y)

        for p, g in zip(params, gradients):
            i = np.argmax(abs(g))
            value = p.flat[i]
            p.flat[i] = value + 1e-6
            above = loss()
            p.flat[i] = value - 1e-6
            below = loss()
            p.flat[i] = value
            self.assertAlmostEqual((above - below) / 2e-6, g.flat[i], places=6)

    def test_mirroring_swaps_steering(self):
        rng = np.random.default_rng(7)
        params = train.initialize(rng)
        image = rng.random((1, 2, 20, 40))
        original = train.predict(params, image)
        flipped = train.predict(params, image[:, :, :, ::-1])
        np.testing.assert_allclose(original, flipped[:, [0, 1, 3, 2]])


if __name__ == "__main__":
    unittest.main()
