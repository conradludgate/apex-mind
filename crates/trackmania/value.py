"""Estimate future discounted feedback from regularly sampled observation vectors.

One episode contains causal observations, times and scalar feedback events.
The last observation is followed by a terminal state with zero continuation.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Episode:
    times: np.ndarray
    observations: np.ndarray
    events: list[tuple[int, float]]

    def __post_init__(self):
        if self.times.dtype.kind == "u":
            # A signed time difference is needed for exponential discounting.
            self.times = self.times.astype(np.float64)
        if (self.times.ndim != 1 or not len(self.times) or self.observations.ndim != 2
                or len(self.times) != len(self.observations) or np.any(np.diff(self.times) <= 0)
                or not np.isfinite(self.times).all() or not np.isfinite(self.observations).all()
                or not np.isfinite(self.events).all()):
            raise ValueError("invalid episode")

    def returns(self, horizon):
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError("expected a positive discount time")
        targets = np.zeros(len(self.times))
        for time, reward in self.events:
            before = self.times < time
            targets[before] += reward * np.exp((self.times[before] - time) / horizon)
        return targets.astype(np.float32)

    def bootstrap(self, start, steps, horizon, estimates):
        """Observed rewards up to each cutoff plus the discounted value there."""
        if not 0 <= start < len(self.times) or len(estimates) != len(self.times):
            raise ValueError("missing value estimate")
        actual = self.returns(horizon)
        results = []
        for step in steps:
            if step <= 0:
                raise ValueError("expected a future cutoff")
            i = start + step
            total = float(actual[start])
            if i < len(actual):
                # Replace the unobserved tail. Events exactly at the cutoff
                # are already earned and therefore remain in the prefix.
                total += np.exp((self.times[start] - self.times[i]) / horizon) * (
                    float(estimates[i]) - actual[i])
            results.append(total)
        return np.asarray(results)


class Value:
    """Small MLP trained by regression on episodic returns, independent of the game."""

    def __init__(self, width, seed):
        self.rng = np.random.default_rng(seed)
        w = self.rng.normal(0, (2 / width)**.5, (width, 64)).astype(np.float32)
        self.params = [w, np.zeros(64, np.float32), np.zeros(64, np.float32),
                       np.zeros(1, np.float32)]

    def predict(self, x):
        w, b, out, bias = self.params
        return np.maximum(x @ w + b, 0) @ out + bias

    def fit(self, episodes, horizon, epochs=20):
        # Retain weights across curriculum stages. Restart Adam at each stage.
        x = np.concatenate([ep.observations for ep in episodes])
        y = np.concatenate([ep.returns(horizon) for ep in episodes])
        self.fit_targets(x, y, epochs)

    def fit_targets(self, x, y, epochs):
        first, second = [[np.zeros_like(p) for p in self.params] for _ in range(2)]
        w, b, out, bias = self.params
        step = 0
        for _ in range(epochs):
            order = self.rng.permutation(len(y))
            for i in range(0, len(order), 256):
                idx = order[i:i+256]
                batch = x[idx]
                hidden = np.maximum(batch @ w + b, 0)
                residual = (hidden @ out + bias - y[idx]) / len(idx)
                dh = residual[:, None] * out * (hidden > 0)
                gradients = [batch.T @ dh, dh.sum(0), hidden.T @ residual, residual.sum()]
                step += 1
                for p, g, m, v in zip(self.params, gradients, first, second, strict=True):
                    m[:] = .9*m + .1*g
                    v[:] = .999*v + .001*g*g
                    p -= .001 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
