"""Causal experience features from observations, past actions and reward events."""
import numpy as np

import capacity
import train


def fit(episodes, width=32, steps=100):
    """Train a GRU to predict observation changes and discounted future return.

    Inputs are (frames, aligned past actions, returns) per episode. Use
    independent zero initial states and mask padding and terminal transitions.
    """
    rng = np.random.default_rng(3716)
    pixels = episodes[0][0].shape[1]
    inputs = pixels + episodes[0][1].shape[1]
    shape = (max(len(x) for x, _, _ in episodes), len(episodes))
    x = np.zeros((*shape, inputs), np.float32)
    target = np.zeros((*shape, pixels + 1), np.float32)
    mask = np.zeros_like(target)
    for i, (frames, actions, returns) in enumerate(episodes):
        n = len(frames)
        x[:n, i] = np.column_stack((frames, actions))
        target[:n-1, i, :-1] = np.diff(frames, axis=0)
        target[:n, i, -1] = returns
        mask[:n-1, i, :-1] = 1 / pixels
        mask[:n, i, -1] = 1
    weights = [rng.normal(0, n**-.5, (n, 3 * width)).astype(np.float32)
               for n in (inputs, width)]
    weights.extend([np.zeros(3 * width, np.float32),
                    np.zeros((width, pixels + 1), np.float32)])
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    for step in range(1, steps + 1):
        predictions, cache = capacity.gru(weights, x)
        error = (predictions - target) * mask / mask[..., -1].sum()
        _, gradients = capacity.gru_backward(weights, x, cache, error)
        train.adam(weights, first, second, gradients, step, .004)
    return weights


def observe(weights, frames, actions):
    """Return state, innovation and value at each time, without future inputs."""
    inputs = np.column_stack((frames, actions))[:, None, :]
    output, cache = capacity.gru(weights, inputs)
    state = np.stack([step[-1][0] for step in cache])
    errors = np.zeros_like(frames)
    errors[1:] = np.diff(frames, axis=0) - output[:-1, 0, :-1]
    return state, errors, output[:, 0, -1]


def features(weights, frames, actions, start, length=8, history=4):
    if start < max(1, history) or start + length > len(frames):
        raise ValueError("incomplete experience window")
    end = start + length
    state, errors, estimates = observe(weights, frames[:end], actions[:end])
    window = frames[start:end]
    return dict(visual=np.r_[window.mean(axis=0), window[-1] - window[0]],
                actions=actions[start-history:end].ravel(),
                memory=state[start:end].ravel(),
                errors=errors[start:end].ravel(),
                value=np.diff(estimates[start-1:end]))


def combine(records, names):
    """Give each modality equal total variance regardless of its dimension."""
    blocks = []
    for name in names:
        block = np.stack([record[name] for record in records]).astype(float)
        block -= block.mean(axis=0)
        blocks.append(block / max(np.linalg.norm(block), 1e-12))
    return np.column_stack(blocks)
