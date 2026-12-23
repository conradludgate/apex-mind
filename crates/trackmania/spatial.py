"""Full-resolution RGB trunk with explicit channels for motor and planner."""
import numpy as np

import adapt
import shared
import together


def initialize():
    rng = np.random.default_rng(8329)
    return [rng.normal(0, (2/27)**.5, (27, 32)).astype(np.float32), np.zeros(32, np.float32),
            rng.normal(0, .25, (32, 32)).astype(np.float32), np.zeros(32, np.float32),
            rng.normal(0, .25, (32, 4)).astype(np.float32), np.full(4, -1., np.float32)]


def expand(params, moments):
    # A repeated single-channel input reproduces the original function.
    for group in (params, *moments):
        for i, frames in ((0, 2), (12, 3)):
            w = group[i]
            expanded = np.repeat(w.reshape(frames, 1, -1, w.shape[1]), 4, axis=1)
            group[i] = expanded.reshape(-1, w.shape[1]) / (4 if group is params else 1)


def patches(rgb):
    x = rgb.reshape(-1, 20, 40, 3).astype(np.float32) / 255 - .5
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return windows.transpose(0, 1, 2, 4, 5, 3).reshape(-1, 27)


def encode(params, rgb):
    kernel, bias, hidden, shift, output, offset = params
    x = patches(rgb)
    h = np.maximum(0, x @ kernel + bias)
    z = np.maximum(0, h @ hidden + shift)
    y = 1 / (1 + np.exp(-(z @ output + offset)))
    return y.reshape(-1, 20, 40, 4).transpose(0, 3, 1, 2), (x, h, z, y)


def backward(params, cache, error):
    x, h, z, y = cache
    dy = error.transpose(0, 2, 3, 1).reshape(-1, 4) * y * (1 - y)
    dz = (dy @ params[4].T) * (z > 0)
    dh = (dz @ params[2].T) * (h > 0)
    return [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0), z.T @ dy, dy.sum(0)]


def export(params, planner, name):
    check = np.random.default_rng(841).integers(0, 256, (1, 2400), dtype=np.uint8)
    cnn = dict(zip(("kernel", "bias", "hidden", "shift", "output", "offset"),
                   [p.tolist() for p in params[-6:]], strict=True))
    cnn.update(check=check[0].tolist(), expected=shared.quantize(encode(params[-6:], check)[0]).ravel().tolist())
    together.export(name, params[:-7], trust=params[-7].tolist(), world=planner.export(), spatial=cnn)


def average_inputs(params):
    """Tie the downstream weights without changing the response to repeated planes."""
    averaged = params.copy()
    for i, frames in ((0, 2), (12, 3)):
        w = params[i].reshape(frames, 4, -1)
        averaged[i] = np.repeat(w.mean(1, keepdims=True), 4, axis=1).reshape(params[i].shape)
    return averaged


def ablate(pool, step):
    state, _, _, _, planner = shared.restore(SPATIAL)
    if state[0] != step:
        raise ValueError("shared policy changed")
    export(average_inputs(state[1]), planner, "spatial-mean")
    adapt.evaluate(pool, "spatial-mean", step, SPATIAL.report)


SPATIAL = shared.Encoder("spatial", 4, initialize, encode, backward, export, expand, ablate)


if __name__ == "__main__":
    shared.main(SPATIAL)
