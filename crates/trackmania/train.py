"""CPU behaviour cloning for the Rust A01 example. Requires NumPy."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "local/a01"
NEUTRAL = np.zeros(256, dtype=np.float32)


def lap(index):
    samples = np.fromfile(ROOT / f"ghost-{index}.samples", np.uint8).reshape(-1, 801)
    keys = ((samples[:, :1] & [1, 2, 4, 8]) != 0).astype(np.float32)
    now = samples[:, 1:].reshape(-1, 20, 40).astype(np.float32) / 64
    # Repeat the spawn image until five frame intervals have passed.
    previous = now[np.maximum(np.arange(len(now)) - 5, 0)]
    return np.stack([now, now - previous], axis=1), keys


def patches(images):
    # Valid 4x4 convolution, stride two. Order matches imitation.rs.
    windows = np.lib.stride_tricks.sliding_window_view(images, (4, 4), axis=(2, 3))
    return windows[:, :, ::2, ::2].transpose(0, 2, 3, 1, 4, 5).reshape(-1, 171, 32)


def initialize(rng):
    def weights(n, m):
        return rng.normal(0, (2 / n) ** 0.5, (n, m)).astype(np.float32)

    def bias(n):
        return np.zeros(n, dtype=np.float32)

    return [weights(32, 8), bias(8), weights(171 * 8 + 256, 32), bias(32),
            weights(32, 4), bias(4)]


def forward(params, x):
    conv, b, dense, c, out, d = params
    features = np.maximum(x @ conv + b, 0).reshape(len(x), -1)
    joined = np.concatenate([features, np.broadcast_to(NEUTRAL, (len(x), 256))], axis=1)
    hidden = np.maximum(joined @ dense + c, 0)
    logits = hidden @ out + d
    return joined, hidden, logits


def gradients(params, x, y):
    joined, hidden, logits = forward(params, x)
    # Independent binary cross entropy for each held key.
    error = (1 / (1 + np.exp(-logits)) - y) / len(y)
    dh = (error @ params[4].T) * (hidden > 0)
    df = (dh @ params[2].T) * (joined > 0)
    dc = df[:, :-256].reshape(-1, 8)
    return [x.reshape(-1, 32).T @ dc, dc.sum(0), joined.T @ dh, dh.sum(0),
            hidden.T @ error, error.sum(0)]


def train(x, y, rng, epochs):
    params = initialize(rng)
    # Adam moments per weight.
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            step += 1
            batch = order[start:start + 128]
            grads = gradients(params, x[batch], y[batch])
            for p, m, v, g in zip(params, first, second, grads):
                m[:] = 0.9 * m + 0.1 * g
                v[:] = 0.999 * v + 0.001 * g * g
                p -= 0.001 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return params


def report(name, logits, y):
    pred = logits > 0
    correct = (pred == y).all(axis=1)
    turns = y[:, 2:].any(axis=1)
    loss = (np.logaddexp(0, logits) - y * logits).sum(axis=1).mean()
    print(f"{name} n={len(y)} BCE={loss:.3f} exact={correct.mean():.1%} "
          f"exact on turns={correct[turns].mean():.1%}")


def predict(params, images):
    original = forward(params, patches(images))[2]
    flipped = forward(params, patches(images[:, :, :, ::-1]))[2]
    return (original + flipped[:, [0, 1, 3, 2]]) / 2


def main():
    images, keys = zip(*(lap(i) for i in (0, 1, 3)))
    images, keys = np.concatenate(images), np.concatenate(keys)
    x = patches(np.concatenate([images, images[:, :, :, ::-1]]))
    y = np.concatenate([keys, keys[:, [0, 1, 3, 2]]])
    params = train(x, y, np.random.default_rng(42), 12)
    report("train", predict(params, images), keys)
    validation, labels = lap(2)
    prior = keys.mean(0).clip(1e-5, 1 - 1e-5)
    report("constant on ghost 2", np.log(prior / (1 - prior)), labels)
    logits = predict(params, validation)
    report("CNN on ghost 2", logits, labels)
    # Embed one training pair and its raw logits for the Rust loader.
    data = dict(weights=[p.ravel().tolist() for p in params],
                check=(images[125:131:5, 0] * 64).astype(int).ravel().tolist(),
                logits=forward(params, x[130:131])[2][0].tolist())
    (ROOT / "cnn.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
