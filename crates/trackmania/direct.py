"""Train the conscious keyboard controller from demonstrations, without a System One checkpoint."""
import json

import numpy as np

import manoeuvres as moves
import planner
import train
import transformer


def targets(keys):
    # Each decision predicts 15 pairs of 20 ms key states in the next window.
    # Replay samples already account for the motor delay.
    future = keys[moves.WINDOW:]
    n = (len(future) + moves.WINDOW - 1) // moves.WINDOW
    y = np.zeros((n, 16, 2, 4), np.float32)
    weight = np.zeros_like(y)
    j = np.arange(len(future))
    slots = j // moves.WINDOW, (j % moves.WINDOW) // 2, j % 2
    y[slots] = future
    weight[slots] = 1
    counts = weight.sum(2)
    return (y.sum(2) / np.maximum(counts, 1)).reshape(n, 64), counts.reshape(n, 64)


def examples(paths):
    for path in paths:
        images, keys = train.lap(path)
        screens = planner.snapshots(images)
        for x, y in [(screens, keys), (screens[:, :, :, ::-1], keys[:, [0, 1, 3, 2]])]:
            yield x.reshape(len(x), 2400), *targets(y)


def fit(laps, params=None, *, epochs=20, rate=.0005, age_scale=1.):
    if params is None:
        params = transformer.initialize(42)
    rng = np.random.default_rng(42)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(laps))
        for start in range(0, len(order), 8):
            batch = [laps[j] for j in order[start:start+8]]
            length = max(len(x) for x, _, _ in batch)
            x = np.zeros((len(batch), length, 2400), np.float32)
            y = np.zeros((*x.shape[:2], 64), np.float32)
            count = np.zeros_like(y)
            for i, (screens, labels, weights) in enumerate(batch):
                n = len(screens)
                x[i, :n], y[i, :n], count[i, :n] = screens, labels, weights
            logits, state = transformer.forward(params, x, age_scale)
            error = (1 / (1 + np.exp(-logits)) - y) * count / count.sum()
            grads = transformer.backward(params, x, state, error)
            step += 1
            for p, m, v, g in zip(params, first, second, grads, strict=True):
                m[:] = .9 * m + .1 * g
                v[:] = .999 * v + .001 * g * g
                p -= rate * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
    return params


def main():
    training, _ = moves.split(train.ROOT)
    laps = list(examples(training))
    params = fit(laps)
    check = laps[0][0][:5]
    data = dict(weights=[w.ravel().tolist() for w in params],
                check=(check.ravel()*64).astype(int).tolist(),
                logits=transformer.forward(params, check[None])[0].ravel().tolist())
    (train.ROOT / "direct.json").write_text(json.dumps(data, allow_nan=False))
    print(len(training), "training laps")


if __name__ == "__main__":
    main()
