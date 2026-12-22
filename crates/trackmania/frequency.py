"""Fine-tune the keyboard transformer at each publication rate."""
import json

import numpy as np

import direct
import train
import transformer

RATES = (2, 5, 10, 20, 50)
DELAY = 600
BLOCK = 6000


def launches(frames, period):
    # Include only requests that reach at least one System One decision.
    return np.arange(0, (frames - 1) * 20 - DELAY + 1, period)


def snapshots(images, times):
    indices = (times[:, None] - np.array([0, 300, 600])) // 20
    return images[np.maximum(indices, 0), 0]


def windows(keys, times, credit=None):
    # The first intention consuming an off-grid publication is rounded up.
    first = (times + DELAY + 19) // 20
    index = first[:, None] + np.arange(30)
    valid = index < len(keys)
    y = np.zeros((len(times), 16, 2, 4), np.float32)
    counts = np.zeros_like(y)
    safe = index.clip(max=len(keys)-1)
    mass = valid if credit is None else valid * credit[safe]
    y[:, :15] = (keys[safe] * mass[..., None]).reshape(-1, 15, 2, 4)
    counts[:, :15] = mass.reshape(-1, 15, 2, 1)
    weights = counts.sum(2)
    return (y.sum(2) / np.where(weights > 0, weights, 1)).reshape(-1, 64), weights.reshape(-1, 64)


def blocks(paths, period, credit=None):
    size = BLOCK // period
    for path in paths:
        images, keys = train.lap(path)
        times = launches(len(images), period)
        screens = snapshots(images, times)
        for view, actions in [(screens, keys), (screens[..., ::-1], keys[:, [0, 1, 3, 2]])]:
            y, weights = windows(actions, times, credit)
            for i in range(0, len(times), size):
                if not weights[i:i+size].any():
                    continue
                yield view[i:i+size].reshape(-1, 2400), y[i:i+size], weights[i:i+size]


def forward(params, screens, period):
    size = BLOCK // period
    return np.concatenate([transformer.forward(params, screens[None, i:i+size],
                                                period / DELAY)[0][0]
                           for i in range(0, len(screens), size)])


def adapt(params, training, output, period):
    chunks = list(blocks(training, period))
    params = direct.fit(chunks, params, epochs=4, rate=.0001, age_scale=period / DELAY)
    check = chunks[0][0][:5]
    data = dict(weights=[w.ravel().tolist() for w in params],
                check=(check.ravel()*64).astype(int).tolist(),
                logits=forward(params, check, period).ravel().tolist())
    (output / "direct.json").write_text(json.dumps(data, allow_nan=False))
    return params
