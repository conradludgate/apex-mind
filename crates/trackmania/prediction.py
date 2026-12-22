"""Fit a visual forecast on the frozen teacher, then train a reactive student."""
import argparse
import json
from pathlib import Path

import numpy as np

import frequency
import internalise
import manoeuvres as moves
import train
import transformer

W = moves.WINDOW
HORIZONS = np.array([W, W + W // 2, 2 * W])


def pool(mask):
    return mask.reshape(*mask.shape[:-2], 5, 4, 10, 4).mean((-1, -3))


def features(params, images, period):
    times = frequency.launches(len(images), period)
    screens = frequency.snapshots(images, times)
    flat = screens.reshape(len(screens), 2400)
    if period == 600:
        logits = transformer.forward(params, flat[None])[0][0]
    else:
        logits = frequency.forward(params, flat, period)
    x = np.column_stack([logits[:, :60] / 10, pool(screens).reshape(-1, 150),
                         np.ones(len(screens), np.float32)])
    return x, logits[:, :60].reshape(-1, 15, 4)


def pairs(params, paths, period):
    xs, ys = [], []
    for path in paths:
        images, _ = train.lap(path)
        for view in (images, images[:, :, :, ::-1]):
            x, _ = features(params, view, period)
            t = np.arange(0, (len(images) - 1) * 20 - 1200 + 1, period)
            xs.append(x[:len(t)])
            # Interpolate off-grid training targets only. Inputs always look back.
            i, remainder = np.divmod(t[:, None] + HORIZONS * 20, 20)
            road = pool(view[:, 0]).reshape(len(view), 50)
            a, b = road[i], road[(i+1).clip(max=len(view)-1)]
            ys.append((a + (b-a) * (remainder[..., None] / 20)).reshape(len(t), 150))
    return np.concatenate(xs).astype(float), np.concatenate(ys)


def forecast(x, head, count, period=600):
    anchors = np.clip(x @ head, 0, 1).reshape(-1, 3, 50)
    window, phase = np.divmod(np.arange(count) * 20, period)
    i, fraction = np.divmod(phase, 300)
    a = anchors[window, i]
    return a + (anchors[window, i + 1] - a) * (fraction[:, None] / 300)


def signals(params, head, images, period=600):
    x, plan = features(params, images, period)
    result = np.zeros((len(images), 256), np.float32)
    n = len(images) - W
    window, phase = np.divmod(np.arange(n) * 20, period)
    result[W:, :4] = np.tanh(plan[window, phase // 40] / 2)
    result[W:, 4:54] = pool(images[W:, 0]).reshape(n, 50) - forecast(x, head, n, period)
    return result


def delivered_metrics(params, head, paths, period):
    """Score the freshest available message on identical 50 Hz decision ticks."""
    squared, key_loss, count = 0., 0., 0
    for path in paths:
        images, keys = train.lap(path)
        delivered = signals(params, head, images, period)[W:]
        squared += np.square(delivered[:, 4:54], dtype=float).sum()
        p = np.clip((delivered[:, :4].astype(float) + 1) / 2, 1e-7, 1-1e-7)
        y = keys[W:]
        key_loss -= (y * np.log(p) + (1-y) * np.log1p(-p)).sum()
        count += len(y)
    return dict(frames=count, rmse=float(np.sqrt(squared / (count * 50))),
                key_bce=float(key_loss / count))


def load_teacher(path):
    data = json.loads(path.read_text())
    return [np.array(w, np.float32).reshape(p.shape) for w, p in
            zip(data["weights"], transformer.initialize(42), strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection_seed", type=int)
    parser.add_argument("results", type=Path)
    parser.add_argument("--hz", type=int, choices=frequency.RATES)
    args = parser.parse_args()
    period = 1000 // args.hz if args.hz else 600
    root = train.ROOT
    params = load_teacher(root / "direct.json")
    training, validation = moves.split(root)
    output = root
    if args.hz:
        output = root / f"frequency-{args.hz}"
        output.mkdir(exist_ok=True)
        params = frequency.adapt(params, training, output, period)
    x, y = pairs(params, training, period)
    head = np.linalg.solve(x.T @ x + (5 * 600 / period) * np.eye(x.shape[1]), x.T @ y).astype(np.float32)
    x, y = pairs(params, validation, period)
    for name, pred in [("persistence", np.tile(x[:, 60:110], 3)),
                       ("forecast", np.clip(x @ head, 0, 1))]:
        print(name, "validation RMSE by horizon", np.sqrt(
            np.mean((pred - y).reshape(-1, 3, 50)**2, axis=(0, 2))))
    paths = internalise.successes(root / "internalise" / str(args.collection_seed), args.results)
    laps = []
    for path in paths:
        images, keys = train.lap(path)
        for view, labels in [(images, keys), (images[:, :, :, ::-1], keys[:, [0, 1, 3, 2]])]:
            laps.append((view, labels, signals(params, head, view, period)))
    images, keys, vectors = map(np.concatenate, zip(*laps))

    def sample(ids, rng):
        batch = vectors[ids]
        batch[rng.random(len(ids)) < .4, 4:] = 0
        return batch

    for _, student in train.train(images, keys, np.random.default_rng(42), 12,
                                  ids=np.arange(len(keys)), vector_sampler=sample,
                                  strategy_dropout=0):
        pass
    train.save(output / "predictive.json", student, images, 1.5)
    # Check cross-language timing, signed differences and interpolation on a real lap.
    check = dict(weights=head.ravel().tolist(),
                 frames=(images[:61, 0] * 64).astype(int).ravel().tolist(),
                 signals=vectors[:61, :54].ravel().tolist())
    (output / "forecast.json").write_text(json.dumps(check, allow_nan=False))
    print(len(paths), "teacher finishes,", len(keys) // 2, "intentions before mirroring")


if __name__ == "__main__":
    main()
