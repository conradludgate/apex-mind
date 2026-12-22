"""Fit a visual forecast on the frozen teacher, then train a reactive student."""
import argparse
import json
from pathlib import Path

import numpy as np

import internalise
import manoeuvres as moves
import planner
import train
import transformer

W = moves.WINDOW
HORIZONS = np.array([W, W + W // 2, 2 * W])


def pool(mask):
    return mask.reshape(*mask.shape[:-2], 5, 4, 10, 4).mean((-1, -3))


def features(params, images):
    screens = planner.snapshots(images)
    logits, _ = transformer.forward(params, screens.reshape(1, len(screens), 2400))
    # Ridge features include the planned keyboard sequence and recent road masks.
    x = np.column_stack([logits[0, :, :60] / 10, pool(screens).reshape(-1, 150),
                         np.ones(len(screens), np.float32)])
    return x, logits[0, :, :60].reshape(-1, 15, 4)


def pairs(params, paths):
    xs, ys = [], []
    for path in paths:
        images, _ = train.lap(path)
        for view in (images, images[:, :, :, ::-1]):
            x, _ = features(params, view)
            t = np.arange(0, len(images) - 2 * W, W)
            xs.append(x[:len(t)])
            ys.append(pool(view[t[:, None] + HORIZONS, 0]).reshape(len(t), 150))
    return np.concatenate(xs).astype(float), np.concatenate(ys)


def forecast(x, head, count):
    anchors = np.clip(x @ head, 0, 1).reshape(-1, 3, 50)
    window, phase = np.divmod(np.arange(count), W)
    i, fraction = np.divmod(phase, W // 2)
    a = anchors[window, i]
    return a + (anchors[window, i + 1] - a) * (fraction[:, None] / (W // 2))


def signals(params, head, images):
    x, plan = features(params, images)
    result = np.zeros((len(images), 256), np.float32)
    n = len(images) - W
    result[W:, :4] = np.tanh(plan.reshape(-1, 4)[np.arange(n) // 2] / 2)
    result[W:, 4:54] = pool(images[W:, 0]).reshape(n, 50) - forecast(x, head, n)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection_seed", type=int)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = train.ROOT
    data = json.loads((root / "direct.json").read_text())
    params = [np.array(w, np.float32).reshape(p.shape) for w, p in
              zip(data["weights"], transformer.initialize(42), strict=True)]
    training, validation = moves.split(root)
    x, y = pairs(params, training)
    head = np.linalg.solve(x.T @ x + 5 * np.eye(x.shape[1]), x.T @ y).astype(np.float32)
    x, y = pairs(params, validation)
    for name, pred in [("persistence", np.tile(x[:, 60:110], 3)),
                       ("forecast", np.clip(x @ head, 0, 1))]:
        print(name, "validation RMSE by horizon", np.sqrt(
            np.mean((pred - y).reshape(-1, 3, 50)**2, axis=(0, 2))))
    paths = internalise.successes(root / "internalise" / str(args.collection_seed), args.results)
    laps = []
    for path in paths:
        images, keys = train.lap(path)
        for view, labels in [(images, keys), (images[:, :, :, ::-1], keys[:, [0, 1, 3, 2]])]:
            laps.append((view, labels, signals(params, head, view)))
    images, keys, vectors = map(np.concatenate, zip(*laps))

    def sample(ids, rng):
        batch = vectors[ids]
        batch[rng.random(len(ids)) < .4, 4:] = 0
        return batch

    for _, student in train.train(images, keys, np.random.default_rng(42), 12,
                                  ids=np.arange(len(keys)), vector_sampler=sample,
                                  strategy_dropout=0):
        pass
    train.save(root / "predictive.json", student, images, 1.5)
    # Check cross-language timing, signed differences and interpolation on a real lap.
    check = dict(weights=head.ravel().tolist(),
                 frames=(images[:61, 0] * 64).astype(int).ravel().tolist(),
                 signals=vectors[:61, :54].ravel().tolist())
    (root / "forecast.json").write_text(json.dumps(check, allow_nan=False))
    print(len(paths), "teacher finishes,", len(keys) // 2, "intentions before mirroring")


if __name__ == "__main__":
    main()
