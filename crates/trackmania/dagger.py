"""One round of dataset aggregation followed by a recurrent steering residual."""
from contextlib import ExitStack, contextmanager
import fcntl
import json
import shutil

import numpy as np

import capacity
import continuous
import correction
import train

MODES = ("tracking", "correction", "dagger", "dagger-memory")
ROOTS = [train.ROOT / mode for mode in MODES]


@contextmanager
def snapshots(write=False):
    with ExitStack() as stack:
        for i, root in enumerate(ROOTS):
            if write and i >= 2:
                root.mkdir(exist_ok=True)
            lock = stack.enter_context((root / "writer.lock").open("a"))
            mode = fcntl.LOCK_EX if write and i >= 2 else fcntl.LOCK_SH
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        paths = [(root / "current").resolve(strict=True) for root in ROOTS[:2 if write else 4]]
        for parent, child in zip(paths, paths[1:]):
            if json.loads((child / "state.json").read_text())["parent"] != parent.name:
                raise ValueError("inconsistent snapshot lineage")
        yield paths


def encode(params, x):
    # Separate tracks of hidden features for the two views.
    both = np.concatenate((x, correction.mirror(x)))
    h, _, pred = correction.forward(params, both)
    return h.reshape(2, len(x), 64).transpose(1, 0, 2), pred.reshape(2, len(x)).T


def sequences(params, laps, hide):
    for lap in laps:
        x = lap[:, :-1].copy()
        if hide:
            correction.hide_reference(x)
        h, pred = encode(params, x)
        y = correction.targets(lap)
        yield h, np.column_stack([y, -y]) - pred


def windows(laps, rng, length=48):
    batch = []
    for i in rng.integers(len(laps), size=32):
        h, y = laps[i]
        start = rng.integers(len(h) - length + 1)
        section = slice(start, start + length)
        batch.append((h[section], y[section]))
    return [np.concatenate(items, axis=1) for items in zip(*batch)]


def validation(laps):
    # Padding follows the last frame, so it cannot affect earlier causal outputs.
    n = max(len(h) for h, _ in laps)
    inputs = np.zeros((n, len(laps), 2, 64), np.float32)
    residuals = np.full((n, len(laps)), np.nan, np.float32)
    for i, (h, y) in enumerate(laps):
        inputs[:len(h), i] = h
        residuals[:len(h), i] = (y[:, 0] - y[:, 1]) * .5
    return inputs.reshape(n, -1, 64), residuals


def score(weights, data):
    hidden, targets = data
    values, _ = capacity.gru(weights, hidden)
    pred = (values[:, ::2, 0] - values[:, 1::2, 0]) * .5
    return float(np.mean((pred - targets)[~np.isnan(targets)] ** 2))


def recurrent(model, laps):
    shapes = [(653, 64), (64,), (64, 32), (32,), (32, 1)]
    params = [np.asarray(w, np.float32).reshape(shape)
              for w, shape in zip(model["weights"], shapes, strict=True)]
    rng = np.random.default_rng(4715)
    train_sets = [list(sequences(params, laps[:-correction.HOLDOUT], hide)) for hide in (False, True)]
    valid = [validation(list(sequences(params, laps[-correction.HOLDOUT:], hide))) for hide in (False, True)]
    weights = [rng.normal(0, n**-.5, (n, 96)).astype(np.float32) for n in (64, 32)]
    weights.extend([np.zeros(96, np.float32), np.zeros((32, 1), np.float32)])
    first, second = [[np.zeros_like(p) for p in weights] for _ in range(2)]
    best = None
    for step in range(1, 1601):
        hidden, target = windows(train_sets[int(step % 4 == 0)], rng)
        values, cache = capacity.gru(weights, hidden)
        error = (values - target[:, :, None]) / target.size
        _, grads = capacity.gru_backward(weights, hidden, cache, error)
        train.adam(weights, first, second, grads, step, .002)
        if step % 100 == 0:
            errors = [score(weights, group) for group in valid]
            loss = .75 * errors[0] + .25 * errors[1]
            if best is None or loss < best[0]:
                best = loss, [p.copy() for p in weights], dict(step=step, mse=errors)
    _, weights, stats = best
    check = laps[-1][:8, :-1]
    hidden, base = encode(params, check)
    output = base + capacity.gru(weights, hidden)[0][:, :, 0]
    return dict(model, memory=[w.ravel().tolist() for w in weights], check=check.tolist(),
                expected=((output[:, 0] - output[:, 1]) * .5).tolist()), stats


def publish(root, parent, model, stats):
    with continuous.staging(root) as folder:
        for name in ("direct.json", "forecast.json", "predictive.json", "model.json"):
            shutil.copyfile(parent / name, folder / name)
        (folder / "correction.json").write_text(json.dumps(model, allow_nan=False))
        continuous.publish(folder, dict(parent=parent.name, **stats))
        print(root.name, stats, flush=True)
        return folder


def fit(parent, coach, shadow):
    # Keep the original teacher validation seeds at the end for both fits.
    laps = shadow + coach
    model, stats = correction.fit(laps)
    base = publish(ROOTS[2], parent, model, dict(stats, shadow_frames=sum(map(len, shadow))))
    memory, stats = recurrent(model, laps)
    publish(ROOTS[3], base, memory, stats)


if __name__ == "__main__":
    with snapshots(write=True) as (_, parent):
        shadow = correction.collect("shadow", 734911, 13)
        fit(parent, correction.collect(), shadow)
