"""Predict the next 600 ms message from screen history. Requires the 64-slot sweep model."""
import csv
import json
from collections import Counter

import numpy as np

import manoeuvres as moves
import train

WINDOW = moves.WINDOW
SLOTS = 64
ROOT = train.ROOT


def snapshots(images):
    """Observation at the decision and 300 and 600 ms earlier, newest first."""
    decisions = np.arange(0, len(images) - WINDOW, WINDOW)
    frames = np.maximum(0, decisions[:, None] - np.array([0, 15, 30]))
    return images[frames, 0]


def examples(paths, profile, mirror=False):
    with profile.open() as file:
        labels = {(r["map"], r["lap"], int(r["request_ms"])): r for r in csv.DictReader(file)}
    xs, ys = [], []
    for path in paths:
        images, _ = train.lap(path)
        for i, x in enumerate(snapshots(images), 1):
            # Leave the first window silent. Very short final tails have no teacher.
            if len(images) - i * WINDOW < WINDOW // 2:
                continue
            row = labels[path.parent.parent.name, path.stem, i * WINDOW * 20]
            xs.append(x)
            ys.append(int(row["token"]))
            if mirror:
                xs.append(x[:, :, ::-1])
                ys.append(int(row["reflected"]))
    if not ys or min(ys) < 1 or max(ys) > SLOTS:
        raise ValueError("expected non-silent 64-slot teacher messages")
    return np.stack(xs).reshape(-1, 2400), np.array(ys)


def forward(params, x):
    a, b, c, d = params
    h = np.maximum(x @ a + b, 0)
    return h, h @ c + d


def fit(x, ids, seed):
    rng = np.random.default_rng(seed)

    def weights(n):
        return rng.normal(0, (2 / n)**.5, (n, SLOTS)).astype(np.float32)

    params = [weights(2400), np.zeros(SLOTS, np.float32),
              weights(SLOTS), np.zeros(SLOTS, np.float32)]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(20):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            batch = order[start:start + 64]
            step += 1
            h, logits = forward(params, x[batch])
            exp = np.exp(logits - logits.max(1, keepdims=True))
            error = exp / exp.sum(1, keepdims=True)
            error[np.arange(len(batch)), ids[batch] - 1] -= 1
            error /= len(batch)
            dh = (error @ params[2].T) * (h > 0)
            grads = (x[batch].T @ dh, dh.sum(0), h.T @ error, error.sum(0))
            for p, m, v, g in zip(params, first, second, grads, strict=True):
                m[:] = .9 * m + .1 * g
                v[:] = .999 * v + .001 * g * g
                p -= .001 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
    return params


def messages(params, images):
    x = snapshots(images).reshape(-1, 2400)
    predicted = forward(params, x)[1].argmax(1) + 1
    return np.repeat(np.r_[0, predicted], WINDOW)[:len(images)]


def evaluate(driver, planner, paths, majority, output):
    laps = [train.lap(path) for path in paths]
    images, keys = map(np.concatenate, zip(*laps))
    turns = keys[:, 2:].any(1)
    requests = np.concatenate([messages(planner, frames) for frames, _ in laps])
    with (output / "keys.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "exact", "steering", "bce", "false_steering"])
        for name, ids in (("alone", np.zeros_like(requests)),
                          ("constant", np.where(requests == 0, 0, majority)),
                          ("planner", requests)):
            logits = train.predict(driver, images, ids, ensemble=False)
            train.report(name, logits, keys)
            hits = ((logits > 0) == keys).all(axis=1)
            bce = (np.logaddexp(0, logits) - keys * logits).sum(1).mean()
            false_steering = (logits[~turns, 2:] > 0).any(1).mean()
            writer.writerow([name, hits.mean(), hits[turns].mean(), bce, false_steering])


def main():
    training, validation = moves.split(ROOT)
    directory = ROOT / "vocab-64"
    x, y = examples(training, directory / "train.csv", mirror=True)
    test, target = examples(validation, directory / "validation.csv")
    majority = Counter(y).most_common(1)[0][0]
    output = ROOT.parent / "evaluation/planner"
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "vocab-64.json").read_text())
    if not data["independent_tokens"] or len(data["tokens"]) != SLOTS + 1:
        raise ValueError("expected the independent 64-slot policy")
    shapes = train.initialize(np.random.default_rng(0))
    driver = [np.array(w, np.float32).reshape(p.shape)
              for w, p in zip(data["weights"], shapes, strict=True)]
    driver.append(np.array(data["tokens"], np.float32))
    print("examples", len(x), "validation", len(test), "constant", majority, (target == majority).mean())
    for seed in range(42, 46):
        folder = output / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        params = fit(x, y, seed)
        predicted = forward(params, test)[1].argmax(1) + 1
        print(seed, "accuracy", (predicted == target).mean(), Counter(predicted.tolist()))
        np.savetxt(folder / "tokens.csv", np.column_stack([target, predicted]), fmt="%d",
                   delimiter=",", header="teacher,predicted", comments="")
        evaluate(driver, params, validation, majority, folder)
        # Bundle the exact System One policy so token namespaces cannot drift at runtime.
        data["planner"] = dict(weights=[p.ravel().tolist() for p in params],
                               check=(x[100] * 64).astype(int).tolist(),
                               logits=forward(params, x[100:101])[1][0].tolist())
        path = ROOT / "system-two.json" if seed == 42 else folder / "system-two.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, allow_nan=False))
        temporary.replace(path)


if __name__ == "__main__":
    main()
