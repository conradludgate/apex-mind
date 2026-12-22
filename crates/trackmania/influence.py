"""Retrain the driver with continuous requests and sweep a frozen transformer's influence."""
import argparse
import csv
import json

import numpy as np

import manoeuvres as moves
import planner
import train
import transformer

ROOT = train.ROOT
LEVELS = (0, 10, 25, 50, 75, 100)


def teacher_ids(paths, profile):
    with profile.open() as file:
        rows = {(r["map"], r["lap"], int(r["request_ms"])): r for r in csv.DictReader(file)}
    pairs = []
    for path in paths:
        length = path.stat().st_size // 801
        ids = np.zeros((2, length), int)
        for start in range(0, length - moves.WINDOW // 2 + 1, moves.WINDOW):
            row = rows[path.parent.parent.name, path.stem, start * 20]
            ids[:, start:start + moves.WINDOW] = np.array([row["token"], row["reflected"]], int)[:, None]
        pairs.append(ids)
    ids = np.concatenate(pairs, axis=1).ravel()
    if np.any((ids < 0) | (ids > 64)):
        raise ValueError("expected IDs from the 64-slot teacher")
    return ids


def magnitudes(rng, n):
    # After 40% dropout, one third of remaining requests are full strength.
    return np.minimum(rng.random((n, 1), dtype=np.float32) * 1.5, 1)


def fit(paths, table, seed, binary):
    def sample(ids, rng):
        # Consume the same draws in both conditions to pair dropout masks.
        alpha = magnitudes(rng, len(ids))
        return table[ids] if binary else table[ids] * alpha

    counts = [sum(p.stat().st_size // 801 for p in paths if p.parent == d)
              for d in dict.fromkeys(p.parent for p in paths)]
    ids = teacher_ids(paths, ROOT / "vocab-64/train.csv")
    images, keys = train.load(paths)
    x = np.concatenate([images, images[:, :, :, ::-1]])
    y = np.concatenate([keys, keys[:, [0, 1, 3, 2]]])
    for epoch, params in train.train(x, y, np.random.default_rng(seed), 6, counts,
                                     ids=ids, vector_sampler=sample):
        print(seed, "epoch", epoch)
    return params + [table], images[:131].copy()


def sweep(driver, images, ids):
    def scaled(alpha):
        return train.predict(driver[:6] + [driver[6] * alpha], images, ids, ensemble=False)
    solo = scaled(0.)
    full = scaled(1.)
    for percent in LEVELS:
        alpha = percent / 100
        if percent in (0, 100):
            yield "shared", percent, solo if percent == 0 else full
        else:
            yield "embedding", percent, scaled(alpha)
            yield "logits", percent, (1 - alpha) * solo + alpha * full


def evaluate(output, driver, policy, paths):
    shapes = transformer.initialize(0)
    params = [np.array(w, np.float32).reshape(p.shape)
              for w, p in zip(policy["weights"], shapes, strict=True)]
    laps = [train.lap(path) for path in paths]
    requests = []
    for frames, _ in laps:
        prob = transformer.predict(params, planner.snapshots(frames))
        requests.append(transformer.expand(prob.argmax(1) + 1, len(frames)))
    ids = np.concatenate(requests)
    images, keys = map(np.concatenate, zip(*laps))
    turns = keys[:, 2:].any(1)
    with (output / "keys.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "percent", "exact", "steering", "bce", "false_steering"])
        for mode, percent, logits in sweep(driver, images, ids):
            hits = ((logits > 0) == keys).all(1)
            writer.writerow([mode, percent, hits.mean(), hits[turns].mean(),
                             transformer.key_loss(logits, keys).mean(),
                             (logits[~turns, 2:] > 0).any(1).mean()])


def main(seed, binary=False):
    data = json.loads((ROOT / "transformer.json").read_text())
    table = np.array(data["tokens"], np.float32)
    if table.shape != (65, 256) or table[0].any():
        raise ValueError("expected 64 tokens and an all-zero silence row")
    training, validation = moves.split(ROOT)
    driver, check = fit(training, table, seed, binary)
    output = ROOT.parent / "evaluation/influence" / f"seed-{seed}"
    if binary:
        output /= "binary"
    output.mkdir(parents=True, exist_ok=True)
    path = (ROOT if seed == 42 and not binary else output) / "influence.json"
    temporary = path.with_suffix(".json.tmp")
    train.save(temporary, driver, check, 1.5, conditioned=True, tokens=True)
    model = json.loads(temporary.read_text())
    model["transformer"] = data["transformer"]
    temporary.write_text(json.dumps(model, allow_nan=False))
    temporary.replace(path)
    evaluate(output, driver, data["transformer"], validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--binary", action="store_true", help="offline control with zero or full requests")
    args = parser.parse_args()
    main(args.seed, args.binary)
