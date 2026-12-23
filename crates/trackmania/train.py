"""CPU behaviour cloning for the Rust Trackmania example. Requires NumPy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import manoeuvres as moves

ROOT = Path(__file__).resolve().parents[2] / "local/a01"
NEUTRAL = np.zeros(256, dtype=np.float32)


def lap(path):
    samples = np.fromfile(path, np.uint8).reshape(-1, 801)
    keys = ((samples[:, :1] & [1, 2, 4, 8]) != 0).astype(np.float32)
    now = samples[:, 1:].reshape(-1, 20, 40).astype(np.float32) / 64
    # Repeat the spawn image until five frame intervals have passed.
    previous = now[np.maximum(np.arange(len(now)) - 5, 0)]
    return np.stack([now, now - previous], axis=1), keys


def patches(images):
    # Valid 4x4 convolution, stride two. Order matches imitation.rs.
    windows = np.lib.stride_tricks.sliding_window_view(images, (4, 4), axis=(2, 3))
    return windows[:, :, ::2, ::2].transpose(0, 2, 3, 1, 4, 5).reshape(len(images), 171, 16 * images.shape[1])


def initialize(rng):
    def weights(n, m):
        return rng.normal(0, (2 / n) ** 0.5, (n, m)).astype(np.float32)

    def bias(n):
        return np.zeros(n, dtype=np.float32)

    return [weights(32, 8), bias(8), weights(171 * 8 + 256, 32), bias(32),
            weights(32, 4), bias(4)]


def initial_embeddings(rows=len(moves.NAMES)):
    # Separate RNG keeps convolution, dense weights and batch order paired.
    table = np.random.default_rng(101).normal(0, .25, (rows, 256))
    table[0] = 0
    return table.astype(np.float32)


def forward(params, x, ids=None, *, vectors=None):
    conv, b, dense, c, out, d = params[:6]
    features = np.maximum(x @ conv + b, 0).reshape(len(x), -1)
    if vectors is not None:
        goals = vectors
    elif ids is None:
        goals = np.broadcast_to(NEUTRAL, (len(x), 256))
    elif len(params) == 7:
        goals = params[6][ids]
    else:
        goals = moves.strategy(ids)
    joined = np.concatenate([features, goals], axis=1)
    hidden = np.maximum(joined @ dense + c, 0)
    logits = hidden @ out + d
    return joined, hidden, logits


def gradients(params, x, y, ids=None):
    return backward(params, x, y, ids)[0]


def backward(params, x, y, ids=None, *, vectors=None):
    joined, hidden, logits = forward(params, x, ids, vectors=vectors)
    # Independent binary cross entropy for each held key.
    error = (1 / (1 + np.exp(-logits)) - y) / len(y)
    return cnn_gradients(params, x, joined, hidden, error, ids=ids)


def cnn_gradients(params, x, joined, hidden, error, extra=0, ids=None):
    dh = (error @ params[4].T + extra) * (hidden > 0)
    df = dh @ params[2].T
    # Only convolution outputs passed through ReLU. Embeddings can be negative.
    dc = (df[:, :-256] * (joined[:, :-256] > 0)).reshape(-1, params[1].size)
    grads = [x.reshape(-1, 32).T @ dc, dc.sum(0), joined.T @ dh, dh.sum(0),
             hidden.T @ error, error.sum(0)]
    if len(params) == 7:
        table = np.zeros_like(params[6])
        if ids is not None:
            np.add.at(table, ids, df[:, -256:])
            table[0] = 0  # Silence stays exactly zero, including dropped requests.
        grads.append(table)
    return grads, df[:, -256:]


def balanced_order(counts, rng):
    """Draw the shortest map's frame count from each map, then include mirrors."""
    size = min(counts)
    if size < 1:
        raise ValueError("empty training map")
    offset = 0
    groups = []
    for count in counts:
        groups.append(offset + rng.choice(count, size, replace=False))
        offset += count
    frames = np.concatenate(groups)
    return rng.permutation(np.concatenate([frames, frames + offset]))


def adam(weights, first, second, grads, step, rate):
    for p, m, v, g in zip(weights, first, second, grads, strict=True):
        m[:] = 0.9 * m + 0.1 * g
        v[:] = 0.999 * v + 0.001 * g * g
        p -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)


def train(images, y, rng, epochs, counts=None, ids=None, learned=False, encoder=None,
          vector_sampler=None, strategy_dropout=0.4):
    if vector_sampler is not None and (ids is None or learned or encoder is not None):
        raise ValueError("fixed embeddings require precomputed IDs and a frozen vocabulary")
    params = initialize(rng)
    if learned:
        params.append(initial_embeddings() if encoder is None else initial_embeddings(encoder.size + 1))
    weights = params if encoder is None else params + encoder.weights
    # Adam moments per weight.
    first = [np.zeros_like(p) for p in weights]
    second = [np.zeros_like(p) for p in weights]
    if counts is not None and sum(counts) * 2 != len(images):
        raise ValueError("unexpected mirrored training size")
    dropout = np.random.default_rng(77)
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(images)) if counts is None else balanced_order(counts, rng)
        for start in range(0, len(order), 128):
            step += 1
            batch = order[start:start + 128]
            goals = None
            if ids is not None or encoder is not None:
                raw = ids[batch] if encoder is None else encoder.select(batch)
                goals = np.where(dropout.random(len(batch)) < strategy_dropout, 0, raw)
            vectors = None
            if vector_sampler is not None:
                vectors = vector_sampler(goals, dropout)
                goals = None
            grads, signal = backward(params, patches(images[batch]), y[batch], goals, vectors=vectors)
            if encoder is not None:
                grads.extend(encoder.backward(signal, params[6], goals))
            adam(weights, first, second, grads, step, .001)
        yield epoch, params


def report(name, logits, y):
    pred = logits > 0
    correct = (pred == y).all(axis=1)
    turns = y[:, 2:].any(axis=1)
    loss = (np.logaddexp(0, logits) - y * logits).sum(axis=1).mean()
    print(f"{name} n={len(y)} BCE={loss:.3f} exact={correct.mean():.1%} "
          f"exact on turns={correct[turns].mean():.1%}")


def predict(params, images, ids=None, *, ensemble=True):
    # Bound memory for the expanded corpus.
    batches = []
    for start in range(0, len(images), 512):
        batch = images[start:start + 512]
        goals = None if ids is None else ids[start:start + len(batch)]
        original = forward(params, patches(batch), goals)[2]
        if not ensemble:
            batches.append(original)
            continue
        mirrored = None if goals is None else moves.MIRROR[goals]
        flipped = forward(params, patches(batch[:, :, :, ::-1]), mirrored)[2]
        batches.append((original + flipped[:, [0, 1, 3, 2]]) / 2)
    return np.concatenate(batches)


def split(exchange):
    training = [ROOT / f"ghost-{i}.samples" for i in (0, 1, 3)]
    validation = [ROOT / "ghost-2.samples"]
    # The manifest is ordered by finish time. Hold out one lap in five.
    for index, replay_id in enumerate(exchange):
        group = validation if index % 5 == 2 else training
        group.append(ROOT / f"tmx/{replay_id}.samples")
    return training, validation


def multi_split():
    training, validation = [], []
    for name in ("a01", "a02", "a03"):
        manifest = Path(__file__).with_name("smoke") / f"{name}-tmx.txt"
        ids = [int(row.split()[0]) for row in manifest.read_text().splitlines()]
        train, valid = split(ids)
        cache = ROOT.parent / name / "multi"
        training.extend(cache / p.name for p in train)
        validation.extend(cache / p.name for p in valid)
    return training, validation


def pool_split():
    manifest = Path(__file__).with_name("smoke") / "campaign.txt"
    training, validation = [], []
    for row in manifest.read_text().splitlines():
        name, _, _, split_name, _ = row.split()
        if split_name == "train":
            cache = ROOT.parent / name / "pool"
            training.extend(cache / f"ghost-{i}.samples" for i in (0, 1, 3))
            validation.append(cache / "ghost-2.samples")
    return training, validation


def load(paths):
    images, keys = zip(*(lap(path) for path in paths))
    return np.concatenate(images), np.concatenate(keys)


def goals_for(paths, keys, writer, split):
    goals = []
    offset = 0
    for path in paths:
        poses = np.fromfile(path.with_suffix(".poses"), "<f4").reshape(-1, 8)
        n = path.stat().st_size // 801
        ids = moves.infer(poses, keys[offset:offset + n])
        goals.append(ids)
        for start in range(0, n, moves.WINDOW):
            writer.writerow([split, path.parent.parent.name, path.stem, start * 20,
                             start * 20 + 100, min(moves.WINDOW, n - start) * 20,
                             moves.NAMES[ids[start]]])
        offset += n
    ids = np.concatenate(goals)
    print("manoeuvre frames", dict(zip(moves.NAMES, np.bincount(ids, minlength=6).tolist())))
    return ids


def save(path, params, images, steering_gain, conditioned=False, tokens=False):
    # Embed one training pair and its raw logits for the Rust loader.
    data = dict(weights=[p.ravel().tolist() for p in params[:6]],
                check=(images[125:131:5, 0] * 64).astype(int).ravel().tolist(),
                logits=forward(params, patches(images[130:131]))[2][0].tolist())
    if len(params) == 7:
        if tokens:
            data["tokens"] = params[6].tolist()
            data["independent_tokens"] = True
        else:
            data["embeddings"] = dict(zip(moves.NAMES, params[6].tolist()))
    if conditioned:
        data["drift_check"] = forward(params, patches(images[130:131]), np.array([4]))[2][0].tolist()
    if steering_gain != 1:
        data["steering_gain"] = steering_gain
    path.write_text(json.dumps(data, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--learned", action="store_true", help="learn manoeuvre vectors with the CNN")
    source.add_argument("--intent", action="store_true", help="train with offline manoeuvre estimates")
    source.add_argument("--control", action="store_true", help="same laps and sampling without requests")
    source.add_argument("--pool", action="store_true", help="balance campaign maps by frame count")
    source.add_argument("--multi", action="store_true", help="use augmented A01–A03 samples")
    source.add_argument("--tmx", action="store_true", help="include the A01 Exchange corpus")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int, default=42, help="CNN initialisation and sample order")
    parser.add_argument("--steering-gain", type=float, help="scale digital steering demand")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be non-negative")
    conditioned = args.intent or args.learned
    expanded = args.tmx or args.multi or args.pool or conditioned or args.control
    epochs = args.epochs if args.epochs is not None else (6 if expanded else 12)
    if epochs < 1:
        parser.error("epochs must be positive")
    gain = args.steering_gain if args.steering_gain is not None else (1.5 if expanded else 1.0)
    if not np.isfinite(gain) or gain <= 0:
        parser.error("steering gain must be positive and finite")
    counts = None
    if args.pool or conditioned or args.control:
        model = next(name for name in ("pool", "control", "learned", "intent") if getattr(args, name))
        training, held_out = pool_split() if args.pool else moves.split(ROOT)
        # load() concatenates whole laps in map order, before mirroring.
        counts = [sum(p.stat().st_size // 801 for p in training if p.parent == directory)
                  for directory in dict.fromkeys(p.parent for p in training)]
        print(f"Sampling {min(counts)} frames per map per epoch before mirroring")
    elif args.multi:
        model = "multi"
        training, held_out = multi_split()
    else:
        model = "tmx" if args.tmx else "cnn"
        manifest = Path(__file__).with_name("smoke") / "a01-tmx.txt"
        exchange = [int(line.split()[0]) for line in manifest.read_text().splitlines()] if args.tmx else []
        training, held_out = split(exchange)
    if args.seed != 42:
        model = f"{model}/seed-{args.seed}"
    if expanded or args.seed != 42:
        (ROOT / model).mkdir(parents=True, exist_ok=True)
    images, keys = load(training)
    validation, labels = load(held_out)
    print(f"Training on {len(training)} laps, validating on {len(held_out)}")
    prior = keys.mean(0).clip(1e-5, 1 - 1e-5)
    report("constant on validation", np.log(prior / (1 - prior)), labels)
    x = np.concatenate([images, images[:, :, :, ::-1]])
    y = np.concatenate([keys, keys[:, [0, 1, 3, 2]]])
    ids = None
    if conditioned:
        with (ROOT / model / "windows.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["split", "map", "lap", "request_ms", "delivery_ms", "duration_ms", "estimate"])
            goals = goals_for(training, keys, writer, "train")
            valid = goals_for(held_out, labels, writer, "validation")
        ids = np.concatenate([goals, moves.MIRROR[goals]])
    for epoch, params in train(x, y, np.random.default_rng(args.seed), epochs, counts, ids, args.learned):
        report(f"validation epoch {epoch}", predict(params, validation), labels)
        if expanded:
            save(ROOT / f"{model}/epoch-{epoch}.json", params, images, gain, conditioned)
    if conditioned:
        for name, requests in [("offline estimates", valid), ("neutral", np.zeros_like(valid)),
                               ("opposite direction", moves.MIRROR[valid]),
                               ("turn without drift", np.where(valid >= 4, valid - 2, valid))]:
            logits = predict(params, validation, requests)
            report(name, logits, labels)
            drift = valid >= 4
            if drift.any():
                brake = 1 / (1 + np.exp(-logits[drift, 1]))
                print(f"  candidate drift windows mean brake probability={brake.mean():.3f}")
    report("train", predict(params, images), keys)
    save(ROOT / f"{model}.json", params, images, gain, conditioned)


if __name__ == "__main__":
    main()
