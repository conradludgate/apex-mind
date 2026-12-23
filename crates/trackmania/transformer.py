"""Causal screen-history planner with a learned choice between a token and silence."""
import argparse
import csv
import json

import numpy as np

import manoeuvres as moves
import planner
import train

ROOT = train.ROOT
WINDOW = planner.WINDOW
SLOPES = np.array([.02, .08, .25, 1], np.float32)


def initialize(seed):
    rng = np.random.default_rng(seed)

    def matrix(n, m):
        return rng.normal(0, n**-.5, (n, m)).astype(np.float32)

    params = [matrix(2400, 64)]
    for _ in range(2):
        params.extend([matrix(64, 192), matrix(64, 64), matrix(64, 128), matrix(128, 64)])
    return params + [matrix(64, 64)]


def softmax(scores):
    exp = np.exp(scores - scores.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)


def norm(x):
    scale = (np.mean(x*x, -1, keepdims=True) + 1e-5)**-.5
    return x * scale, scale


def norm_grad(dy, y, scale):
    return (dy - y * np.mean(dy*y, -1, keepdims=True)) * scale


def heads(x):
    return x.reshape(*x.shape[:2], 4, 16).transpose(0, 2, 1, 3)


def merge(x):
    return x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], 64)


def forward(params, screens, age_scale=1.):
    length = screens.shape[1]
    index = np.arange(length, dtype=np.float32)
    age = index[:, None] - index[None, :]
    bias = np.where(age < 0, -np.inf, -SLOPES[:, None, None] * age * age_scale)
    x = screens @ params[0]
    cache = []
    for i in (1, 5):
        qkv, out, up, down = params[i:i+4]
        a, sa = norm(x)
        q, k, v = map(heads, np.split(a @ qkv, 3, axis=-1))
        weights = softmax((q @ k.swapaxes(-1, -2)) / 4 + bias)
        context = merge(weights @ v)
        x = x + context @ out
        b, sb = norm(x)
        hidden = np.maximum(b @ up, 0)
        x = x + hidden @ down
        cache.append((a, sa, q, k, v, weights, context, b, sb, hidden))
    y, scale = norm(x)
    return y @ params[-1], (cache, y, scale)


def outer(x, grad):
    return x.reshape(-1, x.shape[-1]).T @ grad.reshape(-1, grad.shape[-1])


def backward(params, screens, state, error, *, input_grad=False):
    cache, y, scale = state
    grads = [None] * len(params)
    grads[-1] = outer(y, error)
    dx = norm_grad(error @ params[-1].T, y, scale)
    for i, saved in zip((5, 1), reversed(cache)):
        qkv, out, up, down = params[i:i+4]
        a, sa, q, k, v, weights, context, b, sb, hidden = saved
        dh = (dx @ down.T) * (hidden > 0)
        grads[i+2:i+4] = [outer(b, dh), outer(hidden, dx)]
        dx = dx + norm_grad(dh @ up.T, b, sb)
        grads[i+1] = outer(context, dx)
        dc = heads(dx @ out.T)
        dw = dc @ v.swapaxes(-1, -2)
        ds = weights * (dw - (weights * dw).sum(-1, keepdims=True)) / 4
        dqkv = np.concatenate([merge(ds @ k), merge(ds.swapaxes(-1, -2) @ q),
                               merge(weights.swapaxes(-1, -2) @ dc)], axis=-1)
        grads[i] = outer(a, dqkv)
        dx = dx + norm_grad(dqkv @ qkv.T, a, sa)
    grads[0] = outer(screens, dx)
    if input_grad:
        return grads, dx @ params[0].T
    return grads


def sequences(paths, split):
    # Each sequence starts at spawn. Teacher IDs belong to the following window.
    with (ROOT / "vocab-64" / f"{split}.csv").open() as file:
        labels = {(r["map"], r["lap"], int(r["request_ms"])): r for r in csv.DictReader(file)}
    laps = []
    for path in paths:
        images, keys = train.lap(path)
        x = planner.snapshots(images)
        target = np.zeros((2, len(x)), int)
        for j in range(len(x)):
            start = (j+1) * WINDOW
            if len(images) - start >= WINDOW // 2:
                row = labels[path.parent.parent.name, path.stem, start * 20]
                target[:, j] = int(row["token"]), int(row["reflected"])
        laps.append((x, target, images, keys))
    return laps


def fit(laps, seed):
    rng = np.random.default_rng(seed)
    params = initialize(seed)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(20):
        order = rng.permutation(len(laps)*2)
        for start in range(0, len(order), 8):
            batch = order[start:start+8]
            length = max(len(laps[j//2][0]) for j in batch)
            x = np.zeros((len(batch), length, 2400), np.float32)
            ids = np.zeros(x.shape[:2], int)
            for row, j in enumerate(batch):
                frames, target, _, _ = laps[j//2]
                if j % 2:
                    frames = frames[:, :, :, ::-1]
                x[row, :len(frames)] = frames.reshape(-1, 2400)
                ids[row, :len(frames)] = target[j % 2]
            logits, state = forward(params, x)
            error = softmax(logits)
            # Right padding and short tails have no loss and cannot affect earlier decisions.
            active = np.nonzero(ids)
            error[*active, ids[active]-1] -= 1
            error[ids == 0] = 0
            grads = backward(params, x, state, error / len(active[0]))
            step += 1
            for p, m, v, g in zip(params, first, second, grads, strict=True):
                m[:] = .9 * m + .1 * g
                v[:] = .999 * v + .001 * g * g
                p -= .0005 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
    return params


def predict(params, snapshots):
    screens = snapshots.reshape(1, -1, 2400)
    return softmax(forward(params, screens)[0][0])


def expand(ids, n):
    return np.repeat(np.r_[0, ids], WINDOW)[:n]


def gate_features(prob):
    # Learn how the value of speaking varies by ID and confidence.
    top = np.eye(64, dtype=np.float32)[prob.argmax(1)]
    return np.column_stack([np.ones(len(prob), np.float32), prob, top, top * prob])


def key_loss(logits, keys):
    return (np.logaddexp(0, logits) - keys * logits).sum(1)


def fit_gate(laps, driver, seed):
    # Cross-fit by lap. Neither a target lap nor its mirror trained its proposer.
    features, gains = [], []
    for fold in range(2):
        proposer = fit(laps[1-fold::2], seed)
        for lap in laps[fold::2]:
            _, target, images, keys = lap
            prob = predict(proposer, lap[0])
            ids = expand(prob.argmax(1)+1, len(images))
            silent = train.predict(driver, images, ensemble=False)
            spoken = train.predict(driver, images, ids, ensemble=False)
            gain = key_loss(silent, keys) - key_loss(spoken, keys)
            for j in np.flatnonzero(target[0]):
                features.append(gate_features(prob[j:j+1])[0])
                gains.append(gain[(j+1)*WINDOW:(j+2)*WINDOW].mean())
    x = np.stack(features)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1], dtype=np.float32), x.T @ gains)


def evaluate(params, gate, driver, laps, folder):
    rows, requests, selective, reset = [], [], [], []
    for lap in laps:
        _, target, images, _ = lap
        prob = predict(params, lap[0])
        ids = prob.argmax(1)+1
        gain = gate_features(prob) @ gate
        # Same checkpoint and three-mask input, one independent sequence per decision.
        single = forward(params, lap[0].reshape(-1, 1, 2400))[0][:, 0].argmax(1) + 1
        reset.append(expand(single, len(images)))
        rows.extend(zip(target[0], ids, gain, single, strict=True))
        requests.append(expand(ids, len(images)))
        selective.append(expand(np.where(gain > 0, ids, 0), len(images)))
    valid = [row for row in rows if row[0]]
    with (folder / "tokens.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["teacher", "proposal", "predicted_gain", "reset"])
        writer.writerows(valid)
    teacher, proposal, gains, single = np.array(valid).T
    print("token accuracy", np.mean(teacher == proposal), "silence", np.mean(gains <= 0),
          "reset accuracy", np.mean(teacher == single))
    images = np.concatenate([lap[2] for lap in laps])
    keys = np.concatenate([lap[3] for lap in laps])
    turns = keys[:, 2:].any(1)
    with (folder / "keys.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "exact", "steering", "bce", "false_steering"])
        for name, streams in (("transformer", requests), ("selective", selective), ("reset", reset)):
            logits = train.predict(driver, images, np.concatenate(streams), ensemble=False)
            hits = ((logits > 0) == keys).all(1)
            train.report(name, logits, keys)
            writer.writerow([name, hits.mean(), hits[turns].mean(), key_loss(logits, keys).mean(),
                             (logits[~turns, 2:] > 0).any(1).mean()])


def main(seed):
    train_paths, test_paths = moves.split(ROOT)
    training = sequences(train_paths, "train")
    validation = sequences(test_paths, "validation")
    data = json.loads((ROOT / "vocab-64.json").read_text())
    if not data["independent_tokens"] or len(data["tokens"]) != 65:
        raise ValueError("expected the independent 64-slot policy")
    shapes = train.initialize(np.random.default_rng(0))
    driver = [np.array(w, np.float32).reshape(p.shape)
              for w, p in zip(data["weights"], shapes, strict=True)]
    driver.append(np.array(data["tokens"], np.float32))
    folder = ROOT.parent / "evaluation/transformer" / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    params = fit(training, seed)
    gate = fit_gate(training, driver, seed)
    evaluate(params, gate, driver, validation, folder)
    check = training[0][0][:5].reshape(1, -1, 2400)
    logits = forward(params, check)[0][0]
    data["transformer"] = dict(weights=[w.ravel().tolist() for w in params], gate=gate.tolist(),
                               check=(check.ravel()*64).astype(int).tolist(),
                               logits=logits.ravel().tolist(),
                               gains=(gate_features(softmax(logits)) @ gate).tolist())
    path = (ROOT if seed == 42 else folder) / "transformer.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args().seed)
