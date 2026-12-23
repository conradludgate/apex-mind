"""Matched System One capacity and recurrent memory experiment from joint replay."""
import argparse
import fcntl
import json
import shutil

import numpy as np

import continuous
import joint
import prediction
import train

ROOT = train.ROOT / "capacity"
ANTICIPATION = train.ROOT / "anticipation"
MODES = ("small", "wide", "small-gru", "wide-gru")
MEMORY = 128
STEPS = 128
LENGTH = 32


def initialize(base, wide, recurrent):
    rng = np.random.default_rng(436)
    params = [p.copy() for p in base]
    if wide:
        # Preserve the starting function. New random features initially have
        # zero connections into old neurons and zero output weights.
        conv, b, dense, c, out, d = params
        conv = np.column_stack([conv, rng.normal(0, .25, conv.shape).astype(np.float32)])
        enlarged = np.zeros((171 * 16 + 256, 64), np.float32)
        enlarged[:-256, :32].reshape(171, 16, 32)[:, :8] = dense[:-256].reshape(171, 8, 32)
        enlarged[-256:, :32] = dense[-256:]
        enlarged[:, 32:] = rng.normal(0, (2 / len(enlarged))**.5, (len(enlarged), 32))
        params = [conv, np.pad(b, (0, 8)), enlarged, np.pad(c, (0, 32)),
                  np.pad(out, ((0, 32), (0, 0))), d]
    if recurrent:
        for size in (len(params[3]), MEMORY):
            params.append(rng.normal(0, size**-.5, (size, 3*MEMORY)).astype(np.float32))
        params.extend([np.zeros(3*MEMORY, np.float32), np.zeros((MEMORY, 4), np.float32)])
    return params


def gru(weights, hidden):
    # Time-major input. Reset after the recurrent projection.
    w, u, b, out = weights
    width = len(u)
    h = np.zeros((hidden.shape[1], width), hidden.dtype)
    cache = []
    for x in hidden @ w + b:
        prev = h
        a = prev @ u
        gates = 1 / (1 + np.exp(-(x[:, :2*width] + a[:, :2*width])))
        r, z = np.split(gates, 2, axis=1)
        n = np.tanh(x[:, 2*width:] + r * a[:, 2*width:])
        h = z * prev + (1-z) * n
        cache.append((prev, r, z, n, a[:, 2*width:], h))
    return np.stack([c[-1] for c in cache]) @ out, cache


def gru_backward(weights, hidden, cache, error, auxiliary=None):
    w, u, _, out = weights
    width = len(u)
    dx = np.empty((*hidden.shape[:2], 3*width), hidden.dtype)
    da = np.empty_like(dx)
    dh = 0
    for t in reversed(range(len(cache))):
        prev, r, z, n, a, _ = cache[t]
        dh = dh + error[t] @ out.T
        if auxiliary is not None:
            dh += auxiliary[t]
        dn = dh * (1-z) * (1-n*n)
        dz = dh * (prev-n) * z * (1-z)
        dr = dn * a * r * (1-r)
        dx[t] = np.column_stack([dr, dz, dn])
        da[t] = np.column_stack([dr, dz, dn*r])
        dh = dh*z + da[t] @ u.T

    def outer(x, y):
        return x.reshape(-1, x.shape[-1]).T @ y.reshape(-1, y.shape[-1])

    grads = [outer(hidden, dx), outer(np.stack([c[0] for c in cache]), da),
             dx.sum((0, 1)), outer(np.stack([c[-1] for c in cache]), error)]
    return dx @ w.T, grads


def corpus(source, state):
    teacher = prediction.load_teacher(source / "direct.json")
    head = np.array(json.loads((source / "forecast.json").read_text())["weights"],
                    np.float32).reshape(211, 150)
    for name, record in sorted(state["replay"].items()):
        images, keys = train.lap(source / name)
        credit = joint.credit(record, len(images))
        for view, actions in [(images, keys), (images[..., ::-1], keys[:, [0, 1, 3, 2]])]:
            signals = prediction.signals(teacher, head, view, continuous.PERIOD)
            yield view, actions, signals, credit


def batch(laps, rng):
    windows = []
    for i in rng.integers(len(laps), size=8):
        images, keys, signals, credit = laps[i]
        end = rng.choice(len(credit), p=credit / credit.sum())
        start = max(0, end - LENGTH + 1)
        section = slice(start, start + LENGTH)
        windows.append((images[section], keys[section], signals[section], credit[section]))
    return [np.stack(v, axis=1) for v in zip(*windows)]


def visual_loss(head, cache, images, keys):
    # Predict the change in pooled masks 300 ms ahead. The last 100 ms
    # of commands cannot yet have reached the game at the target time.
    pooled = prediction.pool(images[:, :, 0]).reshape(*keys.shape[:2], 50)
    target = pooled[15:] - pooled[:-15]
    actions = np.stack([keys[i:i+len(target)] for i in range(10)], axis=2)
    state = np.stack([entry[-1] for entry in cache])
    features = np.concatenate([state[:-15], actions.reshape(*target.shape[:2], 40)], axis=2)
    error = (features @ head - target) / target.size
    upstream = np.zeros_like(state)
    upstream[:-15] = error @ head[:MEMORY].T
    grad = features.reshape(-1, MEMORY+40).T @ error.reshape(-1, 50)
    return upstream, grad


def fit(params, laps, *, visual=False):
    rng = np.random.default_rng(78434)
    weights = params + ([np.zeros((MEMORY+40, 50), np.float32)] if visual else [])
    first, second = [[np.zeros_like(p) for p in weights] for _ in range(2)]
    for step in range(1, STEPS+1):
        images, keys, signals, credit = batch(laps, rng)
        x = train.patches(images.reshape(-1, 2, 20, 40))
        joined, hidden, logits = train.forward(params, x, vectors=signals.reshape(-1, 256))
        sequence = hidden.reshape(*keys.shape[:2], -1)
        if len(params) > 6:
            correction, cache = gru(params[6:], sequence)
            logits += correction.reshape(-1, 4)
        error = (1/(1+np.exp(-logits)) - keys.reshape(-1, 4)) * credit.reshape(-1, 1) / credit.sum()
        extra, recurrent = 0, []
        if len(params) > 6:
            aux, grad = visual_loss(weights[-1], cache, images, keys) if visual else (None, None)
            dh, recurrent = gru_backward(params[6:], sequence, cache, error.reshape(keys.shape), aux)
            if visual:
                recurrent.append(grad)
            extra = dh.reshape(hidden.shape)
        grads, _ = train.cnn_gradients(params, x, joined, hidden, error, extra)
        train.adam(weights, first, second, grads + recurrent, step, .00005)


def save(path, params, images):
    train.save(path, params[:6], images, 1.5)
    if len(params) > 6:
        data = json.loads(path.read_text())
        hidden = train.forward(params, train.patches(images[100:116]))[1]
        correction, _ = gru(params[6:], hidden[:, None])
        data["gru"] = dict(weights=[p.ravel().tolist() for p in params[6:]],
                           check=hidden.ravel().tolist(), expected=correction.ravel().tolist())
        path.write_text(json.dumps(data, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anticipation", action="store_true",
                        help="fit the small GRU with a training-only visual prediction head")
    args = parser.parse_args()
    root = ANTICIPATION if args.anticipation else ROOT
    root.mkdir(exist_ok=True)
    with (root / "writer.lock").open("a") as lock, (joint.ROOT / "writer.lock").open("a") as source_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        source = (joint.ROOT / "current").resolve(strict=True)
        state = json.loads((source / "state.json").read_text())
        raw = json.loads((source / "predictive.json").read_text())["weights"]
        base = [np.array(w, np.float32).reshape(p.shape) for w, p in
                zip(raw, train.initialize(np.random.default_rng(42)), strict=True)]
        laps = list(corpus(source, state))
        with continuous.staging(root) as folder:
            for name in ("model.json", "direct.json", "forecast.json"):
                shutil.copyfile(source / name, folder / name)
            for mode in (("small-gru",) if args.anticipation else MODES):
                params = initialize(base, mode.startswith("wide"), mode.endswith("-gru"))
                fit(params, laps, visual=args.anticipation)
                filename = "predictive.json" if args.anticipation else f"{mode}.json"
                save(folder / filename, params, laps[0][0])
                print(mode, sum(p.size for p in params), "parameters", flush=True)
            continuous.publish(folder, dict(parent=source.name, step=state["step"],
                                            laps=len(laps)//2, updates=STEPS))


if __name__ == "__main__":
    main()
