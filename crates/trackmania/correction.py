"""Distil visual steering corrections from paired practice with the tracking driver."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import shutil
import subprocess

import numpy as np

import continuous
import practice
import tracking
import train

ROOT = train.ROOT / "correction"
OUTPUT = practice.ROOT / "local/evaluation/correction"
TRACKS = ("a04", "a05", "a10")
HOLDOUT = 3 * len(TRACKS) * 3


def episode(job):
    track, seed, direction, driver = job
    cmd = [practice.BINARY, "--experience", track, str(seed), "paired", driver]
    if direction:
        cmd.append("--force-" + direction)
    run = subprocess.run(cmd, capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    data = np.frombuffer(run.stdout, "<f4", offset=12).reshape(-1, 654)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError(f"missing coaching data on {track}")
    return data


def collect(driver="coach", seed=388402, count=16):
    seeds = np.random.default_rng(seed).integers(1, 2**63, count, dtype=np.uint64)
    jobs = [(track, seed, d, driver) for seed in seeds for track in TRACKS for d in ("", "left", "right")]
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(episode, jobs))


def targets(rows):
    reactive, planned, strength, coached = rows[:, 650:].T
    return coached - (reactive + strength * (planned - reactive))


def mirror(x):
    flipped = x.copy()
    flipped[:, :600] = x[:, :600].reshape(-1, 30, 20)[:, :, ::-1].reshape(-1, 600)
    flipped[:, 600:650] = x[:, 600:650].reshape(-1, 5, 10)[:, :, ::-1].reshape(-1, 50)
    flipped[:, 650:652] *= -1
    return flipped


def hide_reference(x):
    x[:, 400:600] = 0
    x[:, 651:] = 0


def forward(params, x):
    w, b, v, c, out = params
    h = np.maximum(x @ w + b, 0)
    g = np.maximum(h @ v + c, 0)
    return h, g, (g @ out).ravel()


def backward(params, x, y):
    h, g, pred = forward(params, x)
    error = (pred - y)[:, None] / len(x)
    dg = (error @ params[4].T) * (g > 0)
    dh = (dg @ params[2].T) * (h > 0)
    return [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ error]


def predict(params, x):
    return (forward(params, x)[2] - forward(params, mirror(x))[2]) * .5


def fit(laps):
    # The final three starts, including both disturbances, are validation only.
    train_rows, validation = np.concatenate(laps[:-HOLDOUT]), np.concatenate(laps[-HOLDOUT:])
    rng = np.random.default_rng(7339)
    def weights(n, m):
        return rng.normal(0, (2/n)**.5, (n,m)).astype(np.float32)

    params = [weights(653,64), np.zeros(64,np.float32), weights(64,32),
              np.zeros(32,np.float32), np.zeros((32,1),np.float32)]
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    x, y = train_rows[:, :-1], targets(train_rows)
    vx, vy = validation[:, :-1], targets(validation)
    missing = vx.copy()
    hide_reference(missing)
    best = None
    step = 0
    for epoch in range(1, 41):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 256):
            idx = order[start:start+256]
            batch = x[idx]
            hide_reference(batch[:len(batch)//4])
            step += 1
            grads = backward(params, np.concatenate([batch, mirror(batch)]),
                             np.concatenate([y[idx], -y[idx]]))
            train.adam(params, first, second, grads, step, .0007)
        errors = [float(np.mean((predict(params, inp) - vy)**2)) for inp in (vx, missing)]
        loss = .75 * errors[0] + .25 * errors[1]
        if best is None or loss < best[0]:
            best = loss, [p.copy() for p in params], dict(epoch=epoch, mse=errors,
                zero_mse=float(np.mean(vy**2)), training=len(x), validation=len(vx))
    _, model, stats = best
    check = vx[np.linspace(0, len(vx)-1, 8, dtype=int)]
    return dict(weights=[p.ravel().tolist() for p in model], check=check.tolist(),
                expected=predict(model, check).tolist()), stats


def publish(laps):
    base = (tracking.ROOT / "current").resolve(strict=True)
    model, stats = fit(laps)
    print(stats, flush=True)
    ROOT.mkdir(exist_ok=True)
    with continuous.staging(ROOT) as folder:
        for name in ("direct.json", "forecast.json", "predictive.json", "model.json"):
            shutil.copyfile(base / name, folder / name)
        (folder / "correction.json").write_text(json.dumps(model, allow_nan=False))
        continuous.publish(folder, dict(parent=base.name, **stats))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock, (tracking.ROOT / "writer.lock").open("a") as base:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(base, fcntl.LOCK_SH | fcntl.LOCK_NB)
        publish(collect())
