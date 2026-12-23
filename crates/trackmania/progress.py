"""Offline steering updates from matched exploration with a learned value estimate."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import shutil

import numpy as np

import continuous
import rescue
import train
import value

ROOT = train.ROOT / "progress"
HORIZON = 4000
MODES = ("sparse-one", "value-one", "sparse-multi", "value-multi")


def schedule(index, count):
    rng = np.random.default_rng([114831, index])
    jobs = []
    for i in range(count):
        case = rescue.situation(rng, (4, 8)[i % 2])
        noise = rng.standard_normal(32)
        for sign in (1, -1):
            jobs.append(dict(case, delta=(sign * .04 * noise).tolist(), record_views=True))
    return jobs


def collect(pool, index, count):
    track = rescue.TRACKS[index]
    jobs = schedule(index, count)
    batches = [(track, "dagger-memory", jobs[i:i+8]) for i in range(0, len(jobs), 8)]
    rows = [row for batch in pool.map(rescue.simulate, batches) for row in batch]
    if any(a["start"] != b["start"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("unmatched exploration starts")
    print(track, len(rows), "episodes", flush=True)
    return list(zip(jobs, rows, strict=True))


def episode(row):
    view = np.asarray(row["views"], np.float32) / 64
    change = np.diff(view, axis=0, prepend=view[:1])
    observations = np.column_stack([view, change])
    events = [(p.at_ms, p.value) for p in continuous.milestones("", row["splits"])]
    return value.Episode(np.arange(len(view))*100, observations, events)


def fold(i):
    # Keep both perturbations together and balance left and right overrides.
    return (i // 4) % 2


def estimate(models, data):
    episodes = [episode(row) for _, row in data]
    predictions = [None] * len(data)
    errors, constant = [], []
    for held, model in enumerate(models):
        fit = [ep for i, ep in enumerate(episodes) if fold(i) != held]
        model.fit(fit, HORIZON)
        average = np.concatenate([ep.returns(HORIZON) for ep in fit]).mean()
        for i, ep in enumerate(episodes):
            if fold(i) == held:
                pred = model.predict(ep.observations)
                predictions[i] = pred
                actual = ep.returns(HORIZON)
                errors.extend((actual - pred)**2)
                constant.extend((actual - average)**2)
    returns = []
    values = []
    for (job, _), ep, pred in zip(data, episodes, predictions, strict=True):
        release = job["onset"] + job["duration"] + 100
        first = int(np.searchsorted(ep.times, release))
        if first == len(ep.times):
            raise ValueError("episode ended before intervention")
        values.append(pred[first])
        actual = ep.returns(HORIZON)[first]
        short = ep.bootstrap(first, (5, 10, 15, 20), HORIZON, pred)
        returns.append((actual, .5*(actual + short.mean())))
    returns = np.asarray(returns)
    # Can the first post-release observation distinguish the better drive?
    gap = returns[::2, 0] - returns[1::2, 0]
    predicted_gap = np.subtract(values[::2], values[1::2])
    distinct = np.abs(gap) > 1e-6
    ordered = int(np.sum(distinct & (predicted_gap * gap > 0)))
    return returns, dict(mse=float(np.mean(errors)), constant=float(np.mean(constant)),
                         ordered=ordered)


def stage(models, data, previous):
    returns, stats = estimate(models, data)
    differences = returns[::2] - returns[1::2]
    noise = np.array([job["delta"] for job, _ in data[::2]]) / .04
    directions = differences.T @ noise
    # The same step length for each arm isolates the change in direction.
    norm = np.linalg.norm(directions, axis=1, keepdims=True)
    stats.update(pairs=len(noise), informative=(np.abs(differences) > 1e-6).sum(0).tolist())
    print(stats, flush=True)
    return previous + .08 * directions / np.maximum(norm, 1e-12), stats


def fit(parent, batches):
    models = [value.Value(400, 314+i) for i in range(2)]
    data = next(batches)
    one, first = stage(models, data, np.zeros((2, 32)))
    initial = [[x.copy() for x in model.params] for model in models]
    for batch in batches:
        data.extend(batch)
    multi, second = stage(models, data, one)
    ROOT.mkdir(exist_ok=True)
    with continuous.staging(ROOT) as folder:
        for name in ("direct.json", "forecast.json", "predictive.json",
                     "model.json", "correction.json"):
            shutil.copyfile(parent / name, folder / name)
        for mode, delta in zip(MODES, np.vstack([one, multi]), strict=True):
            (folder / f"{mode}.json").write_text(json.dumps(delta.tolist(), allow_nan=False))
        for i, model in enumerate(models):
            np.savez(folder / f"initial-{i}.npz", *initial[i])
            np.savez(folder / f"critic-{i}.npz", *model.params)
        continuous.publish(folder, dict(parent=parent.name, one=first, multi=second))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock, (rescue.BASE / "writer.lock").open("a") as base:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(base, fcntl.LOCK_SH | fcntl.LOCK_NB)
        parent = (rescue.BASE / "current").resolve(strict=True)
        with ThreadPoolExecutor(5) as pool:
            fit(parent, (collect(pool, i, n) for i, n in enumerate((64, 32, 32))))
