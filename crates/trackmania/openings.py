"""Fit System Two opening strategies and select them using independent practice runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import shutil
import subprocess

import numpy as np

import continuous
import manoeuvres
import practice
import train

OUTPUT = train.ROOT.parent / "evaluation/harder"
MEMORY = train.ROOT / "openings"
LIMITS = {"a04": 12000, "a10": 20000, "a03": 36000, "a01": 40000}


def fit(paths, preference):
    """Weighted least squares per 100 ms bin, using at least three demonstrations."""
    laps = [train.lap(p) for p in paths]
    lengths = np.array([len(keys) for _, keys in laps])
    weights = (lengths.min() / lengths) ** preference
    bins = int(np.sort(lengths)[-3] // 5)
    x = np.zeros((len(laps), bins))
    for i, (_, keys) in enumerate(laps):
        n = min(len(keys) // 5, bins)
        x[i, :n] = (keys[:5*n, 3] - keys[:5*n, 2]).reshape(n, 5).mean(1)
    valid = np.arange(bins) < lengths[:, None] // 5
    steering = (x * weights[:, None]).sum(0) / (valid * weights[:, None]).sum(0)
    cues = [(images[0, 0] * 64).astype(int).ravel().tolist() for images, _ in laps]
    return dict(cues=cues, steering=steering.clip(-1, 1).tolist())


def episode(job):
    track, seed, candidate, limit = job
    result = subprocess.run([practice.BINARY, "--trial", track, str(seed), str(candidate),
                             str(limit)], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    data = json.loads(result.stdout)
    return dict(track=track, seed=seed, candidate=candidate, **data)


def score(row):
    a, b, finish = row["splits"]
    return (1 + .25 * (1 - finish / 60000) if finish else
            sum(.2 + .05 * (1 - t / 60000) for t in (a, b) if t))


def rank(rows, candidates):
    return sorted(candidates, key=lambda c: -sum(score(r) for r in rows if r["candidate"] == c))


def tournament(plans, groups, rng, workers, *, rounds, keep, limits, log_name):
    for key, plan in plans.items():
        (MEMORY / f"{key}.json").write_text(json.dumps([plan], allow_nan=False))
    results = []
    with ThreadPoolExecutor(workers) as pool, (OUTPUT / log_name).open("w") as log:
        for count in rounds:
            seeds = rng.integers(1, 2**63, count, dtype=np.uint64)
            jobs = [(track, int(seed), c, limits[track]) for seed in seeds
                    for track, candidates in groups.items() for c in candidates]
            for row in pool.map(episode, jobs):
                print(json.dumps(row), file=log, flush=True)
                results.append(row)
            for track, candidates in groups.items():
                groups[track] = rank(results, candidates)[:keep]
                print(track, [(i, sum(score(r) for r in results if r["candidate"] == i))
                              for i in groups[track]], flush=True)
    return results


def first_round(workers):
    paths, _ = manoeuvres.split(train.ROOT)
    rng = np.random.default_rng(68394)
    available = {}
    plans = {}
    for track in LIMITS:
        laps = [p for p in paths if p.parent.parent.name == track]
        priors = [fit(laps, preference) for preference in (0, 12, 40)]
        available[track] = []
        for i in range(16):
            gain, pace, influence = (1., 1., .9) if i < 3 else (
                rng.uniform(.45, 2.2), rng.uniform(.87, 1.16), rng.uniform(.55, .98))
            key = len(plans)
            plans[key] = dict(**priors[i % 3], gain=gain, pace=pace, influence=influence)
            available[track].append(key)
    tournament(plans, available, rng, workers, rounds=(2, 4), keep=4,
               limits=LIMITS, log_name="practice.jsonl")
    return {track: [plans[i] for i in keys[:2]] for track, keys in available.items()}


def refine(parents, workers):
    """Second generation, selected only on new starts with the full budget for A03."""
    rng = np.random.default_rng(438290)
    groups = {}
    plans = {}
    for track in LIMITS:
        groups[track] = []
        for j in range(12):
            parent = parents[track][j % 2].copy()
            if j >= 2:
                parent["pace"] = np.clip(parent["pace"] + rng.normal(0, .055), .8, 1.25)
                parent["gain"] = np.clip(parent["gain"] * rng.uniform(.7, 1.4), .35, 2.5)
                parent["influence"] = rng.uniform(.7, .99)
                if track == "a03":
                    parent["influence"] = rng.uniform(.05, .55)
                # Include variations in when the first steering movement is executed.
                lag = int(rng.integers(0, 5))
                parent["steering"] = [0.] * lag + parent["steering"]
            key = 64 + len(plans)
            groups[track].append(key)
            plans[key] = parent
    results = tournament(plans, groups, rng, workers, rounds=(3, 5), keep=3,
                         limits={**LIMITS, "a03": 60000}, log_name="refine.jsonl")
    winners = {}
    for track, candidates in groups.items():
        key = candidates[0]
        if sum(bool(r["splits"][2]) for r in results if r["candidate"] == key) >= 2:
            winners[track] = key
    print("refined", winners)
    return [plans[i] for i in winners.values()]


def publish(strategies):
    # Preserve a matched set even if continual practice moves on.
    base = (train.ROOT / "rewarded/current").resolve(strict=True)
    with continuous.staging(MEMORY) as folder:
        for name in ("direct.json", "forecast.json", "predictive.json"):
            shutil.copyfile(base / name, folder / name)
        (folder / "model.json").write_text(json.dumps(strategies, allow_nan=False))
        continuous.publish(folder, dict(parent=base.name, strategies=len(strategies)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    MEMORY.mkdir(exist_ok=True)
    # Freeze the starting weights and prevent concurrent candidate replacement.
    with (train.ROOT / "rewarded/writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(refine(first_round(args.workers), args.workers))
