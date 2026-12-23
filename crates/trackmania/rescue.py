"""Train the recurrent steering readout with paired episodic returns."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import shutil
import subprocess

import numpy as np

import continuous
import correction
import practice
import train

ROOT = train.ROOT / "rescue"
BASE = train.ROOT / "dagger-memory"
TRACKS = correction.TRACKS


def simulate(batch):
    track, mode, jobs = batch
    result = subprocess.run([practice.BINARY, "--challenge", track, mode, json.dumps(jobs)],
                            capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    if len(rows) != len(jobs):
        raise ValueError("incomplete challenge")
    return rows


def reward(job, row):
    # The first unforced intention arrives 100 ms after the override ends.
    release = job["onset"] + job["duration"] + 100
    return sum(value * (1 - .2 * (ms - release) / (job["limit"] - release))
               for value, ms in zip((.2, .2, 1.), row["splits"], strict=True)
               if release < ms <= job["limit"])


def situation(rng, direction, test=False):
    # Disjoint timing grids. Evaluation also uses different pulse lengths.
    onset = int(rng.integers(0, 16)) * 200 + (1900 if test else 1800)
    duration = int(rng.choice([180, 260] if test else [120, 200, 280]))
    return dict(seed=int(rng.integers(1, 2**63, dtype=np.uint64)), onset=onset,
                duration=duration, direction=direction, limit=36000 if test else 18000)


def update(theta, noise, differences):
    # Antithetic evolution strategies. Bound the readout's departure from DAgger.
    gradient = np.asarray(differences) @ noise
    candidate = theta + .055 * gradient / max(np.linalg.norm(gradient), 1.)
    return candidate / max(1., np.linalg.norm(candidate) / .25)


def learn(pool):
    rng = np.random.default_rng(671302)
    theta = np.zeros(32)
    history = []
    for step in range(12):
        noise = rng.standard_normal((12, 32))
        jobs = []
        for i, direction in enumerate([4, 8, 4, 8] * 3):
            case = situation(rng, direction)
            for sign in (1, -1):
                jobs.append(dict(case, delta=(theta + sign * .04 * noise[i]).tolist()))
        batches = [(track, "dagger-memory", jobs[i*8:i*8+8]) for i, track in enumerate(TRACKS)]
        rows = [r for group in pool.map(simulate, batches) for r in group]
        if any(a["start"] != b["start"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
            raise ValueError("unmatched training starts")
        returns = np.array([reward(j, r) for j, r in zip(jobs, rows, strict=True)])
        differences = returns[::2] - returns[1::2]
        theta = update(theta, noise, differences)
        history.append(dict(step=step+1, delta=theta.tolist(), jobs=jobs, results=rows))
        print(step+1, "informative pairs", np.count_nonzero(differences),
              "reward", returns.mean(), "norm", np.linalg.norm(theta), flush=True)
    return history


def main():
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock, (BASE / "writer.lock").open("a") as base:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(base, fcntl.LOCK_SH | fcntl.LOCK_NB)
        parent = (BASE / "current").resolve(strict=True)
        with ThreadPoolExecutor(3) as pool:
            history = learn(pool)
        with continuous.staging(ROOT) as folder:
            for name in ("direct.json", "forecast.json", "predictive.json",
                         "model.json", "correction.json"):
                shutil.copyfile(parent / name, folder / name)
            (folder / "rescue.json").write_text(json.dumps(history[-1]["delta"], allow_nan=False))
            continuous.publish(folder, dict(parent=parent.name, history=history))


if __name__ == "__main__":
    main()
