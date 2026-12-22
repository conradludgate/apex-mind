"""Optimise the delayed influence policy by paired, whole-lap parameter perturbations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "target/release/examples/a01"
OUTPUT = ROOT / "local/evaluation/practice"


def reward(run):
    first, second, finish = run["splits"]
    progress = 1. if finish else run["progress"]
    checkpoints = int(first > 0) + int(second > 0)
    return progress + .25 * checkpoints + (2. - finish / 60000 if finish else 0.)


def episode(job):
    track, seed, weights = job
    result = subprocess.run([BINARY, "--practice", track, str(seed), json.dumps(weights.tolist())],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f"{track} practice failed: {result.stderr}")
    run = json.loads(result.stdout)
    return dict(track=track, seed=seed, reward=reward(run), **run)


def update(weights, directions, outcomes):
    # With fixed exploration scale the gradient direction is the mean
    # signed reward difference times its perturbation. Bound large updates.
    diffs = []
    for positive, negative in zip(outcomes[::2], outcomes[1::2], strict=True):
        if any(positive[k] != negative[k] for k in ("track", "seed", "start")):
            raise ValueError("unpaired practice starts")
        diffs.append(positive["reward"] - negative["reward"])
    scale = max(.1, np.sqrt(np.mean(np.square(diffs))))
    return weights + .3 * np.mean(directions * np.array(diffs)[:, None], axis=0) / scale


def train(workers):
    manifest = Path(__file__).with_name("smoke") / "campaign.txt"
    maps = [row.split()[0] for row in manifest.read_text().splitlines() if row.split()[3] == "train"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(31337)
    weights = np.zeros(66)
    weights[0] = np.log(1 / 3)  # Start at 25% on every message.
    with ThreadPoolExecutor(workers) as pool, (OUTPUT / "history.jsonl").open("w") as log:
        for generation in range(12):
            directions = rng.standard_normal((len(maps), len(weights)))
            starts = rng.integers(1, 2**63, len(maps), dtype=np.uint64)
            jobs = [(track, int(seed), weights + sign * .45 * direction)
                    for track, seed, direction in zip(maps, starts, directions, strict=True)
                    for sign in (1, -1)]
            outcomes = list(pool.map(episode, jobs))
            weights = update(weights, directions, outcomes)
            record = dict(generation=generation + 1, weights=weights.tolist(), runs=outcomes)
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            print(generation + 1, "mean exploratory reward", np.mean([r["reward"] for r in outcomes]),
                  "finishes", sum(bool(r["splits"][2]) for r in outcomes), flush=True)
    path = ROOT / "local/a01/adaptive.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(weights.tolist(), allow_nan=False))
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    train(parser.parse_args().workers)
