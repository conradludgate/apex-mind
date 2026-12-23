"""Fit a shared RGB encoder from autonomous drives, with the round 36 policy fixed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import motivation
import school
import train
import world

ROOT = train.ROOT / "vision"
REPORT = world.REPORT.parent / "vision"


def collect(pool):
    ROOT.mkdir(exist_ok=True)
    samples = {}
    for track in world.MAPS:
        jobs = [dict(j, sample_rgb=True, limit=10000) for j in school.scenarios(87425, 5)[::3]]
        rows = world.run(pool, "world", [track]*len(jobs), jobs)
        samples[track] = np.asarray([r["samples"] for r in rows], np.uint16).reshape(5, -1, 2)
        print(track, samples[track].shape, flush=True)
    np.savez_compressed(ROOT / "samples.npz", **samples)


def rgb(keys):
    # Three categorical channel values give the pointwise network 96 inputs.
    bins = np.stack(np.unravel_index(keys, (32, 32, 32)), axis=-1)
    return np.eye(32, dtype=np.float32)[bins].reshape(-1, 96)


def fit(samples):
    counts = np.stack([np.bincount(x, minlength=32768) for x in samples.T], axis=1)
    keys = np.flatnonzero(counts.sum(1))
    x = rgb(keys)
    rng = np.random.default_rng(930)
    params = [rng.normal(0, .15, (96, 32)).astype(np.float32), np.zeros(32, np.float32),
              rng.normal(0, .15, 32).astype(np.float32), np.zeros(1, np.float32)]
    moments = [[np.zeros_like(p) for p in params] for _ in range(2)]
    w, b, v, c = params

    def forward(inputs):
        h = np.tanh(inputs @ w + b)
        return h, 1 / (1 + np.exp(-(h @ v + c)))

    for step in range(1, 201):
        h, pred = forward(x)
        dz = ((counts[keys].sum(1)*pred - counts[keys, 0]) / counts.sum()).astype(np.float32)
        dh = dz[:, None] * v * (1 - h*h)
        grads = [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum()]
        train.adam(params, *moments, grads, step, .02)
    return np.rint(64*forward(rgb(np.arange(32768)))[1]).astype(np.uint8)


def train_encoder():
    with np.load(ROOT / "samples.npz") as samples:
        table = fit(np.concatenate([samples[k][:-1].reshape(-1, 2) for k in world.MAPS]))
        for k in world.MAPS:
            held = table[samples[k][-1]] / 64
            print(k, "held-out centre and edge means", held.mean(0), flush=True)
    source = json.loads((train.ROOT / "deep-world.json").read_text())
    source["vision"] = table.tolist()
    school.save(train.ROOT / "deep-vision.json", source)
    source["vision"] = np.where(table >= 58, 64, 0).tolist()
    school.save(train.ROOT / "deep-sharp.json", source)


def evaluate(pool, mode):
    REPORT.mkdir(parents=True, exist_ok=True)
    for suffix in (*world.MAPS, "fresh"):
        base = json.loads((world.REPORT / f"world-{suffix}.json").read_text())
        jobs = base["jobs"]
        track = "a03" if suffix == "fresh" else suffix
        rows = world.run(pool, mode, [track]*len(jobs), jobs)
        if any(r["start"] != b["start"] for r, b in zip(rows, base["results"], strict=True)):
            raise ValueError("unmatched evaluation")
        school.save(REPORT / f"{mode}-{suffix}.json", dict(jobs=jobs, results=rows))
        print(suffix, motivation.crossings(base["results"]), motivation.crossings(rows), flush=True)


def report(step):
    if json.loads((REPORT / "panel.json").read_text())["step"] != step:
        raise ValueError("policy changed, repeat with --run")
    for suffix in (*world.MAPS, "fresh"):
        data = json.loads((world.REPORT / f"world-{suffix}.json").read_text())
        jobs = data["jobs"]
        starts = [r["start"] for r in data["results"]]
        for mode in ("world", "vision", "sharp"):
            if mode != "world":
                data = json.loads((REPORT / f"{mode}-{suffix}.json").read_text())
            rows = data["results"]
            if jobs != data["jobs"] or starts != [r["start"] for r in rows]:
                raise ValueError("unmatched starts")
            stride = 3 if suffix == "fresh" else 5
            print(suffix, mode, motivation.crossings(rows), "clean", motivation.crossings(rows[::stride]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="collect, fit and evaluate both encodings")
    args = parser.parse_args()
    with (world.ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with np.load(world.ROOT / "state.npz") as state:
            step = int(state["step"])
        for marker in ("panel", "probe"):
            if json.loads((world.REPORT / f"{marker}.json").read_text())["step"] != step:
                parser.error("refresh baseline with world.py --test")
        if args.run:
            REPORT.mkdir(parents=True, exist_ok=True)
            (REPORT / "panel.json").unlink(missing_ok=True)
            with ThreadPoolExecutor(5) as pool:
                collect(pool)
                train_encoder()
                for mode in ("vision", "sharp"):
                    evaluate(pool, mode)
            school.save(REPORT / "panel.json", dict(step=step))
        report(step)


if __name__ == "__main__":
    main()
