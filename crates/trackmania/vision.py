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


class Encoder:
    """Pointwise RGB network and optimizer, updated only after complete rollouts."""

    def __init__(self):
        rng = np.random.default_rng(930)
        self.params = [rng.normal(0, .15, (96, 32)).astype(np.float32), np.zeros(32, np.float32),
                       rng.normal(0, .15, 32).astype(np.float32), np.zeros(1, np.float32)]
        self.moments = [[np.zeros_like(p) for p in self.params] for _ in range(2)]
        self.step = 0

    def forward(self, inputs):
        w, b, v, c = self.params
        h = np.tanh(inputs @ w + b)
        return h, 1 / (1 + np.exp(-(h @ v + c)))

    def update(self, samples, steps, rate):
        counts = np.stack([np.bincount(x, minlength=32768) for x in samples.T], axis=1)
        keys = np.flatnonzero(counts.sum(1))
        x = rgb(keys)
        for _ in range(steps):
            self.step += 1
            h, pred = self.forward(x)
            dz = ((counts[keys].sum(1)*pred - counts[keys, 0]) / counts.sum()).astype(np.float32)
            dh = dz[:, None] * self.params[2] * (1 - h*h)
            grads = [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum()]
            train.adam(self.params, *self.moments, grads, self.step, rate)

    def table(self):
        return np.rint(64*self.forward(rgb(np.arange(32768)))[1]).astype(np.uint8)

    def save(self):
        arrays = dict(encoder_step=self.step)
        for i, group in enumerate([self.params, *self.moments]):
            for j, array in enumerate(group):
                arrays[f"rgb_{i}_{j}"] = array
        return arrays

    @classmethod
    def restore(cls, data):
        model = cls()
        model.step = int(data["encoder_step"])
        for i, group in enumerate([model.params, *model.moments]):
            for j, array in enumerate(group):
                array[:] = data[f"rgb_{i}_{j}"]
        return model


def fit(samples):
    encoder = Encoder()
    encoder.update(samples, 200, .02)
    return encoder.table()


def pretrained():
    with np.load(ROOT / "samples.npz") as samples:
        encoder = Encoder()
        encoder.update(np.concatenate([samples[k][:-1].reshape(-1, 2) for k in world.MAPS]), 200, .02)
        return encoder


def train_encoder():
    table = pretrained().table()
    with np.load(ROOT / "samples.npz") as samples:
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
