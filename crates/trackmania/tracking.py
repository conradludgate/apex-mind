"""Fit visually corrected opening strategies on training demonstrations."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import shutil
import subprocess

import numpy as np

import capacity
import continuous
import manoeuvres
import practice
import train

ROOT = train.ROOT / "tracking"
OUTPUT = practice.ROOT / "local/evaluation/tracking"


def plan(path, gain, feedback, damping, sync, influence=1., pace=1.):
    data = np.fromfile(path, np.uint8).reshape(-1, 801)
    masks = data[::5, 1:].tolist()
    keys = data[:, 0]
    steering = ((keys & 8) > 0).astype(float) - ((keys & 4) > 0)
    bins = np.pad(steering, (0, -len(keys) % 5)).reshape(-1, 5).mean(1)
    return dict(cues=masks[:1], steering=bins.tolist(), gain=gain, pace=pace, influence=influence,
                reference=dict(masks=masks, feedback=feedback, damping=damping, sync=sync))


def episode(job):
    track, seed, candidate, limit = job
    result = subprocess.run([practice.BINARY, "--trial", track, str(seed), str(candidate),
                             str(limit), "--tracking"], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return dict(track=track, seed=seed, candidate=candidate, **json.loads(result.stdout))


def practice_round(plans, seeds, limits, log):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True)
    for key, (_, strategy) in plans.items():
        (ROOT / f"{key}.json").write_text(json.dumps([strategy], allow_nan=False))
    jobs = [(track, int(seed), key, limits[track]) for seed in seeds
            for key, (track, _) in plans.items()]
    with ThreadPoolExecutor(5) as pool, (OUTPUT / log).open("w") as file:
        for row in pool.map(episode, jobs):
            print(json.dumps(row), file=file, flush=True)


def paths(track):
    training, _ = manoeuvres.split(train.ROOT)
    # The dataset generator cycles through three camera pitches, skipping
    # the held-out entries. Use only the central pitch from training.
    laps = [p for p in training if p.parent.parent.name == track]
    return [p for p, i in zip(laps, range(7), strict=True)
            if (100 + int(track[1:]) + i) % 3 == 0]


def screen():
    limits = dict(a04=11000, a10=15000, a02=23000, a05=24000, a01=32000,
                  a03=26000, a11=25000, a12=18000)
    plans = {}
    for track in limits:
        for path in paths(track):
            for config in [(1., .1, 5., .08), (1.3, .22, 7., .1), (.9, .05, 3., .04)]:
                plans[100+len(plans)] = (track, plan(path, *config))
    seeds = np.random.default_rng(62378).integers(1, 2**63, 2, dtype=np.uint64)
    practice_round(plans, seeds, limits, "central.jsonl")


def tune():
    rng = np.random.default_rng(1733)
    training, _ = manoeuvres.split(train.ROOT)
    plans = {}
    limits = dict(a03=32000, a04=11000, a05=25000, a10=17000, a01=36000)
    for track, name, initial in [
            ("a04", "1098301", (1., .1, 5., .08)),
            ("a03", "13691111", (1.3, .22, 7., .1)),
            ("a05", "ghost-0", (1., .1, 5., .08)),
            ("a10", "4533149", (1., .1, 5., .08)),
            ("a01", "ghost-1", (1., .1, 5., .08))]:
        path = next(p for p in training if p.stem == name and p.parent.parent.name == track)
        for i in range(12):
            config = initial if i == 0 else (
                rng.uniform(.7, 1.6), rng.uniform(.04, .24), rng.uniform(2, 11),
                rng.uniform(.015, .14), rng.uniform(.74, 1.), rng.uniform(.94, 1.06))
            strategy = plan(path, *config)
            if track == "a04":
                # This lap uses a different camera pitch. Select it using
                # a training cue from the deployment camera.
                strategy["cues"] = plan(paths(track)[0], *initial)["cues"]
            plans[200+len(plans)] = (track, strategy)
    seeds = rng.integers(1, 2**63, 3, dtype=np.uint64)
    practice_round(plans, seeds, limits, "tune.jsonl")


def validate():
    candidates = dict(a04=[105, 204, 205, 200], a10=[109, 241, 246], a05=[121, 227, 124])
    plans = {key: (track, json.loads((ROOT / f"{key}.json").read_text())[0])
             for track, keys in candidates.items() for key in keys}
    seeds = np.random.default_rng(65916).integers(1, 2**63, 8, dtype=np.uint64)
    practice_round(plans, seeds, dict(a04=12000, a10=21000, a05=30000), "validation.jsonl")


def select(rows):
    winners = {}
    for track in sorted({row["track"] for row in rows}):
        group = [r for r in rows if r["track"] == track]
        seeds = {r["seed"] for r in group}
        scores = {}
        for key in sorted({r["candidate"] for r in group}):
            trials = [r for r in group if r["candidate"] == key]
            if len(seeds) != 8 or len(trials) != 8 or {r["seed"] for r in trials} != seeds:
                raise ValueError("incomplete validation group")
            finishes = [r["splits"][2] for r in trials if r["splits"][2]]
            if finishes:
                scores[key] = (len(finishes), -sum(finishes))
        if scores:
            winners[track] = max(scores, key=scores.get)
    return winners


def publish():
    rows = [json.loads(line) for line in (OUTPUT / "validation.jsonl").read_text().splitlines()]
    winners = select(rows)
    print(winners, flush=True)
    base = (capacity.ANTICIPATION / "current").resolve(strict=True)
    plans = json.loads((base / "model.json").read_text())
    for key in winners.values():
        strategy = json.loads((ROOT / f"{key}.json").read_text())[0]
        plans = [p for p in plans if strategy["cues"][0] not in p["cues"]]
        plans.append(strategy)
    with continuous.staging(ROOT) as folder:
        for name in ("direct.json", "forecast.json", "predictive.json"):
            shutil.copyfile(base / name, folder / name)
        (folder / "model.json").write_text(json.dumps(plans, allow_nan=False))
        continuous.publish(folder, dict(parent=base.name, winners=winners))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock, (capacity.ANTICIPATION / "writer.lock").open("a") as base:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(base, fcntl.LOCK_SH | fcntl.LOCK_NB)
        screen()
        tune()
        validate()
        publish()
