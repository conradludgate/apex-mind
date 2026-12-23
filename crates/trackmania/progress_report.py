"""Compare matched sparse and value-guided updates before and after adding maps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import practice
import progress
import rescue
import rescue_report

OUTPUT = practice.ROOT / "local/evaluation/progress"
MODES = ("dagger-memory", *progress.MODES)


def cases():
    rng = np.random.default_rng(306229)
    for _ in range(8):
        job = rescue.situation(rng, 0, test=True)
        for direction in (0, 4, 8):
            yield dict(job, direction=direction)


def run(job):
    track, mode = job
    jobs = list(cases())
    rows = rescue.simulate((track, mode, jobs))
    snapshot = (progress.ROOT / "current").resolve(strict=True)
    data = dict(snapshot=snapshot.name, jobs=jobs, results=rows)
    (OUTPUT / f"{track}-{mode}.json").write_text(json.dumps(data, allow_nan=False))
    print(track, mode, flush=True)


def evaluate():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (progress.ROOT / "writer.lock").open("a") as lock, (rescue.BASE / "writer.lock").open("a") as base:
        for handle in (lock, base):
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        state = json.loads((progress.ROOT / "current/state.json").read_text())
        if state["parent"] != (rescue.BASE / "current").resolve(strict=True).name:
            raise ValueError("progress training used a different parent")
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(run, [(t, mode) for t in rescue_report.TRACKS for mode in MODES]))
            list(pool.map(assess, rescue_report.TRACKS))


def assess(track):
    # Replay the fixed parent for direct calibration. Keep test observations
    # in memory only. No feedback from these runs updates either model.
    folder = (progress.ROOT / "current").resolve(strict=True)
    jobs = [dict(job, record_views=True) for job in cases()]
    rows = rescue.simulate((track, "dagger-memory", jobs))
    episodes = [progress.episode(row) for row in rows]
    x = np.concatenate([ep.observations for ep in episodes])
    y = np.concatenate([ep.returns(progress.HORIZON) for ep in episodes])
    predictions = [np.zeros_like(y)]
    for stage in ("initial", "critic"):
        networks = []
        for i in range(2):
            model = progress.value.Value(x.shape[1], 0)
            with np.load(folder / f"{stage}-{i}.npz") as weights:
                model.params = list(weights.values())
            networks.append(model.predict(x))
        predictions.append(np.mean(networks, axis=0))
    # Separate observations preceding feedback from long stretches where
    # predicting zero would look accurate even for a stalled driver.
    positive = y > 0
    data = dict(snapshot=folder.name, jobs=list(cases()), frames=len(y),
                positive=int(positive.sum()),
                positive_errors=[float(np.sum((y[positive] - p[positive])**2)) for p in predictions],
                starts=[r["start"] for r in rows], splits=[r["splits"] for r in rows],
                errors=[float(np.sum((y - pred)**2)) for pred in predictions])
    (OUTPUT / f"assessment-{track}.json").write_text(json.dumps(data, allow_nan=False))
    print(track, "value MSE", np.array(data["errors"]) / len(y), flush=True)


def calibration(tracks, parent, snapshot):
    size = positive = 0
    errors = np.zeros(3)
    positive_errors = np.zeros(3)
    jobs = list(cases())
    for track in tracks:
        record = json.loads((OUTPUT / f"assessment-{track}.json").read_text())
        if record["snapshot"] != snapshot or record["jobs"] != jobs:
            raise ValueError("mismatched value assessment")
        for job, start, splits in zip(jobs, record["starts"], record["splits"], strict=True):
            row = parent[track, job["seed"], job["direction"]]
            if start != row["start"] or splits != row["splits"]:
                raise ValueError("assessment differs from parent drive")
        positive += record["positive"]
        positive_errors += record["positive_errors"]
        size += record["frames"]
        errors += record["errors"]
    print("MSE (zero, one, multi)", size, "frames", errors / size)
    if positive:
        print("MSE before feedback", positive, "frames", positive_errors / positive)


def subsets(groups):
    clean = [k for k in groups[MODES[0]] if not k[-1]]
    forced = [k for k in groups[MODES[0]] if k[-1]]
    common = [k for k in forced if all(rescue_report.finished(g[(*k[:2], 0)])
                                       for g in groups.values())]
    strong = [k for k in forced if all(g[k]["changes"] * 2 >= g[k]["decisions"]
                                       for g in groups.values())]
    return {"clean": clean, "forced": forced, "half changed": strong,
            "common clean": common, "both": [k for k in common if k in strong]}


def summarize(groups):
    for label, keys in subsets(groups).items():
        if not keys:
            continue
        finishes = [[rescue_report.finished(g[k]) for k in keys] for g in groups.values()]
        gates = [sum(ms > 0 for k in keys for ms in g[k]["splits"][:2]) for g in groups.values()]
        print(label, len(keys), "finishes", [sum(f) for f in finishes], "gates", gates)
        if label in ("clean", "forced"):
            for i in (1, 3):
                paired = list(zip(finishes[i], finishes[i+1], strict=True))
                print(MODES[i+1], "gained", paired.count((False, True)),
                      "lost", paired.count((True, False)))


def report():
    snapshot = (progress.ROOT / "current").resolve(strict=True).name
    snapshots = dict.fromkeys(MODES, snapshot)
    print(*MODES)
    for tracks in (rescue.TRACKS, rescue_report.UNSEEN):
        groups = rescue_report.read_matched(OUTPUT, tracks, list(cases()), snapshots)
        print(*tracks)
        calibration(tracks, groups[MODES[0]], snapshot)
        summarize(groups)
        for track in tracks:
            print(track)
            calibration([track], groups[MODES[0]], snapshot)
            summarize({m: {k: v for k, v in g.items() if k[0] == track}
                       for m, g in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        evaluate()
    report()
