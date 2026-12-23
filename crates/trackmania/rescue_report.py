"""Matched clean and randomly disturbed driving for the recovery experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from statistics import mean

import numpy as np

from correction_report import UNSEEN
import dagger
import rescue
import practice
import train

OUTPUT = practice.ROOT / "local/evaluation/rescue"
MODES = ("dagger", "dagger-memory", "rescue")
TRACKS = (*rescue.TRACKS, *UNSEEN)


def cases():
    rng = np.random.default_rng(803941)
    for _ in range(8):
        job = rescue.situation(rng, 0, test=True)
        for direction in (0, 4, 8):
            yield dict(job, direction=direction)


def evaluate(job):
    track, mode = job
    jobs = list(cases())
    results = rescue.simulate((track, mode, jobs))
    root = train.ROOT / mode
    snapshot = (root / "current").resolve(strict=True).name
    data = dict(snapshot=snapshot, jobs=jobs, results=results)
    (OUTPUT / f"{track}-{mode}.json").write_text(json.dumps(data, allow_nan=False))
    print(track, mode, flush=True)


def run(modes=MODES):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        parents = stack.enter_context(dagger.snapshots())
        if "rescue" in modes:
            lock = stack.enter_context((rescue.ROOT / "writer.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            state = json.loads((rescue.ROOT / "current/state.json").read_text())
            if state["parent"] != parents[-1].name:
                raise ValueError("recovery training used a different parent")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(evaluate, [(track, mode) for track in TRACKS for mode in modes]))


def read(tracks):
    snapshots = {mode: (train.ROOT / mode / "current").resolve(strict=True).name for mode in MODES}
    return read_matched(OUTPUT, tracks, list(cases()), snapshots)


def read_matched(output, tracks, jobs, snapshots):
    starts = {}
    datasets = {}
    for mode, snapshot in snapshots.items():
        data = {}
        for track in tracks:
            record = json.loads((output / f"{track}-{mode}.json").read_text())
            if record["jobs"] != jobs or record["snapshot"] != snapshot:
                raise ValueError("schedule or checkpoint mismatch")
            for job, row in zip(jobs, record["results"], strict=True):
                start = track, job["seed"]
                if starts.setdefault(start, row["start"]) != row["start"]:
                    raise ValueError("unmatched driving starts")
                if tuple(x > 0 for x in row["frames"]) != (track not in UNSEEN, track in UNSEEN):
                    raise ValueError("unexpected correction activity")
                if not 0 <= row["changes"] <= job["duration"] // 20:
                    raise ValueError("invalid override count")
                if job["direction"] == 0 and row["changes"]:
                    raise ValueError("override during clean drive")
                data[(*start, job["direction"])] = dict(row, reward=rescue.reward(job, row),
                                                       decisions=job["duration"] // 20)
        datasets[mode] = data
    return datasets


def finished(row):
    return row["splits"][2] > 0


def subsets(groups):
    before, after = groups["dagger-memory"], groups["rescue"]
    clean = [k for k in before if not k[-1]]
    forced = [k for k in before if k[-1]]
    shared = [k for k in forced if all(finished(g[(*k[:2], 0)]) for g in (before, after))]
    strong = [k for k in forced if all(2*g[k]["changes"] >= g[k]["decisions"]
                                       for g in (before, after))]
    return {"clean": clean, "forced": forced, "half changed for parent and child": strong,
            "shared clean successes": shared,
            "shared successes with half changed": [k for k in shared if k in strong]}


def summarize(groups):
    for label, keys in subsets(groups).items():
        if not keys:
            continue
        print(label, len(keys))
        for mode, group in groups.items():
            rows = [group[k] for k in keys]
            gates = sum(ms > 0 for row in rows for ms in row["splits"][:2])
            print(mode, "finishes", sum(map(finished, rows)), "gates", gates,
                  "return", round(mean(r["reward"] for r in rows), 4))
        pairs = [(finished(groups["dagger-memory"][k]), finished(groups["rescue"][k]))
                 for k in keys]
        print("gained", pairs.count((False, True)), "lost", pairs.count((True, False)))


def training_report():
    folder = (rescue.ROOT / "current").resolve(strict=True)
    state = json.loads((folder / "state.json").read_text())
    if state["parent"] != (rescue.BASE / "current").resolve(strict=True).name:
        raise ValueError("recovery parent changed")
    test_seeds = {job["seed"] for job in cases()}
    counts = np.zeros(len(rescue.TRACKS), dtype=int)
    theta = np.zeros(32)
    for entry in state["history"]:
        jobs = entry["jobs"]
        if any(j["seed"] in test_seeds for j in jobs):
            raise ValueError("training start in evaluation")
        returns = np.array([rescue.reward(j, r)
                            for j, r in zip(jobs, entry["results"], strict=True)])
        diff = returns[::2] - returns[1::2]
        counts += np.count_nonzero(diff.reshape(len(counts), -1), axis=1)
        deltas = np.array([job["delta"] for job in jobs])
        if not np.allclose((deltas[::2] + deltas[1::2]) / 2, theta, atol=1e-10, rtol=0):
            raise ValueError("unpaired steering perturbations")
        theta = rescue.update(theta, (deltas[::2] - deltas[1::2]) / .08, diff)
    if not np.allclose(theta, json.loads((folder / "rescue.json").read_text()), atol=1e-10, rtol=0):
        raise ValueError("steering weights disagree with logged returns")
    print("pairs with different returns", dict(zip(rescue.TRACKS, counts.tolist())))


def report():
    training_report()
    for tracks in (rescue.TRACKS, UNSEEN):
        groups = read(tracks)
        print(*tracks)
        summarize(groups)
        for track in tracks:
            print(track)
            summarize({m: {k: v for k, v in g.items() if k[0] == track}
                       for m, g in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        run()
    report()
