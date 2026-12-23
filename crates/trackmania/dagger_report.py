"""Compare the tracker, original learner and both dataset aggregation variants."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import subprocess
from math import isfinite
from statistics import mean

import correction
from correction_report import UNSEEN, DIRECTIONS
import dagger
import joint_report
import opening_report
import practice

OUTPUT = joint_report.OUTPUT.parent / "dagger"
SEED = 754391
CONDITIONS = ("clean", *DIRECTIONS)


def run(job):
    joint_report.evaluate(job, output=OUTPUT, seed=SEED, extra=True)
    print(job, flush=True)


def probe(job):
    mode, track = job
    cmd = [practice.BINARY, "--recovery", track, "12", str(SEED), "--" + mode]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, check=True)
    (OUTPUT / f"probe-{mode}-{track}.csv").write_bytes(result.stdout)
    print(job, flush=True)


def probes(modes):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(probe, [(mode, track) for track in (*correction.TRACKS, *UNSEEN)
                              for mode in modes]))


def evaluate(modes):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    jobs = [(mode, track, direction) for track in (*correction.TRACKS, *UNSEEN)
            for direction in CONDITIONS for mode in modes]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run, jobs))


def read(mode, tracks):
    rows = {}
    for direction in CONDITIONS:
        name = f"{mode}-{direction}"
        group = opening_report.read(name, tracks, extra=True, output=OUTPUT)
        rows.update({(direction, *key): value for key, value in group.items()})
        if mode != "tracking":
            for track in tracks:
                with (OUTPUT / f"extra-{name}-{track}.csv").open() as file:
                    for row in csv.DictReader(file):
                        if int(row["trial"]) == 0:
                            continue
                        ref, forecast = int(row["reference_frames"]), int(row["forecast_frames"])
                        if (ref > 0, forecast > 0) != (track not in UNSEEN, track in UNSEEN):
                            raise ValueError(f"unexpected correction activity in {name} on {track}")
    return rows


def summarize(rows):
    clean = {k[1:] for k in rows[0] if k[0] == "clean"}
    expected = {(d, *k) for d in CONDITIONS for k in clean}
    if any(group.keys() != expected for group in rows):
        raise ValueError("unmatched starts")
    common = {k for k in clean if all(group["clean", *k][2] for group in rows)}
    for name, starts, directions in (("clean", clean, ["clean"]),
                                     ("disturbed", clean, DIRECTIONS),
                                     ("left", clean, ["left"]),
                                     ("right", clean, ["right"]),
                                     ("shared clean successes disturbed", common, DIRECTIONS)):
        keys = [(d, *k) for k in starts for d in directions]
        if not keys:
            continue
        finishes = [sum(group[k][2] > 0 for k in keys) for group in rows]
        gates = [sum(int(group[k][i] > 0) for k in keys for i in range(2)) for group in rows]
        print(name, len(keys), "finishes", finishes, "checkpoints", gates)
        if name not in ("clean", "disturbed"):
            continue
        for a, b in ((1, 2), (2, 3)):
            gains = sum(not rows[a][k][2] and rows[b][k][2] > 0 for k in keys)
            losses = sum(not rows[b][k][2] and rows[a][k][2] > 0 for k in keys)
            print(dagger.MODES[b], "gained", gains, "lost", losses)


def distances(mode, tracks, rows):
    data = {}
    for track in tracks:
        with (OUTPUT / f"probe-{mode}-{track}.csv").open() as file:
            for row in csv.DictReader(file):
                key = (row["steering"], row["map"], int(row["trial"]), "elevated",
                       row["lateral_m"], row["forward_mps"])
                if key in data or row["map"] != track:
                    raise ValueError("unexpected recovery probe")
                overrides = int(row["overrides"])
                distances_m = float(row["initial_m"]), float(row["distance_1s_m"])
                if not 0 <= overrides <= 12 or not all(isfinite(x) and x >= 0 for x in distances_m):
                    raise ValueError("invalid recovery measurement")
                data[key] = (overrides, *distances_m)
    if data.keys() != {key for key in rows if key[0] in DIRECTIONS}:
        raise ValueError("unmatched recovery probes")
    return data


def recovery(rows, measurements):
    for side in DIRECTIONS:
        keys = [k for k in measurements[0] if k[0] == side]
        for i, label in ((0, "overrides"), (2, "distance after 1 s (m)")):
            print(side, "mean", label, [round(mean(p[k][i] for k in keys), 3)
                                       for p in measurements])
    for minimum in (1, 6):
        affected = {k for k in measurements[0] if all(p[k][0] >= minimum for p in measurements)}
        print("minimum changed decisions per driver", minimum, "matched disturbances", len(affected))
        if not affected:
            continue
        for mode, group, probe in zip(dagger.MODES, rows, measurements, strict=True):
            stats = [round(mean(probe[k][i] for k in affected), 3) for i in range(3)]
            print(mode, "mean overrides, initial m, after 1 s m", stats,
                  "finishes", sum(group[k][2] > 0 for k in affected))


def report():
    print(*dagger.MODES)
    for tracks in (correction.TRACKS, UNSEEN):
        rows = [read(mode, tracks) for mode in dagger.MODES]
        measurements = [distances(mode, tracks, group)
                        for mode, group in zip(dagger.MODES, rows, strict=True)]
        print(*tracks)
        summarize(rows)
        recovery(rows, measurements)
        for track in tracks:
            print(track)
            summarize([{k: v for k, v in group.items() if k[1] == track} for group in rows])
            recovery(rows, [{k: v for k, v in probe.items() if k[1] == track}
                            for probe in measurements])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        with dagger.snapshots():
            evaluate(dagger.MODES)
            probes(dagger.MODES)
    report()
