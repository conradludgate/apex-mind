"""Compare learned and hand-designed steering on matched starts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json

import correction
import joint_report
import opening_report
import tracking
import tracking_report

OUTPUT = correction.OUTPUT
UNSEEN = [line.split()[0] for line in joint_report.CAMPAIGN.read_text().splitlines()
          if line.split()[3] == "test"]
PROBES = tracking_report.PROBES
DIRECTIONS = ("left", "right")


def evaluate():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    jobs = [(mode, t, d) for d in ("clean", *DIRECTIONS)
            for t in (joint_report.TRACKS if d == "clean" else (*PROBES, *UNSEEN))
            for mode in ("tracking", "correction")]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run, jobs))


def run(job):
    joint_report.evaluate(job, output=OUTPUT, seed=tracking_report.SEED, extra=True)
    print(job, flush=True)


def read(mode, direction, tracks):
    return opening_report.read(f"{mode}-{direction}", tracks, extra=True, output=OUTPUT)


def paired(tracks, directions):
    rows = []
    for mode in ("tracking", "correction"):
        trials = {}
        for direction in directions:
            group = read(mode, direction, tracks)
            trials.update({(direction, *key): value for key, value in group.items()})
        rows.append(trials)
    if rows[0].keys() != rows[1].keys():
        raise ValueError("unmatched hand and learned starts")
    return rows


def summarize(label, rows):
    before, after = rows
    print(label, len(before), "starts")
    for name, group in zip(("tracking", "correction"), rows, strict=True):
        gates = sum(int(a > 0) + int(b > 0) for a, b, _ in group.values())
        times = [t for _, _, t in group.values() if t]
        print(name, gates, "checkpoints,", len(times), "finishes")
    print("gained", sum(not before[k][2] and after[k][2] > 0 for k in before),
          "lost", sum(not after[k][2] and before[k][2] > 0 for k in before))


def activation(track, directions):
    actual = [0, 0]
    for direction in directions:
        with (OUTPUT / f"extra-correction-{direction}-{track}.csv").open() as file:
            for row in csv.DictReader(file):
                if int(row["trial"]):
                    for i, field in enumerate(("reference_frames", "forecast_frames")):
                        actual[i] += int(row[field])
    return actual


def report():
    campaign = paired(joint_report.TRACKS, ["clean"])
    summarize("campaign", campaign)
    for tracks, label in ((PROBES, "familiar"), (correction.TRACKS, "with reference"), (UNSEEN, "unseen")):
        clean = paired(tracks, ["clean"])
        forced = paired(tracks, DIRECTIONS)
        summarize(label + " clean", clean)
        summarize(label + " disturbed", forced)
        # Condition on the same clean successes to avoid survivorship bias.
        common = {k[1:] for k in clean[0] if clean[0][k][2] and clean[1][k][2]}
        if any(("clean", *k[1:]) not in clean[0] for k in forced[0]):
            raise ValueError("disturbed start differs from clean")
        if common:
            summarize(label + " disturbed on shared clean finishes",
                      [{k: v for k, v in group.items() if k[1:] in common} for group in forced])
        for track in tracks:
            if tracks == PROBES and track in correction.TRACKS:
                continue
            counts = activation(track, ["clean", *DIRECTIONS])
            print(track, "reference and forecast-only frames", counts)
            if track in UNSEEN and (counts[0] or not counts[1]):
                raise ValueError(f"unexpected reference or missing forecast on {track}")
            for name, pair in (("clean", clean), ("disturbed", forced)):
                groups = [[v for k, v in group.items() if k[1] == track] for group in pair]
                print(name, "checkpoints", [sum(int(a > 0) + int(b > 0) for a, b, _ in g) for g in groups],
                      "finishes", [sum(t > 0 for _, _, t in g) for g in groups])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        with ((correction.ROOT / "writer.lock").open("a") as lock,
              (tracking.ROOT / "writer.lock").open("a") as base):
            for handle in (lock, base):
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            state = json.loads((correction.ROOT / "current/state.json").read_text())
            if state["parent"] != (tracking.ROOT / "current").resolve().name:
                raise ValueError("tracking checkpoint changed since training")
            evaluate()
    report()
