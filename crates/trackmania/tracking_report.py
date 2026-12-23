"""Matched clean campaign and steering stress tests on fresh starts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
import json

import numpy as np

import capacity
import joint
import joint_report
import opening_report
import tracking

SEED = 943752
PROBES = ("a03", "a04", "a05", "a10")


def evaluate(mode):
    if mode == "anticipation":
        jobs = [(mode, t, "clean") for t in winners()]
    else:
        jobs = [(mode, t, d) for d in ("clean", "left", "right")
                for t in (joint_report.TRACKS if d == "clean" else PROBES)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(partial(joint_report.evaluate, output=tracking.OUTPUT, seed=SEED, extra=True), jobs))


def winners():
    return json.loads((tracking.ROOT / "current/state.json").read_text())["winners"]


def ablate():
    # Repeat validation after disabling image matching and steering corrections.
    # Keep the selected steering sequence and all other weights identical.
    plans = {}
    for track, key in winners().items():
        strategy = json.loads((tracking.ROOT / f"{key}.json").read_text())[0]
        del strategy["reference"]
        plans[key+1000] = track, strategy
    seeds = np.random.default_rng(65916).integers(1, 2**63, 8, dtype=np.uint64)
    tracking.practice_round(plans, seeds, dict(a04=12000, a10=21000, a05=30000), "ablation.jsonl")


def read(mode):
    clean = opening_report.read(f"{mode}-clean", joint_report.TRACKS, True, output=tracking.OUTPUT)
    forced = {}
    for direction in ("left", "right"):
        trials = opening_report.read(f"{mode}-{direction}", PROBES, True, output=tracking.OUTPUT)
        if not trials.keys() <= clean.keys():
            raise ValueError("unmatched disturbances")
        forced.update({(direction, *k): v for k, v in trials.items()})
    return clean, forced


def controls():
    trials = {}
    selected = winners()
    for log in ("validation", "ablation"):
        rows = [json.loads(line) for line in (tracking.OUTPUT / f"{log}.jsonl").read_text().splitlines()]
        offset = 1000 if log == "ablation" else 0
        trials[log] = {(r["track"], r["seed"]): r["splits"][2] for r in rows
                       if r["candidate"] - offset == selected.get(r["track"])}
    if trials["validation"].keys() != trials["ablation"].keys() or len(trials["validation"]) != 8*len(selected):
        raise ValueError("mismatched validation samples")
    for log, results in trials.items():
        print(log, sum(t > 0 for t in results.values()), "of", len(results), "finishes")
    before = opening_report.read("anticipation-clean", selected, True, output=tracking.OUTPUT)
    after = opening_report.read("tracking-clean", selected, True, output=tracking.OUTPUT)
    if before.keys() != after.keys():
        raise ValueError("unmatched strategy comparison")
    for track in selected:
        print(track, "anticipation and tracking finishes",
              [sum(v[2] > 0 for k, v in rows.items() if k[0] == track) for rows in (before, after)])


def report():
    controls()
    baseline = read("joint")
    unseen = [line.split()[0] for line in joint_report.CAMPAIGN.read_text().splitlines()
              if line.split()[3] == "test"]
    for mode in ("joint", "tracking"):
        clean, forced = read(mode)
        if clean.keys() != baseline[0].keys() or forced.keys() != baseline[1].keys():
            raise ValueError("unmatched evaluation starts")
        print(mode)
        for name, rows in (("clean", clean), ("disturbed", forced),
                           ("unseen", {k: v for k, v in clean.items() if k[0] in unseen})):
            gates = sum(int(a > 0) + int(b > 0) for a, b, _ in rows.values())
            print(name, len(rows), "starts,", gates, "checkpoints,",
                  sum(t > 0 for _, _, t in rows.values()), "finishes")
        for track in joint_report.TRACKS:
            times = [t for k, (_, _, t) in clean.items() if k[0] == track and t]
            disturbed = [t for k, (_, _, t) in forced.items() if k[1] == track and t]
            print(track, "clean", len(times), times, "disturbed", len(disturbed))
        paired = [v for k, v in forced.items() if clean[k[1:]][2]]
        print("retained", sum(t > 0 for _, _, t in paired), "of", len(paired),
              "disturbances on successful clean starts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        with ((tracking.ROOT / "writer.lock").open("a") as lock,
              (joint.ROOT / "writer.lock").open("a") as base,
              (capacity.ANTICIPATION / "writer.lock").open("a") as student):
            for handle in (lock, base, student):
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            for child, parent in [(tracking.ROOT, capacity.ANTICIPATION), (capacity.ANTICIPATION, joint.ROOT)]:
                expected = json.loads((child / "current/state.json").read_text())["parent"]
                if (parent / "current").resolve().name != expected:
                    raise ValueError("practice checkpoint changed since training")
            ablate()
            for mode in ("joint", "tracking", "anticipation"):
                evaluate(mode)
    report()
