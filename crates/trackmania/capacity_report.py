"""Evaluate four matched System One architectures with the same delayed planner."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial

import capacity
import joint_report
import opening_report

OUTPUT = joint_report.OUTPUT.parent / "capacity"
UNSEEN = [line.split()[0] for line in joint_report.CAMPAIGN.read_text().splitlines()
          if line.split()[3] == "test"]


def evaluate():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    probes = joint_report.PROBES
    other = [t for t in joint_report.TRACKS if t not in probes + UNSEEN]
    jobs = [(mode, track, direction) for direction, tracks in
            [("clean", probes), ("left", probes), ("right", probes),
             ("clean", UNSEEN), ("clean", other)]
            for track in tracks for mode in capacity.MODES]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(partial(joint_report.evaluate, output=OUTPUT), jobs))


def repeat_a03():
    jobs = [(mode, "a03", direction) for direction in ("clean", "left", "right")
            for mode in capacity.MODES]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(partial(joint_report.evaluate, output=OUTPUT, seed=642981, extra=True), jobs))


def read(mode, *, extra=False, output=OUTPUT):
    tracks = ["a03"] if extra else joint_report.TRACKS
    probes = ["a03"] if extra else joint_report.PROBES
    clean = opening_report.read(f"{mode}-clean", tracks, extra, output=output)
    forced = {}
    for direction in ("left", "right"):
        rows = opening_report.read(f"{mode}-{direction}", probes, extra, output=output)
        if any(k not in clean for k in rows):
            raise ValueError("different clean and disturbed starts")
        forced.update({(direction, *k): v for k, v in rows.items()})
    return clean, forced


def report(extra=False):
    baseline = read("small", extra=extra)
    for mode in capacity.MODES:
        clean, forced = read(mode, extra=extra)
        if clean.keys() != baseline[0].keys() or forced.keys() != baseline[1].keys():
            raise ValueError("unmatched starts across architectures")
        unseen = {k: v for k, v in clean.items() if k[0] in UNSEEN}
        print(mode)
        for name, rows in (("clean", clean), ("forced", forced), ("unseen", unseen)):
            if not rows:
                continue
            gates = sum(int(a > 0) + int(b > 0) for a, b, _ in rows.values())
            wins = [(k[:-3], t) for k, (_, _, t) in rows.items() if t]
            print(name, len(rows), "runs,", gates, "checkpoints,", len(wins), "finishes", wins)
        # Disturbances can assist as well as harm. Separate starts where
        # control was already good enough to finish without intervention.
        paired = [v for k, v in forced.items() if clean[k[1:]][2]]
        for direction in ("left", "right"):
            wins = sum(t > 0 for k, (_, _, t) in forced.items() if k[0] == direction)
            print(direction, wins, "finishes")
        print("retained", sum(t > 0 for _, _, t in paired), "of", len(paired),
              "disturbances on successful clean starts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        with (capacity.ROOT / "writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            evaluate()
            repeat_a03()
    report()
    print("Additional A03 starts")
    report(extra=True)
