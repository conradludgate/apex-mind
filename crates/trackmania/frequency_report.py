"""Compare matched planner rates on the campaign and separate A03 follow-up."""
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

import manoeuvres
import prediction
from frequency import RATES
from train import ROOT

OUTPUT = ROOT.parent / "evaluation/frequency"


def checked(rows, track, mode):
    """Return ordered identities, including perturbation direction, for pairing."""
    if mode == "recovery":
        expected = [(i, side) for i in range(1, 4) for side in ("left", "right")]
    else:
        expected = [(i, "elevated") for i in range(11 if mode == "extra" else 3)]
    ids = [(int(r["trial"]), r.get("steering", r.get("camera"))) for r in rows]
    if ids != expected or any(r["map"] != track for r in rows):
        raise ValueError(f"incomplete {mode} on {track}")
    starts = [(float(r["lateral_m"]), float(r["forward_mps"])) for r in rows]
    if mode == "recovery" and starts[::2] != starts[1::2]:
        raise ValueError("unmatched left and right disturbances")
    return starts


def read(mode, tracks):
    result = {hz: [] for hz in RATES}
    for track in tracks:
        starts = None
        for hz in RATES:
            with (OUTPUT / f"{mode}-{hz}-{track}.csv").open() as file:
                rows = list(csv.DictReader(file))
            current = checked(rows, track, mode)
            if starts is not None and starts != current:
                raise ValueError(f"unmatched {mode} on {track} at {hz} Hz")
            starts = current
            result[hz].extend(rows[1:] if mode == "extra" else rows)
    return result


def driving(rows):
    wins = [r for r in rows if int(r["finish_ms"])]
    checks = sum(int(r[k] or 0) > 0 for r in rows for k in ("cp1_ms", "cp2_ms"))
    times = " ".join(f"{r['map']}/{r['trial']}={int(r['finish_ms']) / 1000:.2f}" for r in wins)
    return f"{checks} gates, {len(wins)}/{len(rows)} finishes {times}"


def recovery(rows):
    print(f"  {len(rows)} disturbances, initial mean {mean(float(r['initial_m']) for r in rows):.3f} m")
    for t in (1, 2):
        a, b = [[float(r[f"{mode}_{t}s_m"]) for r in rows] for mode in ("plan", "error")]
        delta = [y - x for x, y in zip(a, b, strict=True)]
        print(f"  {t}s plan {mean(a):.3f} m, feedback {mean(b):.3f} m, "
              f"median with feedback {median(b):.3f} m, mean change {mean(delta):+.3f} m, "
              f"at least 1 m closer/farther {sum(d <= -1 for d in delta)}/{sum(d >= 1 for d in delta)}")


def main():
    campaign = Path(__file__).with_name("smoke") / "campaign.txt"
    tracks = {row.split()[0]: row.split()[3] for row in campaign.read_text().splitlines()}
    clean = read("evaluate", tracks)
    forced = read("recovery", tracks)
    extra = read("extra", ["a03"])
    _, validation = manoeuvres.split(ROOT)
    for hz in RATES:
        folder = ROOT / f"frequency-{hz}"
        params = prediction.load_teacher(folder / "direct.json")
        head = json.loads((folder / "forecast.json").read_text())["weights"]
        weights = np.array(head, np.float32).reshape(211, 150)
        print(f"{hz} Hz", driving(clean[hz]))
        print("  validation", prediction.delivered_metrics(params, weights, validation, 1000 // hz))
        recovery(forced[hz])
        print("  unseen", driving([r for r in clean[hz] if tracks[r["map"]] == "test"]))
        recovery([r for r in forced[hz] if tracks[r["map"]] == "test"])
        print("  A03 follow-up", driving(extra[hz]))


if __name__ == "__main__":
    main()
