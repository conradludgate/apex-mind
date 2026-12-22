"""Check matched evaluation starts and inspect the latest practice snapshot."""
import csv
import json
from pathlib import Path

import numpy as np

import continuous
import manoeuvres
import prediction
from train import ROOT

OUTPUT = ROOT.parent / "evaluation/continuous"


def runs(mode):
    result = {}
    campaign = Path(__file__).with_name("smoke") / "campaign.txt"
    for line in campaign.read_text().splitlines():
        track = line.split()[0]
        with (OUTPUT / f"{mode}-{track}.csv").open() as file:
            rows = list(csv.DictReader(file))
        if len(rows) != 3:
            raise ValueError(f"incomplete evaluation of {mode} on {track}")
        for i, row in enumerate(rows):
            if row["map"] != track or int(row["trial"]) != i:
                raise ValueError(f"unexpected start on {track}")
            key = track, i, row["camera"], float(row["lateral_m"]), float(row["forward_mps"])
            result[key] = row
    return result


def main():
    current = (continuous.ROOT / "current").resolve(strict=True)
    state = json.loads((current / "state.json").read_text())
    print(state["step"], "practice attempts,", state["successes"], "new teacher finishes")
    models = {"frequency-50": ROOT / "frequency-50", "continuous": current}
    evaluation = {mode: runs(mode) for mode in models}
    if evaluation["frequency-50"].keys() != evaluation["continuous"].keys():
        raise ValueError("unmatched evaluation starts")
    _, validation = manoeuvres.split(ROOT)
    for mode, path in models.items():
        teacher = prediction.load_teacher(path / "direct.json")
        head = json.loads((path / "forecast.json").read_text())["weights"]
        metrics = prediction.delivered_metrics(teacher, np.array(head, np.float32).reshape(211, 150),
                                               validation, continuous.PERIOD)
        rows = evaluation[mode].values()
        checks = sum(int(r[k] or 0) > 0 for r in rows for k in ("cp1_ms", "cp2_ms"))
        wins = [(r["map"], r["trial"], r["finish_ms"]) for r in rows if int(r["finish_ms"])]
        print(mode, metrics, checks, "checkpoints,", len(wins), "finishes in", len(rows), wins)


if __name__ == "__main__":
    main()
