"""Check matched evaluation starts and inspect the latest practice snapshot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import continuous
import feedback
import manoeuvres
import prediction
from train import ROOT

OUTPUT = ROOT.parent / "evaluation/continuous"


def runs(mode, output=OUTPUT):
    result = {}
    campaign = Path(__file__).with_name("smoke") / "campaign.txt"
    for line in campaign.read_text().splitlines():
        track = line.split()[0]
        with (output / f"{mode}-{track}.csv").open() as file:
            rows = list(csv.DictReader(file))
        if len(rows) != 3:
            raise ValueError(f"incomplete evaluation of {mode} on {track}")
        for i, row in enumerate(rows):
            if row["map"] != track or int(row["trial"]) != i:
                raise ValueError(f"unexpected start on {track}")
            key = track, i, row["camera"], float(row["lateral_m"]), float(row["forward_mps"])
            result[key] = row
    return result


def verify_awards(history, state):
    best = {"paired": {}, "teacher": {}}
    sections = 0
    for row in history:
        actor = "paired" if row["gain"] is None else "teacher"
        events = continuous.milestones(row["track"], row["splits"])
        awards = feedback.score(events, best[actor])
        if awards != row["awards"]:
            raise ValueError("recorded feedback disagrees with milestones")
        if awards and actor == "teacher" and not row["splits"][2]:
            if row["replay"] != f"section-{sections % 4}.samples":
                raise ValueError("missing teacher section")
            sections += 1
    if sections != state.get("sections", 0) or any(
            state.get(actor + "_best", {}) != goals for actor, goals in best.items()):
        raise ValueError("checkpoint disagrees with practice history")


def compare_rewards():
    paths = {mode: (ROOT / mode / "current").resolve(strict=True)
             for mode in ("continuous", "finish-only", "rewarded")}
    states = {mode: json.loads((path / "state.json").read_text()) for mode, path in paths.items()}
    baseline = states["continuous"]["step"]
    starts = []
    for mode in ("finish-only", "rewarded"):
        state = states[mode]
        if state["parent"] != paths["continuous"].name or state["start_step"] != baseline:
            raise ValueError("the comparison requires the same starting checkpoint")
        history = [row for row in state["history"] if row["step"] > baseline]
        if not history or len(history) != state["step"] - baseline:
            raise ValueError("incomplete practice history")
        if mode == "rewarded":
            verify_awards(history, state)
        starts.append([(r["step"], r["track"], r["seed"], r["gain"]) for r in history])
        solo = [r for r in history if r["gain"] is not None]
        print(mode, len(history), "attempts,", sum(bool(r["splits"][2]) for r in solo),
              "solo finishes,", state.get("sections", 0), "partial successes,",
              sum(a["bonus"] > 0 for r in solo for a in r.get("awards", [])),
              "teacher personal best bonuses")
    if starts[0] != starts[1]:
        raise ValueError("unmatched practice schedule")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rewards", action="store_true")
    args = parser.parse_args()
    if args.rewards:
        models = compare_rewards()
        output = ROOT.parent / "evaluation/reward"
    else:
        current = (continuous.ROOT / "current").resolve(strict=True)
        state = json.loads((current / "state.json").read_text())
        print(state["step"], "practice attempts,", state["successes"], "new teacher finishes")
        models = {"frequency-50": ROOT / "frequency-50", "continuous": current}
        output = OUTPUT
    evaluation = {mode: runs(mode, output) for mode in models}
    if any(rows.keys() != evaluation["continuous"].keys() for rows in evaluation.values()):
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
