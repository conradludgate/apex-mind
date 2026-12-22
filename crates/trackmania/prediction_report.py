"""Summarise matched normal runs and forced steering tests."""
import csv
from pathlib import Path
from statistics import mean, median

from train import ROOT

OUTPUT = ROOT.parent / "evaluation/prediction"


def read(mode, track):
    with (OUTPUT / f"{mode}-{track}.csv").open() as file:
        rows = list(csv.DictReader(file))
    if any(r["map"] != track for r in rows):
        raise ValueError(f"unexpected map for {track}")
    return rows


def start(row):
    return row["trial"], row["lateral_m"], row["forward_mps"]


def report(rows):
    print(len(rows), "disturbances")
    for t in ("1s", "2s"):
        a, b = [[float(r[f"{mode}_{t}_m"]) for r in rows] for mode in ("plan", "error")]
        delta = [y - x for x, y in zip(a, b, strict=True)]
        print(f"{t} mean {mean(a):.3f} -> {mean(b):.3f} m, "
              f"median paired change {median(delta):+.3f} m, "
              f"closer {sum(d < 0 for d in delta)}, farther {sum(d > 0 for d in delta)}, "
              f"tied {delta.count(0)}, at least 1 m closer {sum(d <= -1 for d in delta)}, "
              f"at least 1 m farther {sum(d >= 1 for d in delta)}")


def main():
    campaign = Path(__file__).with_name("smoke") / "campaign.txt"
    normal = {"plan-only": [], "predictive": []}
    recovery = []
    unseen = []
    for line in campaign.read_text().splitlines():
        track, _, _, split, _ = line.split()
        a, b = [read(mode, track) for mode in normal]
        if len(a) != 4 or list(map(start, a)) != list(map(start, b)) or [
                int(r["trial"]) for r in a] != list(range(4)):
            raise ValueError(f"unmatched normal starts on {track}")
        normal["plan-only"].extend(a)
        normal["predictive"].extend(b)
        pairs = read("recovery", track)
        if len(pairs) != 12 or any(
                start(left) != start(right) or int(left["trial"]) != i or
                (left["steering"], right["steering"]) != ("left", "right")
                for i, (left, right) in enumerate(zip(pairs[::2], pairs[1::2]), 1)):
            raise ValueError(f"incomplete disturbances on {track}")
        recovery.extend(pairs)
        if split == "test":
            unseen.extend(pairs)
    for mode, rows in normal.items():
        cp = sum(int(r[k] or 0) > 0 for r in rows for k in ("cp1_ms", "cp2_ms"))
        wins = [(r["map"], r["trial"], r["finish_ms"]) for r in rows if int(r["finish_ms"])]
        print(mode, cp, "checkpoints,", len(wins), "finishes", wins)
    for name, rows in [("all", recovery), ("unseen", unseen)]:
        print(name)
        report(rows)


if __name__ == "__main__":
    main()
