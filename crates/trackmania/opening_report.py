"""Check matched starts and compare the rewarded controller with and without recall."""
import csv
from pathlib import Path

from openings import OUTPUT


def read(mode, tracks, extra=False, *, output=OUTPUT):
    rows = {}
    for track in tracks:
        prefix = "extra-" if extra else ""
        with (output / f"{prefix}{mode}-{track}.csv").open() as file:
            trials = list(csv.DictReader(file))
        if len(trials) != (13 if extra else 5):
            raise ValueError(f"incomplete {mode} runs for {track}")
        for i, row in enumerate(trials):
            if row["map"] != track or int(row["trial"]) != i:
                raise ValueError("unexpected evaluation start")
            if extra and i == 0:
                continue
            key = track, i, row["camera"], row["lateral_m"], row["forward_mps"]
            rows[key] = tuple(int(row[k] or 0) for k in ("cp1_ms", "cp2_ms", "finish_ms"))
    return rows


def compare(tracks, extra=False):
    before, after = [read(mode, tracks, extra) for mode in ("rewarded", "opening")]
    if before.keys() != after.keys():
        raise ValueError("unmatched evaluation starts")
    changed = {k[0] for k in before if before[k] != after[k]}
    print("extra" if extra else "campaign", len(before), "starts, changed splits", sorted(changed))
    for mode, rows in [("rewarded", before), ("opening", after)]:
        wins = [(k[0], k[1], t / 1000) for k, (_, _, t) in rows.items() if t]
        checkpoints = sum(int(a > 0) + int(b > 0) for a, b, _ in rows.values())
        print(mode, checkpoints, "checkpoints,", len(wins), "finishes", wins)
    print("gained", sum(not before[k][2] and after[k][2] > 0 for k in after),
          "lost", sum(not after[k][2] and before[k][2] > 0 for k in before))


if __name__ == "__main__":
    campaign = Path(__file__).with_name("smoke") / "campaign.txt"
    compare([r.split()[0] for r in campaign.read_text().splitlines()])
    compare(["a03", "a04", "a10"], extra=True)
