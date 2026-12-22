"""Check paired solo driving before and after learning from opening practice."""
from pathlib import Path

from opening_report import read
import train

OUTPUT = train.ROOT.parent / "evaluation/transfer"


def compare(track, extra):
    rows = []
    for mode in ("opening-solo", "distilled"):
        trials = read(mode, [track], output=OUTPUT)
        if extra:
            # Trial zero repeats the standard spawn. Use distinct trial IDs for seed two.
            more = read(mode, [track], extra=True, output=OUTPUT)
            trials.update({(name, i + 4, *start): splits
                           for (name, i, *start), splits in more.items()})
        rows.append(trials)
    if rows[0].keys() != rows[1].keys():
        raise ValueError("unmatched evaluation starts")
    print(track, len(rows[0]), "starts")
    for mode, trials in zip(("before", "after"), rows, strict=True):
        gates = sum(int(a > 0) + int(b > 0) for a, b, _ in trials.values())
        finishes = [t for _, _, t in trials.values() if t]
        print(mode, gates, "checkpoints,", len(finishes), "finishes", finishes)


if __name__ == "__main__":
    campaign = Path(__file__).with_name("smoke") / "campaign.txt"
    for line in campaign.read_text().splitlines():
        name, _, _, split, _ = line.split()
        compare(name, split == "test" or name in ("a03", "a04"))
