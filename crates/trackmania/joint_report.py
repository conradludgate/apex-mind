"""Evaluate clean and forced starts and check paired outcomes for joint practice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import opening_report
import practice

OUTPUT = practice.ROOT / "local/evaluation/joint"
SEED = 370943
CAMPAIGN = Path(__file__).with_name("smoke") / "campaign.txt"
TRACKS = [line.split()[0] for line in CAMPAIGN.read_text().splitlines()]
PROBES = ["a03", "a04"]


def evaluate(job, *, output=OUTPUT, seed=SEED, extra=False):
    mode, track, direction = job
    command = [practice.BINARY, "--evaluate", track, "12" if extra else "4", str(seed), "--" + mode]
    if direction != "clean":
        command.append("--force-" + direction)
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    prefix = "extra-" if extra else ""
    (output / f"{prefix}{mode}-{direction}-{track}.csv").write_bytes(result.stdout)


def compare(tracks, directions):
    results = []
    for mode in ("apprentice", "joint"):
        rows = {}
        for direction in directions:
            trials = opening_report.read(f"{mode}-{direction}", tracks, output=OUTPUT)
            rows.update({(direction, *k): v for k, v in trials.items()})
        results.append(rows)
    before, after = results
    if before.keys() != after.keys():
        raise ValueError("unmatched starts")
    print(tracks, directions, len(before), "starts")
    for mode, rows in zip(("apprentice", "joint"), results, strict=True):
        wins = [(k[1], k[0], k[2], t) for k, (_, _, t) in rows.items() if t]
        gates = sum(int(a > 0) + int(b > 0) for a, b, _ in rows.values())
        print(mode, gates, "checkpoints,", len(wins), "finishes", wins)
    print("gained", sum(not before[k][2] and after[k][2] > 0 for k in before),
          "lost", sum(not after[k][2] and before[k][2] > 0 for k in before))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        jobs = [(mode, track, direction) for mode in ("apprentice", "joint")
                for direction in ("clean", "left", "right")
                for track in (TRACKS if direction == "clean" else PROBES)]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(evaluate, jobs))
    compare(TRACKS, ["clean"])
    compare(PROBES, ["left", "right"])
    compare([r.split()[0] for r in CAMPAIGN.read_text().splitlines() if r.split()[3] == "test"],
            ["clean"])
