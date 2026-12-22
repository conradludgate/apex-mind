"""Compare the final controller with solo and fixed influence on matched starts."""
import csv
import json
from collections import defaultdict
from statistics import mean

from practice import OUTPUT, ROOT

MODES = {"0": "Solo", "25": "Fixed 25%", "adaptive": "Adaptive"}


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def trials(maps, group, mode):
    result = {}
    for track in maps:
        if group == "original" and mode != "adaptive":
            prefix = "embedding-0" if mode == "0" else "logits-25"
            path = OUTPUT.parent / "influence/live" / f"{prefix}-{track}.csv"
        else:
            path = OUTPUT / group / f"{mode}-{track}.csv"
        # Fresh runs also include the standard spawn, already scored in the original set.
        batch = read(path)
        offset = int(group == "fresh")
        if len(batch) != 5 + offset:
            raise ValueError(f"incomplete trials in {path}")
        for i, row in enumerate(batch[offset:], offset):
            if row["map"] != track or int(row["trial"]) != i:
                raise ValueError(f"unexpected trial in {path}")
            key = (track, i, row["camera"], float(row["lateral_m"]), float(row["forward_mps"]))
            result[key] = row
    return result


def compare(groups):
    reference = groups["0"]
    if any(group.keys() != reference.keys() for group in groups.values()):
        raise ValueError("unmatched starts")
    wins = {m: {k for k, r in group.items() if int(r["finish_ms"]) > 0}
            for m, group in groups.items()}
    for mode, group in groups.items():
        checks = sum(int(r[field] or 0) > 0 for r in group.values() for field in ("cp1_ms", "cp2_ms"))
        yield dict(mode=mode, starts=len(group), checkpoints=checks, finishes=len(wins[mode]),
                   gained_vs_fixed=len(wins[mode] - wins["25"]), lost_vs_fixed=len(wins["25"] - wins[mode]))


def report(history, batches, held_out):
    yield """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Learning influence from practice</title><style>
body{font:16px system-ui;color:#183043;margin:3% auto;max-width:1020px;padding:12px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px;text-align:right;border-bottom:1px solid #dde5ee}
th:first-child,td:first-child{text-align:left}tr:hover{background:#f0f6ff}
p{max-width:78ch;line-height:1.5}summary{cursor:pointer;padding:12px;background:#eef3fa}
details{margin:12px 0;overflow:auto}b{color:#067767}
</style><body><h1>Learning when to intervene</h1>
<p>Each comparison uses identical starts across the three drivers. Gains and
losses count finishes that changed against fixed 25% blending. Checkpoints
count accepted intermediate gates. A dash means the car missed the finish.</p>"""
    for group, runs in batches.items():
        heading = "Fresh random starts" if group == "fresh" else "Original sweep starts"
        yield f'<h2>{heading}</h2><table><tr><th>Policy<th>Finishes<th>Checkpoints<th>Gained<th>Lost'
        for row in compare(runs):
            yield (f'<tr><td>{MODES[row["mode"]]}<td>{row["finishes"]}/{row["starts"]}'
                   f'<td>{row["checkpoints"]}<td>{row["gained_vs_fixed"]}<td>{row["lost_vs_fixed"]}')
        yield '</table><details><summary>Inspect lap times and adaptive influence by start</summary>'
        yield '<table><tr><th>Track<th>Trial<th>Solo (s)<th>Fixed (s)<th>Adaptive (s)<th>Blend range'
        for k, trial in runs["adaptive"].items():
            levels = [int(x.split("@")[1]) for x in trial["messages"].split()]
            yield f'<tr><td>{k[0].upper()}{" (unseen)" if k[0] in held_out else ""}<td>{k[1]}'
            for mode in MODES:
                time = int(runs[mode][k]["finish_ms"])
                yield f'<td>{time/1000:.2f}' if time else '<td>—'
            yield f'<td>{min(levels)}–{max(levels)}%'
        yield '</table></details>'
    yield """<h2>Which proposals received more influence?</h2>
<p>Published updates from the fresh runs, including time spent stuck.
Longer attempts contribute more updates. Hover over a bar for the range.</p>"""
    by_token = defaultdict(list)
    for run in batches["fresh"]["adaptive"].values():
        for message in run["messages"].split():
            token, percent = map(int, message.split("@"))
            by_token[token].append(percent)
    yield '<table><tr><th>Token<th>Updates<th>Mean blend<th style="width:50%">0–100%'
    for token, levels in sorted(by_token.items(), key=lambda pair: -len(pair[1])):
        yield (f'<tr><td>{token}<td>{len(levels)}<td>{mean(levels):.1f}%'
               f'<td title="{min(levels)}–{max(levels)}%"><div style="height:12px;'
               f'background:#128778;width:{mean(levels)}%"></div>')
    yield """</table><h2>Practice batches</h2>
<p>These are exploratory attempts with perturbed policies on changing starts.
The final policy is evaluated separately above.</p>
<table><tr><th>Batch<th>Mean reward<th>Mean route fraction<th>Finishes"""
    for record in history:
        runs = record["runs"]
        yield (f'<tr><td>{record["generation"]}<td>{mean(r["reward"] for r in runs):.3f}'
               f'<td>{mean(r["progress"] for r in runs):.1%}'
               f'<td>{sum(bool(r["splits"][2]) for r in runs)}/{len(runs)}')
    yield '</table></body></html>'


def main():
    manifest = ROOT / "crates/trackmania/smoke/campaign.txt"
    maps = {line.split()[0]: line.split()[3] for line in manifest.read_text().splitlines()}
    held_out = {m for m in maps if maps[m] == "test"}
    history = [json.loads(line) for line in (OUTPUT / "history.jsonl").read_text().splitlines()]
    if history[-1]["weights"] != json.loads((ROOT / "local/a01/adaptive.json").read_text()):
        raise ValueError("policy does not match the final batch")
    batches = {g: {m: trials(maps, g, m) for m in MODES} for g in ("fresh", "original")}
    results = [dict(group=g, **row) for g, runs in batches.items() for row in compare(runs)]
    with (OUTPUT / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    (OUTPUT / "report.html").write_text("\n".join(report(history, batches, held_out)), encoding="utf-8")


if __name__ == "__main__":
    main()
