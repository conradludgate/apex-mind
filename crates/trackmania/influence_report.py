"""Check paired starts and summarise the fixed influence sweep."""
import csv
from pathlib import Path
from statistics import mean

from influence import ROOT, LEVELS

OUTPUT = ROOT.parent / "evaluation/influence"
METRICS = ("exact", "steering", "false_steering", "bce")
METHODS = ("embedding", "logits")


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def conditions():
    for level in LEVELS:
        for method in (("shared",) if level in (0, 100) else METHODS):
            yield method, level


def replay(binary):
    results = {key: [] for key in conditions()}
    for seed in range(42, 46):
        folder = OUTPUT / f"seed-{seed}"
        if binary:
            folder /= "binary"
        for row in rows(folder / "keys.csv"):
            results[row["mode"], int(row["percent"])].append(row)
    if any(len(group) != 4 for group in results.values()):
        raise ValueError("expected all four seed results for each condition")
    return {key: {k: mean(float(row[k]) for row in group) for k in METRICS}
            for key, group in results.items()}


def starts(batch):
    return [(r["map"], r["camera"], int(r["trial"]), float(r["lateral_m"]),
             float(r["forward_mps"])) for r in batch]


def live(maps):
    results = {}
    for method, level in conditions():
        prefix = "embedding" if method == "shared" else method
        batch = []
        for name in maps:
            group = rows(OUTPUT / "live" / f"{prefix}-{level}-{name}.csv")
            if [r["map"] for r in group] != [name]*5 or [int(r["trial"]) for r in group] != list(range(5)):
                raise ValueError(f"incomplete trials for {name} at {prefix} {level}")
            batch.extend(group)
        if results and starts(batch) != starts(results["shared", 0]):
            raise ValueError(f"unmatched starts for {prefix} {level}")
        results[method, level] = batch
    return results


def finishes(batch):
    return {(r["map"], int(r["trial"])) for r in batch if int(r["finish_ms"]) > 0}


def summary(metrics, runs):
    solo = finishes(runs["shared", 0])
    for (method, level), group in runs.items():
        done = finishes(group)
        yield dict(method=method, percent=level, **metrics[method, level],
                   finishes=len(done), gained=len(done-solo), lost=len(solo-done))


def chart(values, metric, title):
    """Overlay both methods with a shared baseline for this metric."""
    series = {method: [values[("shared" if level in (0, 100) else method), level][metric]
                       for level in LEVELS] for method in METHODS}
    points = [v for line in series.values() for v in line]
    low, high = min(points), max(points)

    def label(v):
        return f"{v:.3f}" if metric == "bce" else f"{v:.2%}"

    def xy(i, v):
        return 72 + LEVELS[i] * 3.5, 165 - (v-low) * 130 / (high-low or 1)

    yield f'<svg viewBox="0 0 460 208"><text x="4" y="16" font-weight="bold">{title}</text>'
    for v in (low, (low+high)/2, high):
        _, y = xy(0, v)
        yield f'<path stroke="#cbd5e1" d="M72 {y}h350"/><text x="3" y="{y+4}">{label(v)}</text>'
    for i, level in enumerate(LEVELS):
        yield f'<text x="{xy(i, low)[0]}" y="191" text-anchor="middle">{level}%</text>'
    for (method, line), colour in zip(series.items(), ("#007669", "#ad480e")):
        coords = [xy(i, v) for i, v in enumerate(line)]
        path = " ".join(f"{x},{y}" for x, y in coords)
        yield f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2.5"/>'
        for i, (x, y) in enumerate(coords):
            yield (f'<circle cx="{x}" cy="{y}" r="4" fill="{colour}"><title>'
                   f'{method} {LEVELS[i]}% · {label(line[i])}</title></circle>')
    yield '</svg>'


def follow_up(solo):
    folder = OUTPUT / "a03-check"
    if not folder.exists():
        return
    yield """<h2>A03 follow-up</h2><p>Twenty fresh random starts, excluding
    the standard start. Time changes are averages on starts where both
    this setting and solo finished. Negative means faster.</p>
    <table><tr><th>Condition<th>Finished<th>Gained<th>Lost<th>Both finished<th>Mean change"""
    reference = rows(folder / "embedding-0.csv")[1:]
    if len(reference) != 20 or set(starts(reference)).intersection(starts(solo)):
        raise ValueError("expected 20 fresh A03 starts")
    base = finishes(reference)
    for name in ("embedding-0", "embedding-25", "logits-25"):
        batch = rows(folder / f"{name}.csv")[1:]
        if starts(batch) != starts(reference):
            raise ValueError(f"unmatched A03 starts for {name}")
        done = finishes(batch)
        delta = [int(b["finish_ms"]) - int(a["finish_ms"]) for a, b in zip(reference, batch)
                 if int(a["finish_ms"]) and int(b["finish_ms"])]
        change = f"{mean(delta)/1000:+.3f} s" if delta else "—"
        label = "Solo" if name == "embedding-0" else name.replace("-", " ") + "%"
        yield (f'<tr><td>{label}<td>{len(done)}/20<td>{len(done-base)}<td>{len(base-done)}'
               f'<td>{len(delta)}<td>{change}')
    yield '</table>'


def report(metrics, runs, maps, binary):
    yield """<!doctype html><html lang="en"><meta charset="utf-8">
<title>System Two influence sweep</title><style>
body{max-width:1080px;margin:3% auto;padding:12px;color:#182e40;font:16px system-ui}
p{max-width:80ch;line-height:1.5}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:20px}
svg{width:100%;font-size:13px;fill:#182e40}circle:hover{r:6}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px;border-bottom:1px solid #d3dce5}
tr:hover{background:#f1f6fb}th:first-child,td:first-child{text-align:left}
summary{cursor:pointer;padding:12px;background:#f1f6fb;font-weight:bold}
details{margin-top:12px;overflow:auto}</style><body>
<h1>How much should System Two influence the driver?</h1>
<p>Both methods use the same driver at 0% (solo) and 100% (full request).
Each line shows the mean across four driver seeds on 20,314 replay frames.
Hover over a point to inspect its value.</p>
<p><b style="color:#007669">● Scaled embedding</b>　<b style="color:#ad480e">● Blended logits</b></p>"""
    for values, title in ((metrics, "Variable-strength training"), (binary, "Binary training control")):
        if values is None:
            continue
        yield f'<details{" open" if values is metrics else ""}><summary>{title}</summary><section>'
        for key, name in zip(METRICS, ("All keys correct", "All keys correct during steering",
                                      "False steering ↓", "Key loss ↓")):
            yield from chart(values, key, name)
        yield '</section></details>'
    yield """<h2>Live finishes</h2><p>One driver seed, five starts per map.
Gains and losses count individual starts that changed outcome against solo.
Expand a setting for lap times in seconds. A dash marks a missed finish.</p>
<table><tr><th>Condition<th>Finished<th>Gained<th>Lost"""
    for r in summary(metrics, runs):
        yield (f'<tr><td>{r["method"]} {r["percent"]}%<td>{r["finishes"]}/{len(maps)*5}'
               f'<td>{r["gained"]}<td>{r["lost"]}')
    yield '</table>'
    for (method, level), group in runs.items():
        yield f'<details><summary>{method} {level}%</summary><table><tr><th>Map<th>Standard<th>1<th>2<th>3<th>4'
        for name in maps:
            times = [int(r["finish_ms"]) for r in group if r["map"] == name]
            yield f'<tr><td>{name.upper()}' + ''.join(f'<td>{t/1000:.2f}' if t else '<td>—' for t in times)
        yield '</table></details>'
    yield from follow_up(runs['shared', 0])
    yield '</body></html>'


if __name__ == "__main__":
    manifest = Path(__file__).with_name("smoke") / "campaign.txt"
    maps = [line.split()[0] for line in manifest.read_text().splitlines()]
    runs = live(maps)
    metrics = replay(False)
    binary = replay(True) if (OUTPUT / "seed-42/binary/keys.csv").exists() else None
    results = list(summary(metrics, runs))
    with (OUTPUT / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    (OUTPUT / "report.html").write_text("\n".join(report(metrics, runs, maps, binary)), encoding="utf-8")
