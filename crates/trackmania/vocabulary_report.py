"""Summarise a completed size sweep using the saved replay window profiles."""
import csv
from collections import Counter, defaultdict
from math import comb, log2
from statistics import mean

from train import ROOT
from vocabulary import SIZES

SEEDS = range(42, 46)
KEYS = ("gas", "brake", "left", "right")


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def usage(counts):
    """Count windows once, regardless of the length of the final window."""
    total = sum(counts)
    shares = [n / total for n in counts if n]
    entropy = -sum(p * log2(p) for p in shares)
    return dict(used=len(shares), common=sum(p >= .01 for p in shares),
                effective=2 ** entropy, top=max(shares))


def coverage(tokens, laps, sample):
    """Expected distinct IDs in a random subset and coverage on remaining laps."""
    seen = sum(1 - comb(laps - t["laps"], sample) / comb(laps, sample) for t in tokens)
    # Condition on a particular target window's lap being outside the subset.
    hits = sum(t["windows"] * (1 - comb(laps - t["laps"], sample) / comb(laps - 1, sample))
               for t in tokens)
    return seen, hits / sum(t["windows"] for t in tokens)


def analyse(size, seed):
    path = ROOT / f"vocab-{size}"
    if seed != 42:
        path /= f"seed-{seed}"
    training = Counter(int(r["token"]) for r in read(path / "train.csv"))
    groups = defaultdict(list)
    validation = read(path / "validation.csv")
    laps = len({(r["map"], r["lap"]) for r in validation})
    for row in validation:
        groups[int(row["token"])].append(row)
    responses = {row["request"]: row for row in read(path / "responses.csv")}
    guided = responses["encoded"]
    metrics = dict(size=size, seed=seed, train_used=len(training),
                   **usage([len(rows) for rows in groups.values()]),
                   exact=float(guided["exact"]), turns=float(guided["turns"]),
                   bce=float(guided["bce"]), shuffled=float(responses["shuffled"]["turns"]),
                   silent=float(responses["neutral"]["turns"]))
    tokens = []
    for token, rows in sorted(groups.items(), key=lambda pair: -len(pair[1])):
        response = responses[f"token-{token}"]
        reflected, count = Counter(int(r["reflected"]) for r in rows).most_common(1)[0]
        tokens.append(dict(size=size, seed=seed, token=token, train=training[token],
                           reflected=reflected, share=count / len(rows),
                           windows=len(rows), laps=len({(r["map"], r["lap"]) for r in rows}),
                           maps=len({r["map"] for r in rows}),
                           **{k: mean(float(r[k]) for r in rows)
                              for k in ("yaw_deg", "abs_slip_deg", "delta_mps", *KEYS)},
                           **{f"forced_{k}": float(response[k]) for k in KEYS}))
    metrics["reflection_consistency"] = (
        sum(t["windows"] * t["share"] for t in tokens) / sum(t["windows"] for t in tokens))
    metrics["three_lap_ids"], metrics["three_lap_coverage"] = coverage(tokens, laps, 3)
    return metrics, tokens


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def percentage(value):
    return (f'<td style="background:linear-gradient(90deg,#cceae3 {value:.1%},'
            f'transparent {value:.1%})">{value:.1%}</td>')


def report(metrics, tokens):
    yield """<!doctype html><html lang="en"><meta charset="utf-8">
<title>System One · Vocabulary sweep</title>
<style>
body{font:16px system-ui;color:#183045;margin:3% auto;width:min(96%,1260px)}
h1{letter-spacing:-1px}p{line-height:1.5;max-width:78ch}
table{font:14px system-ui;font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse}
th,td{text-align:right;padding:7px;border-bottom:1px solid #dde6ee}
th{background:#203c56;color:white}tr:hover{background:#fff2cc}
details{overflow:auto;margin:8px 0;border:1px solid #dde6ee}
summary{cursor:pointer;padding:12px;background:#f1f6fa}
</style><body><h1>System One · Vocabulary sweep</h1>
<p>Four training seeds per size. Each encoder sends one ID every 600 ms.
Usage counts held-out windows. Common IDs cover at least 1% each.
Effective size is the number of equally likely IDs with the same entropy.
The bars show proportions. Lower binary cross entropy (BCE) is better.</p>
<table><tr><th>Slots<th>Used in training<th>Used in validation<th>Common<th>Effective
<th>Top share<th>Exact keys<th>Steering frames<th>Shuffled steering<th>Silent steering<th>BCE"""
    for size in SIZES:
        rows = [m for m in metrics if m["size"] == size]
        avg = {k: mean(r[k] for r in rows) for k in rows[0]}
        yield f'<tr><td>{size}' + ''.join(f'<td>{avg[k]:.2f}' for k in
                                           ("train_used", "used", "common", "effective"))
        yield ''.join(percentage(avg[k]) for k in ("top", "exact", "turns", "shuffled", "silent"))
        yield f'<td>{avg["bce"]:.3f}'
    yield """</table><h2>What would three observed laps cover?</h2>
<p>Keep the trained encoder fixed and average over every possible choice of
three validation laps. Coverage counts windows in the remaining laps whose
ID occurs in the three observed laps. This measures exposure only. The
encoder itself trained on 70 laps.</p>
<table><tr><th>Slots<th>IDs in three laps<th>IDs in all validation laps<th>Coverage on remaining laps"""
    for size in SIZES:
        rows = [m for m in metrics if m["size"] == size]
        yield f'<tr><td>{size}<td>{mean(m["three_lap_ids"] for m in rows):.2f}'
        yield f'<td>{mean(m["used"] for m in rows):.2f}' + percentage(mean(m["three_lap_coverage"] for m in rows))
    yield """</table><h2>Explore the messages</h2>
<p>IDs belong to one checkpoint. Expand a run to compare replay motion
and actual key use with System One's mean key probabilities when forced to
use that ID on every validation image. The mirror columns show which ID
the encoder most often chose for reflected motion and how often it did so.
Positive heading change means right.
Large slip can include reversing. A rare ID may describe only one incident.</p>"""
    for m in metrics:
        size, seed = m["size"], m["seed"]
        opened = " open" if (size, seed) == (64, 42) else ""
        yield f"""<details{opened}><summary><b>{size} slots · Seed {seed}</b>
 · {m['used']} used · {m['effective']:.2f} effective · {m['turns']:.1%} on steering frames</summary>
<table><tr><th colspan="5">Replay coverage<th colspan="2">Mirror<th colspan="3">Mean motion
<th colspan="4">Demonstrated holds<th colspan="4">Forced probabilities
<tr><th>ID<th>Train<th>Valid<th>Laps<th>Maps<th>ID<th>Share<th>Turn °<th>|Slip| °<th>Δ m/s
<th>Gas<th>Brake<th>Left<th>Right<th>Gas<th>Brake<th>Left<th>Right"""
        for row in tokens:
            if (row["size"], row["seed"]) != (size, seed):
                continue
            yield '<tr>' + ''.join(f'<td>{row[k]}' for k in ("token", "train", "windows", "laps", "maps"))
            yield f'<td>{row["reflected"]}' + percentage(row["share"])
            yield ''.join(f'<td>{row[k]:.1f}' for k in ("yaw_deg", "abs_slip_deg", "delta_mps"))
            yield ''.join(percentage(row[prefix + k]) for prefix in ("", "forced_") for k in KEYS)
        yield '</table></details>'
    yield '</body></html>'


if __name__ == "__main__":
    output = ROOT.parent / "evaluation/sweep"
    output.mkdir(parents=True, exist_ok=True)
    metrics, tokens = [], []
    for size in SIZES:
        for seed in SEEDS:
            result, rows = analyse(size, seed)
            metrics.append(result)
            tokens.extend(rows)
    write_csv(output / "seeds.csv", metrics)
    write_csv(output / "tokens.csv", tokens)
    (output / "report.html").write_text("\n".join(report(metrics, tokens)), encoding="utf-8")
