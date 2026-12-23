"""Matched A01 practice by replaying measured controller outcomes."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import fcntl
import hashlib
import json

import numpy as np

import school
import scheduler

ROOT = school.REPORT.parent / "bandit"


def experiment():
    state = json.loads((school.ROOT / "checkpoint-10.json").read_text())
    if state["reference"] != hashlib.sha256((school.ROOT / "guide.bin").read_bytes()).hexdigest():
        raise ValueError("changed A01 reference")
    options = list(school.candidates(state["weights"], 11))
    # Balance the discovery sample. Only the adapter knows these strata.
    jobs = [j for j in school.mixed_jobs(school.scenarios(73155, 12)) if j["direction"]]
    return dict(state=state, options=options, jobs=jobs)


def collect(pool, spec):
    path = ROOT / "practice.json"
    data = json.loads(path.read_text()) if path.exists() else dict(spec, results=[])
    if any(data[k] != v for k, v in spec.items()):
        raise ValueError("practice cache mismatch")
    for i, weights in enumerate(spec["options"]):
        if i < len(data["results"]):
            continue
        jobs = [dict(j, record_views=i == 0) for j in spec["jobs"]]
        rows = school.run(pool, [weights], jobs)[0]
        if not i:
            for job, row in zip(jobs, rows, strict=True):
                # Start after the override has reached the keyboard.
                start = (job["onset"] + job["duration"] + 100 + 99) // 100
                row["window"] = row.pop("views")[start:start + 8]
        data["results"].append(rows)
        school.save(path, data)
        print("practice", i, sum(bool(r["splits"][2]) for r in rows), flush=True)
    return data


def evaluate(pool, spec):
    jobs = school.mixed_jobs(school.scenarios(5, 20, True))
    path = ROOT / "test.json"
    test = dict(spec, jobs=jobs)
    data = json.loads(path.read_text()) if path.exists() else dict(test, results=[])
    if any(data[k] != v for k, v in test.items()):
        raise ValueError("test cache mismatch")
    for i, weights in enumerate(spec["options"]):
        if i >= len(data["results"]):
            data["results"].extend(school.run(pool, [weights], jobs))
            school.save(path, data)
            print("test complete", i, flush=True)
    return data


def schedule(labels, success, scores, seed, uniform):
    """Read one column per draw. The final four starts supply learning feedback."""
    split = 32
    agent = scheduler.Scheduler(labels[:split], success[0, :split], seed)
    selected = []
    current = 0
    probe = success[:, split:]
    history = []
    for _ in range(12):
        index = agent.select(uniform)
        selected.append(index)
        # Keep the same learner for both schedules. Ties prefer the baseline.
        proposal = int(scores[:, selected].sum(axis=1).argmax())
        delta = probe[proposal] - probe[current]
        local = delta[labels[split:] == labels[index]]
        gain = .5 * (delta.mean() + local.mean()) if len(local) else delta.mean()
        if not uniform:
            agent.update(gain)
        history.append([index, proposal, float(gain)])
        current = proposal
    # The probe set is training data. Final evaluation is never consulted.
    accepted = current if probe[current].sum() > probe[0].sum() else 0
    return dict(history=history, proposal=current, accepted=accepted)


def train(data):
    baseline = data["results"][0]
    labels = scheduler.clusters([row["window"] for row in baseline], 4)
    return schedule_trials(data, labels)


def schedule_trials(data, labels):
    success = np.array([[float(bool(row["splits"][2])) for row in policy]
                        for policy in data["results"]])
    scores = np.array([[school.score([row]) for row in policy] for policy in data["results"]])
    traces = {name: [schedule(labels, success, scores, seed, uniform)
                     for seed in range(128)]
              for name, uniform in (("random", True), ("bandit", False))}
    return dict(labels=labels.tolist(), traces=traces)


def describe(data, plan):
    labels = np.array(plan["labels"])
    print("same arm for opposite pulses", (labels[::2] == labels[1::2]).sum(), "/", len(labels) // 2)
    for arm in np.unique(labels):
        indices = np.flatnonzero(labels == arm)
        jobs = [data["jobs"][i] for i in indices]
        rows = [data["results"][0][i] for i in indices]
        print("cluster", arm, "size", len(rows), "early L/R, late L/R",
              np.bincount([2 * (j["onset"] >= 10000) + int(j["direction"] == 8) for j in jobs],
                          minlength=4), "finishes",
              sum(bool(r["splits"][2]) for r in rows),
              "effective", sum(bool(r["changes"]) for r in rows),
              "onsets", sorted({j["onset"] for j in jobs}))
    for name, trials in plan["traces"].items():
        draws = [labels[i] for t in trials for i, _, _ in t["history"]]
        print(name, "draws", np.bincount(draws, minlength=4))
        for key in ("proposal", "accepted"):
            print(key, np.bincount([t[key] for t in trials], minlength=len(data["options"])))


def plot(data, plan, path):
    """Show average pooled observations at each end of the discovery windows."""
    labels = np.array(plan["labels"])
    windows = np.array([r["window"] for r in data["results"][0]])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="830" height="670" '
           'font-family="sans-serif" fill="#dfeaf4" font-size="16">',
           '<rect width="100%" height="100%" fill="#101923"/>',
           '<text x="24" y="34" font-size="21">A01 · Mean visible road by cluster</text>',
           '<text x="24" y="62">Brighter cells indicate more visible asphalt.</text>',
           '<text x="250" y="96">First frame</text><text x="535" y="96">700 ms later</text>']
    for i in range(4):
        y = 110 + i * 138
        group = windows[labels == i]
        svg.extend([f'<text x="24" y="{y + 50}">Cluster {i}</text>',
                    f'<text x="24" y="{y + 78}">{len(group)} attempts</text>'])
        for x, frame in [(250, 0), (535, -1)]:
            mean = group[:, frame].mean(axis=0)
            svg.append(f'<g transform="translate({x} {y}) scale(12)">')
            for level in range(17):
                cells = np.flatnonzero(np.rint(mean / 4) == level)
                if len(cells):
                    shape = "".join(f"M{c % 20} {c // 20}h1v1h-1Z" for c in cells)
                    color = f"rgb({17+10*level},{37+13*level},{58+11*level})"
                    svg.append(f'<path fill="{color}" d="{shape}"/>')
            svg.append('</g>')
    path.write_text("\n".join(svg + ["</svg>"]))


def performance(rows):
    values = dict(finishes=school.profile(rows), complete=school.consistent(rows)[1])
    for name, indices in (("early", (0, 1, 2)), ("late", (0, 3, 4))):
        values[name] = school.metrics([r for i, r in enumerate(rows) if i % 5 in indices])
    return values


def report(test, plan):
    policies = [performance(rows) for rows in test["results"]]
    print("checkpoint 10", policies[0])
    for name, trials in plan["traces"].items():
        for key in ("proposal", "accepted"):
            chosen = [policies[t[key]] for t in trials]
            finishes = np.mean([p["finishes"] for p in chosen], axis=0)
            print(name, key, "mean finishes", finishes, "all five",
                  np.mean([p["complete"] for p in chosen]))
            recovered = eligible = 0
            for timing in ("early", "late"):
                for side in ("left", "right"):
                    paired = [p[timing][side] for p in chosen]
                    recovered += sum(r["recovered"] for r in paired)
                    eligible += sum(r["eligible"] for r in paired)
                    print(timing, side, "recovered / eligible",
                          np.mean([r["recovered"] for r in paired]),
                          np.mean([r["eligible"] for r in paired]))
            print("disturbed finish rate", finishes[1:].sum() / (4 * chosen[0]["early"]["starts"]),
                  "paired recovery rate", recovered / eligible if eligible else None)
    return policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="collect missing simulator results")
    args = parser.parse_args()
    if args.run:
        ROOT.mkdir(parents=True, exist_ok=True)
        spec = experiment()
        with (ROOT / "lock").open("a") as lock, ThreadPoolExecutor(5) as pool:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            data = collect(pool, spec)
            plan = train(data)
            school.save(ROOT / "plan.json", plan)
            test = evaluate(pool, spec)
    else:
        data, test = [json.loads((ROOT / f"{name}.json").read_text())
                      for name in ("practice", "test")]
        if any(len(d["results"]) != len(d["options"]) for d in (data, test)):
            parser.error("incomplete simulator cache, use --run")
        plan = train(data)
    if data["options"] != test["options"] or data["state"] != test["state"]:
        parser.error("mismatched practice and test caches")
    plot(data, plan, ROOT / "clusters.svg")
    describe(data, plan)
    report(test, plan)


if __name__ == "__main__":
    main()
