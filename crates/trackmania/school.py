"""A01 only. Adapt visual feedback from matched practice attempts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import subprocess

import numpy as np

import practice
import rescue
import train

ROOT = train.ROOT / "school"
REPORT = train.ROOT.parent / "evaluation/school"
INITIAL = [.055, .08, 8., 0., 0.]
DIRECTIONS = (0, 4, 8)


def scenarios(number, count, test=False):
    rng = np.random.default_rng([892731, int(test), number])
    jobs = []
    for _ in range(count):
        job = rescue.situation(rng, 0, test)
        job["limit"] = 36000
        # Reserve the upper half of the seed space for evaluation.
        job["seed"] |= int(test) << 63
        for direction in DIRECTIONS:
            jobs.append(dict(job, direction=direction))
    return jobs


def candidates(weights, number):
    rng = np.random.default_rng([32449, number])
    yield weights
    scale = 1. if number <= 4 else .4
    for delta in rng.normal(size=(2, 5)) * scale * [.012, .016, 1.6, .5, .38]:
        for sign in (-1, 1):
            yield np.clip(weights + sign * delta, [.015, .025, 1, -2, -1],
                          [.14, .18, 16, 2, 2]).tolist()


def trial(job):
    return rescue.simulate(("a01", "school", [job]))[0]


def run(pool, options, jobs):
    # Keep matched starts adjacent so each candidate gets one identical
    # situation per worker wave. Restore policy-major order for scoring.
    rows = list(pool.map(trial, [dict(job, guide=w) for job in jobs for w in options]))
    return [rows[i::len(options)] for i in range(len(options))]


def score(rows):
    return sum(value * (1 - .1 * ms / 36000)
               for row in rows for ms, value in zip(row["splits"], (.12, .12, 1.), strict=True)
               if ms)


def counts(rows):
    return [sum(bool(r["splits"][2]) for r in rows[i::3]) for i in range(3)]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def mixed_jobs(starts):
    # One clean attempt plus two directions at each of two times.
    jobs = []
    for i in range(0, len(starts), 3):
        clean, left, right = starts[i:i + 3]
        jobs.extend((clean, left, right))
        jobs.extend(dict(job, onset=job["onset"] + 10000) for job in (left, right))
    return jobs


def profile(rows):
    """Finish counts in clean, early left/right, late left/right order."""
    return [sum(bool(r["splits"][2]) for r in rows[i::5]) for i in range(5)]


def consistent(rows):
    finishes = profile(rows)
    complete = sum(all(r["splits"][2] for r in rows[i:i + 5])
                   for i in range(0, len(rows), 5))
    return min(finishes), complete, sum(finishes)


def improves(base, candidate):
    old, new = profile(base), profile(candidate)
    return (new[0] >= old[0] and sum(new) >= sum(old)
            and all(min(new[i::2]) >= min(old[i::2]) for i in (1, 2))
            and consistent(candidate) > consistent(base))


def learn(pool, state):
    number = state["round"] + 1
    guarded = number > 8
    starts = scenarios(number, 10 if guarded else 3)
    split = 4 * len(DIRECTIONS)
    jobs = mixed_jobs(starts[:split]) if guarded else starts
    options = list(candidates(state["weights"], number))
    results = run(pool, options, jobs)
    rank = consistent if guarded else score
    winner = max(range(len(options)), key=lambda i: rank(results[i]))
    record = dict(options=options, jobs=jobs, results=results)
    if guarded and winner:
        checks = mixed_jobs(starts[split:])
        validation = run(pool, [options[0], options[winner]], checks)
        record["validation"] = dict(challenger=winner, jobs=checks, results=validation)
        if not improves(*validation):
            winner = 0
    save(ROOT / f"round-{number}.json", dict(record, winner=winner))
    counts_for_round = profile if guarded else counts
    state.update(round=number, weights=options[winner])
    save(ROOT / f"checkpoint-{number}.json", state)
    save(ROOT / "state.json", state)
    print(f"round {number}", dict(finishes=[counts_for_round(rows) for rows in results],
                                  winner=winner, weights=state["weights"]), flush=True)


def metrics(rows):
    clean = rows[::3]
    report = dict(finishes=counts(rows), starts=len(clean))
    for i, direction in enumerate(("left", "right"), 1):
        changed = [(base, forced) for base, forced in zip(clean, rows[i::3], strict=True)
                   if forced["changes"]]
        paired = [forced for base, forced in changed if base["splits"][2]]
        report[direction] = dict(changed=len(changed),
                                 recovered=sum(bool(row["splits"][2]) for row in paired),
                                 eligible=len(paired))
    report["pass"] = (len(clean) >= 20 and report["finishes"][0] >= .9 * len(clean)
                      and all(report["finishes"][i] >= .8 * len(clean)
                              and report[d]["eligible"] >= .8 * len(clean)
                              and report[d]["recovered"] >= .8 * report[d]["eligible"]
                              for i, d in enumerate(("left", "right"), 1)))
    return report


def compare(pool, state, seed, count):
    base = json.loads((ROOT / "checkpoint-8.json").read_text())
    if base["reference"] != state["reference"]:
        raise ValueError("round 8 used a different reference")
    jobs = mixed_jobs(scenarios(seed, count, True))
    options = [base["weights"]]
    if state["weights"] != options[0]:
        options.append(state["weights"])
    results = run(pool, options, jobs)
    REPORT.mkdir(parents=True, exist_ok=True)
    save(REPORT / f"mixed-round-{state['round']}-{seed}-{count}.json",
         dict(state=state, options=options, jobs=jobs, results=results))
    for label, rows in zip(("round 8", "practice")[:len(options)], results, strict=True):
        print(label, profile(rows), "all five", consistent(rows)[1])
        for timing, indices in (("early", (0, 1, 2)), ("late", (0, 3, 4))):
            print(timing, metrics([row for i, row in enumerate(rows) if i % 5 in indices]))
    if len(options) == 1:
        print("Current weights match round 8.")


def evaluate(pool, state, seed, count, late=False):
    jobs = scenarios(seed, count, True)
    options = [INITIAL, state["weights"]]
    labels = ["initial", "practice"]
    if late:
        jobs = [dict(job, onset=job["onset"] + 10000) for job in jobs]
        options = options[-1:]
        labels = labels[-1:]
    elif state["round"] > 4:
        earlier = json.loads((ROOT / "checkpoint-4.json").read_text())
        options.insert(1, earlier["weights"])
        labels.insert(1, "round 4")
    results = run(pool, options, jobs)
    REPORT.mkdir(parents=True, exist_ok=True)
    prefix = "late-" if late else ""
    save(REPORT / f"{prefix}round-{state['round']}-{seed}-{count}.json",
         dict(state=state, options=options, jobs=jobs, results=results))
    for label, rows in zip(labels, results, strict=True):
        print(label, metrics(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rounds", type=int)
    mode.add_argument("--test", type=int, help="paired starts per condition")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--mixed", action="store_true",
                        help="compare with round 8 on early and late mistakes")
    timing.add_argument("--late", action="store_true",
                        help="test the current policy with pulses ten seconds later")
    parser.add_argument("--seed", type=int, default=1, help="test panel ID")
    args = parser.parse_args()
    if (args.late or args.mixed) and not args.test:
        parser.error("timing options require --test")
    if (args.rounds or args.test or 0) <= 0 or args.seed < 0:
        parser.error("expected positive count and nonnegative seed")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as lock, ThreadPoolExecutor(5) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "state.json"
        if not path.exists():
            if args.test:
                parser.error("practice first")
            subprocess.run([practice.BINARY, "--school-reference"], check=True)
        digest = hashlib.sha256((ROOT / "guide.bin").read_bytes()).hexdigest()
        state = json.loads(path.read_text()) if path.exists() else dict(
            round=0, weights=INITIAL, reference=digest)
        if digest != state["reference"]:
            raise ValueError("reference changed")
        if args.mixed:
            if state["round"] < 8:
                parser.error("--mixed requires at least eight practice rounds")
            compare(pool, state, args.seed, args.test)
        elif args.test:
            evaluate(pool, state, args.seed, args.test, args.late)
        else:
            for _ in range(args.rounds):
                learn(pool, state)


if __name__ == "__main__":
    main()
