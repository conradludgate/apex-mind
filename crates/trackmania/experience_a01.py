"""Compare multimodal and visual-only practice scheduling on identical A01 outcomes."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

import bandit_a01 as pilot
import experience
import scheduler
import school
import value

ROOT = pilot.ROOT / "experience"


def observer_jobs():
    return [j for j in school.mixed_jobs(school.scenarios(73156, 8)) if j["direction"]]


def collect(pool, data):
    # Independent observer training starts. No feedback or test outcomes used.
    training = observer_jobs()
    if {j["seed"] for j in training} & {j["seed"] for j in data["jobs"]}:
        raise ValueError("observer and discovery starts overlap")
    clean = [dict(job, direction=0) for job in data["jobs"][::4]]
    for name, jobs in (("observer", training), ("discovery", data["jobs"]), ("clean", clean)):
        path = ROOT / f"{name}.json"
        if not path.exists():
            rows = school.run(pool, data["options"][:1], [dict(j, record_views=True) for j in jobs])[0]
            school.save(path, dict(state=data["state"], jobs=jobs, rows=rows))
            print(name, len(rows), flush=True)


def signals(row):
    frames = np.asarray(row["views"], np.float32) / 64
    # Frame t is observed before sending command t. Average five 20 ms
    # commands in the preceding 100 ms after the 100 ms motor delay.
    commands = np.asarray(row["commands"], np.uint8)
    applied = np.pad(commands, (10, 0))[:5 * len(frames)].reshape(-1, 5)
    actions = ((applied[..., None] & [1, 2, 4, 8]) != 0).mean(1, dtype=np.float32)
    return frames, actions


def training_example(row):
    frames, actions = signals(row)
    events = [(ms, reward) for ms, reward in zip(row["splits"], (.12, .12, 1.), strict=True)
              if ms]
    episode = value.Episode(np.arange(len(frames)) * 100, frames, events)
    return frames, actions, episode.returns(4000)


def window_start(job):
    # Round release plus the 100 ms motor delay up to a sample boundary.
    return (job["onset"] + job["duration"] + 199) // 100


def encode(data, weights, discovery):
    records = []
    for job, original, row in zip(data["jobs"], data["results"][0], discovery, strict=True):
        start = window_start(job)
        if (any(original[k] != row[k] for k in ("start", "changes", "splits"))
                or original["window"] != row["views"][start:start+8]):
            raise ValueError("discovery replay differs from original experience")
        records.append(experience.features(weights, *signals(row), start))
    return records


def deviations(weights, discovery, clean, records):
    # Exploratory paired control. Subtract only features available at the
    # same time in an undisturbed replay from the same random start.
    by_seed = {j["seed"]: row for j, row in zip(clean["jobs"], clean["rows"], strict=True)}
    result = []
    for job, row, record in zip(discovery["jobs"], discovery["rows"], records, strict=True):
        other = by_seed[job["seed"]]
        if row["start"] != other["start"]:
            raise ValueError("unmatched clean control")
        start = window_start(job)
        reference = experience.features(weights, *signals(other), start)
        result.append({key: x - reference[key] for key, x in record.items()})
    return result


def diagnostics(weights, discovery, records):
    # Outcomes and timing here are for interpretation only.
    mse = []
    for job, row in zip(discovery["jobs"], discovery["rows"], strict=True):
        frames, actions, targets = training_example(row)
        _, errors, estimates = experience.observe(weights, frames, actions)
        start = window_start(job)
        window = slice(start, start + 8)
        mse.append([np.mean(x[window] ** 2) for x in
                    (errors, frames - np.roll(frames, 1, axis=0), estimates - targets, targets)])
    print("window MSE (predict, repeat, value, zero)", np.mean(mse, axis=0))
    jobs = discovery["jobs"]
    times = np.array([j["onset"] for j in jobs])
    seeds = np.array([j["seed"] for j in jobs])
    for key in records[0]:
        x = np.stack([record[key] for record in records])
        distances = ((x[:, None] - x[None, :]) ** 2).sum(axis=2)
        distances[seeds[:, None] == seeds[None, :]] = np.inf
        nearest = distances.argmin(axis=1)
        print(key, "median onset gap (ms)", np.median(abs(times - times[nearest])))


def rates(policies, trials):
    chosen = [policies[t["accepted"]] for t in trials]
    finishes = np.mean([p["finishes"] for p in chosen], axis=0)
    paired = [p[time][direction] for p in chosen for time in ("early", "late")
              for direction in ("left", "right")]
    starts = chosen[0]["early"]["starts"]
    eligible = sum(r["eligible"] for r in paired)
    return dict(clean=float(finishes[0] / starts), disturbed=float(finishes[1:].sum() / (4 * starts)),
                recovery=sum(r["recovered"] for r in paired) / eligible if eligible else None,
                late_right=float(finishes[4] / starts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="record missing observer episodes")
    args = parser.parse_args()
    if not (pilot.ROOT / "practice.json").exists() or not (pilot.ROOT / "test.json").exists():
        parser.error("run bandit_a01.py --run first")
    data = json.loads((pilot.ROOT / "practice.json").read_text())
    if len(data["results"]) != len(data["options"]):
        parser.error("incomplete practice cache, run bandit_a01.py --run")
    if args.run:
        ROOT.mkdir(parents=True, exist_ok=True)
        if any(data[k] != v for k, v in pilot.experiment().items()):
            parser.error("pilot cache differs from current checkpoint or practice jobs")
    elif not (ROOT / "clean.json").exists():
        parser.error("run experience_a01.py --run first")
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.run:
            with ThreadPoolExecutor(5) as pool:
                collect(pool, data)
        compare(data)


def compare(data):
    training, discovery, clean = [json.loads((ROOT / f"{name}.json").read_text())
                                  for name in ("observer", "discovery", "clean")]
    if (training["state"] != data["state"] or discovery["state"] != data["state"]
            or training["jobs"] != observer_jobs()
            or len(training["rows"]) != len(training["jobs"])
            or clean["state"] != data["state"]
            or clean["jobs"] != [dict(job, direction=0) for job in data["jobs"][::4]]
            or discovery["jobs"] != data["jobs"]
            or {j["seed"] for j in training["jobs"]} & {j["seed"] for j in data["jobs"]}):
        raise ValueError("inconsistent observer data")
    weights = experience.fit([training_example(r) for r in training["rows"]])
    records = encode(data, weights, discovery["rows"])
    np.savez(ROOT / "observer.npz", *weights)
    blocks = list(records[0])
    plans = {"visual": pilot.train(data)}
    for omit in [None] + blocks:
        names = [name for name in blocks if name != omit]
        labels = scheduler.cluster_features(experience.combine(records, names), 4)
        key = f"without-{omit}" if omit else "full"
        plans[key] = pilot.schedule_trials(data, labels)
    relative = deviations(weights, discovery, clean, records)
    labels = scheduler.cluster_features(experience.combine(relative, blocks), 4)
    plans["relative"] = pilot.schedule_trials(data, labels)
    diagnostics(weights, discovery, records)
    for key, plan in plans.items():
        labels = np.array(plan["labels"])
        accepted = [trial["accepted"] for trial in plan["traces"]["bandit"]]
        print(key, "same", (labels[::2] == labels[1::2]).sum(),
              "accepted", np.bincount(accepted, minlength=5))
    plan = plans["full"]
    pilot.describe(data, plan)
    pilot.plot(data, plan, ROOT / "clusters.svg")
    school.save(ROOT / "plans.json", plans)
    test = json.loads((pilot.ROOT / "test.json").read_text())
    if (any(data[k] != test[k] for k in ("state", "options"))
            or len(test["results"]) != len(data["options"])
            or test["jobs"] != school.mixed_jobs(school.scenarios(5, 20, True))):
        raise ValueError("mismatched evaluation")
    policies = [pilot.performance(rows) for rows in test["results"]]
    print("random", rates(policies, plan["traces"]["random"]))
    for name, comparison in plans.items():
        print(name, rates(policies, comparison["traces"]["bandit"]))
    pilot.plot(data, plans["without-memory"], ROOT / "without-memory.svg")
    pilot.describe(data, plans["relative"])
    pilot.plot(data, plans["relative"], ROOT / "relative.svg")


if __name__ == "__main__":
    main()
