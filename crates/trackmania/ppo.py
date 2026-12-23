"""A01 clipped actor-critic with successful trajectory replay."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import deep
import scheduler
import school
import train
import value

MODES = ("ppo-bandit", "ppo-random")
HORIZON = 6000
VAR = deep.SIGMA**2


def episode(masks, splits):
    # Pool 2x2 mask cells. Include motion over the driver's reaction period.
    pooled = masks.reshape(-1, 10, 2, 20, 2).mean((2, 4), dtype=np.float32) / 64
    x = pooled.reshape(len(masks), -1)
    motion = x - x[np.maximum(np.arange(len(x)) - 5, 0)]
    events = [(ms, reward) for ms, reward in zip(splits, (.2, .2, 1.), strict=True) if ms]
    return value.Episode(np.arange(len(x)) * 20 + 100, np.column_stack((x, motion)), events)


def clipped_gradient(mean, old, noise, advantage):
    """Negative clipped surrogate derivative with fixed Gaussian variance."""
    residual = old + noise - mean
    log_ratio = ((noise**2 - residual**2).sum(axis=1)) / (2 * VAR)
    ratio = np.exp(np.clip(log_ratio, -40, 40))
    clipped = ((advantage > 0) & (ratio > 1.2)) | ((advantage < 0) & (ratio < .8))
    scale = np.where(clipped, 0., -ratio * advantage / VAR)
    return scale[:, None] * residual


def update(params, critic, moments, memory, jobs, rows, step, *, actor=deep.sequence, paired=True,
           optimize=None):
    if not rows or (paired and any(row["start"] != rows[0]["start"] for row in rows)):
        raise ValueError("unpaired practice")
    episodes = []
    batch = []
    for job, row in zip(jobs, rows, strict=True):
        masks = np.array(row.pop("masks"), np.uint8).reshape(-1, 800)
        if not 0 < len(masks) <= len(job["exploration"]):
            raise ValueError("unexpected rollout length")
        ep = episode(masks, row["splits"])
        ep.events.extend(row.get("bonuses", ()))
        episodes.append(ep)
        # Freeze the critic baseline before learning from these returns.
        advantage = ep.returns(HORIZON) - critic.predict(ep.observations)
        noise = np.array(job["exploration"], np.float32)[:len(masks)]
        inputs = row.pop("policy_input", masks)
        if len(inputs) != len(masks):
            raise ValueError("misaligned visual observations")
        batch.append((inputs, actor(params, inputs), noise, advantage))
    advantages = np.concatenate([item[-1] for item in batch])
    scale = max(advantages.std(), 1e-5)
    centre = advantages.mean()
    critic.fit(episodes, HORIZON, epochs=3)
    # Replay as a policy retention penalty, outside the on-policy surrogate.
    replay = memory[(step - 1) % len(memory)] if memory else None
    for epoch in range(2):
        total = [np.zeros_like(p) for p in params]
        for masks, old, noise, advantage in batch:
            def objective(mean):
                return clipped_gradient(mean, old, noise, (advantage - centre) / scale) / len(advantages)

            for g, grad in zip(total, actor(params, masks, objective), strict=True):
                g += grad
        if replay:
            masks, target = replay

            def retention(mean):
                return .25 * (mean - target) / (len(masks) * VAR)

            for g, grad in zip(total, actor(params, masks, retention), strict=True):
                g += grad
        if optimize is None:
            train.adam(params, *moments, total, 2 * step - 1 + epoch, .00002)
        else:
            optimize(params, moments, total, epoch)
    for row, (masks, old, _, _) in zip(rows, batch, strict=True):
        if row["splits"][2]:
            memory.append((masks, old))
    return dict(replayed=replay is not None, retained=len(memory),
                advantage_rms=float(np.sqrt(np.mean(advantages**2))))


def learn(pool, name, data):
    params = deep.initial()
    critic = value.Value(400, 812)
    moments = [[np.zeros_like(p) for p in params] for _ in range(2)]
    memory = deque(maxlen=12)
    agent = scheduler.Scheduler(data["labels"], [bool(r["splits"][2]) for r in data["results"]], 435)
    rng = np.random.default_rng(2307)
    history = []
    deep.export(name, params)
    for step in range(1, deep.STEPS + 1):
        index = agent.select(uniform=name == "ppo-random", cover=True)
        job = data["jobs"][index]
        probe = dict(job, seed=int(rng.integers(1, 2**63)))
        jobs = [dict(job, exploration=rng.normal(0, deep.SIGMA, (job["limit"] // 20, 4))
                     .round(5).tolist()) for _ in range(4)]
        jobs[0]["direction"] = 0
        before, *rows = deep.run(pool, name, [probe, *jobs])
        stats = update(params, critic, moments, memory, jobs, rows, step)
        deep.export(name, params)
        after = deep.run(pool, name, [probe])[0]
        if before["start"] != after["start"]:
            raise ValueError("probe start changed")
        gain = school.score([after]) - school.score([before])
        if name == "ppo-bandit":
            agent.update(gain)
        history.append(dict(index=index, arm=data["labels"][index], probe=probe, gain=gain,
                            before=before, after=after, results=rows, **stats))
        school.save(deep.ROOT / f"{name}.json", history)
        print(name, step, index, [r["splits"][2] for r in rows], stats, flush=True)
    np.savez(deep.ROOT / f"{name}-critic.npz", *critic.params)


def drift(pool, discovery):
    """Measure policy changes on the same frames without steering the car."""
    jobs = [dict(j, exploration=[[0.] * 4] * (j["limit"] // 20)) for j in discovery["jobs"][:4]]
    rows = deep.run(pool, "base", jobs)
    for row, reference in zip(rows, discovery["results"][:4], strict=True):
        if row["start"] != reference["start"] or row["splits"] != reference["splits"]:
            raise ValueError("baseline replay mismatch")
    masks = [np.asarray(row["masks"], np.uint8).reshape(-1, 800) for row in rows]
    baseline = deep.initial()
    metrics = {}
    for name in ("base", "random", "bandit", *MODES):
        model = json.loads((train.ROOT / f"deep-{name}.json").read_text())
        arrays = model["weights"] + model["gru"]["weights"] + model["depth"]
        params = [np.asarray(x, np.float32).reshape(y.shape)
                  for x, y in zip(arrays, baseline, strict=True)]
        logits = np.concatenate([deep.sequence(params, m) for m in masks])
        probs = 1 / (1 + np.exp(-logits[:, 2:]))
        steer = ((probs[:, 1] - probs[:, 0]) * model["steering_gain"]).clip(-1, 1)
        if name == "base":
            if any(not np.array_equal(x, y) for x, y in zip(params, baseline, strict=True)):
                raise ValueError("starting weights changed")
            old, initial = logits, steer
        else:
            metrics[name] = dict(frames=len(steer), rms_logit=float(np.mean((logits - old)**2)**.5),
                                 mean_steering=float(np.mean(abs(steer - initial))))
    school.save(deep.REPORT / "ppo-drift.json", metrics)


def audit(name, discovery):
    """Verify that the recorded choices, pulse probes and practice starts match."""
    log = json.loads((deep.ROOT / f"{name}.json").read_text())
    if len(log) != deep.STEPS:
        raise ValueError("incomplete training run")
    agent = scheduler.Scheduler(discovery["labels"],
                                [bool(r["splits"][2]) for r in discovery["results"]], 435)
    for h in log:
        index = agent.select(uniform=name == "ppo-random", cover=True)
        job = discovery["jobs"][index]
        if (index != h["index"] or h["arm"] != discovery["labels"][index]
                or h["probe"] != dict(job, seed=h["probe"]["seed"])
                or h["probe"]["seed"] == job["seed"]
                or h["before"]["start"] != h["after"]["start"]
                or len(h["results"]) != 4 or h["results"][0]["changes"]
                or any(row["start"] != discovery["results"][index]["start"] for row in h["results"])):
            raise ValueError("inconsistent training history")
        gain = school.score([h["after"]]) - school.score([h["before"]])
        if gain != h["gain"]:
            raise ValueError("inconsistent probe reward")
        if name == "ppo-bandit":
            agent.update(gain)
    print(name, "draws", np.bincount([h["arm"] for h in log], minlength=4),
          "updates with replay", sum(h["replayed"] for h in log))


def report(discovery):
    base = json.loads((deep.REPORT / "base.json").read_text())
    if base["jobs"] != school.mixed_jobs(school.scenarios(6, 20, True)):
        raise ValueError("expected evaluation panel 6")
    print("matched observations", json.loads((deep.REPORT / "ppo-drift.json").read_text()))
    for name in MODES:
        audit(name, discovery)
    for name in ("base", "random", "bandit", *MODES):
        sample = json.loads((deep.REPORT / f"{name}.json").read_text())
        rows = sample["results"]
        if sample["jobs"] != base["jobs"] or any(
                r["start"] != b["start"] for r, b in zip(rows, base["results"], strict=True)):
            raise ValueError("mismatched evaluation")
        eligible = deep.eligible(rows)
        print(name, "clean / early L,R / late L,R", school.profile(rows),
              "paired", sum(bool(rows[i]["splits"][2]) for i in eligible), "/", len(eligible))
        if name == "base":
            continue
        handoff = json.loads((deep.REPORT / f"handoff-{name}.json").read_text())
        if handoff["indices"] != sorted(deep.eligible(base["results"])):
            raise ValueError("mismatched handoff panel")
        clean = forced = both = 0
        for i, a, b in zip(handoff["indices"], handoff["results"][::2],
                           handoff["results"][1::2], strict=True):
            ref = base["results"][i]
            if a["start"] != ref["start"] or b["start"] != ref["start"] or b["changes"] != ref["changes"]:
                raise ValueError("handoff mismatch")
            clean += bool(a["splits"][2])
            forced += bool(b["splits"][2])
            both += bool(a["splits"][2] and b["splits"][2])
        print("handoffs", len(handoff["indices"]), "clean", clean, "disturbed", forced, "both", both)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="restart both PPO schedules")
    args = parser.parse_args()
    if not (deep.ROOT / "discovery.json").exists() or not (deep.REPORT / "handoff-bandit.json").exists():
        parser.error("run deep.py --run first")
    if not args.run and not (deep.REPORT / "ppo-drift.json").exists():
        parser.error("run ppo.py --run first")
    with (deep.ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = json.loads((deep.ROOT / "discovery.json").read_text())
        if args.run:
            with ThreadPoolExecutor(5) as pool:
                for name in MODES:
                    learn(pool, name, data)
                for name in MODES:
                    deep.evaluate(pool, name)
                deep.handoff(pool, MODES)
                drift(pool, data)
        report(data)


if __name__ == "__main__":
    main()
