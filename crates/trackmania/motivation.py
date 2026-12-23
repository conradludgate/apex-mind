"""Continue joint practice from the saved A01 learner using autonomous runs only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import deep
import ppo
import school
import together
import train
import value

ROOT = train.ROOT / "motivation"
REPORT = together.REPORT.parent / "motivation"
MODES = ("curious", "full", "quiet", "half")


def gate(weights, signals):
    return 1 / (1 + np.exp(-(signals[:, :64] @ weights[:64] + weights[64])))


def sequence(params, masks, error=None, prediction_weight=0., world=None, *, input_grad=False):
    planner = params[12:-1]
    raw, cache = together.plan(planner, masks, world)
    trust = gate(params[-1], raw)[:, None]
    result = deep.sequence(params[:12], masks, error, signals=raw * trust, input_grad=input_grad)
    if error is None:
        return result
    motor, incoming = result[:2]
    dz = (incoming * raw).sum(1) * trust[:, 0] * (1 - trust[:, 0])
    grad = np.append(raw[:, :64].T @ dz, dz.sum())
    upstream = incoming * trust
    upstream[:, :64] += dz[:, None] * params[-1][:64]
    if input_grad:
        planning, visual = together.plan_grad(planner, cache, upstream, prediction_weight,
                                               input_grad=True)
        return motor + planning + [grad], result[2], visual
    return motor + together.plan_grad(planner, cache, upstream, prediction_weight) + [grad]


def fade(age):
    return max(0., min(1., (10 - age) / 4))


def intrinsic(views, estimates):
    """Pay once for a new visual region and for increases in peak estimated progress."""
    memory = [views[0]]
    peak = estimates[0]
    for i in range(1, len(views)):
        novel = len(memory) <= 20 and np.min(np.mean((np.asarray(memory) - views[i])**2, axis=1)) > .01
        if novel:
            memory.append(views[i])
        gain = max(0., float(estimates[i] - peak))
        peak = max(peak, estimates[i])
        yield i, .001 * novel, .05 * gain


def feedback(rows, model, age, *, supervised=True):
    # Score the entire batch with the previous recognizer. Sample every 200 ms.
    features, labels = [], []
    strength = fade(age) if supervised else 0.
    for row in rows:
        masks = np.asarray(row["masks"], np.uint8).reshape(-1, 800)
        x = ppo.episode(masks, row["splits"]).observations[::10]
        times = np.arange(len(x)) * 200
        pred = model.predict(x).clip(0, 1)
        bonuses = []
        if supervised:
            target = np.searchsorted(row["gates"], times, side="right").astype(np.float32) / 16
            row["progress_mse"] = float(np.mean((pred - target)**2))
            row["zero_mse"] = float(np.mean(target**2))
            labels.append(target)
            bonuses = [(t, .01 * strength) for t in row["gates"] if strength]
        novelty = progress = 0.
        for i, n, p in intrinsic(x[:, :200], pred):
            if n + p:
                bonuses.append((int(times[i]), float(n+p)))
            novelty += n
            progress += p
        row.update(bonuses=bonuses, novelty=float(novelty), progress=progress)
        features.append(x)
    if strength:
        model.fit_targets(np.concatenate(features), np.concatenate(labels), epochs=8)


def restore(path):
    model = value.Value(400, 316)
    if path.exists():
        state = together.resume(path)
        with np.load(path) as data:
            origin = int(data["origin"])
            model.params = [data[f"progress_{i}"] for i in range(len(model.params))]
            model.rng.bit_generator.state = json.loads(str(data["progress_rng"]))
    else:
        state = together.resume(together.ROOT / "state.npz")
        origin, params, moments, _, _ = state
        for group in (params, *moments):
            group.append(np.zeros(65, np.float32))
    return state, origin, model


def persist(path, state, origin, model, **extra):
    together.persist(path, *state, origin=origin, **extra,
                     progress_rng=json.dumps(model.rng.bit_generator.state),
                     **{f"progress_{i}": p for i, p in enumerate(model.params)})


def learn(params, critic, moments, memory, jobs, rows, number, age, world=None):
    before = [p.copy() for p in params]

    def actor(weights, masks, error=None):
        return sequence(weights, masks, error, prediction_weight=.05 / len(jobs), world=world)

    def optimize(weights, moments, grads, epoch):
        # The gate starts with fresh Adam moments and its own bias correction.
        for sl, counter, rate in ((slice(None, -1), number, .00002),
                                  (slice(-1, None), age, .01)):
            train.adam(weights[sl], moments[0][sl], moments[1][sl], grads[sl],
                       2 * counter - 1 + epoch, rate)

    stats = ppo.update(params, critic, moments, memory, jobs, rows, number,
                       actor=actor, paired=False, optimize=optimize)
    deltas = [float(np.linalg.norm(p-q)) for p, q in zip(params, before, strict=True)]
    return stats, deltas


def practice(pool, rounds):
    path = ROOT / "state.npz"
    state, origin, model = restore(path)
    step, params, moments, critic, memory = state
    together.export("curious", params[:-1], trust=params[-1].tolist())
    for number in range(step + 1, step + rounds + 1):
        age = number - origin
        jobs = together.situations(number)
        rows = deep.run(pool, "curious", jobs)
        if any(a["start"] != b["start"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
            raise ValueError("unpaired practice")
        feedback(rows, model, age)

        stats, deltas = learn(params, critic, moments, memory, jobs, rows, number, age)
        for job in jobs:
            del job["exploration"]
        school.save(ROOT / f"round-{number}.json",
                    dict(jobs=jobs, results=rows, deltas=deltas, fade=fade(age), **stats))
        persist(path, (number, params, moments, critic, memory), origin, model)
        together.export("curious", params[:-1], trust=params[-1].tolist())
        print(number, [len(r["gates"]) for r in rows], [r["splits"] for r in rows], flush=True)


def crossings(rows):
    return (np.array([r["splits"] for r in rows]) > 0).sum(0)


def practice_report(state, origin):
    step, params, *_ = state
    logs = [json.loads((ROOT / f"round-{i}.json").read_text()) for i in range(origin+1, step+1)]
    if not logs:
        return
    changes = np.array([r["deltas"] for r in logs])
    print("rounds with motor, planner, gate updates",
          *(np.count_nonzero(changes[:, s].sum(1)) for s in
            (slice(None, 12), slice(12, -1), slice(-1, None))))
    guided = [r for log in logs if log["fade"] for r in log["results"]]
    free = [r for log in logs if not log["fade"] for r in log["results"]]
    print("with gate rewards", len(guided), crossings(guided))
    if free:
        print("without gate rewards", len(free), crossings(free))
        # Compare against a clock that only knows earlier runs' average progress.
        def targets(row):
            end = row["splits"][2] or 36000
            return np.searchsorted(row["gates"], np.arange(0, end, 200), side="right") / 16

        clock = np.mean([np.pad(y, (0, 180-len(y)), mode="edge")
                         for y in map(targets, guided)], axis=0)
        print("progress MSE, clock MSE", np.mean([r["progress_mse"] for r in free]),
              np.mean([np.mean((clock[:len(y)] - y)**2) for y in map(targets, free)]))
    rows = guided + free
    print("novelty saturated", sum(r["novelty"] >= .02 for r in rows), "of", len(rows))
    print("mean progress bonus", np.mean([r["progress"] for r in rows]))
    frames = together.REPORT / "frames.npz"
    if frames.exists():
        with np.load(frames) as samples:
            views = (together.plan(params[12:-1], samples[k])[0] for k in samples.files)
            signals = np.concatenate([s[2*together.DELAY:] for s in views])
        trust = gate(params[-1], signals)
        print("trust on reference frames, mean and p05/p95", trust.mean(),
              np.percentile(trust, [5, 95]))


def report(step):
    if json.loads((REPORT / "panel.json").read_text())["step"] != step:
        raise ValueError("practice changed, refresh with --test")
    jobs = school.mixed_jobs(school.scenarios(7, 20, True))
    starts = None
    for name in MODES:
        data = json.loads((REPORT / f"{name}.json").read_text())
        rows = data["results"]
        actual = [r["start"] for r in rows]
        if data["jobs"] != jobs or len(rows) != len(jobs) or (starts and starts != actual):
            raise ValueError("unmatched evaluation")
        starts = actual
        print(name, "crossings", crossings(rows), "clean", crossings(rows[::5]),
              "finishes by condition", school.profile(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=int, default=0)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.practice < 0:
        parser.error("use --practice N or --test")
    ROOT.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as lock, ThreadPoolExecutor(5) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "state.npz"
        if not path.exists() and not (together.ROOT / "state.npz").exists():
            parser.error("missing joint practice state")
        if not path.exists() and not args.practice:
            parser.error("start with --practice N")
        if args.practice or args.test:
            practice(pool, args.practice)
        state, origin, _ = restore(path)
        step = state[0]
        practice_report(state, origin)
        if args.test:
            (REPORT / "panel.json").unlink(missing_ok=True)
            for name in MODES:
                together.evaluate(pool, name, REPORT)
            school.save(REPORT / "panel.json", dict(step=step))
        if args.test or not args.practice:
            if not (REPORT / "panel.json").exists():
                parser.error("no complete evaluation, run --test")
            report(step)


if __name__ == "__main__":
    main()
