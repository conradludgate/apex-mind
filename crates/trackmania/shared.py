"""End-to-end RGB training with one spatial encoder shared by both systems."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import adapt
import motivation
import ppo
import school
import together
import train
import world

ROOT = train.ROOT / "shared"
REPORT = world.REPORT.parent / "shared"


def initialize():
    rng = np.random.default_rng(8329)
    return [rng.normal(0, .6, (12, 16)).astype(np.float32), np.zeros(16, np.float32),
            rng.normal(0, .4, (16, 4)).astype(np.float32), np.full(4, -1., np.float32)]


def encode(params, rgb):
    kernel, bias, pointwise, offset = params
    cells = rgb.reshape(-1, 10, 2, 20, 2, 3).transpose(0, 1, 3, 2, 4, 5)
    x = cells.reshape(-1, 12).astype(np.float32) / 255 - .5
    hidden = np.maximum(0, x @ kernel + bias)
    features = 1 / (1 + np.exp(-(hidden @ pointwise + offset)))
    packed = features.reshape(-1, 10, 20, 2, 2).transpose(0, 1, 3, 2, 4)
    return packed.reshape(-1, 800), (x, hidden, features)


def backward(params, cache, error):
    x, hidden, features = cache
    dy = error.reshape(-1, 10, 2, 20, 2).transpose(0, 1, 3, 2, 4).reshape(-1, 4)
    dz = dy * features * (1 - features)
    dh = (dz @ params[2].T) * (hidden > 0)
    return [x.T @ dh, dh.sum(0), hidden.T @ dz, dz.sum(0)]


def quantize(features):
    return np.floor(features * 64 + .5).astype(np.uint8)


def export(params, planner, name="shared"):
    check = np.random.default_rng(841).integers(0, 256, (1, 2400), dtype=np.uint8)
    cnn = dict(zip(("kernel", "bias", "pointwise", "offset"),
                   [p.tolist() for p in params[-4:]], strict=True))
    cnn.update(check=check[0].tolist(), expected=quantize(encode(params[-4:], check)[0])[0].tolist())
    together.export(name, params[:-5], trust=params[-5].tolist(),
                    world=planner.export(), shared=cnn)


def restore():
    path = ROOT / "state.npz"
    if path.exists():
        state, origin, model = motivation.restore(path)
        with np.load(path) as data:
            return state, origin, model, int(data["start"]), world.World(data["episodes"])
    return initial()


def initial():
    if not (world.ROOT / "state.npz").exists():
        raise FileNotFoundError("missing saved world learner")
    state, origin, model, _, planner = world.restore()
    step, params, moments, _, _ = state
    cnn = initialize()
    params.extend(cnn)
    for group in moments:
        group.extend(np.zeros_like(p) for p in cnn)
    return state, origin, model, step, planner


def learn(state, origin, progress, planner, number, start, jobs, rows):
    _, params, moments, critic, memory = state
    if any(a["start"] != b["start"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("unpaired practice")
    for row in rows:
        rgb = np.frombuffer(bytes.fromhex(row.pop("rgb")), np.uint8).reshape(-1, 2400)
        actual = np.asarray(row["masks"], np.uint8).reshape(-1, 800)
        expected = quantize(encode(params[-4:], rgb)[0])
        if actual.shape != expected.shape or np.max(np.abs(actual.astype(int)-expected)) > 1:
            raise ValueError("RGB feature mismatch")
        row["policy_input"] = rgb
    motivation.feedback(rows, progress, number-origin, supervised=False)
    new = [planner.observe(params[12:-5], row) for row in rows]
    before = [p.copy() for p in params]
    norms = []

    def actor(weights, inputs, error=None):
        weight = .05 / len(jobs)
        if inputs.shape[1] == 800:
            # Pre-RGB success replay has feature frames only.
            result = motivation.sequence(weights[:-4], inputs, error, weight, planner)
            return result if error is None else result + [np.zeros_like(p) for p in weights[-4:]]
        features, cache = encode(weights[-4:], inputs)
        result = motivation.sequence(weights[:-4], quantize(features), error, weight,
                                     planner, input_grad=True)
        if error is None:
            return result
        grads, motor, planning = result
        # Straight-through rounding. The two derivatives are on the unit scale.
        norms.append([float(np.linalg.norm(motor)), float(np.linalg.norm(planning))])
        return grads + backward(weights[-4:], cache, motor + planning)

    def optimize(weights, moments, grads, epoch):
        for sl, age, rate in ((slice(None, -5), number, .00002),
                              (slice(-5, -4), number-origin, .01),
                              (slice(-4, None), number-start, .002)):
            train.adam(weights[sl], moments[0][sl], moments[1][sl], grads[sl],
                       2*age - 1 + epoch, rate)

    stats = ppo.update(params, critic, moments, memory, jobs, rows, number,
                       actor=actor, paired=False, optimize=optimize)
    stats["deltas"] = [float(np.linalg.norm(p-q)) for p, q in zip(params, before, strict=True)]
    stats["visual_gradients"] = np.mean(norms, 0).tolist()
    return world.World(np.concatenate([planner.episodes, *new])), stats


def practice(pool, rounds):
    state, origin, progress, start, planner = restore()
    step, params, moments, critic, memory = state
    export(params, planner)
    for number in range(step+1, step+rounds+1):
        jobs = together.situations(number)
        maps = world.curriculum(number-start+12)
        rows = world.run(pool, "shared", maps, jobs)
        planner, stats = learn(state, origin, progress, planner, number, start, jobs, rows)
        for j in jobs:
            del j["exploration"]
        school.save(ROOT / f"round-{number}.json", dict(jobs=jobs, maps=maps, results=rows, **stats))
        motivation.persist(ROOT / "state.npz", (number, params, moments, critic, memory),
                           origin, progress, start=start, episodes=planner.episodes)
        export(params, planner)
        print(number, maps, [r["splits"] for r in rows], stats["visual_gradients"], flush=True)
    return step+rounds


def baseline(pool, start):
    state, _, _, number, planner = initial()
    if number != start:
        raise ValueError("source learner has changed")
    export(state[1], planner, "shared-start")
    adapt.evaluate(pool, "shared-start", start, REPORT)


def practice_stats(folder, start, step):
    logs = [json.loads((folder / f"round-{n}.json").read_text())
            for n in range(start+1, step+1)]
    schedule = []
    for log in logs:
        for track, job, row in zip(log["maps"], log["jobs"], log["results"], strict=True):
            schedule.append((track, job["seed"], job["onset"], job["duration"],
                             job["direction"], job["limit"], row["start"]))
    return logs, schedule


def report():
    with np.load(ROOT / "state.npz") as state:
        step, start = int(state["step"]), int(state["start"])
    logs, schedule = practice_stats(ROOT, start, step)
    deltas = np.array([log["deltas"] for log in logs])
    gradients = np.array([log["visual_gradients"] for log in logs])
    print("rounds updated: motor, planner, gate, CNN",
          *(np.count_nonzero(group.sum(1)) for group in
            (deltas[:, :12], deltas[:, 12:-5], deltas[:, -5:-4], deltas[:, -4:])))
    print("mean feature gradient norms: motor, planner", gradients.mean(0))
    for track in world.MAPS:
        rows = [row for log in logs for name, row in zip(log["maps"], log["results"], strict=True)
                if name == track]
        if rows:
            print(track, "practice", len(rows), motivation.crossings(rows))

    modes = [(REPORT, "shared-start", start), (REPORT, "shared", step)]
    for mode in adapt.MODES:
        folder = adapt.ROOT / mode
        if not (folder / "state.npz").exists():
            continue
        with np.load(folder / "state.npz") as control:
            if (int(control["start"]), int(control["step"])) != (start, step):
                continue
        if practice_stats(folder, start, step)[1] != schedule:
            raise ValueError("unmatched practice schedules")
        modes.append((adapt.REPORT, mode, step))

    panels = {}
    for folder, mode, number in modes:
        marker = folder / f"{mode}.json"
        if not marker.exists() or json.loads(marker.read_text())["step"] != number:
            raise ValueError(f"missing evaluation for {mode} round {number}, refresh with --test")
        for suffix in (*world.MAPS, "fresh"):
            data = json.loads((folder / f"{mode}-{suffix}.json").read_text())
            rows = data["results"]
            stride = 3 if suffix == "fresh" else 5
            expected = (school.scenarios(495037, 12, True) if stride == 3 else
                        school.mixed_jobs(school.scenarios(7, 4, True)))
            starts = [r["start"] for r in rows]
            if (data["jobs"] != expected or len(rows) != len(expected)
                    or panels.setdefault(suffix, starts) != starts):
                raise ValueError("unmatched test starts")
            print(mode, suffix, "crossings", motivation.crossings(rows),
                  "clean", motivation.crossings(rows[::stride]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=int, default=0)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.practice < 0:
        parser.error("expected nonnegative rounds")
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "lock").open("a") as lock, ThreadPoolExecutor(4) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.practice and not (ROOT / "state.npz").exists():
            parser.error("start with --practice N")
        if args.practice or args.test:
            step = practice(pool, args.practice)
        if args.test:
            adapt.evaluate(pool, "shared", step, REPORT)
            with np.load(ROOT / "state.npz") as data:
                baseline(pool, int(data["start"]))
        if args.test or not args.practice:
            report()


if __name__ == "__main__":
    main()
