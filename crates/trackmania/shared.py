"""End-to-end RGB training with one spatial encoder shared by both systems."""
import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Encoder:
    name: str
    planes: int
    initialize: Callable
    encode: Callable
    backward: Callable
    export: Callable
    expand: Callable | None = None
    ablate: Callable | None = None

    @property
    def root(self):
        return ROOT.parent / self.name if self.planes > 1 else ROOT

    @property
    def report(self):
        return REPORT.parent / self.name


PACKED = Encoder("shared", 1, initialize, encode, backward, export)


def restore(encoder=PACKED):
    path = encoder.root / "state.npz"
    if path.exists():
        state, origin, model = motivation.restore(path)
        with np.load(path) as data:
            return state, origin, model, int(data["start"]), world.World(data["episodes"])
    return initial(encoder)


def initial(encoder=PACKED):
    if not (world.ROOT / "state.npz").exists():
        raise FileNotFoundError("missing saved world learner")
    state, origin, model, _, planner = world.restore()
    step, params, moments, _, _ = state
    if encoder.expand:
        encoder.expand(params, moments)
    cnn = encoder.initialize()
    params.extend(cnn)
    for group in moments:
        group.extend(np.zeros_like(p) for p in cnn)
    return state, origin, model, step, planner


def learn(state, origin, progress, planner, number, start, jobs, rows, encoder=PACKED, feedback=None):
    # The base actor always has 12 motor, 10 planner and one trust tensor.
    trunk = slice(23, None)
    actor_params = slice(None, 23)
    _, params, moments, critic, memory = state
    if any(a["start"] != b["start"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("unpaired practice")
    for row in rows:
        rgb = np.frombuffer(bytes.fromhex(row.pop("rgb")), np.uint8).reshape(-1, 2400)
        actual = np.asarray(row["masks"], np.uint8).reshape(-1, 800)
        expected = quantize(encoder.encode(params[trunk], rgb)[0])
        if encoder.planes > 1:
            row["planner_input"] = expected
            expected = np.floor(expected.mean(1) + .5).reshape(-1, 800)
        if actual.shape != expected.shape or np.max(np.abs(actual.astype(int)-expected)) > 1:
            raise ValueError("RGB feature mismatch")
        row["policy_input"] = rgb
    if feedback is None:
        motivation.feedback(rows, progress, number-origin, supervised=False)
    else:
        feedback(rows)
    new = [planner.observe(params[12:22], row) for row in rows]
    for row in rows:
        row.pop("planner_input", None)
    before = [p.copy() for p in params]
    norms = []

    def actor(weights, inputs, error=None):
        weight = .05 / len(jobs)
        if inputs.shape[1] == 800:
            # Pre-RGB success replay has feature frames only.
            if encoder.planes > 1:
                inputs = np.tile(inputs, (1, encoder.planes))
            result = motivation.sequence(weights[actor_params], inputs, error, weight, planner)
            return result if error is None else result + [np.zeros_like(p) for p in weights[trunk]]
        features, cache = encoder.encode(weights[trunk], inputs)
        result = motivation.sequence(weights[actor_params], quantize(features), error, weight,
                                     planner, input_grad=True)
        if error is None:
            return result
        grads, motor, planning = result
        # Straight-through rounding. The two derivatives are on the unit scale.
        norms.append([float(np.linalg.norm(motor)), float(np.linalg.norm(planning))])
        return grads + encoder.backward(weights[trunk], cache, motor + planning)

    def optimize(weights, moments, grads, epoch):
        for sl, age, rate in ((slice(None, 22), number, .00002),
                              (slice(22, 23), number-origin, .01),
                              (slice(23, None), number-start, .002)):
            train.adam(weights[sl], moments[0][sl], moments[1][sl], grads[sl],
                       2*age - 1 + epoch, rate)

    stats = ppo.update(params, critic, moments, memory, jobs, rows, number,
                       actor=actor, paired=False, optimize=optimize)
    stats["deltas"] = [float(np.linalg.norm(p-q)) for p, q in zip(params, before, strict=True)]
    stats["visual_gradients"] = np.mean(norms, 0).tolist()
    return world.World(np.concatenate([planner.episodes, *new])), stats


def practice(pool, rounds, encoder=PACKED):
    name, folder = encoder.name, encoder.root
    state, origin, progress, start, planner = restore(encoder)
    step, params, moments, critic, memory = state
    encoder.export(params, planner, name)
    for number in range(step+1, step+rounds+1):
        jobs = together.situations(number)
        maps = world.curriculum(number-start+12)
        rows = world.run(pool, name, maps, jobs)
        planner, stats = learn(state, origin, progress, planner, number, start, jobs, rows, encoder)
        for j in jobs:
            del j["exploration"]
        school.save(folder / f"round-{number}.json", dict(jobs=jobs, maps=maps, results=rows, **stats))
        motivation.persist(folder / "state.npz", (number, params, moments, critic, memory),
                           origin, progress, start=start, episodes=planner.episodes)
        encoder.export(params, planner, name)
        print(number, maps, [r["splits"] for r in rows], stats["visual_gradients"], flush=True)
    return step+rounds


def baseline(pool, start, encoder=PACKED):
    state, _, _, number, planner = initial(encoder)
    if number != start:
        raise ValueError("source learner has changed")
    name = encoder.name + "-start"
    encoder.export(state[1], planner, name)
    adapt.evaluate(pool, name, start, encoder.report)


def practice_stats(folder, start, step):
    logs = [json.loads((folder / f"round-{n}.json").read_text())
            for n in range(start+1, step+1)]
    schedule = []
    for log in logs:
        for track, job, row in zip(log["maps"], log["jobs"], log["results"], strict=True):
            schedule.append((track, job["seed"], job["onset"], job["duration"],
                             job["direction"], job["limit"], row["start"]))
    return logs, schedule


def report(encoder=PACKED):
    root, results, name = encoder.root, encoder.report, encoder.name
    with np.load(root / "state.npz") as state:
        step, start = int(state["step"]), int(state["start"])
        if encoder.planes > 1:
            for index, frames in ((0, 2), (12, 3)):
                weights = state[f"actor_{index}"].reshape(frames, encoder.planes, -1)
                deviation = weights - weights.mean(1, keepdims=True)
                print("channel-specific fraction of input weight norm", index,
                      float(np.linalg.norm(deviation) / np.linalg.norm(weights)))
    logs, schedule = practice_stats(root, start, step)
    deltas = np.array([log["deltas"] for log in logs])
    gradients = np.array([log["visual_gradients"] for log in logs])
    print("rounds updated: motor, planner, gate, CNN",
          *(np.count_nonzero(group.sum(1)) for group in
            (deltas[:, :12], deltas[:, 12:22], deltas[:, 22:23], deltas[:, 23:])))
    print("mean feature gradient norms: motor, planner", gradients.mean(0))
    for track in world.MAPS:
        rows = [row for log in logs for name, row in zip(log["maps"], log["results"], strict=True)
                if name == track]
        if rows:
            print(track, "practice", len(rows), motivation.crossings(rows))

    modes = [(results, name+"-start", start), (results, name, step)]
    if encoder.ablate:
        modes.append((results, name+"-mean", step))
    if encoder.planes > 1 and (ROOT / "state.npz").exists():
        with np.load(ROOT / "state.npz") as small:
            if (int(small["start"]), int(small["step"])) == (start, step):
                if practice_stats(ROOT, start, step)[1] != schedule:
                    raise ValueError("unmatched shared CNN practice")
                modes.append((REPORT, "shared", step))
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


def main(encoder=PACKED):
    root, results, name = encoder.root, encoder.report, encoder.name
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=int, default=0)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.practice < 0:
        parser.error("expected nonnegative rounds")
    root.mkdir(exist_ok=True)
    with (root / "lock").open("a") as lock, ThreadPoolExecutor(4) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.practice and not (root / "state.npz").exists():
            parser.error("start with --practice N")
        if args.practice or args.test:
            step = practice(pool, args.practice, encoder)
        if args.test:
            adapt.evaluate(pool, name, step, results)
            if encoder.ablate:
                encoder.ablate(pool, step)
            with np.load(root / "state.npz") as data:
                baseline(pool, int(data["start"]), encoder)
        if args.test or not args.practice:
            report(encoder)


if __name__ == "__main__":
    main()
