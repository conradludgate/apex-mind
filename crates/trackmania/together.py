"""A01 joint learning from three demonstrations followed by autonomous practice."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import capacity
import deep
import ppo
import school
import train
import transformer
import value

ROOT = train.ROOT / "together"
REPORT = school.REPORT.parent / "together"
PERIOD = 5
DELAY = 30
GHOSTS = (0, 1, 3)


def initial():
    cnn = train.initialize(np.random.default_rng(837))
    identity = np.zeros((3, 8), np.float32)
    identity[1] = 1
    return capacity.initialize(cnn, False, True) + [identity, identity.copy()] + transformer.initialize(191)


def plan(params, masks, world=None):
    # Both views have independent causal attention histories.
    planes = params[0].shape[0] // 2400
    now = masks.reshape(-1, planes, 20, 40).astype(np.float32) / 64
    pair = np.stack((now, now[..., ::-1]), axis=0)
    summary = pair[:, :, 0] if planes == 1 else np.floor(pair.mean(2)*64 + .5) / 64
    pooled = summary.reshape(2, len(now), 4, 5, 8, 5).mean((3, 5)).reshape(2, len(now), 32)
    requests = np.arange(0, len(now), PERIOD)
    indices = np.maximum(0, requests[:, None] - [0, 5, 10])
    screens = pair[:, indices].reshape(2, len(requests), 2400*planes)
    raw, cache = transformer.forward(params, screens, age_scale=1/6)
    thought = np.tanh(raw[..., :32])
    forecast = 1 / (1 + np.exp(-raw[..., 32:]))
    signals = np.zeros((2, len(now), 256), np.float32)
    ids = np.arange(max(0, len(now) - DELAY)) // PERIOD
    sent, scale = (thought, 1.) if world is None else world.choose(pooled[:, requests], thought)
    signals[:, DELAY:, :32] = sent[:, ids]
    signals[:, DELAY:, 32:64] = pooled[:, DELAY:] - forecast[:, ids]
    saved = (screens, cache, thought, forecast, pooled, ids, scale, sent)
    return signals.transpose(1, 0, 2).reshape(-1, 256), saved


def plan_grad(params, saved, error, prediction_weight, *, input_grad=False):
    screens, cache, thought, forecast, pooled, ids, scale, _ = saved
    incoming = error.reshape(-1, 2, 256).transpose(1, 0, 2)[:, DELAY:, :64]
    grad = np.zeros_like(cache[1])
    for view in range(2):
        np.add.at(grad[view], ids, incoming[view])
    grad[..., :32] *= scale * (1 - thought**2)
    # The motor policy receives actual minus predicted, hence the minus sign.
    grad[..., 32:] *= -forecast * (1 - forecast)
    targets = pooled[:, DELAY::PERIOD]
    if targets.size:
        # Binary cross entropy on fractional road occupancy.
        grad[:, :targets.shape[1], 32:] += prediction_weight * (
            forecast[:, :targets.shape[1]] - targets) / targets.size
    if not input_grad:
        return transformer.backward(params, screens, cache, grad)
    # Future features are detached targets. Differentiate through input history
    # and the observed side of the live innovation, including mirrored views.
    grads, ds = transformer.backward(params, screens, cache, grad, input_grad=True)
    n = pooled.shape[1]
    planes = screens.shape[-1] // 2400
    frames = np.zeros((2, n, planes, 20, 40), np.float32)
    indices = np.maximum(0, np.arange(0, n, PERIOD)[:, None] - [0, 5, 10])
    for view in range(2):
        np.add.at(frames[view], indices, ds[view].reshape(len(indices), 3, planes, 20, 40))
    residual = incoming[..., 32:].reshape(2, len(ids), 1, 4, 1, 8, 1)
    frames[:, DELAY:].reshape(2, len(ids), planes, 4, 5, 8, 5)[:] += residual / (25*planes)
    gradient = frames[0] + frames[1, ..., ::-1]
    return grads, gradient[:, 0] if planes == 1 else gradient


def sequence(params, masks, error=None, prediction_weight=0.):
    signals, saved = plan(params[12:], masks)
    result = deep.sequence(params[:12], masks, error, signals=signals)
    if error is None:
        return result
    motor, incoming = result
    return motor + plan_grad(params[12:], saved, incoming, prediction_weight)


def zeros(params):
    return [[np.zeros_like(p) for p in params] for _ in range(2)]


def bootstrap():
    params = initial()
    moments = zeros(params)
    laps = []
    for i in GHOSTS:
        samples = np.fromfile(train.ROOT / f"ghost-{i}.samples", np.uint8).reshape(-1, 801)
        keys = ((samples[:, :1] & [1, 2, 4, 8]) != 0).astype(np.float32)
        laps.append((samples[:, 1:], keys))
    rng = np.random.default_rng(831)
    for step in range(1, 91):
        masks, keys = laps[int(rng.integers(len(laps)))]

        def imitation(logits):
            return (1 / (1 + np.exp(-logits)) - keys) / len(keys)

        grads = sequence(params, masks, imitation, 1.)
        train.adam(params, *moments, grads, step, .001)
        if step % 15 == 0:
            logits = sequence(params, masks)
            print("imitation", step, (np.logaddexp(0, logits) - keys * logits).mean(), flush=True)
    return params


def export(name, params, *, trust=None, world=None, vision=None, learned_percent=None, shared=None, spatial=None):
    # Synthetic fixtures check both networks independently in the Rust loader.
    rng = np.random.default_rng(442)
    planes = params[12].shape[0] // 2400
    check = rng.integers(0, 65, (5, 2400*planes), dtype=np.uint8)
    logits = transformer.forward(params[12:], check[None].astype(np.float32)/64, 1/6)[0]
    thought = dict(weights=[p.ravel().tolist() for p in params[12:]],
                   check=check.ravel().tolist(), logits=logits.ravel().tolist())
    deep.export(name, params[:12], source=dict(thought=thought, trust=trust, world=world, steering_gain=1.5,
                                              vision=vision, learned_percent=learned_percent, shared=shared, spatial=spatial,
                                              check=check[0, :1600*planes].tolist()))


def evaluate(pool, name, report=REPORT):
    jobs = school.mixed_jobs(school.scenarios(7, 20, True))
    rows = deep.run(pool, name, jobs)
    school.save(report / f"{name}.json", dict(jobs=jobs, results=rows))
    print(name, school.profile(rows), flush=True)


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez(out, **arrays)
    tmp.replace(path)


def persist(path, step, params, moments, critic, memory, **extra):
    arrays = dict(step=step, rng=json.dumps(critic.rng.bit_generator.state),
                  memory_count=len(memory))
    for key, group in (("actor", params), ("first", moments[0]), ("second", moments[1]),
                       ("critic", critic.params)):
        for i, array in enumerate(group):
            arrays[f"{key}_{i}"] = array
    for i, (masks, logits) in enumerate(memory):
        arrays[f"masks_{i}"] = masks
        arrays[f"logits_{i}"] = logits
    save_arrays(path, **arrays, **extra)


def resume(path, seed=None):
    critic = value.Value(400, 812)
    memory = deque(maxlen=12)
    if seed is not None and not path.exists():
        return 0, [p.copy() for p in seed], zeros(seed), critic, memory
    with np.load(path) as state:
        step = int(state["step"])
        critic.rng.bit_generator.state = json.loads(str(state["rng"]))
        critic.params = [state[f"critic_{i}"] for i in range(len(critic.params))]
        count = sum(k.startswith("actor_") for k in state.files)
        params, first, second = [[state[f"{key}_{i}"] for i in range(count)]
                                 for key in ("actor", "first", "second")]
        for i in range(int(state["memory_count"])):
            memory.append((state[f"masks_{i}"], state[f"logits_{i}"]))
    return step, params, [first, second], critic, memory


def situations(step):
    # Two starts per round, each clean and disturbed. Alternate pulse timing.
    starts = school.scenarios(972300 + step, 2)
    jobs = []
    rng = np.random.default_rng([623, step])
    for i in range(2):
        direction = 1 + ((i + step) % 2)
        pulse = starts[3*i + direction].copy()
        pulse["onset"] += 10000 * i
        for job in (starts[3*i], pulse):
            noise = rng.normal(0, deep.SIGMA, (job["limit"] // 20, 4))
            jobs.append(dict(job, exploration=noise.round(5).tolist()))
    return jobs


def practice(pool, seed, rounds):
    path = ROOT / "state.npz"
    step, params, moments, critic, memory = resume(path, seed)
    export("together", params)
    for number in range(step + 1, step + rounds + 1):
        jobs = situations(number)
        rows = deep.run(pool, "together", jobs)
        if any(a["start"] != b["start"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
            raise ValueError("unpaired practice")
        before = [p.copy() for p in params]

        def actor(weights, masks, error=None):
            return sequence(weights, masks, error, prediction_weight=.05 / len(jobs))

        stats = ppo.update(params, critic, moments, memory, jobs, rows, number,
                           actor=actor, paired=False)
        deltas = [float(np.linalg.norm(p-q)) for p, q in zip(params, before, strict=True)]
        for job in jobs:
            del job["exploration"]
        school.save(ROOT / f"round-{number}.json",
                    dict(jobs=jobs, results=rows, deltas=deltas, **stats))
        persist(path, number, params, moments, critic, memory)
        export("together", params)
        print("practice", number, [row["splits"] for row in rows], flush=True)
    return step + rounds


def reference(pool):
    # Fixed inputs from the initial driver's own first test start. Scoring only.
    data = json.loads((REPORT / "seed.json").read_text())
    jobs = [dict(job, exploration=[[0.] * 4] * (job["limit"] // 20)) for job in data["jobs"][:5]]
    rows = deep.run(pool, "seed", jobs)
    arrays = {}
    for i, row in enumerate(rows):
        if any(row[k] != data["results"][i][k] for k in ("start", "splits", "changes")):
            raise ValueError("initial driver replay mismatch")
        arrays[f"lap_{i}"] = np.array(row["masks"], np.uint8).reshape(-1, 800)
    save_arrays(REPORT / "frames.npz", **arrays)


def forecast_mse(params, masks):
    _, (_, _, _, forecast, pooled, _, _, _) = plan(params[12:], masks)
    targets = pooled[0, DELAY::PERIOD]
    persistence = pooled[0, :-DELAY:PERIOD]
    return np.mean((forecast[0, :len(targets)] - targets)**2), np.mean((persistence - targets)**2)


def report(seed, params, step):
    jobs = school.mixed_jobs(school.scenarios(7, 20, True))
    starts = None
    for name in ("seed", "together", "muted"):
        data = json.loads((REPORT / f"{name}.json").read_text())
        if data["jobs"] != jobs or len(data["results"]) != len(jobs):
            raise ValueError("unmatched test panel")
        rows = data["results"]
        actual = [row["start"] for row in rows]
        if starts is not None and actual != starts:
            raise ValueError("unmatched starts")
        starts = actual
        counts = (np.array([row["splits"] for row in rows]) > 0).sum(axis=0)
        print(name, "crossings", counts, "clean / early L,R / late L,R", school.profile(rows))
    with np.load(REPORT / "frames.npz") as samples:
        for name, weights in (("seed", seed), ("practised", params)):
            scores = [forecast_mse(weights, samples[k]) for k in samples.files]
            print(name, "forecast MSE / persistence MSE", np.mean(scores, axis=0))
    rounds = [json.loads((ROOT / f"round-{i}.json").read_text()) for i in range(1, step+1)]
    changes = np.array([r["deltas"] for r in rounds])
    print("practice crossings", (np.array([x["splits"] for r in rounds
                                            for x in r["results"]]) > 0).sum(axis=0))
    print("rounds with motor and planner updates", (changes[:, :12].sum(1) > 0).sum(),
          (changes[:, 12:].sum(1) > 0).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=int, default=0, help="additional four-drive rounds")
    parser.add_argument("--test", action="store_true", help="evaluate and mute the planner")
    args = parser.parse_args()
    if args.practice < 0:
        parser.error("expected nonnegative rounds")
    ROOT.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as lock, ThreadPoolExecutor(5) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "seed.npz"
        if not path.exists():
            if not args.practice:
                parser.error("start with --practice")
            save_arrays(path, **{f"arr_{i}": p for i, p in enumerate(bootstrap())})
        with np.load(path) as data:
            seed = [data[key] for key in data.files]
        if args.practice:
            practice(pool, seed, args.practice)
        if args.practice and not args.test:
            return
        step, params, *_ = resume(ROOT / "state.npz", seed)
        if not step:
            parser.error("no completed practice round")
        if args.test:
            export("seed", seed)
            export("together", params)
            for name in ("seed", "together", "muted"):
                evaluate(pool, name)
            reference(pool)
            school.save(REPORT / "panel.json", dict(step=step))
        marker = REPORT / "panel.json"
        if not marker.exists() or json.loads(marker.read_text())["step"] != step:
            parser.error("practice has changed, run --test")
        report(seed, params, step)


if __name__ == "__main__":
    main()
