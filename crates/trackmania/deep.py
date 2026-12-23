"""On-policy Gaussian logit REINFORCE for the A01 recurrent CNN."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import capacity
import experience
import experience_a01
import rescue
import scheduler
import school
import train

ROOT = train.ROOT / "deep"
REPORT = school.REPORT.parent / "deep"
SIGMA = .35
STEPS = 12


def initial():
    source = json.loads((train.ROOT / "tmx.json").read_text())
    base = [np.array(w, np.float32).reshape(shape) for w, shape in zip(
        source["weights"], [(32, 8), (8,), (1624, 32), (32,), (32, 4), (4,)], strict=True)]
    kernel = np.zeros((3, 8), np.float32)
    kernel[1] = 1
    return capacity.initialize(base, False, True) + [kernel, kernel.copy()]


def neighbours(x, axis):
    left = [slice(None)] * x.ndim
    right = left.copy()
    left[axis], right[axis] = slice(None, -1), slice(1, None)
    return tuple(left), tuple(right)


def depth(x, kernel, axis):
    left, right = neighbours(x, axis)
    y = x * kernel[1]
    y[right] += x[left] * kernel[0]
    y[left] += x[right] * kernel[2]
    return np.maximum(y, 0)


def visual(params, images, signals=None):
    conv, b, dense, c, out, d = params[:6]
    x = train.patches(images)
    first = np.maximum(x @ conv + b, 0).reshape(-1, 9, 19, 8)
    second = depth(first, params[10], 2)
    third = depth(second, params[11], 1)
    pre = third.reshape(len(images), -1) @ dense[:-256] + c
    if signals is not None:
        pre += signals @ dense[-256:]
    h = np.maximum(pre, 0)
    return h @ out + d, (x, first, second, third, h)


def export(name, params, *, source=None):
    if source is None:
        source = json.loads((train.ROOT / "tmx.json").read_text())
    prev, now = np.array(source["check"], np.float32).reshape(2, -1, 20, 40) / 64
    logits, _ = visual(params, np.concatenate([now, now - prev])[None])
    check = np.random.default_rng(4).normal(size=(16, 1, 32)).astype(np.float32)
    prediction, _ = capacity.gru(params[6:10], check)
    source.update(weights=[p.ravel().tolist() for p in params[:6]], logits=logits[0].tolist(),
                  depth=[p.ravel().tolist() for p in params[10:]],
                  gru=dict(weights=[p.ravel().tolist() for p in params[6:10]],
                           check=check.ravel().tolist(), expected=prediction.ravel().tolist()))
    path = train.ROOT / f"deep-{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(source, allow_nan=False))
    tmp.replace(path)


def run(pool, name, jobs):
    def one(job):
        return rescue.simulate(("a01", f"deep-{name}", [job]))[0]
    return list(pool.map(one, jobs))


def discover(pool):
    jobs = [dict(j, record_views=True) for j in school.mixed_jobs(school.scenarios(612784, 8))
            if j["direction"]]
    rows = run(pool, "base", jobs)
    with np.load(experience_a01.ROOT / "observer.npz") as data:
        observer = [data[k] for k in data.files]
    records = []
    for job, row in zip(jobs, rows, strict=True):
        records.append(experience.features(observer, *experience_a01.signals(row),
                                           experience_a01.window_start(job)))
        del row["commands"], row["views"], job["record_views"]
    names = ["visual", "actions", "errors", "value"]
    labels = scheduler.cluster_features(experience.combine(records, names), 4)
    data = dict(jobs=jobs, results=rows, labels=labels.tolist())
    school.save(ROOT / "discovery.json", data)
    return data


def evaluate(pool, name):
    jobs = school.mixed_jobs(school.scenarios(6, 20, True))
    rows = run(pool, name, jobs)
    school.save(REPORT / f"{name}.json", dict(jobs=jobs, results=rows))
    print(name, school.profile(rows), flush=True)


def depth_backward(x, y, kernel, axis, gradient):
    left, right = neighbours(x, axis)
    g = gradient * (y > 0)
    dx = g * kernel[1]
    dx[left] += g[right] * kernel[0]
    dx[right] += g[left] * kernel[2]
    products = (x[left] * g[right], x * g, x[right] * g[left])
    return dx, np.stack([v.sum(axis=(0, 1, 2)) for v in products])


def sequence(params, masks, error=None, *, signals=None, input_grad=False):
    """Reproduce the Rust mirror ensemble and differentiate its mean logits."""
    channels = params[0].shape[0] // 32
    now = masks.astype(np.float32).reshape(-1, channels, 20, 40) / 64
    previous = now[np.maximum(0, np.arange(len(now)) - 5)]
    images = np.concatenate((now, now - previous), axis=1)
    paired = np.stack((images, images[..., ::-1]), axis=1).reshape(-1, 2*channels, 20, 40)
    logits, (x, first, second, third, h) = visual(params, paired, signals)
    hidden = h.reshape(len(now), 2, 32)
    offsets, cache = capacity.gru(params[6:10], hidden)
    swap = [0, 1, 3, 2]
    if error is None or callable(error):
        output = logits.reshape(len(now), 2, 4) + offsets
        merged = .5 * (output[:, 0] + output[:, 1][:, swap])
        if error is None:
            return merged
        error = error(merged)
    dy = .5 * np.stack((error, error[:, swap]), axis=1)
    extra, recurrent = capacity.gru_backward(params[6:10], hidden, cache, dy)
    dy = dy.reshape(-1, 4)
    dh = (dy @ params[4].T + extra.reshape(h.shape)) * (h > 0)
    dense = np.zeros_like(params[2])
    dense[:-256] = third.reshape(len(h), -1).T @ dh
    dt = (dh @ params[2][:-256].T).reshape(third.shape)
    ds, vertical = depth_backward(second, third, params[11], 1, dt)
    df, horizontal = depth_backward(first, second, params[10], 2, ds)
    dc = (df * (first > 0)).reshape(-1, 8)
    gradients = [x.reshape(-1, 32*channels).T @ dc, dc.sum(0), dense, dh.sum(0),
                 h.T @ dy, dy.sum(0), *recurrent, horizontal, vertical]
    if signals is None:
        return gradients
    dense[-256:] = signals.T @ dh
    incoming = dh @ params[2][-256:].T
    if input_grad:
        patches = (dc @ params[0].T).reshape(len(now), 2, 9, 19, 2*channels, 4, 4)
        # Sum overlapping receptive fields and undo the mirror ensemble.
        patches = patches[:, 0] + patches[:, 1, :, ::-1, :, :, ::-1]
        frames = np.zeros_like(images)
        for i in range(4):
            for j in range(4):
                frames[:, :, i:i+18:2, j:j+38:2] += patches[..., i, j].transpose(0, 3, 1, 2)
        gradient = frames[:, :channels] + frames[:, channels:]
        gradient[:-5] -= frames[5:, channels:]
        gradient[0] -= frames[:5, channels:].sum(0)
        return gradients, incoming, gradient[:, 0] if channels == 1 else gradient
    return gradients, incoming


def returns(splits, size):
    # Intentions made in the final 100 ms before a crossing cannot cause it.
    delay = np.arange(size) * 20 + 100
    result = np.zeros(size, np.float32)
    for ms, reward in zip(splits, (.2, .2, 1.), strict=True):
        if ms:
            before = delay < ms
            result[before] += reward * np.exp((delay[before] - ms) / 6000)
    return result


def reinforce(params, jobs, rows):
    n = len(rows)
    if n < 2 or any(row["start"] != rows[0]["start"] for row in rows):
        raise ValueError("expected repeated rollouts from a shared start")
    size = len(jobs[0]["exploration"])
    rewards = np.stack([returns(row["splits"], size) for row in rows])
    # Leave each rollout out of its own baseline. Independent noise streams.
    advantages = (n * rewards - rewards.sum(0)) / (n - 1)
    grads = [np.zeros_like(p) for p in params]
    for job, row, advantage in zip(jobs, rows, advantages, strict=True):
        masks = np.asarray(row.pop("masks"), np.uint8).reshape(-1, 800)
        if len(masks) > size or not len(masks):
            raise ValueError("unexpected rollout length")
        if not advantage.any():
            continue
        noise = np.asarray(job["exploration"], np.float32)
        # Negative score-function gradient for additive Gaussian logit noise.
        error = -advantage[:, None] * noise / (n * SIGMA**2)
        for total, grad in zip(grads, sequence(params, masks, error[:len(masks)]), strict=True):
            total += grad
    return grads


def learn(pool, name, data):
    params = initial()
    first, second = ([np.zeros_like(p) for p in params] for _ in range(2))
    agent = scheduler.Scheduler(data["labels"], [bool(r["splits"][2]) for r in data["results"]], 435)
    rng = np.random.default_rng(2307)
    history = []
    export(name, params)
    for step in range(1, STEPS + 1):
        index = agent.select(uniform=name == "random")
        job = data["jobs"][index]
        # Probe on a different start with the same pulse, before and after.
        probe = dict(job, seed=int(rng.integers(1, 2**63)))
        jobs = [dict(job, exploration=rng.normal(0, SIGMA, (job["limit"] // 20, 4))
                     .round(5).tolist()) for _ in range(4)]
        before, *rows = run(pool, name, [probe, *jobs])
        grads = reinforce(params, jobs, rows)
        norm = float(np.sqrt(sum(np.sum(g*g) for g in grads)))
        if norm:
            train.adam(params, first, second, [g / norm for g in grads], step, .0001)
            export(name, params)
        after = run(pool, name, [probe])[0]
        if before["start"] != after["start"]:
            raise ValueError("probe start changed")
        gain = school.score([after]) - school.score([before])
        if name == "bandit":
            agent.update(gain)
        history.append(dict(index=index, arm=data["labels"][index], probe=probe, gain=gain,
                            before=before, after=after, results=rows, norm=norm))
        school.save(ROOT / f"{name}.json", history)
        print(name, step, index, [r["splits"][2] for r in rows], norm, gain, flush=True)


def eligible(rows):
    """Disturbances that changed an intention on a cleanly finishable start."""
    return {i for i, row in enumerate(rows)
            if i % 5 and row["changes"] and rows[i - i % 5]["splits"][2]}


def handoff(pool, names=("random", "bandit")):
    base = json.loads((REPORT / "base.json").read_text())
    indices = sorted(eligible(base["results"]))
    jobs = []
    for i in indices:
        job = dict(base["jobs"][i], shared_approach=True)
        jobs.extend((dict(job, direction=0), job))
    for name in names:
        results = run(pool, name, jobs)
        for i, clean, forced in zip(indices, results[::2], results[1::2], strict=True):
            reference = base["results"][i]
            if (clean["start"] != reference["start"] or forced["start"] != reference["start"]
                    or forced["changes"] != reference["changes"]):
                raise ValueError("shared approach mismatch")
        school.save(REPORT / f"handoff-{name}.json", dict(indices=indices, results=results))


def report():
    cases = school.mixed_jobs(school.scenarios(6, 20, True))
    rows = {}
    for name in ("base", "random", "bandit"):
        sample = json.loads((REPORT / f"{name}.json").read_text())
        if sample["jobs"] != cases or len(sample["results"]) != len(cases):
            raise ValueError("evaluation panel mismatch")
        rows[name] = sample["results"]
        if any(a["start"] != b["start"] for a, b in zip(rows[name], rows["base"], strict=True)):
            raise ValueError("unpaired starting conditions")
        valid = eligible(rows[name])
        recovered = sum(bool(rows[name][i]["splits"][2]) for i in valid)
        print(name, "finishes (clean, early L/R, late L/R)", school.profile(rows[name]),
              "paired recoveries", recovered, "/", len(valid))
        if name != "base":
            log = json.loads((ROOT / f"{name}.json").read_text())
            print("arm draws", np.bincount([h["arm"] for h in log], minlength=4),
                  "nonzero updates", sum(h["norm"] > 0 for h in log))
    common = eligible(rows["random"]) & eligible(rows["bandit"])
    print("shared eligible disturbances under independent driving", len(common))
    for name in ("random", "bandit"):
        sample = json.loads((REPORT / f"handoff-{name}.json").read_text())
        if sample["indices"] != sorted(eligible(rows["base"])):
            raise ValueError("handoff panel mismatch")
        clean = np.array([bool(r["splits"][2]) for r in sample["results"][::2]])
        forced = np.array([bool(r["splits"][2]) for r in sample["results"][1::2]])
        print(name, "handoff", len(clean), "clean", clean.sum(), "disturbed", forced.sum(),
              "finished both", (clean & forced).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="train both policies again from A01 TMX")
    args = parser.parse_args()
    if args.run:
        ROOT.mkdir(exist_ok=True)
        REPORT.mkdir(parents=True, exist_ok=True)
        with (ROOT / "lock").open("a") as lock, ThreadPoolExecutor(5) as pool:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            export("base", initial())
            data = discover(pool)
            for name in ("bandit", "random"):
                learn(pool, name, data)
            for name in ("base", "bandit", "random"):
                evaluate(pool, name)
            handoff(pool)
    report()


if __name__ == "__main__":
    main()
