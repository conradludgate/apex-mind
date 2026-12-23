"""Learn the delayed planner and reactive CNN together from rewarded paired practice."""
import argparse
import fcntl
import json
import shutil

import numpy as np

import continuous
import distill
import feedback
import frequency
import prediction
import train
import transformer

ROOT = train.ROOT / "joint"
PERIOD = continuous.PERIOD
LAG = frequency.DELAY // PERIOD
BLOCK = frequency.BLOCK // PERIOD
RELEASE = 4240


def praise(track, splits, direction, best):
    events = list(continuous.milestones(track, splits))
    if direction:
        # Separate bests for forced and clean starts. Only reward the first
        # objective reached soon after the driver regains control.
        events = [feedback.Praise(e.at_ms, e.value, direction + "/" + e.goal, e.cost)
                  for e in events]
        for event in sorted(events, key=lambda e: e.at_ms):
            if RELEASE + 100 < event.at_ms <= RELEASE + 12100:
                events.append(feedback.Praise(event.at_ms, .3, "recovery"))
                break
    return feedback.score(events, best)


def credit(record, count):
    awards = record.get("awards")
    if awards is None:
        # Imported successes already end before the last in-flight intention.
        weights = np.ones(count, np.float32)
    else:
        weights = continuous.credit_for(awards, count)
    weights[:LAG] = 0
    if record.get("direction"):
        weights[4000 // PERIOD:RELEASE // PERIOD] = 0
    return weights


def message_gradient(signal, gradient):
    # The first four entries are tanh(plan_logits / 2). The visual
    # residual has its own prediction objective and is detached here.
    return .5 * (1 - signal[:, :4] ** 2) * gradient[:, :4]


def adapt(teacher, student, head, path, record, rng):
    images, keys = train.lap(path)
    weights = credit(record, len(images))
    if rng.random() < .5:
        images = images[..., ::-1]
        keys = keys[:, [0, 1, 3, 2]]
    signals = prediction.signals(teacher, head, images, PERIOD)
    # Sample credited intentions, then replay the exact causal memory block
    # for each launch. Repeated indices contribute multiple gradients.
    idx = rng.choice(len(images), 256, p=weights / weights.sum())
    vectors = signals[idx]
    vectors[rng.random(len(idx)) < .25] = 0
    grads, upstream = train.backward(student, train.patches(images[idx]), keys[idx], vectors=vectors)
    active = np.any(vectors != 0, axis=1)
    launch = idx[active] - LAG
    delta = message_gradient(vectors[active], upstream[active])
    scale = min(1., float(weights.max()))
    for param, grad in zip(student, grads, strict=True):
        param -= .001 * scale * grad
    accumulated = [np.zeros_like(p) for p in teacher]
    for block in np.unique(launch // BLOCK):
        start = block * BLOCK
        selected = launch // BLOCK == block
        local = launch[selected] - start
        times = (start + np.arange(local.max() + 1)) * PERIOD
        x = frequency.snapshots(images, times).reshape(1, len(times), 2400)
        logits, cache = transformer.forward(teacher, x, PERIOD / frequency.DELAY)
        error = np.zeros_like(logits)
        np.add.at(error[0, :, :4], local, delta[selected])
        for total, grad in zip(accumulated, transformer.backward(teacher, x, cache, error), strict=True):
            total += grad
    for param, grad in zip(teacher, accumulated, strict=True):
        param -= .0005 * scale * grad
    return images


def update(previous, folder, state, samples, record, rng):
    for path in previous.glob("*.samples"):
        (folder / path.name).hardlink_to(path)
    (folder / "model.json").hardlink_to(previous / "model.json")
    replay = state["replay"]
    if credit(record, len(samples)).any():
        kind = "finish" if record["splits"][2] else "section"
        count = state.get(kind, 0)
        name = f"{kind}-{count % 8}.samples"
        state[kind] = count + 1
        (folder / name).unlink(missing_ok=True)
        samples.tofile(folder / name)
        replay[name] = record.copy()
    else:
        name = rng.choice(sorted(replay)).item()
    teacher = prediction.load_teacher(previous / "direct.json")
    head = np.array(json.loads((previous / "forecast.json").read_text())["weights"],
                    np.float32).reshape(211, 150)
    raw = json.loads((previous / "predictive.json").read_text())["weights"]
    student = [np.array(w, np.float32).reshape(p.shape) for w, p in
               zip(raw, train.initialize(rng), strict=True)]
    record["forecast_rmse"] = continuous.update_head(teacher, head, samples)
    record["rehearsed"] = [name, rng.choice(sorted(replay)).item()]
    for key in record["rehearsed"]:
        images = adapt(teacher, student, head, folder / key, replay[key], rng)
    continuous.save(folder, teacher, student, head, images)


def step(root, tracks):
    previous = (root / "current").resolve(strict=True)
    state = json.loads((previous / "state.json").read_text())
    index = state["step"]
    rng = np.random.default_rng([35219, index])
    track = tracks[index % len(tracks)]
    direction = (None, "left", None, "right")[(index // len(tracks)) % 4]
    seed = int(rng.integers(1, 2**63, dtype=np.uint64))
    splits, samples = continuous.collect(track, seed, None, "joint", direction)
    awards = praise(track, splits, direction, state["best"])
    record = dict(step=index+1, track=track, seed=seed, direction=direction,
                  splits=splits, awards=awards)
    with continuous.staging(root) as folder:
        update(previous, folder, state, samples, record, rng)
        state["step"] += 1
        state["history"] = (state["history"] + [record])[-100:]
        expired = state.get("previous")
        state["previous"] = previous.name
        continuous.publish(folder, state)
    continuous.retire(root, expired, previous, folder)
    print(json.dumps(record), flush=True)


def bootstrap(root):
    with (distill.ROOT / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        source = (distill.ROOT / "current").resolve(strict=True)
        with continuous.staging(root) as folder:
            replay = {p.name: {} for p in source.glob("lap-*.samples")}
            if not replay or "pending" in json.loads((source / "state.json").read_text()):
                raise ValueError("complete distill.py before joint practice")
            for name in (*replay, "direct.json", "forecast.json", "predictive.json", "model.json"):
                shutil.copyfile(source / name, folder / name)
            continuous.publish(folder, dict(parent=source.name, step=0, best={}, history=[], replay=replay))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    count = parser.add_mutually_exclusive_group(required=True)
    count.add_argument("--episodes", type=int)
    count.add_argument("--forever", action="store_true")
    parser.add_argument("--maps", nargs="+", choices=continuous.maps(), default=["a03", "a04", "a12"])
    args = parser.parse_args()
    if args.episodes is not None and args.episodes < 1:
        parser.error("expected positive episode count")
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (ROOT / "current").is_symlink():
            bootstrap(ROOT)
        completed = 0
        while args.forever or completed < args.episodes:
            step(ROOT, args.maps)
            completed += 1


if __name__ == "__main__":
    main()
