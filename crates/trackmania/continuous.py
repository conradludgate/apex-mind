"""Continual 50 Hz practice. Publish both controllers together after each attempt."""
import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

import direct
import frequency
import internalise
import practice
import prediction
import train

ROOT = train.ROOT / "continuous"
PERIOD = 20
SEED = 91831


def maps():
    manifest = Path(__file__).with_name("smoke") / "campaign.txt"
    return [line.split()[0] for line in manifest.read_text().splitlines()
            if line.split()[3] == "train"]


def publish(folder, state):
    # Readers resolve this link once before opening any of the three models.
    (folder / "state.json").write_text(json.dumps(state, allow_nan=False))
    link = folder.parent / "pending"
    link.unlink(missing_ok=True)
    link.symlink_to(folder.name)
    link.replace(folder.parent / "current")


@contextmanager
def staging(root):
    folder = Path(tempfile.mkdtemp(dir=root, prefix="snapshot-"))
    try:
        yield folder
    finally:
        # A cancelled or failed update must leave the published model intact.
        if (root / "current").resolve() != folder.resolve():
            if (root / "pending").resolve() == folder.resolve():
                (root / "pending").unlink()
            shutil.rmtree(folder)


def bootstrap(root, base, successes):
    if (root / "current").is_symlink():
        return
    with staging(root) as folder:
        for name in ("direct.json", "forecast.json", "predictive.json"):
            shutil.copyfile(base / name, folder / name)
        for i, path in enumerate(successes):
            shutil.copyfile(path, folder / f"original-{i}.samples")
        publish(folder, dict(step=0, successes=0, history=[]))


def collect(track, seed, gain):
    mode = str(gain) if gain is not None else "paired"
    result = subprocess.run([practice.BINARY, "--experience", track, str(seed), mode],
                            stdout=subprocess.PIPE, check=True)
    splits = struct.unpack_from("<III", result.stdout)
    samples = np.frombuffer(result.stdout, np.uint8, offset=12).reshape(-1, 801)
    if len(samples) != ((splits[2] or 60000) + 19) // 20:
        raise ValueError("incomplete practice recording")
    return splits, samples


def accepted(samples, finish, teacher):
    if not teacher or not finish:
        return None
    # Ignore startup and keys still waiting in the motor queue at the finish.
    return samples[600 // PERIOD:(finish - 100 + PERIOD - 1) // PERIOD]


def update_head(params, head, samples):
    # A normalized gradient step on this lap's observed future road masks.
    masks = samples[:, 1:].reshape(-1, 1, 20, 40).astype(np.float32) / 64
    x, _ = prediction.features(params, masks, PERIOD)
    t = np.arange(len(masks) - 60)
    x = x[:len(t)]
    y = prediction.pool(masks[t[:, None] + prediction.HORIZONS, 0]).reshape(len(t), 150)
    error = x @ head - y
    head -= .5 * (x.T @ error) / max(1., np.square(x).sum())
    return float(np.sqrt(np.mean(error**2)))


def rehearse(student, teacher, head, path, rng):
    images, keys = train.lap(path)
    if rng.random() < .5:
        images = images[..., ::-1]
        keys = keys[:, [0, 1, 3, 2]]
    vectors = prediction.signals(teacher, head, images, PERIOD)
    for _ in range(4):
        batch = rng.integers(len(keys), size=128)
        goals = vectors[batch]
        goals[rng.random(len(batch)) < .4, 4:] = 0
        grads, _ = train.backward(student, train.patches(images[batch]), keys[batch], vectors=goals)
        for p, grad in zip(student, grads, strict=True):
            p -= .001 * grad
    return images


def save(folder, teacher, student, head, images):
    check = frequency.snapshots(images, np.arange(5) * PERIOD).reshape(5, 2400)
    data = dict(weights=[w.ravel().tolist() for w in teacher],
                check=(check.ravel()*64).astype(int).tolist(),
                logits=frequency.forward(teacher, check, PERIOD).ravel().tolist())
    (folder / "direct.json").write_text(json.dumps(data, allow_nan=False))
    train.save(folder / "predictive.json", student, images, 1.5)
    signals = prediction.signals(teacher, head, images[:61], PERIOD)
    forecast = dict(weights=head.ravel().tolist(),
                    frames=(images[:61, 0] * 64).astype(int).ravel().tolist(),
                    signals=signals[:, :54].ravel().tolist())
    (folder / "forecast.json").write_text(json.dumps(forecast, allow_nan=False))


def step(root, tracks):
    previous = (root / "current").resolve(strict=True)
    state = json.loads((previous / "state.json").read_text())
    index = state["step"]
    rng = np.random.default_rng([SEED, index])
    track = tracks[(index // 2) % len(tracks)]
    seed = int(rng.integers(1, 2**63, dtype=np.uint64))
    gain = float(rng.uniform(.6, 2.4)) if index % 2 == 0 else None
    splits, samples = collect(track, seed, gain)
    lap = accepted(samples, splits[2], gain is not None)
    with staging(root) as folder:
        error, replay = learn(folder, previous, state, lap, samples, rng)
        record = dict(step=index+1, track=track, seed=seed, gain=gain, splits=splits,
                      forecast_rmse=error, replay=replay, successes=state["successes"])
        state["step"] += 1
        state["history"] = (state["history"] + [record])[-100:]
        expired = state.get("previous")
        state["previous"] = previous.name
        publish(folder, state)
    print(json.dumps(record), flush=True)
    # Only retire the checkpoint explicitly superseded by this writer.
    if expired and expired.startswith("snapshot-") and Path(expired).name == expired:
        old = root / expired
        if old not in (previous, folder) and old.is_dir():
            shutil.rmtree(old)


def learn(folder, previous, state, lap, samples, rng):
    for old in previous.glob("*.samples"):
        (folder / old.name).hardlink_to(old)
    teacher = prediction.load_teacher(previous / "direct.json")
    weights = json.loads((previous / "forecast.json").read_text())["weights"]
    head = np.array(weights, np.float32).reshape(211, 150)
    weights = json.loads((previous / "predictive.json").read_text())["weights"]
    student = [np.array(w, np.float32).reshape(p.shape) for w, p in
               zip(weights, train.initialize(np.random.default_rng(42)), strict=True)]
    if lap is not None:
        path = folder / f"teacher-{state['successes'] % 4}.samples"
        path.unlink(missing_ok=True)
        lap.tofile(path)
        state["successes"] += 1
        # Keep the full time origin for the teacher's overlapping 600 ms targets.
        raw = folder / "full.bin"
        samples[:-5].tofile(raw)
        direct.fit(list(frequency.blocks([raw], PERIOD)), teacher,
                   epochs=1, rate=.00001, age_scale=PERIOD / 600)
        raw.unlink()
    else:
        pool = sorted(folder.glob("*.samples"))
        path = pool[rng.integers(len(pool))]
    error = update_head(teacher, head, samples)
    images = rehearse(student, teacher, head, path, rng)
    save(folder, teacher, student, head, images)
    return error, path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    count = parser.add_mutually_exclusive_group(required=True)
    count.add_argument("--episodes", type=int)
    count.add_argument("--forever", action="store_true")
    parser.add_argument("--maps", nargs="+", choices=maps(), default=maps())
    args = parser.parse_args()
    if args.episodes is not None and args.episodes <= 0:
        parser.error("expected a positive episode count")
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (ROOT / "current").is_symlink():
            paths = internalise.successes(train.ROOT / "internalise/48155",
                                         train.ROOT.parent / "evaluation/intuition/practice")
            bootstrap(ROOT, train.ROOT / "frequency-50", paths)
        completed = 0
        while args.forever or completed < args.episodes:
            step(ROOT, args.maps)
            completed += 1


if __name__ == "__main__":
    main()
