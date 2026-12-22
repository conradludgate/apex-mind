"""Continuously distil successful opening-assisted drives into the solo CNN."""
import argparse
import fcntl
import json
import shutil

import numpy as np

import continuous
import openings
import train

ROOT = train.ROOT / "apprentice"


def winners(source):
    """Use practice only. Check that the candidates still match published plans."""
    plans = json.loads((source / "model.json").read_text())
    rows = []
    for line in (openings.OUTPUT / "refine.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["splits"][2] and row["track"] in continuous.maps():
            candidate = openings.MEMORY / f"{int(row['candidate'])}.json"
            if json.loads(candidate.read_text())[0] in plans:
                rows.append(row)
    if not rows:
        raise ValueError("no matching opening finishes")
    return rows


def fit(previous, folder, rng):
    checkpoint = json.loads((previous / "predictive.json").read_text())
    params = [np.array(w, np.float32).reshape(p.shape) for w, p in
              zip(checkpoint["weights"], train.initialize(rng), strict=True)]
    laps = [train.lap(path) for path in sorted(folder.glob("*.samples"))]
    # Draw laps uniformly so slow finishes don't dominate short ones.
    # Keep startup frames for image differences, supervise only after publication.
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for step in range(1, 33):
        images, keys = laps[rng.integers(len(laps))]
        idx = rng.integers(600 // continuous.PERIOD, len(keys), size=64)
        x, y = images[idx], keys[idx]
        batch = np.concatenate([x, x[..., ::-1]])
        targets = np.concatenate([y, y[:, [0, 1, 3, 2]]])
        grads = train.gradients(params, train.patches(batch), targets)
        train.adam(params, first, second, grads, step, .0002)
    if len(images) < 131:
        images = np.pad(images, ((131 - len(images), 0), (0, 0), (0, 0), (0, 0)), mode="edge")
    train.save(folder / "predictive.json", params, images, checkpoint["steering_gain"])


def step(root, track, seed, expected=None):
    previous = (root / "current").resolve(strict=True)
    state = json.loads((previous / "state.json").read_text())
    mode = "opening" if expected else "apprentice"
    splits, samples = continuous.collect(track, seed, None, mode)
    if expected and list(splits) != expected:
        raise ValueError("opening replay disagrees with practice splits")
    finish = splits[2]
    record = dict(track=track, seed=seed, splits=splits, mode=mode)
    with continuous.staging(root) as folder:
        for path in previous.iterdir():
            if path.name not in ("state.json", "predictive.json"):
                (folder / path.name).hardlink_to(path)
        if finish > 700:
            # Intentions that never reached the keyboard cannot earn credit.
            count = (finish - 100 + continuous.PERIOD - 1) // continuous.PERIOD
            path = folder / f"lap-{state['successes'] % 16}.samples"
            path.unlink(missing_ok=True)
            samples[:count].tofile(path)
            state["successes"] += 1
        if state["successes"]:
            fit(previous, folder, np.random.default_rng([62185, state["step"]]))
        else:
            shutil.copyfile(previous / "predictive.json", folder / "predictive.json")
        state["step"] += 1
        state["history"] = (state["history"] + [record])[-100:]
        if expected:
            state["pending"].pop(0)
            if not state["pending"]:
                del state["pending"]
            state["imported"] = state.get("imported", 0) + 1
        expired = state.get("previous")
        state["previous"] = previous.name
        continuous.publish(folder, state)
    continuous.retire(root, expired, previous, folder)
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=0, help="additional live paired attempts")
    parser.add_argument("--maps", nargs="+", choices=continuous.maps(), default=["a03", "a04"])
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("negative episode count")
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = ROOT / "current/state.json"
        if not state_path.exists() or "pending" in json.loads(state_path.read_text()):
            import_practice()
        state = json.loads(state_path.read_text())
        start = state["step"] - state.get("imported", 0)
        for i in range(start, start + args.episodes):
            rng = np.random.default_rng([71637, i])
            step(ROOT, args.maps[i % len(args.maps)], int(rng.integers(1, 2**63, dtype=np.uint64)))


def import_practice():
    with (train.ROOT / "rewarded/writer.lock").open("a") as source_lock:
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        source = (openings.MEMORY / "current").resolve(strict=True)
        if not (ROOT / "current").is_symlink():
            with continuous.staging(ROOT) as folder:
                for name in ("direct.json", "forecast.json", "predictive.json", "model.json"):
                    shutil.copyfile(source / name, folder / name)
                continuous.publish(folder, dict(parent=source.name, step=0, successes=0,
                                                history=[], pending=winners(source)))
        state = json.loads((ROOT / "current/state.json").read_text())
        if state["parent"] != source.name:
            raise ValueError("opening checkpoint changed")
        for row in state["pending"]:
            step(ROOT, row["track"], row["seed"], row["splits"])


if __name__ == "__main__":
    main()
