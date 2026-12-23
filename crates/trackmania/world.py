"""Episodic System Two. Continue the intrinsic learner on A01, A02 and A03."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import motivation
import ppo
import rescue
import school
import together
import train

ROOT = train.ROOT / "world"
REPORT = motivation.REPORT.parent / "world"
MAPS = ("a01", "a02", "a03")
MODES = ("prior", "world", "local")
HORIZON = 80  # frames from request, including the planner and motor delays


def features(view, intention):
    return np.concatenate((view, intention, view * intention, np.ones_like(view[..., :1])), -1)


def ridge(x, y):
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y).astype(np.float32)


class World:
    """Rows hold a past view, issued intention, later view and discounted feedback."""

    def __init__(self, episodes):
        self.episodes = episodes[-1024:]
        x, action, future, reward = np.split(self.episodes, [32, 64, 96], axis=1)
        self.dynamics = ridge(features(x, action), future - x)
        # A constant value offset cancels when comparing candidate futures.
        self.value = ridge(np.column_stack((future, np.ones(len(x)))), reward)[:32, 0]

    def export(self):
        return dict(episodes=self.episodes[:, :64].tolist(),
                    dynamics=self.dynamics.tolist(), value=self.value.tolist())

    def predict(self, view, intention):
        return (view + features(view, intention) @ self.dynamics).clip(0, 1)

    def choose(self, views, thoughts):
        if not len(self.episodes):
            return thoughts, 1.
        x = views.reshape(-1, 32)
        keys = self.episodes[:, :32]
        # Repeated frames are common. Resolve ties in favour of the oldest example.
        distances = ((x**2).sum(1)[:, None] + (keys**2).sum(1) - 2 * (x @ keys.T))
        nearest = self.episodes[distances.argmin(1), 32:64].reshape(thoughts.shape)
        blend = .65 * thoughts + .35 * nearest
        use = (self.predict(views, blend) @ self.value >
               self.predict(views, thoughts) @ self.value + .0001)[..., None]
        return np.where(use, blend, thoughts), np.where(use, .65, 1.).astype(np.float32)

    def observe(self, planner, row):
        masks = np.asarray(row.get("planner_input", row["masks"]), np.uint8).reshape(
            -1, 800*(planner[0].shape[0] // 2400))
        _, (_, _, _, _, views, _, scale, sent) = together.plan(planner, masks, self)
        indices = np.arange(0, len(masks) - HORIZON, together.PERIOD)
        if not len(indices):
            return np.empty((0, 97), np.float32)
        before = views[:, indices]
        after = views[:, indices + HORIZON]
        action = sent[:, :len(indices)]
        estimate = self.predict(before, action)
        row["model_mse"] = float(np.mean((estimate - after)**2))
        row["repeat_mse"] = float(np.mean((before - after)**2))
        row["recall_rate"] = float(np.mean(scale < 1.))
        episode = ppo.episode(masks, row["splits"])
        episode.events.extend(row["bonuses"])
        # Exclude feedback before the proposed intention can affect the keyboard.
        reward = episode.returns(ppo.HORIZON)[indices + together.DELAY]
        y = np.broadcast_to(reward[None, :, None], (*before.shape[:2], 1))
        # Retain at most ten transitions per view and drive.
        keep = np.linspace(0, len(indices)-1, min(10, len(indices)), dtype=int)
        return np.concatenate((before, action, after, y), -1)[:, keep].reshape(-1, 97)


def curriculum(age):
    other = "a01"
    if age > 3:
        other = "a02" if age <= 6 or age % 2 == 0 else "a03"
    # Rotate which map gets the earlier intervention.
    pair = ["a01", other]
    if (age // 2) % 2:
        pair.reverse()
    return [track for track in pair for _ in range(2)]


def run(pool, name, maps, jobs):
    def one(item):
        track, job = item
        return rescue.simulate((track, "deep-" + name, [job]))[0]
    return list(pool.map(one, zip(maps, jobs, strict=True)))


def restore():
    path = ROOT / "state.npz"
    if path.exists():
        state, origin, model = motivation.restore(path)
        with np.load(path) as data:
            return state, origin, model, int(data["start"]), World(data["episodes"])
    source = motivation.ROOT / "state.npz"
    if not source.exists():
        raise FileNotFoundError("missing intrinsic practice state")
    state, origin, model = motivation.restore(source)
    return state, origin, model, state[0], World(np.empty((0, 97), np.float32))


def learn(state, origin, model, planner, number, jobs, rows):
    _, params, moments, critic, memory = state
    if any(a["start"] != b["start"] for a, b in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("unpaired practice")
    motivation.feedback(rows, model, number-origin, supervised=False)
    new = [planner.observe(params[12:-1], r) for r in rows]
    stats, deltas = motivation.learn(params, critic, moments, memory, jobs, rows,
                                     number, number-origin, planner)
    # Both PPO epochs see exactly the same memory as the rollout.
    return World(np.concatenate([planner.episodes, *new])), stats, deltas


def practice(pool, rounds):
    state, origin, model, start, world = restore()
    step, params, moments, critic, memory = state
    if step == start:
        together.export("prior", params[:-1], trust=params[-1].tolist())
    for number in range(step+1, step+rounds+1):
        together.export("world", params[:-1], trust=params[-1].tolist(), world=world.export())
        jobs = together.situations(number)
        maps = curriculum(number-start)
        rows = run(pool, "world", maps, jobs)
        world, stats, deltas = learn(state, origin, model, world, number, jobs, rows)
        for job in jobs:
            del job["exploration"]
        school.save(ROOT / f"round-{number}.json",
                    dict(jobs=jobs, maps=maps, results=rows, deltas=deltas, **stats))
        motivation.persist(ROOT / "state.npz", (number, params, moments, critic, memory),
                           origin, model, start=start, episodes=world.episodes)
        print(number, maps, [r["splits"] for r in rows], flush=True)
    together.export("world", params[:-1], trust=params[-1].tolist(), world=world.export())


def panel(pool, track, suffix, jobs):
    starts = None
    for mode in MODES:
        rows = run(pool, mode, [track]*len(jobs), jobs)
        actual = [r["start"] for r in rows]
        if starts is not None and starts != actual:
            raise ValueError("unmatched evaluation")
        starts = actual
        school.save(REPORT / f"{mode}-{suffix}.json", dict(jobs=jobs, results=rows))
        print(suffix, mode, motivation.crossings(rows), flush=True)


def probe(pool, step):
    panel(pool, "a03", "fresh", school.scenarios(495037, 12, True))
    school.save(REPORT / "probe.json", dict(step=step))


def evaluate(pool, step):
    (REPORT / "panel.json").unlink(missing_ok=True)
    jobs = school.mixed_jobs(school.scenarios(7, 4, True))
    for track in MAPS:
        panel(pool, track, track, jobs)
    probe(pool, step)
    school.save(REPORT / "panel.json", dict(step=step))


def report(step, start):
    logs = [json.loads((ROOT / f"round-{i}.json").read_text()) for i in range(start+1, step+1)]
    for track in MAPS:
        rows = [row for log in logs for name, row in zip(log["maps"], log["results"], strict=True)
                if name == track]
        if rows:
            stats = np.mean([[r["model_mse"], r["repeat_mse"], r["recall_rate"]]
                             for r in rows], axis=0)
            print(track, "practice", len(rows), motivation.crossings(rows),
                  "prediction MSE, persistence MSE, recall", stats)
    for marker in ("panel", "probe"):
        path = REPORT / f"{marker}.json"
        if not path.exists() or json.loads(path.read_text())["step"] != step:
            raise ValueError("refresh evaluation with --test")
    for suffix in (*MAPS, "fresh"):
        size = 3 if suffix == "fresh" else 5
        expected = (school.scenarios(495037, 12, True) if size == 3 else
                    school.mixed_jobs(school.scenarios(7, 4, True)))
        starts = None
        for mode in MODES:
            data = json.loads((REPORT / f"{mode}-{suffix}.json").read_text())
            rows = data["results"]
            actual = [r["start"] for r in rows]
            if data["jobs"] != expected or len(actual) != len(expected) or (starts and actual != starts):
                raise ValueError("unmatched evaluation")
            starts = actual
            finishes = [sum(bool(r["splits"][2]) for r in rows[i::size]) for i in range(size)]
            print(suffix, mode, motivation.crossings(rows), "finishes by condition", finishes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=int, default=0)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.practice < 0:
        parser.error("expected nonnegative rounds")
    ROOT.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as lock, ThreadPoolExecutor(5) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (ROOT / "state.npz").exists() and not args.practice:
            parser.error("start with --practice N")
        if args.practice or args.test:
            practice(pool, args.practice)
        state, _, _, start, _ = restore()
        step = state[0]
        if args.test:
            evaluate(pool, step)
        if args.test or not args.practice:
            report(step, start)


if __name__ == "__main__":
    main()
