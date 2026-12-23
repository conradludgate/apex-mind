"""Measure A01 learning after encouragement ends and transfer to A02."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

import motivation
import school
import shared
import spatial
import together
import world

ROOT = shared.ROOT.parent / "growth"


def evaluate(pool, label, name="growth"):
    jobs = school.scenarios(932106, 4, True)
    for track in ("a01", "a02"):
        rows = world.run(pool, name, [track]*len(jobs), jobs)
        school.save(ROOT / f"{label}-{track}.json", dict(jobs=jobs, results=rows))
        print(label, track, motivation.crossings(rows), [len(r.get("gates", [])) for r in rows],
              flush=True)


def sequence(rgb):
    """Fixed recurrent reservoir with short and long visual traces."""
    x = rgb[::10].reshape(-1, 4, 5, 8, 5, 3).mean((2, 4)).reshape(-1, 96)/255
    traces = []
    for decay in (.7, .97):
        h = np.zeros_like(x)
        h[0] = x[0]
        for i in range(1, len(x)):
            h[i] = decay*h[i-1] + (1-decay)*x[i]
        traces.append(h)
    return x, np.column_stack((np.ones(len(x)), x, *traces))


class Signals:
    """Score the current batch with past readouts, then refit for the next batch."""

    def __init__(self):
        self.gram = np.eye(289)*.1
        self.targets = np.zeros(289)
        self.progress = np.zeros(289)
        self.future = np.zeros((289, 96))
        self.previous = None
        self.history = []

    def strengths(self):
        # One round contains two starts, each clean and disturbed.
        if len(self.history) < 4:
            return np.ones(16)
        counts, errors = np.array(self.history[-4:]).T
        if errors.mean() > .5:
            return np.ones(16)
        rates = (counts[:, None] >= np.arange(1, 17)).mean(0)
        return np.interp(rates, [.2, .95], [1., 0.])

    def score(self, rows, guided):
        weights = self.strengths() if guided else np.zeros(16)
        features, future, labels = [], [], []
        for row in rows:
            x, h = sequence(row["policy_input"])
            times = np.arange(len(x))*200
            prediction = (h @ self.progress).clip(0, 16)
            gains = np.diff(np.maximum.accumulate(prediction), prepend=prediction[0])
            bonuses = [(200*i, .01*float(g)) for i, g in enumerate(gains) if g]
            row["internal"] = sum(v for _, v in bonuses)
            if guided:
                gates = row["gates"]
                target = np.searchsorted(gates, times, side="right")
                labels.append(target)
                error = float(np.abs(prediction-target).mean())
                self.history.append((len(gates), error))
                row["mae"] = error
                bonuses.extend((t, .01*float(w)) for t, w in zip(gates, weights) if w)
            row["external"] = sum(v for _, v in bonuses)-row["internal"]
            # Compare two past predictors on the same new 600 ms transitions.
            if self.previous is not None:
                old = np.mean((h[:-3] @ self.previous - x[3:])**2, axis=1)
                new = np.mean((h[:-3] @ self.future - x[3:])**2, axis=1)
                gain = np.maximum(old-new, 0)/(old+1e-6)
                bonuses.extend((200*(i+3), .02*float(g)/len(gain))
                               for i, g in enumerate(gain) if g)
            row["learning"] = sum(v for _, v in bonuses)-row["internal"]-row["external"]
            row["bonuses"] = bonuses
            features.append(h)
            future.append(x[3:])
        if guided:
            a = np.concatenate(features)
            self.gram += a.T @ a
            self.targets += a.T @ np.concatenate(labels)
            self.progress = np.linalg.solve(self.gram, self.targets)
        a = np.concatenate([h[:-3] for h in features])
        self.previous = self.future
        self.future = np.linalg.solve(a.T @ a + .1*np.eye(a.shape[1]),
                                      a.T @ np.concatenate(future))


def official_only(rows):
    for row in rows:
        row.update(bonuses=[], external=0., internal=0., learning=0.)


def practice(pool, learner, phase, length, signals):
    state, origin, legacy, start, planner = learner
    step, params, moments, critic, memory = state
    name = "growth-control" if signals is None else "growth"

    def feedback(rows):
        if signals is None:
            official_only(rows)
        else:
            signals.score(rows, phase == "guided")

    spatial.export(params, planner, name)
    for i in range(length):
        step += 1
        jobs = together.situations(step)
        for job in jobs:
            job["limit"] = 18000
            job["exploration"] = job["exploration"][:job["limit"] // 20]
        rows = world.run(pool, name, ["a01"]*4, jobs)
        planner, stats = shared.learn(state, origin, legacy, planner, step, start, jobs,
                                      rows, spatial.SPATIAL, feedback=feedback)
        for job in jobs:
            del job["exploration"]
        school.save(ROOT / f"{phase}-{i}.json", dict(step=step, jobs=jobs, results=rows, **stats))
        spatial.export(params, planner, name)
        print(step, phase, [len(r["gates"]) for r in rows],
              [round(sum(r[k] for r in rows), 5) for k in ("external", "internal", "learning")],
              flush=True)
    state = step, params, moments, critic, memory
    motivation.persist(ROOT / f"{phase}.npz", state, origin, legacy, start=start,
                       episodes=planner.episodes, **(vars(signals) if signals else {}))
    evaluate(pool, phase, name)
    return state, origin, legacy, start, planner


def control(pool, rounds):
    path = ROOT / "guided.npz"
    state, origin, legacy = motivation.restore(path)
    with np.load(path) as data:
        learner = state, origin, legacy, int(data["start"]), world.World(data["episodes"])
    practice(pool, learner, "control", rounds, None)


def experiment(pool):
    learner = shared.restore(spatial.SPATIAL)
    spatial.export(learner[0][1], learner[-1], "growth")
    evaluate(pool, "baseline")
    signals = Signals()
    learner = practice(pool, learner, "guided", 5, signals)
    practice(pool, learner, "withdrawn", 8, signals)
    control(pool, 8)


def report():
    panels = {}
    schedules = {}
    with np.load(ROOT / "guided.npz") as guided, np.load(ROOT / "withdrawn.npz") as final:
        for key in ("progress", "history", "targets", "gram"):
            if not np.array_equal(guided[key], final[key]):
                raise ValueError("virtual supervision changed after withdrawal")
    for phase, length in (("baseline", 0), ("guided", 5), ("withdrawn", 8), ("control", 8)):
        for track in ("a01", "a02"):
            data = json.loads((ROOT / f"{phase}-{track}.json").read_text())
            rows = data["results"]
            starts = [r["start"] for r in rows]
            if (data["jobs"] != school.scenarios(932106, 4, True) or len(rows) != 12
                    or panels.setdefault(track, starts) != starts):
                raise ValueError("unmatched evaluation")
            print(phase, track, "official", motivation.crossings(rows),
                  "clean", motivation.crossings(rows[::3]))
            if track == "a01":
                print("virtual gates", [len(r["gates"]) for r in rows])
        if not length:
            continue
        practice_rows = []
        for i in range(length):
            log = json.loads((ROOT / f"{phase}-{i}.json").read_text())
            rows = log["results"]
            schedule = (log["jobs"], [r["start"] for r in rows], log["step"])
            if len(rows) != 4:
                raise ValueError("incomplete practice")
            if phase != "guided" and schedules.setdefault(i, schedule) != schedule:
                raise ValueError("unmatched practice")
            if phase != "guided" and any(r["external"] for r in rows):
                raise ValueError("virtual bonus after withdrawal")
            if phase == "control" and any(r["bonuses"] for r in rows):
                raise ValueError("unexpected control bonus")
            practice_rows.extend(rows)
        print(phase, "practice gates", [len(r["gates"]) for r in practice_rows],
              "official", motivation.crossings(practice_rows))
        if phase == "withdrawn":
            for reached in (False, True):
                group = [r["internal"] for r in practice_rows if (len(r["gates"]) >= 2) == reached]
                if group:
                    print("reached gate two", reached, "drives", len(group),
                          "mean rewarded gate equivalents", 100*np.mean(group))
        print("mean bonuses", {k: np.mean([r[k] for r in practice_rows]).item()
                               for k in ("external", "internal", "learning")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run the whole experiment")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.run:
            if not (spatial.SPATIAL.root / "state.npz").exists():
                parser.error("requires saved spatial practice")
            with ThreadPoolExecutor(4) as pool:
                experiment(pool)
        report()
