"""Matched autonomous continuation of the world learner with and without RGB adaptation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json

import numpy as np

import motivation
import school
import together
import train
import vision
import world

ROOT = train.ROOT / "adapt"
REPORT = world.REPORT.parent / "adapt"
MODES = ("reference", "adapt")


def mix(age):
    return min(100, age * 25)


def restore(path, mode):
    if path.exists():
        state, origin, progress = motivation.restore(path)
        with np.load(path) as data:
            start = int(data["start"])
            planner = world.World(data["episodes"])
            encoder = vision.Encoder.restore(data) if mode == "adapt" else None
    else:
        if not (world.ROOT / "state.npz").exists():
            raise FileNotFoundError("missing world practice state")
        state, origin, progress, _, planner = world.restore()
        start = state[0]
        encoder = vision.pretrained() if mode == "adapt" else None
    return state, origin, progress, start, planner, encoder


def practice(pool, mode, rounds):
    folder = ROOT / mode
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "state.npz"
    if not rounds and not path.exists():
        raise ValueError("start with --practice N")
    state, origin, progress, start, planner, encoder = restore(path, mode)
    step, params, moments, critic, memory = state

    def export(age):
        together.export(mode, params[:-1], trust=params[-1].tolist(), world=planner.export(),
                        vision=encoder.table().tolist() if encoder else None,
                        learned_percent=mix(age) if encoder else None)

    for number in range(step+1, step+rounds+1):
        age = number - start
        export(age)
        jobs = together.situations(number)
        # Repeat the established four-round rotation with both transfer maps.
        maps = world.curriculum(age + 12)
        if encoder:
            for j in jobs:
                j["sample_rgb"] = True
        rows = world.run(pool, mode, maps, jobs)
        planner, stats, deltas = world.learn(state, origin, progress, planner, number, jobs, rows)
        if encoder:
            before = encoder.table().astype(float)
            samples = np.concatenate([np.asarray(r.pop("samples"), np.uint16).reshape(-1, 2)
                                      for r in rows])
            encoder.update(samples, 8, .001)
            stats["table_change"] = float(np.abs(encoder.table()-before).mean())
        for j in jobs:
            del j["exploration"]
        school.save(folder / f"round-{number}.json",
                    dict(jobs=jobs, maps=maps, results=rows, deltas=deltas,
                         learned_percent=mix(age) if encoder else 0, **stats))
        motivation.persist(path, (number, params, moments, critic, memory), origin, progress,
                           start=start, episodes=planner.episodes, **(encoder.save() if encoder else {}))
        print(mode, number, maps, [r["splits"] for r in rows], flush=True)
    export(step+rounds-start)
    return step+rounds


def evaluate(pool, mode, step, report_dir=REPORT):
    report_dir.mkdir(parents=True, exist_ok=True)
    marker = report_dir / f"{mode}.json"
    marker.unlink(missing_ok=True)
    for suffix in (*world.MAPS, "fresh"):
        track = "a03" if suffix == "fresh" else suffix
        jobs = (school.scenarios(495037, 12, True) if suffix == "fresh" else
                school.mixed_jobs(school.scenarios(7, 4, True)))
        rows = world.run(pool, mode, [track]*len(jobs), jobs)
        school.save(report_dir / f"{mode}-{suffix}.json", dict(jobs=jobs, results=rows))
        print(mode, suffix, motivation.crossings(rows), flush=True)
    school.save(marker, dict(step=step))


def cross_test(pool, step):
    """Separate the effects of changing the RGB network and the rest of the learner."""
    with np.load(ROOT / "adapt/state.npz") as saved, np.load(world.ROOT / "state.npz") as base:
        if int(saved["start"]) != int(base["step"]):
            raise ValueError("world baseline changed since RGB adaptation started")
    initial = json.loads((train.ROOT / "deep-world.json").read_text())
    current = json.loads((train.ROOT / "deep-adapt.json").read_text())
    if current["learned_percent"] < 100:
        return
    old_table = vision.pretrained().table().tolist()
    jobs = school.scenarios(495037, 12, True)
    for mode, model, table in (("old-rgb", current, old_table),
                               ("old-driver", initial, current["vision"])):
        school.save(train.ROOT / f"deep-{mode}.json",
                    dict(model, vision=table, learned_percent=100))
        rows = world.run(pool, mode, ["a03"]*len(jobs), jobs)
        school.save(REPORT / f"{mode}-fresh.json", dict(jobs=jobs, results=rows, step=step))
        print(mode, motivation.crossings(rows), flush=True)


def report(modes):
    span = None
    panels = {}
    practice_panel = None
    for mode in modes:
        folder = ROOT / mode
        with np.load(folder / "state.npz") as data:
            step, start = int(data["step"]), int(data["start"])
        if span and span != (start, step):
            raise ValueError("different practice budgets")
        span = (start, step)
        logs = [json.loads((folder / f"round-{i}.json").read_text()) for i in range(start+1, step+1)]
        matched = [(track, job["seed"], job["direction"], job["onset"], job["duration"], row["start"])
                   for log in logs for track, job, row in
                   zip(log["maps"], log["jobs"], log["results"], strict=True)]
        if practice_panel is not None and practice_panel != matched:
            raise ValueError("unmatched practice")
        practice_panel = matched
        changes = np.asarray([r["deltas"] for r in logs])
        print(mode, start, "to", step, "updates to motor, planner, trust, RGB",
              *(np.count_nonzero(changes[:, s].sum(1)) for s in
                (slice(None, 12), slice(12, -1), slice(-1, None))),
              sum(r.get("table_change", 0) > 0 for r in logs))
        for track in world.MAPS:
            rows = [r for log in logs for name, r in zip(log["maps"], log["results"], strict=True)
                    if name == track]
            if rows:
                print(mode, track, "practice", len(rows), motivation.crossings(rows))
        if json.loads((REPORT / f"{mode}.json").read_text())["step"] != step:
            raise ValueError("refresh evaluation with --test")
        for suffix in (*world.MAPS, "fresh"):
            data = json.loads((REPORT / f"{mode}-{suffix}.json").read_text())
            rows = data["results"]
            panel = (data["jobs"], [r["start"] for r in rows])
            if len(rows) != len(data["jobs"]) or panels.setdefault(suffix, panel) != panel:
                raise ValueError("unmatched evaluation")
            stride = 3 if suffix == "fresh" else 5
            print(mode, suffix, "test", motivation.crossings(rows),
                  "clean", motivation.crossings(rows[::stride]))

    if "adapt" in modes:
        for mode in ("old-rgb", "old-driver"):
            path = REPORT / f"{mode}-fresh.json"
            if path.exists():
                data = json.loads(path.read_text())
                if data["step"] != span[1]:
                    continue
                rows = data["results"]
                if (data["jobs"], [r["start"] for r in rows]) != panels["fresh"]:
                    raise ValueError("unmatched encoder comparison")
                print(mode, "fresh", motivation.crossings(rows), "clean", motivation.crossings(rows[::3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--practice", type=int, default=0)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.practice < 0:
        parser.error("expected nonnegative rounds")
    ROOT.mkdir(exist_ok=True)
    modes = [args.mode] if args.mode else MODES
    if not args.practice and not args.test:
        report(modes)
        return
    with ThreadPoolExecutor(4) as pool:
        for mode in modes:
            with (ROOT / f"{mode}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                step = practice(pool, mode, args.practice)
                if args.test:
                    evaluate(pool, mode, step)
                    if mode == "adapt":
                        cross_test(pool, step)


if __name__ == "__main__":
    main()
