"""Learn a standalone reactive driver only from direct System Two finishes."""
import argparse
import csv
from pathlib import Path

import numpy as np

import train


def successes(directory, results):
    """Verify the collector's whole-lap selection before reading any pixels."""
    paths = []
    for log in sorted(results.glob("*.csv")):
        folder = directory / log.stem
        expected = set()
        with log.open() as file:
            for row in csv.DictReader(file):
                trial = int(row["trial"])
                if row["map"] != log.stem or trial <= 0:
                    raise ValueError(f"unexpected trial in {log}")
                finish = int(row["finish_ms"])
                if finish > 0:
                    path = folder / f"{trial}.samples"
                    frames = (finish - 700 + 19) // 20
                    if path.stat().st_size != frames * 801 or path in expected:
                        raise ValueError(f"invalid teacher lap: {path}")
                    expected.add(path)
        if not folder.is_dir() or expected != set(folder.glob("*.samples")):
            raise ValueError(f"collection disagrees with {log}")
        paths.extend(sorted(expected))
    if not paths:
        raise ValueError("no successful teacher laps")
    return paths


def fit(paths):
    images, keys = train.load(paths)
    print(f"{len(paths)} finishes, {len(keys)} intentions before mirroring")
    x = np.concatenate([images, images[:, :, :, ::-1]])
    y = np.concatenate([keys, keys[:, [0, 1, 3, 2]]])
    for epoch, params in train.train(x, y, np.random.default_rng(42), 12):
        if epoch in (1, 12):
            train.report(f"training epoch {epoch}", train.predict(params, images), keys)
    return params, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection_seed", type=int)
    parser.add_argument("results", type=Path, help="directory of --direct --collect CSVs")
    parser.add_argument("--leave-one-out", action="store_true",
                        help="score each lap using the others, without saving a model")
    args = parser.parse_args()
    directory = train.ROOT / "internalise" / str(args.collection_seed)
    paths = successes(directory, args.results)
    if args.leave_one_out:
        if len(paths) < 2:
            parser.error("leave-one-out requires two or more finishes")
        for held in paths:
            params, _ = fit([path for path in paths if path != held])
            images, keys = train.lap(held)
            train.report(f"held out {held.relative_to(directory)}",
                         train.predict(params, images), keys)
        return
    params, images = fit(paths)
    train.save(train.ROOT / "student.json", params, images, 1.5)


if __name__ == "__main__":
    main()
