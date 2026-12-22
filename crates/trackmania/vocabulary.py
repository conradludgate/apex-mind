"""Jointly learn a discrete motion encoder and the System One policy."""
import argparse
import csv

import numpy as np

import manoeuvres as moves
import train

# One reflection-invariant slot, two pairs. Zero is reserved for silence.
FLIP = moves.MIRROR[1:] - 1
REFLECT = np.tile(np.array([-1, -1, 1], np.float32), 3)


def motion(poses):
    """Right-positive heading, signed slip and planar speed from pose samples."""
    if len(poses) < 2 or poses.shape[1:] != (8,) or not np.isfinite(poses).all():
        raise ValueError("invalid delivery poses")
    x, _, z, _, i, j, k, w = poses.T
    yaw = np.unwrap(np.arctan2(-2 * (i*k + w*j), 1 - 2 * (i*i + j*j)))
    dx, dz = np.gradient(x, .02), np.gradient(z, .02)
    forward = -dx * np.sin(yaw) + dz * np.cos(yaw)
    lateral = -dx * np.cos(yaw) - dz * np.sin(yaw)
    slip = np.degrees(np.arctan2(lateral, forward))
    return np.stack([np.degrees(yaw), slip, np.hypot(dx, dz)], axis=1)


def windows(paths):
    features, indices, metadata = [], [], []
    for path in paths:
        poses = np.fromfile(path.with_suffix(".poses"), "<f4").reshape(-1, 8)
        if len(poses) * 801 != path.stat().st_size:
            raise ValueError(f"misaligned samples for {path}")
        lap = motion(poses)
        for start in range(0, len(lap), moves.WINDOW):
            part = lap[start:start + moves.WINDOW]
            n = len(part)
            if n < moves.WINDOW // 2:
                indices.extend([-1] * n)
                continue
            indices.extend([len(features)] * n)
            # Three temporal bins preserve the distinction between entry and exit.
            row = []
            for segment in np.array_split(part, 3):
                yaw, slip, speed = segment.T
                row.extend([(yaw[-1] - yaw[0]) / 6, slip.mean() / 5,
                            (speed[-1] - speed[0]) / 3])
            features.append(row)
            yaw, slip, speed = part.T
            metadata.append([path.parent.parent.name, path.stem, start * 20, n,
                             yaw[-1] - yaw[0], abs(slip).mean(), speed[-1] - speed[0]])
    return np.clip(np.array(features, np.float32), -4, 4), np.array(indices), metadata


class Encoder:
    def __init__(self, features, indices, seed):
        rng = np.random.default_rng(seed)
        self.weights = [rng.normal(0, .33, (9, 32)).astype(np.float32), np.zeros(32, np.float32),
                        rng.normal(0, .18, (32, 5)).astype(np.float32), np.zeros(5, np.float32)]
        self.features = features
        self.indices = indices

    def forward(self, x):
        a, b, c, d = self.weights
        both = np.concatenate([x, x * REFLECT])
        h = np.tanh(both @ a + b)
        original, mirror = np.split(h @ c + d, 2)
        logits = (original + mirror[:, FLIP]) * .5
        exp = np.exp(logits - logits.max(1, keepdims=True))
        return exp / exp.sum(1, keepdims=True), (both, h)

    def encode(self, features, indices):
        prob, _ = self.forward(features)
        return np.where(indices < 0, 0, prob.argmax(1)[indices] + 1)

    def select(self, batch):
        # Quantise once in the original orientation, including at exact ties.
        indices = self.indices[batch % len(self.indices)]
        self.mirror = batch >= len(self.indices)
        self.prob, self.cache = self.forward(self.features[indices])
        ids = np.where(indices < 0, 0, self.prob.argmax(1) + 1)
        return np.where(self.mirror, moves.MIRROR[ids], ids)

    def backward(self, signal, table, goals):
        # Straight-through estimator: forward uses a single hard ID. Only
        # the gradient uses the softmax relaxation over the five active rows.
        dp = signal @ table[1:].T
        dp[self.mirror] = dp[self.mirror][:, FLIP]
        dp[goals == 0] = 0
        return self.derivative(dp, self.prob, self.cache)

    def derivative(self, dp, prob, cache):
        x, h = cache
        dz = prob * (dp - (dp * prob).sum(1, keepdims=True))
        dz = .5 * np.concatenate([dz, dz[:, FLIP]])
        dh = (dz @ self.weights[2].T) * (1 - h*h)
        return [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]


def profile(path, ids, indices, meta, keys):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("token map lap request_ms frames yaw_deg abs_slip_deg delta_mps gas brake left right".split())
        for i, row in enumerate(meta):
            mask = indices == i
            writer.writerow([ids[mask][0], *row, *keys[mask].mean(0)])
    for token in range(1, 6):
        mask = ids == token
        if mask.any():
            print(token, mask.sum(), keys[mask].mean(0).round(3))


def evaluate(output, params, validation, labels, valid):
    # Swap the message while holding the observation and its history fixed.
    requests = {"encoded": valid, "reflected": moves.MIRROR[valid]}
    for token in range(6):
        requests[f"token-{token}" if token else "neutral"] = np.full_like(valid, token)
    turns = labels[:, 2:].any(axis=1)
    with (output / "responses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("request exact turns bce gas brake left right".split())
        for name, ids in requests.items():
            logits = train.predict(params, validation, ids)
            exact = ((logits > 0) == labels).all(axis=1)
            bce = (np.logaddexp(0, logits) - labels * logits).sum(axis=1).mean()
            prob = 1 / (1 + np.exp(-logits))
            writer.writerow([name, exact.mean(), exact[turns].mean(), bce, *prob.mean(0)])
            if name in ("encoded", "reflected", "neutral"):
                train.report(name, logits, labels)


def main(seed):
    training, held_out = moves.split(train.ROOT)
    output = train.ROOT / "vocabulary"
    if seed != 42:
        output /= f"seed-{seed}"
    output.mkdir(exist_ok=True, parents=True)
    counts = [sum(p.stat().st_size // 801 for p in training if p.parent == directory)
              for directory in dict.fromkeys(p.parent for p in training)]
    images, keys = train.load(training)
    validation, labels = train.load(held_out)
    features, indices, meta = windows(training)
    test, test_indices, test_meta = windows(held_out)
    encoder = Encoder(features, indices, seed)
    x = np.concatenate([images, images[:, :, :, ::-1]])
    y = np.concatenate([keys, keys[:, [0, 1, 3, 2]]])
    for epoch, params in train.train(x, y, np.random.default_rng(seed), 6, counts,
                                     learned=True, encoder=encoder):
        ids = encoder.encode(features, indices)
        print(epoch, "training frame counts", np.bincount(ids, minlength=6))
    valid = encoder.encode(test, test_indices)
    np.savez(output / "encoder.npz", *encoder.weights)
    train.save(output.with_suffix(".json"), params, images, 1.5, conditioned=True, tokens=True)
    profile(output / "train.csv", ids, indices, meta, keys)
    profile(output / "validation.csv", valid, test_indices, test_meta, labels)
    evaluate(output, params, validation, labels, valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args().seed)
