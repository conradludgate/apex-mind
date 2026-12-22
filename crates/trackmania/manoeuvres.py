"""Offline manoeuvre estimates from the demonstrated motion at key delivery."""
from pathlib import Path

import numpy as np

NAMES = ("neutral", "straight", "left", "right", "drift-left", "drift-right")
MIRROR = np.array([0, 1, 3, 2, 5, 4])
WINDOW = 30  # 600 ms at 50 Hz


def strategy(ids):
    # Match the four 16-value blocks in imitation.rs. Share direction
    # features between regular turns and candidate drifts.
    ids = np.asarray(ids)
    values = np.zeros((len(ids), 256), np.float32)
    values[:, :16] = (ids == 1)[:, None]
    values[:, 16:32] = np.isin(ids, [2, 4])[:, None]
    values[:, 32:48] = np.isin(ids, [3, 5])[:, None]
    values[:, 48:64] = (ids >= 4)[:, None]
    return values


def infer(poses, keys):
    """Assign a coarse goal to each non-overlapping window, within one lap."""
    if poses.shape != (len(keys), 8) or len(keys) < 2 or not np.isfinite(poses).all():
        raise ValueError("invalid or misaligned delivery poses")
    x, _, z, _, i, j, k, w = poses.T
    # Project local +Z into the horizontal plane. Positive yaw turns right.
    yaw = np.unwrap(np.arctan2(-2 * (i*k + w*j), 1 - 2 * (i*i + j*j)))
    dx, dz = np.gradient(x, .02), np.gradient(z, .02)
    forward = -dx * np.sin(yaw) + dz * np.cos(yaw)
    lateral = -dx * np.cos(yaw) - dz * np.sin(yaw)
    slip = np.degrees(np.arctan2(lateral, forward))
    ids = np.zeros(len(keys), np.uint8)
    for start in range(0, len(keys), WINDOW):
        end = min(len(keys), start + WINDOW)
        if end - start < WINDOW // 2:
            continue
        angle = np.degrees(yaw[end - 1] - yaw[start])
        section = slice(start, end)
        if abs(angle) < 9:
            ids[section] = 1
            continue
        right = angle > 0
        # Require sustained outward slip and a steering/braking entry.
        outside = -slip[section] if right else slip[section]
        sliding = (forward[section] >= 25) & (outside >= 6) & (outside <= 40)
        braking = keys[section, 1] * keys[section, 3 if right else 2]
        sustained = np.convolve(sliding, np.ones(6), mode="valid").max() == 6
        drift = sustained and braking.sum() >= 3
        ids[section] = (3 if right else 2) + (2 if drift else 0)
    return ids


def split(root):
    training, validation = [], []
    manifest = Path(__file__).with_name("smoke") / "intent-tmx.txt"
    rows = [line.split() for line in manifest.read_text().splitlines()]
    campaign = manifest.with_name("campaign.txt").read_text().splitlines()
    maps = [line.split()[0] for line in campaign if line.split()[3] == "train"]
    if {m for m, _, _ in rows} != set(maps):
        raise ValueError("intent replays must cover exactly the training maps")
    for name in maps:
        cache = root.parent / name / "intent"
        ids = [rid for m, rid, _ in rows if m == name]
        if len(ids) != 5 or len(set(ids)) != 5:
            raise ValueError(f"expected five distinct TMX runs on {name}")
        for group in ([f"ghost-{i}" for i in range(4)], ids):
            for index, rid in enumerate(group):
                (validation if index == 2 else training).append(cache / f"{rid}.samples")
    return training, validation
