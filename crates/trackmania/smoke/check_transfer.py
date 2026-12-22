"""Check transfer fixtures and local start axes against the native adapter."""
from math import dist
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "local/a01/a01-live"


def simulate(name, keys, lateral=0, speed=0):
    reply = subprocess.run(
        [LIVE, name, str(lateral), str(speed)], cwd=ROOT, input=keys,
        stdout=subprocess.PIPE, check=True, timeout=30,
    ).stdout
    if reply[:3] != name.encode() or len(reply) != 3 + 44 * (len(keys) + 1):
        raise ValueError(f"unexpected simulator reply on {name}")
    return reply[3:]


def check_lap(name, path):
    header, *events = path.read_text().splitlines()
    expected = list(map(int, header.split()))
    # Fixed-size message reserves two checkpoint slots even for A04.
    *checkpoints, finish = expected
    expected = checkpoints + [0] * (2 - len(checkpoints)) + [finish]
    keys = bytearray(expected[-1] // 10)
    for event in events:
        ms, bit, down = map(int, event.split())
        for tick in range((ms - 1) // 10, len(keys)):
            if down:
                keys[tick] |= bit
            else:
                keys[tick] &= ~bit
    actual = struct.unpack("<3I", simulate(name, keys)[-12:])
    if list(actual) != expected:
        raise ValueError(f"{path} expected {expected}, got {actual}")
    print(name, path.name, actual)


def check_start(name, forward):
    base = struct.unpack_from("<3f", simulate(name, b""))
    dx, dz = forward
    for offset in (-0.75, 0.75):
        states = simulate(name, bytes(10), offset, 5)
        start = struct.unpack_from("<3f", states)
        end = struct.unpack_from("<3f", states, 440)
        expected = (base[0] + offset * dz, base[2] - offset * dx)
        if dist(start[::2], expected) > 0.001:
            raise ValueError(f"{name} misplaced on start pad")
        # The first 100 ms of coasting should cover just under half a metre.
        if dist(end[::2], (start[0] + dx * 0.5, start[2] + dz * 0.5)) > 0.03:
            raise ValueError(f"{name} unexpected initial velocity or collision")


if __name__ == "__main__":
    for name, forward in {"a01": (1, 0), "a02": (-1, 0), "a03": (0, 1),
                          "a04": (-1, 0), "a05": (1, 0), "a06": (-1, 0),
                          "a07": (0, 1), "a10": (1, 0),
                          "a11": (-1, 0), "a12": (1, 0), "a13": (0, 1),
                          "a14": (1, 0), "a15": (1, 0)}.items():
        for index in range(4):
            check_lap(name, ROOT / "local" / name / f"ghost-{index}.txt")
        check_start(name, forward)
