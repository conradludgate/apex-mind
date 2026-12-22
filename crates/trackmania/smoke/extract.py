"""Prepare local digital events from bundled or public TMNF Exchange replays."""
import argparse
from pathlib import Path
import time
from urllib.request import urlopen

KEYS = {"Accelerate": 1, "Brake": 2, "SteerLeft": 4, "SteerRight": 8}
LOCAL = Path(__file__).resolve().parents[3] / "local"
CAMPAIGN = LOCAL / "tmnf/app/GameData/Tracks/Campaigns/Nations/White"


def ghosts(path):
    from pygbx import Gbx, GbxType

    replay = Gbx(str(path))
    return replay.get_classes_by_ids([GbxType.CTN_GHOST, GbxType.CTN_GHOST_OLD])


def export(ghost, path):
    lines = [" ".join(map(str, ghost.cp_times))]
    for event in ghost.control_entries:
        if event.time <= 0 or event.event_name.startswith("_Fake"):
            continue
        if event.event_name not in KEYS:
            raise ValueError(f"{path.stem} has unsupported control {event.event_name}")
        lines.append(f"{event.time} {KEYS[event.event_name]} {int(event.enabled)}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def title(name):
    return "Acrobatic" if name == "A04" else "Race"


def campaign(name):
    laps = ghosts(CAMPAIGN / f"{name}-{title(name)}.Replay.gbx")
    if len(laps) != 4:
        raise ValueError(f"expected four {name} ghosts")
    output = LOCAL / name.lower()
    output.mkdir(exist_ok=True)
    for index, ghost in enumerate(sorted(laps, key=lambda g: g.race_time)):
        export(ghost, output / f"ghost-{index}.txt")


def exchange(name):
    output = LOCAL / name / "tmx"
    output.mkdir(parents=True, exist_ok=True)
    for line in Path(__file__).with_name(f"{name}-tmx.txt").read_text().splitlines():
        replay_id, finish = map(int, line.split())
        path = output / f"{replay_id}.Replay.Gbx"
        if not path.exists():
            time.sleep(1)
            with urlopen(f"https://tmnf.exchange/recordgbx/{replay_id}", timeout=30) as response:
                data = response.read(5_000_001)
            if not data.startswith(b"GBX") or len(data) > 5_000_000:
                raise ValueError(f"unexpected download for {replay_id}")
            path.write_bytes(data)
        matches = [g for g in ghosts(path) if g.race_time == finish]
        splits = 3 if name == "a01" else 2
        if (len(matches) != 1 or len(matches[0].cp_times) != splits
                or matches[0].cp_times[-1] != finish):
            raise ValueError(f"unexpected replay for {replay_id}")
        export(matches[0], output / f"{replay_id}.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", choices=["A01", "A02", "A03", "A04", "A05", "tmx"], default="A01")
    parser.add_argument("--map", choices=["a01", "a02", "a03"], default="a01")
    args = parser.parse_args()
    if args.source == "tmx":
        exchange(args.map)
    else:
        campaign(args.source)
