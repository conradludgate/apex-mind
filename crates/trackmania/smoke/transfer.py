"""Derive single-lap White campaign fixtures from Stadium packs and the A01 car."""
from base64 import b64decode
from hashlib import sha256
import json
from math import dist, sqrt
from pathlib import Path
import struct
import subprocess
import sys
from campaign import MAPS, title

LOCAL = Path(__file__).resolve().parents[3] / "local"
GAME = LOCAL / "tmnf/app"
WHITE = GAME / "GameData/Tracks/Campaigns/Nations/White"
TRIGGERS = {
    "StadiumRoadDirtCheckpoint": "Road/Dirt/RoadDirtCheckpoint/Trigger",
    "StadiumRoadMainCheckpoint": "Road/Main/Checkpoint/Trigger",
    "StadiumRoadMainFinishLine": "Road/Main/Finish/Trigger",
    "StadiumRoadMainCheckpointDown": "Road/Main/CheckpointDown/Trigger",
    "StadiumPlatformCheckpoint": "Platform/Checkpoint/AirTrigger",
}


def node(path):
    return json.loads(path.read_text())["node"]


def waypoints(cache, digest):
    # Use TMNF-C's own single-precision grid placement and rotation order.
    import fp
    from scene import info_size

    blocks = node(cache / f"challenges/{digest.hex()}.json")["blocks"]
    stadium = cache / "Stadium/Stadium"
    folder = stadium / "ConstructionBlockInfo/ConstructionBlockInfoClassic"
    infos = [node(p) for p in folder.glob("*.json")]
    lookup = {n["id"]: n for n in infos}
    markers = {"Checkpoint": [], "Finish": []}
    for block in blocks:
        key = block["name"]
        if key not in TRIGGERS and key != "StadiumRoadMainStartLine":
            continue
        info = lookup[key]
        ground = block["ground"]
        loc = fp.mobil_loc(block["coord"], block["direction"], info_size(info, ground), 32., 8.)
        local = fp.iso_from_bytes(b64decode(info["spawnLocGround" if ground else "spawnLocAir"]))
        spawn = fp.iso_set_mult(local, loc)
        kind = info["wayPointType"]
        if kind == "Start" and kind in markers:
            raise ValueError("expected a single start line")
        if kind == "Start":
            markers[kind] = (spawn, block)
        else:
            tree = node(stadium / f"Media/Solid/{TRIGGERS[key]}.Solid.Gbx.json")["tree"]
            box = b64decode(tree["surface"]["box"])
            index = len(markers[kind])
            trigger = struct.pack("<4I24s24fII", index, block["index"], 1 if kind == "Finish" else 2,
                                  tree["flags"], box, *loc, *spawn, info["noRespawn"], 0)
            markers[kind].append((spawn, trigger))

    return markers


def stadium_car(spawn, direction, digest):
    # TmnfVehicleSnapshotHeader v4 in the pinned src/world.c.
    vehicle = bytearray((LOCAL / "a01/A01.tmnfvehicle").read_bytes())
    header = struct.unpack_from("<44I", vehicle)
    if header[2:5] != (4, len(vehicle), 320) or vehicle[288:320] != sha256(
            (WHITE / "A01-Race.Challenge.Gbx").read_bytes()).digest():
        raise ValueError("expected the pinned A01 Stadium car")
    quat = {0: (1., 0., 0., 0.), 1: (sqrt(.5), 0., -sqrt(.5), 0.),
            3: (sqrt(.5), 0., sqrt(.5), 0.)}[direction]
    dyna, params, live = header[29:32]
    inertia = struct.unpack_from("<9f", vehicle, params + 4)
    # The body inverse inertia is diagonal. A quarter turn swaps X and Z.
    if direction in (1, 3):
        inertia = inertia[::-1]
    # Update the saved CHmsDyna temporary state, live state and model pose.
    for offset in (dyna + 0x274, live):
        struct.pack_into("<16f", vehicle, offset, *quat, *spawn)
        struct.pack_into("<9f", vehicle, offset + 124, *inertia)
    struct.pack_into("<12f", vehicle, header[36], *spawn)
    vehicle[288:320] = digest
    return vehicle, vehicle[live:live + 172]


def route_image(markers, hashes, state):
    spawn, start = markers["Start"]
    checkpoints = markers["Checkpoint"]
    finishes = markers["Finish"]
    end = finishes[0][0]
    # v3 uses one anchor per waypoint. These chords cannot measure road progress.
    points = [spawn[9:], *(pose[9:] for pose, _ in checkpoints), end[9:]]
    count = len(checkpoints)
    finish_offset = 568 + 144 * count
    reference = finish_offset + 144 * len(finishes)
    route = bytearray(reference + 24 * len(points))
    struct.pack_into("<8sIIIIQ", route, 0, b"TMNFROU1", 3, 0x12345678, 224, 5, len(route))
    route[32:96] = hashes
    sections = [(224, 1, 64), (288, 1, 276), (568, count, 144),
                (finish_offset, len(finishes), 144), (reference, len(points), 24)]
    for i, section in enumerate(sections):
        struct.pack_into("<QII", route, 96 + 16 * i, *section)
    struct.pack_into("<8I4Q", route, 224, 1, count, len(finishes), len(points), count + 1,
                     count + 1, 0, len(points), 288, 568, finish_offset, reference)
    struct.pack_into("<12f172sII12f", route, 288, *spawn, state, start["index"], 0, *spawn)
    route[568:reference] = b"".join(trigger for _, trigger in checkpoints + finishes)
    length = 0.
    for i, pos in enumerate(points):
        if i:
            length += dist(points[i - 1], pos)
        struct.pack_into("<5fI", route, reference + 24 * i, *pos, length, 8., min(i, count))
    route[176:208] = sha256(route[224:]).digest()
    return route


def prepare(src, name):
    builder = src / "tools/build_track"
    sys.path.insert(0, str(builder))

    output = LOCAL / name.lower()
    challenge = WHITE / f"{name}-{title(name)}.Challenge.Gbx"
    digest = sha256(challenge.read_bytes()).digest()
    if digest.hex() != MAPS[name][1]:
        raise ValueError(f"unexpected challenge for {name}")
    subprocess.run([sys.executable, builder / "build_track.py", challenge,
                    "--packs", GAME / "Packs", "-o", output / f"{name}.tmnftrack"], check=True)
    cache = src / "third_party/build_track_cache/app/json"
    markers = waypoints(cache, digest)
    spawn, start = markers["Start"]
    vehicle, state = stadium_car(spawn, start["direction"], digest)
    route = route_image(markers, vehicle[256:320], state)
    (output / f"{name}.tmnfvehicle").write_bytes(vehicle)
    (output / f"{name}.tmnfroute").write_bytes(route)


if __name__ == "__main__":
    for name in MAPS:
        if name == "A01":
            continue
        prepare(Path(sys.argv[1]).resolve(), name)
