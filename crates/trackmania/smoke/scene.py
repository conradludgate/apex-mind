"""Export the local collision mesh and fastest campaign ghost via TMNF-C."""
import hashlib
from campaign import title
from pathlib import Path
import struct
import subprocess
import sys

local = Path(__file__).resolve().parents[3] / "local"
name = sys.argv[2] if len(sys.argv) > 2 else "A01"
assets = local / name.lower()
challenge = local / f"tmnf/app/GameData/Tracks/Campaigns/Nations/White/{name}-{title(name)}.Challenge.Gbx"
header, *events = (assets / "ghost-0.txt").read_text().splitlines()
# The exporter samples before integration. Include the final post-finish pose.
ticks = int(header.split()[-1]) // 10 + 1
inputs = bytearray(72 * ticks)
# TMNFRaceInputs digital fields in the pinned src/vehicle.h.
offsets = {1: 44, 2: 56, 4: 8, 8: 20}
for event in events:
    ms, button, pressed = map(int, event.split())
    for tick in range((ms - 1) // 10, ticks):
        struct.pack_into("<i", inputs, tick * 72 + offsets[button], pressed)

exporter = Path(sys.argv[1])
schedule = exporter.parent / "controls.bin"
schedule.write_bytes(inputs)
subprocess.run([
    exporter, assets / f"{name}.tmnftrack", assets / f"{name}.tmnfroute",
    assets / f"{name}.tmnfvehicle", schedule, hashlib.sha256(challenge.read_bytes()).hexdigest(),
    name.lower(), assets / "scene.json",
], check=True)
