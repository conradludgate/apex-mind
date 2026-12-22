"""Export digital events from the four bundled Nations A01 ghosts."""
from pathlib import Path

from pygbx import Gbx, GbxType

keys = {"Accelerate": 1, "Brake": 2, "SteerLeft": 4, "SteerRight": 8}
local = Path(__file__).resolve().parents[3] / "local"
campaign = local / "tmnf/app/GameData/Tracks/Campaigns/Nations/White"
replay = Gbx(str(campaign / "A01-Race.Replay.gbx"))
output_dir = local / "a01"
output_dir.mkdir(exist_ok=True)
ghosts = replay.get_classes_by_ids([GbxType.CTN_GHOST, GbxType.CTN_GHOST_OLD])
if len(ghosts) != 4:
    raise ValueError("expected the four Nations A01 ghosts")
for index, ghost in enumerate(sorted(ghosts, key=lambda g: g.race_time)):
    with (output_dir / f"ghost-{index}.txt").open("w", encoding="ascii") as output:
        print(*ghost.cp_times, file=output)
        for event in ghost.control_entries:
            if event.time > 0 and not event.event_name.startswith("_Fake"):
                print(event.time, keys[event.event_name], int(event.enabled), file=output)
