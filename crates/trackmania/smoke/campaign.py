"""White campaign manifest and native challenge identities."""
from pathlib import Path

ROWS = [row.split() for row in Path(__file__).with_name("campaign.txt").read_text().splitlines()]
MAPS = {name.upper(): (kind, digest) for name, kind, _, _, digest in ROWS}
CHECKPOINTS = {name: int(count) for name, _, count, _, _ in ROWS}


def title(name):
    return MAPS[name][0]


if __name__ == "__main__":
    for name, (_, digest) in MAPS.items():
        values = ", ".join(f"0x{byte:02x}" for byte in bytes.fromhex(digest))
        print('{"%s", {%s}},' % (name.lower(), values))
