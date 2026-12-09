"""Generate compact, verified decoder seeds with a CPU-v10-enabled CLI."""

import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fulgur", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    writer = args.fulgur.resolve()
    args.directory.mkdir(parents=True, exist_ok=True)

    source = "".join(
        f"reading {row:04d} station {row % 17:02d} temperature {(row * 73) % 450:03d}\n"
        for row in range(2048)
    ).encode("ascii")
    for preset, version in (("fast", 7), ("high", 10)):
        archive = subprocess.run(
            [writer, "-q", "--backend", "cpu", "-l", preset, "-c", "-"],
            input=source, stdout=subprocess.PIPE, check=True,
        ).stdout
        if not archive.startswith(b"FULG" + version.to_bytes(4, "little")):
            raise RuntimeError(f"The {preset} seed requires a FULG v{version} writer")
        restored = subprocess.run(
            [writer, "-q", "-d", "-c", "-"], input=archive,
            stdout=subprocess.PIPE, check=True,
        ).stdout
        if restored != source:
            raise RuntimeError(f"FULG v{version} seed did not round-trip exactly")
        (args.directory / f"fulg-v{version}.fg").write_bytes(archive)


if __name__ == "__main__":
    main()
