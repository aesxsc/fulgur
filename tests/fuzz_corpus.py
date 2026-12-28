"""Generate compact decoder seeds and verify them with a CPU-v10-enabled CLI."""

import argparse
from pathlib import Path
import struct
import subprocess
import zlib


def verify_seed(writer, path, archive, expected):
    restored = subprocess.run(
        [writer, "-q", "-d", "-c", "-"], input=archive,
        stdout=subprocess.PIPE, check=True,
    ).stdout
    if restored != expected:
        raise RuntimeError(f"{path.name} seed did not round-trip exactly")
    path.write_bytes(archive)


def encode_seed(writer, preset, version, source):
    archive = subprocess.run(
        [writer, "-q", "--backend", "cpu", "-l", preset, "--no-stream-checksum", "-c", "-"],
        input=source, stdout=subprocess.PIPE, check=True,
    ).stdout
    if not archive.startswith(b"FULG" + version.to_bytes(4, "little")):
        raise RuntimeError(f"The {preset} seed requires a FULG v{version} writer")
    return archive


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
        archive = encode_seed(writer, preset, version, source)
        verify_seed(writer, args.directory / f"fulg-v{version}.fg", archive, source)
        if version == 7:
            nested = archive

    checked = subprocess.run(
        [writer, "-q", "--backend", "cpu", "--stream-checksum", "-c", "-"],
        input=source, stdout=subprocess.PIPE, check=True,
    ).stdout
    if not checked.startswith(b"FGIC"):
        raise RuntimeError("The checked seed requires a stream checksum writer")
    verify_seed(writer, args.directory / "checked-fulg.fg", checked, source)

    joint = subprocess.run(
        [writer, "-q", "--backend", "cpu", "-l", "extreme", "--no-stream-checksum", "-c", "-"],
        input=source, stdout=subprocess.PIPE, check=True,
    ).stdout
    if not joint.startswith(b"FBW" + bytes((56, 21, 30))):
        raise RuntimeError("The Extreme seed requires an FBW v56 writer")
    verify_seed(writer, args.directory / "fbw-v56.fg", joint, source)

    # A valid independent word table reaches the dictionary parser even
    # on a small CPU-only fuzzing host.
    raw = b"abc" * 32 + b"\xff"
    payload = b"\x01\x00\x03abc" + b"\x80" * 32 + b"\xff\xff"
    header = struct.pack("<6I", len(raw), zlib.adler32(raw), 77, len(payload),
                         0xfffffffd, zlib.adler32(payload))
    words = b"FBW" + bytes((56, 21, 30)) + header + payload + bytes(4)
    verify_seed(writer, args.directory / "fbw-v56-words.fg", words, raw)

    # Each independently encoded 4 MiB segment starts with an unlinked record.
    segments = [line * (1 << 19) for line in (b"weather\n", b"station\n", b"reading\n")]
    members = [encode_seed(writer, "fast", 7, segment) for segment in segments]
    parallel = members[0][:8] + b"".join(member[8:-12] for member in members) + bytes(12)
    verify_seed(writer, args.directory / "fulg-v7-ranges.fg", parallel, b"".join(segments))

    # The FBW v56 decoder has separate paths for verbatim, periodic and nested members.
    raw = b"a" * 64
    checksum = zlib.adler32(raw)
    verbatim = struct.pack("<6I", len(raw), checksum, 0, len(raw), 0xFFFFFFFD, checksum) + raw
    period = b"test"
    repeated = period * 32
    rep_sum = zlib.adler32(repeated)
    periodic = struct.pack("<8I", len(repeated), rep_sum, 0, len(repeated), 0xFFFFFFFE,
                           len(period), len(period), rep_sum) + period
    nested_lz = struct.pack("<6I", len(source), zlib.adler32(source), 0, len(source),
                            0xFFFFFFFF, len(nested)) + nested
    fbw_members = b"FBW" + bytes((56, 21, 30)) + verbatim + periodic + nested_lz + bytes(4)
    verify_seed(writer, args.directory / "fbw-v56-members.fg", fbw_members, raw + repeated + source)

    # Exercise striped LZP filter 76 in FBW v56.
    striped_raw = b"a" * 22
    striped_payload = bytes([255]) + b"a" * 6 + bytes([255, 16, 0])
    striped_hdr = struct.pack("<6I", len(striped_raw), zlib.adler32(striped_raw), 76,
                              len(striped_payload), 0xFFFFFFFD, zlib.adler32(striped_payload))
    fbw_striped = b"FBW" + bytes((56, 21, 30)) + striped_hdr + striped_payload + bytes(4)
    verify_seed(writer, args.directory / "fbw-v56-striped.fg", fbw_striped, striped_raw)


if __name__ == "__main__":
    main()
