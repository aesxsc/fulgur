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

    # A shared rANS table followed by a record that reuses it.
    raw = b"a" * 64
    stripes = struct.pack("<3H4I", 4, 4, 4, *([1 << 23] * 4))
    table = b"\x02\x71\x00" + b"".join(bytes((0, symbol, 0x80, 0x20)) for symbol in (97, 1, 59, 3))
    checksum = zlib.adler32(raw)
    install = struct.pack("<III", len(raw), (1 << 21) | (1 << 20) | (len(table) + len(stripes)), checksum)
    reuse = struct.pack("<III", len(raw), (1 << 30) | (1 << 21) | len(stripes), checksum)
    v12 = b"FULG" + struct.pack("<I", 12) + install + table + stripes + reuse + stripes + bytes(12)
    verify_seed(writer, args.directory / "fulg-v12.fg", v12, raw * 2)

    # The FBW decoder has separate paths for verbatim, periodic and nested members.
    verbatim = struct.pack("<III", len(raw), 0xFFFFFFFD, checksum) + raw
    period = b"test"
    repeated = period * 32
    periodic = struct.pack("<5I", len(repeated), 0xFFFFFFFE, len(period), len(period),
                           zlib.adler32(repeated)) + period
    fbw51 = b"FBW" + bytes((51, 18, 26)) + verbatim + periodic + bytes(4)
    verify_seed(writer, args.directory / "fbw-v51.fg", fbw51, raw + repeated)
    nested_lz = struct.pack("<III", len(source), 0xFFFFFFFF, len(nested)) + nested
    fbw53 = b"FBW" + bytes((53, 18, 26)) + nested_lz + bytes(4)
    verify_seed(writer, args.directory / "fbw-v53.fg", fbw53, source)

    # Exercise implicit predictor boundaries even when the encoded input
    # is tiny. Five literal bytes establish an overlapping distance-one
    # prediction. The last dictionary contains only a partial chunk.
    payload = bytearray()
    original = bytearray()
    for symbol in (0, 242, 255, 17, 42):
        literal = bytes([symbol])
        original += literal * (1 << 20)
        payload += (b"\xf2\0\0" if symbol == 242 else literal) * 5
        payload += struct.pack("<BH", 242, 4096) * 255
        payload += struct.pack("<BH", 242, 4096 - 5)
    original += b"z" * 77 + b"\xf2"
    payload += b"zzzzz" + struct.pack("<BH", 242, 72) + b"\xf2\0\0"
    header = struct.pack("<6I", len(original), zlib.adler32(original), 1, len(payload),
                         0xFFFFFFFD, zlib.adler32(payload))
    fbw54 = b"FBW" + bytes((54, 18, 26)) + header + payload + bytes(4)
    verify_seed(writer, args.directory / "fbw-v54-predictions.fg", fbw54, original)


if __name__ == "__main__":
    main()
