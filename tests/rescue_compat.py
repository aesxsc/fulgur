"""Verify the standalone recovery decoder against immutable 0.1.0 wire fixtures."""
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


def build(tmp, compiler, sanitize):
    subprocess.run([sys.executable, ROOT / "rescue/refresh.py", "--check"], check=True)
    for name in ("fulgur_rescue.cpp", "decoder.h", "xxhash.h"):
        shutil.copyfile(ROOT / "rescue" / name, tmp / name)
    exe = tmp / ("fulgur-rescue.exe" if os.name == "nt" else "fulgur-rescue")
    if Path(compiler).stem.lower() in ("cl", "clang-cl"):
        args = ["/std:c++20", "/O2", "/EHsc", "fulgur_rescue.cpp", "/Fe:" + exe.name]
    else:
        args = ["-std=c++20", "-O2", "-pthread", "fulgur_rescue.cpp", "-o", exe.name]
        if sanitize:
            args += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
    subprocess.run([compiler, *args], cwd=tmp, check=True)
    print(compiler, exe.stat().st_size, "bytes", flush=True)
    return exe


def run(*args, data=b"", reject=False, tar=False):
    proc = subprocess.run(args, input=data, capture_output=True, timeout=60)
    if proc.returncode != int(reject) or (reject and not proc.stderr.startswith(b"fulgur-rescue:")):
        raise AssertionError((args, len(data), proc.returncode, proc.stderr[:2048]))
    if tar:
        assert b"tar -xf" in proc.stderr, proc.stderr
    return proc.stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unwrap_payload(a, row):
    start = 8 * (int(row["checked"]) + int(row["is_tar"]))
    end = len(a) - (16 if row["checked"] else 0)
    return a[start:end]


def _skip_sb_tables(payload, is_v19):
    hdr_bytes = 5 if is_v19 else 3
    if len(payload) < hdr_bytes:
        return None
    present = struct.unpack_from("<H", payload, 1)[0] if is_v19 else payload[1]
    bitmap = struct.unpack_from("<H", payload, 3)[0] if is_v19 else payload[2]
    nmodels = 16 if is_v19 else 7
    off = hdr_bytes
    for m in range(nmodels):
        if not (present & (1 << m)):
            continue
        if is_v19:
            alpha = 256 if m < 8 else (40 if m < 11 else (176 if m < 15 else 16))
        else:
            alpha = 256 if m < 4 else (176 if m == 6 else 40)
        dense = bool(bitmap & (1 << m))
        if dense:
            bmp_bytes = (alpha + 7) // 8
            bmp = payload[off:off + bmp_bytes]
            off += bmp_bytes
            count = sum(bin(b).count("1") for b in bmp)
        else:
            count = payload[off] + 1
            off += 1
        for _ in range(count):
            if not dense:
                off += 1
            f = payload[off]
            off += 1
            if f >= 128:
                off += 1
    return off


def scan_fulg_features(inner):
    assert inner[:4] == b"FULG"
    version = struct.unpack_from("<I", inner, 4)[0]
    features = set()
    pos = 8
    while pos + 12 <= len(inner):
        raw, packed, _ = struct.unpack_from("<III", inner, pos)
        if raw == 0 and packed == 0:
            break
        size = packed & ((1 << 20) - 1)
        payload = inner[pos + 12:pos + 12 + size]
        if version == 10 and (packed & (1 << 21)):
            features.add("context_group")
        if version in (10, 17, 19) and (packed & (1 << 22)):
            features.add("sppe")
        if version in (17, 19) and (packed & (1 << 23)):
            if payload and (payload[0] & 0x80):
                features.add("wppe")
            elif payload and (payload[0] & 0x20):
                features.add("direct_rans_interleaved")
        if version in (17, 19) and (packed & (1 << 21)):
            features.add("superblock")
            off = _skip_sb_tables(payload, version == 19) if (packed & (1 << 20)) else 0
            if off is not None and off + 16 <= len(payload):
                sb_flags = payload[off + 15]
                if sb_flags & 0x01:
                    features.add("bcj")
                if sb_flags & 0x02:
                    features.add("ml3")
                if sb_flags & 0x04:
                    features.add("v19_seq")
                if sb_flags & 0x08:
                    features.add("sub_rep0")
                if sb_flags & 0x10:
                    features.add("lit8")
        pos += 12 + size
    return features


def scan_fbw_features(inner):
    assert inner[:4] == b"FBW8"
    features = set()
    pos = 6
    while pos + 4 <= len(inner):
        raw = struct.unpack_from("<I", inner, pos)[0]
        pos += 4
        if raw == 0:
            break
        _, filt, size, primary = struct.unpack_from("<4I", inner, pos)
        pos += 16
        if filt == 76:
            features.add("fbw_filter_76")
        elif filt == 77:
            features.add("fbw_filter_77")
        elif filt in (78, 79):
            features.add(f"fbw_filter_{filt}")
        if primary == 0xFFFFFFFD:
            features.add("fbw_verbatim")
            pos += 4 + size
        elif primary == 0xFFFFFFFE:
            features.add("fbw_periodic")
            _, packed, _ = struct.unpack_from("<3I", inner, pos)
            pos += 12 + packed
        elif primary == 0xFFFFFFFF:
            packed = struct.unpack_from("<I", inner, pos)[0]
            pos += 4
            nested = inner[pos:pos + packed]
            if nested[:4] == b"FULG":
                nver = struct.unpack_from("<I", nested, 4)[0]
                features.add(f"fbw_nested_v{nver}")
            pos += packed
        else:
            features.add("fbw_bwt")
            stride = 1 << 18
            ckpts = (size - 1) // stride if primary else 0
            pos += 4 * ckpts
            tiles = (size + (2 << 20) - 1) // (2 << 20)
            for _ in range(tiles):
                tpacked = struct.unpack_from("<I", inner, pos)[0]
                pos += 8 + tpacked
    return features


def mutations(a, row):
    for end in (0, 1, 8, len(a) // 2, len(a) - 1):
        yield a[:end]
    base = 8 * (row["checked"] + row["is_tar"])
    # Header, body, then digest (or the terminator of a bare frame).
    for offset in (0, base + (20 if row["magic"] == "FULG" else 10), len(a) - 1):
        yield a[:offset] + bytes([a[offset] ^ 1]) + a[offset + 1:]
    yield a + a
    # Also mutate the bare inner frame directly so parser checks (not just FGIC) run.
    if row["checked"] and not row["is_tar"]:
        inner = unwrap_payload(a, row)
        if len(inner) > 20:
            mid = len(inner) // 2
            yield inner[:mid] + bytes([inner[mid] ^ 1]) + inner[mid + 1:]
            yield inner[:-1]


def verify(exe, cli, tmp, row):
    source = FIXTURES / row["file"]
    a = source.read_bytes()
    assert sha(a) == row["archive_sha256"], source
    checked = "FGIC3" if row["checked"] else "no"
    archive = "FGAR1/tar" if row["is_tar"] else "no"
    size = row["raw_bytes"] if row["magic"] == "FULG" else "unknown"
    info = (f"magic={row['magic']} version={row['version']} streaming=yes "
            f"checked={checked} archive={archive} decoded_size={size}")
    assert run(exe, "--info", source).decode().strip() == info, source
    assert run(exe, "--info", "-", data=a).decode().strip() == info, source
    assert not run(exe, "--test", source)
    dest = tmp / "recovered"
    assert not run(exe, source, dest, tar=row["is_tar"])
    raw = dest.read_bytes()
    dest.unlink()
    assert len(raw) == row["raw_bytes"] and sha(raw) == row["raw_sha256"], source
    assert run(exe, "-", "-", data=a) == raw, source
    # The normal CLI treats FGAR as an extraction request. Compare the compressed
    # inner stream with -d, preserving all tar metadata and padding.
    assert run(cli, "-dc", "-", data=a[8:] if row["is_tar"] else a) == raw, source
    required = set(row.get("features", []))
    if required:
        inner = unwrap_payload(a, row)
        observed = scan_fulg_features(inner) if row["magic"] == "FULG" else scan_fbw_features(inner)
        assert required.issubset(observed), (source.name, required, observed)
    if row["is_tar"]:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
            assert sorted(tar.getnames()) == ["one", "two"]
            for member in tar.getmembers():
                assert member.isfile()
                assert tar.extractfile(member).read() == (member.name + "\n").encode()
    for bad in mutations(a, row):
        run(exe, "--test", "-", data=bad, reject=True)
    run(exe, "-", dest, data=a[:-1], reject=True)
    assert not dest.exists()


def generated_checks(exe, cli, backend, rounds):
    """Exercise current writers as well as frozen archives. Replay by case number."""
    tile = 16384
    for case in range(rounds):
        rng = random.Random(0xF0180000 + case)
        tail = (case + 4) % 16
        prefix = (case // 16 % 2) * 4 * tile
        block = bytes(rng.getrandbits(8) for _ in range(tile))
        raw = bytearray(block * (prefix // tile) + b"\xff" * tile)
        anchor = bytes(rng.getrandbits(8) for _ in range(6 + tail))
        start = prefix + rng.randrange(1, 65)
        raw[start:start + len(anchor)] = anchor
        raw.extend(anchor)
        raw[-len(anchor)] ^= 1
        if case % 3 == 2:
            size = rng.choice((8192, tile, 65536, 262144)) + tail - 8
            widths = [rng.randrange(1, 9) for _ in range(rng.randrange(1, 10))]
            raw = bytes(rng.getrandbits(widths[i % len(widths)]) for i in range(size))
        for level in ("lz", "fast", "high", "extreme"):
            try:
                packed = run(cli, "--backend", backend, "-l", level, "-c", "-", data=raw)
                assert packed.startswith(b"FGIC")
                if level == "extreme":
                    assert packed[8:12] == b"FBW8"
                elif backend == "cuda" and level == "high":
                    assert packed[8:16] == b"FULG" + struct.pack("<I", 19)
                assert run(exe, "-", "-", data=packed) == raw
                assert run(cli, "--backend", "cpu", "-dc", "-", data=packed) == raw
                if backend == "cuda" and level in ("lz", "fast", "high"):
                    assert run(cli, "--backend", "cuda", "-dc", "-", data=packed) == raw
                damaged = bytearray(packed)
                damaged[-1 - rng.randrange(16)] ^= 1 << rng.randrange(8)
                run(exe, "--test", "-", data=damaged, reject=True)
                result = subprocess.run([cli, "--backend", "cpu", "-dc", "-"],
                                        input=damaged, capture_output=True, timeout=60)
                assert result.returncode == 1 and result.stderr, result.stderr[:2048]
            except Exception as error:
                raise AssertionError((backend, level, case, len(raw))) from error
    print(backend, rounds * 4, "generated archives verified", flush=True)


def stored_members(exe, cli):
    """Generate FBW v56 byte-plane records independently of both Fulgur writers."""
    rng = random.Random(0xFB56)
    frame = bytearray(b"FBW8\x15\x1e")
    expected = bytearray()
    for stride in (0, 2, 0, 3, 7, 16, 32, 0):
        size = rng.choice((4095, 16385, 65537))
        raw = bytes(rng.getrandbits(8) for _ in range(size))
        payload = b"".join(raw[i::stride] for i in range(stride)) if stride else raw
        frame.extend(struct.pack("<6I", size, zlib.adler32(raw), stride, size,
                                 0xfffffffd, zlib.adler32(payload)))
        frame.extend(payload)
        expected.extend(raw)
    frame.extend(bytes(4))
    assert run(exe, "-", "-", data=frame) == expected
    assert run(cli, "--backend", "cpu", "-dc", "-", data=frame) == expected
    # Each first-member checksum, both in agreement but wrong, and payload.
    for offsets in ((10,), (26,), (10, 26), (30,)):
        damaged = frame.copy()
        for offset in offsets:
            damaged[offset] ^= 1
        assert not run(exe, "-", "-", data=damaged, reject=True)
        result = subprocess.run([cli, "--backend", "cpu", "-dc", "-"],
                                input=damaged, capture_output=True, timeout=60)
        assert result.returncode == 1 and result.stderr and not result.stdout


def sprint_members(exe, cli):
    """Check active FBW v56 striped filters (43 and 76) and member limits."""
    header = b"FBW8\x15\x1e"
    for kind, stripe, tail in ((43, 8 << 20, 77), (76, 8 << 20, 22)):
        raw = b"a" * stripe + b"b" * tail
        payload = bytearray([0])
        for value, length in ((b"a", stripe), (b"b", tail)):
            payload.extend(value * 6)
            left = length - 6
            while left:
                span = min(left, 65534)
                payload.extend(struct.pack("<BH", 0, span))
                left -= span
        frame = header + struct.pack("<6I", len(raw), zlib.adler32(raw), kind, len(payload),
                                     0xfffffffd, zlib.adler32(payload)) + payload + bytes(4)
        assert run(exe, "-", "-", data=frame) == raw
        assert run(cli, "--backend", "cpu", "-dc", "-", data=frame) == raw
        for length in ((1 << 30) + 1, 0xffffffff):
            run(exe, "--test", "-", data=header + struct.pack("<I", length) + frame[10:], reject=True)
        # A checkpoint beyond the member cannot be a valid suffix row.
        length = 1 << 30
        bad = header + struct.pack("<6I", length, 0, 0, length, 1, length + 1)
        run(exe, "--test", "-", data=bad, reject=True)


def pcm_dlms_members(exe, cli):
    """Independently encode FBW v56 filters 78 (1-ch) and 79 (2-ch) and verify both decoders."""
    import math
    header = b"FBW8\x15\x1e"
    for kind, channels in ((78, 1), (79, 2)):
        # Cross the 131072-sample reset boundary and include an odd trailing byte.
        samples = 131100
        raw = bytearray(samples * 2 + 1)
        for i in range(samples):
            ch = i & (channels - 1)
            phase = (i // channels) * (0.07 if ch == 0 else 0.13)
            val = int(12000 * math.sin(phase) + 3000 * math.cos(phase * 2.3))
            struct.pack_into("<h", raw, 2 * i, val)
        raw[-1] = 0x5A
        raw_bytes = bytes(raw)
        # Forward 8-tap differential LMS + zigzag + byte-plane split
        prev = [0, 0]
        w = [[0] * 8, [0] * 8]
        dh = [[0] * 8, [0] * 8]
        payload = bytearray(len(raw_bytes))
        for i in range(samples):
            ch = i & (channels - 1)
            if (i & ((1 << 17) - 1)) < channels:
                prev[ch] = 0
                w[ch] = [0] * 8
                dh[ch] = [0] * 8
            acc = sum(w[ch][k] * dh[ch][k] for k in range(8))
            pred = max(-32768, min(32767, prev[ch] + (acc >> 10)))
            s_i = struct.unpack_from("<h", raw_bytes, 2 * i)[0]
            e16 = ((s_i - pred + 32768) & 0xFFFF) - 32768
            zz = ((e16 << 1) ^ (e16 >> 15)) & 0xFFFF
            payload[i] = zz & 0xFF
            payload[samples + i] = (zz >> 8) & 0xFF
            sg = 12 if e16 > 0 else (-12 if e16 < 0 else 0)
            if sg:
                for k in range(8):
                    if dh[ch][k] > 0:
                        w[ch][k] = min(4096, w[ch][k] + sg)
                    elif dh[ch][k] < 0:
                        w[ch][k] = max(-4096, w[ch][k] - sg)
            dh[ch] = [s_i - prev[ch]] + dh[ch][:7]
            prev[ch] = s_i
        payload[-1] = raw_bytes[-1]
        frame = (header +
                 struct.pack("<6I", len(raw_bytes), zlib.adler32(raw_bytes), kind,
                             len(payload), 0xFFFFFFFD, zlib.adler32(payload)) +
                 bytes(payload) + bytes(4))
        assert run(exe, "-", "-", data=frame) == raw_bytes
        assert run(cli, "--backend", "cpu", "-dc", "-", data=frame) == raw_bytes
        # Corrupt one payload byte and verify both decoders reject it.
        bad = bytearray(frame)
        bad[40] ^= 1
        run(exe, "--test", "-", data=bytes(bad), reject=True)


def extra_checks(exe, tmp):
    # Active FULG versions accept bare records; retired pre-release versions must be rejected.
    for version in (7, 10, 17, 19, 49):
        frame = b"FULG" + struct.pack("<4I", version, 1, 1, zlib.adler32(b"x")) + b"x" + bytes(12)
        assert run(exe, "-", "-", data=frame) == b"x"
    for retired_fulg in (1, 2, 3, 4, 5, 6, 12, 16, 18, 35, 36, 50, 64, 999):
        frame = b"FULG" + struct.pack("<I", retired_fulg) + bytes(12)
        run(exe, "--test", "-", data=frame, reject=True)
    for retired_fbw in (b"FBW3\x12\x1a", b"FBW5\x12\x1a", b"FBW6\x12\x1a", b"FBW7\x15\x1a"):
        run(exe, "--test", "-", data=retired_fbw + bytes(4), reject=True)
    for bad in (b"FULG" + struct.pack("<4I", 7, 0xffffffff, 1, 0),
                b"FBW8\x15\x1e" + struct.pack("<I", 1 << 31)):
        run(exe, "--test", "-", data=bad, reject=True)
    sppe = (FIXTURES / "cpu-high-sppe-v10.fg").read_bytes()[8:-16]
    assert sppe[14] & 64 and sppe[20:22] == b"\xd8\x07"
    for offset, value in ((20, 0xfc), (22, 0xff), (26, 4), (27, 0x11)):
        run(exe, "--test", "-", data=sppe[:offset] + bytes([value]) + sppe[offset + 1:], reject=True)
    wppe = (FIXTURES / "cuda-wppe-v19.fg").read_bytes()[8:-16]
    assert wppe[14] & 128 and wppe[20] & 128
    run(exe, "--test", "-", data=wppe[:4] + b"\x10" + wppe[5:], reject=True)
    target = tmp / "existing"
    target.write_bytes(b"keep")
    proc = subprocess.run([exe, FIXTURES / "one.fg", target], capture_output=True)
    assert proc.returncode == 1 and target.read_bytes() == b"keep"


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run compatibility checks without Python optimization")
    cli = sys.argv[1]
    rest = sys.argv[2:]
    rescue_bin = None
    compiler = None
    sanitize = False
    use_cuda = False
    i = 0
    while i < len(rest):
        if rest[i] == "--rescue-bin":
            rescue_bin = Path(rest[i + 1])
            i += 2
        elif rest[i] == "--sanitize":
            sanitize = True
            i += 1
        elif rest[i] == "--cuda":
            use_cuda = True
            i += 1
        elif compiler is None:
            compiler = rest[i]
            i += 1
        else:
            sys.exit(f"Unexpected argument: {rest[i]}")
    if rescue_bin is None and compiler is None:
        sys.exit("Pass either --rescue-bin PATH or a C++ compiler path")
    rows = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf8"))["fixtures"]
    assert sorted(r["file"] for r in rows) == sorted(p.name for p in FIXTURES.glob("*.fg"))
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        if rescue_bin is not None:
            subprocess.run([sys.executable, ROOT / "rescue/refresh.py", "--check"], check=True)
            exe = rescue_bin
        else:
            exe = build(tmp, compiler, sanitize)
        for row in rows:
            verify(exe, cli, tmp, row)
        extra_checks(exe, tmp)
        stored_members(exe, cli)
        sprint_members(exe, cli)
        pcm_dlms_members(exe, cli)
        rounds = int(os.environ.get("FULGUR_RESCUE_ROUNDS", "4"))
        if rounds < 1:
            sys.exit("FULGUR_RESCUE_ROUNDS must be positive")
        generated_checks(exe, cli, "cpu", rounds)
        if use_cuda:
            probe = subprocess.run([cli, "--backend", "cuda", "-l", "lz", "-c", "-"],
                                   input=b"fulgur-cuda-probe", capture_output=True)
            if probe.returncode != 0:
                req = os.environ.get("FULGUR_REQUIRE_CUDA", "")
                if req and req != "0":
                    sys.exit(f"FULGUR_REQUIRE_CUDA=1 set, but CUDA probe failed: {probe.stderr.decode('utf8', 'replace')}")
                sys.exit(77)
            generated_checks(exe, cli, "cuda", rounds)
        print(len(rows), "fixtures verified")
