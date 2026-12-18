"""Build from an isolated recovery kit and exercise immutable wire examples."""
import hashlib
import io
import json
import os
from pathlib import Path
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


def mutations(a, row):
    for end in (0, 1, 8, len(a) // 2, len(a) - 1):
        yield a[:end]
    base = 8 * (row["checked"] + row["is_tar"])
    # Header, body, then digest (or the terminator of a bare frame).
    for offset in (0, base + (20 if row["magic"] == "FULG" else 10), len(a) - 1):
        yield a[:offset] + bytes([a[offset] ^ 1]) + a[offset + 1:]
    yield a + a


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


def extra_checks(exe, tmp):
    # Bare records exercise validation even without an outer checksum.
    for version in (1, 2, 3, 4, 5, 6, 35, 36, 49, 50):
        frame = b"FULG" + struct.pack("<4I", version, 1, 1, zlib.adler32(b"x")) + b"x" + bytes(12)
        assert run(exe, "-", "-", data=frame) == b"x"
    for bad in (b"FULG" + struct.pack("<4I", 7, 0xffffffff, 1, 0),
                b"FBW6\x12\x1a" + struct.pack("<I", 1 << 31),
                b"FULG" + struct.pack("<I", 999) + bytes(12)):
        run(exe, "--test", "-", data=bad, reject=True)
    sppe = (FIXTURES / "cpu-high-sppe.fg").read_bytes()[8:-16]
    assert sppe[14] & 64 and sppe[20:22] == b"\xd8\x07"
    for offset, value in ((20, 0xfc), (22, 0xff), (26, 4), (27, 0x11)):
        run(exe, "--test", "-", data=sppe[:offset] + bytes([value]) + sppe[offset+1:], reject=True)
    wppe = (FIXTURES / "cuda-wppe.fg").read_bytes()[8:-16]
    assert wppe[14] & 128 and wppe[20] & 128
    run(exe, "--test", "-", data=wppe[:4] + b"\x10" + wppe[5:], reject=True)
    # Incomplete shared table span and invalid literal-model mask.
    group = (FIXTURES / "shared-12.fg").read_bytes()
    for header in (b"\x03\x71", b"\x02\x80"):
        run(exe, "--test", "-", data=group[:20] + header + group[22:], reject=True)
    target = tmp / "existing"
    target.write_bytes(b"keep")
    proc = subprocess.run([exe, FIXTURES / "one.fg", target], capture_output=True)
    assert proc.returncode == 1 and target.read_bytes() == b"keep"


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run compatibility checks without Python optimization")
    rows = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf8"))["fixtures"]
    assert sorted(r["file"] for r in rows) == sorted(p.name for p in FIXTURES.glob("*.fg"))
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        exe = build(tmp, sys.argv[2], "--sanitize" in sys.argv)
        for row in rows:
            verify(exe, sys.argv[1], tmp, row)
        extra_checks(exe, tmp)
        print(len(rows), "fixtures verified")
