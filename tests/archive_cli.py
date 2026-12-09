"""Exercise tar/PAX archives and atomic directory extraction."""
import io
import ctypes
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib

EXE = Path(sys.argv[1]).resolve()
DECODER = Path(sys.argv[2]).resolve()
ENCODER_ARGS = sys.argv[3:]


def call(*args, exe=None, ok=True, data=None):
    command = [EXE, *ENCODER_ARGS, *args] if exe is None else [exe, *args]
    p = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if (p.returncode == 0) != ok:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p.stdout


def wrap_tar_bytes(root, data):
    payload = root / "untrusted.tar"
    payload.write_bytes(data)
    packed = root / "untrusted.tar.fg"
    call("-f", "-o", packed, payload)
    packed.write_bytes(b"FGAR\x01\0\0\0" + packed.read_bytes())
    return packed


def wrap_tar(root, member, body=b"bad"):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w", format=tarfile.PAX_FORMAT) as out:
        member.size = len(body)
        out.addfile(member, io.BytesIO(body))
    return wrap_tar_bytes(root, payload.getvalue())


def main(root):
    tree = root / "données 漢字"
    nested = tree / "空 dir" / "nested"
    nested.mkdir(parents=True)
    deep = nested.joinpath(*("level" for _ in range(16)))
    deep.mkdir(parents=True)
    source = tree / "café.txt"
    body = b"test payload\n" * 12000
    source.write_bytes(body)
    timestamp = 1700000000
    os.utime(source, (timestamp, timestamp))
    os.utime(nested, (timestamp, timestamp))
    extra = root / "extra.txt"
    extra.write_text("second source\n")
    packed = root / "pack.tar.fg"

    call("-a", "-o", packed, tree, extra)
    expected_version = os.environ.get("FG_TEST_ARCHIVE_VERSION")
    if expected_version:
        with packed.open("rb") as archive:
            assert archive.read(16) == b"FGAR\x01\x00\x00\x00FULG" + struct.pack("<I", int(expected_version))
    listing = call("--list", packed, exe=DECODER)
    assert "café.txt" in listing.decode("utf-8") and b"extra.txt" in listing
    call("-t", packed, exe=DECODER)
    call("-t", "-", exe=DECODER, data=packed.read_bytes())
    restored = root / "restored"
    call("-x", "-o", restored, packed, exe=DECODER)
    assert (restored / tree.name / "空 dir" / "nested").is_dir()
    assert (restored / tree.name / deep.relative_to(tree)).is_dir()
    assert abs((restored / tree.name / nested.relative_to(tree)).stat().st_mtime - timestamp) < 2
    copied = restored / tree.name / source.name
    assert copied.read_bytes() == source.read_bytes() == body
    assert abs(copied.stat().st_mtime - timestamp) < 2
    assert (restored / extra.name).read_bytes() == extra.read_bytes()
    call("-x", "-o", restored, packed, exe=DECODER, ok=False)
    assert copied.read_bytes() == body
    call("-a", "-o", tree / "inside.fg", tree, ok=False)
    assert not (tree / "inside.fg").exists()
    call(tree)
    automatic = tree.with_name(tree.name + ".tar.fg")
    implicit = root / "implicit"
    call("-d", "-o", implicit, automatic, exe=DECODER)
    assert (implicit / tree.name / source.name).read_bytes() == body

    # Use an external tar creator plus the existing stream-compression path
    # to exercise an untrusted archive even when our tar writer rejects it.
    bad_dest = root / "bad"
    for name in ("../escaped", "/escaped", "C:/escaped", "dir/../../escaped",
                 "ok:stream", "CON.txt", "LPT¹.txt", "bad\\path", "foo."):
        arc = wrap_tar(root, tarfile.TarInfo(name))
        call("-x", "-o", bad_dest, arc, exe=DECODER, ok=False)
        assert not bad_dest.exists() and not (root / "escaped").exists()
    for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE):
        entry = tarfile.TarInfo("special")
        entry.type, entry.linkname = kind, "../escaped"
        arc = wrap_tar(root, entry, b"")
        call("-x", "-o", bad_dest, arc, exe=DECODER, ok=False)
        assert not bad_dest.exists()

    # The tar reader can fetch an entire record before checking the two end blocks.
    # The inner Fulgur stream is valid for every case, including the malformed tar tails.
    entry = tarfile.TarInfo("one")
    entry.size = 3
    tar_head = entry.tobuf() + b"one" + bytes(509)
    call("-t", wrap_tar_bytes(root, tar_head + bytes(2048)), exe=DECODER)
    for tail in (b"", bytes(512), bytes(1024) + b"trailing data", bytes(160 * 1024) + b"trailing data"):
        arc = wrap_tar_bytes(root, tar_head + tail)
        call("-t", arc, exe=DECODER, ok=False)
        call("-x", "-o", bad_dest, arc, exe=DECODER, ok=False)
        assert not bad_dest.exists()

    # Pause at stdin after staging is created and race publication with a new directory.
    racing = root / "racing"
    proc = subprocess.Popen([DECODER, "-x", "-o", racing, "-"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 10
        while not list(root.glob(".fulgur-extract-*.tmp")):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        racing.mkdir()
        stdout, stderr = proc.communicate(packed.read_bytes(), timeout=10)
        assert proc.returncode != 0, (stdout, stderr)
        assert racing.is_dir() and not list(racing.iterdir())
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    broken = root / "truncated.fg"
    broken.write_bytes(packed.read_bytes()[:-9])
    call("-x", "-o", bad_dest, broken, exe=DECODER, ok=False)
    assert not bad_dest.exists()
    call("-t", broken, exe=DECODER, ok=False)
    assert not list(root.glob(".fulgur-*.tmp"))

    can_interrupt = os.name != "nt" or ctypes.windll.kernel32.GetConsoleCP() != 0
    if can_interrupt:
        # Block on a partial archive stream, then interrupt and close the pipe.
        group = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        proc = subprocess.Popen([DECODER, "-x", "-o", bad_dest, "-"],
                                stdin=subprocess.PIPE, creationflags=group)
        proc.stdin.write(packed.read_bytes()[:100])
        proc.stdin.flush()
        time.sleep(0.15)
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        proc.stdin.close()
        assert proc.wait(timeout=10) == 130 and not bad_dest.exists()
        assert not list(root.glob(".fulgur-*.tmp"))
    else:
        print("Native console interrupt check skipped because this process has no console.")


with tempfile.TemporaryDirectory() as workspace:
    main(Path(workspace))

# Independently authored FBW members cross the stream buffer growth threshold.
fbw = b"FBW\x33\x12\x1a"
raw = bytes(range(256)) * 1300
member = struct.pack("<III", len(raw), 0xFFFFFFFD, zlib.adler32(raw)) + raw
assert call("-d", "-c", "-", exe=DECODER, data=fbw + member + bytes(4)) == raw
for header in (struct.pack("<III", 1 << 26, 0xFFFFFFFD, 0),
               struct.pack("<III", (1 << 18) + 1, 1, (1 << 18) + 2)):
    call("-d", "-c", "-", exe=DECODER, data=fbw + header, ok=False)
