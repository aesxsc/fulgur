"""Exercise tar/PAX archive CLI and its native Windows extraction boundary."""
import io
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

EXE = Path(sys.argv[1]).resolve()
DECODER = Path(sys.argv[2]).resolve()


def call(*args, exe=EXE, ok=True, data=None):
    p = subprocess.run([exe, *args], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if (p.returncode == 0) != ok:
        raise AssertionError((args, p.returncode, p.stdout, p.stderr))
    return p.stdout


def wrap_tar(root, member, body=b"bad"):
    payload = root / "untrusted.tar"
    with tarfile.open(payload, "w", format=tarfile.PAX_FORMAT) as out:
        member.size = len(body)
        out.addfile(member, io.BytesIO(body))
    packed = root / "untrusted.tar.fg"
    call("-f", "-o", packed, payload)
    packed.write_bytes(b"FGAR\x01\0\0\0" + packed.read_bytes())
    return packed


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
