"""Exercise tar/PAX archives and atomic directory extraction."""
import errno
import hashlib
import io
import json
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


def wrap_tar_bytes(root, data, *options):
    payload = root / "untrusted.tar"
    payload.write_bytes(data)
    packed = root / "untrusted.tar.fg"
    call(*options, "-f", "-o", packed, payload)
    packed.write_bytes(b"FGAR\x01\0\0\0" + packed.read_bytes())
    return packed


def wrap_tar(root, member, body=b"bad"):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w", format=tarfile.PAX_FORMAT) as out:
        member.size = len(body)
        out.addfile(member, io.BytesIO(body))
    return wrap_tar_bytes(root, payload.getvalue())


def check_interrupts(root, packed, listing_archive):
    if os.name == "nt" and ctypes.windll.kernel32.GetConsoleCP() == 0:
        # Detached test runners need a console to send a targeted Ctrl+Break.
        assert ENCODER_ARGS[:1] != ["--interrupt-only"], "cannot create a test console"
        startup = subprocess.STARTUPINFO()
        startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        child = subprocess.run([sys.executable, __file__, EXE, DECODER,
                                "--interrupt-only", root, packed, listing_archive],
                               creationflags=subprocess.CREATE_NEW_CONSOLE,
                               startupinfo=startup, capture_output=True, timeout=30)
        assert child.returncode == 0, (child.stdout, child.stderr)
        return

    destination = root / "bad"
    existing = root / "extra.txt"
    original = existing.read_bytes()
    archive = packed.read_bytes()
    prefix = archive[:20]
    group = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    interrupt = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT
    replace = interrupt if os.name == "nt" else signal.SIGTERM
    cases = ((["-x", "-o", destination], prefix, interrupt, 130),
             (["-d", "-f", "-o", existing], prefix[8:], replace, 130 if os.name == "nt" else 143))
    for args, data, stop, status in cases:
        proc = subprocess.Popen([DECODER, *args, "-"], stdin=subprocess.PIPE,
                                stderr=subprocess.PIPE, creationflags=group)
        try:
            proc.stdin.write(data)
            proc.stdin.flush()
            deadline = time.monotonic() + 10
            while not list(root.glob(".fulgur-*.tmp")):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            proc.send_signal(stop)
            assert proc.wait(timeout=10) == status  # The writer must stay open through exit.
            diagnostic = proc.stderr.read()
            assert b"interrupted" in diagnostic, diagnostic
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdin.close()
            proc.wait(timeout=10)
            proc.stderr.close()
        assert not destination.exists()
        assert existing.read_bytes() == original
        assert not list(root.glob(".fulgur-*.tmp"))

    if os.name == "nt":
        import msvcrt

        raw = root / "interrupted-stdout.fg"
        raw.write_bytes(archive[8:])  # The decoded tar exceeds the anonymous pipe capacity.
        for args in (["-d", "-c", raw], ["--list", listing_archive]):
            with subprocess.Popen([DECODER, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  creationflags=group) as proc:
                pipe = ctypes.c_void_p(msvcrt.get_osfhandle(proc.stdout.fileno()))
                capacity = ctypes.c_ulong()
                available = ctypes.c_ulong()
                try:
                    assert ctypes.windll.kernel32.GetNamedPipeInfo(
                        pipe, None, ctypes.byref(capacity), None, None) and capacity.value
                    deadline = time.monotonic() + 10
                    while available.value < capacity.value:
                        assert proc.poll() is None and time.monotonic() < deadline
                        assert ctypes.windll.kernel32.PeekNamedPipe(
                            pipe, None, 0, None, ctypes.byref(available), None)
                        time.sleep(0.01)
                    proc.send_signal(interrupt)
                    assert proc.wait(timeout=10) == 130  # Keep the reader open without draining it.
                    stderr = proc.stderr.read()
                    assert b"interrupted" in stderr, stderr
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=10)
    elif sys.platform.startswith("linux"):
        import array
        import fcntl
        import termios

        if Path("/proc/self/task").is_dir():
            # Wait for the tar worker before interrupting a blocked stdin read.
            for args in (("--test",), ("--extract", "-o", destination)):
                for stop in (signal.SIGINT, signal.SIGTERM):
                    with subprocess.Popen([DECODER, *args, "-"], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                        try:
                            proc.stdin.write(prefix[:8])
                            proc.stdin.flush()
                            tasks = Path(f"/proc/{proc.pid}/task")
                            pending = array.array("i", [len(prefix[:8])])
                            deadline = time.monotonic() + 10
                            while pending[0] > 0 or len(list(tasks.iterdir())) < 2:
                                assert proc.poll() is None and time.monotonic() < deadline
                                fcntl.ioctl(proc.stdin, termios.FIONREAD, pending)
                                time.sleep(0.01)
                            # Allow the worker thread to enter its blocking read after the
                            # header bytes are consumed (important under user-mode emulation
                            # where extra host threads exist before main() installs handlers).
                            time.sleep(0.05)
                            proc.send_signal(stop)
                            rc = proc.wait(timeout=10)
                            assert rc == 128 + stop, (args, stop, rc, proc.stderr.read())
                            assert b"interrupted" in proc.stderr.read()
                            assert proc.stdout.read() == b""
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                    assert not destination.exists()
                    assert not list(root.glob(".fulgur-extract-*.tmp"))

        if hasattr(fcntl, "F_GETPIPE_SZ"):
            for stop in (signal.SIGINT, signal.SIGTERM):
                with subprocess.Popen([DECODER, "--list", listing_archive], stdout=subprocess.PIPE) as proc:
                    capacity = fcntl.fcntl(proc.stdout, fcntl.F_GETPIPE_SZ)
                    available = array.array("i", [0])
                    try:
                        deadline = time.monotonic() + 10
                        while available[0] < capacity:
                            assert proc.poll() is None and time.monotonic() < deadline
                            # musl uses writev. A partially occupied pipe can block
                            # another atomic write before all bytes are occupied.
                            tasks = Path(f"/proc/{proc.pid}/task")
                            if available[0] and any("pipe_write" in wait.read_text()
                                                    for wait in tasks.glob("*/wchan")):
                                break
                            fcntl.ioctl(proc.stdout, termios.FIONREAD, available)
                            time.sleep(0.01)
                        proc.send_signal(stop)
                        assert proc.wait(timeout=10) == 128 + stop
                    finally:
                        if proc.poll() is None:
                            proc.kill()


def check_source_change(root, archive):
    tree = root / "changing-tree"
    tree.mkdir(exist_ok=True)
    source = tree / "changing.bin"
    with source.open("wb") as stream:
        for _ in range(32):
            stream.write(os.urandom(1 << 20))
    original = source.stat()
    inputs = ["-a", tree] if archive else [source]
    with subprocess.Popen([EXE, "--backend", "cpu", "-q", "-c", *inputs],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            wchan = Path(f"/proc/{proc.pid}/wchan")
            deadline = time.monotonic() + 10
            while "pipe_write" not in wchan.read_text():
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            # Compression has read the first part and is blocked on stdout.
            descriptors = Path(f"/proc/{proc.pid}/fd")
            resolved_source = source.resolve()
            assert any(fd.resolve() == resolved_source for fd in descriptors.iterdir())
            with source.open("r+b") as stream:
                stream.seek(-1, os.SEEK_END)
                last_byte = stream.read(1)[0]
                stream.seek(-1, os.SEEK_END)
                stream.write(bytes([last_byte ^ 1]))
            os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
            assert source.stat().st_ctime_ns != original.st_ctime_ns
            _, stderr = proc.communicate(timeout=30)
            assert proc.returncode == 1 and b"changed during compression" in stderr, (proc.returncode, stderr)
            assert b"changing.bin" in stderr, stderr
        finally:
            if proc.poll() is None:
                proc.kill()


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
    if os.name == "posix":
        source.chmod(0o444)
        nested.chmod(0o555)
        link = tree / "symbolic-link"
        link.symlink_to(source.name)
        try:
            failure = subprocess.run([EXE, *ENCODER_ARGS, "-a", "-o", packed, tree], capture_output=True)
            assert failure.returncode == 1 and b"symbolic-link" in failure.stderr, failure.stderr
            assert not packed.exists() and not list(root.glob(".fulgur-*.tmp"))
        finally:
            link.unlink()

    for args, diagnostic in (
        (("--archive", "--decompress", packed), b"--archive requires compression"),
        (("--archive", tree, extra), b"requires -o PATH or -c"),
        (("--archive", "-c", "-"), b"--archive requires file or directory paths"),
        (("--list", "-o", packed, packed), b"Omit -c and -o"),
        (("--extract", "-c", packed), b"Use -o DIRECTORY"),
        (("--extract", "-o", "-", packed), b"Use -o DIRECTORY"),
        (("--extract", "-"), b"extracting from standard input requires -o DIRECTORY"),
    ):
        failure = subprocess.run([DECODER, *args], input=b"", capture_output=True)
        assert failure.returncode == 2 and failure.stdout == b"", (args, failure)
        assert diagnostic in failure.stderr, (args, failure.stderr)
    assert not packed.exists() and extra.read_text() == "second source\n"

    compressed_file = call("-c", extra)
    call("--test", "-", exe=DECODER, data=compressed_file)
    for args in (("--list", "-"), ("--extract", "-o", root / "not-a-directory-archive", "-")):
        failure = subprocess.run([DECODER, *args], input=compressed_file, capture_output=True)
        assert failure.returncode == 1 and failure.stdout == b"", (args, failure)
        assert b"expected a Fulgur directory archive" in failure.stderr, failure.stderr
    assert not (root / "not-a-directory-archive").exists()

    # Exercise the default preset and automatic small-archive probe even when
    # the rest of this suite uses explicit encoder options.
    small = root / "small.tar.fg"
    automatic = json.loads(call("--json", "-a", "-o", small, tree, extra, exe=EXE))
    assert automatic["backend"] == "cpu", automatic
    call("--test", small, exe=DECODER)
    dc_fail = subprocess.run([DECODER, "-d", "-c", small], capture_output=True)
    assert dc_fail.returncode == 1 and dc_fail.stdout == b"", dc_fail
    assert b"directory archive" in dc_fail.stderr, dc_fail.stderr

    report = json.loads(call("--json", "-a", "-o", packed, tree, extra))
    assert report["action"] == "archive" and report["stored_pct"] == report["ratio_pct"]
    assert packed.read_bytes()[8:12] == b"FGIC"
    for flag in ("--stream-checksum", "--no-stream-checksum"):
        for action in ("--list", "--extract"):
            result = subprocess.run([DECODER, action, flag, packed], capture_output=True)
            assert result.returncode == 2 and b"require compression" in result.stderr
    if os.name == "posix":
        assert packed.stat().st_mode & 0o077 == 0
    expected_version = os.environ.get("FG_TEST_ARCHIVE_VERSION")
    if expected_version:
        with packed.open("rb") as archive:
            assert archive.read(24)[16:] == b"FULG" + struct.pack("<I", int(expected_version))
    listing = call("--list", packed, exe=DECODER)
    assert "café.txt" in listing.decode("utf-8") and b"extra.txt" in listing
    call("-t", packed, exe=DECODER)
    assert call("--list", "-", packed, exe=DECODER, data=packed.read_bytes()) == listing * 2
    failure = subprocess.run([DECODER, "--list", "-", "-"], input=packed.read_bytes(), capture_output=True)
    assert failure.returncode == 2 and not failure.stdout, failure
    assert b"standard input may be specified only once" in failure.stderr
    call("-t", "-", exe=DECODER, data=packed.read_bytes())
    piped = root / "piped"
    call("-x", "-o", piped, "-", exe=DECODER, data=packed.read_bytes())
    assert (piped / tree.name / source.name).read_bytes() == body
    restored = root / "restored"
    call("-x", "-o", restored, packed, exe=DECODER)
    assert (restored / tree.name / "空 dir" / "nested").is_dir()
    assert (restored / tree.name / deep.relative_to(tree)).is_dir()
    assert abs((restored / tree.name / nested.relative_to(tree)).stat().st_mtime - timestamp) < 2
    copied = restored / tree.name / source.name
    assert copied.read_bytes() == source.read_bytes() == body
    assert abs(copied.stat().st_mtime - timestamp) < 2
    if os.name == "posix":
        assert copied.stat().st_mode & 0o777 == 0o444
        assert (restored / tree.name / nested.relative_to(tree)).stat().st_mode & 0o777 == 0o755
    assert (restored / extra.name).read_bytes() == extra.read_bytes()
    call("-x", "-o", restored, packed, exe=DECODER, ok=False)
    assert copied.read_bytes() == body
    call("-a", "-o", tree / "inside.fg", tree, ok=False)
    assert not (tree / "inside.fg").exists()
    if os.name != "nt":
        # --force replaces the link itself, so a link to an external path
        # still places the archive inside the input tree.
        inside_link = tree / "inside-link.fg"
        outside_file = root / "outside-file"
        outside_file.write_bytes(b"untouched")
        inside_link.symlink_to(outside_file)
        failure = subprocess.run([EXE, *ENCODER_ARGS, "-a", "-f", "-o", inside_link, tree],
                                 capture_output=True)
        assert failure.returncode == 1 and b"archive output is inside an input path" in failure.stderr
        assert inside_link.is_symlink() and outside_file.read_bytes() == b"untouched"
        assert not list(tree.glob(".fulgur-*.tmp"))
        inside_link.unlink()
    automatic = tree.with_name(tree.name + ".tar.fg")
    call("--rm", tree, ok=False)
    assert source.read_bytes() == body and not automatic.exists()
    call(tree)
    implicit = root / "implicit"
    call("-d", "--rm", "-o", implicit, automatic, exe=DECODER, ok=False)
    assert automatic.is_file() and not implicit.exists()
    call("-d", "-o", implicit, automatic, exe=DECODER)
    assert (implicit / tree.name / source.name).read_bytes() == body

    if os.name != "nt":
        # Reject a late member while the TAR writer is filling a borrowed codec span.
        forbidden = root / "bad:name"
        forbidden.write_bytes(b"forbidden")
        protected = root / "protected.fga"
        protected.write_bytes(b"existing")
        failure = subprocess.run(
            [EXE, *ENCODER_ARGS, "-f", "-a", "-o", protected, tree, forbidden],
            capture_output=True, timeout=10,
        )
        assert failure.returncode != 0 and b"unsafe archive pathname" in failure.stderr
        assert protected.read_bytes() == b"existing"
        assert not list(root.glob(".fulgur-*.tmp"))

    checked = root / "checked.tar.fg"
    # Exercise buffered input through the handoff from -d to extraction.
    large = root / "large.bin"
    large.write_bytes(hashlib.shake_128(b"archive handoff").digest((2 << 20) + 37))
    call("--stream-checksum", "-a", "-o", checked, tree, extra, large)
    assert checked.stat().st_size > 2 << 20
    checked_data = checked.read_bytes()
    assert checked_data[:12] == b"FGAR\x01\0\0\0FGIC"
    call("--test", checked, exe=EXE)
    assert b"extra.txt" in call("--list", checked, exe=EXE)
    checked_output = root / "checked-output"
    call("-d", "-o", checked_output, checked, exe=EXE)
    assert (checked_output / tree.name / source.name).read_bytes() == body
    assert (checked_output / large.name).read_bytes() == large.read_bytes()
    checked.write_bytes(checked_data[:-1] + bytes([checked_data[-1] ^ 1]))
    for operation in ("--list", "--test"):
        call(operation, checked, exe=EXE, ok=False)
    rejected = root / "rejected-checksum"
    call("-x", "-o", rejected, checked, exe=EXE, ok=False)
    assert not rejected.exists() and not list(root.glob(".fulgur-*.tmp"))

    # Use an external tar creator plus the existing stream-compression path
    # to exercise an untrusted archive even when our tar writer rejects it.
    bad_dest = root / "bad"
    duplicate = io.BytesIO()
    with tarfile.open(fileobj=duplicate, mode="w", format=tarfile.PAX_FORMAT) as tar:
        entry = tarfile.TarInfo("report.txt")
        entry.size = 3
        for data in (b"one", b"two"):
            tar.addfile(entry, io.BytesIO(data))
    arc = wrap_tar_bytes(root, duplicate.getvalue(), "--stream-checksum")
    assert call("--test", arc, exe=DECODER) == b""
    failure = subprocess.run([DECODER, "-x", "-o", bad_dest, arc], capture_output=True)
    assert failure.returncode == 1 and b"previous path: report.txt" in failure.stderr, failure.stderr
    assert not bad_dest.exists() and not list(root.glob(".fulgur-*.tmp"))

    # Tar members can precede their directory headers or omit them altogether.
    implicit_tar = io.BytesIO()
    with tarfile.open(fileobj=implicit_tar, mode="w", format=tarfile.PAX_FORMAT) as tar:
        leaf = tarfile.TarInfo("late/deep/file.txt")
        leaf_data = b"implicit parent"
        leaf.size = len(leaf_data)
        tar.addfile(leaf, io.BytesIO(leaf_data))
        directory = tarfile.TarInfo("late")
        directory.type = tarfile.DIRTYPE
        directory.mtime = timestamp
        tar.addfile(directory)
    arc = wrap_tar_bytes(root, implicit_tar.getvalue())
    reordered = root / "implicit-parents"
    call("-x", "-o", reordered, arc, exe=DECODER)
    assert (reordered / "late/deep/file.txt").read_bytes() == leaf_data
    assert int((reordered / "late").stat().st_mtime) == timestamp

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
    for destination, diagnostic in (
        (root, b"extraction destination exists"),
        (root / "missing-parent" / "restored", b"missing-parent: extraction requires an existing"),
    ):
        failure = subprocess.run([DECODER, "-x", "--force", "-o", destination, packed], capture_output=True)
        assert failure.returncode == 1 and diagnostic in failure.stderr, failure.stderr
    failure = subprocess.run([DECODER, "-t", root / "missing.fg"], capture_output=True)
    assert failure.returncode == 1 and b"missing.fg: cannot open input:" in failure.stderr, failure.stderr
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
        assert b"racing: cannot publish extraction destination:" in stderr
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

    unchecked = root / "unchecked.tar.fg"
    call("--no-stream-checksum", "-a", "-o", unchecked, tree, extra)
    call("--test", unchecked, exe=DECODER)
    corrupted = bytearray(unchecked.read_bytes())
    assert corrupted[8:12] == b"FULG"
    corrupted[24] ^= 1  # First FULG record's checksum after the wrapper and stream header.
    damaged = root / "checksum.tar.fg"
    damaged.write_bytes(corrupted)
    for operation in ("--list", "-t"):
        call(operation, damaged, exe=DECODER, ok=False)
    call("-x", "-o", bad_dest, damaged, exe=DECODER, ok=False)
    assert not bad_dest.exists()
    damaged.write_bytes(corrupted[8:])
    call("-d", "-f", "-o", extra, damaged, exe=DECODER, ok=False)
    assert extra.read_text() == "second source\n"
    assert not list(root.glob(".fulgur-*.tmp"))

    listing_source = io.BytesIO()
    with tarfile.open(fileobj=listing_source, mode="w") as tar:
        # Each rendered line is 64 bytes, which divides a Windows pipe page.
        for number in range(2048):
            tar.addfile(tarfile.TarInfo(f"{number:050d}"))
    listing_archive = wrap_tar_bytes(root, listing_source.getvalue())
    if Path("/dev/full").exists():
        with open("/dev/full", "wb") as full:
            failure = subprocess.run([DECODER, "--list", listing_archive], stdout=full,
                                     stderr=subprocess.PIPE, timeout=10)
        assert failure.returncode == 1 and b"cannot write archive listing:" in failure.stderr, failure.stderr
    if sys.platform.startswith("linux"):
        reader, writer = os.pipe()
        os.close(reader)
        with os.fdopen(writer, "wb") as closed_pipe:
            failure = subprocess.run([DECODER, "--list", listing_archive], stdout=closed_pipe,
                                     stderr=subprocess.PIPE, timeout=10)
        assert failure.returncode == 1 and b"cannot write archive listing:" in failure.stderr, failure.stderr

        import resource

        def limit_output_file():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))

        limited = root / "limited"
        failure = subprocess.run([DECODER, "-x", "-o", limited, packed], capture_output=True,
                                 env={**os.environ, "LC_ALL": "C"},
                                 preexec_fn=limit_output_file, timeout=10)
        assert failure.returncode == 1 and failure.stdout == b"", failure
        assert b"limited:" in failure.stderr and b"File too large" in failure.stderr, failure.stderr
        assert not limited.exists() and not list(root.glob(".fulgur-*.tmp"))

        close_fault = os.environ.get("FG_TEST_FILE_FAULT")
        if close_fault and Path("/proc/self/fd").is_dir():
            failed_close = root / "failed-close"
            env = {**os.environ, "FG_FAULT_MEMBER_CLOSE": "1"}
            # An ASan shared runtime can follow the shim in the link map.
            env["ASAN_OPTIONS"] = env.get("ASAN_OPTIONS", "") + ":verify_asan_link_order=0"
            # The dynamic linker splits LD_PRELOAD on spaces and colons in paths.
            with open(close_fault, "rb") as shim:
                fd = shim.fileno()
                env["LD_PRELOAD"] = f"{env.get('LD_PRELOAD', '')} /proc/self/fd/{fd}".strip()
                failure = subprocess.run([DECODER, "-x", "-o", failed_close, packed],
                                         capture_output=True, env=env, pass_fds=(fd,), timeout=10)
            assert failure.returncode == 1 and failure.stdout == b"", failure
            expected_eio = f"cannot close archive member extra.txt: {os.strerror(errno.EIO)}".encode()
            assert expected_eio in failure.stderr, failure.stderr
            assert not failed_close.exists() and not list(root.glob(".fulgur-*.tmp"))
    check_interrupts(root, packed, listing_archive)
    if sys.platform.startswith("linux") and Path("/proc/self/fd").is_dir():
        check_source_change(root, archive=True)
        check_source_change(root, archive=False)

    # Everyday archive features: --info, --list -v/--json, --include/--exclude,
    # --strip-components, -O/--to-stdout, opt-in --symlinks, -L/--dereference.
    fgar_info = json.loads(call("--info", "--json", packed, exe=DECODER).decode("utf-8"))
    assert fgar_info["format"] == "FGAR" and fgar_info["version"] == 1
    assert fgar_info["decoded_bytes"] > 0 and fgar_info["checked"]
    assert fgar_info["stored_pct"] == report["stored_pct"]
    version = struct.unpack_from("<I", packed.read_bytes(), 20)[0]
    assert fgar_info["inner_format"] == "FULG" and fgar_info["inner_version"] == version
    assert f"FGAR v1 (FULG v{version}) (checked)" in call("--info", packed, exe=DECODER).decode()

    verbose_list = call("--list", "-v", packed, exe=DECODER).decode("utf-8")
    assert "café.txt" in verbose_list and ("-r--r--r--" in verbose_list or "-rw" in verbose_list)
    json_list = json.loads(call("--list", "--json", packed, exe=DECODER).decode("utf-8"))
    assert json_list["action"] == "list" and json_list["total_members"] >= 3
    assert any(m["path"].endswith("café.txt") for m in json_list["members"])

    # --include / --exclude on create, list, extract
    filt_tree = root / "filt"
    (filt_tree / "src").mkdir(parents=True)
    (filt_tree / "build").mkdir()
    (filt_tree / "src" / "keep.c").write_bytes(b"int main(){return 0;}\n")
    (filt_tree / "src" / "skip.tmp").write_bytes(b"temp\n")
    (filt_tree / "build" / "out.o").write_bytes(b"obj\n")
    filt_arc = root / "filt.tar.fg"
    call("--exclude", "build", "--exclude", "*.tmp", "-o", filt_arc, filt_tree)
    filt_listing = call("--list", filt_arc, exe=DECODER).decode("utf-8")
    assert "keep.c" in filt_listing and "skip.tmp" not in filt_listing and "out.o" not in filt_listing

    # Full archive -> selective extract with --include, --strip-components, -O/--to-stdout
    full_arc = root / "full-filt.tar.fg"
    call("-a", "-o", full_arc, filt_tree)
    sel_out = root / "sel-out"
    call("-x", "--include=**/*.c", "--strip-components=2", "-o", sel_out, full_arc, exe=DECODER)
    assert (sel_out / "keep.c").read_bytes() == b"int main(){return 0;}\n"
    assert not (sel_out / "skip.tmp").exists() and not (sel_out / "build").exists()
    auto_out = root / "auto-filtered"
    call("-d", "--include", "*.c", "-o", auto_out, full_arc, exe=DECODER)
    assert (auto_out / "filt" / "src" / "keep.c").read_bytes() == b"int main(){return 0;}\n"
    assert not (auto_out / "filt" / "src" / "skip.tmp").exists()

    # -O / --to-stdout streams selected regular member directly
    streamed = call("-x", "-O", "--include", "*.c", full_arc, exe=DECODER)
    assert streamed == b"int main(){return 0;}\n"
    assert call("-xO", "--include", "*.c", full_arc, exe=DECODER) == streamed

    # --strip-components collision must fail cleanly
    coll_tar = io.BytesIO()
    with tarfile.open(fileobj=coll_tar, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for p in ("a/dup.txt", "b/dup.txt"):
            ti = tarfile.TarInfo(p)
            ti.size = 3
            tf.addfile(ti, io.BytesIO(b"xyz"))
    coll_arc = wrap_tar_bytes(root, coll_tar.getvalue())
    call("-x", "--strip-components", "1", "-o", root / "coll-out", coll_arc, exe=DECODER, ok=False)
    assert not (root / "coll-out").exists()

    if os.name == "posix":
        # Opt-in --symlinks: safe intra-archive relative symlink roundtrip & security boundaries
        sym_tree = root / "symtree"
        (sym_tree / "sub").mkdir(parents=True)
        (sym_tree / "sub" / "real.txt").write_bytes(b"real target\n")
        (sym_tree / "link.txt").symlink_to("sub/real.txt")
        (sym_tree / "sub" / "up.txt").symlink_to("../sub/real.txt")
        sym_arc = root / "sym.tar.fg"
        # Default -a rejects symlinks
        call("-a", "-o", sym_arc, sym_tree, ok=False)
        # Opt-in --symlinks archives safe relative links
        call("-a", "--symlinks", "-o", sym_arc, sym_tree)
        sym_list = call("--list", "-v", sym_arc, exe=DECODER).decode("utf-8")
        assert "link.txt -> sub/real.txt" in sym_list
        # Default -x without --symlinks still rejects symlinks!
        call("-x", "-o", root / "sym-no-opt", sym_arc, exe=DECODER, ok=False)
        assert not (root / "sym-no-opt").exists()
        # Opt-in -x --symlinks restores safe relative symlinks
        sym_out = root / "sym-restored"
        call("-x", "--symlinks", "-o", sym_out, sym_arc, exe=DECODER)
        assert (sym_out / "symtree" / "link.txt").is_symlink()
        assert os.readlink(sym_out / "symtree" / "link.txt") == "sub/real.txt"
        assert (sym_out / "symtree" / "link.txt").read_bytes() == b"real target\n"
        # Unsafe symlink escaping via --strip-components must be rejected!
        call("-x", "--symlinks", "--strip-components", "2", "-o", root / "sym-strip-escape",
             sym_arc, exe=DECODER, ok=False)
        assert not (root / "sym-strip-escape").exists()

        # Unsafe escaping & absolute symlinks must be rejected EVEN with --symlinks
        for bad_target in ("../../outside", "/etc/passwd", "../outside"):
            esc_dir = root / "esc-tree"
            esc_dir.mkdir(exist_ok=True)
            bad_link = esc_dir / "bad"
            if bad_link.is_symlink():
                bad_link.unlink()
            bad_link.symlink_to(bad_target)
            call("-a", "--symlinks", "-o", root / "esc.tar.fg", esc_dir, ok=False)
            assert not (root / "esc.tar.fg").exists()
            ti = tarfile.TarInfo("bad" if bad_target == "../outside" else "dir/bad")
            ti.type, ti.linkname = tarfile.SYMTYPE, bad_target
            bad_sym_arc = wrap_tar(root, ti, b"")
            call("-x", "--symlinks", "-o", root / "esc-out", bad_sym_arc, exe=DECODER, ok=False)
            assert not (root / "esc-out").exists()
            bad_link.unlink()

        # Symlink traversal attack: symlink followed by file through symlink must fail!
        trav_tar = io.BytesIO()
        with tarfile.open(fileobj=trav_tar, mode="w", format=tarfile.PAX_FORMAT) as tf:
            l = tarfile.TarInfo("a/escape")
            l.type, l.linkname = tarfile.SYMTYPE, "sub"
            tf.addfile(l)
            f = tarfile.TarInfo("a/escape/evil.txt")
            f.size = 4
            tf.addfile(f, io.BytesIO(b"evil"))
        trav_arc = wrap_tar_bytes(root, trav_tar.getvalue())
        call("-x", "--symlinks", "-o", root / "trav-out", trav_arc, exe=DECODER, ok=False)
        assert not (root / "trav-out").exists()

        # Chained symlink escape (forward order, reverse order, case-folded, and cycles)
        # must be rejected on creation (-a --symlinks), --test, --list, and extraction (-x --symlinks).
        for label, entries in (
            ("fwd", [("project/deep/up", ".."), ("project/deep/esc", "up/../../../secret.txt")]),
            ("rev", [("project/deep/esc", "up/../../../secret.txt"), ("project/deep/up", "..")]),
            ("case", [("project/deep/UP", ".."), ("project/deep/esc", "up/../../../secret.txt")]),
            ("loop", [("project/a", "b"), ("project/b", "a")]),
        ):
            chain_tar = io.BytesIO()
            with tarfile.open(fileobj=chain_tar, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for path, target in entries:
                    ti = tarfile.TarInfo(path)
                    ti.type, ti.linkname = tarfile.SYMTYPE, target
                    tf.addfile(ti)
            chain_arc = wrap_tar_bytes(root, chain_tar.getvalue())
            call("--test", chain_arc, exe=DECODER, ok=False)
            call("--list", chain_arc, exe=DECODER, ok=False)
            call("-x", "--symlinks", "-o", root / f"chain-out-{label}", chain_arc, exe=DECODER, ok=False)
            assert not (root / f"chain-out-{label}").exists()

        chain_src = root / "chain_src"
        (chain_src / "deep").mkdir(parents=True)
        (chain_src / "deep" / "up").symlink_to("..")
        (chain_src / "deep" / "esc").symlink_to("up/../../secret.txt")
        call("-a", "--symlinks", "-o", root / "chain_create.tar.fg", chain_src, ok=False)
        assert not (root / "chain_create.tar.fg").exists()

        # -L / --dereference follows symlinks and rejects directory cycles
        deref_arc = root / "deref.tar.fg"
        call("-a", "-L", "-o", deref_arc, sym_tree)
        deref_out = root / "deref-out"
        call("-x", "-o", deref_out, deref_arc, exe=DECODER)
        assert not (deref_out / "symtree" / "link.txt").is_symlink()
        assert (deref_out / "symtree" / "link.txt").read_bytes() == b"real target\n"
        # Cycle detection
        cyc_dir = root / "cyc"
        (cyc_dir / "sub").mkdir(parents=True)
        (cyc_dir / "sub" / "loop").symlink_to(cyc_dir)
        call("-a", "-L", "-o", root / "cyc.tar.fg", cyc_dir, ok=False)
        assert not (root / "cyc.tar.fg").exists()

        # Special file (FIFO) rejection omits symlink hint; non-portable POSIX
        # names explain the cross-platform restriction.
        if hasattr(os, "mkfifo"):
            fifo_dir = root / "fifo_dir"
            fifo_dir.mkdir()
            os.mkfifo(fifo_dir / "pipe")
            fifo_res = subprocess.run(
                [EXE, *ENCODER_ARGS, "-a", "-o", str(root / "fifo.tar.fg"), str(fifo_dir)],
                capture_output=True,
            )
            assert fifo_res.returncode != 0
            assert b"special file" in fifo_res.stderr and b"--symlinks" not in fifo_res.stderr
        if os.name != "nt":
            quote_dir = root / "quote_dir"
            quote_dir.mkdir()
            (quote_dir / 'bad"name.txt').write_bytes(b"q")
            quote_res = subprocess.run(
                [EXE, *ENCODER_ARGS, "-a", "-o", str(root / "quote.tar.fg"), str(quote_dir)],
                capture_output=True,
            )
            assert quote_res.returncode != 0
            assert b"unsafe archive pathname" in quote_res.stderr
            assert b"portable archives forbid" in quote_res.stderr

            # Raw lexical parent check must reject symlink/../target before normalization
            # for both archive creation and extraction.
            lex_root = root / "lex_sym"
            (lex_root / "elsewhere" / "sub").mkdir(parents=True)
            (lex_root / "elsewhere" / "book").mkdir(parents=True)
            (lex_root / "elsewhere" / "book" / "page").write_bytes(b"requested")
            (lex_root / "book").mkdir()
            (lex_root / "book" / "page").write_bytes(b"wrong-tree")
            (lex_root / "link").symlink_to(lex_root / "elsewhere" / "sub")
            lex_arc = lex_root / "which.fg"
            lex_res = subprocess.run(
                [EXE, *ENCODER_ARGS, "-a", "-o", str(lex_arc), "link/../book"],
                cwd=lex_root, capture_output=True,
            )
            assert lex_res.returncode != 0 and b"link-free parent" in lex_res.stderr, lex_res.stderr
            assert not lex_arc.exists()
            good_lex = lex_root / "good.tar.fg"
            call("-a", "-o", good_lex, lex_root / "book")
            lex_ext = subprocess.run(
                [DECODER, "-x", "-o", "link/../extracted", str(good_lex)],
                cwd=lex_root, capture_output=True,
            )
            assert lex_ext.returncode != 0 and b"link-free parent" in lex_ext.stderr, lex_ext.stderr
            assert not (lex_root / "extracted").exists()

    # Multi-input destination collision (directory "book" -> "book.tar.fg" vs file "book.tar" -> "book.tar.fg")
    # must fail the colliding second input without overwriting the first, even under -f.
    for order in (("book", "book.tar"), ("book.tar", "book")):
        coll = root / ("coll_" + "_".join(order))
        (coll / "book").mkdir(parents=True)
        (coll / "book" / "inside.txt").write_bytes(b"directory payload")
        (coll / "book.tar").write_bytes(b"regular file payload")
        res = subprocess.run(
            [EXE, *ENCODER_ARGS, "-f", order[0], order[1]],
            cwd=coll, capture_output=True,
        )
        assert res.returncode == 1 and b"another output in this batch" in res.stderr, res.stderr
        out_arc = coll / "book.tar.fg"
        assert out_arc.is_file()
        if order[0] == "book":
            out_dir = coll / "check_dir"
            call("-x", "-o", out_dir, out_arc, exe=DECODER)
            assert (out_dir / "book" / "inside.txt").read_bytes() == b"directory payload"
        else:
            assert call("-d", "-c", out_arc, exe=DECODER) == b"regular file payload"


if ENCODER_ARGS[:1] == ["--interrupt-only"]:
    check_interrupts(*(Path(argument) for argument in ENCODER_ARGS[1:]))
else:
    with tempfile.TemporaryDirectory() as workspace:
        main(Path(workspace))

# Independently authored FBW v56 members cross the stream buffer growth threshold.
fbw = b"FBW8\x15\x1e"
raw = bytes(range(256)) * 1300
raw_sum = zlib.adler32(raw)
member = struct.pack("<6I", len(raw), raw_sum, 0, len(raw), 0xFFFFFFFD, raw_sum) + raw
assert call("-d", "-c", "-", exe=DECODER, data=fbw + member + bytes(4)) == raw
for header in (struct.pack("<6I", 1 << 30, 0, 0, 1 << 30, 0xFFFFFFFD, 0),
               struct.pack("<6I", (1 << 18) + 1, 0, 0, (1 << 18) + 1, 1, (1 << 18) + 2)):
    call("-d", "-c", "-", exe=DECODER, data=fbw + header, ok=False)
