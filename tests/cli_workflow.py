"""Exercise ordinary CPU CLI workflows through the installed-style executable."""
import contextlib
import errno
import hashlib
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path


EXE = Path(sys.argv[1]).resolve()
WINDOWS_TARGET = EXE.suffix.lower() == ".exe"
POSIX_TARGET = os.name == "posix" and not WINDOWS_TARGET


def run(*args, input_data=None, stdin=None, expected=0, cwd=None):
    if WINDOWS_TARGET and os.name == "posix":
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
            result = subprocess.run(
                [EXE, *args], input=input_data, stdin=stdin, cwd=cwd,
                stdout=stdout, stderr=stderr,
            )
            stdout.seek(0)
            stderr.seek(0)
            result.stdout = stdout.read()
            result.stderr = stderr.read()
    else:
        result = subprocess.run(
            [EXE, *args], input=input_data, stdin=stdin, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    assert result.returncode == expected, (args, result.returncode, result.stderr)
    return result


def check_stdout_pipe_interrupt(root):
    source = root / "pipe-input"
    source.write_bytes(hashlib.shake_128(b"stdout interruption").digest(10 << 20))
    for stop, status in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
        with subprocess.Popen([EXE, "--backend", "cpu", "-c", source],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                wchan = Path(f"/proc/{proc.pid}/wchan")
                deadline = time.monotonic() + 10
                while "pipe_write" not in wchan.read_text():
                    assert proc.poll() is None and time.monotonic() < deadline
                    time.sleep(0.01)
                # Keep the consumer open without draining the partially written frame.
                proc.send_signal(stop)
                assert proc.wait(timeout=5) == status
                assert b"interrupted" in proc.stderr.read()
            finally:
                if proc.poll() is None:
                    proc.kill()


def check_historical_streams(root):
    # Frozen output from the original CUDA CLI writers on Ada.
    phrase = b"Fulgur historical archive compatibility.\x00\xff\n"
    symbols = hashlib.shake_128(b"Fulgur legacy fixture").digest(768)
    cases = (
        # cf3db6e5440812c9c0afc84c84b4ce1145ab661a, Balanced, LZ record.
        ("v1", phrase * 64, bytes.fromhex(
            "46554c4701000000c00a00002f000000bd26cee92b46756c6775722068697374"
            "6f726963616c206172636869766520636f6d7061746962696c6974792e00ff0a"
            "91152b000000000000000000000000"
        )),
        # da96992d4773ac5654101db3fd29ae2861b2a29c, Balanced, rANS record.
        ("v2", bytes(symbol & 15 for symbol in symbols), bytes.fromhex(
            "46554c470200000000030000d9020080b41675220003403c393e38455539434f"
            "3934384545410000000000000000000000000000000000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "0000000000000000000000000000000000000000000000000000000000000000"
            "000000000000000000000000000000000000000000001b001b001b001c001b00"
            "1b001c001c001b001b001c001c001b001b001c001c000036a73ae64fdd3365bc"
            "f7e5b5db6b6fe9ad2e66329037a34b84c41294c30a354f7118e42470c668519e"
            "bc340c53188a002e42f8a66adf313127c643ed65808b81beee59119edbf8df02"
            "f699de72b4079587348c00e2ca998be66a7ec92c3b7855d6bac5a7772fb158b3"
            "4be42df8cd9a2fe673634f02e77d10657a29c37b4bc6e092bc19b79627dec0ca"
            "8629b674609514700224161fef9f3be90db67723d934222d1db47f5b01d45be5"
            "6a84e13ebc0586d15548f7d6536ad9cbe1e3fc30ecbbdf88004b2e4ad5c22d3a"
            "a7bd3b74f735afeff5907359be2054ac469956d92ad3ae2976eabf8da1976d31"
            "a116b89cbb3365907c62a0e2b045de39873ed43c5cd8e9d84fb8c092182e2f06"
            "7ba940ea8cdda9114ee200b46f057b9b4b24e192842ae4d90dc63428a4b57c01"
            "aa42e51928090132ba06a19bec05c74ccb70e6b080ce25830982f96804e9f854"
            "005d4865d19e7dcdf9f897e3989d9ec1de9f70fa5f22ee628cf8d4ab055297b3"
            "8883845dabd03a8f251aeb3b592521229bf96578de50e28a00265a70603e8f2d"
            "4b229f6df8d8b4f486e3ed4ff5ff9d023756437a01faa68769c20125d4af2d45"
            "f52ab8da0ab929c16e087300bd000000000000000000000000"
        )),
        # a281a0b71db9a442fb7a9586f1fb5d45fbc2ad4c, High, linked second record.
        ("v3", (phrase * 384)[:16416], bytes.fromhex(
            "46554c47030000000040000085000000e1b6ecd4800146756c67757220686973"
            "746f726963616c206172636869766520636f6d7061746962696c6974792e00ff"
            "0a46756c67757220686973746f726963616c206172636869766520636f6d7061"
            "746962696c6974792e00ff0a46756c67757220686973746f726963616c206172"
            "636869766520636f6d7061746962696c6974792e00fffc7e2b20000000030000"
            "40910c95d0001c2b000000000000000000000000"
        )),
    )
    for name, original, compressed in cases:
        archive = root / f"historical-{name}.fg"
        archive.write_bytes(compressed)
        assert run("--test", archive).stdout == b""
        run("-q", "-d", archive)
        assert archive.with_suffix("").read_bytes() == original, name
        assert run("-q", "-d", "-c", "-", input_data=compressed).stdout == original, name


def check_forced_publication(root, shim, payload, compressed):
    source = root / "publishing"
    target = source.with_suffix(".fg")
    other = root / "pending"
    with open(shim, "rb") as library:
        fd = library.fileno()
        env = os.environ.copy()
        # Use the inherited descriptor to support build paths with spaces.
        env["LD_PRELOAD"] = f"{env.get('LD_PRELOAD', '')} /proc/self/fd/{fd}".strip()
        env["ASAN_OPTIONS"] = env.get("ASAN_OPTIONS", "") + ":verify_asan_link_order=0"

        def invoke(*args, moved, hardlink=False, stdin=None):
            fault = {**env, "FG_FAULT_LINK_FROM": str(moved), "FG_FAULT_LINK_TO": str(target)}
            if hardlink:
                fault["FG_FAULT_USE_HARDLINK"] = "1"
            return subprocess.run([EXE, "-q", "-f", *args], stdin=stdin, capture_output=True,
                                  env=fault, pass_fds=(fd,), timeout=10)

        source.write_bytes(payload)
        target.write_bytes(b"previous destination")
        failed = invoke("--backend", "cpu", source, moved=source)
        assert failed.returncode == 1 and not failed.stdout, failed
        assert b"publishing.fg: destination is the input" in failed.stderr, failed.stderr
        assert not source.exists() and target.read_bytes() == payload
        target.unlink()

        source.write_bytes(compressed)
        failed = invoke("-d", "-o", target, source, moved=source, hardlink=True)
        assert failed.returncode == 1 and not failed.stdout, failed
        assert b"publishing.fg: destination is the input" in failed.stderr, failed.stderr
        assert source.samefile(target) and target.read_bytes() == compressed
        target.unlink()

        with source.open("rb") as stdin:
            failed = invoke("-d", "-o", target, "-", moved=source, stdin=stdin)
        assert failed.returncode == 1 and not failed.stdout, failed
        assert b"publishing.fg: destination is the input" in failed.stderr, failed.stderr
        assert not source.exists() and target.read_bytes() == compressed

        source.write_bytes(payload)
        other.write_bytes(b"pending batch input")
        failed = invoke("--backend", "cpu", source, other, moved=other)
        assert failed.returncode == 1 and not failed.stdout, failed
        assert b"publishing.fg: destination is another input in this batch" in failed.stderr, failed.stderr
        assert target.read_bytes() == b"pending batch input" and not other.exists()

        other.write_bytes(b"unrelated file")
        succeeded = invoke("--backend", "cpu", source, moved=other)
        assert succeeded.returncode == 0, succeeded.stderr
        assert run("-d", "-c", target).stdout == payload
        assert not list(root.glob(".fulgur-*.tmp"))


with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    help_output = run("--help").stdout.decode()
    assert "Usage: fulgur" in help_output
    assert "Examples:" in help_output
    assert "--force" in help_output and "--level PRESET" in help_output
    assert "Use - once to read stdin" in help_output
    version_output = run("--version").stdout.decode().strip()
    assert version_output.startswith("fulgur ")
    invalid = run("--definitely-invalid", expected=2)
    assert invalid.stdout == b""
    assert b"unknown option: --definitely-invalid" in invalid.stderr and b"See --help" in invalid.stderr

    check_historical_streams(root)

    # Exercise both prefix replay paths in the small regular-file window.
    sample = bytes(b & 15 for b in hashlib.shake_128(b"partial restart").digest((1 << 20) + 73))
    packed, restored = root / "partial.fg", root / "partial.out"
    for level, extra in (("fast", []), ("high", []), ("high", ["--stream-checksum"])):
        frame = run("--backend", "cpu", "-l", level, *extra, "-c", "-", input_data=sample).stdout
        assert 256 << 10 <= len(frame) < 2 << 20
        packed.write_bytes(frame)
        run("--test", packed)
        assert run("-d", "-c", packed).stdout == sample
        run("-d", "-o", restored, packed)
        assert restored.read_bytes() == sample
        restored.unlink()
        packed.write_bytes(frame[:-1])
        run("-d", "-o", restored, packed, expected=1)
        assert not restored.exists()
    packed.unlink()

    empty = root / "empty"
    empty.write_bytes(b"")
    if sys.argv[2:] == ["0"]:
        for options in (("--backend", "cuda"), ("--device", "0")):
            failure = run(*options, "-c", empty, expected=1)
            assert not failure.stdout
            assert b"this build has no CUDA encoder" in failure.stderr, failure.stderr
            assert b"use --backend cpu without --device" in failure.stderr, failure.stderr
    run("-q", "--backend", "cpu", "-o", root / "empty.fg", empty)
    assert run("--test", root / "empty.fg").stdout == b""
    run("-q", "-d", "-o", root / "empty.restored", root / "empty.fg")
    assert (root / "empty.restored").read_bytes() == b""

    payload = b"ordinary stdin and output workflow\x00\n"
    encoded = run("-q", "--backend", "cpu", "-c", "-", input_data=payload).stdout
    restored = run("-q", "-d", "-c", "-", input_data=encoded).stdout
    assert restored == payload

    # Filters take redirected stdin by default, while explicit paths win.
    implicit = run("-q", "--backend", "cpu", input_data=payload).stdout
    assert implicit == encoded
    assert run("-q", "-d", input_data=implicit).stdout == payload
    assert run("--test", input_data=implicit).stdout == b""
    named = run("-q", "--backend", "cpu", "-c", empty, input_data=payload).stdout
    assert run("-q", "-d", input_data=named).stdout == b""
    implicit_source = root / "implicit.fg"
    implicit_source.write_bytes(implicit)
    implicit_destination = root / "implicit.restored"
    with implicit_source.open("rb") as stream:
        run("-q", "-d", "-o", implicit_destination, stdin=stream)
    assert implicit_destination.read_bytes() == payload
    with open(os.devnull, "rb") as stream:
        assert b"missing input" in run(stdin=stream, expected=2).stderr
    assert b"standard input requires -c or -o" in run("-", input_data=payload, expected=2).stderr
    if POSIX_TARGET:
        terminal, stdout = os.openpty()
        try:
            rejected = subprocess.run([EXE], input=payload, stdout=stdout, stderr=subprocess.PIPE)
            assert rejected.returncode == 2
            assert b"refusing binary output to a terminal" in rejected.stderr
        finally:
            os.close(stdout)
            os.close(terminal)

    for name, argument in (("-input", "-input"), ("-", "./-")):
        (root / name).write_bytes(payload)
        run("-q", "--backend", "cpu", "--level", "fast", "--", argument, cwd=root)
        assert run("-d", "-c", "--", name + ".fg", cwd=root).stdout == payload

    assert run("--test", "-", root / "empty.fg", input_data=encoded).stdout == b""
    invalid = run("--test", "-", "-", input_data=encoded, expected=2)
    assert not invalid.stdout and b"standard input may be specified only once" in invalid.stderr

    checked = run("-q", "--backend", "cpu", "--stream-checksum", "-c", "-",
                  input_data=payload).stdout
    assert checked[:4] == b"FGIC" and checked[8:-16] == encoded
    assert run("--test", "-", input_data=checked).stdout == b""
    assert run("-q", "-d", "-c", "-", input_data=checked).stdout == payload
    run("--test", "--stream-checksum", "-", expected=2)
    saved = root / "preserve"
    saved.write_bytes(payload)
    for corrupt in (checked[:-1], checked + b"x", checked[:-1] + bytes([checked[-1] ^ 1])):
        assert run("--test", "-", input_data=corrupt, expected=1).stdout == b""
        run("-q", "-d", "-f", "-o", saved, "-", input_data=corrupt, expected=1)
        assert saved.read_bytes() == payload
        assert not list(root.glob(".fulgur-*.tmp"))

    # These stored records have equal lengths and equal Adler-32 values.
    frame = b"FULG\x07\0\0\0"
    first, second = bytes.fromhex("010001"), bytes.fromhex("000200")
    assert zlib.adler32(first) == zlib.adler32(second)
    record = struct.pack("<III", 3, 3, zlib.adler32(first))
    a, b = record + first, record + second
    end = bytes(12)
    prefix = b"FGIC\x03\0\0\0"
    # xxhsum -H128 over the prefix and the original complete stream.
    footer = bytes.fromhex("7a401cc10c295568642915bad8525100")
    assert run("-q", "-d", "-c", "-", input_data=prefix + frame + a + b + end + footer).stdout == first + second
    for records in (b + a, b, a + a + b):
        assert run("--test", "-", input_data=frame + records + end).stdout == b""
        assert run("--test", "-", input_data=prefix + frame + records + end + footer,
                   expected=1).stdout == b""

    source = root / "source"
    output = root / "output.fg"
    restored_path = root / "restored"
    source.write_bytes(payload)
    if POSIX_TARGET:
        source.chmod(0o600)
    run("-q", "--backend", "cpu", "-o", output, source)
    if POSIX_TARGET:
        assert output.stat().st_mode & 0o077 == 0
    original_archive = output.read_bytes()
    verified = run("--test", "-v", output)
    assert verified.stdout == b"" and b"compressed bytes verified" in verified.stderr
    assert run("-t", "-", input_data=original_archive).stdout == b""
    assert original_archive[:4] == b"FULG"
    damaged = bytearray(original_archive)
    damaged[16] ^= 1  # The checksum of the first record follows its length fields.
    for invalid_stream in (damaged, original_archive[:-1], original_archive + b"x", b""):
        failure = run("--test", "-", input_data=invalid_stream, expected=1)
        assert failure.stdout == b"" and failure.stderr

    # FBW streams have a shorter header and a distinct end marker.
    stored = struct.pack("<III", len(payload), 0xFFFFFFFD, zlib.adler32(payload))
    fbw = b"FBW\x33\x12\x1a" + stored + payload + bytes(4)
    assert run("--test", "-", input_data=fbw).stdout == b""
    run("--test", "-", input_data=fbw[:-1], expected=1)
    fbw_path = root / "stored.fg"
    fbw_path.write_bytes(fbw)
    run("-q", "-d", fbw_path)
    assert fbw_path.with_suffix("").read_bytes() == payload
    for partial in (b"", b"FG", b"FGA", b"FGAR"):
        fbw_path.write_bytes(partial)
        wanted = root / "incomplete"
        run("-q", "-d", "-o", wanted, fbw_path, expected=1)
        assert not wanted.exists() and not list(root.glob(".fulgur-*.tmp"))
    run("--test", "-c", output, expected=2)
    run("--test", "-o", restored_path, output, expected=2)
    assert not restored_path.exists()

    occupied = run("-q", "--backend", "cpu", "-o", output, source, expected=1)
    assert b"output.fg: destination exists" in occupied.stderr
    assert b"--force" in occupied.stderr
    assert output.read_bytes() == original_archive

    same_file = run("-q", "--backend", "cpu", "-f", "-o", source, source, expected=1)
    assert b"source: destination is the input" in same_file.stderr
    assert source.read_bytes() == payload

    with source.open("rb") as stream:
        redirected = run("-q", "--backend", "cpu", "-f", "-o", source, "-", stdin=stream, expected=1)
    assert b"source: destination is the input" in redirected.stderr
    assert source.read_bytes() == payload

    alias = root / "alias"
    os.link(output, alias)
    with output.open("rb") as stream:
        redirected = run("-q", "-d", "-f", "-o", alias, "-", stdin=stream, expected=1)
    assert b"alias: destination is the input" in redirected.stderr
    assert alias.read_bytes() == output.read_bytes() == original_archive
    alias.unlink()

    with source.open("rb") as stream:
        run("-q", "--backend", "cpu", "-f", "-o", output, "-", stdin=stream)
    assert output.read_bytes() == original_archive
    run("-q", "--backend", "cpu", "-f", "-o", output, "-", input_data=payload)
    assert output.read_bytes() == original_archive

    first = root / "batch"
    second = root / "batch.fg"
    first.write_bytes(payload)
    second.write_bytes(b"independent input")
    batch_alias = root / "batch-alias"
    os.link(second, batch_alias)
    for other in (second, batch_alias):
        failure = run("-q", "--backend", "cpu", "--force", first, other, expected=1)
        assert b"batch.fg: destination is another input in this batch" in failure.stderr
        assert first.read_bytes() == payload and second.read_bytes() == b"independent input"
        compressed = other.with_name(other.name + ".fg")
        assert run("-d", "-c", compressed).stdout == b"independent input"

    second.write_bytes(original_archive)
    failure = run("-d", "--force", second.with_name("batch.fg.fg"), second, expected=1)
    assert b"batch.fg: destination is another input in this batch" in failure.stderr
    assert second.read_bytes() == original_archive and first.read_bytes() == payload

    directory = root / "directory"
    directory.mkdir()
    missing = root / "missing" / "out.fg"
    failure = run("-q", "--backend", "cpu", missing, expected=1)
    assert b"out.fg: cannot open input:" in failure.stderr
    failure = run("-q", "--backend", "cpu", "-o", missing, source, expected=1)
    assert b"out.fg: cannot open destination:" in failure.stderr
    assert not missing.parent.exists()
    failure = run("-q", "--backend", "cpu", "-f", "-o", directory, source, expected=1)
    assert b"directory: destination must be a regular file or symbolic link" in failure.stderr
    assert directory.is_dir()

    run("-q", "--backend", "cpu", "-f", "-o", output, source)
    run("-q", "-d", "-o", restored_path, output)
    assert restored_path.read_bytes() == payload
    if POSIX_TARGET:
        assert output.stat().st_mode & 0o077 == 0
        assert restored_path.stat().st_mode & 0o077 == 0

    truncated = root / "truncated.fg"
    truncated.write_bytes(original_archive[:-1])
    batch = run("--test", "-v", truncated, output, expected=1)
    assert batch.stdout == b""
    assert b"truncated.fg:" in batch.stderr and b"compressed bytes verified" in batch.stderr
    run("-q", "-d", "-f", "-o", restored_path, truncated, expected=1)
    assert restored_path.read_bytes() == payload
    absent = root / "absent"
    run("-q", "-d", "-o", absent, truncated, expected=1)
    assert not absent.exists()

    racing = root / "racing.fg"
    capture = tempfile.TemporaryFile() if WINDOWS_TARGET and os.name == "posix" else contextlib.nullcontext(None)
    with capture as diagnostic:
        proc = subprocess.Popen(
            [EXE, "-q", "--backend", "cpu", "-o", racing, "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL if diagnostic else None,
            stderr=diagnostic if diagnostic else subprocess.PIPE,
            umask=0o022 if POSIX_TARGET else -1,
        )
        try:
            deadline = time.monotonic() + 10
            while not (staged := list(root.glob(".fulgur-*.tmp"))):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            if POSIX_TARGET:
                assert len(staged) == 1 and staged[0].stat().st_mode & 0o777 == 0o600
            racing.write_bytes(payload)
            _, stderr = proc.communicate(payload, timeout=10)
            if diagnostic:
                diagnostic.seek(0)
                stderr = diagnostic.read()
            assert proc.returncode == 1, stderr
            assert b"racing.fg: cannot publish destination:" in stderr
            assert racing.read_bytes() == payload
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()

    if sys.platform.startswith("linux") and not WINDOWS_TARGET:
        import resource

        if Path("/proc/self/wchan").is_file():
            check_stdout_pipe_interrupt(root)

        file_fault = os.environ.get("FG_TEST_FILE_FAULT")
        if file_fault and Path("/proc/self/fd").is_dir():
            check_forced_publication(root, file_fault, payload, original_archive)

        def disallow_file_writes():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

        large_archive = root / "large.fg"
        run("-q", "--backend", "cpu", "--stream-checksum", "-o", large_archive, "-",
            input_data=bytes(128 * 1024))
        for archive, diagnostic in ((output, b"cannot flush output"),
                                    (large_archive, b"cannot write output")):
            for destination in (restored_path, absent):
                failure = subprocess.run(
                    [EXE, "-q", "-d", "-f", "-o", destination, archive],
                    capture_output=True, preexec_fn=disallow_file_writes, timeout=10,
                )
                assert failure.returncode == 1, failure.stderr
                assert f"{destination.name}: ".encode() + diagnostic in failure.stderr
                assert restored_path.read_bytes() == payload
                assert not absent.exists()
                assert not list(root.glob(".fulgur-*.tmp"))

        fifo = root / "input.fg.fifo"
        fifo_restored = root / "fifo-restored"
        os.mkfifo(fifo)
        for operation in (("-d", "-o", fifo_restored), ("--test",)):
            proc = subprocess.Popen(
                [EXE, "-q", *operation, fifo], stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            try:
                deadline = time.monotonic() + 5
                while True:
                    try:
                        writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
                        break
                    except OSError as error:
                        if error.errno != errno.ENXIO:
                            raise
                        assert proc.poll() is None and time.monotonic() < deadline
                        time.sleep(0.01)
                with os.fdopen(writer, "wb") as stream:
                    stream.write(original_archive)
                stdout, stderr = proc.communicate(timeout=5)
                assert proc.returncode == 0 and stdout == b"", stderr
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
        assert fifo_restored.read_bytes() == payload

        failure = run("-q", "-d", "-o", absent, directory, expected=1)
        assert b"directory: cannot read input:" in failure.stderr
        assert not absent.exists()

        dangling = root / "dangling.fg"
        dangling.symlink_to(absent)
        failure = run("-q", "--backend", "cpu", "-o", dangling, source, expected=1)
        assert b"dangling.fg: destination exists" in failure.stderr
        assert dangling.is_symlink()
        run("-q", "--backend", "cpu", "-f", "-o", dangling, source)
        assert not dangling.is_symlink()
        assert not absent.exists()
        assert dangling.read_bytes() == original_archive

        for args, diagnostic in (
            (("--backend", "cpu", "-c", source), b"cannot write output:"),
            (("-d", "-o", "-", large_archive), b"cannot write output:"),
        ):
            reader, writer = os.pipe()
            os.close(reader)
            with os.fdopen(writer, "wb") as closed_pipe:
                failure = subprocess.run([EXE, *args], stdout=closed_pipe,
                                         stderr=subprocess.PIPE, timeout=10)
            assert failure.returncode == 1 and diagnostic in failure.stderr, failure.stderr

        if Path("/dev/full").exists():
            with open("/dev/full", "wb") as full:
                failure = subprocess.run(
                    [EXE, "-q", "--backend", "cpu", "-c", source],
                    stdout=full,
                    stderr=subprocess.PIPE,
                )
            assert failure.returncode == 1, failure.stderr
            # The stdio buffer may fill during the write or at the final flush.
            assert (b"cannot flush output:" in failure.stderr or
                    b"cannot write output:" in failure.stderr), failure.stderr

            with open("/dev/full", "wb") as full:
                failure = subprocess.run(
                    [EXE, "-q", "-d", "-c", large_archive], stdout=full, stderr=subprocess.PIPE
                )
            assert failure.returncode == 1, failure.stderr
            assert b"cannot write output:" in failure.stderr

    # Exercise --info, --json, --rm/-k, and -r/--recursive workflows.
    info_plain = run("--info", output).stdout.decode()
    assert "FULG v" in info_plain and str(len(payload)) in info_plain, info_plain
    info_json = json.loads(run("--info", "--json", output).stdout.decode())
    assert info_json["format"] == "FULG" and info_json["decoded_bytes"] == len(payload)
    assert info_json["checked"] is False and info_json["records"] >= 1

    checked_file = root / "checked-info.fg"
    checked_file.write_bytes(checked)
    checked_json = json.loads(run("--info", "--json", checked_file).stdout.decode())
    assert checked_json["format"] == "FULG" and checked_json["checked"] is True
    assert checked_json["decoded_bytes"] == len(payload)
    bad_checked = root / "bad-checked.fg"
    bad_checked.write_bytes(checked[:-1] + bytes([checked[-1] ^ 1]))
    run("--info", bad_checked, expected=1)
    fbw_info = json.loads(run("--info", "--json", "-", input_data=fbw).stdout.decode())
    assert fbw_info["format"] == "FBW" and fbw_info["decoded_bytes"] is None
    run("--backend", "cpu", "--json", "-c", source, expected=2)

    j_src = root / "json-src.bin"
    j_src.write_bytes(payload * 50)
    j_comp = json.loads(run("--backend", "cpu", "--json", j_src).stdout.decode())
    assert j_comp["action"] == "compress" and j_comp["input_bytes"] == len(payload) * 50
    j_test = json.loads(run("--test", "--json", j_src.with_name("json-src.bin.fg")).stdout.decode())
    assert j_test["action"] == "test" and j_test["ok"] is True
    j_dec = json.loads(run("-d", "-f", "--json", j_src.with_name("json-src.bin.fg")).stdout.decode())
    assert j_dec["action"] == "decompress" and j_dec["output_bytes"] == len(payload) * 50
    j_batch = json.loads(run("--test", "--json", output, checked_file).stdout.decode())
    assert isinstance(j_batch, list) and len(j_batch) == 2

    rm_src = root / "remove-me.dat"
    rm_src.write_bytes(payload * 10)
    rm_fg = root / "remove-me.dat.fg"
    run("--backend", "cpu", "--rm", "--keep", rm_src, expected=2)
    run("--backend", "cpu", "--rm", "-c", rm_src, expected=2)
    run("--rm", "--test", output, expected=2)
    rm_fg.write_bytes(b"existing")
    run("--backend", "cpu", "--rm", rm_src, expected=1)
    assert rm_src.exists() and rm_fg.read_bytes() == b"existing"
    rm_fg.unlink()
    run("--backend", "cpu", "--rm", rm_src)
    assert not rm_src.exists() and rm_fg.exists()
    rm_bad = root / "remove-bad.dat.fg"
    rm_bad.write_bytes(rm_fg.read_bytes()[:-1])
    run("-d", "--rm", rm_bad, expected=1)
    assert rm_bad.exists()
    run("-d", "--rm", rm_fg)
    assert not rm_fg.exists() and rm_src.read_bytes() == payload * 10

    rec_dir = root / "recursive-tree"
    (rec_dir / "sub").mkdir(parents=True)
    f1 = rec_dir / "a.txt"
    f2 = rec_dir / "sub" / "b.txt"
    f1.write_bytes(b"alpha" * 200)
    f2.write_bytes(b"beta" * 300)
    run("--backend", "cpu", "-r", "--rm", rec_dir)
    assert not f1.exists() and not f2.exists()
    assert (rec_dir / "a.txt.fg").exists() and (rec_dir / "sub" / "b.txt.fg").exists()
    run("-r", "--test", rec_dir)
    run("-r", "-d", "--rm", rec_dir)
    assert f1.read_bytes() == b"alpha" * 200 and f2.read_bytes() == b"beta" * 300
    assert not (rec_dir / "a.txt.fg").exists()

    assert not list(root.glob(".fulgur-*.tmp"))
