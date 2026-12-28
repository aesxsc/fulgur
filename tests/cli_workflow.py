"""Exercise ordinary CPU CLI workflows through the installed-style executable."""
import contextlib
import errno
import hashlib
import json
import os
import shutil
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


def check_info_interrupt(frame):
    with subprocess.Popen([EXE, "--info", "-"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(frame[:-1])
            proc.stdin.flush()
            deadline = time.monotonic() + 10
            while "pipe_read" not in Path(f"/proc/{proc.pid}/wchan").read_text():
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=5) == 130  # The writer stays open.
            assert not proc.stdout.read() and b"interrupted" in proc.stderr.read()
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

        # Signal in the window between checking cancellation and entering
        # write(2). The process must stop before emitting a single byte.
        result = subprocess.run([EXE, "--backend", "cpu", "-c", "-"], input=payload,
                                capture_output=True, pass_fds=(fd,), timeout=10,
                                env={**env, "FG_FAULT_PIPE_ENTRY": "1"})
        assert result.returncode == 143 and not result.stdout, result.stderr
        assert b"interrupted" in result.stderr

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


def check_source_removal_sync(root, shim, payload):
    source = root / "sync-input"
    target = source.with_suffix(".fg")
    source.write_bytes(payload)
    target.write_bytes(b"previous destination")
    with open(shim, "rb") as library:
        fd = library.fileno()
        env = os.environ.copy()
        env["LD_PRELOAD"] = f"{env.get('LD_PRELOAD', '')} /proc/self/fd/{fd}".strip()
        env["ASAN_OPTIONS"] = env.get("ASAN_OPTIONS", "") + ":verify_asan_link_order=0"

        def invoke(fault, *options):
            return subprocess.run(
                [EXE, "-q", "-f", "--backend", "cpu", *options, "-o", target, source],
                capture_output=True, env={**env, "FG_FAULT_SYNC": fault},
                pass_fds=(fd,), timeout=10,
            )

        # Replace the input pathname as the staged file closes. Even identical
        # replacement bytes must not authorize removing a different inode.
        replacement = root / "replacement"
        for extra in ([], ["--sfx"]):
            replacement.write_bytes(payload)
            failed = subprocess.run(
                [EXE, *extra, "-f", "--rm", "--backend", "cpu", "-o", target, source],
                capture_output=True, pass_fds=(fd,), timeout=10,
                env={**env, "FG_FAULT_LINK_FROM": str(replacement), "FG_FAULT_LINK_TO": str(source)},
            )
            assert failed.returncode == 1 and b"verification failed" in failed.stderr, failed
            assert source.read_bytes() == payload and target.read_bytes() == b"previous destination"
            assert not list(root.glob(".fulgur-*.tmp"))

        # Fail after verification but before replacing an existing destination.
        archive = run("-c", "--backend", "cpu", source).stdout
        for options, original in (([], payload), (["-d"], archive)):
            source.write_bytes(original)
            for fault in ("mode", "times", "metadata-sync"):
                for policy in ("--rm", "--sync"):
                    failed = invoke(fault, policy, *options)
                    assert failed.returncode == 1 and b"metadata" in failed.stderr, failed
                    assert source.read_bytes() == original
                    assert target.read_bytes() == b"previous destination"
                    assert not list(root.glob(".fulgur-*.tmp"))
        source.write_bytes(payload)

        failed = invoke("file", "--rm")
        assert failed.returncode == 1 and b"cannot sync output (source kept)" in failed.stderr, failed
        assert target.read_bytes() == b"previous destination"
        assert source.read_bytes() == payload
        assert not list(root.glob(".fulgur-*.tmp"))

        for fault, status, message in (
            ("directory", 1, b"cannot sync destination directory (source kept)"),
            ("interrupt", 130, b"interrupted (source kept)"),
        ):
            failed = invoke(fault, "--rm")
            assert failed.returncode == status and message in failed.stderr, failed

        # Archive extraction with --sync must fsync extracted files, staged dirs,
        # and the destination parent directory.
        sync_tree = root / "sync-tree"
        (sync_tree / "sub").mkdir(parents=True, exist_ok=True)
        (sync_tree / "sub" / "member.bin").write_bytes(payload)
        sync_arc = root / "sync-tree.tar.fg"
        if "--archive" in run("--help").stdout.decode():
            run("-q", "--backend", "cpu", "-a", "-o", sync_arc, sync_tree)
            ext_file_fail = root / "sync-ext-file"
            res = subprocess.run(
                [EXE, "-q", "-x", "--sync", "-o", ext_file_fail, sync_arc],
                capture_output=True, env={**env, "FG_FAULT_SYNC": "file"},
                pass_fds=(fd,), timeout=10,
            )
            assert res.returncode == 1 and b"cannot sync" in res.stderr, res
            assert not ext_file_fail.exists()

            ext_dir_fail = root / "sync-ext-dir"
            res = subprocess.run(
                [EXE, "-q", "-x", "--sync", "-o", ext_dir_fail, sync_arc],
                capture_output=True, env={**env, "FG_FAULT_SYNC": "directory"},
                pass_fds=(fd,), timeout=10,
            )
            assert res.returncode == 1 and b"sync" in res.stderr, res
            assert not ext_dir_fail.exists()

            ext_ok = root / "sync-ext-ok"
            run("-q", "-x", "--sync", "-o", ext_ok, sync_arc)
            assert (ext_ok / "sync-tree" / "sub" / "member.bin").read_bytes() == payload
            assert source.read_bytes() == payload
            assert run("-d", "-c", target).stdout == payload
            assert not list(root.glob(".fulgur-*.tmp"))

        for fault in ("file", "directory"):
            kept = invoke(fault)
            assert kept.returncode == 0, kept
            assert source.read_bytes() == payload
            assert run("-d", "-c", target).stdout == payload


def check_sfx(root, archives):
    suffix = ".exe" if WINDOWS_TARGET else ".run"
    source = root / "report.pdf"
    data = hashlib.shake_128(b"SFX input").digest(600000)
    source.write_bytes(data)
    bundle = root / ("report.pdf" + suffix)
    run("--sfx", "--verify", source)
    assert source.read_bytes() == data
    assert WINDOWS_TARGET or bundle.stat().st_mode & 0o100
    env = os.environ.copy()
    if WINDOWS_TARGET:
        env["PATH"] = str(EXE.parent) + os.pathsep + env["PATH"]

    def invoke(path, *args, fail=False, cwd=root):
        result = subprocess.run([path, *args], cwd=cwd, env=env, capture_output=True)
        assert (result.returncode != 0) == fail, (args, result.returncode, result.stderr)
        if fail:
            assert result.stderr
        return result.stdout

    if POSIX_TARGET:
        (root / "linked").symlink_to(root)
        invoke(bundle, "-C", "linked/missing", fail=True)
        assert not (root / "missing").exists()
    assert b"report.pdf" in invoke(bundle, "--info")
    assert b"self-extracting" in invoke(bundle, "--help")
    invoke(bundle, "--test")
    invoke(bundle, "--unknown", fail=True)
    invoke(bundle, "-l", fail=True)
    invoke(bundle, "-C", "fresh")
    assert (root / "fresh" / source.name).read_bytes() == data
    restored = root / "copy"
    invoke(bundle, "-o", restored)
    assert restored.read_bytes() == data
    restored.write_bytes(b"keep")
    invoke(bundle, "-o", restored, fail=True)
    assert restored.read_bytes() == b"keep"
    invoke(bundle, "-f", "-o", restored)
    assert restored.read_bytes() == data
    for flag in ("-c", "-d", "-t", "--info", "-r"):
        assert b"--sfx" in run("--sfx", flag, source, expected=2).stderr
    custom = root / ("custom" + suffix)
    run("--sfx", "--rm", "--sfx-stub", bundle, "-o", custom, source, expected=1)
    assert source.read_bytes() == data and not custom.exists()
    run("--sfx", "--rm", "--sfx-stub", EXE, "-o", custom, source)
    assert not source.exists()
    invoke(custom)
    assert source.read_bytes() == data
    raw = bundle.read_bytes()
    magic, offset, size, flags, length = struct.unpack_from("<8s4Q", raw, len(raw) - 64)
    assert magic == b"FGSFX01\0" and offset == EXE.stat().st_size and flags == 0
    assert offset + size + length + 64 == len(raw)
    for idx, pos in enumerate((offset + 18, -64, -56, -40, -24, -1, None)):
        bad = root / (f"corrupt-{idx}" + suffix)
        changed = bytearray(raw)
        if pos is None:
            changed.pop()
        else:
            changed[pos] ^= 2
        bad.write_bytes(changed)
        bad.chmod(0o700)
        invoke(bad, "--test", fail=True)
        invoke(bad, "-C", "bad-out", fail=True)
        assert not (root / "bad-out").exists()

    if archives:
        tree = root / "tree"
        (tree / "sub").mkdir(parents=True)
        files = {"a": b"abc", "sub/b": data}
        for name, content in files.items():
            (tree / name).write_bytes(content)
        pkg = root / ("pkg" + suffix)
        run("-a", "--sfx", "--verify", "-o", pkg, tree)
        assert b"archive" in invoke(pkg, "--info")
        assert b"tree/sub/b" in invoke(pkg, "--list")
        invoke(pkg, "-t")
        with tempfile.TemporaryDirectory() as other:
            remote = Path(other)
            copy = remote / ("standalone-test" + (".exe" if WINDOWS_TARGET else ""))
            shutil.copy2(pkg, copy)
            invoke(copy, "-C", "extracted", cwd=remote)
            for name, content in files.items():
                assert (remote / "extracted/tree" / name).read_bytes() == content
            invoke(copy, cwd=remote)
            invoke(copy, cwd=remote, fail=True)
            (remote / "tree/a").write_bytes(b"replace")
            invoke(copy, "-f", cwd=remote)
            assert (remote / "tree/a").read_bytes() == files["a"]
            if POSIX_TARGET:
                (remote / "tree/sub").rename(remote / "outside")
                (remote / "tree/sub").symlink_to(remote / "outside")
                invoke(copy, "-f", cwd=remote, fail=True)


with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    help_output = run("--help").stdout.decode()
    with tempfile.TemporaryDirectory() as work:
        check_sfx(Path(work), "--archive" in help_output)
    assert "Usage" in help_output and "fulgur [options] FILE" in help_output
    assert "Presets (-l, --level)" in help_output and "Examples" in help_output
    assert "--force" in help_output and "--level" in help_output
    assert "Stream stdin to stdout" in help_output
    version_output = run("--version").stdout.decode().strip()
    assert version_output.startswith("fulgur ")
    invalid = run("--definitely-invalid", expected=2)
    assert invalid.stdout == b""
    assert b"error: unknown option --definitely-invalid" in invalid.stderr
    assert b"See fulgur --help" in invalid.stderr
    assert run("-qh").stdout.decode() == help_output
    for flag in ("-dhZ", "-dcZ", "-qb"):
        invalid = run(flag, expected=2)
        assert not invalid.stdout and f"unknown option {flag}".encode() in invalid.stderr

    for flag in ("-ql", "-qo", "--output=", "--level=", "--preset=", "--backend=", "--device=",
                 "--output-dir-flat=", "--include=", "--exclude=", "--strip-components=",
                 "--json=true", "--verbose=1", "--quiet=", "--force=no", "--info=yes",
                 "--help=yes", "--version=1", "--stream-checksum=0", "--no-stream-checksum=1"):
        invalid = run(flag, expected=2)
        assert invalid.stderr and not invalid.stdout, flag
    for flag in ("-0", "-9", "-19"):
        error = run(flag, expected=2)
        assert b"numeric levels" in error.stderr and b"--level" in error.stderr and b"fast" in error.stderr
    assert b"--device requires CUDA" in run("--backend=cpu", "--device=0", "-", expected=2).stderr

    check_historical_streams(root)

    # Exercise both prefix replay paths in the small regular-file window.
    sample = bytes(b & 15 for b in hashlib.shake_128(b"partial restart").digest((1 << 20) + 73))
    packed, restored = root / "partial.fg", root / "partial.out"
    for level, extra in (("fast", []), ("high", []), ("high", ["--no-stream-checksum"])):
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

    payload = b"verified file content"
    verify_dir = root / "verify"
    verify_dir.mkdir()
    sample = verify_dir / "sample"
    sample.write_bytes(payload)
    run("--color=maybe", sample, expected=2)
    for flags in (("-c",), ("-o", "-"), ("-d",)):
        rejected = run("--verify", *flags, sample, expected=2)
        assert b"--verify" in rejected.stderr and not rejected.stdout
    assert b"stdin" in run("--verify", "-", input_data=payload, expected=2).stderr
    assert sample.read_bytes() == payload
    if "--archive" in help_output:
        packed = root / "verified.tar.fg"
        run("--verify", "-a", "--rm", "-o", packed, verify_dir, expected=2)
        assert not packed.exists() and sample.read_bytes() == payload
        run("--verify", "-a", "-o", packed, verify_dir)
        run("-t", packed)
    for k in range(10):
        (verify_dir / str(k)).write_bytes(payload[:k])
    records = json.loads(run("--verify", "-r", "--rm", "--json", "--color=always",
                             "--backend", "cpu", verify_dir).stdout)
    assert len(records) == 11 and all(r["verified"] and r["source_removed"] for r in records)
    assert all(path.suffix == ".fg" for path in verify_dir.iterdir())
    assert run("-dc", verify_dir / "sample.fg").stdout == payload
    big = root / "verify-big"
    big.write_bytes(hashlib.shake_128(b"verify").digest(5 << 20))
    verified = run("--verify", "--no-stream-checksum", "--backend", "cpu", "-v", big)
    norm_stderr = verified.stderr.replace(b"\r\n", b"\n")
    assert b"verified" in norm_stderr and b"\r" not in norm_stderr and b"\x1b" not in norm_stderr
    big_fg = root / "verify-big.fg"
    assert run("--color=always", "-dc", big_fg).stdout == big.read_bytes()
    assert b"\x1b[" in run("--color=always", "--info", big_fg).stdout
    assert b"\x1b[" not in run("--color=never", "--info", big_fg).stdout
    if POSIX_TARGET:
        import select
        master, slave = os.openpty()
        try:
            completed = subprocess.run([EXE, "--color=always", "--verify", "-f", "--backend=cpu", big],
                                       stdout=subprocess.PIPE, stderr=slave, timeout=10)
            assert completed.returncode == 0 and not completed.stdout
            screen = b""
            while select.select([master], [], [], 0.1)[0]:
                screen += os.read(master, 8192)
            assert b"verify" in screen and b"verified" in screen and b"\x1b[" in screen
        finally:
            os.close(master)
            os.close(slave)
    empty = root / "empty"
    empty.write_bytes(b"")
    if sys.argv[2:] == ["0"]:
        for options in (("--backend", "cuda"), ("--device", "0")):
            failure = run(*options, "-c", empty, expected=1)
            assert not failure.stdout
            assert b"this build has no CUDA encoder" in failure.stderr, failure.stderr
            assert b"use --backend cpu without --device" in failure.stderr, failure.stderr
    run("-q", "--verify", "--backend", "cpu", "-o", root / "empty.fg", empty)
    assert run("--test", root / "empty.fg").stdout == b""
    run("-q", "-d", "-o", root / "empty.restored", root / "empty.fg")
    assert (root / "empty.restored").read_bytes() == b""

    payload = b"ordinary stdin and output workflow\x00\n"
    encoded = run("-q", "--backend", "cpu", "-c", "-", input_data=payload).stdout
    restored = run("-q", "-d", "-c", "-", input_data=encoded).stdout
    assert restored == payload
    assert run("-qdc", "-", input_data=encoded).stdout == payload
    assert run("-tc", input_data=encoded, expected=2).stdout == b""

    for level in ("lz", "fast", "high", "extreme"):
        reference = run("--backend=cpu", "--level=" + level, "--output=-", "-", input_data=payload).stdout
        assert run("--backend=cpu", "--preset", level, "-c", "-", input_data=payload).stdout == reference
        if level == "high":
            assert encoded == reference
        assert run("--backend", "cpu", "-l" + level, "-o-", "-", input_data=payload).stdout == reference
        assert run("-qcl" + level, "--backend=cpu", "-", input_data=payload).stdout == reference
        assert run("-do-", "-", input_data=reference).stdout == payload
    run("--backend=cpu", "-ql", "fast", "--output=one=two.fg", "-", input_data=payload, cwd=root)
    run("-qdo", "copy=1", "one=two.fg", cwd=root)
    run("-doother=copy", "one=two.fg", cwd=root)
    run("-d", "--output", "third", "one=two.fg", cwd=root)
    for output in ("copy=1", "other=copy", "third"):
        assert (root / output).read_bytes() == payload

    # Filters take redirected stdin by default, while explicit paths win.
    implicit = run("-q", "--backend", "cpu", input_data=payload).stdout
    assert implicit == encoded
    assert run("-q", "-d", input_data=implicit).stdout == payload
    assert run("--test", input_data=implicit).stdout == b""
    assert run("-q", "--backend", "cpu", "-", input_data=payload).stdout == encoded
    assert run("-q", "-d", "-", input_data=encoded).stdout == payload
    assert b"--json conflicts with binary stdout" in run("--json", "-", input_data=payload, expected=2).stderr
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
    assert b"standard input requires -c or -o" in run("-", empty, input_data=payload, expected=2).stderr
    if POSIX_TARGET:
        terminal, stdout = os.openpty()
        try:
            for args in ([], ["-"]):
                rejected = subprocess.run([EXE, *args], input=payload, stdout=stdout, stderr=subprocess.PIPE)
                assert rejected.returncode == 2
                assert b"refusing binary output to a terminal" in rejected.stderr
        finally:
            os.close(stdout)
            os.close(terminal)

    for name, argument in (("-input", "-input"), ("-dc", "-dc"), ("-9", "-9"),
                           ("-19", "-19"), ("--level=fast", "--level=fast"), ("bench", "bench"), ("-", "./-")):
        (root / name).write_bytes(payload)
        run("-q", "--backend", "cpu", "--level", "fast", "--", argument, cwd=root)
        assert run("-dc", "--", name + ".fg", cwd=root).stdout == payload
    run("-qd", "-o", "-qdc", "empty.fg", cwd=root)
    assert (root / "-qdc").read_bytes() == b""

    assert run("--test", "-", root / "empty.fg", input_data=encoded).stdout == b""
    invalid = run("--test", "-", "-", input_data=encoded, expected=2)
    assert not invalid.stdout and b"standard input may be specified only once" in invalid.stderr

    checked = run("-q", "--backend", "cpu", "--stream-checksum", "-c", "-",
                  input_data=payload).stdout
    plain = run("-q", "--backend", "cpu", "--no-stream-checksum", "-c", "-",
                input_data=payload).stdout
    assert plain.startswith(b"FULG") and checked[8:-16] == plain
    assert encoded == checked and encoded.startswith(b"FGIC")
    assert json.loads(run("--info", "--json", "-", input_data=plain).stdout)["checked"] is False
    assert run("--test", "-", input_data=checked).stdout == b""
    assert run("-q", "-d", "-c", "-", input_data=checked).stdout == payload
    first_frame = root / "first.fg"
    first_frame.write_bytes(plain)
    tail = bytes(range(256)) * 5
    last_frame = root / "last.fg"
    last_frame.write_bytes(run("-q", "--backend", "cpu", "--stream-checksum", "-c", "-",
                               input_data=tail).stdout)
    assert run("-d", "-c", first_frame, root / "empty.fg", last_frame).stdout == payload + tail
    assert run("-dc", first_frame, root / "empty.fg", last_frame).stdout == payload + tail
    assert run("-d", "-o", "-", last_frame, "-", first_frame, input_data=checked).stdout == tail + payload * 2
    absent_frame = root / "missing-middle.fg"
    failed = run("-d", "-c", first_frame, absent_frame, last_frame, expected=1)
    assert failed.stdout == payload and b"missing-middle.fg" in failed.stderr
    combined = root / "combined"
    assert not run("-d", "-o", combined, first_frame, last_frame, expected=2).stdout
    assert not combined.exists()
    assert not run("-c", first_frame, last_frame, expected=2).stdout
    for flag in ("--stream-checksum", "--no-stream-checksum"):
        for action in ("-d", "--test", "--info"):
            error = run(action, flag, "-", expected=2)
            assert b"require compression" in error.stderr
    run("--stream-checksum", "--no-stream-checksum", "-", expected=2)
    run("--no-stream-checksum", "--stream-checksum", "-", expected=2)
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
    assert original_archive == checked
    damaged = bytearray(plain)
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
    assert b"output output.fg exists" in occupied.stderr
    assert b"pass -f to replace it" in occupied.stderr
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

    # Single-file permissions and modification timestamps survive compress -> --rm -> decompress.
    meta_src = root / "tool.sh"
    meta_src.write_bytes(b"#!/bin/sh\necho fulgur metadata test\n" * 64)
    old_mtime = 1718454896  # 2024-06-15 12:34:56 UTC
    os.utime(meta_src, (old_mtime, old_mtime))
    if POSIX_TARGET:
        meta_src.chmod(0o751)
    run("-q", "--backend", "cpu", "--rm", meta_src)
    meta_fg = root / "tool.sh.fg"
    assert not meta_src.exists() and meta_fg.exists()
    if POSIX_TARGET:
        assert meta_fg.stat().st_mode & 0o7777 == 0o751, oct(meta_fg.stat().st_mode)
    assert abs(meta_fg.stat().st_mtime - old_mtime) < 2.0
    run("-q", "-d", "--rm", meta_fg)
    assert meta_src.exists() and not meta_fg.exists()
    assert meta_src.read_bytes() == b"#!/bin/sh\necho fulgur metadata test\n" * 64
    if POSIX_TARGET:
        assert meta_src.stat().st_mode & 0o7777 == 0o751, oct(meta_src.stat().st_mode)
    assert abs(meta_src.stat().st_mtime - old_mtime) < 2.0

    if POSIX_TARGET:
        # Read-only file survives --verify --rm roundtrip; sticky/setgid/setuid bits are stripped.
        ro = root / "readonly.txt"
        ro.write_bytes(payload)
        os.utime(ro, (old_mtime, old_mtime))
        ro.chmod(0o444)
        run("-q", "--backend", "cpu", "--rm", ro)
        ro_fg = root / "readonly.txt.fg"
        assert not ro.exists() and ro_fg.stat().st_mode & 0o7777 == 0o444
        assert abs(ro_fg.stat().st_mtime - old_mtime) < 2.0
        run("-q", "-d", "--rm", ro_fg)
        assert ro.exists() and ro.stat().st_mode & 0o7777 == 0o444
        assert abs(ro.stat().st_mtime - old_mtime) < 2.0
        ro.chmod(0o644)

        priv = root / "priv.sh"
        priv.write_bytes(payload)
        try:
            priv.chmod(0o1755)
            has_sticky = bool(priv.stat().st_mode & 0o1000)
        except OSError:
            has_sticky = False
        if has_sticky:
            priv_fg = root / "priv.sh.fg"
            run("-q", "--backend", "cpu", "-o", priv_fg, priv)
            assert priv_fg.stat().st_mode & 0o7777 == 0o755

        # --rm refuses symbolic links and leaves both link and target untouched.
        sym_target = root / "sym_real.txt"
        sym_target.write_bytes(payload)
        sym_link = root / "sym_link.txt"
        sym_link.symlink_to(sym_target.name)
        sym_fail = run("-q", "--backend", "cpu", "--rm", sym_link, expected=1)
        assert b"symbolic links" in sym_fail.stderr
        assert sym_link.is_symlink() and sym_target.read_bytes() == payload

        # Small-file -r batch path preserves mode and mtime too.
        batch_meta = root / "batch_meta"
        batch_meta.mkdir()
        for i in range(10):
            bf = batch_meta / f"s_{i:02d}.sh"
            bf.write_bytes(b"batch metadata " * 128)
            os.utime(bf, (old_mtime, old_mtime))
            bf.chmod(0o750)
        run("-q", "--backend", "cpu", "-r", batch_meta)
        for i in range(10):
            bfg = batch_meta / f"s_{i:02d}.sh.fg"
            assert bfg.stat().st_mode & 0o7777 == 0o750
            assert abs(bfg.stat().st_mtime - old_mtime) < 2.0

        # Batch --rm decompression with 10+ files must still reject symbolic links cleanly.
        batch_sym = root / "batch_sym"
        batch_sym.mkdir()
        batch_sym_args = []
        for i in range(9):
            sf = batch_sym / f"f_{i:02d}.bin"
            sf.write_bytes(b"batch rm payload " * 64)
            run("-q", "--backend", "cpu", "--rm", sf)
            batch_sym_args.append(batch_sym / f"f_{i:02d}.bin.fg")
        sym_fg = batch_sym / "link.bin.fg"
        sym_fg.symlink_to(batch_sym_args[0].name)
        batch_sym_args.append(sym_fg)
        batch_sym_res = run("-q", "-d", "--rm", *batch_sym_args, expected=1)
        assert b"symbolic links" in batch_sym_res.stderr
        assert sym_fg.is_symlink()

    # Thread control (-T / --threads), --sync, and --memlimit validation.
    sync_src = root / "sync_src.bin"
    sync_src.write_bytes(payload)
    sync_fg = root / "sync_src.bin.fg"
    sync_out = root / "sync_restored.bin"
    run("-q", "--backend", "cpu", "-T", "2", "--sync", "-o", sync_fg, sync_src)
    run("-q", "-d", "--threads=1", "--memlimit=32M", "--sync", "-o", sync_out, sync_fg)
    assert sync_out.read_bytes() == payload
    # Extreme member rejected cleanly when --memlimit is below its working set.
    ext_src = root / "ext_lim.bin"
    ext_src.write_bytes(b"extreme memlimit payload 0123456789\n" * 2000)
    ext_fg = root / "ext_lim.fg"
    run("-q", "--backend", "cpu", "-l", "extreme", "-o", ext_fg, ext_src)
    mem_fail = run("-q", "-d", "--memlimit=64K", "-o", root / "ext_lim.out", ext_fg, expected=1)
    assert b"memory limit" in mem_fail.stderr.lower() or b"out of memory" in mem_fail.stderr.lower()
    assert not (root / "ext_lim.out").exists()
    # Invalid resource option values return exit code 2.
    run("--threads=999", sync_src, expected=2)
    run("--memlimit=bogus", sync_src, expected=2)
    run("--vram-limit=bogus", sync_src, expected=2)
    # A typo must not silently disable the requested memory budget.
    previous_limit = os.environ.get("FULGUR_MEMLIMIT")
    try:
        os.environ["FULGUR_MEMLIMIT"] = "64Ki"
        invalid = run("-d", "-c", ext_fg, expected=2)
        assert b"FULGUR_MEMLIMIT" in invalid.stderr and not invalid.stdout
        assert run("-d", "-c", "--memlimit=0", ext_fg).stdout == ext_src.read_bytes()
        os.environ["FULGUR_MEMLIMIT"] = "64KiB"
        assert not run("-d", "-c", ext_fg, expected=1).stdout
    finally:
        if previous_limit is None:
            del os.environ["FULGUR_MEMLIMIT"]
        else:
            os.environ["FULGUR_MEMLIMIT"] = previous_limit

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
            check_info_interrupt(original_archive)

        file_fault = os.environ.get("FG_TEST_FILE_FAULT")
        if file_fault and Path("/proc/self/fd").is_dir():
            check_forced_publication(root, file_fault, payload, original_archive)
            check_source_removal_sync(root, file_fault, payload)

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
        for operation in (("-d", "-o", fifo_restored), ("--test",), ("--info", "--json")):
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
                assert proc.returncode == 0, stderr
                if operation[0] == "--info":
                    assert json.loads(stdout)["decoded_bytes"] == len(payload)
                else:
                    assert stdout == b""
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
        assert b"output dangling.fg exists" in failure.stderr
        assert dangling.is_symlink()
        run("-q", "--backend", "cpu", "-f", "-o", dangling, source)
        assert not dangling.is_symlink()
        assert not absent.exists()
        assert dangling.read_bytes() == original_archive

        for args, diagnostic in (
            (("--backend", "cpu", "-c", source), b"cannot write output:"),
            (("-d", "-o", "-", large_archive, "never-open.fg"), b"cannot write output:"),
        ):
            reader, writer = os.pipe()
            os.close(reader)
            with os.fdopen(writer, "wb") as closed_pipe:
                failure = subprocess.run([EXE, *args], stdout=closed_pipe,
                                         stderr=subprocess.PIPE, timeout=10)
            assert failure.returncode == 1 and diagnostic in failure.stderr, failure.stderr
            assert b"never-open.fg" not in failure.stderr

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
    assert info_json["checked"] is True and info_json["records"] == 1
    assert "1 record)" in info_plain and "inner_format" not in info_json
    assert info_json["stored_pct"] == info_json["ratio_pct"]
    assert json.loads(run("--info", "--json", root / "empty.fg").stdout)["stored_pct"] is None
    verbose = run("-d", "-v", "-c", output)
    assert verbose.stdout == payload and b"bytes restored in" in verbose.stderr
    assert b"% of input" not in verbose.stderr

    if POSIX_TARGET:
        no_matches = root / "empty-report"
        no_matches.mkdir()
        reports = (
            ("--info", output),
            ("--info", "--json", output),
            ("--test", "--json", output, output),
            ("--test", "--json", "-r", no_matches),
            ("--test", "--json", *([output] * 80)),
        )
        for args in reports:
            reader, writer = os.pipe()
            os.close(reader)
            with os.fdopen(writer, "wb") as closed_pipe:
                failure = subprocess.run([EXE, *args], stdout=closed_pipe,
                                         stderr=subprocess.PIPE, timeout=10)
            assert failure.returncode == 1 and b"cannot write standard output:" in failure.stderr, failure
            if Path("/dev/full").exists():
                with open("/dev/full", "wb") as full:
                    failure = subprocess.run([EXE, *args], stdout=full,
                                             stderr=subprocess.PIPE, timeout=10)
                assert failure.returncode == 1 and b"cannot write standard output:" in failure.stderr, failure

    checked_file = root / "checked-info.fg"
    checked_file.write_bytes(checked)
    checked_json = json.loads(run("--info", "--json", checked_file).stdout.decode())
    assert checked_json["format"] == "FULG" and checked_json["checked"] is True
    assert checked_json["decoded_bytes"] == len(payload)

    # One validator for files, redirected ranges and nonseekable pipes above 16 MiB.
    raw_size = 17 << 20
    large_checked = run("-q", "--backend", "cpu", "-l", "fast", "-c",
                        input_data=hashlib.shake_128(b"large inspection").digest(raw_size)).stdout
    assert len(large_checked) > 16 << 20
    redirected_info = root / "redirected-info.fg"
    redirected_info.write_bytes(large_checked)
    expected_info = json.loads(run("--info", "--json", redirected_info).stdout)
    assert expected_info["checked"] is True and expected_info["decoded_bytes"] == raw_size
    assert expected_info["compressed_bytes"] == len(large_checked)
    expected_info["path"] = "-"
    with redirected_info.open("rb") as stream:
        assert json.loads(run("--info", "--json", stdin=stream).stdout) == expected_info
    prefix = b"skip this prefix before inspecting\n"
    with redirected_info.open("wb") as stream:
        stream.write(prefix)
        stream.write(large_checked)
    with redirected_info.open("rb") as stream:
        stream.seek(len(prefix))
        assert json.loads(run("--info", "--json", "-", stdin=stream).stdout) == expected_info
    assert json.loads(run("--info", "--json", "-", input_data=large_checked).stdout) == expected_info
    corrupt = large_checked[:-1] + bytes([large_checked[-1] ^ 1])
    redirected_info.write_bytes(corrupt)
    run("--info", redirected_info, expected=1)
    run("--info", "-", input_data=corrupt, expected=1)
    del corrupt
    for header in (b"FULG" + struct.pack("<I", 9999), b"FBW3\x12\x19"):
        redirected_info.write_bytes(header + large_checked)
        run("--info", redirected_info, expected=1)

    # Split CPU Fast output at unlinked v7 records. Each range can
    # still decode without its neighbors, so only FGIC detects these edits.
    assert large_checked[:16] == b"FGIC\x03\0\0\0" + frame
    boundaries = []
    pos = 16
    while pos < len(large_checked) - 28:
        field = struct.unpack_from("<I", large_checked, pos + 4)[0]
        if not field & (1 << 30):
            boundaries.append(pos)
        pos += 12 + (field & ((1 << 27) - 1))
    assert pos == len(large_checked) - 28 and len(boundaries) >= 2
    cut = boundaries[1]
    first_range, rest = large_checked[16:cut], large_checked[cut:pos]
    digest = large_checked[-16:]
    del large_checked
    for changed in (rest, rest + first_range):
        bare = frame + changed + end
        run("--test", "-", input_data=bare)
        wrapped = b"FGIC\x03\0\0\0" + bare + digest
        run("--test", "-", input_data=wrapped, expected=1)
        run("--info", "-", input_data=wrapped, expected=1)
        del bare, wrapped
    del changed, first_range, rest

    bad_checked = root / "bad-checked.fg"
    bad_checked.write_bytes(checked[:-1] + bytes([checked[-1] ^ 1]))
    run("--info", bad_checked, expected=1)
    fbw_info = json.loads(run("--info", "--json", "-", input_data=fbw).stdout.decode())
    assert fbw_info["format"] == "FBW" and fbw_info["decoded_bytes"] is None
    assert fbw_info["stored_pct"] is None
    fbw_args = ("--backend", "cpu", "-l", "extreme", "-c", "-")
    checked_fbw = run(*fbw_args, input_data=payload).stdout
    plain_fbw = run("--no-stream-checksum", *fbw_args, input_data=payload).stdout
    assert plain_fbw.startswith(b"FBW") and checked_fbw[8:-16] == plain_fbw
    assert json.loads(run("--info", "--json", "-", input_data=checked_fbw).stdout)["checked"]
    run("--info", "-", input_data=checked_fbw[:-1], expected=1)
    wrapper = b"FGAR\x01\0\0\0"
    for malformed in (wrapper, wrapper * 2 + plain, fbw[:6], fbw[:-1], fbw + b"x",
                      b"FBW5\x13\x1a" + bytes(4), b"FULG" + struct.pack("<I", 9999) + end):
        run("--info", "-", input_data=malformed, expected=1)
    # A table install spanning 33 otherwise well-framed records exceeds
    # the decoder limit, even with all 32 linked continuations present.
    install = struct.pack("<III", 64, (1 << 21) | (1 << 20) | 16, 0)
    continuation = struct.pack("<III", 64, (1 << 30) | (1 << 21) | 16, 0) + bytes(16)
    for version in (16, 17, 18):
        header = b"FULG" + struct.pack("<I", version)
        group = install + bytes([33, 1]) + bytes(14) + continuation * 32
        run("--info", "-", input_data=header + group + end, expected=1)
    run("--backend", "cpu", "--json", "-c", source, expected=2)

    j_src = root / "json-src.bin"
    j_src.write_bytes(payload * 50)
    j_comp = json.loads(run("--backend", "cpu", "--json", j_src).stdout.decode())
    assert j_comp["action"] == "compress" and j_comp["input_bytes"] == len(payload) * 50
    j_test = json.loads(run("--test", "--json", j_src.with_name("json-src.bin.fg")).stdout.decode())
    assert j_test["action"] == "test" and j_test["ok"] is True
    j_dec = json.loads(run("-d", "-f", "--json", j_src.with_name("json-src.bin.fg")).stdout.decode())
    assert j_dec["action"] == "decompress" and j_dec["output_bytes"] == len(payload) * 50
    assert j_comp["stored_pct"] == j_comp["ratio_pct"] == j_dec["stored_pct"]
    assert j_dec["stored_pct"] == round(100 * j_dec["input_bytes"] / j_dec["output_bytes"], 2)
    assert j_dec["ratio_pct"] == round(100 * j_dec["output_bytes"] / j_dec["input_bytes"], 2)
    j_batch = json.loads(run("--test", "--json", output, checked_file).stdout.decode())
    assert isinstance(j_batch, list) and len(j_batch) == 2
    missing = root / "missing.fg"
    failed = run("--test", "--json", missing, expected=1)
    failed_obj = json.loads(failed.stdout)
    assert failed_obj["path"] == str(missing) and failed_obj["ok"] is False
    assert "cannot open input" in failed_obj["error"] and b"cannot open input" in failed.stderr
    another = root / "another-missing.fg"
    batch = json.loads(run("--test", "--json", missing, checked_file, another, expected=1).stdout)
    assert batch[0]["path"] == str(missing) and batch[0]["ok"] is False and "cannot open input" in batch[0]["error"]
    assert batch[2]["path"] == str(another) and batch[2]["ok"] is False and "cannot open input" in batch[2]["error"]
    assert batch[1]["ok"] is True and batch[1]["path"] == str(checked_file)
    failed = run("--backend", "cpu", "--json", missing, expected=1)
    failed_obj = json.loads(failed.stdout)
    assert failed_obj["path"] == str(missing) and failed_obj["ok"] is False
    assert "cannot open input" in failed_obj["error"] and b"cannot open input" in failed.stderr

    if POSIX_TARGET:
        original_name = b'bytes-\xc0\xaf-\xed\xa0\x80-\xf4\x90\x80\x80-\xff-"\\\t\x01-' + "東京⚡🗜".encode("utf-8")
        original = os.fsencode(root) + b"/" + original_name
        with open(original, "wb") as file:
            file.write(payload)
        record = json.loads(run("--backend", "cpu", "--json", "--rm", original).stdout)
        display_name = 'bytes-\ufffd\ufffd-\ufffd\ufffd\ufffd-\ufffd\ufffd\ufffd\ufffd-\ufffd-"\\\t\x01-東京⚡🗜'
        assert record["source"].endswith("/" + display_name)
        assert record["destination"] == record["source"] + ".fg"
        assert not os.path.exists(original) and os.path.isfile(original + b".fg")
        run("-d", "--rm", original + b".fg")
        with open(original, "rb") as file:
            assert file.read() == payload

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

    if POSIX_TARGET:
        fifo = root / "remove.fg"
        os.mkfifo(fifo)
        for options in ((), ("-d",)):
            result = subprocess.run([EXE, "--backend", "cpu", "--rm", *options, fifo],
                                    capture_output=True, timeout=5)
            assert result.returncode == 1 and b"--rm requires a regular file" in result.stderr
            assert fifo.is_fifo()
            assert not (root / "remove.fg.fg").exists() and not (root / "remove").exists()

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

    scratch = rec_dir / "sub" / "scratch.tmp"
    scratch.write_bytes(b"leave this file alone")
    excluded = rec_dir / "sub" / "cache"
    excluded.mkdir()
    cached = excluded / "cache.txt"
    cached.write_bytes(b"leave this directory alone")
    run("-r", "--include=**/*.txt", "--exclude=sub/cache", "--rm",
        "--backend", "cpu", rec_dir)
    assert not f1.exists() and not f2.exists()
    assert scratch.read_bytes() == b"leave this file alone"
    assert cached.read_bytes() == b"leave this directory alone"
    assert not scratch.with_suffix(".tmp.fg").exists() and not cached.with_suffix(".txt.fg").exists()
    rec_records = json.loads(run("-r", "--test", "--include", "sub/*.fg", "--json", rec_dir).stdout)
    assert rec_records["path"] == str(f2.with_suffix(".txt.fg"))
    run("-r", "-d", "--exclude", "a.txt.fg", "--rm", rec_dir)
    assert not f1.exists() and f2.read_bytes() == b"beta" * 300
    run("-r", "-d", "--rm", rec_dir)
    assert f1.read_bytes() == b"alpha" * 200
    assert json.loads(run("-r", "--exclude", "a.txt", "--json", "--rm", f1).stdout) == []
    assert f1.exists() and not f1.with_suffix(".txt.fg").exists()

    many = root / "many files"
    packed_many = root / "many archives"
    restored_many = root / "many restores"
    for folder in (many, packed_many, restored_many):
        folder.mkdir()
    originals = [many / f"sample-{i:02}.bin" for i in range(25)]
    for i, path in enumerate(originals):
        path.write_bytes(bytes([i]) * (4097 * i))
    records = json.loads(run("-r", "--backend", "cpu", "--json", "--output-dir-flat",
                             packed_many, many).stdout)
    archives = [packed_many / (path.name + ".fg") for path in originals]
    assert sorted(Path(record["destination"]) for record in records) == archives
    protected = restored_many / originals[9].name
    protected.write_bytes(b"keep me")
    run("-d", "--output-dir-flat", restored_many, *archives, expected=1)
    assert protected.read_bytes() == b"keep me"
    records = json.loads(run("-d", "-f", "--json", "--output-dir-flat", restored_many,
                             *reversed(archives)).stdout)
    assert [Path(record["destination"]) for record in records] == [
        restored_many / path.name for path in reversed(originals)]
    for path in originals:
        assert (restored_many / path.name).read_bytes() == path.read_bytes()

    # Parallel publication must keep diagnostics in argument order and sync
    # restored files before removing the corresponding archives.
    order = archives[::2] + archives[1::2]
    verbose = run("-dfv", "--rm", "--output-dir-flat", restored_many, *order)
    assert [line.split(" [cpu]:", 1)[0] for line in verbose.stderr.decode().splitlines()] == [
        str(path) for path in order]
    assert all(not path.exists() for path in archives)
    for path in originals:
        assert (restored_many / path.name).read_bytes() == path.read_bytes()

    flat = root / "flat archives"
    flat.mkdir()
    restored = root / "flat restores"
    restored.mkdir()
    first = flat / "a.txt.fg"
    second = flat / "b.txt.fg"
    summary = json.loads(run("--backend", "cpu", "--json", "--output-dir-flat", flat, f1, f2).stdout)
    assert [Path(item["destination"]) for item in summary] == [first, second]
    assert set(flat.iterdir()) == {first, second}
    assert not f1.with_suffix(".txt.fg").exists() and not f2.with_suffix(".txt.fg").exists()
    run("-d", f"--output-dir-flat={restored}", first, second)
    assert (restored / f1.name).read_bytes() == f1.read_bytes()
    assert (restored / f2.name).read_bytes() == f2.read_bytes()
    run("-d", "--output-dir-flat", restored, first, expected=1)
    run("-d", "-f", "--output-dir-flat", restored, first)
    run("--output-dir-flat", root / "missing directory", f1, expected=1)
    run("-r", "--exclude", "*", "--output-dir-flat", root / "missing directory", f1, expected=1)
    assert json.loads(run("-r", "--exclude", "*", "--json", "--output-dir-flat", flat, f1).stdout) == []
    run("--output-dir-flat", flat, rec_dir, expected=1)
    run("--output-dir-flat", flat, "-", input_data=b"data", expected=2)
    run("--output-dir-flat", flat, "-c", f1, expected=2)
    run("--output-dir-flat", flat, "-o", root / "conflict", f1, expected=2)
    run("--output-dir-flat", flat, "--test", first, expected=2)
    run("-d", "--output-dir-flat", restored, f1, expected=1)

    collision = rec_dir / "sub" / f1.name
    collision.write_bytes(b"a different file with the same basename")
    failure = run("--backend", "cpu", "-f", "--rm", "--output-dir-flat", flat,
                  f2, f1, collision, expected=1)
    assert b"multiple inputs have the same output filename" in failure.stderr
    assert f1.exists() and f2.exists() and collision.exists()
    assert set(flat.iterdir()) == {first, second}
    collision.unlink()

    # Filesystems that fold case can alias names beyond the exact-name preflight.
    upper = rec_dir / "UPPER.txt"
    lower = rec_dir / "sub" / "upper.txt"
    upper.write_bytes(b"upper")
    lower.write_bytes(b"lower")
    folded = (flat / "A.txt.fg").exists()
    run("--backend", "cpu", "-f", "--rm", "--output-dir-flat", flat, upper, lower,
        expected=1 if folded else 0)
    assert not upper.exists() and lower.exists() == folded
    assert run("-d", "-c", flat / "UPPER.txt.fg").stdout == b"upper"
    if not folded:
        assert run("-d", "-c", flat / "upper.txt.fg").stdout == b"lower"
        (flat / "upper.txt.fg").unlink()
    (flat / "UPPER.txt.fg").unlink()
    if folded:
        assert lower.read_bytes() == b"lower"
        lower.unlink()

    run("--backend", "cpu", "-f", "-r", "--include", "*.txt", "--exclude", "sub/cache",
        "--output-dir-flat", flat, rec_dir)
    assert set(flat.iterdir()) == {first, second}
    if "--archive" in help_output:
        tree_archive = root / "flat-input.tar.fg"
        run("--backend", "cpu", "-a", "-o", tree_archive, f1)
        run("-d", "--output-dir-flat", restored, tree_archive, expected=1)
        assert not (restored / "flat-input.tar").exists()
    run("-d", "-f", "--rm", "--output-dir-flat", restored, first, second)
    assert not list(flat.iterdir())
    assert (restored / f1.name).read_bytes() == f1.read_bytes()
    assert (restored / f2.name).read_bytes() == f2.read_bytes()

    unsupported = run("--exclude", "*.tmp", "--rm", scratch, expected=2)
    assert b"--include/--exclude" in unsupported.stderr and scratch.exists()
    run("--test", "--exclude", "*.tmp", output, expected=2)
    run("-d", "--include", "*.txt", "-o", root / "filtered", output,
        expected=1 if "--archive" in help_output else 2)
    assert not (root / "filtered").exists()

    if POSIX_TARGET:
        inaccessible = rec_dir / "sub"
        inaccessible.chmod(0)
        try:
            if not os.access(inaccessible, os.R_OK | os.X_OK):
                failed = run("--backend", "cpu", "-r", "--rm", f1, rec_dir, expected=1)
                assert b"directory traversal failed" in failed.stderr and b"sub" in failed.stderr
                assert f1.read_bytes() == b"alpha" * 200
                assert not f1.with_suffix(".txt.fg").exists()
                run("--backend", "cpu", "-r", "--exclude", "sub", rec_dir)
                assert f1.with_suffix(".txt.fg").exists()
        finally:
            inaccessible.chmod(0o700)
        assert f2.read_bytes() == b"beta" * 300
        assert not f2.with_suffix(".txt.fg").exists()

    assert not list(root.glob(".fulgur-*.tmp"))
