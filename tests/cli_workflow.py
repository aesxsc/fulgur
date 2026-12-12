"""Exercise ordinary CPU CLI workflows through the installed-style executable."""
import errno
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path


EXE = Path(sys.argv[1]).resolve()


def run(*args, input_data=None, stdin=None, expected=0):
    result = subprocess.run(
        [EXE, *args], input=input_data, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert result.returncode == expected, (args, result.returncode, result.stderr)
    return result


with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    help_output = run("--help").stdout.decode()
    assert "Usage: fulgur" in help_output
    assert "Examples:" in help_output
    assert "--force" in help_output
    version_output = run("--version").stdout.decode().strip()
    assert version_output.startswith("fulgur ")
    invalid = run("--definitely-invalid", expected=2)
    assert b"See --help" in invalid.stderr

    empty = root / "empty"
    empty.write_bytes(b"")
    run("-q", "--backend", "cpu", "-o", root / "empty.fg", empty)
    assert run("--test", root / "empty.fg").stdout == b""
    run("-q", "-d", "-o", root / "empty.restored", root / "empty.fg")
    assert (root / "empty.restored").read_bytes() == b""

    payload = b"ordinary stdin and output workflow\x00\n"
    encoded = run("-q", "--backend", "cpu", "-c", "-", input_data=payload).stdout
    restored = run("-q", "-d", "-c", "-", input_data=encoded).stdout
    assert restored == payload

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
    run("-q", "--backend", "cpu", "-o", output, source)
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
    proc = subprocess.Popen(
        [EXE, "-q", "--backend", "cpu", "-o", racing, "-"],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10
        while not list(root.glob(".fulgur-*.tmp")):
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        racing.write_bytes(payload)
        _, stderr = proc.communicate(payload, timeout=10)
        assert proc.returncode == 1, stderr
        assert b"racing.fg: cannot publish destination:" in stderr
        assert racing.read_bytes() == payload
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    if sys.platform.startswith("linux"):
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

        if Path("/dev/full").exists():
            with open("/dev/full", "wb") as full:
                failure = subprocess.run(
                    [EXE, "-q", "--backend", "cpu", "-c", source],
                    stdout=full,
                    stderr=subprocess.PIPE,
                )
            assert failure.returncode == 1, failure.stderr
            assert b"cannot flush output:" in failure.stderr

            large_archive = root / "large.fg"
            run("-q", "--backend", "cpu", "-o", large_archive, "-", input_data=bytes(128 * 1024))
            with open("/dev/full", "wb") as full:
                failure = subprocess.run(
                    [EXE, "-q", "-d", "-c", large_archive], stdout=full, stderr=subprocess.PIPE
                )
            assert failure.returncode == 1, failure.stderr
            assert b"cannot write output:" in failure.stderr

    assert not list(root.glob(".fulgur-*.tmp"))
