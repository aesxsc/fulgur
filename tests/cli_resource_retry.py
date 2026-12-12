"""Exercise the fault-injected CUDA CLI on a host with a usable CUDA device."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


exe = Path(sys.argv[1]).resolve()


def run(*args, fault=None, data=None, success=True):
    env = dict(os.environ)
    env.pop("FULGUR_TEST_CUDA_FAILURE", None)
    if fault:
        env["FULGUR_TEST_CUDA_FAILURE"] = fault
    result = subprocess.run([exe, *args], input=data, capture_output=True, env=env, timeout=30)
    assert result.returncode == (0 if success else 1), result.stderr
    return result


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source, other, output = (root / name for name in ("input", "other", "archive.fg"))
    original = b"GPU retry must restart from the beginning\n" * 8192
    source.write_bytes(original)
    other.write_bytes(original[::-1])
    args = ("-l", "high", "-v")
    retry = b"Retrying on CPU"
    marker = b"injected partial output"
    expected = run(*args, "--backend", "cpu", "-c", source).stdout
    assert len(expected) < 256 << 10
    assert b" [cuda]:" in run(*args, "--backend", "cuda", "-c", source).stderr

    for fault in ("memory", "gpu"):
        output.write_bytes(b"previous archive")
        result = run(*args, "-f", "-o", output, source, fault=fault)
        assert not result.stdout and retry in result.stderr and b" [cpu]:" in result.stderr
        assert output.read_bytes() == expected
        assert run("-d", "-c", output).stdout == original
        assert not list(root.glob(".fulgur-*.tmp"))

    checked = (*args, "--stream-checksum")
    checked_cpu = run(*checked, "--backend", "cpu", "-c", source).stdout
    assert checked_cpu.startswith(b"FGIC") and len(checked_cpu) < 256 << 10
    for fault in ("memory", "gpu"):
        result = run(*checked, "-f", "-o", output, source, fault=fault)
        assert not result.stdout and retry in result.stderr and b" [cpu]:" in result.stderr
        assert output.read_bytes() == checked_cpu
        run("--test", output)
        assert run("-d", "-c", output).stdout == original
        assert not list(root.glob(".fulgur-*.tmp"))

    quiet = run("-l", "high", "-q", "-f", "-o", output, source, fault="memory")
    assert not quiet.stderr and output.read_bytes() == expected
    output.write_bytes(b"preserve the previous archive")
    for options, fault in (((), "io"), (("--backend", "cuda"), "gpu"), ((), "both")):
        result = run(*args, *options, "-f", "-o", output, source, fault=fault, success=False)
        assert (retry in result.stderr) == (fault == "both")
        assert not result.stdout and output.read_bytes() == b"preserve the previous archive"
        assert not list(root.glob(".fulgur-*.tmp"))

    stdout = run(*args, "-c", source, fault="memory", success=False)
    assert stdout.stdout.startswith(marker) and retry not in stdout.stderr
    stdin = run(*args, "-f", "-o", output, "-", fault="memory", data=original, success=False)
    assert retry not in stdin.stderr and output.read_bytes() == b"preserve the previous archive"
    assert not list(root.glob(".fulgur-*.tmp"))

    batch = run(*args, source, other, fault="gpu")
    assert batch.stderr.count(retry) == 1 and batch.stderr.count(b" [cpu]:") == 2
    for path in (source, other):
        assert run("-d", "-c", path.with_suffix(".fg")).stdout == path.read_bytes()

print("CUDA resource retry fault checks passed")
