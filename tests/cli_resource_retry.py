"""Exercise transactional CUDA-to-CPU retry on a host with a usable device."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


exe = Path(sys.argv[1]).resolve()
cuda_probe = Path(sys.argv[2]).resolve()


def run(*args, fault=None, decode_fault=None, data=None, success=True):
    env = dict(os.environ)
    env.pop("FULGUR_TEST_CUDA_FAILURE", None)
    env.pop("FULGUR_TEST_CUDA_DECODE_FAILURE", None)
    # Keep the auto-CUDA retry scenario compact while exercising the real cutoff.
    env["FULGUR_AUTO_LIMIT_MIB"] = "64"
    if fault:
        env["FULGUR_TEST_CUDA_FAILURE"] = fault
    if decode_fault:
        env["FULGUR_TEST_CUDA_DECODE_FAILURE"] = decode_fault
    result = subprocess.run([exe, *args], input=data, capture_output=True, env=env, timeout=30)
    assert result.returncode == (0 if success else 1), result.stderr
    return result


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source, other, output = (root / name for name in ("input", "other", "archive.fg"))
    # Stay above the named High software cutoff while keeping the archive small.
    original = b"GPU retry must restart from the beginning\n" * (2500 << 10)
    source.write_bytes(original)
    other.write_bytes(original[::-1])
    args = ("-l", "high", "-v")
    retry = b"Retrying on CPU"
    marker = b"injected partial output"
    expected = run(*args, "--backend", "cpu", "-c", source).stdout
    assert len(expected) < 256 << 10
    available = subprocess.run([cuda_probe], capture_output=True, timeout=30)
    if available.returncode == 77:
        raise SystemExit(77)
    assert available.returncode == 0, available.stderr
    cuda = subprocess.run([exe, *args, "--backend", "cuda", "-c", source],
                          capture_output=True, timeout=30)
    assert cuda.returncode == 0, cuda.stderr
    assert b" [cuda]:" in cuda.stderr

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

    if "--device-api" in sys.argv[3:]:
        # The test CLI uses a lower auto cutoff. Keep the restore smaller
        # than the injected write to verify truncation as well as rewind.
        plain = b"checked CPU restoration after CUDA allocation failure\n" * 1024
        checked_input, restored = root / "checked.fg", root / "restored"
        packed = run("--backend", "cpu", "--stream-checksum", "-c", "-", data=plain).stdout
        assert len(packed) >= 64
        checked_input.write_bytes(packed)
        decode = ("-d", "-f", "-o", restored, checked_input)
        for fault in ("memory", "gpu"):
            restored.write_bytes(b"previous output")
            result = run("-v", *decode, decode_fault=fault)
            assert retry in result.stderr and b" [cpu]:" in result.stderr
            assert restored.read_bytes() == plain
            assert not list(root.glob(".fulgur-*.tmp"))
        result = run("--json", *decode, decode_fault="memory")
        report = json.loads(result.stdout)
        assert report["backend"] == "cpu" and report["input_bytes"] == len(packed), report
        assert report["output_bytes"] == len(plain) and not result.stderr, report
        for opts, fault in ((("--backend", "cuda"), "gpu"), ((), "bad-data")):
            result = run(*opts, *decode, decode_fault=fault, success=False)
            assert retry not in result.stderr and restored.read_bytes() == plain
            assert not list(root.glob(".fulgur-*.tmp"))
        result = run("-d", "-c", checked_input, decode_fault="gpu", success=False)
        assert result.stdout.startswith(marker) and retry not in result.stderr
        result = run("-d", "--backend", "cuda", "-f", "-o", restored, "-",
                     data=packed, decode_fault="gpu", success=False)
        assert retry not in result.stderr and restored.read_bytes() == plain

    if "--archive" in sys.argv[3:]:
        tree = root / "tree"
        tree.mkdir()
        (tree / "member").write_bytes(original)
        for opts in (args, checked):
            for fault in ("memory", "gpu"):
                result = run(*opts, "-f", "-o", output, tree, fault=fault)
                assert retry in result.stderr and b" [cpu]:" in result.stderr
                assert marker not in output.read_bytes()
                run("--test", output)
                restored = root / f"restored-{len(opts)}-{fault}"
                run("-x", "-o", restored, output)
                assert (restored / "tree" / "member").read_bytes() == original
            for backend, fault in (((), "io"), (("--backend", "cuda"), "gpu"), ((), "both")):
                previous = output.read_bytes()
                result = run(*opts, *backend, "-f", "-o", output, tree, fault=fault, success=False)
                assert (retry in result.stderr) == (fault == "both")
                assert output.read_bytes() == previous
            stdout = run(*opts, "-c", tree, fault="gpu", success=False)
            assert marker in stdout.stdout and retry not in stdout.stderr
            assert not list(root.glob(".fulgur-*.tmp"))

print("CUDA resource retry fault checks passed")
