"""Exercise transactional CUDA-to-CPU retry on a host with a usable device."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


exe = Path(sys.argv[1]).resolve()
cuda_probe = Path(sys.argv[2]).resolve()


TIMEOUT = int(os.environ.get("FULGUR_TEST_TIMEOUT", "90"))


def run(*args, fault=None, decode_fault=None, data=None, stdin=None, success=True):
    env = dict(os.environ)
    env.pop("FULGUR_TEST_CUDA_FAILURE", None)
    env.pop("FULGUR_TEST_CUDA_DECODE_FAILURE", None)
    # Keep the auto-CUDA retry scenario compact while exercising the real cutoff.
    env["FULGUR_AUTO_LIMIT_MIB"] = "64"
    if fault:
        env["FULGUR_TEST_CUDA_FAILURE"] = fault
    if decode_fault:
        env["FULGUR_TEST_CUDA_DECODE_FAILURE"] = decode_fault
    result = subprocess.run([exe, *args], input=data, stdin=stdin, capture_output=True,
                            env=env, timeout=TIMEOUT)
    assert result.returncode == (0 if success else 1), result.stderr
    return result


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source, other, output = (root / name for name in ("input", "other", "archive.fg"))
    # Exceed both the 64 MiB file override and the 8 MiB archive probe.
    original = b"GPU retry must restart from the beginning\n" * (2500 << 10)
    source.write_bytes(original)
    other.write_bytes(original[::-1])
    checked = ("-v",)  # Exercise the default High preset.
    args = (*checked, "--no-stream-checksum")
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
    assert b" [cuda - high]:" in cuda.stderr

    for fault in ("memory", "gpu"):
        output.write_bytes(b"previous archive")
        result = run(*args, "-f", "-o", output, source, fault=fault)
        assert not result.stdout and retry in result.stderr and b" [cpu - high]:" in result.stderr
        assert output.read_bytes() == expected
        assert run("-d", "-c", output).stdout == original
        assert not list(root.glob(".fulgur-*.tmp"))

    checked_cpu = run(*checked, "--backend", "cpu", "-c", source).stdout
    assert checked_cpu.startswith(b"FGIC") and len(checked_cpu) < 256 << 10
    for fault in ("memory", "gpu"):
        result = run(*checked, "-f", "-o", output, source, fault=fault)
        assert not result.stdout and retry in result.stderr and b" [cpu - high]:" in result.stderr
        assert output.read_bytes() == checked_cpu
        run("--test", output)
        assert run("-d", "-c", output).stdout == original
        assert not list(root.glob(".fulgur-*.tmp"))

    quiet = run("-l", "high", "-q", "-f", "-o", output, source, fault="memory")
    assert not quiet.stderr and output.read_bytes() == checked_cpu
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

    # A regular stdin can be retried without reading before its inherited offset.
    prefix = b"skip this prefix\n"
    redirected_source = root / "redirected-source"
    redirected_source.write_bytes(prefix + original)
    with redirected_source.open("rb") as stream:
        stream.seek(len(prefix))
        result = run(*checked, "-f", "-o", output, fault="memory", stdin=stream)
    assert retry in result.stderr and b" [cpu - high]:" in result.stderr
    assert output.read_bytes() == checked_cpu
    assert not list(root.glob(".fulgur-*.tmp"))

    batch = run(*args, source, other, fault="gpu")
    assert batch.stderr.count(retry) == 1 and batch.stderr.count(b" [cpu - high]:") == 2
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
        checked_input.write_bytes(prefix + packed)
        with checked_input.open("rb") as stream:
            stream.seek(len(prefix))
            result = run("-v", "-d", "-f", "-o", restored, "-", stdin=stream, decode_fault="gpu")
        assert retry in result.stderr and b" [cpu]:" in result.stderr
        assert restored.read_bytes() == plain and not list(root.glob(".fulgur-*.tmp"))
        checked_input.write_bytes(packed)
        for opts, fault in ((("--backend", "cuda"), "gpu"), ((), "bad-data")):
            result = run(*opts, *decode, decode_fault=fault, success=False)
            assert retry not in result.stderr and restored.read_bytes() == plain
            assert not list(root.glob(".fulgur-*.tmp"))
        result = run("-d", "-c", checked_input, decode_fault="gpu", success=False)
        assert result.stdout.startswith(marker) and retry not in result.stderr
        result = run("-d", "--backend", "cuda", "-f", "-o", restored, "-",
                     data=packed, decode_fault="gpu", success=False)
        assert retry not in result.stderr and restored.read_bytes() == plain

        result = run("--test", "--json", checked_input, decode_fault="memory")
        report = json.loads(result.stdout)
        assert report["ok"] and report["backend"] == "cpu", report
        assert report["compressed_bytes"] == len(packed) and not result.stderr, report

    if "--archive" in sys.argv[3:]:
        tree = root / "tree"
        tree.mkdir()
        (tree / "member").write_bytes(original)
        for opts in (checked, args):
            for fault in ("memory", "gpu"):
                result = run(*opts, "-f", "-o", output, tree, fault=fault)
                assert retry in result.stderr and b" [cpu - high]:" in result.stderr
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

    if {"--archive", "--device-api"}.issubset(sys.argv[3:]):
        tree = root / "recovery-tree"
        tree.mkdir()
        members = {"00-first": b"complete member\n", "10-larger": original[:512 << 10],
                   "20-last": b"member after the fault\n"}
        for name, data in members.items():
            (tree / name).write_bytes(data)
        archive = root / "recovery.tar.fg"
        run("--stream-checksum", "--backend", "cpu", "-o", archive, tree)
        archive_bytes = archive.read_bytes()
        expected_list = json.loads(run("--list", "--json", "--backend", "cpu", archive).stdout)

        result = run("--test", "--json", archive, decode_fault="archive-memory")
        report = json.loads(result.stdout)
        assert report["ok"] and report["backend"] == "cpu", report
        assert report["compressed_bytes"] == len(archive_bytes) and not result.stderr, report

        for action, fault in (("-x", "archive-memory"), ("-d", "archive-gpu")):
            restored = root / f"extracted-{fault}"
            result = run("-v", action, "-o", restored, archive, decode_fault=fault)
            assert retry in result.stderr and b" [cpu]:" in result.stderr
            assert {p.name: p.read_bytes() for p in (restored / tree.name).iterdir()} == members
            assert not list(root.glob(".fulgur-*.tmp"))

        redirected = root / "prefixed-archive"
        redirected.write_bytes(prefix + archive_bytes)
        with redirected.open("rb") as stream:
            stream.seek(len(prefix))
            result = run("--list", "--json", "-", stdin=stream, decode_fault="archive-gpu")
        report = json.loads(result.stdout)
        assert not result.stderr and report["backend"] == "cpu", report
        for key in ("members", "total_members", "total_bytes", "skipped"):
            assert report[key] == expected_list[key], report

        restored = root / "failed-extraction"
        result = run("-x", "-o", restored, "--backend", "cuda", archive,
                     decode_fault="archive-gpu", success=False)
        assert retry not in result.stderr and b"CUDA operation failed" in result.stderr, result.stderr
        assert not restored.exists() and not list(root.glob(".fulgur-*.tmp"))

        result = run("-x", "-O", archive, decode_fault="archive-gpu", success=False)
        assert retry not in result.stderr and result.stdout.startswith(members["00-first"])
        result = run("--list", archive, decode_fault="archive-gpu", success=False)
        assert retry not in result.stderr and b"00-first" in result.stdout
        result = run("--test", "--backend", "cuda", "-", data=archive_bytes,
                     decode_fault="archive-memory", success=False)
        assert retry not in result.stderr and not result.stdout

print("CUDA resource retry fault checks passed")
