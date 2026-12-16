"""Exercise the CUDA CLI's auto routing and explicit overrides."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


if not __debug__:
    sys.exit("Backend validation requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
parser.add_argument("exe", type=Path)
parser.add_argument("device_api", nargs="?", choices=("0", "1"), default="1")
parser.add_argument("--require-gpu", action="store_true")
parser.add_argument("--balanced-version", type=int, choices=(7, 17), default=17)
parser.add_argument("--cpu-high-version", type=int, choices=(7, 10), default=10)
parser.add_argument("--high-version", type=int, choices=(7, 18), default=18)
args = parser.parse_args()
EXE = args.exe.resolve()
os.environ.pop("FULGUR_AUTO_LIMIT_MIB", None)


def call(*args, data=None, stdin=None, check=True, env=None):
    return subprocess.run([EXE, *args], input=data, stdin=stdin, capture_output=True, check=check, env=env)


def check_stream(result, backend, expected):
    assert b" [" + backend + b"]:" in result.stderr, result.stderr
    assert call("-q", "-d", "-c", "-", data=result.stdout).stdout == expected


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source = root / "input"
    # An impossible device distinguishes path preflight from CUDA startup failure.
    unavailable = ("--device", "2147483647")
    missing = call(*unavailable, source, check=False)
    assert missing.returncode == 1 and b"cannot open input" in missing.stderr, missing.stderr
    source.write_bytes(b"input")
    for flags in ((), ("-qv",), ("--backend=cpu",)):
        assert not call(*flags, "-c", source).stderr
    report = call("-v", "--json", "-o", root / "report.fg", source)
    assert not report.stderr and json.loads(report.stdout)["backend"] == "cpu"
    archive = source.with_suffix(".fg")
    archive.write_bytes(b"existing archive")
    occupied = call(*unavailable, source, check=False)
    assert occupied.returncode == 1 and b"destination exists" in occupied.stderr, occupied.stderr
    bad_target = call(*unavailable, "-o", root / "absent" / "output.fg", source, check=False)
    assert bad_target.returncode == 1 and b"cannot open destination" in bad_target.stderr, bad_target.stderr
    failed = call(*unavailable, "-f", source, check=False)
    assert failed.returncode == 1 and not failed.stdout, failed.stderr
    assert archive.read_bytes() == b"existing archive"
    assert not list(root.glob(".fulgur-*.tmp"))

    # Count a sparse second input toward the batch size. Its occupied destination
    # stops the CLI before it reads up to 1 GiB of padding.
    first = root / "first"
    first.write_bytes(b"x")
    first_archive = first.with_suffix(".fg")

    def within_limit(preset, total):
        with source.open("wb") as stream:
            stream.truncate(total - 1)
        result = call("-v", "-l", preset, first, source, check=False)
        assert result.returncode == 1 and b"destination exists" in result.stderr, result.stderr
        assert call("-dc", first_archive).stdout == b"x"
        first_archive.unlink()
        if b"auto backend: cpu (within the regular-file size threshold)" in result.stderr:
            return True
        assert (b"auto backend: cuda" in result.stderr or
                b"auto backend: cpu (CUDA unavailable" in result.stderr), result.stderr
        return False

    if sys.platform == "linux" and hasattr(os, "sched_getaffinity"):
        wide = len(os.sched_getaffinity(0)) >= 16
    else:
        # Python and C++ can report different thread counts across processor groups.
        wide = within_limit("high", (4 << 20) + 1)
    for preset, limit_mib in (("fast", 1024 if wide else 64),
                              ("balanced", 256 if wide else 32),
                              ("high", 256 if wide else 4)):
        assert within_limit(preset, limit_mib << 20), preset
        assert not within_limit(preset, (limit_mib << 20) + 1), preset

    expected = bytes(2 << 20)
    source.write_bytes(expected)
    default = call("-v", "-c", source)
    check_stream(default, b"cpu", expected)
    assert default.stdout == call("--backend", "cpu", "-l", "high", "-c", source).stdout
    info = json.loads(call("--info", "--json", "-", data=default.stdout).stdout)
    assert info["checked"] and info["version"] == args.cpu_high_version, info

    auto_env = os.environ.copy()
    auto_env["FULGUR_AUTO_LIMIT_MIB"] = "1"
    forced = call("-v", "--backend", "cuda", "-l", "high", "-c", source, check=False)
    if args.require_gpu and forced.returncode:
        sys.exit(f"Required CUDA compression failed: {forced.stderr.decode(errors='replace').strip()}")
    if forced.returncode == 0:
        check_stream(forced, b"cuda", expected)
        assert b"auto backend:" not in forced.stderr
        default = call("-v", "-c", source, env=auto_env)
        check_stream(default, b"cuda", expected)
        assert default.stdout == forced.stdout
        info = json.loads(call("--info", "--json", "-", data=default.stdout).stdout)
        assert info["checked"] and info["version"] == args.high_version, info
        check_stream(call("-v", "-l", "high", "-c", "-", data=expected), b"cuda", expected)
        source.write_bytes(expected + b"b")
        selected = call("-v", "-l", "high", "-c", source, env=auto_env)
        check_stream(selected, b"cuda", expected + b"b")
        assert b"auto backend: cuda" in selected.stderr
        with source.open("rb") as redirected:
            check_stream(call("-v", "-l", "high", stdin=redirected, env=auto_env),
                         b"cuda", expected + b"b")
            # A caller can pass an open file with a nonzero position.
            redirected.seek((1 << 20) + 1)
            suffix = expected[redirected.tell():] + b"b"
            check_stream(call("-v", "-l", "high", "-c", "-", stdin=redirected, env=auto_env),
                         b"cpu", suffix)

        if hasattr(os, "sched_setaffinity"):
            # A restricted process must use the narrow cutoffs even on wide hosts.
            allowed = os.sched_getaffinity(0)
            try:
                os.sched_setaffinity(0, sorted(allowed)[:2])
                for extra, backend in ((0, b"cpu"), (1, b"cuda")):
                    pinned = bytes((4 << 20) + extra)
                    source.write_bytes(pinned)
                    check_stream(call("-v", "-l", "high", "-c", source), backend, pinned)
            finally:
                os.sched_setaffinity(0, allowed)

        second = root / "second"
        second.write_bytes(b"c")
        batch_env = os.environ.copy()
        batch_env["FULGUR_AUTO_LIMIT_MIB"] = "2"
        for data, backend in ((expected[:-1], b"cpu"), (expected, b"cuda")):
            source.write_bytes(data)
            result = call("-v", "-f", "-l", "high", source, second, env=batch_env)
            assert result.stderr.count(b"auto backend: " + backend) == 1, result.stderr
            assert result.stderr.count(b" [" + backend + b"]:") == 2, result.stderr
            for original in (source, second):
                archive = original.with_suffix(".fg")
                assert call("-q", "-d", "-c", archive).stdout == original.read_bytes()

        # Check the writer generation, then exercise explicit GPU restoration.
        gpu_sample = (bytes(range(251)) * 6000)  # ~1.5 MiB (> 512 KiB GPU decode threshold)
        gpu_src = root / "gpu-decode-src.bin"
        gpu_src.write_bytes(gpu_sample)
        for preset, expected_version in (("fast", 7),
                                         ("balanced", args.balanced_version),
                                         ("high", args.high_version)):
            gpu_fg = root / f"{preset}.fg"
            call("--backend", "cuda", "-l", preset, "-o", gpu_fg, gpu_src)
            info = json.loads(call("--info", "--json", gpu_fg).stdout)
            assert info["format"] == "FULG" and info["version"] == expected_version, info
            assert info["checked"] and info["decoded_bytes"] == len(gpu_sample), info
            assert call("-d", "--backend", "cpu", "-c", gpu_fg).stdout == gpu_sample
            if args.device_api == "0":
                result = call("-d", "--backend", "cuda", "-c", gpu_fg, check=False)
                assert result.returncode == 2 and b"no CUDA decoder" in result.stderr
                assert call("-d", "-c", gpu_fg).stdout == gpu_sample
            else:
                gpu_out = root / f"{preset}.bin"
                dec_res = call("-v", "-d", "--backend", "cuda", "-o", gpu_out, gpu_fg)
                assert b" [cuda]:" in dec_res.stderr, dec_res.stderr
                assert b"bytes restored in" in dec_res.stderr and b"% of input" not in dec_res.stderr
                assert gpu_out.read_bytes() == gpu_sample
                test_res = call("-v", "-t", "--backend", "cuda", gpu_fg)
                assert b" [cuda]:" in test_res.stderr, test_res.stderr

    if sys.platform == "linux":
        # Automatic mode must keep working when a CUDA build runs without an
        # available device. Match its software stream against an explicit CPU run.
        no_device_env = auto_env.copy()
        no_device_env["CUDA_VISIBLE_DEVICES"] = ""
        no_device_source = root / "no-device-input"
        for preset in ("fast", "balanced", "high", "max-ratio"):
            size = (64 << 10) + 1 if preset == "max-ratio" else (1 << 20) + 1
            with no_device_source.open("wb") as stream:
                stream.truncate(size)
            options = () if preset == "high" else ("-l", preset)
            expected = call("-q", "--backend", "cpu", *options, "-c", no_device_source).stdout
            automatic = call("-v", *options, "-c", no_device_source,
                             env=no_device_env)
            assert b" [cpu]:" in automatic.stderr, automatic.stderr
            if preset != "max-ratio":
                assert b"auto backend: cpu (CUDA unavailable" in automatic.stderr
            assert automatic.stdout == expected
            assert call("-q", "-d", "-c", "-", data=automatic.stdout,
                        env=no_device_env).stdout == bytes(size)

        protected = root / "protected.fg"
        protected.write_bytes(b"keep this destination")
        forced = call("-f", "--backend", "cuda", "-o", protected,
                      no_device_source, check=False, env=no_device_env)
        assert forced.returncode == 1, forced.stderr
        assert protected.read_bytes() == b"keep this destination"
