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

    fast_limit = 64 << 20
    balanced_limit = 32 << 20
    # Use the CLI's own hardware-concurrency result. Processor counts
    # reported by Python can differ under affinity and processor groups.
    with source.open("wb") as stream:
        stream.truncate(fast_limit + 1)
    probe = call("-v", "-c", source)
    wide = b" [cpu]:" in probe.stderr
    high_limit = (96 if wide else 4) << 20
    for preset, limit in (("fast", fast_limit), ("balanced", balanced_limit), ("high", high_limit)):
        expected = bytes(limit)
        with source.open("wb") as stream:
            stream.truncate(limit)
        auto = call("-v", "-l", preset, "-c", source)
        check_stream(auto, b"cpu", expected)
        assert call("-q", "--backend", "cpu", "-l", preset, "-c", source).stdout == auto.stdout

    expected = bytes(2 << 20)
    source.write_bytes(expected)
    auto_env = os.environ.copy()
    auto_env["FULGUR_AUTO_LIMIT_MIB"] = "1"
    forced = call("-v", "--backend", "cuda", "-l", "high", "-c", source, check=False)
    if args.require_gpu and forced.returncode:
        sys.exit(f"Required CUDA compression failed: {forced.stderr.decode(errors='replace').strip()}")
    if forced.returncode == 0:
        check_stream(forced, b"cuda", expected)
        check_stream(call("-v", "-l", "high", "-c", "-", data=expected), b"cuda", expected)
        source.write_bytes(expected + b"b")
        check_stream(call("-v", "-l", "high", "-c", source, env=auto_env), b"cuda", expected + b"b")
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
            assert result.stderr.count(b" [" + backend + b"]:") == 2, result.stderr
            for original in (source, second):
                archive = original.with_suffix(".fg")
                assert call("-q", "-d", "-c", archive).stdout == original.read_bytes()

        # Fast's cutoff also applies when no preset is given.
        route = b"cpu" if wide else b"cuda"
        with source.open("wb") as stream:
            stream.truncate(fast_limit + 1)
        check_stream(call("-v", "-c", source), route, bytes(fast_limit + 1))
        with source.open("wb") as stream:
            stream.truncate(balanced_limit + 1)
        check_stream(call("-v", "-l", "balanced", "-c", source), route, bytes(balanced_limit + 1))

        # Check the writer generation, then exercise explicit GPU restoration.
        gpu_sample = (bytes(range(251)) * 6000)  # ~1.5 MiB (> 512 KiB GPU decode threshold)
        gpu_src = root / "gpu-decode-src.bin"
        gpu_src.write_bytes(gpu_sample)
        for preset, expected_version in (("fast", 7),
                                         ("balanced", args.balanced_version),
                                         ("high", args.high_version)):
            gpu_fg = root / f"{preset}.fg"
            call("--backend", "cuda", "-l", preset, "--stream-checksum", "-o", gpu_fg, gpu_src)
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
                assert gpu_out.read_bytes() == gpu_sample
                test_res = call("-v", "-t", "--backend", "cuda", gpu_fg)
                assert b" [cuda]:" in test_res.stderr, test_res.stderr

    if sys.platform == "linux":
        # Automatic mode must keep working when a CUDA build runs without an
        # available device. Match its software stream against an explicit CPU run.
        no_device_env = auto_env.copy()
        no_device_env["CUDA_VISIBLE_DEVICES"] = ""
        no_device_source = root / "no-device-input"
        for preset, size in (("fast", fast_limit + 1),
                             ("balanced", balanced_limit + 1),
                             ("high", high_limit + 1),
                             ("max-ratio", (64 << 10) + 1)):
            with no_device_source.open("wb") as stream:
                stream.truncate(size)
            options = () if preset == "fast" else ("-l", preset)
            expected = call("-q", "--backend", "cpu", *options, "-c", no_device_source).stdout
            automatic = call("-v", *options, "-c", no_device_source,
                             env=no_device_env)
            assert b" [cpu]:" in automatic.stderr, automatic.stderr
            assert automatic.stdout == expected
            assert call("-q", "-d", "-c", "-", data=automatic.stdout,
                        env=no_device_env).stdout == bytes(size)

        protected = root / "protected.fg"
        protected.write_bytes(b"keep this destination")
        forced = call("-f", "--backend", "cuda", "-o", protected,
                      no_device_source, check=False, env=no_device_env)
        assert forced.returncode == 1, forced.stderr
        assert protected.read_bytes() == b"keep this destination"
