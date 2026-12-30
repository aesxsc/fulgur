"""Exercise the installed diagnostic, optionally requiring CUDA execution."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

if not __debug__:
    sys.exit("Benchmark validation requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
parser.add_argument("exe", type=Path)
parser.add_argument("--require-gpu", action="store_true")
parser.add_argument("--require-sdk-decode", action="store_true")
parser.add_argument("--expect-build", choices=("cpu", "cuda"))
args = parser.parse_args()
if args.require_gpu and args.expect_build == "cpu":
    parser.error("--require-gpu needs a CUDA build")
if args.require_sdk_decode and not args.require_gpu:
    parser.error("--require-sdk-decode needs --require-gpu")
exe = str(args.exe.resolve())
require_gpu = args.require_gpu
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1" if os.name == "nt" else "",
           FULGUR_GPU_SESSION="0", NO_COLOR="1")


def run(*args, status=0, **kwargs):
    p = subprocess.run([exe, *args], env=env, capture_output=True, timeout=60, **kwargs)
    assert p.returncode == status, (args, p.returncode, p.stderr)
    return p


for name in ("bench", "-b", "--benchmark"):
    assert b"--duration" in run(name, "--help").stdout
assert b"--duration" in run("-v", "bench", "--help").stdout
for arg in ("--duration 0", "--duration 3s", "--level other", "--backend bad",
            "--backend cpu --device 0", "--device -1", "extra", "--json -o file",
            "--cold --warm", "--cold --duration 2", "--full --extended",
            "--full --compare bogus", "--full --compare zstd --no-compare", "--no-compare",
            "--full --quick", "--full --cold", "--save",
            "--compare-reports", "--compare-reports only_one.json", "--diff"):
    assert not run("bench", *arg.split(), status=2).stdout
for flag in ("--duration=", "--device=", "--backend=", "--level=", "--preset=", "--json=1",
             "--extended=yes", "--full=1", "--save=", "--verbose=", "--quiet=1", "--cold=1", "--warm=1", "--help=true", "-l"):
    assert not run("bench", "--help", flag, status=2).stdout
for flag in ("-1", "-19"):
    error = run("bench", flag, status=2)
    assert b"numeric levels" in error.stderr and b"--level" in error.stderr and b"fast" in error.stderr
bench_help = run("bench", "--help").stdout
for level in ("lz", "fast", "high", "extreme"):
    for option in ("-l" + level, "--level=" + level, "--preset=" + level):
        assert b"Usage:" in run("bench", "--backend=auto", "--device=0", "--duration=1", option, "-h").stdout
assert b"max-ratio" not in bench_help and b"balanced" not in bench_help
assert run("bench", "--duration=1", "-lmax-ratio", "-h", status=2).stdout == b""
assert run("bench", "--duration=1", "-lbalanced", "-h", status=2).stdout == b""
assert b"--color" in bench_help
for unavailable in (["--backend", "cuda"], ["--device", "0"]):
    p = run("-b", *unavailable, "--json", status=1)
    assert not p.stdout and b"CUDA" in p.stderr
if require_gpu:
    env = dict(os.environ, NO_COLOR="1")
    p = run("bench", "--backend", "cuda", "--duration", "4", "-l", "fast", "--json")
else:
    p = run("--benchmark", "--duration=2", "-lfast", "--json")
assert not p.stderr and b"\x1b" not in p.stdout
doc = json.loads(p.stdout)
assert doc["schema"] == doc["corpus_version"] == 1 and doc["verified"]
assert run("--version").stdout.decode().strip() == f"fulgur {doc['version']}"
if args.expect_build:
    cuda = args.expect_build == "cuda"
    expected = dict(cpu=True, cuda=cuda, device_api=cuda, cuda_extreme=cuda)
    for feature, enabled in expected.items():
        assert doc["build"][feature] is enabled, (feature, doc["build"])
if require_gpu:
    assert doc["build"]["cuda"] and doc["build"]["device_api"]
    assert [r["path"] for r in doc["rows"]] == ["buffer", "checked", "device"], doc["skipped"]
else:
    assert any("CUDA" in s for s in doc["skipped"])
assert [w["fnv1a64"] for w in doc["workloads"]] == [
    "cea8a93a09aeee29", "bd08028496a3e273", "8259beb783446f34"]
assert doc["rows"]
for row in doc["rows"]:
    assert row["backend"] == ("CUDA" if require_gpu else "CPU")
    assert row["decoder"] == "CPU" and row["preset"] == "fast"
    assert row["checked"] == (row["path"] == "checked")
    assert len(row["samples"]) == row["count"] > 0
    assert all(len(group) == len(doc["workloads"]) for group in [row["warmup"], *row["samples"]])
    samples = [v for group in row["samples"] for v in group]
    assert all(v["verified"] and v["stored_bytes"] > 0 for v in samples + row["warmup"])
    assert row["stored_bytes"] == sum(v["stored_bytes"] for v in samples)
    assert row["input_bytes"] == row["count"] * 75498423
    fields = ["encode", "decode"]
    if row["path"] == "device":
        fields.append("device_decode")
        assert row["device_decoder_create_s"] >= 0
        assert all(v["device_decode_event_s"] >= 0 and v["device_decode_s"] > 0
                   for v in samples + row["warmup"])
        assert ("device_decode_mad_pct" in row) == (row["count"] >= 3)
    else:
        assert "device_decode_mb_s" not in row
    if require_gpu and row["path"] != "device" and (
            args.require_sdk_decode or "cuda_sdk_decode_mb_s" in row):
        fields.append("cuda_sdk_decode")
        assert row["cuda_sdk_decoder_create_s"] >= 0
        assert ("cuda_sdk_decode_mad_pct" in row) == (row["count"] >= 3)
        assert all(v["cuda_sdk_decode_s"] > 0 and v["cuda_sdk_decode_backend"] in ("CPU", "CUDA")
                   for v in samples + row["warmup"])
        assert row["cuda_sdk_gpu_calls"] == sum(v["cuda_sdk_decode_backend"] == "CUDA" for v in samples)
        assert 0 < row["cuda_sdk_gpu_calls"] < len(samples)
    else:
        assert "cuda_sdk_decode_mb_s" not in row
    for field in fields:
        rate = row["input_bytes"] / sum(v[field + "_s"] for v in samples) / 1e6
        assert math.isclose(row[field + "_mb_s"], rate, rel_tol=1e-8)
if require_gpu:
    with tempfile.TemporaryDirectory() as tmp:
        saved = Path(tmp) / "full-gpu.json"
        fp = run("bench", "--full", "--duration", "12", "-l", "lz", "--save", str(saved))
        assert b"fulgur bench --full" in fp.stdout
        assert b"At a Glance" in fp.stdout
        assert b"Host & Streaming" in fp.stdout and b"CUDA" in fp.stdout
        assert b"Resident VRAM" in fp.stdout and b"Batched VRAM" in fp.stdout
        assert b"By Data Type" in fp.stdout and b"Startup & Thread Scaling" in fp.stdout
        fdoc = json.loads(saved.read_text(encoding="utf-8"))
        assert fdoc["schema"] == 2 and fdoc["profile"] == "full" and fdoc["corpus_version"] == 2
        assert fdoc["verified"] is True and len(fdoc["workloads"]) == 6
        assert [w["name"] for w in fdoc["workloads"]] == ["prose", "logs", "tabular", "source", "binary", "random"]
        assert any(r["backend"] == "CPU" for r in fdoc["rows"])
        assert any(r["backend"] == "CUDA" and r["path"] == "device" for r in fdoc["rows"])
        assert len(fdoc["cuda_batch"]) == 3
        assert [b["chunk_bytes"] for b in fdoc["cuda_batch"]] == [16384, 65536, 262144]
        assert all(b["temp_vram_bytes"] == 0 and b["cpu_sample_verified"] and b["encode_gb_s"] > 0 and b["decode_gb_s"] > 0
                   for b in fdoc["cuda_batch"])
        assert fdoc["cpu_scaling"] is not None and fdoc["cpu_scaling"]["threads_1_encode_mb_s"] > 0
        assert len(fdoc["cold_probes"]) >= 2
        assert len(fdoc["cold_cli_probes"]) >= 1
        assert b"Cold CLI" in fp.stdout
        cmp_out = run("bench", "--compare-reports", str(saved), str(saved))
        assert b"fulgur bench --compare-reports" in cmp_out.stdout
        cmp_json = json.loads(run("bench", "--diff", str(saved), str(saved), "--json").stdout)
        assert cmp_json["corpus_version"] == 2 and len(cmp_json["rows"]) > 0
    sys.exit(0)

with tempfile.TemporaryDirectory() as tmp:
    saved = Path(tmp) / "full-cpu.json"
    fp = run("bench", "--full", "--no-compare", "--duration", "8", "-l", "fast", "--save", str(saved))
    assert b"fulgur bench --full" in fp.stdout and b"At a Glance" in fp.stdout
    assert b"projected from in-memory" in fp.stdout
    assert b"Host & Streaming" in fp.stdout and b"By Data Type" in fp.stdout
    fdoc = json.loads(saved.read_text(encoding="utf-8"))
    assert fdoc["schema"] == 2 and fdoc["profile"] == "full" and fdoc["corpus_version"] == 2
    assert fdoc["verified"] is True and len(fdoc["workloads"]) == 6
    assert fdoc["peer_comparisons"] is None
    assert [w["name"] for w in fdoc["workloads"]] == ["prose", "logs", "tabular", "source", "binary", "random"]
    assert all(r["backend"] == "CPU" for r in fdoc["rows"])
    assert all(len(r["per_workload"]) == 6 for r in fdoc["rows"])
    assert fdoc["cuda_batch"] == []
    assert fdoc["cpu_scaling"] is not None and fdoc["cpu_scaling"]["threads_1_encode_mb_s"] > 0
    assert len(fdoc["cold_probes"]) == 2
    assert fdoc["system"]["isa"] and fdoc["timestamp_utc"].endswith("Z")
    assert len(fdoc["cold_cli_probes"]) == 1 and fdoc["cold_cli_probes"][0]["wall_ms"] > 0
    if shutil.which("zstd"):
        p_cmp = run("bench", "--full", "--compare", "zstd", "--duration", "8", "-l", "fast", "--json")
        p_doc = json.loads(p_cmp.stdout)
        assert p_doc["peer_comparisons"] is not None
        assert p_doc["peer_comparisons"]["input_bytes"] > 0
        codecs = {row["codec"] for row in p_doc["peer_comparisons"]["rows"]}
        assert "fulgur" in codecs and "zstd" in codecs
    cmp_out = run("bench", "--compare-reports", str(saved), str(saved))
    assert b"CPU Host & Streaming" in cmp_out.stdout
    cmp_json = json.loads(run("bench", "--diff", str(saved), str(saved), "--json").stdout)
    assert cmp_json["corpus_version"] == 2 and len(cmp_json["rows"]) >= 2

with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "bench").write_bytes(b"original")
    run("--", "bench", cwd=tmp)
    assert run("-d", "-c", "bench.fg", cwd=tmp).stdout == b"original"

if sys.platform.startswith("linux"):
    p = subprocess.Popen([exe, "bench", "--json"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Wait until the child installs its SIGINT handler (SigCgt bit 1) so heavy
    # parallel test load cannot deliver SIGINT while default termination is active.
    status_path = Path(f"/proc/{p.pid}/status")
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and p.poll() is None:
        try:
            text = status_path.read_text(encoding="ascii", errors="ignore")
        except OSError:
            break
        sigcgt = next((line.split(":", 1)[1].strip() for line in text.splitlines()
                       if line.startswith("SigCgt:")), "")
        if sigcgt and (int(sigcgt, 16) & (1 << (signal.SIGINT - 1))):
            break
        time.sleep(.01)
    time.sleep(.05)
    p.send_signal(signal.SIGINT)
    out, err = p.communicate(timeout=30)
    assert not out and p.returncode == 130 and b"interrupted" in err

for name in ("bogus", "zstd,nonexistent", "xz,", ",lz4"):
    assert b"zstd,lz4,xz" in run("bench", "--compare", name, status=2).stderr

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    scratch = root / "scratch"
    scratch.mkdir()
    if os.name == "nt":
        env["TMP"] = str(scratch)
        env["TEMP"] = str(scratch)
    else:
        env["TMPDIR"] = str(scratch)
    dataset = root / "my café"
    dataset.mkdir()
    base = ("bench", "--quick", "--backend=cpu", "-lhigh")
    assert b"empty dataset" in run(*base, dataset, status=2).stderr
    assert b"not found" in run(*base, dataset / "missing", status=2).stderr
    first = dataset / "my file $(touch pwn).bin"
    first.write_bytes(bytes(range(256)) * 256)
    result = run(*base, first, cwd=root)
    assert b"65536 bytes" in result.stdout and b"OK" in result.stdout
    assert b"\x1b" not in result.stdout
    nested = dataset / "nested"
    nested.mkdir()
    second = nested / "-file"
    second.write_bytes(b"abc" * 123)
    if os.name == "posix":
        (nested / "loop").symlink_to(dataset)
        os.mkfifo(nested / "fifo")
    result = run(*base, "--json", dataset)
    if os.name == "posix":
        assert result.stderr.count(b"Skipping") == 2
    assert json.loads(result.stdout)["dataset"]["files"] == 2
    quiet_res = run(*base, "-q", "--cold", "--json", dataset)
    assert quiet_res.stderr == b""
    quiet_doc = json.loads(quiet_res.stdout)
    assert "Cold CLI" in quiet_doc["boundary"]
    assert "--no-gpu-session" in quiet_doc["results"][0]["flags"]
    repeated = json.loads(run("bench", "--runs=2", "-lfast", "--json", "--", second, first).stdout)
    assert repeated["results"][0]["runs"] == 2 and repeated["dataset"]["files"] == 2

    peers = {name for name in ("zstd", "lz4", "xz", "gzip") if shutil.which(name)}
    for names in ["all", *sorted(peers)]:
        if not peers:
            break
        result = run(*base, "--compare", names.upper(), "--json", dataset, cwd=root)
        report = json.loads(result.stdout)
        expected = peers if names == "all" else {names}
        assert report["verified"] and "CLI" in report["boundary"]
        assert report["dataset"]["path"] == str(dataset)
        size = report["dataset"]["total_bytes"]
        assert size == 65536 + 369
        assert {t["name"] for t in report["tools"] if t["found"] and t["version"]} == expected | {"fulgur"}
        assert {v["codec"] for v in report["results"]} == expected | {"fulgur"}
        for v in report["results"]:
            assert v["verified"] and v["runs"] == 1 and v["flags"] and v["decode_flags"]
            assert math.isclose(v["ratio"], size / v["compressed_bytes"])
            assert math.isclose(v["stored_pct"], 100 * v["compressed_bytes"] / size)
            for action in ("encode", "decode"):
                assert v[action + "_peak_rss_mib"] > 0
                assert math.isclose(v[action + "_mb_s"], size / 1e6 / v[action + "_s"])
    if peers & {"zstd", "lz4"}:
        report = json.loads(run(*base, "--compare=zstd,lz4", "--json").stdout)
        assert [w["name"] for w in report["workloads"]] == ["events", "pages", "random"]
        for i, row in enumerate(report["results"]):
            assert row["compressed_bytes"] == sum(w["results"][i]["compressed_bytes"]
                                                  for w in report["workloads"])
    assert not (root / "pwn").exists() and not list(scratch.iterdir())

    if os.name == "posix":
        env["PATH"] = str(root)
        assert b"not found (skipped)" in run(*base, "--compare=xz", first, status=1).stderr
        fake = root / "xz"
        fake.write_text("#!/bin/sh\necho wrong\n")
        fake.chmod(0o700)
        failed = run(*base, "--compare=xz", "--json", first, status=1)
        assert not failed.stdout and b"FAIL xz" in failed.stderr and not list(scratch.iterdir())
        fake.write_text("#!/bin/sh\nif [ \"$1\" = --version ]; then echo mock; exit; fi\necho broken >&2\nexit 7\n")
        failed = run(*base, "--compare=xz", first, status=1)
        assert b"broken" in failed.stderr and b"exit 7" in failed.stderr
        assert not list(scratch.iterdir())
        fake.write_text("#!/bin/sh\necho ready > ready\nexec /bin/sleep 30\n")
        p = subprocess.Popen([exe, *base, "--compare=xz", first], env=env, cwd=root,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for _ in range(750):
            if (root / "ready").exists():
                break
            time.sleep(.02)
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=10)
        assert (root / "ready").exists() and p.returncode == 130 and not out
        assert b"interrupted" in err and not list(scratch.iterdir())
    else:
        env["PATH"] = str(root)
        assert b"not found (skipped)" in run(*base, "--compare=xz", first, status=1).stderr
        fake = root / "xz.cmd"
        fake.write_text("@echo off\r\necho wrong\r\n")
        failed = run(*base, "--compare=xz", "--json", first, status=1)
        assert not failed.stdout and b"FAIL xz" in failed.stderr and not list(scratch.iterdir())
        fake.write_text("@echo off\r\nif \"%1\"==\"--version\" (echo mock & exit /b 0)\r\necho broken 1>&2\r\nexit /b 7\r\n")
        failed = run(*base, "--compare=xz", first, status=1)
        assert b"broken" in failed.stderr and b"exit 7" in failed.stderr
        assert not list(scratch.iterdir())
