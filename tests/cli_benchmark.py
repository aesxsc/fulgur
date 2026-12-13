"""Exercise the installed CLI protocol without needing a GPU."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

exe = str(Path(sys.argv[1]).resolve())
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NO_COLOR="1")


def run(*args, status=0, **kwargs):
    p = subprocess.run([exe, *args], env=env, capture_output=True, timeout=60, **kwargs)
    assert p.returncode == status, (args, p.returncode, p.stderr)
    return p


for name in ("bench", "-b", "--benchmark"):
    assert b"--duration" in run(name, "--help").stdout
for arg in ("--duration 0", "--duration 3s", "--level other", "--backend bad",
            "--backend cpu --device 0", "--device -1", "extra", "--json -o file"):
    assert not run("bench", *arg.split(), status=2).stdout
for args in (["--backend", "cuda"], ["--device", "0"]):
    p = run("-b", *args, "--json", status=1)
    assert not p.stdout and b"CUDA" in p.stderr
p = run("--benchmark", "--duration", "2", "-l", "fast", "--json")
assert not p.stderr and b"\x1b" not in p.stdout
doc = json.loads(p.stdout)
assert doc["schema"] == doc["corpus_version"] == 1 and doc["verified"]
assert any("CUDA" in s for s in doc["skipped"])
assert [w["fnv1a64"] for w in doc["workloads"]] == [
    "cea8a93a09aeee29", "bd08028496a3e273", "8259beb783446f34"]
assert doc["rows"]
for row in doc["rows"]:
    assert row["backend"] == row["decoder"] == "CPU" and row["preset"] == "fast"
    assert row["checked"] == (row["path"] == "checked")
    assert len(row["samples"]) == row["count"] > 0
    samples = [v for group in row["samples"] for v in group]
    assert all(v["verified"] and v["stored_bytes"] > 0 for v in samples + row["warmup"])
    assert row["stored_bytes"] == sum(v["stored_bytes"] for v in samples)
    assert row["input_bytes"] == row["count"] * 75498423
    for field in ("encode", "decode"):
        rate = row["input_bytes"] / sum(v[field + "_s"] for v in samples) / 1e6
        assert math.isclose(row[field + "_mb_s"], rate, rel_tol=1e-8)
with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "bench").write_bytes(b"original")
    run("--", "bench", cwd=tmp)
    assert run("-d", "-c", "bench.fg", cwd=tmp).stdout == b"original"

if sys.platform.startswith("linux"):
    p = subprocess.Popen([exe, "bench", "--json"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(.35)
    p.send_signal(signal.SIGINT)
    out, err = p.communicate(timeout=15)
    assert not out and p.returncode == 130 and b"interrupted" in err
