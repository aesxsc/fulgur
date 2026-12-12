"""Profile live CUDA device allocations for one verified Fulgur benchmark configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile

from exclusive import entrypoint
from real_corpus import ROOT, fingerprint


def peak_bytes(path):
    with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as trace:
        table = trace.execute("SELECT 1 FROM sqlite_master "
                              "WHERE type='table' AND name='CUDA_GPU_MEMORY_USAGE_EVENTS'").fetchone()
        if table is None:
            kernels = trace.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                    "AND name='CUPTI_ACTIVITY_KIND_KERNEL'").fetchone()
            if kernels and trace.execute("SELECT 1 FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1").fetchone():
                raise ValueError(f"Device activity without allocation events: {path}")
            return 0
        events = trace.execute("SELECT memoryOperationType, bytes FROM CUDA_GPU_MEMORY_USAGE_EVENTS "
                               "WHERE memKind=2 ORDER BY start, rowid")
        peak = live = 0
        for operation, size in events:
            if operation not in (0, 1):
                raise ValueError(f"Unknown allocation operation {operation} in {path}")
            live += size if operation == 0 else -size
            if live < 0:
                raise ValueError(f"Incomplete allocation trace: {path}")
            peak = max(peak, live)
        return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fulgur", type=Path, required=True)
    parser.add_argument("--codec", default="high")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--nsys", default="nsys")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("encode_boundary") != "file-to-pipe" or report.get("workload"):
        parser.error("expected a whole-file file-to-pipe report")
    manifest = (ROOT / "bench" / f"{report['corpus']}-manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != report["manifest_sha256"]:
        raise ValueError("Benchmark corpus changed")
    configuration = report["configurations"][args.codec]
    verified = {row["file"] for row in report["files"] if row["codec"] == args.codec}
    executable = args.fulgur.resolve()
    if fingerprint(executable)[1] != configuration["sha256"]:
        raise ValueError("Benchmark executable changed")
    flags = ["profile", "--trace=cuda", "--cuda-memory-usage=true", "--sample=none",
             "--cpuctxsw=none", "--export=sqlite"]
    result = dict(manifest_sha256=report["manifest_sha256"], configurations=report["configurations"],
                  profiler=subprocess.check_output([args.nsys, "--version"], text=True).strip(),
                  profiler_flags=flags, peaks={args.codec: {}})
    for row in json.loads(manifest):
        source = (args.data_root / report["corpus"] / row["name"]).resolve()
        if row["name"] not in verified or fingerprint(source) != (row["bytes"], row["sha256"]):
            raise ValueError(f"Source failed verification: {source}")
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "profile"
            process = subprocess.run([args.nsys, *flags, "--output", str(trace), str(executable),
                                      *configuration["flags"], "-c", str(source)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
            if process.returncode:
                raise RuntimeError(f"Nsight failed for {source.name}: {process.stderr[-4000:].decode(errors='replace')}")
            peak = peak_bytes(trace.with_suffix(".sqlite"))
        result["peaks"][args.codec][row["name"]] = dict(encode=peak)
        print(f"{source.name}  {peak:,} live device bytes", flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    entrypoint(main, timed=False)
