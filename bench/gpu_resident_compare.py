"""Compare synchronized, complete CUDA device archives with nvCOMP."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from exclusive import entrypoint
from gpu_compare import CODECS, EXTRA_CODECS, sha256
from gpu_device_replay import run as run_fulgur

MANIFEST = Path(__file__).resolve().parent / "real-general-v1-dev-manifest.json"
CASES = (
    "censusdp1tract.sqlite", "alpine-extended-3.22.2-x86_64.iso",
    "mawi-f-20080103-1400.pcap", "arabidopsis-thaliana-tair10-r60.fa",
    "govdocs1-025-office.tar", "yellow_tripdata_2025-01.parquet",
    "dwingeloo-crab-giantpulse.sigmf-data",
)
REFERENCES = ("nvcomp-lz4", "nvcomp-gdeflate-1", "nvcomp-zstd-256k")
PREFIX_BYTES = 128 << 20


def run_nvcomp(binary, source, codec, size):
    command = [binary, "--codec", codec, "--resident", source]
    output = subprocess.check_output(command, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    if len(rows) != 5:
        raise RuntimeError(f"Expected five verified trials for {codec} on {source.name}")
    trials = []
    for index, row in enumerate(rows):
        if (row["file"], row["codec"], int(row["iteration"]), int(row["bytes"])) != (
                source.name, codec, index, size):
            raise RuntimeError(f"Unexpected {codec} trial: {row}")
        trials.append(dict(iteration=index, archive_bytes=int(row["packed"]),
                           device_ms=float(row["device_encode_wall_ms"]),
                           device_decode_ms=float(row["device_decode_wall_ms"])))
    return trials


def summarize(cases, codecs):
    result = {}
    for category in (None, *sorted({case["category"] for case in cases})):
        members = [case for case in cases if category is None or case["category"] == category]
        raw_bytes = sum(case["bytes"] for case in members)
        result[category or "overall"] = group = {}
        for codec in codecs:
            warm = [case["codecs"][codec][1:] for case in members]
            summary = dict(input_bytes=raw_bytes,
                           archive_bytes=sum(median(row["archive_bytes"] for row in rows)
                                             for rows in warm))
            summary["archive_fraction"] = summary["archive_bytes"] / raw_bytes
            for metric, field in (("encode_mb_s", "device_ms"), ("decode_mb_s", "device_decode_ms")):
                if field in warm[0][0]:
                    total_ms = sum(median(row[field] for row in rows) for rows in warm)
                    summary[metric] = raw_bytes / (1000 * total_ms)
            group[codec] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fulgur", "nvcomp", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--file", choices=CASES, action="append")
    parser.add_argument("--codec", choices=[c for c in (*CODECS, *EXTRA_CODECS)
                                            if c.startswith("nvcomp-")], action="append")
    parser.add_argument("--order-offset", type=int, default=0)
    args = parser.parse_args()
    fulgur, nvcomp = (path.resolve(strict=True) for path in (args.fulgur, args.nvcomp))
    probes = {f"fulgur-{preset}": fulgur for preset in ("high", "balanced", "fast")}
    probes.update({codec: nvcomp for codec in args.codec or REFERENCES})
    names = list(dict.fromkeys(args.file or CASES))
    reverse = bool(args.order_offset % 2)
    if reverse:
        names.reverse()
    members = {row["name"]: row for row in json.loads(MANIFEST.read_bytes())}
    report = dict(manifest_sha256=sha256(MANIFEST), order_offset=args.order_offset,
                  input_prefix_limit=PREFIX_BYTES, fulgur_queues=2,
                  binary_sha256={str(path): sha256(path) for path in dict.fromkeys(probes.values())},
                  encode_boundary="ready device input to synchronized complete device archive",
                  decode_boundary="ready complete device archive to synchronized device output",
                  cases=[])
    with tempfile.TemporaryDirectory(prefix="fulgur-resident-", dir=args.scratch_root) as scratch:
        for index, name in enumerate(names):
            member = members[name]
            source = args.corpus / name
            if source.stat().st_size != member["bytes"] or sha256(source) != member["sha256"]:
                raise RuntimeError(f"Manifest mismatch: {source}")
            size = min(PREFIX_BYTES, member["bytes"])
            staged = source
            if size < member["bytes"]:
                staged = Path(scratch) / name
                with source.open("rb") as src, staged.open("wb") as dst:
                    remaining = size
                    while remaining:
                        chunk = src.read(min(remaining, 1 << 20))
                        if not chunk:
                            raise RuntimeError(f"Truncated input: {source}")
                        dst.write(chunk)
                        remaining -= len(chunk)
            case = dict(file=name, category=member["category"], offset=0, bytes=size,
                        input_sha256=sha256(staged), codecs={})
            order = list(probes)
            shift = (index + args.order_offset) % len(order)
            order = order[shift:] + order[:shift]
            if reverse:
                order.reverse()
            for codec in order:
                if codec.startswith("fulgur-"):
                    trials = run_fulgur(fulgur, staged, codec[7:], 0, size, whole=True,
                                        reverse=reverse, queues=2, decode=True)
                else:
                    trials = run_nvcomp(nvcomp, staged, codec, size)
                if any(trial["archive_bytes"] <= 0 or
                       any(not math.isfinite(value) or value <= 0 for key, value in trial.items()
                           if key.endswith("_ms")) for trial in trials):
                    raise RuntimeError(f"Invalid trial for {codec} on {name}")
                case["codecs"][codec] = trials
            report["cases"].append(case)
            if staged != source:
                staged.unlink()
            print(name, "verified", flush=True)
    report["summary"] = summarize(report["cases"], probes)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(entrypoint(main))
