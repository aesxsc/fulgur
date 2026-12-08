"""Compare fixed GPU codecs on manifest inputs at the warm host-buffer boundary."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess

from exclusive import entrypoint
from stream_compare import sha256

ROOT = Path(__file__).resolve().parent.parent
CODECS = (
    "fulgur-fast", "fulgur-balanced", "fulgur-high", "fulgur-max-ratio",
    "nvcomp-lz4", "nvcomp-zstd", "nvcomp-gdeflate-1", "nvcomp-gdeflate-2",
    "nvcomp-gdeflate-4", "nvcomp-gdeflate-5", "nvcomp-snappy",
)
EXTRA_CODECS = ("nvcomp-zstd-128k", "nvcomp-zstd-256k", "nvcomp-ans", "nvcomp-bitcomp")


def run(binary, codec, source, measure_memory=False):
    command = [binary, "--codec", codec]
    if measure_memory:
        command.append("--memory")
    result = subprocess.run([*command, source], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{codec} on {source.name} failed ({result.returncode})\n"
                           f"{result.stderr[-900:]}")
    rows = list(csv.DictReader(result.stdout.splitlines()))
    if ([int(row["iteration"]) for row in rows] != list(range(6)) or
            any(row["codec"] != codec or row["file"] != source.name or
                int(row["packed"]) <= 0 for row in rows)):
        raise RuntimeError(f"Incomplete verified trials for {codec} on {source.name}")
    return rows, result.stderr


def summarize(inputs, rows, codecs, repeats, *, independent=False):
    """Use per-file medians and preserve the observed spread of repeated timings."""
    indexed = {(row["codec"], row["file"], row["repeat"]): row for row in rows}
    categories = sorted({row["category"] for row in inputs})
    result = {}
    for category in ["overall", *categories]:
        files = [row for row in inputs if category == "overall" or row["category"] == category]
        byte_count = sum(row["bytes"] for row in files)
        group = {}
        for codec in codecs:
            cases = [[indexed[codec, row["name"], repeat] for repeat in range(repeats)]
                     for row in files]
            sizes = [[size for row in case for size in row["archive_bytes"][1:]] for case in cases]
            summary = dict(
                archive_min=sum(min(case) for case in sizes),
                archive_median=sum(median(case) for case in sizes),
                archive_max=sum(max(case) for case in sizes),
                peak_working_set=max(row["process_peak_working_set"]
                                     for case in cases for row in case))
            for metric in ("encode_ms", "decode_ms"):
                total = sum(median(t for row in case for t in row[metric][1:]) for case in cases)
                times = [[median(row[metric][1:]) for row in case] for case in cases]
                if independent:
                    # Retests have no shared repeat ordering across separately timed files.
                    bounds = (sum(min(case) for case in times), sum(max(case) for case in times))
                else:
                    bounds = [sum(repeat) for repeat in zip(*times)]
                summary[metric.replace("_ms", "_mb_s")] = dict(
                    median=byte_count / (1000 * total),
                    min=byte_count / (1000 * max(bounds)), max=byte_count / (1000 * min(bounds)))
            group[codec] = summary
        result[category] = group
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", choices=("real-dev", "real-extended", "real-specialized"),
                        default="real-extended")
    parser.add_argument("--codec", choices=(*CODECS, *EXTRA_CODECS), action="append")
    parser.add_argument("--case", metavar="MEMBER",
                        help="retest a named member of the selected manifest")
    parser.add_argument("--repeats", type=int, choices=(1, 3), default=3)
    parser.add_argument("--order-offset", type=int, default=0,
                        help="rotate codec order across separately leased repetitions")
    parser.add_argument("--memory-sample", action="store_true",
                        help="separately sample framebuffer usage on the suite's largest input")
    args = parser.parse_args()
    codecs = list(dict.fromkeys(args.codec or CODECS))
    binary = args.binary.resolve(strict=True)
    manifest = ROOT / "bench" / f"{args.corpus}-manifest.json"
    inputs = json.loads(manifest.read_bytes())
    if args.case:
        inputs = [item for item in inputs if item["name"] == args.case]
        if len(inputs) != 1:
            parser.error(f"unknown or ambiguous corpus member: {args.case}")
    data = ROOT / "data" / args.corpus
    for item in inputs:
        source = data / item["name"]
        if source.stat().st_size != item["bytes"] or sha256(source) != item["sha256"]:
            raise RuntimeError(f"Corpus hash or length mismatch: {source.name}")
    report = dict(corpus=args.corpus, manifest_sha256=sha256(manifest),
                  boundary="warm-host-to-host", binary_sha256=sha256(binary),
                  cuda_device_max_connections=os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS"),
                  order_offset=args.order_offset,
                  inputs=[{k: row[k] for k in ("name", "bytes", "category")} for row in inputs],
                  codecs=codecs, repeats=args.repeats, trials=[], memory_samples=[])
    for repeat in range(args.repeats):
        for index, item in enumerate(inputs):
            source = data / item["name"]
            start = (args.order_offset + repeat + index) % len(codecs)
            ordered = codecs[start:] + codecs[:start]
            if repeat % 2 and len(codecs) > 2:
                ordered.reverse()
            for codec in ordered:
                rows, hardware = run(binary, codec, source)
                row, profile = rows[0], rows[-1]
                if any(int(x["bytes"]) != item["bytes"] for x in rows):
                    raise RuntimeError(f"Input length changed: {source.name} {codec}")
                report.setdefault("hardware", hardware.strip())
                report["trials"].append(dict(
                    file=source.name, codec=codec, repeat=repeat,
                    archive_bytes=[int(x["packed"]) for x in rows[:5]],
                    init_ms=float(row["init_ms"]), verified=True,
                    encode_ms=[float(x["host_encode_ms"]) for x in rows[:5]],
                    decode_ms=[float(x["host_decode_ms"]) for x in rows[:5]],
                    process_peak_working_set=int(profile["process_peak_working_set"]),
                    tracked_device_bytes=int(profile["device_allocated"]),
                    tracked_pinned_bytes=int(profile["pinned_allocated"])))
        print(f"{args.corpus} repetition {repeat + 1}/{args.repeats} verified", flush=True)
    report["summary"] = summarize(inputs, report["trials"], codecs, args.repeats)
    if args.memory_sample:
        largest = data / max(inputs, key=lambda item: item["bytes"])["name"]
        for codec in codecs:
            rows, memory = run(binary, codec, largest, measure_memory=True)
            match = re.search(r"sampled_device_delta_bytes=(\d+)", memory)
            if not match or any(int(x["bytes"]) != largest.stat().st_size for x in rows):
                raise RuntimeError(f"Missing memory sample or different input size: {codec}")
            report["memory_samples"].append(dict(file=largest.name, codec=codec,
                                                 sampled_device_delta_bytes=int(match[1])))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    entrypoint(main)
