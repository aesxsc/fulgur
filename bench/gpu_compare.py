"""Compare fixed GPU codecs on manifest inputs at the warm host-buffer boundary."""

import argparse
import csv
import json
from math import isfinite
import os
from pathlib import Path
import re
from statistics import geometric_mean, mean, median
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
PROFILE_FIELDS = (
    "device_encode_ms", "device_compact_ms", "device_upload_ms", "device_directory_ms",
    "device_lz_ms", "device_entropy_ms", "device_download_ms", "device_keys_ms",
    "device_sort_ms", "device_verify_ms", "device_prep_ms", "device_price_ms", "device_emit_ms",
)


def run(binary, codec, source, measure_memory=False, sdk_decode=False):
    command = [binary, "--codec", codec]
    if measure_memory:
        command.append("--memory")
    if sdk_decode and codec.startswith("fulgur-"):
        command.append("--sdk-decode")
    result = subprocess.run([*command, source], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{codec} on {source.name} failed ({result.returncode})\n"
                           f"{result.stderr[-900:]}")
    rows = list(csv.DictReader(result.stdout.splitlines()))
    if ([int(row["iteration"]) for row in rows] != list(range(6)) or
            any(row["codec"] != codec or row["file"] != source.name or
                int(row["packed"]) <= 0 for row in rows)):
        raise RuntimeError(f"Incomplete verified trials for {codec} on {source.name}")
    if sdk_decode and any(row.get("decode_backend") not in ("cpu", "cuda") for row in rows):
        raise RuntimeError(f"Missing decoder backend for {codec} on {source.name}")
    return rows, result.stderr


def validate_trials(report, path):
    expected = {(item["name"], codec, rep) for item in report["inputs"]
                for codec in report["codecs"] for rep in range(report["repeats"])}
    observed = {(row["file"], row["codec"], row["repeat"]) for row in report["trials"]
                if row["verified"] is True}
    if observed != expected or len(report["trials"]) != len(expected):
        raise ValueError(f"Incomplete or duplicate verified trials: {path}")
    if (not expected or len(expected) != len(report["inputs"]) * len(report["codecs"]) * report["repeats"]):
        raise ValueError(f"Empty or duplicate benchmark inputs or codecs: {path}")
    if any(codec.endswith("-reference") for codec in report["codecs"]) and not report.get("reference_sha256"):
        raise ValueError(f"Missing reference executable hash: {path}")
    for row in report["trials"]:
        if report.get("fulgur_host_decoder") == "sdk":
            backends = row.get("decode_backends", ())
            allowed = ("cuda",) if row["codec"].startswith("nvcomp-") else ("cpu", "cuda")
            if len(backends) != 5 or any(backend not in allowed for backend in backends):
                raise ValueError(f"Missing or invalid decoder backends for {row['file']} in {path}")
        for metric in ("archive_bytes", "encode_ms", "decode_ms"):
            samples = row[metric]
            if len(samples) != 5 or any(not isfinite(x) or x <= 0 for x in samples):
                raise ValueError(f"Invalid {metric} for {row['file']} in {path}")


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
                input_bytes=byte_count,
                archive_min=sum(min(case) for case in sizes),
                archive_median=sum(median(case) for case in sizes),
                archive_max=sum(max(case) for case in sizes),
                peak_working_set=max(row["process_peak_working_set"]
                                     for case in cases for row in case))
            summary["archive_fraction"] = summary["archive_median"] / byte_count
            summary["init_ms"] = sum(median(row["init_ms"] for row in case) for case in cases)
            summary["first_encode_ms"] = sum(median(row["encode_ms"][0] for row in case)
                                             for case in cases)
            summary["first_decode_ms"] = sum(median(row["decode_ms"][0] for row in case)
                                             for case in cases)
            if all("first_archive_ms" in row for case in cases for row in case):
                summary["first_archive_ms"] = sum(
                    median(row["first_archive_ms"] for row in case) for case in cases)
            for metric in ("tracked_device_bytes", "tracked_pinned_bytes"):
                peak = max(row.get(metric, 0) for case in cases for row in case)
                summary[metric] = peak or None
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


def balanced_summary(inputs, trials, codecs, repeats):
    """Supplement byte-weighted warm results with comparable per-input rates."""
    files = {}
    categories = {}
    for item in inputs:
        name = item["name"]
        values = summarize([item], trials, codecs, repeats)["overall"]
        files[name] = {
            codec: dict(share=v["archive_fraction"], encode_MB_s=v["encode_mb_s"]["median"],
                        decode_MB_s=v["decode_mb_s"]["median"])
            for codec, v in values.items()}
        categories.setdefault(item["category"], []).append(files[name])

    def equal(group):
        return {codec: dict(share=mean(x[codec]["share"] for x in group),
                            encode_MB_s=geometric_mean(x[codec]["encode_MB_s"] for x in group),
                            decode_MB_s=geometric_mean(x[codec]["decode_MB_s"] for x in group))
                for codec in codecs}

    by_category = {k: equal(v) for k, v in categories.items()}
    return dict(files=files, categories=by_category, overall=equal(by_category.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus",
                        choices=("real-dev", "real-extended", "real-specialized", "real-general-v1-dev", "real-general-v2-dev"),
                        default="real-extended")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data",
                        help="directory containing the verified corpus subdirectories")
    parser.add_argument("--codec", choices=(*CODECS, *EXTRA_CODECS), action="append")
    parser.add_argument("--reference", type=Path,
                        help="alternate with a reference binary for one --codec")
    parser.add_argument("--screen", action="store_true", help="fixed edition 2 subset")
    parser.add_argument("--case", metavar="MEMBER", action="append",
                        help="retest a named manifest member (repeat to select several)")
    parser.add_argument("--repeats", type=int, choices=(1, 3), default=3)
    parser.add_argument("--order-offset", type=int, default=0,
                        help="rotate codec order across separately leased repetitions")
    parser.add_argument("--memory-sample", action="store_true",
                        help="separately sample framebuffer usage on the suite's largest input")
    parser.add_argument("--sdk-decode", action="store_true",
                        help="restore Fulgur archives through the CUDA host-buffer SDK")
    args = parser.parse_args()
    codecs = list(dict.fromkeys(args.codec or CODECS))
    if args.sdk_decode and (args.memory_sample or not any(c.startswith("fulgur-") for c in codecs)):
        parser.error("--sdk-decode requires Fulgur codecs and no separate memory sample")
    binary = args.binary.resolve(strict=True)
    binaries = {codec: (binary, codec) for codec in codecs}
    if args.reference:
        if len(codecs) != 1 or args.memory_sample:
            parser.error("--reference requires one codec and no separate memory sample")
        name = codecs[0] + "-reference"
        binaries[name] = (args.reference.resolve(strict=True), codecs[0])
        codecs.append(name)
    manifest = ROOT / "bench" / f"{args.corpus}-manifest.json"
    inputs = json.loads(manifest.read_bytes())
    if args.screen:
        if args.case or args.corpus != "real-general-v2-dev":
            parser.error("--screen requires real-general-v2-dev without --case")
        inputs = [row for row in inputs if "screen" in row["workloads"]]
    if args.case:
        for name in dict.fromkeys(args.case):
            if sum(item["name"] == name for item in inputs) != 1:
                parser.error(f"unknown or ambiguous corpus member: {name}")
        selected = set(args.case)
        inputs = [item for item in inputs if item["name"] in selected]
    data = args.data_root.resolve() / args.corpus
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
    if args.reference:
        report["reference_sha256"] = sha256(binaries[codecs[-1]][0])
    if args.sdk_decode:
        report["fulgur_host_decoder"] = "sdk"
    for repeat in range(args.repeats):
        for index, item in enumerate(inputs):
            source = data / item["name"]
            start = (args.order_offset + repeat + index) % len(codecs)
            ordered = codecs[start:] + codecs[:start]
            if repeat % 2 and len(codecs) > 2:
                ordered.reverse()
            for codec in ordered:
                rows, hardware = run(*binaries[codec], source, sdk_decode=args.sdk_decode)
                row, profile = rows[0], rows[-1]
                if any(int(x["bytes"]) != item["bytes"] for x in rows):
                    raise RuntimeError(f"Input length changed: {source.name} {codec}")
                report.setdefault("hardware", hardware.strip())
                trial = dict(
                    file=source.name, codec=codec, repeat=repeat,
                    archive_bytes=[int(x["packed"]) for x in rows[:5]],
                    init_ms=float(row["init_ms"]), verified=True,
                    encode_ms=[float(x["host_encode_ms"]) for x in rows[:5]],
                    decode_ms=[float(x["host_decode_ms"]) for x in rows[:5]],
                    device_profile_ms={key.removeprefix("device_").removesuffix("_ms"):
                                       float(profile[key]) for key in PROFILE_FIELDS
                                       if profile.get(key)},
                    process_peak_working_set=int(profile["process_peak_working_set"]),
                    tracked_device_bytes=int(profile["device_allocated"]),
                    tracked_pinned_bytes=int(profile["pinned_allocated"]))
                if profile.get("profile_batches") and int(profile["profile_batches"]):
                    trial.update(profile_scope="sum-of-queue-intervals",
                                 profile_batches=int(profile["profile_batches"]),
                                 profile_queues=int(profile["profile_queues"]))
                if row.get("first_archive_ms"):
                    trial["first_archive_ms"] = float(row["first_archive_ms"])
                if row.get("decode_backend"):
                    trial["decode_backends"] = [x["decode_backend"] for x in rows[:5]]
                report["trials"].append(trial)
        print(f"{args.corpus} repetition {repeat + 1}/{args.repeats} verified", flush=True)
    validate_trials(report, args.output)
    report["summary"] = summarize(inputs, report["trials"], codecs, args.repeats)
    if args.corpus == "real-general-v2-dev":
        report["balanced"] = balanced_summary(inputs, report["trials"], codecs, args.repeats)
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
