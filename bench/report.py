"""Summarize development or validation CLI data against the full-CPU baselines."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from statistics import geometric_mean, mean, median
from pathlib import Path


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as contents:
            return json.load(contents)
    return json.loads(path.read_text(encoding="utf-8"))


def measure(rows):
    rows = tuple(rows)
    source = sum(x["input"] for x in rows)
    size = sum(x["output"] for x in rows)
    compress = sum(x["compress_s"] for x in rows)
    decompress = sum(x["decompress_s"] for x in rows)
    return size, source / compress / 1e6, source / decompress / 1e6


def repetitions(trials, files):
    times = defaultdict(float)
    for row in trials:
        if row["file"] in files:
            times[row["repeat"]] += row["compress_s"]
    return times.values()


def workload_report(data, trials, scopes, device_peaks):
    print("\n## Per-category results\n")
    print("Rates use per-file time medians. Startup is the median of per-file medians for "
          "time to first pipe output. Memory is the maximum measured process peak.")
    print("\n| Scope | Configuration | Stored / input | Encode MB/s | Decode MB/s | "
          "First output ms (enc / dec) | Peak host MiB (enc / dec) | Peak GPU alloc. MiB (enc / dec) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for codec, rows in data.items():
        category_rates = []
        for title, selected in scopes.items():
            outputs = [rows[name] for name in sorted(selected)]
            size, encode, decode = measure(outputs)
            share = size / sum(row["input"] for row in outputs)
            if title != "All":
                category_rates.append((share, encode, decode))
            observed = [row for row in trials[codec] if row["file"] in selected]
            startup, host, device = [], [], []
            for phase in ("encode", "decode"):
                diagnostics = defaultdict(list)
                for row in observed:
                    if (values := row.get(f"{phase}_diagnostics")) is not None:
                        diagnostics[row["file"]].append(values)
                if diagnostics.keys() == selected:
                    times = [[row["first_output_s"] for row in group if row["first_output_s"] is not None]
                             for group in diagnostics.values()]
                    startup.append(f"{median(map(median, times)) * 1000:.2f}" if all(times) else "—")
                    peaks = [row.get("peak_host_bytes") for group in diagnostics.values() for row in group]
                    host.append(f"{max(peaks) / (1 << 20):.1f}" if all(p is not None for p in peaks) else "—")
                else:
                    startup.append("—")
                    host.append("—")
                measured = device_peaks.get(codec, {})
                peaks = [measured.get(name, {}).get(phase) for name in selected]
                device.append(f"{max(peaks) / (1 << 20):.1f}" if all(p is not None for p in peaks) else "—")
            print(f"| {title} | {codec} | {share:.3%} | {encode:.1f} | {decode:.1f} | "
                  f"{' / '.join(startup)} | {' / '.join(host)} | {' / '.join(device)} |")
        shares, encodes, decodes = zip(*category_rates)
        print(f"| Equal categories | {codec} | {mean(shares):.3%} | {geometric_mean(encodes):.1f} | "
              f"{geometric_mean(decodes):.1f} | — | — | — |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cpu", type=Path)
    parser.add_argument("fulgur", type=Path, nargs="?")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--workload", choices=["large-stream", "mixed-entropy", "incompressible"],
                        help="report a tagged slice of an existing full general-purpose run")
    parser.add_argument("--device-memory", type=Path, action="append", default=[],
                        help="manifest-matched Nsight allocation diagnostics (repeat for separate runs)")
    args = parser.parse_args()
    cpu_file = load(args.cpu)
    separate_gpu = [load(args.fulgur)] if args.fulgur else []
    encode_boundary = cpu_file.get("encode_boundary", "file-to-file")
    decode_boundary = cpu_file.get("decode_boundary", "file-to-file")
    data, trials = defaultdict(dict), defaultdict(list)
    configurations = {}
    for result in (cpu_file, *map(load, args.extra), *separate_gpu):
        if result.get("encode_boundary", "file-to-file") != encode_boundary:
            raise SystemExit("Cannot compare encoder timings from different measurement boundaries")
        if result.get("decode_boundary", "file-to-file") != decode_boundary:
            raise SystemExit("Cannot compare decoder timings from different measurement boundaries")
        if result.get("workload_sha256") != cpu_file.get("workload_sha256"):
            raise SystemExit("Cannot compare different workload selections")
        if result.get("manifest_sha256") != cpu_file.get("manifest_sha256"):
            raise SystemExit("Benchmark reports use different corpus manifests")
        if configurations.keys() & result["configurations"].keys():
            raise SystemExit("Duplicate configuration across result files")
        configurations.update(result["configurations"])
        for row in result["files"]:
            data[row["codec"]][row["file"]] = row
        for row in result["trials"]:
            trials[row["codec"]].append(row)
    files = {x["file"]: x["category"] for x in cpu_file["files"]}
    if args.workload:
        if cpu_file.get("workload") or not cpu_file.get("corpus", "").startswith("real-general-"):
            parser.error("--workload needs a full general-purpose edition result")
        manifest = (Path(__file__).parent / f"{cpu_file['corpus']}-manifest.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != cpu_file["manifest_sha256"]:
            raise SystemExit("Workload manifest changed")
        tagged = {row["name"] for row in json.loads(manifest) if args.workload in row.get("workloads", ())}
        files = {name: category for name, category in files.items() if name in tagged}
        if not files or set(files) != tagged:
            raise SystemExit("Incomplete workload selection")
        for codec, rows in data.items():
            data[codec] = {name: row for name, row in rows.items() if name in tagged}
    scopes = {"All": set(files)}
    for category in sorted(set(files.values())):
        scopes[category] = {name for name, cat in files.items() if cat == category}
    for codec, rows in data.items():
        if set(rows) != set(files):
            raise SystemExit(f"mismatched corpus for {codec}")
    families = [("zstd3-auto", "zstd3-t32"), ("lzma2-on", "lzma2-32"),
                ("lz4-1-auto",), ("lz4-9-auto",)]
    primary = [max(variants, key=lambda c: measure(data[c].values())[1])
               for variants in families if all(codec in data for codec in variants)]
    if not primary:
        raise SystemExit("No complete primary baseline family in the result files")
    baselines = {codec for variants in families for codec in variants}
    presets = sorted(data.keys() - baselines)
    if not presets:
        raise SystemExit("No candidate codecs in the result files")
    print("# Compression results\n")
    print(f"Encode uses `{encode_boundary}` and decode uses `{decode_boundary}`.\n")
    print(f"Inputs: {len(files)} files. Each row uses per-file medians and reports decimal MB/s.\n")
    print("| Configuration | Output bytes | Encode MB/s | Decode MB/s |")
    print("|---|---:|---:|---:|")
    for codec, rows in data.items():
        size, speed, decode = measure(rows.values())
        print(f"| {codec} | {size:,} | {speed:.1f} | {decode:.1f} |")

    memory_rows = [row for rows in trials.values() for row in rows
                   if "compress_peak_working_set" in row]
    if memory_rows:
        print("\n| Configuration | Peak encode working set MiB | Peak decode working set MiB |")
        print("|---|---:|---:|")
        for codec in data:
            measured = [row for row in memory_rows if row["codec"] == codec]
            if measured:
                encode = max(row["compress_peak_working_set"] for row in measured) / (1 << 20)
                decode = max(row["decompress_peak_working_set"] for row in measured) / (1 << 20)
                print(f"| {codec} | {encode:.1f} | {decode:.1f} |")

    if cpu_file.get("corpus", "").startswith("real-general-"):
        device_peaks = {}
        for path in args.device_memory:
            device = load(path)
            if (device["manifest_sha256"] != cpu_file["manifest_sha256"] or
                    any(configurations.get(codec) != config
                        for codec, config in device["configurations"].items()) or
                    device["peaks"].keys() - device["configurations"].keys()):
                raise SystemExit(f"{path}: device diagnostics use a different manifest or configuration")
            if device_peaks.keys() & device["peaks"].keys():
                raise SystemExit(f"{path}: duplicate device diagnostics")
            device_peaks.update(device["peaks"])
        workload_report(data, trials, scopes, device_peaks)
    for competitor in primary:
        print(f"\n## Against {competitor}\n")
        print("Cells show percentage change in stored bytes, encode throughput and decode throughput. "
              "A strict encode win requires "
              "nonpositive size change and a clean separation of complete repetition times. "
              "Practical size parity uses the 0.5% band.\n")
        print("| Scope | " + " | ".join(presets) + " |")
        print("|---|" + "---:|" * len(presets))
        for title, selected in [*scopes.items(), *((f"`{f}`", {f}) for f in files)]:
            size, speed, decode = measure(data[competitor][f] for f in selected)
            baseline_repetitions = repetitions(trials[competitor], selected)
            fastest = min(baseline_repetitions)
            values = []
            for preset in presets:
                out, mbps, decode_mbps = measure(data[preset][f] for f in selected)
                preset_repetitions = repetitions(trials[preset], selected)
                slower = max(preset_repetitions) >= fastest
                ratio = out / size - 1
                if min(len(baseline_repetitions), len(preset_repetitions)) < 2:
                    result = "single trial"
                elif slower:
                    result = "larger, speed loss or overlap" if out > size else "speed loss or overlap"
                elif out <= size:
                    result = "strict"
                else:
                    result = "faster, size parity" if ratio <= .005 else "larger, faster"
                values.append(f"{ratio:+.2%} bytes, {mbps / speed - 1:+.1%} encode ({result}), "
                              f"{decode_mbps / decode - 1:+.1%} decode")
            print(f"| {title} | " + " | ".join(values) + " |")


if __name__ == "__main__":
    main()
