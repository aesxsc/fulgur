"""Summarize development or validation CLI data against the full-CPU baselines."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def load(path):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cpu", type=Path)
    parser.add_argument("fulgur", type=Path, nargs="?")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    args = parser.parse_args()
    cpu_file = load(args.cpu)
    separate_gpu = [load(args.fulgur)] if args.fulgur else []
    encode_boundary = cpu_file.get("encode_boundary", "file-to-file")
    decode_boundary = cpu_file.get("decode_boundary", "file-to-file")
    data, trials = defaultdict(dict), defaultdict(list)
    for result in (cpu_file, *map(load, args.extra), *separate_gpu):
        if result.get("encode_boundary", "file-to-file") != encode_boundary:
            raise SystemExit("Cannot compare encoder timings from different measurement boundaries")
        if result.get("decode_boundary", "file-to-file") != decode_boundary:
            raise SystemExit("Cannot compare decoder timings from different measurement boundaries")
        if result.get("manifest_sha256") != cpu_file.get("manifest_sha256"):
            raise SystemExit("Benchmark reports use different corpus manifests")
        if set(result["configurations"]) & data.keys():
            raise SystemExit("Duplicate configuration across result files")
        for row in result["files"]:
            data[row["codec"]][row["file"]] = row
        for row in result["trials"]:
            trials[row["codec"]].append(row)
    files = {x["file"]: x["category"] for x in cpu_file["files"]}
    scopes = {"All": set(files)}
    for category in sorted(set(files.values())):
        scopes[category] = {name for name, cat in files.items() if cat == category}
    for codec, rows in data.items():
        if set(rows) != set(files):
            raise SystemExit(f"mismatched corpus for {codec}")
    families = [("zstd3-auto", "zstd3-t32"), ("lzma2-on", "lzma2-32")]
    primary = [max(variants, key=lambda c: measure(data[c].values())[1])
               for variants in families if all(codec in data for codec in variants)]
    if not primary:
        raise SystemExit("No complete primary baseline family in the result files")
    baselines = {codec for variants in families for codec in variants}
    presets = sorted(separate_gpu[0]["configurations"] if separate_gpu else data.keys() - baselines)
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

    for competitor in primary:
        print(f"\n## Against {competitor}\n")
        print("Cells show percentage change in stored bytes and throughput. A strict win requires "
              "nonpositive size change and a clean separation of complete repetition times. "
              "Practical size parity uses the 0.5% band.\n")
        print("| Scope | " + " | ".join(presets) + " |")
        print("|---|" + "---:|" * len(presets))
        for title, selected in [*scopes.items(), *((f"`{f}`", {f}) for f in files)]:
            size, speed, _ = measure(data[competitor][f] for f in selected)
            fastest = min(repetitions(trials[competitor], selected))
            values = []
            for preset in presets:
                out, mbps, _ = measure(data[preset][f] for f in selected)
                slower = max(repetitions(trials[preset], selected)) >= fastest
                ratio = out / size - 1
                result = "strict" if out <= size and not slower else (
                    "faster, size parity" if abs(ratio) <= .005 and not slower else
                    "larger, faster" if out > size and not slower else
                    "larger, speed loss or overlap" if out > size else "speed loss or overlap")
                values.append(f"{ratio:+.2%} bytes, {mbps / speed - 1:+.1%} speed ({result})")
            print(f"| {title} | " + " | ".join(values) + " |")


if __name__ == "__main__":
    main()
