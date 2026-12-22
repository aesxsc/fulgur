"""Summarize development or validation CLI data against the full-CPU baselines."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from math import isfinite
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


def balanced(rows):
    """Each member has one vote, independent of its byte count."""
    rows = list(rows)
    return (mean(r["output"] / r["input"] for r in rows),
            geometric_mean(r["input"] / r["compress_s"] / 1e6 for r in rows),
            geometric_mean(r["input"] / r["decompress_s"] / 1e6 for r in rows))


def repetitions(trials, files, weights=None):
    if weights is not None:
        samples = defaultdict(dict)
        for row in trials:
            if row["file"] in files:
                samples[row["repeat"]][row["file"]] = row["compress_s"] / weights[row["file"]]["input"]
        if any(set(group) != files for group in samples.values()):
            raise ValueError("Incomplete category repetition")
        return [geometric_mean(group.values()) for group in samples.values()]
    times = defaultdict(float)
    for row in trials:
        if row["file"] in files:
            times[row["repeat"]] += row["compress_s"]
    return times.values()


def workload_report(data, trials, scopes, device_peaks, *, equal_members=False):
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
                if equal_members:
                    share, encode, decode = balanced(outputs)
                category_rates.append((share, encode, decode))
            observed = [row for row in trials[codec] if row["file"] in selected]
            startup, host, device = [], [], []
            for phase in ("encode", "decode"):
                diagnostics = defaultdict(list)
                for row in observed:
                    if (values := row.get(f"{phase}_diagnostics")) is not None:
                        diagnostics[row["file"]].append(values)
                if diagnostics.keys() == selected:
                    times = [[row["first_output_s"] for row in group if row.get("first_output_s") is not None]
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


def validate_cpu_v2(result):
    """Check the selected workload and every repetition before combining reports."""
    tier = result["corpus"]
    if tier not in ("real-general-v2-dev", "real-general-v2-holdout"):
        raise ValueError("Unknown edition 2 corpus")
    manifest = Path(__file__).with_name(tier + "-manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != result["manifest_sha256"]:
        raise ValueError("CPU corpus manifest changed")
    frontier = "schema" in result
    workload = result.get("workload")
    derived = workload in ("small-block", "small-file")
    names = {row["file"] for row in result["files"]}
    if not derived:
        selected = json.loads(manifest)
        if frontier:
            selected = [row for row in selected if row["name"] in names]
        elif workload:
            selected = [row for row in selected if workload in row["workloads"]]
        members = {row["name"]: (row["bytes"], row["category"]) for row in selected}
        if members.keys() != names:
            raise ValueError("Incomplete CPU workload selection")
        if frontier or workload:
            digest = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
            if digest != result["workload_sha256"]:
                raise ValueError("CPU workload digest mismatch")
    else:
        # Derived blocks and tar members have their own names and sizes.
        members = {row["file"]: (row["input"], row["category"]) for row in result["files"]}
        if tier == "real-general-v2-dev":
            from real_workloads import check_selection
            check_selection(workload, [size for size, _ in members.values()], result["workload_sha256"])
    expected = {(codec, name) for codec in result["configurations"] for name in names}
    groups = defaultdict(dict)
    for trial in result["trials"]:
        key = trial["codec"], trial["file"]
        repeat = trial["repeat"]
        if (key not in expected or repeat in groups[key] or
                trial.get("verified", not frontier) is not True or
                any(not isfinite(trial[k]) or trial[k] <= 0
                    for k in ("output", "compress_s", "decompress_s"))):
            raise ValueError(f"Invalid or duplicate CPU trial for {key}")
        groups[key][repeat] = trial
    repeats = set(range(result["repeats"]))
    if not expected or not repeats or groups.keys() != expected or len(result["files"]) != len(expected):
        raise ValueError("Incomplete CPU results")
    for row in result["files"]:
        key = row["codec"], row["file"]
        if key not in expected or groups[key].keys() != repeats:
            raise ValueError(f"Missing CPU repetitions or duplicate summary for {key}")
        expected.remove(key)
        samples = groups[key].values()
        hybrid_auto = row["codec"].startswith("auto-")
        output_ok = (row["output"] == int(median(t["output"] for t in samples))) if hybrid_auto else (
            all(t["output"] == row["output"] for t in samples) and
            len({t.get("archive_sha256") for t in samples}) == 1
        )
        if (row["input"] <= 0 or members[row["file"]] != (row["input"], row["category"]) or
                any((t["input"], t["category"]) != members[row["file"]] for t in samples if not frontier) or
                not output_ok or
                any(row[k] != median(t[k] for t in samples) for k in ("compress_s", "decompress_s"))):
            raise ValueError(f"Inconsistent CPU summary for {key}")


def gpu_results(result, workload=None):
    """Recompute rates from the raw trials, including unpaired cached screens."""
    from gpu_compare import balanced_summary, summarize, validate_trials

    manifest = Path(__file__).with_name("real-general-v2-dev-manifest.json")
    if (result["corpus"] != "real-general-v2-dev" or
            hashlib.sha256(manifest.read_bytes()).hexdigest() != result["manifest_sha256"]):
        raise ValueError("Unknown GPU development manifest")
    validate_trials(result, result["corpus"])
    members = {item["name"]: item for item in load(manifest)}
    for item in result["inputs"]:
        original = members.get(item["name"])
        if not original or any(original[k] != item[k] for k in ("bytes", "category")):
            raise ValueError(f"GPU input differs from manifest: {item['name']}")
    inputs = result["inputs"]
    if workload:
        names = {name for name, item in members.items() if workload in item["workloads"]}
        inputs = [item for item in inputs if item["name"] in names]
        if not names or len(inputs) != len(names):
            raise ValueError("Incomplete GPU workload selection")
    args = inputs, result["trials"], result["codecs"], result["repeats"]
    totals = summarize(*args)["overall"]
    balanced = balanced_summary(*args)
    yield f"All ({len(inputs)} files)", {
        codec: dict(share=row["archive_fraction"], encode_MB_s=row["encode_mb_s"]["median"],
                    decode_MB_s=row["decode_mb_s"]["median"]) for codec, row in totals.items()}
    yield "Equal categories", balanced["overall"]
    yield from sorted(balanced["categories"].items())
    for name, rates in balanced["files"].items():
        yield f"`{name}`", rates


def paired_restore(result):
    """Summarize restore_pair.py trials without reading the original inputs."""
    manifest = Path(__file__).with_name("real-general-v2-dev-manifest.json")
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != result["manifest_sha256"]:
        raise ValueError("Unknown paired restoration manifest")
    items = {item["name"]: item for item in load(manifest)}
    rates, categories = {}, defaultdict(list)
    times = [0, 0]
    total = 0
    for row in result["trials"]:
        name = row["file"]
        if not row["verified"] or name in rates:
            raise ValueError(f"Unverified or duplicate trial for {name}")
        size = items[name]["bytes"]
        total += size
        categories[items[name]["category"]].append(name)
        rates[name] = []
        for i, arm in enumerate("ab"):
            samples = row["decode_ns"][arm]
            if len(samples) != result["order"].count(arm) or any(ns <= 0 for ns in samples):
                raise ValueError(f"Invalid timing series for {name}")
            elapsed = median(samples[result["warmups_per_arm"]:])
            times[i] += elapsed
            rates[name].append(size * 1000 / elapsed)

    def combine(pairs):
        return tuple(geometric_mean(values) for values in zip(*pairs))

    if not rates:
        raise ValueError("No paired trials")
    groups = {key: combine(rates[n] for n in names) for key, names in sorted(categories.items())}
    yield f"All ({len(rates)} files)", *(total * 1000 / ns for ns in times)
    yield "Equal categories", *combine(groups.values())
    for name, pair in (*groups.items(), *rates.items()):
        yield name, *pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cpu", type=Path)
    parser.add_argument("fulgur", type=Path, nargs="?")
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--workload", choices=["screen", "long-range", "large-stream", "mixed-entropy", "incompressible"],
                        help="report a tagged slice of an existing full general-purpose run")
    parser.add_argument("--device-memory", type=Path, action="append", default=[],
                        help="manifest-matched Nsight allocation diagnostics (repeat for separate runs)")
    args = parser.parse_args()
    cpu_file = load(args.cpu)
    if cpu_file.get("boundary") == "warm-host-to-host":
        if args.fulgur or args.extra or args.device_memory:
            parser.error("use gpu_merge.py to combine GPU results before reporting")
        try:
            rows = list(gpu_results(cpu_file, args.workload))
        except ValueError as error:
            parser.error(str(error))
        print("Warm host buffers. Fulgur restores on CPU, nvCOMP on GPU. "
              "All uses byte totals. Categories weight members equally with geometric mean rates.")
        if cpu_file.get("comparison") == "unpaired-cached-screen":
            print("Unpaired screen with cached nvCOMP measurements.")
        print("\n| Scope | Configuration | Stored / input | Encode MB/s | Decode MB/s |")
        print("|---|---|---:|---:|---:|")
        for scope, rates in rows:
            for codec, row in rates.items():
                print(f"| {scope} | {codec} | {row['share']:.3%} | "
                      f"{row['encode_MB_s']:.1f} | {row['decode_MB_s']:.1f} |")
        return
    if "warmups_per_arm" in cpu_file:
        if args.fulgur or args.extra or args.workload or args.device_memory:
            parser.error("paired restoration takes a single result file")
        label = "Portable CPU restoration"
        if "backend" in cpu_file and "preset" in cpu_file:
            label += f" of {cpu_file['backend'].upper()} {cpu_file['preset'].title()} archives"
        print(label + "\n")
        print("| Scope | Reference MB/s | Candidate MB/s | Change |")
        print("|---|---:|---:|---:|")
        for scope, a, b in paired_restore(cpu_file):
            print(f"| {scope} | {a:.1f} | {b:.1f} | {b / a - 1:+.2%} |")
        return
    separate_gpu = [load(args.fulgur)] if args.fulgur else []
    encode_boundary = cpu_file.get("encode_boundary", "file-to-file")
    decode_boundary = cpu_file.get("decode_boundary", "file-to-file")
    data, trials = defaultdict(dict), defaultdict(list)
    configurations = {}
    for result in (cpu_file, *map(load, args.extra), *separate_gpu):
        if cpu_file.get("corpus", "").startswith("real-general-v2-"):
            if result.get("corpus") != cpu_file["corpus"]:
                parser.error("CPU corpus mismatch")
            try:
                validate_cpu_v2(result)
            except (KeyError, ValueError, TypeError) as error:
                parser.error(f"Invalid CPU report: {error}")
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
    equal_members = cpu_file.get("corpus", "").startswith("real-general-v2-")
    if equal_members:
        # Each point in a frontier sweep can be selected independently.
        primary = sorted(c for c in data if c.startswith(("zstd", "lz4-", "lzma2-", "xz")))
        baselines = set(primary)
    else:
        families = [("zstd3-auto", "zstd3-t32"), ("lzma2-on", "lzma2-32"),
                    ("lz4-1-auto",), ("lz4-9-auto",)]
        primary = [max(variants, key=lambda c: measure(data[c].values())[1])
                   for variants in families if all(codec in data for codec in variants)]
        if not primary:
            raise SystemExit("No complete primary baseline family in the result files")
        baselines = {codec for variants in families for codec in variants}
    presets = sorted(data.keys() - baselines)
    if not presets and not equal_members:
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
                   if row["file"] in files and "compress_peak_working_set" in row]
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
        if equal_members:
            print("All uses byte totals. Categories weight files equally, with geometric mean rates.")
        workload_report(data, trials, scopes, device_peaks, equal_members=equal_members)
    if equal_members:
        print("\n## Individual workloads\n")
        print("| Input | Configuration | Stored / input | Encode MB/s | Decode MB/s |")
        print("|---|---|---:|---:|---:|")
        for name in files:
            for codec, members in data.items():
                share, enc, dec = balanced([members[name]])
                print(f"| `{name}` | {codec} | {share:.3%} | {enc:.1f} | {dec:.1f} |")
    if not presets:
        return
    for competitor in primary:
        print(f"\n## Against {competitor}\n")
        if equal_members:
            print("Category rows compare mean stored share and geometric mean rates. "
                  "All and individual rows use byte totals.")
        print("Cells show percentage change in size, encode throughput and decode throughput. "
              "A strict encode win requires "
              "nonpositive size change and a clean separation of complete repetition times. "
              "Practical size parity uses the 0.5% band.\n")
        print("| Scope | " + " | ".join(presets) + " |")
        print("|---|" + "---:|" * len(presets))
        for title, selected in [*scopes.items(), *((f"`{f}`", {f}) for f in files)]:
            category = equal_members and title in scopes and title != "All"
            aggregate = balanced if category else measure
            size, speed, decode = aggregate(data[competitor][f] for f in selected)
            weights = data[competitor] if category else None
            baseline_repetitions = repetitions(trials[competitor], selected, weights)
            fastest = min(baseline_repetitions)
            values = []
            for preset in presets:
                out, mbps, decode_mbps = aggregate(data[preset][f] for f in selected)
                preset_repetitions = repetitions(trials[preset], selected, weights)
                slower = max(preset_repetitions) >= fastest
                ratio = out / size - 1
                if min(len(baseline_repetitions), len(preset_repetitions)) < 2:
                    result = "single trial"
                elif slower:
                    result = "larger, speed loss or overlap" if out > size else "speed loss or overlap"
                elif out <= size:
                    result = "separated balanced rates" if category else "strict"
                else:
                    result = "faster, size parity" if ratio <= .005 else "larger, faster"
                metric = "stored share" if category else "bytes"
                values.append(f"{ratio:+.2%} {metric}, {mbps / speed - 1:+.1%} encode ({result}), "
                              f"{decode_mbps / decode - 1:+.1%} decode")
            print(f"| {title} | " + " | ".join(values) + " |")


if __name__ == "__main__":
    main()
