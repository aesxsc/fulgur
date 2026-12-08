"""Summarize complete warm-host benchmark CSV files against the development manifest."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(path, expected, codec):
    with path.open(newline="", encoding="utf-8-sig") as source:
        csv_rows = csv.DictReader(source)
        native = "codec" in (csv_rows.fieldnames or [])
        rows = [row for row in csv_rows if not native or row["codec"] == codec]
    input_col, size_col = ("bytes", "packed") if native else ("input_bytes", "archive_bytes")
    encode_col, decode_col = ("host_encode_ms", "host_decode_ms") if native else ("encode_ms", "decode_ms")
    # Zstandard's buffer harness has the same four warm repetitions as the
    # native CUDA harness, without the latter's separate phase-tracing row.
    iteration_count = (5 if codec.startswith("zstd3-") else 6) if native else 4
    iterations = set(range(iteration_count))
    trials = {name: {} for name in expected}
    for row in rows:
        name, iteration = row["file"], int(row["iteration"])
        if name not in trials or int(row[input_col]) != expected[name] or iteration in trials[name]:
            raise ValueError(f"Unexpected or duplicate trial for {name} iteration {iteration}")
        trials[name][iteration] = row
    stored = {}
    encode_ms = decode_ms = 0.0
    for name, suite in trials.items():
        if set(suite) != iterations or len({row[size_col] for row in suite.values()}) != 1:
            raise ValueError(f"Incomplete trials or inconsistent archive size for {name}")
        warm = [suite[i] for i in range(1, 5 if native else 4)]
        stored[name] = int(suite[0][size_col])
        encode_ms += median(float(row[encode_col]) for row in warm)
        decode_ms += median(float(row[decode_col]) for row in warm)
    total = sum(expected.values())
    return stored, total / (1000 * encode_ms), total / (1000 * decode_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--codec", default="fulgur-high", help="codec name for native CSV files")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("dev-manifest.json"))
    parser.add_argument("--compare", type=Path, help="report each file whose size exceeds this run")
    args = parser.parse_args()
    expected = {row["name"]: row["bytes"] for row in json.loads(args.manifest.read_text(encoding="utf-8"))}
    try:
        baseline = summarize(args.compare, expected, args.codec)[0] if args.compare else None
        for path in args.results:
            stored, encode, decode = summarize(path, expected, args.codec)
            print(f"{path.name}  {sum(stored.values()):,} bytes  {encode:,.2f} encode  {decode:,.2f} decode MB/s")
            if baseline:
                for name, size in stored.items():
                    if size > baseline[name]:
                        print(f"  {name}  +{size - baseline[name]:,} bytes")
    except (KeyError, ValueError) as error:
        parser.exit(1, f"Invalid benchmark data: {error}\n")


if __name__ == "__main__":
    main()
