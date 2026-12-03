"""File-to-file benchmark. Outputs JSON with repeated verified measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def same_bytes(left, right):
    with left.open("rb") as a, right.open("rb") as b:
        while chunk := a.read(1 << 20):
            if chunk != b.read(len(chunk)):
                return False
        return b.read(1) == b""


def run(command, stdout=None):
    start = time.perf_counter()
    result = subprocess.run(command, stdout=stdout or subprocess.PIPE, stderr=subprocess.PIPE)
    elapsed = time.perf_counter() - start
    result.check_returncode()
    return elapsed, result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=["cpu", "fulgur"], required=True)
    parser.add_argument("--fulgur", type=Path, default=ROOT / "build/Release/fulgur.exe")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--preset", action="append", choices=["fast", "balanced", "high"])
    parser.add_argument("--corpus", choices=["dev", "validation"], default="dev")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    zstd = ROOT / "tools/zstd/zstd-v1.6.0-win64/zstd.exe"
    zip7 = ROOT / "tools/7zip/x64/7za.exe"
    configurations = {}
    if args.suite == "cpu":
        for label, mode in [("single", "--single-thread"), ("t1", "-T1"),
                            ("auto", "-T0"), ("t32", "-T32")]:
            configurations["zstd3-" + label] = (zstd, ["-q", "-3", "--check", mode])
        for mode in ["1", "on", "32"]:
            configurations["lzma2-" + mode] = (zip7, ["a", "-t7z", "-mx=5", "-m0=LZMA2",
                "-mmt=" + mode, "-mtm=off", "-mtc=off", "-mta=off", "-bb0", "-y"])
    else:
        for preset in args.preset or ["fast", "balanced"]:
            configurations[preset] = (args.fulgur.resolve(), ["-q", "-l", preset])
    rows = json.loads((ROOT / f"bench/{args.corpus}-manifest.json").read_text(encoding="utf-8"))
    corpus = ROOT / "data" / args.corpus
    for row in rows:
        with (corpus / row["name"]).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != row["sha256"]:
                raise RuntimeError(f"Corpus hash mismatch: {row['name']}")
    trials = []
    with tempfile.TemporaryDirectory(dir=ROOT / "data") as temp:
        decoded = Path(temp) / "decoded"
        names = list(configurations)
        for repeat in range(args.runs):
            for index, row in enumerate(rows):
                name = row["name"]
                source = corpus / name
                rotation = (repeat + index) % len(names)
                for label in names[rotation:] + names[:rotation]:
                    tool, flags = configurations[label]
                    packed = Path(temp) / ("archive.7z" if tool == zip7 else "archive")
                    command = [tool, *flags, "-o", packed, source]
                    if tool == zip7:
                        command = [tool, *flags, packed, source]
                    compress, _ = run(command)
                    settings = None
                    if tool == zip7:
                        _, listing = run([tool, "l", "-slt", packed])
                        settings = re.findall(r"^Method = (.*)$", listing.decode(errors="replace"), re.M)
                        with decoded.open("wb") as output:
                            decompress, _ = run([tool, "x", "-so", "-bb0", packed], output)
                    else:
                        decompress, _ = run([tool, "-q", "-d", "-o", decoded, packed])
                    if not same_bytes(source, decoded):
                        raise RuntimeError(f"Round trip failed: {label} {name}")
                    trials.append(dict(file=name, category=row["category"], codec=label,
                                       input=row["bytes"], output=packed.stat().st_size,
                                       compress_s=compress, decompress_s=decompress,
                                       settings=settings, repeat=repeat))
                    packed.unlink()
                    decoded.unlink()
                print(f"{repeat + 1}/{args.runs} {name}", flush=True)
    by_file = []
    for label in configurations:
        for row in rows:
            group = [t for t in trials if t["codec"] == label and t["file"] == row["name"]]
            assert len({t["output"] for t in group}) == 1, (label, row["name"])
            by_file.append(dict(codec=label, file=row["name"], category=row["category"],
                                input=row["bytes"], output=group[0]["output"],
                                compress_s=statistics.median(t["compress_s"] for t in group),
                                decompress_s=statistics.median(t["decompress_s"] for t in group)))
    os.makedirs(args.output.parent, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        configurations={name: dict(executable=tool.name, flags=flags,
                                   sha256=hashlib.sha256(tool.read_bytes()).hexdigest())
                        for name, (tool, flags) in configurations.items()},
        files=by_file, trials=trials), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
