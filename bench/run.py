"""File-to-file benchmark. Outputs JSON with repeated verified measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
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


def run(command, stdout=None, *, memory=None):
    start = time.perf_counter()
    with subprocess.Popen(command, stdout=stdout or subprocess.PIPE, stderr=subprocess.PIPE) as child:
        output, errors = child.communicate()
        elapsed = time.perf_counter() - start
        if child.returncode:
            diagnostics = (errors or output or b"")[-2000:].decode(errors="replace")
            raise RuntimeError(f"{command[0]} exited with status {child.returncode}\n{diagnostics}")
        if memory is not None:
            from windows_memory import peak_working_set
            memory.append(peak_working_set(child))
    return elapsed, output


def lzma2_flags(threads):
    return ["a", "-t7z", "-mx=5", "-m0=LZMA2", "-mmt=" + threads,
            "-mtm=off", "-mtc=off", "-mta=off", "-bb0", "-y"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=["cpu", "fulgur", "secondary", "block-sort", "bwt-hybrid"], required=True)
    parser.add_argument("--fulgur", type=Path, default=ROOT / "build/Release/fulgur.exe")
    parser.add_argument("--fulgur-decoder", type=Path,
                        help="verify the Fulgur suite with a separate CPU-only CLI")
    parser.add_argument("--bsc", type=Path)
    parser.add_argument("--bwt-encoder", type=Path)
    parser.add_argument("--bwt-decoder", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--preset", action="append", choices=["fast", "balanced", "high", "max-ratio"])
    parser.add_argument("--corpus", choices=["dev", "validation", "validation-supplement"], default="dev")
    parser.add_argument("--cpu-configuration", action="append",
                        choices=["zstd3-single", "zstd3-t1", "zstd3-auto", "zstd3-t32",
                                 "lzma2-1", "lzma2-on", "lzma2-32",
                                 "lzma2-chunk32m", "lzma2-chunk64m"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--windows-peak-ram", action="store_true",
                        help="record each process's peak working set outside the timing boundary")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.windows_peak_ram and os.name != "nt":
        parser.error("--windows-peak-ram requires Windows")
    if args.fulgur_decoder and args.suite != "fulgur":
        parser.error("--fulgur-decoder requires the Fulgur suite")
    zstd = ROOT / "tools/zstd/zstd-v1.6.0-win64/zstd.exe"
    zip7 = ROOT / "tools/7zip/x64/7za.exe"
    lz4 = None
    libdeflate = None
    configurations = {}
    if args.suite == "cpu":
        for label, mode in [("single", "--single-thread"), ("t1", "-T1"),
                            ("auto", "-T0"), ("t32", "-T32")]:
            configurations["zstd3-" + label] = (zstd, ["-q", "-3", "--check", mode])
        for mode in ["1", "on", "32"]:
            configurations["lzma2-" + mode] = (zip7, lzma2_flags(mode))
        if args.cpu_configuration:
            for chunk in (32, 64):
                flags = configurations["lzma2-32"][1].copy()
                flags[3] += f":d=32m:c={chunk}m"
                configurations[f"lzma2-chunk{chunk}m"] = (zip7, flags)
            configurations = {name: configurations[name] for name in args.cpu_configuration}
    elif args.suite == "fulgur":
        for preset in args.preset or ["fast", "balanced"]:
            configurations[preset] = (args.fulgur.resolve(), ["-q", "-l", preset])
    elif args.suite == "bwt-hybrid":
        if not args.bwt_encoder or not args.bwt_decoder:
            parser.error("the bwt-hybrid suite requires --bwt-encoder and --bwt-decoder")
        configurations["bwt-hybrid"] = (args.bwt_encoder.resolve(), ["--encode"])
        for mode in ["on", "32"]:
            configurations["lzma2-" + mode] = (zip7, lzma2_flags(mode))
    elif args.suite == "block-sort":
        if not args.bsc:
            parser.error("the block-sort suite requires --bsc")
        bsc = args.bsc.resolve()
        configurations["bsc-bwt-cpu"] = (bsc, ["-m0", "-e2"])
        configurations["bsc-bwt-cuda-enabled"] = (bsc, ["-m0", "-e2", "-G"])
        configurations["bsc-bwt-no-preprocess"] = (bsc, ["-m0", "-e2", "-p"])
    else:
        for level in (1, 6, 9, 15, 19):
            configurations[f"zstd{level}-auto"] = (zstd, ["-q", f"-{level}", "--check", "-T0"])
        lz4_path = shutil.which("lz4")
        if not lz4_path:
            parser.error("the secondary suite requires lz4 on PATH")
        lz4 = Path(lz4_path).resolve()
        for level in (1, 9):
            configurations[f"lz4-{level}-auto"] = (lz4, ["-q", "-z", f"-{level}", "-T0", "--content-size"])
        configurations["deflate-7zip-on"] = (zip7, ["a", "-tzip", "-mx=5", "-mm=Deflate",
            "-mmt=on", "-mtm=off", "-mtc=off", "-mta=off", "-bb0", "-y"])
        libdeflate = next((ROOT / "tools/libdeflate").rglob("gzip.exe"), None)
        if libdeflate:
            configurations["deflate-libdeflate-6"] = (libdeflate, ["-6", "-c"])
    manifest = (ROOT / f"bench/{args.corpus}-manifest.json").read_bytes()
    rows = json.loads(manifest)
    corpus = ROOT / "data" / args.corpus
    for row in rows:
        with (corpus / row["name"]).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != row["sha256"]:
                raise RuntimeError(f"Corpus hash mismatch: {row['name']}")
    settings = dict(configurations={name: dict(executable=tool.name, flags=flags,
                                               sha256=hashlib.sha256(tool.read_bytes()).hexdigest())
                                    for name, (tool, flags) in configurations.items()},
                    manifest_sha256=hashlib.sha256(manifest).hexdigest(), repeats=args.runs)
    if args.suite == "bwt-hybrid":
        bwt_decoder = args.bwt_decoder.resolve()
        settings["configurations"]["bwt-hybrid"]["decoder"] = dict(
            executable=bwt_decoder.name, flags=["--decode"],
            sha256=hashlib.sha256(bwt_decoder.read_bytes()).hexdigest())
    fulgur_decoder = args.fulgur_decoder.resolve() if args.fulgur_decoder else None
    if fulgur_decoder:
        decoder = dict(executable=fulgur_decoder.name, flags=["-q", "-d", "-o"],
                       sha256=hashlib.sha256(fulgur_decoder.read_bytes()).hexdigest())
        for config in settings["configurations"].values():
            config["decoder"] = decoder
    if args.windows_peak_ram:
        settings["windows_peak_ram"] = True
    os.makedirs(args.output.parent, exist_ok=True)
    partial = args.output.with_suffix(".partial.json")
    pending = args.output.with_suffix(".pending.json")
    trials = []
    if args.resume and partial.exists():
        saved = json.loads(partial.read_text(encoding="utf-8"))
        if saved["settings"] != settings:
            raise RuntimeError(f"Resume configuration mismatch: {partial}")
        trials = saved["trials"]
    completed = {(t["file"], t["codec"], t["repeat"]) for t in trials}
    with tempfile.TemporaryDirectory(dir=ROOT / "data") as temp:
        decoded = Path(temp) / "decoded"
        names = list(configurations)
        for repeat in range(args.runs):
            for index, row in enumerate(rows):
                name = row["name"]
                source = corpus / name
                rotation = (repeat + index) % len(names)
                for label in names[rotation:] + names[:rotation]:
                    if (name, label, repeat) in completed:
                        continue
                    tool, flags = configurations[label]
                    suffix = ".zip" if label == "deflate-7zip-on" else ".7z" if tool == zip7 else ""
                    if tool == libdeflate:
                        suffix = ".gz"
                    packed = Path(temp) / ("archive" + suffix)
                    command = [tool, *flags, "-o", packed, source]
                    if tool == zip7:
                        command = [tool, *flags, packed, source]
                    elif tool == lz4:
                        command = [tool, *flags, source, packed]
                    elif args.suite == "block-sort":
                        command = [tool, "e", source, packed, *flags]
                    elif label == "bwt-hybrid":
                        command = [tool, *flags, source, packed]
                    memory = [] if args.windows_peak_ram else None
                    if tool == libdeflate:
                        with packed.open("wb") as output:
                            compress, _ = run([tool, *flags, source], output, memory=memory)
                    else:
                        compress, _ = run(command, memory=memory)
                    observed = None
                    if tool == zip7:
                        _, listing = run([tool, "l", "-slt", packed])
                        observed = re.findall(r"^Method = (.*)$", listing.decode(errors="replace"), re.M)
                        with decoded.open("wb") as output:
                            decompress, _ = run([tool, "x", "-so", "-bb0", packed], output, memory=memory)
                    elif tool == lz4:
                        decompress, _ = run([tool, "-q", "-d", packed, decoded], memory=memory)
                    elif args.suite == "block-sort":
                        decompress, _ = run([tool, "d", packed, decoded], memory=memory)
                    elif label == "bwt-hybrid":
                        decompress, _ = run([bwt_decoder, "--decode", packed, decoded], memory=memory)
                    elif tool == libdeflate:
                        with decoded.open("wb") as output:
                            decompress, _ = run([tool, "-d", "-c", packed], output, memory=memory)
                    else:
                        decompress, _ = run([fulgur_decoder or tool, "-q", "-d", "-o", decoded, packed],
                                            memory=memory)
                    if not same_bytes(source, decoded):
                        raise RuntimeError(f"Round trip failed: {label} {name}")
                    trial = dict(file=name, category=row["category"], codec=label,
                                 input=row["bytes"], output=packed.stat().st_size,
                                 compress_s=compress, decompress_s=decompress,
                                 settings=observed, repeat=repeat)
                    if memory is not None:
                        trial["compress_peak_working_set"], trial["decompress_peak_working_set"] = memory
                    trials.append(trial)
                    packed.unlink()
                    decoded.unlink()
                    pending.write_text(json.dumps(dict(settings=settings, trials=trials)),
                                       encoding="utf-8")
                    pending.replace(partial)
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
    pending.write_text(json.dumps(dict(**settings, files=by_file, trials=trials),
                                  indent=2) + "\n", encoding="utf-8")
    pending.replace(args.output)
    partial.unlink(missing_ok=True)


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
