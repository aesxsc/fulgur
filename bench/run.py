"""Per-file benchmark with repeated, verified physical or pipe measurements."""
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

from scratch import archive_in_memory, CHUNK_BYTES, verify_stdout
from real_corpus import GENERAL_TIERS

ROOT = Path(__file__).resolve().parents[1]
CLI_NAME = "fulgur.exe" if os.name == "nt" else "fulgur"


def same_bytes(left, right, expected_sha256=None):
    digest = hashlib.sha256() if expected_sha256 is not None else None
    with left.open("rb") as a, right.open("rb") as b:
        while chunk := a.read(1 << 20):
            if chunk != b.read(len(chunk)):
                return False
            if digest is not None:
                digest.update(chunk)
        return b.read(1) == b"" and (digest is None or digest.hexdigest() == expected_sha256)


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


def resolve_zstd(override):
    if override is not None:
        return override.resolve()
    if os.name == "nt":
        return (ROOT / "tools/zstd/zstd-v1.6.0-win64/zstd.exe").resolve()
    return Path(shutil.which("zstd") or "zstd").resolve()


ZSTD3_MODES = {"zstd3-single": "--single-thread", "zstd3-t1": "-T1",
               "zstd3-auto": "-T0", "zstd3-t32": "-T32"}
ZSTD_AUTO = {f"zstd{level}-auto": level for level in (1, 6, 9, 15, 19)}
LZMA2_MODES = ("lzma2-1", "lzma2-on", "lzma2-32")
LZMA2_CHUNKS = {"lzma2-chunk32m": 32, "lzma2-chunk64m": 64}
LZ4_LEVELS = {"lz4-1-auto": 1, "lz4-9-auto": 9}
DEFAULT_CPU_CONFIGURATIONS = (*ZSTD3_MODES, *LZMA2_MODES)


def cpu_configurations(zstd, zip7, lz4):
    controls = {label: (zstd, ["-q", "-3", "--check", mode])
                for label, mode in ZSTD3_MODES.items()}
    controls.update((label, (zstd, ["-q", f"-{level}", "--check", "-T0"]))
                    for label, level in ZSTD_AUTO.items())
    controls.update((label, (zip7, lzma2_flags(label.removeprefix("lzma2-"))))
                    for label in LZMA2_MODES)
    for label, chunk in LZMA2_CHUNKS.items():
        flags = lzma2_flags("32")
        flags[3] += f":d=32m:c={chunk}m"
        controls[label] = (zip7, flags)
    controls.update((label, (lz4, ["-q", "-z", f"-{level}", "-T0", "--content-size"]))
                    for label, level in LZ4_LEVELS.items())
    return controls


FULGUR_PRESETS = ("fast", "balanced", "high", "max-ratio", "extreme")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=["cpu", "fulgur", "secondary", "block-sort", "bwt-hybrid"], required=True)
    parser.add_argument("--fulgur", type=Path,
                        default=ROOT / "build" / ("Release/" + CLI_NAME if os.name == "nt" else CLI_NAME))
    parser.add_argument("--zstd", type=Path, help="Zstandard CLI (Windows release or Linux PATH by default)")
    parser.add_argument("--with-zstd3", action="store_true",
                        help="rotate Fulgur against checksummed Zstandard level 3 with -T0 and -T32")
    parser.add_argument("--lz4", type=Path, help="LZ4 CLI (defaults to PATH)")
    parser.add_argument("--seven-zip", type=Path, help="7-Zip CLI (defaults to the native release or PATH)")
    parser.add_argument("--fulgur-decoder", type=Path,
                        help="verify the Fulgur suite with a separate CPU-only CLI")
    parser.add_argument("--fulgur-arg", action="append", default=[],
                        help="append an encoder option to the Fulgur command, e.g. --fulgur-arg=--quiet")
    parser.add_argument("--fulgur-backend", choices=["auto", "cpu", "cuda"],
                        help="select the encoding backend (default: CUDA)")
    parser.add_argument("--fulgur-point", action="append",
                        choices=[f"{backend}-{level}" for backend in ("auto", "cpu", "cuda")
                                 for level in FULGUR_PRESETS],
                        help="rotate explicit backend-preset pairs instead of --fulgur-backend and --preset")
    parser.add_argument("--bsc", type=Path)
    parser.add_argument("--bsc-configuration", action="append", metavar="NAME",
                        help="select a block-sort configuration, repeat to rotate several")
    parser.add_argument("--bwt-encoder", type=Path)
    parser.add_argument("--bwt-decoder", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--preset", action="append", choices=FULGUR_PRESETS)
    parser.add_argument("--corpus", choices=["dev", "validation", "validation-supplement",
                                           "real-dev", "real-extended", "real-specialized", "real-holdout",
                                           "real-holdout-media", "real-sustained", "real-workloads-2026", *GENERAL_TIERS],
                        default="dev")
    parser.add_argument("--workload", choices=["screen", "long-range", "small-block", "small-file", "large-stream", "mixed-entropy", "incompressible"],
                        help="select a workload in a versioned manifest")
    parser.add_argument("--pipe-diagnostics", action="store_true",
                        help="record time to first pipe output and process peak host memory")
    parser.add_argument("--gnu-time", type=Path,
                        help="Linux GNU Time executable for --pipe-diagnostics")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--scratch-root", type=Path,
                        help="store temporary archives and decoded files on this drive")
    parser.add_argument("--no-prewarm", action="store_true",
                        help="hash the input during reconstruction checks instead of before timing")
    parser.add_argument("--stream-verify", action="store_true",
                        help="verify decoder stdout byte for byte without writing a restored file")
    parser.add_argument("--memory-output", action="store_true",
                        help="retain one archive in RAM and verify through pipes (development only)")
    parser.add_argument("--memory-limit-mib", type=int, default=1024,
                        help="per-archive cap for --memory-output (default: 1024 MiB)")
    parser.add_argument("--cpu-configuration", action="append",
                        choices=(*DEFAULT_CPU_CONFIGURATIONS, *ZSTD_AUTO, *LZMA2_CHUNKS, *LZ4_LEVELS),
                        help="select a CPU reference in the CPU or Fulgur suite, repeat to rotate several")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int,
                        help="release the benchmark lease after this many newly verified trials")
    parser.add_argument("--windows-peak-ram", action="store_true",
                        help="record each process's peak working set outside the timing boundary")
    args = parser.parse_args()
    if args.runs < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("--runs and --stop-after must be positive")
    if args.windows_peak_ram and os.name != "nt":
        parser.error("--windows-peak-ram requires Windows")
    if args.fulgur_decoder and args.suite != "fulgur":
        parser.error("--fulgur-decoder requires the Fulgur suite")
    if args.with_zstd3 and args.suite != "fulgur":
        parser.error("--with-zstd3 requires the Fulgur suite")
    if args.cpu_configuration and args.suite not in ("cpu", "fulgur"):
        parser.error("--cpu-configuration requires the CPU or Fulgur suite")
    if (args.fulgur_arg or args.fulgur_backend) and args.suite != "fulgur":
        parser.error("--fulgur-arg and --fulgur-backend require the Fulgur suite")
    if args.fulgur_point and (len(set(args.fulgur_point)) != len(args.fulgur_point) or args.fulgur_arg):
        parser.error("use distinct --fulgur-point values without --fulgur-arg overrides")
    if args.fulgur_point and (args.suite != "fulgur" or args.fulgur_backend or args.preset):
        parser.error("--fulgur-point requires the Fulgur suite without --fulgur-backend or --preset")
    if any(flag.split('=', 1)[0] == '--backend' for flag in args.fulgur_arg):
        parser.error("select the encoder with --fulgur-backend")
    if args.pipe_diagnostics and not args.memory_output:
        parser.error("--pipe-diagnostics requires --memory-output")
    if args.gnu_time and (os.name == "nt" or not args.pipe_diagnostics):
        parser.error("--gnu-time requires Linux --pipe-diagnostics")
    if args.pipe_diagnostics and os.name != "nt":
        timer = args.gnu_time or shutil.which("time")
        if not timer:
            parser.error("--pipe-diagnostics requires GNU Time on Linux (pass --gnu-time)")
        args.gnu_time = Path(timer).resolve()
        try:
            version = subprocess.check_output([args.gnu_time, "--version"], text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            parser.error(f"Cannot run GNU Time: {exc}")
        if not version.startswith(("time (GNU Time)", "GNU time")):
            parser.error("--gnu-time must specify GNU Time")
    if args.bsc_configuration and args.suite != "block-sort":
        parser.error("--bsc-configuration requires the block-sort suite")
    if args.memory_limit_mib < 1:
        parser.error("--memory-limit-mib must be positive")
    if args.memory_output:
        args.stream_verify = True
    if args.stream_verify:
        if args.suite in ("block-sort", "bwt-hybrid"):
            parser.error("--stream-verify requires a suite whose decoders support stdout")
    if os.name == "nt":
        default_zip7 = ROOT / "tools/7zip/x64/7za.exe"
    else:
        default_zip7 = Path(shutil.which("7z") or shutil.which("7zz") or "7z")
    zstd = resolve_zstd(args.zstd)
    zip7 = (args.seven_zip or default_zip7).resolve()
    lz4 = (args.lz4 or Path(shutil.which("lz4") or "lz4")).resolve()
    controls = cpu_configurations(zstd, zip7, lz4)
    libdeflate = None
    configurations = {}
    fulgur_labels = ()
    if args.suite == "cpu":
        selected = args.cpu_configuration or DEFAULT_CPU_CONFIGURATIONS
        configurations = {name: controls[name] for name in selected}
    elif args.suite == "fulgur":
        encoder = args.fulgur.resolve()
        help_text = subprocess.check_output([encoder, "--help"], stderr=subprocess.STDOUT)
        backend = args.fulgur_backend or "cuda"
        if b"--backend" in help_text:
            flags = ["--backend", backend]
        elif backend == "cuda":
            flags = []  # Historical Fulgur builds encoded only with CUDA.
        else:
            parser.error("this Fulgur build has no selectable CPU encoder")
        if args.fulgur_point and not flags:
            parser.error("--fulgur-point requires a selectable backend")
        fulgur_labels = args.fulgur_point or args.preset or ("fast", "balanced")
        for label in fulgur_labels:
            preset, options = label, flags
            if args.fulgur_point:
                selected_backend, preset = label.split("-", 1)
                options = ["--backend", selected_backend]
            configurations[label] = (encoder, ["-q", "-l", preset, *options, *args.fulgur_arg])
        selected = args.cpu_configuration or []
        if args.with_zstd3:
            selected = ["zstd3-auto", "zstd3-t32", *selected]
        configurations.update((name, controls[name]) for name in selected)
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
        if args.bsc_configuration:
            for order in (5, 6, 8):
                for entropy in (0, 2):
                    configurations[f"bsc-st{order}-e{entropy}-cuda"] = (
                        bsc, [f"-m{order}", f"-e{entropy}", "-G", "-p"])
            unknown = set(args.bsc_configuration) - configurations.keys()
            if unknown:
                parser.error(f"unknown block-sort configuration: {', '.join(sorted(unknown))}")
            configurations = {name: configurations[name] for name in args.bsc_configuration}
    else:
        configurations.update((name, controls[name]) for name in ZSTD_AUTO)
        configurations.update((name, controls[name]) for name in LZ4_LEVELS)
        configurations["deflate-7zip-on"] = (zip7, ["a", "-tzip", "-mx=5", "-mm=Deflate",
            "-mmt=on", "-mtm=off", "-mtc=off", "-mta=off", "-bb0", "-y"])
        if os.name == "nt":
            libdeflate = next((ROOT / "tools/libdeflate").rglob("gzip.exe"), None)
        elif gzip := shutil.which("libdeflate-gzip"):
            libdeflate = Path(gzip).resolve()
        if libdeflate:
            configurations["deflate-libdeflate-6"] = (libdeflate, ["-6", "-c"])
    if args.memory_output and (args.suite not in ("cpu", "fulgur") or
                               any(name not in fulgur_labels and tool not in (zstd, lz4)
                                   for name, (tool, _) in configurations.items())):
        parser.error("--memory-output supports Fulgur, Zstandard and LZ4")
    for tool, _ in configurations.values():
        if not tool.is_file():
            parser.error(f"codec executable not found: {tool}")
    manifest = (ROOT / f"bench/{args.corpus}-manifest.json").read_bytes()
    rows = json.loads(manifest)
    if args.workload:
        rows = [row for row in rows if args.workload in row.get("workloads", ())]
        if not rows:
            parser.error(f"no {args.workload} inputs in {args.corpus}")
    corpus = args.data_root.resolve() / args.corpus
    if args.workload in ("small-block", "small-file"):
        from real_workloads import prepare

        scratch = (args.scratch_root or corpus.parent).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as inputs:
            derived = Path(inputs)
            derived_rows = prepare(rows, corpus, derived, args.workload)
            run_corpus(args, configurations, fulgur_labels, zstd, zip7, lz4, libdeflate,
                       manifest, derived_rows, derived, scratch)
    else:
        run_corpus(args, configurations, fulgur_labels, zstd, zip7, lz4, libdeflate,
                   manifest, rows, corpus, corpus.parent)


def run_corpus(args, configurations, fulgur_labels, zstd, zip7, lz4, libdeflate,
               manifest, rows, corpus, default_scratch):
    for row in rows:
        path = corpus / row["name"]
        if args.no_prewarm:
            if path.stat().st_size != row["bytes"]:
                raise RuntimeError(f"Corpus size mismatch: {row['name']}")
            continue
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != row["sha256"]:
                raise RuntimeError(f"Corpus hash mismatch: {row['name']}")
    settings = dict(configurations={name: dict(executable=tool.name, flags=flags,
                                               sha256=hashlib.sha256(tool.read_bytes()).hexdigest())
                                    for name, (tool, flags) in configurations.items()},
                    manifest_sha256=hashlib.sha256(manifest).hexdigest(), repeats=args.runs)
    if args.corpus in GENERAL_TIERS:
        settings["corpus"] = args.corpus
    if args.workload:
        settings["workload"] = args.workload
        settings["workload_sha256"] = hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()
        if args.corpus == "real-general-v2-dev" and args.workload in ("small-block", "small-file"):
            from real_workloads import check_selection
            check_selection(args.workload, [r["bytes"] for r in rows],
                            settings["workload_sha256"])
    if args.pipe_diagnostics:
        settings["pipe_diagnostics"] = ("GNU Time child peak RSS" if args.gnu_time
                                        else "Windows process peak working set")
        if args.gnu_time:
            settings["gnu_time_sha256"] = hashlib.sha256(args.gnu_time.read_bytes()).hexdigest()
    if args.suite == "bwt-hybrid":
        bwt_decoder = args.bwt_decoder.resolve()
        settings["configurations"]["bwt-hybrid"]["decoder"] = dict(
            executable=bwt_decoder.name, flags=["--decode"],
            sha256=hashlib.sha256(bwt_decoder.read_bytes()).hexdigest())
    fulgur_decoder = args.fulgur_decoder.resolve() if args.fulgur_decoder else None
    if fulgur_decoder:
        decoder = dict(executable=fulgur_decoder.name,
                       flags=["-q", "-d", "-c" if args.stream_verify else "-o"],
                       sha256=hashlib.sha256(fulgur_decoder.read_bytes()).hexdigest())
        for label in fulgur_labels:
            settings["configurations"][label]["decoder"] = decoder
    if args.windows_peak_ram:
        settings["windows_peak_ram"] = True
    if args.no_prewarm:
        settings["no_prewarm"] = True
    if args.stream_verify:
        settings["decode_boundary"] = "file-to-pipe-with-byte-verification"
    if args.memory_output:
        settings.update(encode_boundary="file-to-pipe",
                        decode_boundary="pipe-to-pipe-with-verification",
                        memory_limit_mib=args.memory_limit_mib, scratch_file_bytes_written=0)
    scratch = args.scratch_root.resolve() if args.scratch_root else default_scratch
    if args.scratch_root:
        settings["scratch_root"] = str(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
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
    start_count = len(trials)
    trial_count = args.runs * len(rows) * len(configurations)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        decoded = Path(temp) / "decoded"
        host_memory = (args.gnu_time, Path(temp) / "peak_host_kib") if args.gnu_time else None
        names = list(configurations)
        for repeat in range(args.runs):
            for index, row in enumerate(rows):
                name = row["name"]
                # Zstandard skips symlinked corpus members unless forced.
                source = (corpus / name).resolve(strict=True)
                rotation = (repeat + index) % len(names)
                for label in names[rotation:] + names[:rotation]:
                    if (name, label, repeat) in completed:
                        continue
                    tool, flags = configurations[label]
                    decoder_tool = (fulgur_decoder or tool) if label in fulgur_labels else tool
                    expected = row["sha256"] if args.no_prewarm else None
                    memory = [] if args.windows_peak_ram else None
                    observed = None
                    encode_diagnostics, decode_diagnostics = ({}, {}) if args.pipe_diagnostics else (None, None)
                    if args.memory_output:
                        compress, chunks, archive_size, archive_sha256 = archive_in_memory(
                            [tool, *flags, "-c", source], args.memory_limit_mib * CHUNK_BYTES,
                            memory=memory, diagnostics=encode_diagnostics, host_memory=host_memory)
                        decompress = verify_stdout([decoder_tool, "-q", "-d", "-c", "-"],
                                                   source, chunks=chunks, expected_sha256=expected,
                                                   memory=memory, diagnostics=decode_diagnostics, host_memory=host_memory)
                        del chunks
                    else:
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
                        if tool == libdeflate:
                            with packed.open("wb") as output:
                                compress, _ = run([tool, *flags, source], output, memory=memory)
                        else:
                            compress, _ = run(command, memory=memory)
                        if tool == zip7:
                            _, listing = run([tool, "l", "-slt", packed])
                            observed = re.findall(r"^Method = (.*)$", listing.decode(errors="replace"), re.M)
                            decode_command = [tool, "x", "-so", "-bb0", packed]
                        elif tool == lz4:
                            decode_command = ([tool, "-q", "-d", "-c", packed] if args.stream_verify
                                              else [tool, "-q", "-d", packed, decoded])
                        elif args.suite == "block-sort":
                            decode_command = [tool, "d", packed, decoded]
                        elif label == "bwt-hybrid":
                            decode_command = [bwt_decoder, "--decode", packed, decoded]
                        elif tool == libdeflate:
                            decode_command = [tool, "-d", "-c", packed]
                        else:
                            output_flags = ["-c"] if args.stream_verify else ["-o", decoded]
                            decode_command = [decoder_tool, "-q", "-d", *output_flags, packed]
                        if args.stream_verify:
                            decompress = verify_stdout(decode_command, source, expected_sha256=expected,
                                                       memory=memory)
                        else:
                            if tool in (zip7, libdeflate):
                                with decoded.open("wb") as output:
                                    decompress, _ = run(decode_command, output, memory=memory)
                            else:
                                decompress, _ = run(decode_command, memory=memory)
                            if not same_bytes(source, decoded, expected):
                                raise RuntimeError(f"Round trip failed: {label} {name}")
                        archive_size = packed.stat().st_size
                        packed.unlink()
                        if not args.stream_verify:
                            decoded.unlink()
                    trial = dict(file=name, category=row["category"], codec=label,
                                 input=row["bytes"], output=archive_size,
                                 compress_s=compress, decompress_s=decompress,
                                 settings=observed, repeat=repeat)
                    if memory is not None:
                        trial["compress_peak_working_set"], trial["decompress_peak_working_set"] = memory
                    if args.pipe_diagnostics:
                        trial["encode_diagnostics"] = encode_diagnostics
                        trial["decode_diagnostics"] = decode_diagnostics
                    if args.memory_output:
                        trial["archive_sha256"] = archive_sha256
                    trials.append(trial)
                    pending.write_text(json.dumps(dict(settings=settings, trials=trials)),
                                       encoding="utf-8")
                    pending.replace(partial)
                    if (args.stop_after is not None and len(trials) - start_count >= args.stop_after
                            and len(trials) < trial_count):
                        print(f"Saved {len(trials)}/{trial_count} verified trials in {partial}", flush=True)
                        return
                print(f"{repeat + 1}/{args.runs} {name}", flush=True)
    by_file = []
    for label in configurations:
        for row in rows:
            group = [t for t in trials if t["codec"] == label and t["file"] == row["name"]]
            if not label.startswith("auto-") and len({(t["output"], t.get("archive_sha256")) for t in group}) != 1:
                raise RuntimeError(f"Archive changed across trials: {label} {row['name']}")
            by_file.append(dict(codec=label, file=row["name"], category=row["category"],
                                input=row["bytes"], output=int(statistics.median(t["output"] for t in group)),
                                compress_s=statistics.median(t["compress_s"] for t in group),
                                decompress_s=statistics.median(t["decompress_s"] for t in group)))
    pending.write_text(json.dumps(dict(**settings, files=by_file, trials=trials),
                                  indent=2) + "\n", encoding="utf-8")
    pending.replace(args.output)
    partial.unlink(missing_ok=True)


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
