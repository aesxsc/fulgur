"""Compare fixed CLI binaries on a repeated concatenation of development inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from run import run, same_bytes


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus-repetitions", type=int, default=4,
                        help="concatenate this many copies of the development corpus (default: 4)")
    parser.add_argument("--allow-different-archives", action="store_true",
                        help="require stable archive bytes for each binary independently")
    decoders = parser.add_mutually_exclusive_group()
    decoders.add_argument("--decoder", type=Path, help="verify both archives with this CPU-only Fulgur CLI")
    decoders.add_argument("--bwt-decoder", type=Path,
                        help="use --encode for both BWT binaries and this shared CPU decoder")
    parser.add_argument("--candidate-bwt-decoder", type=Path,
                        help="use a separate CPU BWT decoder for the candidate tile configuration")
    parser.add_argument("--candidate-preset",
                        help="use the Fulgur CLI and this preset for the candidate")
    parser.add_argument("--zstd-baseline", choices=["-T0", "-T32"],
                        help="use Zstandard level 3 with checksum and this thread setting for baseline")
    args = parser.parse_args()
    if args.corpus_repetitions < 1:
        parser.error("--corpus-repetitions must be positive")
    if args.candidate_bwt_decoder and (not args.bwt_decoder or not args.allow_different_archives):
        parser.error("a separate BWT decoder requires --bwt-decoder and --allow-different-archives")
    if args.zstd_baseline and (args.bwt_decoder or not args.allow_different_archives):
        parser.error("Zstandard comparison requires --allow-different-archives and a Fulgur candidate")
    root = Path.cwd()
    manifest = root / "bench/dev-manifest.json"
    rows = json.loads(manifest.read_bytes())
    sources = [root / "data/dev" / row["name"] for row in rows]
    for path, row in zip(sources, rows):
        if sha256(path) != row["sha256"]:
            raise RuntimeError(f"Corpus hash mismatch: {path.name}")
    binaries = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    decoder = args.bwt_decoder or args.decoder
    decoder = decoder.resolve() if decoder else None
    report = dict(manifest_sha256=sha256(manifest), repetitions_of_corpus=args.corpus_repetitions,
                  flags=["--encode"] if args.bwt_decoder else ["-q", "-l", "high"],
                  binaries={name: sha256(path) for name, path in binaries.items()}, trials=[])
    if args.candidate_preset:
        report["candidate_flags"] = ["-q", "-l", args.candidate_preset]
    if decoder:
        report["binaries"]["decoder"] = sha256(decoder)
    candidate_decoder = args.candidate_bwt_decoder
    if candidate_decoder:
        candidate_decoder = candidate_decoder.resolve()
        report["binaries"]["candidate_decoder"] = sha256(candidate_decoder)
    if args.zstd_baseline:
        report["baseline_flags"] = ["-q", "-3", "--check", args.zstd_baseline]
    with tempfile.TemporaryDirectory(dir=root / "data") as directory:
        directory = Path(directory)
        input_path, packed, restored = [directory / name for name in ("input", "packed", "restored")]
        with input_path.open("wb") as output:
            for _ in range(args.corpus_repetitions):
                for path in sources:
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, output, 1 << 20)
        report["input_bytes"] = input_path.stat().st_size
        report["input_sha256"] = sha256(input_path)
        archive_hashes = {}
        for repeat in range(3):
            order = list(binaries.items())
            for name, binary in order if repeat % 2 == 0 else reversed(order):
                flags = report.get(f"{name}_flags", report["flags"])
                if args.zstd_baseline and name == "baseline":
                    encode, _ = run([binary, *flags, "-o", packed, input_path])
                    decode, _ = run([binary, "-q", "-d", "-o", restored, packed])
                elif args.bwt_decoder:
                    if flags == ["--encode"]:
                        encode, _ = run([binary, *flags, input_path, packed])
                    else:
                        encode, _ = run([binary, *flags, "-o", packed, input_path])
                    selected_decoder = candidate_decoder if name == "candidate" and candidate_decoder else decoder
                    decode, _ = run([selected_decoder, "--decode", packed, restored])
                else:
                    encode, _ = run([binary, *flags, "-o", packed, input_path])
                    decode, _ = run([decoder or binary, "-q", "-d", "-o", restored, packed])
                if not same_bytes(input_path, restored):
                    raise RuntimeError(f"Decompression mismatch: {name}")
                digest = sha256(packed)
                key = name if args.allow_different_archives else "shared"
                if archive_hashes.setdefault(key, digest) != digest:
                    raise RuntimeError(f"Compressed bytes differ: {name}")
                report["trials"].append(dict(codec=name, repeat=repeat, archive_bytes=packed.stat().st_size,
                                             encode_s=encode, decode_s=decode))
                packed.unlink()
                restored.unlink()
        if args.allow_different_archives:
            report["archive_sha256_by_codec"] = archive_hashes
        else:
            report["archive_sha256"] = archive_hashes["shared"]
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
