"""Compare fixed CLI binaries on whole files or concatenated development inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from run import run, same_bytes
from scratch import archive_in_memory, CHUNK_BYTES, verify_stdout


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def concatenated_input(sources, rows, repetitions, cache):
    aggregate = hashlib.sha256()
    size = 0
    for repeat in range(repetitions):
        for path, row in zip(sources, rows):
            member = hashlib.sha256()
            with path.open("rb") as source:
                while chunk := source.read(CHUNK_BYTES):
                    aggregate.update(chunk)
                    size += len(chunk)
                    if repeat == 0:
                        member.update(chunk)
            if repeat == 0 and member.hexdigest() != row["sha256"]:
                raise RuntimeError(f"Corpus hash mismatch: {path.name}")
    digest = aggregate.hexdigest()
    target = cache / digest
    if target.is_file() and target.stat().st_size == size and sha256(target) == digest:
        return target, size, digest, 0
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temporary:
        staged = Path(temporary) / "input"
        with staged.open("wb") as output:
            for _ in range(repetitions):
                for path in sources:
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, output, CHUNK_BYTES)
        if sha256(staged) != digest:
            raise RuntimeError("Corpus changed while preparing the concatenated input")
        staged.replace(target)
    return target, size, digest, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", choices=["dev", "real-dev", "real-extended", "real-specialized",
                                              "real-general-v1-dev", "real-general-v2-dev"],
                        default="dev")
    parser.add_argument("--data-root", type=Path, help="base directory for corpus files (default: data)")
    parser.add_argument("--case", metavar="MEMBER", help="compare one manifest member directly")
    parser.add_argument("--corpus-repetitions", type=int,
                        help="repeat the legacy development corpus for diagnostic comparisons")
    parser.add_argument("--allow-different-archives", action="store_true",
                        help="require stable archive bytes for each binary independently")
    decoders = parser.add_mutually_exclusive_group()
    decoders.add_argument("--decoder", type=Path, help="verify both archives with this CPU-only Fulgur CLI")
    decoders.add_argument("--bwt-decoder", type=Path,
                        help="use --encode for both BWT binaries and this shared CPU decoder")
    parser.add_argument("--candidate-bwt-decoder", type=Path,
                        help="use a separate CPU BWT decoder for the candidate tile configuration")
    parser.add_argument("--fulgur-arg", action="append", default=[],
                        help="append an encoder argument for both Fulgur CLIs")
    parser.add_argument("--candidate-preset",
                        help="use the Fulgur CLI and this preset for the candidate")
    parser.add_argument("--candidate-arg", action="append", default=[],
                        help="append an argument to the candidate compressor")
    parser.add_argument("--zstd-baseline", choices=["-T0", "-T32"],
                        help="use Zstandard level 3 with checksum and this thread setting for baseline")
    parser.add_argument("--candidate-first", action="store_true",
                        help="reverse the starting order of the alternating trials")
    parser.add_argument("--scratch-root", type=Path,
                        help="archive scratch and reusable input cache location (default: data)")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--memory-output", action="store_true",
                         help="time file-to-pipe encoding and retain at most --memory-limit-mib per archive")
    storage.add_argument("--restore-file", action="store_true",
                         help="measure decoder file-to-file timing and then compare the restored file")
    parser.add_argument("--memory-limit-mib", type=int, default=1024,
                        help="in-memory archive cap (default: 1024 MiB)")
    args = parser.parse_args()
    default_repetitions = 4 if args.corpus == "dev" and not args.case else 1
    repetitions = args.corpus_repetitions if args.corpus_repetitions is not None else default_repetitions
    if repetitions < 1:
        parser.error("--corpus-repetitions must be positive")
    if args.corpus != "dev" and repetitions != 1:
        parser.error("real-world stream comparisons use exactly one copy of each manifest member")
    if args.case and repetitions != 1:
        parser.error("a single member comparison requires exactly one copy")
    if args.candidate_bwt_decoder and (not args.bwt_decoder or not args.allow_different_archives):
        parser.error("a separate BWT decoder requires --bwt-decoder and --allow-different-archives")
    if args.zstd_baseline and (args.bwt_decoder or not args.allow_different_archives):
        parser.error("Zstandard comparison requires --allow-different-archives and a Fulgur candidate")
    if args.fulgur_arg and (args.bwt_decoder or args.zstd_baseline):
        parser.error("--fulgur-arg requires two Fulgur CLI encoders")
    if args.memory_limit_mib < 1:
        parser.error("--memory-limit-mib must be positive")
    if args.memory_output and args.bwt_decoder:
        parser.error("the fixed BWT experiment binaries require file outputs")
    root = Path.cwd()
    manifest = root / "bench" / f"{args.corpus}-manifest.json"
    rows = json.loads(manifest.read_bytes())
    corpus_root = (args.data_root or root / "data") / args.corpus
    scratch_root = (args.scratch_root or root / "data").resolve()
    if args.case:
        member = next((row for row in rows if row["name"] == args.case), None)
        if member is None:
            parser.error(f"unknown member of {args.corpus}: {args.case}")
        input_path = corpus_root / member["name"]
        input_size = input_path.stat().st_size
        input_digest = sha256(input_path)
        if input_digest != member["sha256"]:
            raise RuntimeError(f"Corpus hash mismatch: {input_path.name}")
        input_written = 0
    else:
        sources = [corpus_root / row["name"] for row in rows]
        input_path, input_size, input_digest, input_written = concatenated_input(
            sources, rows, repetitions, scratch_root / ".stream-cache")
    restore_file = args.restore_file or args.bwt_decoder is not None
    binaries = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    decoder = args.bwt_decoder or args.decoder
    decoder = decoder.resolve() if decoder else None
    report = dict(manifest_sha256=sha256(manifest), repetitions_of_corpus=repetitions,
                  flags=["--encode"] if args.bwt_decoder else ["-q", "-l", "high"],
                  binaries={name: sha256(path) for name, path in binaries.items()}, trials=[],
                  input_bytes=input_size, input_sha256=input_digest,
                  encode_boundary="file-to-pipe" if args.memory_output else "file-to-file",
                  decode_boundary="file-to-file" if restore_file else (
                      "pipe-to-pipe-with-verification" if args.memory_output
                      else "file-to-pipe-with-verification"),
                  scratch_root=str(scratch_root), scratch_file_bytes_written=input_written)
    if args.case:
        report["case"] = args.case
    if args.candidate_preset:
        report["candidate_flags"] = ["-q", "-l", args.candidate_preset]
    if args.fulgur_arg:
        if "candidate_flags" in report:
            report["candidate_flags"] += args.fulgur_arg
        report["flags"] += args.fulgur_arg
    if args.candidate_arg:
        report["candidate_flags"] = report.get("candidate_flags", report["flags"]) + args.candidate_arg
    if decoder:
        report["binaries"]["decoder"] = sha256(decoder)
    candidate_decoder = args.candidate_bwt_decoder
    if candidate_decoder:
        candidate_decoder = candidate_decoder.resolve()
        report["binaries"]["candidate_decoder"] = sha256(candidate_decoder)
    if args.zstd_baseline:
        report["baseline_flags"] = ["-q", "-3", "--check", args.zstd_baseline]
    with tempfile.TemporaryDirectory(dir=scratch_root) as directory:
        directory = Path(directory)
        packed, restored = directory / "packed", directory / "restored"
        archive_hashes = {}
        order = list(binaries.items())
        if args.candidate_first:
            order.reverse()
        for repeat in range(3):
            for name, binary in order if repeat % 2 == 0 else reversed(order):
                flags = report.get(f"{name}_flags", report["flags"])
                selected_decoder = (binary if args.zstd_baseline and name == "baseline"
                                    else (candidate_decoder if name == "candidate" and candidate_decoder
                                          else decoder or binary))
                if args.memory_output:
                    encode, chunks, archive_size, digest = archive_in_memory(
                        [binary, *flags, "-c", input_path], args.memory_limit_mib * CHUNK_BYTES)
                    decode = verify_stdout([selected_decoder, "-q", "-d", "-c", "-"],
                                           input_path, chunks=chunks)
                    del chunks
                else:
                    encode_args = ([input_path, packed] if flags == ["--encode"]
                                   else ["-o", packed, input_path])
                    encode, _ = run([binary, *flags, *encode_args])
                    archive_size = packed.stat().st_size
                    digest = sha256(packed)
                    report["scratch_file_bytes_written"] += archive_size
                    if restore_file:
                        decode_args = (["--decode", packed, restored] if args.bwt_decoder
                                       else ["-q", "-d", "-o", restored, packed])
                        decode, _ = run([selected_decoder, *decode_args])
                        if not same_bytes(input_path, restored):
                            raise RuntimeError(f"Decompression mismatch: {name}")
                        report["scratch_file_bytes_written"] += input_size
                        restored.unlink()
                    else:
                        decode = verify_stdout([selected_decoder, "-q", "-d", "-c", packed], input_path)
                    packed.unlink()
                key = name if args.allow_different_archives else "shared"
                if archive_hashes.setdefault(key, digest) != digest:
                    raise RuntimeError(f"Compressed bytes differ: {name}")
                report["trials"].append(dict(codec=name, repeat=repeat, archive_bytes=archive_size,
                                             encode_s=encode, decode_s=decode))
        if args.allow_different_archives:
            report["archive_sha256_by_codec"] = archive_hashes
        else:
            report["archive_sha256"] = archive_hashes["shared"]
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
