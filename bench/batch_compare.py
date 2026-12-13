"""Time one CLI process per development corpus and verify every output file."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from real_corpus import GENERAL_TIERS
from run import ROOT, resolve_zstd, run, same_bytes
from scratch import verify_stdout
from stream_compare import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fulgur", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", choices=["dev", "real-dev", "real-extended", "real-specialized",
                                           *GENERAL_TIERS],
                        default="dev")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data",
                        help="read the corpus from a subdirectory of this directory")
    parser.add_argument("--scratch-root", type=Path,
                        help="stage working inputs and outputs here (defaults to the data root)")
    parser.add_argument("--zstd", type=Path, help="Zstandard CLI (Windows release or Linux PATH by default)")
    parser.add_argument("--decoder", type=Path, help="verify Fulgur with this CPU-only executable")
    parser.add_argument("--fulgur-control", type=Path,
                        help="include a second Fulgur CLI and force CUDA for both Fulgur arms")
    parser.add_argument("--restore-file", action="store_true",
                        help="measure a batch file-to-file decode and compare the restored files")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    scratch = args.scratch_root.resolve() if args.scratch_root else data_root
    zstd = resolve_zstd(args.zstd)
    if not zstd.is_file():
        parser.error(f"Zstandard CLI not found at {zstd}. Supply --zstd PATH.")
    manifest = ROOT / "bench" / f"{args.corpus}-manifest.json"
    rows = json.loads(manifest.read_bytes())
    sources = [data_root / args.corpus / row["name"] for row in rows]
    for path, row in zip(sources, rows, strict=True):
        if path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
            raise RuntimeError(f"Corpus hash mismatch: {path.name}")

    fulgur = args.fulgur.resolve()
    fulgur_flags = ["-q", "-l", "high", "--stream-checksum"]
    if args.fulgur_control:
        fulgur_flags += ["--backend", "cuda"]
    settings = {
        "high": (fulgur, fulgur_flags, ".fg"),
    }
    if args.fulgur_control:
        settings["high-control"] = (args.fulgur_control.resolve(), fulgur_flags, ".fg")
    settings.update({
        "zstd3-auto": (zstd, ["-q", "-3", "--check", "-T0"], ".zst"),
        "zstd3-t32": (zstd, ["-q", "-3", "--check", "-T32"], ".zst"),
    })
    report = dict(manifest_sha256=sha256(manifest), input_bytes=sum(p.stat().st_size for p in sources),
                  configurations={key: dict(executable=binary.name, sha256=sha256(binary), flags=flags)
                                  for key, (binary, flags, _) in settings.items()}, trials=[],
                  encode_boundary="batch-file-to-file",
                  decode_boundary="batch-file-to-file" if args.restore_file
                  else "independent-file-to-pipe-with-verification")
    if args.scratch_root or args.data_root != ROOT / "data":
        report["scratch_root"] = str(scratch)
    decoder = args.decoder.resolve() if args.decoder else fulgur
    decoder_sha256 = sha256(decoder)
    for name, (_, _, suffix) in settings.items():
        if suffix == ".fg":
            report["configurations"][name]["decoder_sha256"] = decoder_sha256
    scratch.mkdir(parents=True, exist_ok=True)
    names = tuple(settings)
    for repeat in range(len(names)):
        for name in names[repeat:] + names[:repeat]:
            binary, flags, suffix = settings[name]
            with tempfile.TemporaryDirectory(dir=scratch) as temporary:
                work = [Path(temporary) / p.name for p in sources]
                for source, path in zip(sources, work):
                    try:
                        os.link(source.resolve(), path)
                    except OSError:
                        shutil.copyfile(source, path)
                encode, _ = run([binary, *flags, "--", *work])
                archives = [p.with_name(p.name + suffix) for p in work]
                sizes = {p.name: a.stat().st_size for p, a in zip(work, archives)}
                for path in work:
                    path.unlink()
                decode_binary = decoder if suffix == ".fg" else binary
                if args.restore_file:
                    decode, _ = run([decode_binary, "-q", "-d", "--", *archives])
                    for path, source in zip(work, sources):
                        if not same_bytes(path, source):
                            raise RuntimeError(f"Reconstruction mismatch for {name} on {source.name}")
                else:
                    decode = sum(verify_stdout([decode_binary, "-q", "-d", "-c", "--", archive], source)
                                 for archive, source in zip(archives, sources))
                report["trials"].append(dict(codec=name, repeat=repeat, stored_bytes=sizes,
                                             encode_s=encode, decode_s=decode))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
