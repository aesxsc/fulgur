"""Time one CLI process per development corpus and verify every output file."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from run import ROOT, run, same_bytes
from stream_compare import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fulgur", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = ROOT / "bench/dev-manifest.json"
    rows = json.loads(manifest.read_bytes())
    sources = [ROOT / "data/dev" / row["name"] for row in rows]
    for path, row in zip(sources, rows):
        if sha256(path) != row["sha256"]:
            raise RuntimeError(f"Corpus hash mismatch: {path.name}")

    fulgur = args.fulgur.resolve()
    zstd = ROOT / "tools/zstd/zstd-v1.6.0-win64/zstd.exe"
    settings = {
        "high": (fulgur, ["-q", "-l", "high"], ".fg"),
        "zstd3-auto": (zstd, ["-q", "-3", "--check", "-T0"], ".zst"),
        "zstd3-t32": (zstd, ["-q", "-3", "--check", "-T32"], ".zst"),
    }
    report = dict(manifest_sha256=sha256(manifest), input_bytes=sum(p.stat().st_size for p in sources),
                  configurations={key: dict(executable=binary.name, sha256=sha256(binary), flags=flags)
                                  for key, (binary, flags, _) in settings.items()}, trials=[])
    names = tuple(settings)
    for repeat in range(3):
        for name in names[repeat:] + names[:repeat]:
            binary, flags, suffix = settings[name]
            with tempfile.TemporaryDirectory(dir=ROOT / "data") as temporary:
                work = [Path(temporary) / p.name for p in sources]
                for source, path in zip(sources, work):
                    try:
                        os.link(source, path)
                    except OSError:
                        shutil.copyfile(source, path)
                encode, _ = run([binary, *flags, "--", *work])
                archives = [p.with_name(p.name + suffix) for p in work]
                sizes = {p.name: a.stat().st_size for p, a in zip(work, archives)}
                for path in work:
                    path.unlink()
                decode, _ = run([binary, "-q", "-d", "--", *archives])
                for path, source in zip(work, sources):
                    if not same_bytes(path, source):
                        raise RuntimeError(f"Reconstruction mismatch for {name} on {source.name}")
                report["trials"].append(dict(codec=name, repeat=repeat, stored_bytes=sizes,
                                             encode_s=encode, decode_s=decode))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
