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
    args = parser.parse_args()
    root = Path.cwd()
    manifest = root / "bench/dev-manifest.json"
    rows = json.loads(manifest.read_bytes())
    sources = [root / "data/dev" / row["name"] for row in rows]
    for path, row in zip(sources, rows):
        if sha256(path) != row["sha256"]:
            raise RuntimeError(f"Corpus hash mismatch: {path.name}")
    binaries = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    report = dict(manifest_sha256=sha256(manifest), repetitions_of_corpus=4,
                  flags=["-q", "-l", "high"],
                  binaries={name: sha256(path) for name, path in binaries.items()}, trials=[])
    with tempfile.TemporaryDirectory(dir=root / "data") as directory:
        directory = Path(directory)
        input_path, packed, restored = [directory / name for name in ("input", "packed", "restored")]
        with input_path.open("wb") as output:
            for _ in range(4):
                for path in sources:
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, output, 1 << 20)
        report["input_bytes"] = input_path.stat().st_size
        report["input_sha256"] = sha256(input_path)
        archive_hash = None
        for repeat in range(3):
            order = list(binaries.items())
            for name, binary in order if repeat % 2 == 0 else reversed(order):
                encode, _ = run([binary, *report["flags"], "-o", packed, input_path])
                decode, _ = run([binary, "-q", "-d", "-o", restored, packed])
                if not same_bytes(input_path, restored):
                    raise RuntimeError(f"Decompression mismatch: {name}")
                digest = sha256(packed)
                if archive_hash is not None and archive_hash != digest:
                    raise RuntimeError(f"Compressed bytes differ: {name}")
                archive_hash = digest
                report["trials"].append(dict(codec=name, repeat=repeat, archive_bytes=packed.stat().st_size,
                                             encode_s=encode, decode_s=decode))
                packed.unlink()
                restored.unlink()
        report["archive_sha256"] = archive_hash
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
