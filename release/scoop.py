"""Prepare a local Scoop bucket entry from the universal Windows x64 runtime ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


RUNTIME = re.compile(r"Fulgur-([0-9]+\.[0-9]+\.[0-9]+(?:-(?:alpha|beta|rc)\.[0-9]+)?)-windows-x64\.zip")
REPOSITORY = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*")


def _lookup_sha256sums(sums_path: Path, name: str) -> str:
    matches = []
    for line in sums_path.read_text(encoding="ascii").splitlines():
        if len(line) > 66 and line[64:66] == "  " and line[66:] == name:
            digest = line[:64]
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                matches.append(digest)
    if len(matches) != 1:
        raise ValueError(f"expected one valid SHA256SUMS entry for {name}")
    return matches[0]


def manifest(archive, repository):
    match = RUNTIME.fullmatch(archive.name)
    if not match:
        raise ValueError("expected Fulgur-<version>-windows-x64.zip")
    if not REPOSITORY.fullmatch(repository):
        raise ValueError("expected the public GitHub owner/repository")
    version = match[1]
    homepage = f"https://github.com/{repository}"
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        expected = _lookup_sha256sums(archive.parent / "SHA256SUMS", archive.name)
        if expected != digest:
            raise ValueError("runtime ZIP does not match SHA256SUMS")
        with zipfile.ZipFile(file) as package:
            executable = f"{archive.stem}/bin/fulgur.exe"
            if package.namelist().count(executable) != 1:
                raise ValueError(f"expected one {executable} in the ZIP")
            with package.open(executable) as exe:
                if exe.read(2) != b"MZ":
                    raise ValueError("expected a Windows executable")
    return {
        "version": version,
        "description": "GPU-accelerated lossless file, directory, and stream compression",
        "homepage": homepage,
        "license": "BSD-3-Clause",
        "architecture": {
            "64bit": {
                "url": f"{homepage}/releases/download/v{version}/{archive.name}",
                "hash": digest,
                "extract_dir": archive.stem,
            }
        },
        "bin": "bin\\fulgur.exe",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="verified universal runtime ZIP with adjacent SHA256SUMS")
    parser.add_argument("repository", help="public GitHub owner/repository")
    parser.add_argument("output", type=Path, help="local bucket repository root")
    args = parser.parse_args()
    try:
        entry = manifest(args.archive, args.repository)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    target = args.output / "bucket" / "fulgur.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(entry, indent=4) + "\n", encoding="utf-8", newline="\n")
    print(target)


if __name__ == "__main__":
    main()
