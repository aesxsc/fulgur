#!/usr/bin/env python3
"""Combine verified Linux and Windows release staging directories into one
unified upload directory with a regenerated CycloneDX 1.5 SBOM and a single
aggregate SHA256SUMS manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat

import sbom as sbom_mod


DIGEST_LINE = re.compile(r"^([0-9a-f]{64})  ([^\s/]+)$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_source_dir(directory: Path, label: str) -> dict[str, Path]:
    manifest = directory / "SHA256SUMS"
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError(f"{label}: missing SHA256SUMS in {directory}")
    files: dict[str, Path] = {}
    for lineno, line in enumerate(manifest.read_text(encoding="ascii").splitlines(), 1):
        m = DIGEST_LINE.fullmatch(line)
        if not m:
            raise ValueError(f"{label}: malformed SHA256SUMS line {lineno}: {line!r}")
        digest, name = m.group(1), m.group(2)
        if name == "SHA256SUMS" or name.endswith((".sha256", ".asc", ".sig")):
            raise ValueError(f"{label}: unexpected manifest entry {name}")
        target = directory / name
        if not target.is_file() or target.is_symlink():
            raise ValueError(f"{label}: missing or symlinked file {name}")
        actual = sha256_file(target)
        if actual != digest:
            raise ValueError(f"{label}: SHA-256 mismatch for {name} ({actual} != {digest})")
        files[name] = target
    return files


def merge(version: str, linux_dir: Path, windows_dir: Path, output_dir: Path,
          cuda_version: str = "13.5", windows_cuda_version: str = "13.5") -> Path:
    linux_files = verify_source_dir(linux_dir, "linux")
    win_files = verify_source_dir(windows_dir, "windows")

    expected_win = {
        f"Fulgur-{version}-windows-x64.zip",
        f"Fulgur-{version}-windows-x64-sdk.zip",
    }
    if set(win_files) != expected_win:
        raise ValueError(f"windows directory must contain exactly {sorted(expected_win)}, got {sorted(win_files)}")

    sbom_name = f"Fulgur-{version}-sbom.cdx.json"
    combined: dict[str, Path] = {}
    for name, path in linux_files.items():
        if name == sbom_name:
            continue
        combined[name] = path
    for name, path in win_files.items():
        if name in combined:
            raise ValueError(f"duplicate release artifact: {name}")
        combined[name] = path

    if output_dir.exists():
        raise ValueError(f"output directory must not already exist: {output_dir}")
    output_dir.mkdir(parents=True)

    for name, src in sorted(combined.items()):
        dst = output_dir / name
        shutil.copy2(src, dst)
        if name == "install.sh" or name == "fulgur-linux-x86_64-static":
            dst.chmod(0o755)
        else:
            mode = stat.S_IMODE(dst.stat().st_mode)
            dst.chmod(0o755 if (mode & 0o111) else 0o644)

    sbom_doc = sbom_mod.build_sbom(
        version,
        output_dir,
        include_cuda=True,
        cuda_version=cuda_version,
        windows_cuda_version=windows_cuda_version,
    )
    sbom_path = output_dir / sbom_name
    sbom_path.write_text(json.dumps(sbom_doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    entries = sorted(p.name for p in output_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256_file(output_dir / name)}  {name}" for name in entries]
    manifest_path = output_dir / "SHA256SUMS"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release version (e.g. 0.1.0)")
    parser.add_argument("--linux", type=Path, required=True, help="Verified Linux upload/ directory")
    parser.add_argument("--windows", type=Path, required=True, help="Verified Windows packages/ directory")
    parser.add_argument("--output", type=Path, required=True, help="New combined upload/ directory")
    parser.add_argument("--cuda-version", default="13.5", help="Linux CUDA version recorded in SBOM")
    parser.add_argument("--windows-cuda-version", default="13.5", help="Windows CUDA version recorded in SBOM")
    args = parser.parse_args()
    manifest = merge(
        args.version,
        args.linux,
        args.windows,
        args.output,
        args.cuda_version,
        args.windows_cuda_version,
    )
    print(f"Combined release manifest written: {manifest}")


if __name__ == "__main__":
    main()
