#!/usr/bin/env python3
"""Generate a deterministic CycloneDX 1.5 JSON SBOM for Fulgur release artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sbom(version: str, assets_dir: Path | None, include_cuda: bool, libc_mode: str,
               repo: str = "fulgur") -> dict:
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "1797120000"))
    timestamp = dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    components = [
        {
            "type": "library",
            "bom-ref": "pkg:github/Cyan4973/xxHash@0.8.3",
            "name": "xxHash",
            "version": "0.8.3",
            "licenses": [{"license": {"id": "BSD-2-Clause"}}],
            "purl": "pkg:github/Cyan4973/xxHash@0.8.3",
            "description": "Bundled XXH3-128 whole-stream integrity checksum (third_party/xxhash)",
        },
        {
            "type": "library",
            "bom-ref": "pkg:github/libarchive/libarchive@3.8.11",
            "name": "libarchive",
            "version": "3.8.11",
            "licenses": [{"license": {"id": "BSD-2-Clause"}}],
            "purl": "pkg:github/libarchive/libarchive@3.8.11",
            "description": "Pinned static PAX/tar archive adapter for CLI directory archives",
        },
    ]

    if include_cuda:
        components.extend([
            {
                "type": "library",
                "bom-ref": "pkg:github/IlyaGrebnov/libbsc@6542faafd0c235975e77e219c77f8227f770fe91",
                "name": "libcubwt",
                "version": "6542faafd0c235975e77e219c77f8227f770fe91",
                "licenses": [{"license": {"id": "Apache-2.0"}}],
                "description": "GPU Burrows-Wheeler Transform (libcubwt from libbsc) for CUDA Extreme",
            },
            {
                "type": "library",
                "bom-ref": "pkg:generic/nvidia-cuda-cudart@13.x",
                "name": "NVIDIA CUDA Runtime (cudart_static)",
                "version": "13.x",
                "licenses": [{"license": {"name": "NVIDIA CUDA EULA (redistributable)"}}],
                "description": "Statically linked CUDA runtime library in CUDA release artifacts",
            },
        ])

    if libc_mode == "musl":
        components.append({
            "type": "library",
            "bom-ref": "pkg:generic/musl@1.2",
            "name": "musl",
            "version": "1.2",
            "licenses": [{"license": {"id": "MIT"}}],
            "description": "Statically linked C standard library in static Linux CPU binary",
        })
    elif libc_mode == "glibc":
        components.append({
            "type": "library",
            "bom-ref": "pkg:generic/glibc@2.41",
            "name": "GNU C Library (glibc)",
            "version": "2.41",
            "licenses": [{"license": {"id": "LGPL-2.1-or-later"}}],
            "description": "Statically linked C library in Linux glibc static binary (relink kit supplied)",
        })

    if assets_dir and assets_dir.is_dir():
        for p in sorted(assets_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file() or p.name.endswith(".cdx.json") or p.name == "SHA256SUMS":
                continue
            components.append({
                "type": "file",
                "bom-ref": f"artifact:{p.name}",
                "name": p.name,
                "version": version,
                "hashes": [{"alg": "SHA-256", "content": sha256_file(p)}],
            })

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": timestamp,
            "tools": [{"vendor": "Fulgur", "name": "release/sbom.py", "version": version}],
            "component": {
                "type": "application",
                "bom-ref": f"pkg:generic/{repo}@{version}",
                "name": "fulgur",
                "version": version,
                "licenses": [{"license": {"id": "BSD-3-Clause"}}],
                "purl": f"pkg:generic/{repo}@{version}",
            },
        },
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CycloneDX 1.5 SBOM for Fulgur.")
    parser.add_argument("--version", required=True, help="Release version string (e.g. 0.1.0)")
    parser.add_argument("--assets-dir", type=Path, default=None, help="Optional release assets directory")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--no-cuda", action="store_true", help="Omit CUDA/libcubwt components")
    parser.add_argument("--libc", choices=("none", "glibc", "musl"), default="none")
    args = parser.parse_args()

    sbom = build_sbom(args.version, args.assets_dir, not args.no_cuda, args.libc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sbom, indent=2, sort_keys=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
