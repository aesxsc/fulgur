#!/usr/bin/env python3
"""Generate a deterministic CycloneDX 1.5 JSON SBOM for Fulgur release artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path


XXHASH_REF = "pkg:github/Cyan4973/xxHash@0.8.4"
LIBARCHIVE_REF = "pkg:github/libarchive/libarchive@3.8.11"
LIBCUBWT_REF = "pkg:github/IlyaGrebnov/libbsc@6542faafd0c235975e77e219c77f8227f770fe91"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_deps(name: str, cuda_ref: str | None, libc_ref: str | None) -> list[str]:
    """Return exact component bom-refs contained in each release artifact."""
    if name.endswith("-linux-x86_64-static"):
        deps = [XXHASH_REF, LIBARCHIVE_REF]
        if libc_ref:
            deps.append(libc_ref)
        return deps
    if (
        name.endswith("-linux-x86_64")
        or name.endswith("-linux-x86_64.tar.gz")
        or name.endswith("-cuda-sdk.tar.gz")
        or name.endswith("-windows-x64-cuda.zip")
        or name.endswith("-windows-x64-cuda.exe")
        or name.endswith("-windows-x64-cuda-sdk.zip")
        or (name.startswith("fulgur_") and name.endswith(".deb"))
        or (name.startswith("fulgur-") and name.endswith(".rpm") and not name.startswith("fulgur-devel-"))
    ):
        deps = [XXHASH_REF, LIBARCHIVE_REF]
        if cuda_ref:
            deps.extend([LIBCUBWT_REF, cuda_ref])
        return deps
    if (
        name.endswith("-cpu-sdk.tar.gz")
        or name.endswith("-windows-x64-cpu.zip")
        or name.endswith("-windows-x64-cpu.exe")
        or name.endswith("-windows-x64-cpu-sdk.zip")
    ):
        return [XXHASH_REF, LIBARCHIVE_REF]
    if name.startswith("libfulgur-dev_") or name.startswith("fulgur-devel-"):
        return [XXHASH_REF]
    if name.startswith("fulgur-") and name.endswith(".tar.gz"):
        return [XXHASH_REF]
    if name.endswith("-linux-relink.tar.gz"):
        deps = [XXHASH_REF, LIBARCHIVE_REF]
        if libc_ref:
            deps.append(libc_ref)
        return deps
    return []


def build_sbom(version: str, assets_dir: Path | None, include_cuda: bool, libc_mode: str,
               cuda_version: str = "13.5", repo: str = "fulgur") -> dict:
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "1797120000"))
    timestamp = dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    cuda_ref = f"pkg:generic/nvidia-cuda-cudart@{cuda_version}" if include_cuda else None
    libc_ref = (
        "pkg:generic/musl@1.2" if libc_mode == "musl"
        else ("pkg:generic/glibc@2.41" if libc_mode == "glibc" else None)
    )

    components = [
        {
            "type": "library",
            "bom-ref": XXHASH_REF,
            "name": "xxHash",
            "version": "0.8.4",
            "licenses": [{"license": {"id": "BSD-2-Clause"}}],
            "purl": XXHASH_REF,
            "description": "Bundled XXH3-128 whole-stream integrity checksum (third_party/xxhash)",
        },
        {
            "type": "library",
            "bom-ref": LIBARCHIVE_REF,
            "name": "libarchive",
            "version": "3.8.11",
            "licenses": [{"license": {"id": "BSD-2-Clause"}}],
            "purl": LIBARCHIVE_REF,
            "description": "Pinned static PAX/tar archive adapter for CLI directory archives",
        },
    ]

    if include_cuda and cuda_ref:
        components.extend([
            {
                "type": "library",
                "bom-ref": LIBCUBWT_REF,
                "name": "libcubwt",
                "version": "6542faafd0c235975e77e219c77f8227f770fe91",
                "licenses": [{"license": {"id": "Apache-2.0"}}],
                "description": "GPU Burrows-Wheeler Transform (libcubwt from libbsc) for CUDA Extreme",
            },
            {
                "type": "library",
                "bom-ref": cuda_ref,
                "name": "NVIDIA CUDA Runtime (cudart_static)",
                "version": cuda_version,
                "licenses": [{"license": {"name": "NVIDIA CUDA EULA (redistributable)"}}],
                "description": "Statically linked CUDA runtime library in GPU-capable Linux binaries and CUDA SDK",
            },
        ])

    if libc_mode == "musl" and libc_ref:
        components.append({
            "type": "library",
            "bom-ref": libc_ref,
            "name": "musl",
            "version": "1.2",
            "licenses": [{"license": {"id": "MIT"}}],
            "description": "Statically linked C standard library in static Linux CPU binary",
        })
    elif libc_mode == "glibc" and libc_ref:
        components.append({
            "type": "library",
            "bom-ref": libc_ref,
            "name": "GNU C Library (glibc)",
            "version": "2.41",
            "licenses": [{"license": {"id": "LGPL-2.1-or-later"}}],
            "description": "Statically linked C library in fulgur-linux-x86_64-static only (relink kit supplied)",
        })

    app_ref = f"pkg:generic/{repo}@{version}"
    dependencies: list[dict] = []
    artifact_refs: list[str] = []

    if assets_dir and assets_dir.is_dir():
        for p in sorted(assets_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file() or p.name.endswith(".cdx.json") or p.name == "SHA256SUMS":
                continue
            ref = f"artifact:{p.name}"
            artifact_refs.append(ref)
            components.append({
                "type": "file",
                "bom-ref": ref,
                "name": p.name,
                "version": version,
                "hashes": [{"alg": "SHA-256", "content": sha256_file(p)}],
            })
            deps = artifact_deps(p.name, cuda_ref, libc_ref)
            dependencies.append({"ref": ref, "dependsOn": deps})

    dependencies.insert(0, {"ref": app_ref, "dependsOn": artifact_refs})

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": timestamp,
            "tools": [{"vendor": "Fulgur", "name": "release/sbom.py", "version": version}],
            "component": {
                "type": "application",
                "bom-ref": app_ref,
                "name": "fulgur",
                "version": version,
                "licenses": [{"license": {"id": "BSD-3-Clause"}}],
                "purl": app_ref,
            },
        },
        "components": components,
        "dependencies": dependencies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CycloneDX 1.5 SBOM for Fulgur.")
    parser.add_argument("--version", required=True, help="Release version string (e.g. 0.1.0)")
    parser.add_argument("--assets-dir", type=Path, default=None, help="Optional release assets directory")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--no-cuda", action="store_true", help="Omit CUDA/libcubwt components")
    parser.add_argument("--cuda-version", default="13.5", help="Exact CUDA Toolkit version linked in CUDA builds")
    parser.add_argument("--libc", choices=("none", "glibc", "musl"), default="none")
    args = parser.parse_args()

    sbom = build_sbom(args.version, args.assets_dir, not args.no_cuda, args.libc,
                      cuda_version=args.cuda_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sbom, indent=2, sort_keys=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
