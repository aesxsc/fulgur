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
MUSL_REF = "pkg:generic/musl@1.2.5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_deps(name: str, linux_cuda_ref: str | None,
                  windows_cuda_ref: str | None = None) -> list[str]:
    """Return exact component bom-refs contained in each release artifact."""
    if name == "fulgur-linux-x86_64-static":
        return [XXHASH_REF, LIBARCHIVE_REF, MUSL_REF]
    if (
        name.endswith("-linux-x86_64.tar.gz")
        or (name.startswith("fulgur_") and name.endswith(".deb"))
        or (name.startswith("fulgur-") and name.endswith(".rpm"))
    ):
        deps = [XXHASH_REF, LIBARCHIVE_REF]
        if linux_cuda_ref:
            deps.extend([LIBCUBWT_REF, linux_cuda_ref])
        return deps
    if name.endswith("-windows-x64.zip"):
        deps = [XXHASH_REF, LIBARCHIVE_REF]
        win_ref = windows_cuda_ref or linux_cuda_ref
        if win_ref:
            deps.extend([LIBCUBWT_REF, win_ref])
        return deps
    if name.endswith("-linux-x86_64-sdk.tar.gz"):
        deps = [XXHASH_REF]
        if linux_cuda_ref:
            deps.extend([LIBCUBWT_REF, linux_cuda_ref])
        return deps
    if name.endswith("-windows-x64-sdk.zip"):
        deps = [XXHASH_REF]
        win_ref = windows_cuda_ref or linux_cuda_ref
        if win_ref:
            deps.extend([LIBCUBWT_REF, win_ref])
        return deps
    if name.endswith("-cpu.tar.gz") or name.endswith("-cpu-sdk.tar.gz"):
        return [XXHASH_REF, LIBARCHIVE_REF] if name.endswith("-cpu.tar.gz") else [XXHASH_REF]
    if name.startswith("fulgur-") and name.endswith(".tar.gz"):
        return [XXHASH_REF]
    return []


def build_sbom(version: str, assets_dir: Path | None, include_cuda: bool,
               cuda_version: str = "13.5", windows_cuda_version: str = "13.5",
               repo: str = "fulgur") -> dict:
    epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "1797120000"))
    timestamp = dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    linux_cuda_ref = f"pkg:generic/nvidia-cuda-cudart@{cuda_version}" if include_cuda else None
    win_cuda_ref = f"pkg:generic/nvidia-cuda-cudart@{windows_cuda_version}" if include_cuda else None

    artifact_components: list[dict] = []
    dependencies: list[dict] = []
    artifact_refs: list[str] = []
    used_refs: set[str] = set()

    if assets_dir and assets_dir.is_dir():
        for p in sorted(assets_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file() or p.name.endswith(".cdx.json") or p.name == "SHA256SUMS":
                continue
            ref = f"artifact:{p.name}"
            artifact_refs.append(ref)
            artifact_components.append({
                "type": "file",
                "bom-ref": ref,
                "name": p.name,
                "version": version,
                "hashes": [{"alg": "SHA-256", "content": sha256_file(p)}],
            })
            deps = artifact_deps(p.name, linux_cuda_ref, win_cuda_ref)
            used_refs.update(deps)
            dependencies.append({"ref": ref, "dependsOn": deps})
    else:
        used_refs.update([XXHASH_REF, LIBARCHIVE_REF])
        if linux_cuda_ref:
            used_refs.update([LIBCUBWT_REF, linux_cuda_ref])

    components: list[dict] = []
    if XXHASH_REF in used_refs:
        components.append({
            "type": "library",
            "bom-ref": XXHASH_REF,
            "name": "xxHash",
            "version": "0.8.4",
            "licenses": [{"license": {"id": "BSD-2-Clause"}}],
            "purl": XXHASH_REF,
            "description": "Bundled XXH3-128 whole-stream integrity checksum (third_party/xxhash)",
        })
    if LIBARCHIVE_REF in used_refs:
        components.append({
            "type": "library",
            "bom-ref": LIBARCHIVE_REF,
            "name": "libarchive",
            "version": "3.8.11",
            "licenses": [{"license": {"id": "BSD-2-Clause"}}],
            "purl": LIBARCHIVE_REF,
            "description": "Pinned static PAX/tar archive adapter for CLI directory archives",
        })
    if MUSL_REF in used_refs:
        components.append({
            "type": "library",
            "bom-ref": MUSL_REF,
            "name": "musl",
            "version": "1.2.5",
            "licenses": [{"license": {"id": "MIT"}}],
            "description": "Static C library linked in the zero-dependency Linux fallback binary",
        })
    if LIBCUBWT_REF in used_refs:
        components.append({
            "type": "library",
            "bom-ref": LIBCUBWT_REF,
            "name": "libcubwt",
            "version": "6542faafd0c235975e77e219c77f8227f770fe91",
            "licenses": [{"license": {"id": "Apache-2.0"}}],
            "description": "GPU Burrows-Wheeler Transform (libcubwt from libbsc) for CUDA Extreme",
        })
    if linux_cuda_ref and linux_cuda_ref in used_refs:
        components.append({
            "type": "library",
            "bom-ref": linux_cuda_ref,
            "name": "NVIDIA CUDA Runtime",
            "version": cuda_version,
            "licenses": [{"license": {"name": "NVIDIA CUDA EULA (redistributable)"}}],
            "description": "Redistributable NVIDIA CUDA runtime in GPU-capable binaries and SDK",
        })
    if win_cuda_ref and win_cuda_ref != linux_cuda_ref and win_cuda_ref in used_refs:
        components.append({
            "type": "library",
            "bom-ref": win_cuda_ref,
            "name": "NVIDIA CUDA Runtime (Windows)",
            "version": windows_cuda_version,
            "licenses": [{"license": {"name": "NVIDIA CUDA EULA (redistributable)"}}],
            "description": "Redistributable NVIDIA CUDA runtime in Windows GPU-capable binaries and SDK",
        })

    components.extend(artifact_components)
    app_ref = f"pkg:generic/{repo}@{version}"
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
    parser.add_argument("--cuda-version", default="13.5", help="Exact CUDA Toolkit version linked in Linux CUDA builds")
    parser.add_argument("--windows-cuda-version", default="13.5", help="Exact CUDA Toolkit version linked in Windows CUDA builds")
    args = parser.parse_args()

    sbom = build_sbom(
        args.version,
        args.assets_dir,
        not args.no_cuda,
        cuda_version=args.cuda_version,
        windows_cuda_version=args.windows_cuda_version,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(sbom, indent=2, sort_keys=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
