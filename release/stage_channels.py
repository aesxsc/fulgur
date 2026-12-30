#!/usr/bin/env python3
"""Stage all downstream package-manager manifests from a verified upload directory.

Generates ready-to-publish manifests in one command for:
  - Homebrew tap (homebrew/Formula/fulgur.rb + homebrew/fulgur.rb)
  - Arch Linux AUR (aur/fulgur-bin/PKGBUILD + .SRCINFO)
  - Nixpkgs by-name (nix/pkgs/by-name/fu/fulgur/package.nix with SRI sha256)
  - Windows Scoop (scoop/bucket/fulgur.json, when Windows ZIP is present)
  - Windows WinGet 1.10.0 portable (winget/manifests/f/Fulgur/Fulgur/<ver>/, when Windows ZIP is present)

Verifies every referenced release file against SHA256SUMS before staging.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256_bytes(path: Path) -> bytes:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.digest()


def parse_sha256sums(manifest: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = raw.split("  ", 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            raise ValueError(f"Malformed SHA256SUMS line: {raw!r}")
        entries[parts[1]] = parts[0]
    return entries


def verify_file(upload_dir: Path, sums: dict[str, str], filename: str) -> bytes:
    target = upload_dir / filename
    if not target.is_file() or target.is_symlink():
        raise FileNotFoundError(f"Missing release asset: {target}")
    digest = sha256_bytes(target)
    hex_digest = digest.hex()
    expected = sums.get(filename)
    if expected != hex_digest:
        raise ValueError(f"SHA256SUMS mismatch for {filename}: expected {expected}, got {hex_digest}")
    return digest


def stage_homebrew(out_dir: Path, version: str, repo: str, src_sha_hex: str) -> Path:
    template = (ROOT / "release/homebrew/fulgur.rb").read_text(encoding="utf-8")
    rendered = re.sub(
        r'url "https://github\.com/[^"]+/releases/download/v[^/]+/fulgur-[^"]+\.tar\.gz"',
        f'url "https://github.com/{repo}/releases/download/v{version}/fulgur-{version}.tar.gz"',
        template,
    )
    rendered = re.sub(
        r'homepage "https://github\.com/[^"]+"',
        f'homepage "https://github.com/{repo}"',
        rendered,
    )
    rendered, n = re.subn(
        r'sha256 "[^"]+"',
        f'sha256 "{src_sha_hex}"',
        rendered,
        count=1,
    )
    if n != 1 or src_sha_hex not in rendered:
        raise RuntimeError("Failed to stamp Homebrew formula SHA-256")
    hb_dir = out_dir / "homebrew"
    (hb_dir / "Formula").mkdir(parents=True, exist_ok=True)
    (hb_dir / "fulgur.rb").write_text(rendered, encoding="utf-8")
    (hb_dir / "Formula/fulgur.rb").write_text(rendered, encoding="utf-8")
    return hb_dir / "Formula/fulgur.rb"


def stage_nix(out_dir: Path, version: str, repo: str, src_sha_raw: bytes) -> Path:
    sri = "sha256-" + base64.b64encode(src_sha_raw).decode("ascii")
    template = (ROOT / "release/nix/package.nix").read_text(encoding="utf-8")
    rendered = re.sub(r'version = "[^"]+";', f'version = "{version}";', template, count=1)
    rendered = rendered.replace("https://github.com/aesxsc/fulgur", f"https://github.com/{repo}")
    rendered, n = re.subn(
        r'hash = "[^"]+";',
        f'hash = "{sri}";',
        rendered,
        count=1,
    )
    if n != 1 or sri not in rendered:
        raise RuntimeError("Failed to stamp Nixpkgs SRI hash")
    dst = out_dir / "nix/pkgs/by-name/fu/fulgur/package.nix"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(rendered, encoding="utf-8")
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release version, e.g. 0.1.0")
    parser.add_argument("--upload-dir", type=Path, required=True, help="Verified upload directory with SHA256SUMS")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory for staged channel manifests")
    parser.add_argument("--repo", default="aesxsc/fulgur", help="GitHub OWNER/REPO (default: aesxsc/fulgur)")
    parser.add_argument("--force", action="store_true", help="Replace an existing output directory")
    args = parser.parse_args()

    upload = args.upload_dir.resolve()
    sums = parse_sha256sums(upload / "SHA256SUMS")
    src_name = f"fulgur-{args.version}.tar.gz"
    linux_name = f"Fulgur-{args.version}-linux-x86_64.tar.gz"
    win_name = f"Fulgur-{args.version}-windows-x64.zip"

    src_raw = verify_file(upload, sums, src_name)
    verify_file(upload, sums, linux_name)

    if args.output_dir.exists():
        if not args.force:
            raise FileExistsError(f"Output directory already exists (use a fresh path or --force): {args.output_dir}")
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    hb = stage_homebrew(args.output_dir, args.version, args.repo, src_raw.hex())
    print(f"Staged Homebrew: {hb}")

    nix = stage_nix(args.output_dir, args.version, args.repo, src_raw)
    print(f"Staged Nixpkgs:  {nix}")

    subprocess.run(
        ["bash", str(ROOT / "release/arch/stage-aur.sh"), f"https://github.com/{args.repo}",
         str(upload), str(args.output_dir / "aur"), args.version],
        check=True,
    )

    if (upload / win_name).is_file():
        verify_file(upload, sums, win_name)
        win_zip = str(upload / win_name)
        win_url = f"https://github.com/{args.repo}/releases/download/v{args.version}/{win_name}"
        subprocess.run(
            [sys.executable, str(ROOT / "release/scoop.py"), win_zip, args.repo,
             str(args.output_dir / "scoop")],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "release/winget.py"), win_zip, win_url,
             str(args.output_dir / "winget")],
            check=True,
        )
    else:
        print("Skipped Scoop/WinGet (no Windows ZIP in upload directory)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
