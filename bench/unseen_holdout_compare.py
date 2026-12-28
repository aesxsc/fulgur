#!/usr/bin/env python3
"""Evaluate Fulgur and archival/everyday peers on a 9-file supplementary archival manifest.

Reads a SHA-256-pinned manifest JSON, stages each file on tmpfs, runs every
compressor and decompressor in fresh CLI processes (--no-gpu-session for Fulgur),
and verifies every restored byte via SHA-256 outside the timed intervals.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exclusive import guarded


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def tool_version(cmd: list[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        lines = [ln.strip() for ln in (res.stdout or res.stderr).splitlines() if ln.strip()]
        return lines[0] if lines else "unknown"
    except Exception:
        return "unknown"


def run_codec(label: str, enc_cmd: list[str], dec_cmd: list[str],
              src: Path, archive: Path, restored: Path, expected_sha: str,
              stdout_redirect: bool = False, dec_stdout_only: bool = False) -> dict:
    if archive.exists():
        archive.unlink()
    if restored.exists():
        restored.unlink()
    t0 = time.perf_counter_ns()
    if stdout_redirect:
        with archive.open("wb") as f_arc:
            subprocess.run(enc_cmd, check=True, stdout=f_arc, stderr=subprocess.PIPE)
    else:
        subprocess.run(enc_cmd, check=True, capture_output=True)
    enc_s = (time.perf_counter_ns() - t0) / 1e9
    comp_bytes = archive.stat().st_size

    t1 = time.perf_counter_ns()
    if stdout_redirect or dec_stdout_only:
        with restored.open("wb") as f_out:
            subprocess.run(dec_cmd, check=True, stdout=f_out, stderr=subprocess.PIPE)
    else:
        subprocess.run(dec_cmd, check=True, capture_output=True)
    dec_s = (time.perf_counter_ns() - t1) / 1e9

    actual_sha = sha256_file(restored)
    if actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {label} on {src.name}: {actual_sha} != {expected_sha}")
    archive.unlink()
    restored.unlink()

    raw_bytes = src.stat().st_size
    return {
        "compressed_bytes": comp_bytes,
        "stored_pct": round(100.0 * comp_bytes / raw_bytes, 4),
        "encode_s": round(enc_s, 4),
        "decode_s": round(dec_s, 4),
        "encode_mb_s": round(raw_bytes / 1e6 / enc_s, 2),
        "decode_mb_s": round(raw_bytes / 1e6 / dec_s, 2),
        "verified": True,
    }


def benchmark(args, report: dict) -> None:
    manifest_raw = args.manifest.read_bytes()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    entries = json.loads(manifest_raw)

    cuda_exe = args.cuda.resolve()
    cpu_exe = args.cpu.resolve()
    bsc_exe = args.bsc.resolve() if args.bsc else None
    bzip3_exe = args.bzip3.resolve() if args.bzip3 else None
    xz_exe = shutil.which("xz")
    zstd_exe = shutil.which("zstd")
    sevenz_exe = shutil.which("7z")
    threads = os.cpu_count() or 1
    repo_root = Path(__file__).resolve().parent.parent

    subprocess.run([str(cuda_exe), "gpu", "stop"], capture_output=True)

    tools = {
        "fulgur_cuda": tool_version([str(cuda_exe), "--version"]),
        "fulgur_cuda_sha256": sha256_file(cuda_exe),
        "fulgur_cpu": tool_version([str(cpu_exe), "--version"]),
        "fulgur_cpu_sha256": sha256_file(cpu_exe),
        "bsc": tool_version([str(bsc_exe), "-h"]) if bsc_exe else None,
        "bzip3": tool_version([str(bzip3_exe), "-V"]) if bzip3_exe else None,
        "xz": tool_version([xz_exe, "--version"]) if xz_exe else None,
        "7z": tool_version([sevenz_exe, "i"]) if sevenz_exe else None,
        "zstd": tool_version([zstd_exe, "--version"]) if zstd_exe else None,
        "cpu_threads": threads,
    }

    results = []
    with tempfile.TemporaryDirectory(prefix="fg-holdout-", dir=str(args.scratch_root)) as td:
        tdir = Path(td)
        for item in entries:
            src_orig = (repo_root / item["path"]).resolve()
            staged = tdir / item["name"]
            shutil.copyfile(src_orig, staged)
            raw_bytes = staged.stat().st_size
            expected_sha = sha256_file(staged)
            if raw_bytes != item["bytes"] or expected_sha != item["sha256"]:
                raise RuntimeError(f"Frozen manifest mismatch for {item['name']}")
            print(f"\n=== {item['name']} ({item['category']}, {raw_bytes / 1e6:.2f} MB) ===", flush=True)

            specs = [
                (
                    "fulgur-extreme-cuda",
                    [str(cuda_exe), "--no-gpu-session", "--backend", "cuda", "-l", "extreme", "-f", "-q", "-o", "{arc}", "{src}"],
                    [str(cpu_exe), "-d", "-f", "-q", "-o", "{out}", "{arc}"],
                    ".fg", False, False,
                ),
                (
                    "fulgur-extreme-cuda-gpudec",
                    [str(cuda_exe), "--no-gpu-session", "--backend", "cuda", "-l", "extreme", "-f", "-q", "-o", "{arc}", "{src}"],
                    [str(cuda_exe), "--no-gpu-session", "-d", "--backend", "cuda", "-f", "-q", "-o", "{out}", "{arc}"],
                    ".fg", False, False,
                ),
                (
                    "fulgur-high-cuda",
                    [str(cuda_exe), "--no-gpu-session", "--backend", "cuda", "-l", "high", "-f", "-q", "-o", "{arc}", "{src}"],
                    [str(cpu_exe), "-d", "-f", "-q", "-o", "{out}", "{arc}"],
                    ".fg", False, False,
                ),
            ]
            if bsc_exe:
                specs.append((
                    "bsc-b128-e2-gpu",
                    [str(bsc_exe), "e", "{src}", "{arc}", "-b128", "-e2", "-G"],
                    [str(bsc_exe), "d", "{arc}", "{out}"],
                    ".bsc", False, False,
                ))
            if bzip3_exe:
                specs.append((
                    "bzip3-b64-mt",
                    [str(bzip3_exe), "-e", "-f", "-b", "64", "-j", str(threads), "{src}", "{arc}"],
                    [str(bzip3_exe), "-d", "-f", "-j", str(threads), "{arc}", "{out}"],
                    ".bz3", False, False,
                ))
            if xz_exe:
                specs.append((
                    "xz-6-mt",
                    [xz_exe, "-6", "-T0", "-k", "-f", "-c", "{src}"],
                    [xz_exe, "-d", "-T0", "-k", "-f", "-c", "{arc}"],
                    ".xz", True, False,
                ))
            if sevenz_exe:
                specs.append((
                    "7z-mx9-lzma2",
                    [sevenz_exe, "a", "-t7z", "-mx=9", "-m0=LZMA2", "-mmt=on", "-y", "{arc}", "{src}"],
                    [sevenz_exe, "e", "-so", "{arc}"],
                    ".7z", False, True,
                ))
            if zstd_exe:
                specs.extend([
                    (
                        "zstd-19-mt",
                        [zstd_exe, "-19", "-T0", "-q", "-f", "-o", "{arc}", "{src}"],
                        [zstd_exe, "-d", "-q", "-f", "-o", "{out}", "{arc}"],
                        ".zst", False, False,
                    ),
                    (
                        "zstd-3-mt",
                        [zstd_exe, "-3", "-T0", "-q", "-f", "-o", "{arc}", "{src}"],
                        [zstd_exe, "-d", "-q", "-f", "-o", "{out}", "{arc}"],
                        ".zst", False, False,
                    ),
                ])

            codecs = {}
            for cname, enc_tmpl, dec_tmpl, ext, redir, dec_so in specs:
                arc = tdir / f"work_{cname}{ext}"
                out = tdir / f"restored_{cname}.bin"
                rep_map = {"{src}": str(staged), "{arc}": str(arc), "{out}": str(out)}
                enc_cmd = [rep_map.get(tok, tok) for tok in enc_tmpl]
                dec_cmd = [rep_map.get(tok, tok) for tok in dec_tmpl]
                row = run_codec(cname, enc_cmd, dec_cmd, staged, arc, out, expected_sha,
                                stdout_redirect=redir, dec_stdout_only=dec_so)
                codecs[cname] = row
                print(
                    f"  {cname:<26} {row['compressed_bytes']:>12,} B ({row['stored_pct']:5.2f}%)  "
                    f"enc={row['encode_mb_s']:7.1f} MB/s ({row['encode_s']:5.2f}s)  "
                    f"dec={row['decode_mb_s']:7.1f} MB/s ({row['decode_s']:5.2f}s)",
                    flush=True,
                )
            staged.unlink()
            results.append({
                "file": item["name"],
                "category": item["category"],
                "raw_bytes": raw_bytes,
                "sha256": expected_sha,
                "codecs": codecs,
            })

    total_raw = sum(r["raw_bytes"] for r in results)
    codec_names = list(results[0]["codecs"].keys()) if results else []
    aggregate = {}
    for cname in codec_names:
        c_bytes = sum(r["codecs"][cname]["compressed_bytes"] for r in results)
        e_sec = sum(r["codecs"][cname]["encode_s"] for r in results)
        d_sec = sum(r["codecs"][cname]["decode_s"] for r in results)
        aggregate[cname] = {
            "compressed_bytes": c_bytes,
            "stored_pct": round(100.0 * c_bytes / total_raw, 4),
            "encode_s": round(e_sec, 4),
            "decode_s": round(d_sec, 4),
            "encode_mb_s": round(total_raw / 1e6 / e_sec, 2),
            "decode_mb_s": round(total_raw / 1e6 / d_sec, 2),
            "verified": True,
        }

    report.update({
        "corpus": "supplementary-archival-2026",
        "manifest_sha256": manifest_sha,
        "boundary": (
            f"Supplementary {len(results)}-file archival comparison ({total_raw / 1e9:.2f} GB) "
            "not used for Extreme filter tuning (files overlap with earlier everyday manifests); "
            "fresh CLI processes on /dev/shm tmpfs; --no-gpu-session for Fulgur; "
            "all CPU threads enabled for peers; "
            "every restored file SHA-256 verified outside timed intervals."
        ),
        "tools": tools,
        "total_raw_bytes": total_raw,
        "files": results,
        "aggregate": aggregate,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--bsc", type=Path, default=None)
    parser.add_argument("--bzip3", type=Path, default=None)
    parser.add_argument("--scratch-root", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--conditions", type=Path, default=None,
                        help="Optional path for exclusive.py host-conditions JSON")
    args = parser.parse_args()

    conditions = args.conditions or args.output.with_name(args.output.name + ".conditions.json")
    conditions.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    status = guarded(lambda: benchmark(args, report), conditions=conditions, label="unseen-holdout")
    if status:
        return status
    report["contaminated"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
