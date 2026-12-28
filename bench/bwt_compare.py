#!/usr/bin/env python3
"""Compare Fulgur Extreme/High against BWT and archival compressors (bsc, bzip3, xz, zstd).

Every compressed output is restored on the CPU and checked byte-for-byte via
SHA-256 against the source file outside the timed intervals. Files are staged
on tmpfs (--scratch-root, default /dev/shm) to isolate codec performance from
physical disk I/O.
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
        out = (res.stdout or res.stderr).strip().splitlines()
        return out[0] if out else "unknown"
    except Exception:
        return "unknown"


def run_codec(label: str, enc_cmd: list[str], dec_cmd: list[str],
              src: Path, archive: Path, restored: Path, expected_sha: str,
              repeats: int = 1, stdout_redirect: bool = False,
              dec_stdout_only: bool = False) -> dict:
    enc_trials = []
    dec_trials = []
    comp_bytes = 0
    for _ in range(repeats):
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
        enc_trials.append(enc_s)
        dec_trials.append(dec_s)
        archive.unlink()
        restored.unlink()

    raw_bytes = src.stat().st_size
    med_enc = statistics.median(enc_trials)
    med_dec = statistics.median(dec_trials)
    def sanitize_cmd(cmd: list[str]) -> list[str]:
        out = []
        for tok in cmd:
            if tok == str(src):
                out.append("<input>")
            elif tok == str(archive):
                out.append("<archive>")
            elif tok == str(restored):
                out.append("<restored>")
            elif "/" in tok:
                out.append(Path(tok).name)
            else:
                out.append(tok)
        return out

    return {
        "compressed_bytes": comp_bytes,
        "stored_pct": round(100.0 * comp_bytes / raw_bytes, 4),
        "encode_s": round(med_enc, 4),
        "decode_s": round(med_dec, 4),
        "encode_mb_s": round(raw_bytes / 1e6 / med_enc, 2),
        "decode_mb_s": round(raw_bytes / 1e6 / med_dec, 2),
        "encode_trials_s": [round(x, 4) for x in enc_trials],
        "decode_trials_s": [round(x, 4) for x in dec_trials],
        "encode_cmd": sanitize_cmd(enc_cmd),
        "decode_cmd": sanitize_cmd(dec_cmd),
        "verified": True,
    }


def benchmark(args, report: dict) -> None:
    cuda_exe = args.cuda.resolve()
    cpu_exe = args.cpu.resolve()
    bsc_exe = args.bsc.resolve() if args.bsc else None
    bzip3_exe = args.bzip3.resolve() if args.bzip3 else None
    xz_exe = shutil.which("xz")
    zstd_exe = shutil.which("zstd")
    sevenz_exe = shutil.which("7z")
    threads = os.cpu_count() or 1

    # Ensure no warm GPU worker skews isolated single-file runs.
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
    with tempfile.TemporaryDirectory(prefix="fg-bwt-", dir=str(args.scratch_root)) as td:
        tdir = Path(td)
        for src_orig in args.files:
            src_orig = src_orig.resolve()
            staged = tdir / src_orig.name
            shutil.copyfile(src_orig, staged)
            raw_bytes = staged.stat().st_size
            expected_sha = sha256_file(staged)
            print(f"\n=== {staged.name} ({raw_bytes / 1e6:.1f} MB) ===", flush=True)

            codecs: dict[str, dict] = {}
            specs = [
                (
                    "fulgur-extreme-cuda",
                    [str(cuda_exe), "--no-gpu-session", "--backend", "cuda", "-l", "extreme", "-f", "-q", "-o", "{arc}", "{src}"],
                    [str(cpu_exe), "-d", "-f", "-q", "-o", "{out}", "{arc}"],
                    ".fg",
                ),
                (
                    "fulgur-extreme-cuda-gpudec",
                    [str(cuda_exe), "--no-gpu-session", "--backend", "cuda", "-l", "extreme", "-f", "-q", "-o", "{arc}", "{src}"],
                    [str(cuda_exe), "--no-gpu-session", "-d", "--backend", "cuda", "-f", "-q", "-o", "{out}", "{arc}"],
                    ".fg",
                ),
                (
                    "fulgur-high-cuda",
                    [str(cuda_exe), "--no-gpu-session", "--backend", "cuda", "-l", "high", "-f", "-q", "-o", "{arc}", "{src}"],
                    [str(cpu_exe), "-d", "-f", "-q", "-o", "{out}", "{arc}"],
                    ".fg",
                ),
            ]
            if bsc_exe:
                specs.extend([
                    (
                        "bsc-default-cpu",
                        [str(bsc_exe), "e", "{src}", "{arc}"],
                        [str(bsc_exe), "d", "{arc}", "{out}"],
                        ".bsc",
                    ),
                    (
                        "bsc-b128-e2-cpu",
                        [str(bsc_exe), "e", "{src}", "{arc}", "-b128", "-e2"],
                        [str(bsc_exe), "d", "{arc}", "{out}"],
                        ".bsc",
                    ),
                    (
                        "bsc-b128-e2-gpu",
                        [str(bsc_exe), "e", "{src}", "{arc}", "-b128", "-e2", "-G"],
                        [str(bsc_exe), "d", "{arc}", "{out}"],
                        ".bsc",
                    ),
                ])
            if bzip3_exe:
                specs.extend([
                    (
                        "bzip3-default-mt",
                        [str(bzip3_exe), "-e", "-f", "-j", str(threads), "{src}", "{arc}"],
                        [str(bzip3_exe), "-d", "-f", "-j", str(threads), "{arc}", "{out}"],
                        ".bz3",
                    ),
                    (
                        "bzip3-b64-mt",
                        [str(bzip3_exe), "-e", "-f", "-b", "64", "-j", str(threads), "{src}", "{arc}"],
                        [str(bzip3_exe), "-d", "-f", "-j", str(threads), "{arc}", "{out}"],
                        ".bz3",
                    ),
                    (
                        "bzip3-b256-mt",
                        [str(bzip3_exe), "-e", "-f", "-b", "256", "-j", str(threads), "{src}", "{arc}"],
                        [str(bzip3_exe), "-d", "-f", "-j", str(threads), "{arc}", "{out}"],
                        ".bz3",
                    ),
                ])
            if xz_exe:
                specs.append((
                    "xz-6-mt",
                    [xz_exe, "-6", "-T0", "-k", "-f", "-c", "{src}"],
                    [xz_exe, "-d", "-T0", "-k", "-f", "-c", "{arc}"],
                    ".xz",
                ))
                if args.archival_peers:
                    specs.append((
                        "xz-9e-mt",
                        [xz_exe, "-9e", "-T0", "-k", "-f", "-c", "{src}"],
                        [xz_exe, "-d", "-T0", "-k", "-f", "-c", "{arc}"],
                        ".xz",
                    ))
            if sevenz_exe and args.archival_peers:
                specs.append((
                    "7z-mx9-lzma2",
                    [sevenz_exe, "a", "-t7z", "-mx=9", "-m0=LZMA2", "-mmt=on", "-y", "{arc}", "{src}"],
                    [sevenz_exe, "e", "-so", "{arc}"],
                    ".7z",
                ))
            if zstd_exe:
                specs.append((
                    "zstd-19-mt",
                    [zstd_exe, "-19", "-T0", "-q", "-f", "-o", "{arc}", "{src}"],
                    [zstd_exe, "-d", "-q", "-f", "-o", "{out}", "{arc}"],
                    ".zst",
                ))
                if args.archival_peers:
                    specs.append((
                        "zstd-22-mt",
                        [zstd_exe, "--ultra", "-22", "-T0", "-q", "-f", "-o", "{arc}", "{src}"],
                        [zstd_exe, "-d", "-q", "-f", "-o", "{out}", "{arc}"],
                        ".zst",
                    ))

            for cname, enc_tmpl, dec_tmpl, ext in specs:
                arc = tdir / f"work_{cname}{ext}"
                out = tdir / f"restored_{cname}.bin"
                rep_map = {"{src}": str(staged), "{arc}": str(arc), "{out}": str(out)}
                enc_cmd = [rep_map.get(tok, tok) for tok in enc_tmpl]
                dec_cmd = [rep_map.get(tok, tok) for tok in dec_tmpl]

                reps = args.repeats if cname == "fulgur-high-cuda" else 1
                row = run_codec(cname, enc_cmd, dec_cmd, staged, arc, out, expected_sha,
                                repeats=reps,
                                stdout_redirect=(cname in {"xz-6-mt", "xz-9e-mt"}),
                                dec_stdout_only=(cname == "7z-mx9-lzma2"))
                codecs[cname] = row
                print(
                    f"  {cname:<20} {row['compressed_bytes']:>13,} B ({row['stored_pct']:6.2f}%)  "
                    f"enc={row['encode_mb_s']:7.1f} MB/s ({row['encode_s']:6.2f}s)  "
                    f"dec={row['decode_mb_s']:7.1f} MB/s ({row['decode_s']:6.2f}s)",
                    flush=True,
                )

            staged.unlink()
            results.append({
                "file": src_orig.name,
                "raw_bytes": raw_bytes,
                "sha256": expected_sha,
                "codecs": codecs,
            })

    # Byte-weighted aggregates across all files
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
        "boundary": (
            "Fresh CLI processes on /dev/shm tmpfs; --no-gpu-session for Fulgur "
            "(measuring both portable CPU restore and CUDA GPU restore for Extreme); "
            "all CPU cores enabled for bsc (OpenMP), bzip3 (-j all), xz (-T0), 7z (-mmt=on), zstd (-T0); "
            "every restored file SHA-256 verified byte-for-byte outside timed intervals."
        ),
        "tools": tools,
        "total_raw_bytes": total_raw,
        "files": results,
        "aggregate": aggregate,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--bsc", type=Path, default=None)
    parser.add_argument("--bzip3", type=Path, default=None)
    parser.add_argument("--scratch-root", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--archival-peers", action="store_true",
                        help="Also benchmark xz -9e, 7z -mx=9 LZMA2, and zstd --ultra -22")
    parser.add_argument("--conditions", type=Path, default=None,
                        help="Optional path for exclusive.py host-conditions JSON")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()

    conditions = args.conditions or args.output.with_name(args.output.name + ".conditions.json")
    conditions.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    status = guarded(lambda: benchmark(args, report), conditions=conditions, label="bwt-compare")
    if status:
        return status
    report["contaminated"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
