#!/usr/bin/env python3
"""Reproducible Silesia corpus benchmark comparing Fulgur against archival & everyday peers.

Unzips or stages the 12 canonical Silesia corpus files (211,938,580 bytes) on
tmpfs (--scratch-root, default /dev/shm), runs each compressor and decompressor
as fresh CLI processes, and SHA-256 verifies every restored byte outside timers.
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
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exclusive import guarded

SILESIA_FILES = [
    "dickens", "mozilla", "mr", "nci", "ooffice", "osdb",
    "reymont", "samba", "sao", "webster", "x-ray", "xml",
]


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


def stage_silesia(source_dir: Path, target_dir: Path) -> list[Path]:
    staged: list[Path] = []
    for name in SILESIA_FILES:
        raw = source_dir / name
        zpath = source_dir / f"{name}.zip"
        dst = target_dir / name
        if raw.is_file():
            shutil.copyfile(raw, dst)
        elif zpath.is_file():
            with zipfile.ZipFile(zpath, "r") as zf:
                members = [m for m in zf.namelist() if not m.endswith("/")]
                if len(members) != 1:
                    raise RuntimeError(f"Expected 1 member in {zpath}, got {members}")
                with zf.open(members[0], "r") as fin, dst.open("wb") as fout:
                    shutil.copyfileobj(fin, fout, length=4 << 20)
        else:
            raise FileNotFoundError(f"Missing Silesia file {name} (.zip or raw) in {source_dir}")
        staged.append(dst)
    return staged


def run_codec(label: str, enc_cmd: list[str], dec_cmd: list[str],
              src: Path, archive: Path, restored: Path, expected_sha: str,
              repeats: int = 1, stdout_redirect: bool = False,
              dec_stdout_only: bool = False) -> dict:
    enc_trials: list[float] = []
    dec_trials: list[float] = []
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

    def sanitize(cmd: list[str]) -> list[str]:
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
        "encode_cmd": sanitize(enc_cmd),
        "decode_cmd": sanitize(dec_cmd),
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
    lz4_exe = shutil.which("lz4")
    threads = os.cpu_count() or 1

    # Ensure clean cold isolation before starting.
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
        "lz4": tool_version([lz4_exe, "--version"]) if lz4_exe else None,
        "cpu_threads": threads,
    }

    results = []
    with tempfile.TemporaryDirectory(prefix="fg-silesia-", dir=str(args.scratch_root)) as td:
        tdir = Path(td)
        raw_dir = tdir / "raw"
        raw_dir.mkdir()
        staged_files = stage_silesia(args.silesia_dir.resolve(), raw_dir)

        for staged in staged_files:
            raw_bytes = staged.stat().st_size
            expected_sha = sha256_file(staged)
            print(f"\n=== {staged.name} ({raw_bytes / 1e6:.2f} MB) ===", flush=True)
            codecs: dict[str, dict] = {}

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
            if bzip3_exe:
                specs.append((
                    "bzip3-b64-mt",
                    [str(bzip3_exe), "-e", "-f", "-b", "64", "-j", str(threads), "{src}", "{arc}"],
                    [str(bzip3_exe), "-d", "-f", "-j", str(threads), "{arc}", "{out}"],
                    ".bz3", False, False,
                ))
            if bsc_exe:
                specs.extend([
                    (
                        "bsc-b64-e2-gpu",
                        [str(bsc_exe), "e", "{src}", "{arc}", "-b64", "-e2", "-G"],
                        [str(bsc_exe), "d", "{arc}", "{out}"],
                        ".bsc", False, False,
                    ),
                    (
                        "bsc-b64-e2-cpu",
                        [str(bsc_exe), "e", "{src}", "{arc}", "-b64", "-e2"],
                        [str(bsc_exe), "d", "{arc}", "{out}"],
                        ".bsc", False, False,
                    ),
                ])
            if xz_exe:
                specs.extend([
                    (
                        "xz-9e-mt",
                        [xz_exe, "-9e", "-T0", "-k", "-f", "-c", "{src}"],
                        [xz_exe, "-d", "-T0", "-k", "-f", "-c", "{arc}"],
                        ".xz", True, False,
                    ),
                    (
                        "xz-6-mt",
                        [xz_exe, "-6", "-T0", "-k", "-f", "-c", "{src}"],
                        [xz_exe, "-d", "-T0", "-k", "-f", "-c", "{arc}"],
                        ".xz", True, False,
                    ),
                ])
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
                        "zstd-22-mt",
                        [zstd_exe, "--ultra", "-22", "-T0", "-q", "-f", "-o", "{arc}", "{src}"],
                        [zstd_exe, "-d", "-q", "-f", "-o", "{out}", "{arc}"],
                        ".zst", False, False,
                    ),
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
            if lz4_exe:
                specs.append((
                    "lz4-1",
                    [lz4_exe, "-1", "-q", "-f", "{src}", "{arc}"],
                    [lz4_exe, "-d", "-q", "-f", "{arc}", "{out}"],
                    ".lz4", False, False,
                ))

            for cname, enc_tmpl, dec_tmpl, ext, redir, dec_so in specs:
                arc = tdir / f"work_{cname}{ext}"
                out = tdir / f"restored_{cname}.bin"
                rep_map = {"{src}": str(staged), "{arc}": str(arc), "{out}": str(out)}
                enc_cmd = [rep_map.get(tok, tok) for tok in enc_tmpl]
                dec_cmd = [rep_map.get(tok, tok) for tok in dec_tmpl]
                row = run_codec(cname, enc_cmd, dec_cmd, staged, arc, out, expected_sha,
                                repeats=args.repeats if cname in {"fulgur-high-cuda", "zstd-3-mt", "lz4-1"} else 1,
                                stdout_redirect=redir, dec_stdout_only=dec_so)
                codecs[cname] = row
                print(
                    f"  {cname:<26} {row['compressed_bytes']:>11,} B ({row['stored_pct']:5.2f}%)  "
                    f"enc={row['encode_mb_s']:7.1f} MB/s ({row['encode_s']:5.2f}s)  "
                    f"dec={row['decode_mb_s']:7.1f} MB/s ({row['decode_s']:5.2f}s)",
                    flush=True,
                )

            results.append({
                "file": staged.name,
                "raw_bytes": raw_bytes,
                "sha256": expected_sha,
                "codecs": codecs,
            })

        # Optional warm-session Fulgur Extreme & High totals (off by default because
        # the detached GPU worker runs outside exclusive.py's child process tree).
        warm_modes = {}
        if args.include_warm:
            subprocess.run([str(cuda_exe), "gpu", "warm"], check=True, capture_output=True)
            try:
                for wlabel, preset, dec_cuda in [
                    ("fulgur-extreme-warm", "extreme", False),
                    ("fulgur-extreme-warm-gpudec", "extreme", True),
                    ("fulgur-high-warm", "high", False),
                ]:
                    per_file = {}
                    tot_c = 0
                    tot_e = 0.0
                    tot_d = 0.0
                    for staged in staged_files:
                        arc = tdir / f"warm_{wlabel}.fg"
                        out = tdir / f"warm_{wlabel}.bin"
                        exp = next(r["sha256"] for r in results if r["file"] == staged.name)
                        enc_cmd = [str(cuda_exe), "--backend", "cuda", "-l", preset, "-f", "-q", "-o", str(arc), str(staged)]
                        dec_cmd = ([str(cuda_exe), "-d", "--backend", "cuda", "-f", "-q", "-o", str(out), str(arc)]
                                   if dec_cuda else [str(cpu_exe), "-d", "-f", "-q", "-o", str(out), str(arc)])
                        row = run_codec(wlabel, enc_cmd, dec_cmd, staged, arc, out, exp, repeats=1)
                        per_file[staged.name] = row
                        tot_c += row["compressed_bytes"]
                        tot_e += row["encode_s"]
                        tot_d += row["decode_s"]
                    total_raw = sum(r["raw_bytes"] for r in results)
                    warm_modes[wlabel] = {
                        "compressed_bytes": tot_c,
                        "stored_pct": round(100.0 * tot_c / total_raw, 4),
                        "encode_s": round(tot_e, 4),
                        "decode_s": round(tot_d, 4),
                        "encode_mb_s": round(total_raw / 1e6 / tot_e, 2),
                        "decode_mb_s": round(total_raw / 1e6 / tot_d, 2),
                        "verified": True,
                        "files": per_file,
                    }
                    print(
                        f"\n[warm] {wlabel:<26} {tot_c:>11,} B ({100.0*tot_c/total_raw:5.2f}%)  "
                        f"enc={total_raw/1e6/tot_e:7.1f} MB/s ({tot_e:5.2f}s)  "
                        f"dec={total_raw/1e6/tot_d:7.1f} MB/s ({tot_d:5.2f}s)",
                        flush=True,
                    )
            finally:
                subprocess.run([str(cuda_exe), "gpu", "stop"], capture_output=True)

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
        "corpus": "silesia",
        "boundary": (
            "Fresh CLI processes per file on /dev/shm tmpfs (12 Silesia files, 211,938,580 B); "
            "cold --no-gpu-session for Fulgur rows (including both portable CPU restore and CUDA GPU restore for Extreme); "
            "all CPU threads enabled for peers (bzip3 -j all, bsc OpenMP, xz -T0, 7z -mmt=on, zstd -T0); "
            "every restored file SHA-256 verified outside timed intervals."
        ),
        "tools": tools,
        "total_raw_bytes": total_raw,
        "files": results,
        "aggregate": aggregate,
    })
    if warm_modes:
        report["warm_session"] = warm_modes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--silesia-dir", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--bsc", type=Path, default=None)
    parser.add_argument("--bzip3", type=Path, default=None)
    parser.add_argument("--scratch-root", type=Path, default=Path("/dev/shm"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--include-warm", action="store_true",
                        help="Also measure warm-session Fulgur totals")
    parser.add_argument("--conditions", type=Path, default=None,
                        help="Optional path for exclusive.py host-conditions JSON")
    args = parser.parse_args()

    conditions = args.conditions or args.output.with_name(args.output.name + ".conditions.json")
    conditions.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    status = guarded(lambda: benchmark(args, report), conditions=conditions, label="silesia-compare")
    if status:
        return status
    report["contaminated"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
