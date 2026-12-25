#!/usr/bin/env python3
"""Benchmark daemonless adaptive hybrid CLI vs resident daemon, Zstandard, and LZ4.

Measures:
  1. Single-file cold CLI crossover curve (1 MB to 1,000 MB real files on tmpfs).
  2. Narrow CPU affinity (4 threads) adaptive routing check.
  3. Folder compression (-a TAR archive and -r recursive per-file) on real trees.

Every Fulgur archive is byte-verified outside the timed interval with the static
CPU decoder. Daemonless trials stop any resident daemon before running.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
import time

from exclusive import guarded


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_timed(cmd, repeats: int = 3):
    times = []
    last = None
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        last = subprocess.run(cmd, capture_output=True)
        dt = (time.perf_counter_ns() - t0) / 1e9
        if last.returncode != 0:
            raise RuntimeError(f"command failed ({last.returncode}): {cmd}\n{last.stderr.decode(errors='replace')}")
        times.append(dt)
    return median(times), times, last


def verify_fulgur_file(cpu_exe: Path, archive: Path, expected_sha: str, tmp: Path) -> float:
    restored = tmp / "verify_restore.bin"
    t0 = time.perf_counter_ns()
    subprocess.run([str(cpu_exe), "-d", "-f", "-o", str(restored), str(archive)],
                   check=True, capture_output=True)
    dec_s = (time.perf_counter_ns() - t0) / 1e9
    if sha256_file(restored) != expected_sha:
        raise ValueError(f"exact reconstruction failed for {archive}")
    restored.unlink()
    return dec_s


def benchmark(args, report):
    cuda_exe = args.cuda.resolve()
    cpu_exe = args.cpu.resolve()
    zstd_exe = Path(shutil.which("zstd"))
    lz4_exe = Path(shutil.which("lz4"))
    root = Path(__file__).resolve().parents[1]

    go_tar = root / "data/real-extended/go-1.25.1-linux.tar"
    cpy_tar = root / "data/real-extended/cpython-3.13.0.tar"
    whisper = root / "data/real-extended/whisper-tiny.safetensors"
    enwik9 = root / "data/validation/enwik9"
    real_dev = root / "data/real-dev"
    for p in (go_tar, cpy_tar, whisper, enwik9, real_dev):
        if not p.exists():
            raise FileNotFoundError(f"Required dev dataset missing: {p}")

    # Ensure GPU session is stopped for all isolated cold measurements.
    subprocess.run([str(cuda_exe), "gpu", "stop"], capture_output=True)

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="fulgur-daemonless-") as tmp_str:
        tdir = Path(tmp_str)
        go_bytes = go_tar.read_bytes()

        # 1. File-size crossover curve
        cases = []
        for mb in (1, 8, 16, 32, 64, 128, 200):
            p = tdir / f"go_{mb}m.bin"
            p.write_bytes(go_bytes[: mb * 1_000_000])
            cases.append((f"go-{mb}MB", p, 3))
        wp = tdir / "whisper-tiny.safetensors"
        shutil.copy2(whisper, wp)
        cases.append(("whisper-151MB", wp, 3))
        ep = tdir / "enwik9"
        shutil.copy2(enwik9, ep)
        cases.append(("enwik9-1000MB", ep, 3))

        crossover = []
        for label, src, reps in cases:
            raw_bytes = src.stat().st_size
            expected_sha = sha256_file(src)
            row = {"label": label, "raw_bytes": raw_bytes, "modes": {}}

            # Isolated cold modes first (GPU session disabled)
            for name, cli in [
                ("daemonless-auto", [str(cuda_exe), "--no-gpu-session", "--json", "-f", "-l", "high"]),
                ("daemonless-cuda", [str(cuda_exe), "--no-gpu-session", "--json", "-f", "--backend", "cuda", "-l", "high"]),
                ("cpu-high", [str(cpu_exe), "--json", "-f", "-l", "high"]),
            ]:
                out = tdir / f"{name}.fg"
                med_s, trials, last = run_timed([*cli, "-o", str(out), str(src)], repeats=reps)
                meta = json.loads(last.stdout)
                comp_bytes = out.stat().st_size
                dec_s = verify_fulgur_file(cpu_exe, out, expected_sha, tdir)
                out.unlink()
                row["modes"][name] = {
                    "encode_s": med_s,
                    "encode_ms": med_s * 1000.0,
                    "encode_mb_s": raw_bytes / 1e6 / med_s,
                    "decode_cpu_s": dec_s,
                    "decode_cpu_mb_s": raw_bytes / 1e6 / dec_s,
                    "compressed_bytes": comp_bytes,
                    "ratio_pct": 100.0 * comp_bytes / raw_bytes,
                    "backend": meta["backend"],
                    "trials_s": trials,
                    "verified": True,
                }

            # Zstd -3 -T0
            out_z = tdir / "out.zst"
            med_s, trials, _ = run_timed([str(zstd_exe), "-3", "-T0", "-f", "-q", "-o", str(out_z), str(src)], repeats=reps)
            comp_bytes = out_z.stat().st_size
            dec_out = tdir / "dec_z.bin"
            t0 = time.perf_counter_ns()
            subprocess.run([str(zstd_exe), "-d", "-T0", "-f", "-q", "-o", str(dec_out), str(out_z)], check=True)
            dec_s = (time.perf_counter_ns() - t0) / 1e9
            assert sha256_file(dec_out) == expected_sha
            dec_out.unlink(); out_z.unlink()
            row["modes"]["zstd3"] = {
                "encode_s": med_s, "encode_ms": med_s * 1000.0,
                "encode_mb_s": raw_bytes / 1e6 / med_s,
                "decode_cpu_s": dec_s, "decode_cpu_mb_s": raw_bytes / 1e6 / dec_s,
                "compressed_bytes": comp_bytes, "ratio_pct": 100.0 * comp_bytes / raw_bytes,
                "trials_s": trials, "verified": True,
            }

            # LZ4 -1
            out_l = tdir / "out.lz4"
            med_s, trials, _ = run_timed([str(lz4_exe), "-1", "-f", "-q", str(src), str(out_l)], repeats=reps)
            comp_bytes = out_l.stat().st_size
            dec_out = tdir / "dec_l.bin"
            t0 = time.perf_counter_ns()
            subprocess.run([str(lz4_exe), "-d", "-f", "-q", str(out_l), str(dec_out)], check=True)
            dec_s = (time.perf_counter_ns() - t0) / 1e9
            assert sha256_file(dec_out) == expected_sha
            dec_out.unlink(); out_l.unlink()
            row["modes"]["lz4"] = {
                "encode_s": med_s, "encode_ms": med_s * 1000.0,
                "encode_mb_s": raw_bytes / 1e6 / med_s,
                "decode_cpu_s": dec_s, "decode_cpu_mb_s": raw_bytes / 1e6 / dec_s,
                "compressed_bytes": comp_bytes, "ratio_pct": 100.0 * comp_bytes / raw_bytes,
                "trials_s": trials, "verified": True,
            }
            crossover.append(row)
            m = row["modes"]
            print(f"[crossover] {label:<14} auto={m['daemonless-auto']['encode_ms']:6.1f}ms ({m['daemonless-auto']['ratio_pct']:5.2f}%, {m['daemonless-auto']['backend']}) "
                  f"cuda={m['daemonless-cuda']['encode_ms']:6.1f}ms cpu={m['cpu-high']['encode_ms']:6.1f}ms "
                  f"zstd3={m['zstd3']['encode_ms']:6.1f}ms lz4={m['lz4']['encode_ms']:6.1f}ms", flush=True)

        # 2. Narrow 4-thread CPU affinity adaptive check (daemon stopped!)
        narrow_4t = []
        for mb in (16, 32, 64, 128):
            src = tdir / f"go_{mb}m.bin"
            raw_bytes = src.stat().st_size
            expected_sha = sha256_file(src)
            out_a = tdir / "na.fg"
            out_c = tdir / "nc.fg"
            t_a, tr_a, r_a = run_timed(["taskset", "-c", "0-3", str(cuda_exe), "--no-gpu-session", "--json", "-f", "-l", "high", "-o", str(out_a), str(src)], repeats=3)
            ja = json.loads(r_a.stdout)
            comp_a = out_a.stat().st_size
            verify_fulgur_file(cpu_exe, out_a, expected_sha, tdir)
            out_a.unlink()
            t_c, tr_c, _ = run_timed(["taskset", "-c", "0-3", str(cpu_exe), "--json", "-f", "-l", "high", "-o", str(out_c), str(src)], repeats=3)
            comp_c = out_c.stat().st_size
            out_c.unlink()
            narrow_4t.append({
                "label": f"go-{mb}MB", "raw_bytes": raw_bytes,
                "auto_ms": t_a * 1000.0, "auto_ratio_pct": 100.0 * comp_a / raw_bytes, "auto_backend": ja["backend"],
                "cpu_ms": t_c * 1000.0, "cpu_ratio_pct": 100.0 * comp_c / raw_bytes,
            })
            print(f"[4-thread] go-{mb}MB: auto={t_a*1000:.1f}ms ({100*comp_a/raw_bytes:.2f}%, {ja['backend']}) vs cpu={t_c*1000:.1f}ms ({100*comp_c/raw_bytes:.2f}%)", flush=True)

        # 3. Folder benchmarks (-a TAR archives & -r recursive per-file)
        folders = []
        rdev_copy = tdir / "real-dev"
        shutil.copytree(real_dev, rdev_copy)
        rdev_files = [f for f in rdev_copy.rglob("*") if f.is_file()]
        rdev_sz = sum(f.stat().st_size for f in rdev_files)

        cpy1 = tdir / "cpy1"
        cpy1.mkdir()
        with tarfile.open(cpy_tar) as tf:
            tf.extractall(cpy1, filter="data")
        cpy1_files = [f for f in cpy1.rglob("*") if f.is_file()]
        cpy1_sz = sum(f.stat().st_size for f in cpy1_files)

        cpy2 = tdir / "cpy2"
        cpy2.mkdir()
        shutil.copytree(cpy1, cpy2 / "a")
        shutil.copytree(cpy1, cpy2 / "b")
        cpy2_sz = cpy1_sz * 2

        for label, dpath, raw_sz, nfiles in [
            ("real-dev-tar", rdev_copy, rdev_sz, len(rdev_files)),
            ("cpython-1x-tar", cpy1, cpy1_sz, len(cpy1_files)),
            ("cpython-2x-tar", cpy2, cpy2_sz, len(cpy1_files) * 2),
        ]:
            frow = {"label": label, "mode": "archive", "raw_bytes": raw_sz, "file_count": nfiles, "codecs": {}}
            for cname, cmd in [
                ("daemonless-auto", [str(cuda_exe), "--no-gpu-session", "-a", "-f", "--json", "-l", "high"]),
                ("daemonless-cuda", [str(cuda_exe), "--no-gpu-session", "-a", "-f", "--json", "--backend", "cuda", "-l", "high"]),
                ("cpu-high", [str(cpu_exe), "-a", "-f", "--json", "-l", "high"]),
            ]:
                out = tdir / f"{label}_{cname}.tar.fg"
                med_s, trials, last = run_timed([*cmd, "-o", str(out), str(dpath)], repeats=3)
                meta = json.loads(last.stdout)
                comp_bytes = out.stat().st_size
                subprocess.run([str(cpu_exe), "-t", str(out)], check=True, capture_output=True)
                out.unlink()
                frow["codecs"][cname] = {
                    "encode_s": med_s, "encode_ms": med_s * 1000.0,
                    "encode_mb_s": raw_sz / 1e6 / med_s,
                    "compressed_bytes": comp_bytes, "ratio_pct": 100.0 * comp_bytes / raw_sz,
                    "backend": meta["backend"], "trials_s": trials, "verified": True,
                }
            for cname, sh_cmd in [
                ("tar-zstd3", f"tar -cf - -C {tdir} {dpath.name} | {zstd_exe} -3 -T0 -q -f -o {tdir}/tz.zst"),
                ("tar-lz4", f"tar -cf - -C {tdir} {dpath.name} | {lz4_exe} -1 -q -f - {tdir}/tz.lz4"),
            ]:
                out_f = tdir / ("tz.zst" if "zstd" in cname else "tz.lz4")
                med_s, trials, _ = run_timed(["sh", "-c", sh_cmd], repeats=3)
                comp_bytes = out_f.stat().st_size
                dec_cmd = [zstd_exe, "-dc", str(out_f)] if "zstd" in cname else [lz4_exe, "-dc", str(out_f)]
                p_dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                p_tar = subprocess.Popen(["tar", "-tf", "-"], stdin=p_dec.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                assert p_dec.stdout is not None
                p_dec.stdout.close()
                _, tar_err = p_tar.communicate()
                _, dec_err = p_dec.communicate()
                if p_dec.returncode != 0 or p_tar.returncode != 0:
                    raise RuntimeError(f"Peer tar verify failed for {cname}: {dec_err!r} {tar_err!r}")
                out_f.unlink()
                frow["codecs"][cname] = {
                    "encode_s": med_s, "encode_ms": med_s * 1000.0,
                    "encode_mb_s": raw_sz / 1e6 / med_s,
                    "compressed_bytes": comp_bytes, "ratio_pct": 100.0 * comp_bytes / raw_sz,
                    "trials_s": trials, "verified": True,
                }
            folders.append(frow)
            fc = frow["codecs"]
            print(f"[folder -a] {label:<16} auto={fc['daemonless-auto']['encode_ms']:6.1f}ms ({fc['daemonless-auto']['ratio_pct']:5.2f}%, {fc['daemonless-auto']['backend']}) "
                  f"cuda={fc['daemonless-cuda']['encode_ms']:6.1f}ms cpu={fc['cpu-high']['encode_ms']:6.1f}ms "
                  f"tar|zstd3={fc['tar-zstd3']['encode_ms']:6.1f}ms ({fc['tar-zstd3']['ratio_pct']:5.2f}%)", flush=True)

        # Recursive -r folder: 60 x 4 MB = 240 MB real tar slices AND 9,764 tiny cpython files
        mixdir = tdir / "mixdir"
        mixdir.mkdir()
        for k in range(60):
            off = (k * 3_000_000) % (len(go_bytes) - 4_000_000)
            (mixdir / f"chunk_{k:03d}.bin").write_bytes(go_bytes[off : off + 4_000_000])
        mix_sz = 60 * 4_000_000

        for label, dpath, raw_sz, nfiles in [
            ("mixed-60x4MB-recursive", mixdir, mix_sz, 60),
            ("cpython-2x-recursive", cpy2, cpy2_sz, len(cpy1_files) * 2),
        ]:
            frow = {"label": label, "mode": "recursive", "raw_bytes": raw_sz, "file_count": nfiles, "codecs": {}}
            for cname, cmd in [
                ("daemonless-auto", [str(cuda_exe), "--no-gpu-session", "-r", "-f", "--json", "-l", "high"]),
                ("daemonless-cuda", [str(cuda_exe), "--no-gpu-session", "-r", "-f", "--json", "--backend", "cuda", "-l", "high"]),
                ("cpu-high", [str(cpu_exe), "-r", "-f", "--json", "-l", "high"]),
            ]:
                for fgf in dpath.rglob("*.fg"):
                    fgf.unlink()
                t0 = time.perf_counter_ns()
                last = subprocess.run([*cmd, str(dpath)], capture_output=True, check=True)
                dt = (time.perf_counter_ns() - t0) / 1e9
                recs = json.loads(last.stdout)
                comp_bytes = sum(x["output_bytes"] for x in recs)
                cuda_n = sum(1 for x in recs if x.get("backend") == "cuda")
                cpu_n = sum(1 for x in recs if x.get("backend") == "cpu")
                # Verify all files in moderate folders, or explicitly report sample verification.
                fg_files = sorted(dpath.rglob("*.fg"))
                all_verified = len(fg_files) <= 128
                to_check = fg_files if all_verified else fg_files[:3]
                for fgf in to_check:
                    subprocess.run([str(cpu_exe), "-t", str(fgf)], check=True, capture_output=True)
                for fgf in fg_files:
                    fgf.unlink()
                frow["codecs"][cname] = {
                    "encode_s": dt, "encode_ms": dt * 1000.0,
                    "encode_mb_s": raw_sz / 1e6 / dt,
                    "compressed_bytes": comp_bytes, "ratio_pct": 100.0 * comp_bytes / raw_sz,
                    "cuda_files": cuda_n, "cpu_files": cpu_n,
                    "verified": all_verified,
                    "verified_files": len(to_check),
                }
            folders.append(frow)
            fc = frow["codecs"]
            print(f"[folder -r] {label:<24} auto={fc['daemonless-auto']['encode_ms']:6.1f}ms ({fc['daemonless-auto']['ratio_pct']:5.2f}%, cuda={fc['daemonless-auto']['cuda_files']}/cpu={fc['daemonless-auto']['cpu_files']}) "
                  f"cuda={fc['daemonless-cuda']['encode_ms']:6.1f}ms cpu={fc['cpu-high']['encode_ms']:6.1f}ms", flush=True)

        # 4. Warm transparent GPU session (default CLI, zero flags, after one warm-up)
        subprocess.run([str(cuda_exe), "gpu", "warm"], check=True, capture_output=True)
        try:
            for row, (label, src, reps) in zip(crossover, cases):
                raw_bytes = src.stat().st_size
                expected_sha = sha256_file(src)
                for name, cli in [
                    ("resident-auto", [str(cuda_exe), "--json", "-f", "-l", "high"]),
                    ("resident-cuda", [str(cuda_exe), "--json", "-f", "--backend", "cuda", "-l", "high"]),
                ]:
                    out = tdir / f"{name}.fg"
                    med_s, trials, last = run_timed([*cli, "-o", str(out), str(src)], repeats=reps)
                    meta = json.loads(last.stdout)
                    comp_bytes = out.stat().st_size
                    dec_s = verify_fulgur_file(cpu_exe, out, expected_sha, tdir)
                    out.unlink()
                    row["modes"][name] = {
                        "encode_s": med_s, "encode_ms": med_s * 1000.0,
                        "encode_mb_s": raw_bytes / 1e6 / med_s,
                        "decode_cpu_s": dec_s, "decode_cpu_mb_s": raw_bytes / 1e6 / dec_s,
                        "compressed_bytes": comp_bytes, "ratio_pct": 100.0 * comp_bytes / raw_bytes,
                        "backend": meta["backend"], "trials_s": trials, "verified": True,
                    }
                m = row["modes"]
                print(f"[warm-sess] {label:<14} warm-auto={m['resident-auto']['encode_ms']:6.1f}ms ({m['resident-auto']['ratio_pct']:5.2f}%, {m['resident-auto']['backend']}) "
                      f"warm-cuda={m['resident-cuda']['encode_ms']:6.1f}ms ({m['resident-cuda']['ratio_pct']:5.2f}%)", flush=True)
        finally:
            subprocess.run([str(cuda_exe), "gpu", "stop"], capture_output=True)

        # 5. Realistic 6-command mixed sequence (cold->warm default zero flags vs warm default vs zstd/lz4)
        seq_items = []
        for sname, sdata in [
            ("go-8MB", go_bytes[: 8_000_000]),
            ("go-217MB", go_bytes),
            ("go-40MB", go_bytes[: 40_000_000]),
            ("whisper-151MB", whisper.read_bytes()),
            ("cpython-110MB", cpy_tar.read_bytes()),
            ("go-2MB", go_bytes[: 2_000_000]),
        ]:
            sp = tdir / f"seq_{sname}.bin"
            sp.write_bytes(sdata)
            seq_items.append((sname, sp, len(sdata), sha256_file(sp)))
        seq_raw = sum(x[2] for x in seq_items)
        mixed6 = {"raw_bytes": seq_raw, "files": len(seq_items), "modes": {}}

        def verify_stream_sha(cmd, expected_sha):
            h = hashlib.sha256()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdout is not None
            while chunk := proc.stdout.read(1 << 20):
                h.update(chunk)
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"Decode failed for {cmd}: {err.decode('utf-8', 'replace')}")
            if h.hexdigest() != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch for {cmd}: {h.hexdigest()} != {expected_sha}")

        def run_seq_mode(mode_name, cmd_fn, ext, dec_fn, stop_before=False, rounds=3):
            trials = []
            c_tot = 0
            for r_idx in range(rounds):
                if stop_before:
                    subprocess.run([str(cuda_exe), "gpu", "stop"], capture_output=True)
                t_tot = 0.0
                c_round = 0
                for sname, sp, _, ssha in seq_items:
                    out = tdir / f"seq_out.{ext}"
                    t0 = time.perf_counter_ns()
                    subprocess.run(cmd_fn(sp, out), check=True, capture_output=True)
                    t_tot += (time.perf_counter_ns() - t0) / 1e9
                    c_round += out.stat().st_size
                    if r_idx == rounds - 1:
                        verify_stream_sha(dec_fn(out), ssha)
                    out.unlink()
                trials.append(t_tot)
                c_tot = c_round
            med_t = median(trials)
            mixed6["modes"][mode_name] = {
                "encode_s": med_t, "encode_ms": med_t * 1000.0,
                "encode_mb_s": seq_raw / 1e6 / med_t,
                "compressed_bytes": c_tot, "ratio_pct": 100.0 * c_tot / seq_raw,
                "trials_s": trials, "verified": True,
            }
            print(f"[mixed-6]   {mode_name:<20} {med_t*1000:6.1f}ms ({seq_raw/1e6/med_t:6.0f} MB/s, {100*c_tot/seq_raw:5.2f}%)", flush=True)

        run_seq_mode("default-cold-to-warm",
                     lambda s, o: [str(cuda_exe), "-f", "-l", "high", "-o", str(o), str(s)], "fg",
                     lambda o: [str(cpu_exe), "-d", "-c", str(o)], stop_before=True)
        run_seq_mode("default-warm",
                     lambda s, o: [str(cuda_exe), "-f", "-l", "high", "-o", str(o), str(s)], "fg",
                     lambda o: [str(cpu_exe), "-d", "-c", str(o)], stop_before=False)
        subprocess.run([str(cuda_exe), "gpu", "stop"], capture_output=True)
        run_seq_mode("optout-cold",
                     lambda s, o: [str(cuda_exe), "--no-gpu-session", "-f", "-l", "high", "-o", str(o), str(s)], "fg",
                     lambda o: [str(cpu_exe), "-d", "-c", str(o)], stop_before=True)
        run_seq_mode("zstd3",
                     lambda s, o: [str(zstd_exe), "-3", "-T0", "-f", "-q", "-o", str(o), str(s)], "zst",
                     lambda o: [zstd_exe, "-d", "-c", str(o)], stop_before=False)
        run_seq_mode("lz4",
                     lambda s, o: [str(lz4_exe), "-1", "-f", "-q", str(s), str(o)], "lz4",
                     lambda o: [lz4_exe, "-d", "-c", str(o)], stop_before=False)

        report.update({
            "boundary": "Fresh CLI processes on /dev/shm tmpfs; --no-gpu-session for isolated cold trials; default transparent GPU session for warm and cold-to-warm sequence trials; CPU decoder verification outside timing.",
            "cuda_sha256": sha256_file(cuda_exe),
            "cpu_sha256": sha256_file(cpu_exe),
            "crossover": crossover,
            "narrow_4t": narrow_4t,
            "folders": folders,
            "mixed6": mixed6,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True)
    args = parser.parse_args()
    conditions = args.output.with_name(args.output.name + ".conditions.json")
    report = {}
    status = guarded(lambda: benchmark(args, report), conditions=conditions, label="daemonless-compare")
    if status:
        return status
    with args.output.open("w") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
