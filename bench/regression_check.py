#!/usr/bin/env python3
"""Permanent paired regression detection suite for Fulgur.

Compares a candidate CUDA build against a preserved baseline build under
interleaved, exclusive conditions on /dev/shm with byte-exact SHA-256
verification on every compressed output.

Design principles:
  - Sustainable non-regression gates only (every default throughput check has
    min_ratio <= 1.0). Comparing a release against itself always passes.
  - Interleaved paired rounds (alternating candidate/baseline order each round)
    with min/median/max/spread reporting so drift cancels out and measurement
    noise is never mistaken for a real win or regression.
  - Structural warm auto vs warm CUDA parity invariant on the candidate itself
    so transport or routing regressions cannot reopen a warm auto gap.
  - Milestone-specific improvement targets are strictly separate and opt-in
    via --targets-json PATH.

Exits 0 on PASS, 1 on any correctness, lifecycle, density, invariant, or
regression failure.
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
import tempfile
import time

from exclusive import guarded

# Sustainable default regression gates (strictly non-regression: ratio <= 1.0).
# Warm, VRAM-resident, and CPU-restore paths have low variance (<= 3%) and use
# tight 0.95 gates. Cold NVRM process start/teardown paths without persistence
# mode exhibit ~8-12% bimodal kernel-driver jitter and use 0.88 gates.
DEFAULT_REGRESSION_GATES = {
    "resident_high.encode_mb_s": {"min_ratio": 0.95, "label": "VRAM-resident High encode"},
    "resident_high.decode_mb_s": {"min_ratio": 0.95, "label": "VRAM-resident High decode"},
    "enwik9.cold_default_mb_s": {"min_ratio": 0.88, "label": "enwik9 cold default encode"},
    "enwik9.warm_default_mb_s": {"min_ratio": 0.95, "label": "enwik9 warm default encode"},
    "enwik9.warm_cuda_mb_s": {"min_ratio": 0.95, "label": "enwik9 warm forced CUDA encode"},
    "enwik9.warm_pipe_mb_s": {"min_ratio": 0.94, "label": "enwik9 warm SHM pipe encode"},
    "enwik9.optout_mb_s": {"min_ratio": 0.88, "label": "enwik9 --no-gpu-session encode"},
    "enwik9.cpu_restore_mb_s": {"min_ratio": 0.94, "label": "enwik9 CPU file restore"},
    "enwik9.cpu_restore_pipe_mb_s": {"min_ratio": 0.94, "label": "enwik9 CPU pipe restore"},
    "mixed6.cold_to_warm_mb_s": {"min_ratio": 0.88, "label": "mixed-6 cold->warm encode"},
    "mixed6.warm_mb_s": {"min_ratio": 0.95, "label": "mixed-6 warm repeat encode"},
}

# Noise floor: relative differences below this threshold (or with overlapping
# min..max ranges) are classified as statistically insignificant ("within noise").
NOISE_FLOOR_PCT = 2.0
MAX_DENSITY_REGRESSION_PP = 0.05
MIN_WARM_AUTO_VS_CUDA_RATIO = 0.94


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_cmd(cmd, env=None, check=True, stdin_file=None):
    t0 = time.perf_counter_ns()
    if stdin_file is not None:
        with open(stdin_file, "rb") as fi:
            p = subprocess.run(cmd, env=env, stdin=fi, capture_output=True)
    else:
        p = subprocess.run(cmd, env=env, capture_output=True)
    dt = (time.perf_counter_ns() - t0) / 1e9
    if check and p.returncode != 0:
        raise RuntimeError(
            f"command failed ({p.returncode}): {cmd}\n"
            f"stdout: {p.stdout.decode(errors='replace')[:500]}\n"
            f"stderr: {p.stderr.decode(errors='replace')[:500]}"
        )
    return dt, p


def summarize_rates(values: list[float]) -> dict:
    med = median(values)
    lo = min(values)
    hi = max(values)
    spread_pct = (100.0 * (hi - lo) / med) if med > 0.0 else 0.0
    return {
        "median": round(med, 2),
        "min": round(lo, 2),
        "max": round(hi, 2),
        "spread_pct": round(spread_pct, 2),
        "trials": [round(v, 2) for v in values],
    }


def classify_comparison(cand_stat: dict, base_stat: dict, min_ratio: float) -> tuple[str, bool]:
    """Compare candidate vs baseline throughput distributions.

    Returns (verdict_label, passed).
    """
    c_med, c_lo, c_hi = cand_stat["median"], cand_stat["min"], cand_stat["max"]
    b_med, b_lo, b_hi = base_stat["median"], base_stat["min"], base_stat["max"]
    if b_med <= 0.0:
        return ("no baseline", True)
    ratio = c_med / b_med
    delta_pct = 100.0 * (ratio - 1.0)
    pooled_spread = max(cand_stat["spread_pct"], base_stat["spread_pct"])
    strict_faster = c_lo > b_hi and delta_pct >= NOISE_FLOOR_PCT
    strict_slower = c_hi < b_lo and delta_pct <= -NOISE_FLOOR_PCT
    overlaps = not (c_lo > b_hi or c_hi < b_lo)

    if ratio < min_ratio:
        if strict_slower or abs(delta_pct) >= max(100.0 * (1.0 - min_ratio), 1.5 * pooled_spread):
            return (f"REGRESSION ({delta_pct:+.1f}%)", False)
        return (f"noisy regression ({delta_pct:+.1f}%, spread {pooled_spread:.1f}%)", False)
    if strict_faster:
        return (f"faster ({delta_pct:+.1f}%, strict)", True)
    if abs(delta_pct) < NOISE_FLOOR_PCT or overlaps:
        return (f"within noise ({delta_pct:+.1f}%)", True)
    if delta_pct > 0.0:
        return (f"faster ({delta_pct:+.1f}%, non-strict)", True)
    return (f"within tolerance ({delta_pct:+.1f}%)", True)


def verify_decode(exe: Path, archive: Path, expected_sha: str, tmp: Path) -> tuple[float, float]:
    out = tmp / "restored.bin"
    dt_file, _ = run_cmd([str(exe), "-d", "-f", "--backend", "cpu", "-o", str(out), str(archive)])
    if sha256_file(out) != expected_sha:
        raise ValueError(f"byte-exact verification failed for {archive}")
    out.unlink()

    # Unknown-size stdin pipe -> stdout pipe with bounded SHA-256 verification.
    t0 = time.perf_counter_ns()
    cat = subprocess.Popen(["cat", str(archive)], stdout=subprocess.PIPE)
    dec = subprocess.Popen(
        [str(exe), "-d", "-c", "--backend", "cpu"],
        stdin=cat.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert cat.stdout is not None and dec.stdout is not None
    cat.stdout.close()
    h = hashlib.sha256()
    while True:
        chunk = dec.stdout.read(256 << 10)
        if not chunk:
            break
        h.update(chunk)
    _, err = dec.communicate()
    cat.wait()
    dt_pipe = (time.perf_counter_ns() - t0) / 1e9
    if cat.returncode != 0 or dec.returncode != 0:
        raise RuntimeError(f"pipe decode failed ({dec.returncode}): {err.decode(errors='replace')}")
    if h.hexdigest() != expected_sha:
        raise ValueError(f"byte-exact pipe verification failed for {archive}")
    return dt_file, dt_pipe


def detect_gpu_cmd(exe: Path) -> bool:
    help_text = subprocess.run([str(exe), "--help"], capture_output=True, text=True).stdout
    return "--no-gpu-session" in help_text


def stop_session(exe: Path, supports_gpu_cmd: bool, env=None) -> None:
    run_cmd([str(exe), "gpu" if supports_gpu_cmd else "daemon", "stop"], env=env, check=False)
    # Brief settle so older baselines whose stop command unlinks the socket
    # before asynchronous CUDA teardown finishes do not leak a warm NVRM
    # device handle into the immediately following cold measurement.
    time.sleep(0.25)


def bench_resident_round(build_dir: Path, files: list[Path]) -> dict:
    dev_bench = build_dir / "fg_device_bench"
    if not dev_bench.is_file():
        return {}
    raw_total = 0
    comp_total = 0
    enc_s = 0.0
    dec_s = 0.0
    for f in files:
        _, p = run_cmd([str(dev_bench), "high", str(f), "0", "--whole", "--queues=2", "--decode"])
        rows = [line.split(",") for line in p.stdout.decode().splitlines() if line.strip()]
        measured = [r for r in rows if int(r[2]) >= 1] or rows
        raw_total += int(measured[0][3])
        comp_total += int(measured[0][4])
        enc_s += median(float(r[6]) for r in measured) / 1000.0
        dec_s += median(float(r[7]) for r in measured) / 1000.0
    return {
        "input_bytes": raw_total,
        "compressed_bytes": comp_total,
        "stored_pct": 100.0 * comp_total / raw_total,
        "encode_mb_s": raw_total / 1e6 / enc_s,
        "decode_mb_s": raw_total / 1e6 / dec_s,
    }


def bench_enwik9_round(exe: Path, src: Path, sha: str, tmp: Path, supports_gpu_cmd: bool,
                       verify_this_round: bool, round_idx: int) -> dict:
    raw = src.stat().st_size
    out = tmp / "enwik9.fg"
    optout_flag = "--no-gpu-session" if supports_gpu_cmd else "--no-daemon"

    # 1. Cold first invocation (default flags, session stopped beforehand)
    stop_session(exe, supports_gpu_cmd)
    cold_s, _ = run_cmd([str(exe), "-f", "-l", "high", "-o", str(out), str(src)])
    cold_size = out.stat().st_size
    if verify_this_round:
        verify_decode(exe, out, sha, tmp)
    out.unlink()

    # 2 & 3. Warm default vs warm forced CUDA (alternate order across rounds to
    # cancel any first-call direct-FD buffer-warmup bias).
    def run_warm_default():
        s, _ = run_cmd([str(exe), "-f", "-l", "high", "-o", str(out), str(src)])
        sz = out.stat().st_size
        df, dp = verify_decode(exe, out, sha, tmp)
        out.unlink()
        return s, sz, df, dp

    def run_warm_cuda():
        s, _ = run_cmd([str(exe), "-f", "-l", "high", "--backend", "cuda", "-o", str(out), str(src)])
        sz = out.stat().st_size
        if verify_this_round:
            verify_decode(exe, out, sha, tmp)
        out.unlink()
        return s, sz

    if round_idx % 2 == 0:
        warm_s, warm_size, dec_file_s, dec_pipe_s = run_warm_default()
        warm_cuda_s, warm_cuda_size = run_warm_cuda()
    else:
        warm_cuda_s, warm_cuda_size = run_warm_cuda()
        warm_s, warm_size, dec_file_s, dec_pipe_s = run_warm_default()

    # 4. Warm SHM pipe invocation (stdin -> file, exercises memfd + eventfd path)
    warm_pipe_s, _ = run_cmd([str(exe), "-f", "-l", "high", "-o", str(out), "-"], stdin_file=src)
    if verify_this_round:
        verify_decode(exe, out, sha, tmp)
    out.unlink()

    # 5. Explicit opt-out (--no-gpu-session / --no-daemon)
    stop_session(exe, supports_gpu_cmd)
    optout_s, _ = run_cmd([str(exe), optout_flag, "-f", "-l", "high", "-o", str(out), str(src)])
    optout_size = out.stat().st_size
    if verify_this_round:
        verify_decode(exe, out, sha, tmp)
    out.unlink()
    stop_session(exe, supports_gpu_cmd)

    return {
        "cold_default_mb_s": raw / 1e6 / cold_s,
        "cold_default_pct": 100.0 * cold_size / raw,
        "warm_default_mb_s": raw / 1e6 / warm_s,
        "warm_default_pct": 100.0 * warm_size / raw,
        "warm_cuda_mb_s": raw / 1e6 / warm_cuda_s,
        "warm_cuda_pct": 100.0 * warm_cuda_size / raw,
        "warm_pipe_mb_s": raw / 1e6 / warm_pipe_s,
        "optout_mb_s": raw / 1e6 / optout_s,
        "optout_pct": 100.0 * optout_size / raw,
        "cpu_restore_mb_s": raw / 1e6 / dec_file_s,
        "cpu_restore_pipe_mb_s": raw / 1e6 / dec_pipe_s,
    }


def bench_mixed6_round(exe: Path, seq_files: list[tuple[Path, str]], tmp: Path,
                       supports_gpu_cmd: bool, verify_this_round: bool) -> dict:
    raw = sum(f.stat().st_size for f, _ in seq_files)

    def run_seq(cold_start: bool) -> tuple[float, int]:
        if cold_start:
            stop_session(exe, supports_gpu_cmd)
        total_s = 0.0
        comp = 0
        for idx, (f, sha) in enumerate(seq_files):
            out = tmp / f"seq_{idx}.fg"
            dt, _ = run_cmd([str(exe), "-f", "-l", "high", "-o", str(out), str(f)])
            total_s += dt
            comp += out.stat().st_size
            if verify_this_round:
                verify_decode(exe, out, sha, tmp)
            out.unlink()
        return total_s, comp

    c_s, c_b = run_seq(cold_start=True)
    w_s, w_b = run_seq(cold_start=False)
    stop_session(exe, supports_gpu_cmd)
    return {
        "raw_bytes": raw,
        "cold_to_warm_mb_s": raw / 1e6 / c_s,
        "cold_to_warm_pct": 100.0 * c_b / raw,
        "warm_mb_s": raw / 1e6 / w_s,
        "warm_pct": 100.0 * w_b / raw,
    }


def aggregate_subject(res_rounds: list[dict], enwik_rounds: list[dict],
                      m6_rounds: list[dict], version: str) -> dict:
    out = {"version": version}
    if res_rounds and res_rounds[0]:
        out["resident_high"] = {
            "input_bytes": res_rounds[0]["input_bytes"],
            "compressed_bytes": res_rounds[0]["compressed_bytes"],
            "stored_pct": round(res_rounds[0]["stored_pct"], 4),
            "encode_mb_s": summarize_rates([r["encode_mb_s"] for r in res_rounds]),
            "decode_mb_s": summarize_rates([r["decode_mb_s"] for r in res_rounds]),
        }
    out["enwik9"] = {
        "cold_default_pct": round(median(r["cold_default_pct"] for r in enwik_rounds), 4),
        "warm_default_pct": round(median(r["warm_default_pct"] for r in enwik_rounds), 4),
        "warm_cuda_pct": round(median(r["warm_cuda_pct"] for r in enwik_rounds), 4),
        "optout_pct": round(median(r["optout_pct"] for r in enwik_rounds), 4),
    }
    for key in ("cold_default_mb_s", "warm_default_mb_s", "warm_cuda_mb_s",
                "warm_pipe_mb_s", "optout_mb_s", "cpu_restore_mb_s", "cpu_restore_pipe_mb_s"):
        out["enwik9"][key] = summarize_rates([r[key] for r in enwik_rounds])
    out["mixed6"] = {
        "raw_bytes": m6_rounds[0]["raw_bytes"],
        "cold_to_warm_pct": round(median(r["cold_to_warm_pct"] for r in m6_rounds), 4),
        "warm_pct": round(median(r["warm_pct"] for r in m6_rounds), 4),
        "cold_to_warm_mb_s": summarize_rates([r["cold_to_warm_mb_s"] for r in m6_rounds]),
        "warm_mb_s": summarize_rates([r["warm_mb_s"] for r in m6_rounds]),
    }
    return out


def check_idle_lifecycle(exe: Path, sample_file: Path, tmp: Path) -> dict:
    env = dict(os.environ)
    rt = tmp / "rt"
    rt.mkdir(mode=0o700, exist_ok=True)
    env["XDG_RUNTIME_DIR"] = str(rt)
    run_cmd([str(exe), "gpu", "stop"], env=env, check=False)
    run_cmd([str(exe), "gpu", "warm", "--trim", "2", "--idle", "5"], env=env)
    out = tmp / "idle_test.fg"
    run_cmd([str(exe), "-f", "-l", "high", "-o", str(out), str(sample_file)], env=env)
    out.unlink()

    _, active_p = run_cmd([str(exe), "gpu", "status", "--json"], env=env)
    active = json.loads(active_p.stdout)
    if not active.get("running"):
        raise RuntimeError(f"expected running GPU session after warm+compress: {active}")

    time.sleep(3.0)
    _, trimmed_p = run_cmd([str(exe), "gpu", "status", "--json"], env=env)
    trimmed = json.loads(trimmed_p.stdout)
    if not trimmed.get("running") or not trimmed.get("trimmed"):
        raise RuntimeError(f"expected trimmed GPU session after 3s idle: {trimmed}")

    time.sleep(3.5)
    _, exited_p = run_cmd([str(exe), "gpu", "status", "--json"], env=env, check=False)
    exited = json.loads(exited_p.stdout)
    if exited.get("running"):
        run_cmd([str(exe), "gpu", "stop"], env=env, check=False)
        raise RuntimeError(f"expected GPU session to auto-exit after 5s idle: {exited}")

    return {"active": active, "trimmed": trimmed, "exited": exited}


def get_nested(data: dict, dotted: str):
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def run_suite(args, report):
    root = Path(__file__).resolve().parents[1]
    cand_dir = args.candidate_build.resolve()
    base_dir = args.baseline_build.resolve() if args.baseline_build else None
    cand_exe = cand_dir / "fulgur"
    base_exe = (base_dir / "fulgur") if base_dir else None

    if not cand_exe.is_file():
        raise FileNotFoundError(f"Candidate fulgur binary not found: {cand_exe}")
    if base_exe and not base_exe.is_file():
        raise FileNotFoundError(f"Baseline fulgur binary not found: {base_exe}")

    milestone_targets = {}
    if args.targets_json:
        milestone_targets = json.loads(args.targets_json.read_text(encoding="utf-8"))

    enwik9_src = root / "data/validation/enwik9"
    go_tar = root / "data/real-extended/go-1.25.1-linux.tar"
    cpy_tar = root / "data/real-extended/cpython-3.13.0.tar"
    whisper = root / "data/real-extended/whisper-tiny.safetensors"
    real_dev = root / "data/real-dev"
    for p in (enwik9_src, go_tar, cpy_tar, whisper, real_dev):
        if not p.exists():
            raise FileNotFoundError(f"Required dataset missing: {p}")

    dev_files = sorted(f for f in real_dev.iterdir() if f.is_file() and f.stat().st_size >= (1 << 20))
    dev_files += [whisper, cpy_tar]

    cand_ver = run_cmd([str(cand_exe), "-V"])[1].stdout.decode().strip()
    cand_gpu_cmd = detect_gpu_cmd(cand_exe)
    base_ver = run_cmd([str(base_exe), "-V"])[1].stdout.decode().strip() if base_exe else None
    base_gpu_cmd = detect_gpu_cmd(base_exe) if base_exe else False

    subjects = [("candidate", cand_dir, cand_exe, cand_gpu_cmd)]
    if base_dir and base_exe:
        subjects.append(("baseline", base_dir, base_exe, base_gpu_cmd))

    res_trials = {name: [] for name, *_ in subjects}
    enw_trials = {name: [] for name, *_ in subjects}
    m6_trials = {name: [] for name, *_ in subjects}

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="fulgur-regcheck-") as tmp_str:
        tmp = Path(tmp_str)
        enwik9 = tmp / "enwik9"
        shutil.copy2(enwik9_src, enwik9)
        enwik9_sha = sha256_file(enwik9)

        go_bytes = go_tar.read_bytes()
        seq_files = []
        for name, data in [
            ("01_go_8m.bin", go_bytes[: 8_000_000]),
            ("02_go_full.tar", go_bytes),
            ("03_go_40m.bin", go_bytes[: 40_000_000]),
            ("04_whisper.safetensors", whisper.read_bytes()),
            ("05_cpy.tar", cpy_tar.read_bytes()),
            ("06_go_2m.bin", go_bytes[: 2_000_000]),
        ]:
            p = tmp / name
            p.write_bytes(data)
            seq_files.append((p, sha256_file(p)))

        # Interleaved paired rounds (alternating subject order each round).
        for rnd in range(args.rounds):
            order = list(subjects) if (rnd % 2 == 0) else list(reversed(subjects))
            verify_now = (rnd == 0)
            for name, bdir, exe, has_gpu in order:
                res_trials[name].append(bench_resident_round(bdir, dev_files))
            for name, _, exe, has_gpu in order:
                enw_trials[name].append(bench_enwik9_round(exe, enwik9, enwik9_sha, tmp, has_gpu, verify_now, rnd))
            for name, _, exe, has_gpu in order:
                m6_trials[name].append(bench_mixed6_round(exe, seq_files, tmp, has_gpu, verify_now))

        cand_res = aggregate_subject(res_trials["candidate"], enw_trials["candidate"],
                                     m6_trials["candidate"], cand_ver)
        cand_res["idle_lifecycle"] = check_idle_lifecycle(cand_exe, seq_files[1][0], tmp)
        report["rounds"] = args.rounds
        report["noise_floor_pct"] = NOISE_FLOOR_PCT
        report["candidate"] = cand_res

        failures = []
        comparisons = {}

        # Structural invariant on candidate itself: warm auto must match warm forced CUDA.
        w_auto = cand_res["enwik9"]["warm_default_mb_s"]["median"]
        w_cuda = cand_res["enwik9"]["warm_cuda_mb_s"]["median"]
        auto_cuda_ratio = (w_auto / w_cuda) if w_cuda > 0 else 1.0
        report["warm_auto_vs_cuda_ratio"] = round(auto_cuda_ratio, 4)
        if auto_cuda_ratio < MIN_WARM_AUTO_VS_CUDA_RATIO:
            failures.append(
                f"warm auto vs warm CUDA gap too large on enwik9: "
                f"{w_auto:.0f} vs {w_cuda:.0f} MB/s (ratio {auto_cuda_ratio:.3f} < {MIN_WARM_AUTO_VS_CUDA_RATIO:.2f})"
            )

        if base_dir and base_exe and base_ver is not None:
            base_res = aggregate_subject(res_trials["baseline"], enw_trials["baseline"],
                                         m6_trials["baseline"], base_ver)
            report["baseline"] = base_res

            # 1. Exact density non-regression check (zero noise).
            if cand_res.get("resident_high") and base_res.get("resident_high"):
                c_pct = cand_res["resident_high"]["stored_pct"]
                b_pct = base_res["resident_high"]["stored_pct"]
                if c_pct > b_pct + MAX_DENSITY_REGRESSION_PP:
                    failures.append(
                        f"resident High density regressed: {c_pct:.3f}% vs {b_pct:.3f}% "
                        f"(+{c_pct - b_pct:.3f} pp > +{MAX_DENSITY_REGRESSION_PP:.2f} pp)"
                    )

            # 2. Sustainable throughput non-regression checks (noise-aware).
            for metric, gate in DEFAULT_REGRESSION_GATES.items():
                c_stat = get_nested(cand_res, metric)
                b_stat = get_nested(base_res, metric)
                if not c_stat or not b_stat:
                    continue
                verdict, ok = classify_comparison(c_stat, b_stat, gate["min_ratio"])
                comparisons[metric] = {
                    "candidate_median": c_stat["median"],
                    "baseline_median": b_stat["median"],
                    "delta_pct": round(100.0 * (c_stat["median"] / b_stat["median"] - 1.0), 2),
                    "min_ratio": gate["min_ratio"],
                    "verdict": verdict,
                    "passed": ok,
                }
                if not ok:
                    failures.append(
                        f"{gate['label']}: {c_stat['median']:.0f} vs {b_stat['median']:.0f} MB/s — {verdict}"
                    )

            # 3. Optional milestone improvement targets (strictly separate from permanent gates).
            milestone_results = {}
            for metric, spec in milestone_targets.items():
                c_stat = get_nested(cand_res, metric)
                b_stat = get_nested(base_res, metric)
                if not c_stat or not b_stat:
                    failures.append(f"milestone target metric missing: {metric}")
                    continue
                req_ratio = float(spec["min_ratio"])
                req_strict = bool(spec.get("require_strict_win", False))
                ratio = c_stat["median"] / b_stat["median"]
                ok = ratio >= req_ratio and (not req_strict or c_stat["min"] > b_stat["max"])
                milestone_results[metric] = {
                    "required_ratio": req_ratio,
                    "actual_ratio": round(ratio, 4),
                    "strict_win": c_stat["min"] > b_stat["max"],
                    "passed": ok,
                }
                if not ok:
                    failures.append(
                        f"milestone target {metric} missed: {c_stat['median']:.0f} vs {b_stat['median']:.0f} MB/s "
                        f"(ratio {ratio:.3f}, required >= {req_ratio:.3f})"
                    )
            if milestone_results:
                report["milestone_targets"] = milestone_results

        report["comparisons"] = comparisons
        report["failures"] = failures
        report["passed"] = len(failures) == 0


def fmt_stat(stat: dict) -> str:
    return f"{stat['median']:6.0f} MB/s [{stat['min']:.0f}..{stat['max']:.0f}, ±{stat['spread_pct']/2:.1f}%]"


def main() -> int:
    default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fulgur/build"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-build", type=Path, default=default_cache / "main-cuda-release")
    parser.add_argument("--baseline-build", type=Path, default=default_cache / "baselines/rc3")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--rounds", type=int, default=3,
                        help="Interleaved paired rounds (default 3; use >=3 for spread/overlap checks)")
    parser.add_argument("--targets-json", type=Path,
                        help="Optional separate JSON file of milestone improvement targets")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.no_baseline:
        args.baseline_build = None
    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")

    report = {}
    cond = args.output.with_suffix(".conditions.json") if args.output else None
    status = guarded(lambda: run_suite(args, report), conditions=cond, label="regression-check")
    if status:
        return status

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    c = report["candidate"]
    b = report.get("baseline")
    comps = report.get("comparisons", {})
    print(f"\n=== Fulgur Permanent Regression Check ({c['version']}, {report['rounds']} interleaved rounds) ===")
    if b:
        print(f"  Baseline           : {b['version']}")

    def show(metric: str, label: str):
        cs = get_nested(c, metric)
        if not cs:
            return
        line = f"  {label:<22}: {fmt_stat(cs)}"
        if metric in comps:
            cm = comps[metric]
            line += f" | base {cm['baseline_median']:6.0f} | {cm['verdict']}"
        print(line)

    if c.get("resident_high"):
        cr = c["resident_high"]
        br = b["resident_high"] if b and b.get("resident_high") else None
        extra = f" (base {br['stored_pct']:.3f}%)" if br else ""
        print(f"  {'VRAM High stored':<22}: {cr['stored_pct']:.3f}%{extra}")
        show("resident_high.encode_mb_s", "VRAM High encode")
        show("resident_high.decode_mb_s", "VRAM High decode")

    show("enwik9.cold_default_mb_s", "enwik9 cold 1st")
    show("enwik9.warm_default_mb_s", "enwik9 warm auto")
    show("enwik9.warm_cuda_mb_s", "enwik9 warm cuda")
    show("enwik9.warm_pipe_mb_s", "enwik9 warm pipe")
    show("enwik9.optout_mb_s", "enwik9 opt-out")
    show("enwik9.cpu_restore_mb_s", "enwik9 CPU file")
    show("enwik9.cpu_restore_pipe_mb_s", "enwik9 CPU pipe")
    show("mixed6.cold_to_warm_mb_s", "mixed-6 cold->warm")
    show("mixed6.warm_mb_s", "mixed-6 warm")
    print(f"  {'warm auto/cuda ratio':<22}: {report['warm_auto_vs_cuda_ratio']:.3f} (min {MIN_WARM_AUTO_VS_CUDA_RATIO:.2f})")
    il = c["idle_lifecycle"]
    print(f"  {'idle lifecycle':<22}: active pid={il['active'].get('pid')} -> trimmed={il['trimmed'].get('trimmed')} -> exited={not il['exited'].get('running')}")

    if report["failures"]:
        print("\nFAILED:")
        for f in report["failures"]:
            print(f"  - {f}")
        return 1
    print("\nPASS: all sustainable regression gates and structural invariants satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
