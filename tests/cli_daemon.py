"""Verify the per-user resident CUDA worker lifecycle, correctness, concurrency, and safety."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

exe = sys.argv[1]
probe = sys.argv[2]
IS_WIN = (os.name == "nt")


def kill_pid(pid: int) -> None:
    if IS_WIN:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run(args, env=None, check=True, timeout=30):
    return subprocess.run([exe, *args], env=env, capture_output=True, text=True, check=check, timeout=timeout)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def wait_until(predicate, timeout=10.0, interval=0.1):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    return last


def main() -> int:
    avail = subprocess.run([probe], capture_output=True)
    if avail.returncode == 77:
        print("CUDA unavailable on this host; skipping cli_daemon test.")
        return 77
    assert avail.returncode == 0, f"Unexpected CUDA availability failure ({avail.returncode}): {avail.stderr}"

    # Keep socket paths short on POSIX so UNIX sun_path never overflows.
    td_kwargs = {"prefix": "fgd-"}
    if not IS_WIN:
        td_kwargs["dir"] = "/tmp"
    with tempfile.TemporaryDirectory(**td_kwargs) as td:
        tmp = Path(td)
        xdg = tmp / "runtime"
        xdg.mkdir(mode=0o700)
        env = dict(os.environ, XDG_RUNTIME_DIR=str(xdg))
        env.pop("FULGUR_GPU_SESSION_DIR", None)
        env.pop("FULGUR_GPU_SESSION", None)
        env.pop("FULGUR_DAEMON", None)
        env.pop("FULGUR_AUTO_LIMIT_MIB", None)

        try:
            # 1. Stopped status & idempotent stop
            st = run(["daemon", "status", "--json"], env=env, check=False)
            assert st.returncode == 1, st
            assert json.loads(st.stdout)["running"] is False
            stop0 = run(["daemon", "stop"], env=env)
            assert "not running" in stop0.stdout.lower()

            # Create test inputs (2 MiB compressible + 20 MiB for auto threshold)
            pattern = (b"Fulgur CUDA resident worker test line 0123456789abcdef\n" * 64)
            f2 = tmp / "two.bin"
            f2.write_bytes(pattern * ((2 << 20) // len(pattern)))
            h2 = sha256(f2)

            # 2. Auto-spawn via --daemon and verify worker stays alive
            out_auto = tmp / "auto.fg"
            run(["--daemon", "--backend", "cuda", "-l", "high", "-q", "-o", str(out_auto), str(f2)], env=env)
            st = run(["daemon", "status", "--json"], env=env)
            info = json.loads(st.stdout)
            assert info["running"] is True and info["context_ready"] is True
            assert info["jobs_completed"] >= 1

            # 3. Verify bit-identical output against --no-daemon across lz/fast/high
            for preset in ("lz", "fast", "high"):
                w_out = tmp / f"w-{preset}.fg"
                d_out = tmp / f"d-{preset}.fg"
                rec = tmp / f"rec-{preset}.bin"
                run(["--backend", "cuda", "-l", preset, "-q", "-o", str(w_out), str(f2)], env=env)
                run(["--no-daemon", "--backend", "cuda", "-l", preset, "-q", "-o", str(d_out), str(f2)], env=env)
                assert w_out.read_bytes() == d_out.read_bytes(), f"Archive mismatch for {preset}"
                # Decode via worker + test via worker
                run(["-d", "--backend", "cuda", "-q", "-o", str(rec), str(w_out)], env=env)
                assert sha256(rec) == h2, f"Decode mismatch for {preset}"
                run(["-t", "--backend", "cuda", "-q", str(w_out)], env=env)

            # Unchecked stream via worker
            unch = tmp / "unchecked.fg"
            unch_rec = tmp / "unchecked.bin"
            run(["--backend", "cuda", "--no-stream-checksum", "-l", "high", "-q", "-o", str(unch), str(f2)], env=env)
            run(["-d", "--backend", "cuda", "-q", "-o", str(unch_rec), str(unch)], env=env)
            assert sha256(unch_rec) == h2

            # --verify and --rm via worker
            rm_src = tmp / "rm_src.bin"
            rm_src.write_bytes(f2.read_bytes())
            rm_out = tmp / "rm_src.bin.fg"
            run(["--backend", "cuda", "--verify", "--rm", "-l", "high", "-q", str(rm_src)], env=env)
            assert not rm_src.exists() and rm_out.exists()
            rm_rec = tmp / "rm_rec.bin"
            run(["-d", "--backend", "cuda", "-q", "-o", str(rm_rec), str(rm_out)], env=env)
            assert sha256(rm_rec) == h2

            # 4. Malformed archive decode via worker must fail cleanly and leave worker healthy
            bad = tmp / "bad.fg"
            bad.write_bytes(b"FULG\x13\x00\x00\x00corrupt-garbage-payload")
            bad_out = tmp / "bad.out"
            r_bad = run(["-d", "--backend", "cuda", "-q", "-o", str(bad_out), str(bad)], env=env, check=False)
            assert r_bad.returncode != 0 and not bad_out.exists()
            st = run(["daemon", "status", "--json"], env=env)
            assert json.loads(st.stdout)["running"] is True

            # 5. Concurrent clients (8-way burst): worker handles one, others receive BUSY and fall back cleanly
            def compress_one(idx: int) -> None:
                o = tmp / f"conc-{idx}.fg"
                rec = tmp / f"conc-{idx}.bin"
                run(["--backend", "cuda", "-l", "high", "-q", "-o", str(o), str(f2)], env=env)
                run(["-d", "--backend", "cpu", "-q", "-o", str(rec), str(o)], env=env)
                assert sha256(rec) == h2

            with ThreadPoolExecutor(max_workers=8) as pool:
                for fut in [pool.submit(compress_one, i) for i in range(8)]:
                    fut.result()

            # 6. Pipeline FD-leak regression: auto-spawning inside a pipe must NOT hang!
            run(["daemon", "stop"], env=env)
            pipe_out = tmp / "pipe.fg"
            pipe_rec = tmp / "pipe.bin"
            if IS_WIN:
                p = subprocess.run(
                    [exe, "--daemon", "--backend", "cuda", "-l", "high", "-q", "-c", str(f2)],
                    env=env, capture_output=True, timeout=15, check=True,
                )
                pipe_out.write_bytes(p.stdout)
            else:
                p = subprocess.run(
                    f'"{exe}" --daemon --backend cuda -l high -q -c "{f2}" | cat > "{pipe_out}"',
                    shell=True, env=env, timeout=15, check=True,
                )
                assert p.returncode == 0
            run(["-d", "--backend", "cpu", "-q", "-o", str(pipe_rec), str(pipe_out)], env=env)
            assert sha256(pipe_rec) == h2

            # 7. Idle trim and idle auto-exit lifecycle
            run(["daemon", "stop"], env=env)
            run(["daemon", "start", "--trim", "1", "--idle", "3"], env=env)
            run(["--backend", "cuda", "-l", "high", "-q", "-o", str(tmp / "t1.fg"), str(f2)], env=env)
            def is_trimmed():
                r = run(["daemon", "status", "--json"], env=env, check=False)
                if r.returncode != 0:
                    return False
                d = json.loads(r.stdout)
                return d if (d.get("running") and d.get("trimmed")) else False
            st = wait_until(is_trimmed, timeout=6.0, interval=0.1)
            assert st and st["running"] is True and st["trimmed"] is True, st
            # Still works after trim
            run(["--backend", "cuda", "-l", "high", "-q", "-o", str(tmp / "t2.fg"), str(f2)], env=env)
            assert (tmp / "t1.fg").read_bytes() == (tmp / "t2.fg").read_bytes()
            # Wait for idle exit via polling instead of a fixed sleep
            def is_stopped():
                r = run(["daemon", "status", "--json"], env=env, check=False)
                return r.returncode == 1
            assert wait_until(is_stopped, timeout=10.0, interval=0.15), "Worker did not auto-exit after idle timeout"
            assert not list((xdg / "fulgur").glob("*.sock")), "Stale socket remained after idle exit"
            assert not list((xdg / "fulgur").glob("*.caps")), "Stale caps remained after idle exit"

            # 8. Interruption leaves no staged temp file and keeps worker healthy
            run(["daemon", "start", "--trim", "5", "--idle", "30"], env=env)
            big = tmp / "big.bin"
            big.write_bytes(os.urandom(32 << 20))
            big_out = tmp / "big.fg"
            if not IS_WIN:
                proc = subprocess.Popen([exe, "--backend", "cuda", "-l", "high", "-q", "-o", str(big_out), str(big)], env=env)
                time.sleep(0.01)
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=15)
                assert not list(tmp.glob(".fulgur-*.tmp")), "Leaked staged temp file after SIGINT"
            else:
                proc = subprocess.Popen(
                    [exe, "--backend", "cuda", "-l", "high", "-q", "-o", str(big_out), str(big)],
                    env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                )
                time.sleep(0.01)
                proc.send_signal(signal.CTRL_BREAK_EVENT)
                proc.wait(timeout=15)
                assert not list(tmp.glob(".fulgur-*.tmp")), "Leaked staged temp file after CTRL_BREAK"
            # Worker stays responsive after client cancel
            check_out = tmp / "after_cancel.fg"
            run(["--backend", "cuda", "-l", "high", "-q", "-o", str(check_out), str(f2)], env=env)
            assert check_out.exists()

            # 9. Preset switch (lz -> fast -> high -> extreme -> decode -> high) after trim
            run(["daemon", "stop"], env=env)
            run(["daemon", "start", "--trim", "1", "--idle", "30"], env=env)
            run(["--backend", "cuda", "-l", "lz", "-q", "-o", str(tmp / "sw-lz.fg"), str(f2)], env=env)
            st = wait_until(is_trimmed, timeout=6.0, interval=0.1)
            assert st and st["trimmed"] is True, st
            for preset in ("fast", "high", "extreme", "high"):
                sw_fg = tmp / f"sw-{preset}.fg"
                sw_dec = tmp / f"sw-{preset}.dec"
                run(["--backend", "cuda", "-f", "-l", preset, "-q", "-o", str(sw_fg), str(f2)], env=env)
                run(["-d", "--backend", "cuda" if preset != "extreme" else "cpu", "-f", "-q", "-o", str(sw_dec), str(sw_fg)], env=env)
                assert sha256(sw_dec) == h2, preset

            # 10. Mid-job SIGKILL of worker (Outcome::Indeterminate): client MUST discard
            #     any tainted staged output, rewind input, retry directly, and emit exact output!
            big64 = tmp / "big64.bin"
            chunk_rep = pattern * ((4 << 20) // len(pattern))
            big64.write_bytes(chunk_rep * 16)
            h64 = sha256(big64)
            st = json.loads(run(["daemon", "status", "--json"], env=env).stdout)
            wpid = int(st["pid"])
            kill_out = tmp / "after_sigkill.fg"
            kproc = subprocess.Popen(
                [exe, "--backend", "cuda", "-f", "-l", "high", "-q", "-o", str(kill_out), str(big64)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            time.sleep(0.015)
            kill_pid(wpid)
            _, kerr = kproc.communicate(timeout=30)
            assert kproc.returncode == 0, kerr.decode("utf-8", errors="replace")
            assert not list(tmp.glob(".fulgur-*.tmp")), "Leaked temp file after worker kill"
            kill_dec = tmp / "after_sigkill.dec"
            run(["--no-daemon", "-d", "--backend", "cpu", "-q", "-o", str(kill_dec), str(kill_out)], env=env)
            assert sha256(kill_dec) == h64, "Transactional retry output mismatch after worker kill!"

            # 11. Stale endpoint recovery after hard worker termination
            sock_dir = xdg / "fulgur"
            sock_dir.mkdir(parents=True, exist_ok=True)
            run(["gpu", "warm", "--idle", "30"], env=env)
            st2 = json.loads(run(["gpu", "status", "--json"], env=env).stdout)
            kill_pid(int(st2["pid"]))
            time.sleep(0.15)
            run(["gpu", "warm", "--idle", "30"], env=env)
            st3 = json.loads(run(["gpu", "status", "--json"], env=env).stdout)
            assert st3["running"] is True, st3

            # 12. `fulgur gpu` subcommand ergonomics & validation (--idle/--trim rejected on status/stop)
            bad_idle = run(["gpu", "status", "--idle", "10"], env=env, check=False)
            assert bad_idle.returncode == 2, bad_idle
            bad_trim = run(["gpu", "stop", "--trim", "2"], env=env, check=False)
            assert bad_trim.returncode == 2, bad_trim
            run(["gpu", "stop"], env=env)
            assert run(["gpu", "status", "--json"], env=env, check=False).returncode == 1

            # 13. Unified transparent GPU session lifecycle (NO --daemon flag!):
            #     a) Small cold file stays on CPU and does NOT spawn a GPU session.
            run(["-l", "high", "-q", "-f", "-o", str(tmp / "cold_small.fg"), str(f2)], env=env)
            assert run(["gpu", "status", "--json"], env=env, check=False).returncode == 1, \
                "Small cold file should not spawn GPU session"

            #     b) --no-gpu-session and FULGUR_GPU_SESSION=0 opt out cleanly even on --backend cuda.
            run(["--no-gpu-session", "--backend", "cuda", "-l", "high", "-q", "-f",
                 "-o", str(tmp / "optout1.fg"), str(f2)], env=env)
            assert run(["gpu", "status", "--json"], env=env, check=False).returncode == 1
            # -T is process-local, even when session reuse is requested.
            limited = tmp / "limited.fg"
            run(["--gpu-session", "-T1", "--backend", "cuda", "-l", "high", "-q",
                 "-o", str(limited), str(f2)], env=env)
            assert run(["gpu", "status", "--json"], env=env, check=False).returncode == 1
            restored = tmp / "limited.dec"
            run(["-d", "--backend", "cpu", "-q", "-o", str(restored), str(limited)], env=env)
            assert sha256(restored) == h2
            opt_env = dict(env, FULGUR_GPU_SESSION="0")
            run(["--backend", "cuda", "-l", "high", "-q", "-f",
                 "-o", str(tmp / "optout2.fg"), str(f2)], env=opt_env)
            assert run(["gpu", "status", "--json"], env=env, check=False).returncode == 1

            #     c) Warm GPU session reuses the worker cleanly (explicit CUDA always
            #        uses the warm session; auto routes to CUDA whenever the GPU is
            #        profitable vs CPU and stays on CPU on entry-level GPUs).
            run(["gpu", "warm", "--trim", "5", "--idle", "30"], env=env)
            r_warm_explicit = run(["--json", "--backend", "cuda", "-l", "high", "-f",
                                   "-o", str(tmp / "warm2_cuda.fg"), str(f2)], env=env)
            j_warm_explicit = json.loads(r_warm_explicit.stdout)
            assert j_warm_explicit["backend"] == "cuda", j_warm_explicit
            r_warm2 = run(["--json", "-l", "high", "-f", "-o", str(tmp / "warm2.fg"), str(f2)], env=env)
            j_warm2 = json.loads(r_warm2.stdout)
            assert j_warm2["backend"] in ("cuda", "cpu"), j_warm2
            run(["-d", "--backend", "cpu", "-q", "-f", "-o", str(tmp / "warm2.dec"), str(tmp / "warm2.fg")], env=env)
            assert sha256(tmp / "warm2.dec") == sha256(f2)

            #        Warm GPU session direct-FD --rm preserves mode and mtime cleanly.
            rm_src = tmp / "warm_meta.sh"
            rm_src.write_bytes(pattern * ((1 << 20) // len(pattern)))
            h_rm = sha256(rm_src)
            old_mtime = 1718454896
            os.utime(rm_src, (old_mtime, old_mtime))
            if not IS_WIN:
                rm_src.chmod(0o751)
            run(["-q", "-l", "high", "--rm", str(rm_src)], env=env)
            rm_fg = tmp / "warm_meta.sh.fg"
            assert not rm_src.exists() and rm_fg.exists()
            if not IS_WIN:
                assert (rm_fg.stat().st_mode & 0o7777) == 0o751
            assert abs(rm_fg.stat().st_mtime - old_mtime) < 2.0
            run(["-q", "-d", "--backend", "cpu", "--rm", str(rm_fg)], env=env)
            assert rm_src.exists() and not rm_fg.exists()
            assert sha256(rm_src) == h_rm
            if not IS_WIN:
                assert (rm_src.stat().st_mode & 0o7777) == 0o751
            assert abs(rm_src.stat().st_mtime - old_mtime) < 2.0

            #        CI=true disables automatic GPU session spawning unless opted in.
            run(["gpu", "stop"], env=env)
            ci_env = dict(env)
            ci_env.pop("FULGUR_GPU_SESSION", None)
            ci_env.pop("FULGUR_DAEMON", None)
            ci_env["CI"] = "true"
            run(["-q", "-l", "high", "-f", "-o", str(tmp / "ci.fg"), str(f2)], env=ci_env)
            assert run(["gpu", "status", "--json"], env=ci_env, check=False).returncode == 1
            run(["gpu", "warm", "--trim", "5", "--idle", "30"], env=env)

            f8 = tmp / "eight.bin"
            f8.write_bytes(pattern * ((8 << 20) // len(pattern)))
            h8 = sha256(f8)
            r_warm = run(["--json", "-l", "high", "-f", "-o", str(tmp / "warm8.fg"), str(f8)], env=env)
            j_warm = json.loads(r_warm.stdout)
            assert j_warm["backend"] in ("cuda", "cpu"), j_warm
            run(["-d", "--backend", "cpu", "-q", "-f", "-o", str(tmp / "warm8.dec"), str(tmp / "warm8.fg")], env=env)
            assert sha256(tmp / "warm8.dec") == h8

            #        Pipe through warm GPU session (unknown size, uses pinned SHM + eventfd)
            p_warm = subprocess.run(
                [exe, "-l", "high", "-q", "-f", "-o", str(tmp / "warm_pipe.fg"), "-"],
                input=f8.read_bytes(), env=env, capture_output=True, check=True, timeout=30,
            )
            run(["-d", "--backend", "cpu", "-q", "-f", "-o", str(tmp / "warm_pipe.dec"), str(tmp / "warm_pipe.fg")], env=env)
            assert sha256(tmp / "warm_pipe.dec") == h8

            #        Mid-stream SIGKILL during warm auto compression falls back to CPU seamlessly!
            st_kill = json.loads(run(["gpu", "status", "--json"], env=env).stdout)
            shm_out = tmp / "shm_sigkill.fg"
            kproc2 = subprocess.Popen(
                [exe, "-f", "-l", "high", "-q", "-o", str(shm_out), str(big64)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            time.sleep(0.015)
            kill_pid(int(st_kill["pid"]))
            _, kerr2 = kproc2.communicate(timeout=30)
            assert kproc2.returncode == 0, kerr2.decode("utf-8", errors="replace")
            shm_dec = tmp / "shm_sigkill.dec"
            run(["--no-gpu-session", "-d", "--backend", "cpu", "-q", "-o", str(shm_dec), str(shm_out)], env=env)
            assert sha256(shm_dec) == h64, "Mid-stream SHM SIGKILL fallback mismatch!"

            print("cli_daemon: all lifecycle, parity, concurrency, FD-leak, trim, idle-exit, SIGKILL retry, SHM session, and cancel checks passed.")
            return 0
        finally:
            run(["gpu", "stop"], env=env, check=False)


if __name__ == "__main__":
    raise SystemExit(main())
