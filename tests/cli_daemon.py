"""Verify the per-user Linux resident CUDA worker lifecycle, correctness, concurrency, and safety."""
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


def run(args, env=None, check=True, timeout=30):
    return subprocess.run([exe, *args], env=env, capture_output=True, text=True, check=check, timeout=timeout)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    avail = subprocess.run([probe], capture_output=True)
    if avail.returncode != 0:
        print("CUDA unavailable on this host; skipping cli_daemon test.")
        return 0

    with tempfile.TemporaryDirectory(prefix="fg-daemon-test-") as td:
        tmp = Path(td)
        xdg = tmp / "runtime"
        xdg.mkdir(mode=0o700)
        env = dict(os.environ, XDG_RUNTIME_DIR=str(xdg))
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

            # 3. Verify bit-identical output against --no-daemon across fast/balanced/high
            for preset in ("fast", "balanced", "high"):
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

            # 5. Concurrent clients: worker handles one, others receive BUSY and fall back cleanly
            def compress_one(idx: int) -> None:
                o = tmp / f"conc-{idx}.fg"
                rec = tmp / f"conc-{idx}.bin"
                run(["--backend", "cuda", "-l", "high", "-q", "-o", str(o), str(f2)], env=env)
                run(["-d", "--backend", "cpu", "-q", "-o", str(rec), str(o)], env=env)
                assert sha256(rec) == h2

            with ThreadPoolExecutor(max_workers=4) as pool:
                for fut in [pool.submit(compress_one, i) for i in range(4)]:
                    fut.result()

            # 6. Pipeline FD-leak regression: auto-spawning inside a shell pipe must NOT hang!
            run(["daemon", "stop"], env=env)
            pipe_out = tmp / "pipe.fg"
            pipe_rec = tmp / "pipe.bin"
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
            time.sleep(1.5)
            st = json.loads(run(["daemon", "status", "--json"], env=env).stdout)
            assert st["running"] is True and st["trimmed"] is True, st
            # Still works after trim
            run(["--backend", "cuda", "-l", "high", "-q", "-o", str(tmp / "t2.fg"), str(f2)], env=env)
            assert (tmp / "t1.fg").read_bytes() == (tmp / "t2.fg").read_bytes()
            # Wait for idle exit
            time.sleep(3.8)
            st_after = run(["daemon", "status", "--json"], env=env, check=False)
            assert st_after.returncode == 1, st_after.stdout
            assert not list((xdg / "fulgur").glob("*.sock")), "Stale socket remained after idle exit"

            # 8. SIGINT cancellation leaves no staged temp file and keeps worker healthy
            run(["daemon", "start", "--trim", "5", "--idle", "30"], env=env)
            big = tmp / "big.bin"
            big.write_bytes(os.urandom(32 << 20))
            big_out = tmp / "big.fg"
            proc = subprocess.Popen([exe, "--backend", "cuda", "-l", "high", "-q", "-o", str(big_out), str(big)], env=env)
            time.sleep(0.01)
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=15)
            assert not list(tmp.glob(".fulgur-*.tmp")), "Leaked staged temp file after SIGINT"
            # Worker stays responsive after client cancel
            check_out = tmp / "after_cancel.fg"
            run(["--backend", "cuda", "-l", "high", "-q", "-o", str(check_out), str(f2)], env=env)
            assert check_out.exists()

            print("cli_daemon: all lifecycle, parity, concurrency, FD-leak, trim, idle-exit, and cancel checks passed.")
            return 0
        finally:
            run(["daemon", "stop"], env=env, check=False)


if __name__ == "__main__":
    raise SystemExit(main())
