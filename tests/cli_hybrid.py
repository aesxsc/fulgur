"""Exercise adaptive in-process hybrid CPU->GPU CLI execution and folder workflows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time


if not __debug__:
    sys.exit("Hybrid CLI validation requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
parser.add_argument("exe", type=Path)
parser.add_argument("device_api", nargs="?", choices=("0", "1"), default="1")
args = parser.parse_args()
EXE = args.exe.resolve()
os.environ.pop("FULGUR_AUTO_LIMIT_MIB", None)


def call(*cli_args, data=None, check=True, env=None):
    return subprocess.run([str(EXE), *cli_args], input=data, capture_output=True, check=check, env=env)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def make_compressible_payload(size: int, seed: int = 2026) -> bytes:
    # Realistic mixed-entropy payload (~55-65% ratio, unique per 256 KiB block)
    # so single-thread CPU LZ/rANS runs at realistic throughput rather than RLE shortcuts.
    import random
    rng = random.Random(seed)
    vocab = [rng.randbytes(8) for _ in range(4096)]
    block_len = min(size, 256 << 10)
    unit = b"".join(vocab[rng.randrange(4096)] for _ in range((block_len + 7) // 8))[:block_len]
    if size <= len(unit):
        return unit[:size]
    out = bytearray()
    while len(out) < size:
        head = rng.randbytes(min(65536, len(unit)))
        out.extend(head)
        out.extend(unit[len(head):])
    return bytes(out[:size])


version_info = json.loads(call("-V", "--json").stdout)
has_archives = bool(version_info.get("features", {}).get("archives", False))

# Check whether a CUDA GPU is available in this environment.
with tempfile.TemporaryDirectory() as probe_dir:
    probe_in = Path(probe_dir) / "probe.bin"
    probe_in.write_bytes(b"probe" * 1024)
    probe_res = call("--no-gpu-session", "--backend", "cuda", "-c", probe_in, check=False)
    if probe_res.returncode == 0:
        has_gpu = True
    else:
        err_low = probe_res.stderr.decode("utf-8", errors="replace").lower()
        if any(tok in err_low for tok in ("no cuda", "no device", "unavailable", "driver", "gpu error")):
            has_gpu = False
        else:
            raise AssertionError(f"Unexpected CUDA probe failure ({probe_res.returncode}): {err_low}")

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)

    # 1. Small file stays on CPU without booting CUDA and produces v10 checked stream.
    small = root / "small.bin"
    small_data = make_compressible_payload(2 << 20)
    small.write_bytes(small_data)
    small_fg = root / "small.fg"
    res = call("--no-gpu-session", "--json", "-l", "high", "-o", small_fg, small)
    rep = json.loads(res.stdout)
    assert rep["backend"] == "cpu", rep
    info = json.loads(call("--info", "--json", small_fg).stdout)
    assert info["format"] == "FULG" and info["version"] == 10 and info["checked"], info
    assert call("--no-gpu-session", "-d", "-c", small_fg).stdout == small_data

    # 2. Small directory archive (-a) finishes immediately on CPU without GPU init stall.
    if has_archives:
        small_dir = root / "small_dir"
        small_dir.mkdir()
        for i in range(12):
            (small_dir / f"f_{i:02d}.txt").write_bytes(make_compressible_payload(128 << 10))
        small_ar = root / "small_dir.tar.fg"
        ar_res = call("--no-gpu-session", "--json", "--verify", "-a", "-o", small_ar, small_dir)
        ar_rep = json.loads(ar_res.stdout)
        assert ar_rep["backend"] == "cpu" and ar_rep["members"] == 13, ar_rep
        ext_dir = root / "ext_small"
        call("--no-gpu-session", "-x", "-o", ext_dir, small_ar)
        for i in range(12):
            assert (ext_dir / "small_dir" / f"f_{i:02d}.txt").read_bytes() == (small_dir / f"f_{i:02d}.txt").read_bytes()

    # 2b. Empty and boundary sizes (0, 256 KiB +- 1, 8 MiB +- 1) across lz/fast/high.
    boundary_base = make_compressible_payload((8 << 20) + 1)
    for bsz in (0, (256 << 10) - 1, (256 << 10) + 1, (8 << 20) - 1, 8 << 20, (8 << 20) + 1):
        bpath = root / f"bound_{bsz}.bin"
        bdata = boundary_base[:bsz]
        bpath.write_bytes(bdata)
        bsha = sha256_bytes(bdata)
        for preset in ("lz", "fast", "high"):
            bfg = root / f"bound_{bsz}_{preset}.fg"
            call("--no-gpu-session", "-f", "-q", "-l", preset, "-o", bfg, bpath)
            bdec = root / f"bound_{bsz}_{preset}.dec"
            call("--no-gpu-session", "-f", "-q", "-d", "--backend", "cpu", "-o", bdec, bfg)
            assert sha256_file(bdec) == bsha, (bsz, preset)
            bfg.unlink()
            bdec.unlink()
        bpath.unlink()

    # 2c. Short-read stdin pipe (4 KiB chunks) decodes bit-exact.
    short_payload = make_compressible_payload((9 << 20) + 123)
    short_fg = root / "short_pipe.fg"
    proc = subprocess.Popen(
        [str(EXE), "--no-gpu-session", "-f", "-q", "-l", "high", "-o", str(short_fg), "-"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    def drip_writer():
        assert proc.stdin is not None
        mv = memoryview(short_payload)
        for off in range(0, len(mv), 4096):
            proc.stdin.write(mv[off:off + 4096])
            proc.stdin.flush()
        proc.stdin.close()
    t = threading.Thread(target=drip_writer)
    t.start()
    t.join(timeout=30)
    assert not t.is_alive(), "drip_writer stalled"
    proc.wait(timeout=30)
    err = proc.stderr.read() if proc.stderr else b""
    assert proc.returncode == 0, err.decode("utf-8", errors="replace")
    short_dec = root / "short_pipe.dec"
    call("--no-gpu-session", "-f", "-q", "-d", "--backend", "cpu", "-o", short_dec, short_fg)
    assert sha256_file(short_dec) == sha256_bytes(short_payload)
    short_fg.unlink()
    short_dec.unlink()

    if has_gpu:
        # Restrict CPU threads to 1 so 48-64 MiB reliably triggers mid-stream
        # CPU->GPU handoff quickly (< 1 s) even on 32-thread workstations.
        saved_affinity = None
        saved_fg_threads = os.environ.get("FULGUR_THREADS")
        if sys.platform == "linux" and hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
            saved_affinity = os.sched_getaffinity(0)
            if len(saved_affinity) > 1:
                os.sched_setaffinity(0, sorted(saved_affinity)[:1])
        else:
            os.environ["FULGUR_THREADS"] = "1"
        try:
            payload = make_compressible_payload(64 << 20)
            payload_sha = sha256_bytes(payload)
            big = root / "big.bin"
            big.write_bytes(payload)

            # 3. Hybrid single-file across lz, fast, and high + CPU & GPU decode!
            fast_payload = payload + payload + payload[: 32 << 20]  # 160 MiB so 1-core LZ (> 340 ms) always hands off
            fast_sha = sha256_bytes(fast_payload)
            big_fast = root / "big_fast.bin"
            big_fast.write_bytes(fast_payload)
            for preset, exp_ver, src_p, exp_sha in (
                ("lz", 7, big_fast, fast_sha),
                ("fast", 17, big_fast, fast_sha),
                ("high", 19, big, payload_sha),
            ):
                fg_out = root / f"big_{preset}.fg"
                r = call("--no-gpu-session", "--json", "-f", "-l", preset, "-o", fg_out, src_p)
                j = json.loads(r.stdout)
                assert j["backend"] == "cuda", (preset, j)
                info = json.loads(call("--info", "--json", fg_out).stdout)
                assert info["format"] == "FULG" and info["version"] == exp_ver and info["checked"], (preset, info)
                dec_cpu = root / f"dec_cpu_{preset}.bin"
                call("--no-gpu-session", "-f", "-d", "--backend", "cpu", "-o", dec_cpu, fg_out)
                assert sha256_file(dec_cpu) == exp_sha, f"CPU decode mismatch on {preset}"
                dec_cpu.unlink()
                if args.device_api == "1":
                    dec_gpu = root / f"dec_gpu_{preset}.bin"
                    call("--no-gpu-session", "-f", "-d", "--backend", "cuda", "-o", dec_gpu, fg_out)
                    assert sha256_file(dec_gpu) == exp_sha, f"GPU decode mismatch on {preset}"
                    dec_gpu.unlink()
                fg_out.unlink()
            big_fast.unlink()

            # 4. Unknown-size stdin pipe transitions mid-stream to GPU and decodes bit-exact.
            pipe_fg = root / "pipe.fg"
            r = call("--no-gpu-session", "--json", "-f", "-l", "high", "-o", pipe_fg, "-", data=fast_payload)
            j = json.loads(r.stdout)
            assert j["backend"] == "cuda", j
            dec_pipe = root / "dec_pipe.bin"
            call("--no-gpu-session", "-f", "-d", "--backend", "cpu", "-o", dec_pipe, pipe_fg)
            assert sha256_file(dec_pipe) == fast_sha
            dec_pipe.unlink()
            pipe_fg.unlink()

            # 5. --verify + --rm with hybrid execution and overlapped GPU teardown.
            rm_src = root / "rm_target.bin"
            rm_src.write_bytes(payload)
            rm_fg = root / "rm_target.bin.fg"
            r = call("--no-gpu-session", "--json", "--verify", "--rm", "-l", "high", rm_src)
            j = json.loads(r.stdout)
            assert j["backend"] == "cuda" and not rm_src.exists() and rm_fg.exists(), j
            rm_fg.unlink()

            # 6. Large directory archive (-a) streams directly through hybrid without 8 MiB stall.
            if has_archives:
                big_dir = root / "big_dir"
                big_dir.mkdir()
                chunk4 = make_compressible_payload(4 << 20)
                for i in range(12):
                    (big_dir / f"part_{i:02d}.dat").write_bytes(chunk4)
                big_ar = root / "big_dir.tar.fg"
                r = call("--no-gpu-session", "--json", "--verify", "-a", "-o", big_ar, big_dir)
                j = json.loads(r.stdout)
                assert j["backend"] == "cuda" and j["members"] == 13, j
                ext_big = root / "ext_big"
                call("--no-gpu-session", "-x", "-o", ext_big, big_ar)
                for i in range(12):
                    assert sha256_file(ext_big / "big_dir" / f"part_{i:02d}.dat") == sha256_bytes(chunk4)
                big_ar.unlink()
            else:
                chunk4 = make_compressible_payload(4 << 20)

            # 7. Recursive folder (-r): single CUDA init, mixes tiny CPU files + medium GPU files.
            rec_dir = root / "rec_dir"
            rec_dir.mkdir()
            tiny_data = make_compressible_payload(8 << 10)
            for i in range(8):
                (rec_dir / f"tiny_{i:02d}.txt").write_bytes(tiny_data)
            for i in range(20):
                (rec_dir / f"med_{i:02d}.dat").write_bytes(chunk4)
            r = call("--no-gpu-session", "--json", "-r", "-f", rec_dir)
            recs = json.loads(r.stdout)
            assert len(recs) == 28, len(recs)
            assert any(item["backend"] == "cuda" for item in recs), recs
            for i in range(8):
                out_f = rec_dir / f"tiny_{i:02d}.txt.fg"
                assert call("--no-gpu-session", "-d", "-c", out_f).stdout == tiny_data
            for i in range(20):
                out_f = rec_dir / f"med_{i:02d}.dat.fg"
                dec_m = root / "dec_m.bin"
                call("--no-gpu-session", "-f", "-d", "-o", dec_m, out_f)
                assert sha256_file(dec_m) == sha256_bytes(chunk4)
                dec_m.unlink()

            # 8. Graceful CPU fallback when CUDA is unavailable under hybrid mode.
            if sys.platform in ("linux", "win32"):
                no_gpu_env = os.environ.copy()
                no_gpu_env["CUDA_VISIBLE_DEVICES"] = "-1" if sys.platform == "win32" else ""
                fb_fg = root / "fallback.fg"
                r = call("--no-gpu-session", "--json", "-f", "-l", "high", "-o", fb_fg, big, env=no_gpu_env)
                j = json.loads(r.stdout)
                assert j["backend"] == "cpu", j
                dec_fb = root / "dec_fb.bin"
                call("--no-gpu-session", "-f", "-d", "-o", dec_fb, fb_fg, env=no_gpu_env)
                assert sha256_file(dec_fb) == payload_sha
                dec_fb.unlink()
                fb_fg.unlink()

            # 9. SIGINT mid-hybrid leaves no leaked staged temp files.
            if sys.platform == "linux":
                int_out = root / "sigint.fg"
                iproc = subprocess.Popen(
                    [str(EXE), "--no-gpu-session", "-f", "-q", "-l", "high", "-o", str(int_out), str(big)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                time.sleep(0.05)
                iproc.send_signal(signal.SIGINT)
                iproc.wait(timeout=15)
                assert not list(root.glob(".fulgur-*.tmp")), "Leaked temp file after SIGINT"

            # 10. Mixed recursive folder where final file fails (unreadable) still cleans up safely.
            if sys.platform == "linux" and os.geteuid() != 0:
                fail_dir = root / "fail_rec"
                fail_dir.mkdir()
                (fail_dir / "a_small.txt").write_bytes(tiny_data)
                (fail_dir / "b_large.dat").write_bytes(chunk4)
                bad_f = fail_dir / "z_unreadable.dat"
                bad_f.write_bytes(chunk4)
                bad_f.chmod(0o000)
                try:
                    fr = call("--no-gpu-session", "-r", "-f", "-q", fail_dir, check=False)
                    assert fr.returncode != 0
                    assert not list(fail_dir.glob(".fulgur-*.tmp"))
                    assert call("--no-gpu-session", "-d", "-c", fail_dir / "a_small.txt.fg").stdout == tiny_data
                finally:
                    bad_f.chmod(0o644)
        finally:
            if saved_affinity is not None:
                os.sched_setaffinity(0, saved_affinity)
            if saved_fg_threads is None:
                os.environ.pop("FULGUR_THREADS", None)
            else:
                os.environ["FULGUR_THREADS"] = saved_fg_threads
