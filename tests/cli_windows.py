"""Native Windows edge-case, Unicode, long-path, large-file, resource-limit, and interruption tests."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time

if not __debug__:
    sys.exit("Windows edge-case validation requires Python assertions. Disable -O and PYTHONOPTIMIZE.")
if os.name != "nt":
    sys.exit(0)

EXE = Path(sys.argv[1]).resolve()
HAS_CUDA = len(sys.argv) > 2 and sys.argv[2] == "1"


def run(*args, data=None, env=None, expected=0, timeout=120, cwd=None):
    p = subprocess.run([str(EXE), *map(str, args)], input=data, env=env, cwd=cwd,
                       capture_output=True, timeout=timeout)
    assert p.returncode == expected, (args, p.returncode, p.stderr[:1024])
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def test_unicode_paths(root: Path, env: dict) -> None:
    u_dir = root / "unicode_日本語_кириллица_🚀"
    u_dir.mkdir()
    names = [
        "café_naïve.txt",
        "日本語データ.bin",
        "архив_данных.dat",
        "بيانات_اختبار.txt",
        "rocket_🚀_emoji.bin",
        "spaces & (parens) [1].txt",
    ]
    payloads = {}
    for idx, name in enumerate(names):
        data = (f"Fulgur Windows Unicode payload #{idx}: {name}\n".encode("utf-8") * 512)
        p = u_dir / name
        p.write_bytes(data)
        payloads[name] = data

    # Single-file compress, --info --json, decompress, and --verify --rm on every Unicode name.
    for name, data in payloads.items():
        src = u_dir / name
        fg = u_dir / (name + ".fg")
        rec = u_dir / ("rec_" + name)
        run("--backend", "cpu", "-l", "high", "-q", src, env=env)
        assert fg.is_file()
        info = json.loads(run("--info", "--json", fg, env=env).stdout.decode("utf-8"))
        assert info["format"] == "FULG" and info["decoded_bytes"] == len(data), info
        run("-d", "-q", "-o", rec, fg, env=env)
        assert rec.read_bytes() == data
        rec.unlink()
        fg.unlink()

    # Directory archive (-a / --list --json / -x) with all Unicode names.
    ar = root / "архив_日本語_🚀.tar.fg"
    run("--backend", "cpu", "-a", "--verify", "-q", "-o", ar, u_dir, env=env)
    listed = json.loads(run("--list", "--json", ar, env=env).stdout.decode("utf-8"))
    assert listed["total_members"] == len(names) + 1, listed
    ext = root / "извлечено_展開"
    run("-x", "-q", "-o", ext, ar, env=env)
    for name, data in payloads.items():
        restored = ext / u_dir.name / name
        assert restored.read_bytes() == data, name

    # Recursive (-r) + --verify --rm on a copy.
    rcopy = root / "rec_unicode_🚀"
    rcopy.mkdir()
    for name, data in payloads.items():
        (rcopy / name).write_bytes(data)
    run("--backend", "cpu", "-r", "--verify", "--rm", "-q", rcopy, env=env)
    for name, data in payloads.items():
        assert not (rcopy / name).exists()
        fg = rcopy / (name + ".fg")
        assert fg.is_file()
        assert run("-d", "-c", fg, env=env).stdout == data

    # Warm CUDA GPU session with Unicode path when CUDA is available.
    if HAS_CUDA:
        probe = run("--backend", "cuda", "-c", u_dir / names[0], env=env, expected=0)
        assert run("-d", "-c", "-", data=probe.stdout, env=env).stdout == payloads[names[0]]
        cuda_fg = u_dir / "日本語_cuda_🚀.fg"
        cuda_dec = u_dir / "日本語_cuda_🚀.dec"
        run("--backend", "cuda", "-l", "high", "-q", "-o", cuda_fg, u_dir / names[4], env=env)
        run("-d", "--backend", "cuda", "-q", "-o", cuda_dec, cuda_fg, env=env)
        assert cuda_dec.read_bytes() == payloads[names[4]]
        run("gpu", "stop", env=env, expected=0)


def test_long_paths(root: Path, env: dict) -> None:
    # Build a path strictly longer than Windows MAX_PATH (260 chars).
    cur = root / "lp"
    cur.mkdir()
    for i in range(10):
        cur = cur / f"nested_directory_segment_{i:02d}_0123456789abcdef"
        cur.mkdir()
    src = cur / "deep_file_payload.bin"
    assert len(str(src)) > 290, len(str(src))
    data = b"Fulgur long-path test payload 0123456789\n" * 1024
    src.write_bytes(data)
    fg = cur / "deep_file_payload.bin.fg"
    dec = cur / "deep_restored.bin"
    run("--backend", "cpu", "-l", "high", "--verify", "-q", src, env=env)
    assert fg.is_file()
    run("-d", "-q", "-o", dec, fg, env=env)
    assert dec.read_bytes() == data


def test_readonly_and_filesystem_semantics(root: Path, env: dict) -> None:
    src = root / "ro_src.bin"
    data = b"readonly replacement test\n" * 512
    src.write_bytes(data)
    target = root / "ro_target.fg"
    target.write_bytes(b"existing-readonly-content")
    os.chmod(target, stat.S_IREAD)
    try:
        # Without -f, must refuse and preserve existing file.
        run("--backend", "cpu", "-o", target, src, env=env, expected=1)
        assert target.read_bytes() == b"existing-readonly-content"
        # With -f, must replace read-only destination cleanly (POSIX parity).
        run("--backend", "cpu", "-f", "-q", "-o", target, src, env=env)
        assert run("-d", "-c", target, env=env).stdout == data
    finally:
        if target.exists():
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)

    # Timestamp preservation on --rm and --sync.
    ts_src = root / "timestamp_src.bin"
    ts_src.write_bytes(data)
    old_mtime = 1700000000
    os.utime(ts_src, (old_mtime, old_mtime))
    run("--backend", "cpu", "--sync", "--rm", "-q", ts_src, env=env)
    ts_fg = root / "timestamp_src.bin.fg"
    assert not ts_src.exists() and ts_fg.is_file()
    assert abs(ts_fg.stat().st_mtime - old_mtime) < 2.0
    run("-d", "--sync", "--rm", "-q", ts_fg, env=env)
    assert ts_src.is_file() and not ts_fg.exists()
    assert ts_src.read_bytes() == data
    assert abs(ts_src.stat().st_mtime - old_mtime) < 2.0


def test_resource_limits_and_affinity(root: Path, env: dict) -> None:
    src = root / "res.bin"
    data = (b"resource limit test block 0123456789abcdef\n" * 4096)
    src.write_bytes(data)
    fg = root / "res.fg"
    dec = root / "res.dec"
    # -T, --memlimit, --vram-limit
    extra = ["--vram-limit", "512M"] if HAS_CUDA else []
    run("--backend", "cpu", "-T", "2", "--memlimit", "128M", *extra, "-f", "-q", "-o", fg, src, env=env)
    run("-d", "-T", "2", "--memlimit", "128M", "-f", "-q", "-o", dec, fg, env=env)
    assert dec.read_bytes() == data

    # Malformed env limits must fail with exit code 2.
    bad_env = dict(env, FULGUR_MEMLIMIT="not-a-size")
    run("--backend", "cpu", "-c", src, env=bad_env, expected=2)

    # Windows process affinity mask honored in fulgur bench --json (available CPUs).
    kernel32 = ct.WinDLL("kernel32", use_last_error=True)
    proc_mask = ct.c_size_t(0)
    sys_mask = ct.c_size_t(0)
    h_self = kernel32.GetCurrentProcess()
    if kernel32.GetProcessAffinityMask(h_self, ct.byref(proc_mask), ct.byref(sys_mask)):
        # Restrict child to 2 logical CPUs if available.
        bits = [i for i in range(64) if (proc_mask.value >> i) & 1]
        if len(bits) >= 2:
            narrow = (1 << bits[0]) | (1 << bits[1])
            if kernel32.SetProcessAffinityMask(h_self, ct.c_size_t(narrow)):
                try:
                    b = json.loads(run("bench", "--backend", "cpu", "--duration", "1", "-l", "lz", "--json", env=env).stdout)
                    assert b["system"]["available_threads"] == 2, b["system"]
                finally:
                    kernel32.SetProcessAffinityMask(h_self, proc_mask)


def test_interruption_cleanup(root: Path, env: dict) -> None:
    # Build a 48 MiB non-trivial file so CPU high takes >100 ms and CTRL_BREAK interrupts cleanly.
    src = root / "interrupt.bin"
    raw = hashlib.shake_128(b"win-interrupt-seed").digest(1 << 20)
    src.write_bytes(raw * 48)
    out = root / "interrupt.fg"
    proc = subprocess.Popen(
        [str(EXE), "--backend", "cpu", "-T", "1", "-l", "high", "--rm", "-q", "-o", str(out), str(src)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    time.sleep(0.05)
    proc.send_signal(signal.CTRL_BREAK_EVENT)
    proc.communicate(timeout=20)
    assert src.is_file(), "Source must NEVER be removed on interruption!"
    assert not list(root.glob(".fulgur-*.tmp")), "Leaked staged temp file after CTRL_BREAK!"


def test_large_file_over_4gib(root: Path, env: dict) -> None:
    # Exercise > 4 GiB (UINT32_MAX + ~100 MiB) to prove zero 32-bit size/offset truncation!
    # Use highly compressible patterned data so compress + verify finishes in ~3-5 seconds.
    large = root / "over4gib.bin"
    block = (b"Fulgur 64-bit large-file integrity block 0123456789ABCDEF!\n" * 18000)[: (1 << 20)]
    target_mib = 4160  # 4.0625 GiB (> 4,294,967,295 bytes)
    expected_bytes = target_mib * (1 << 20)
    h_orig = hashlib.sha256()
    with large.open("wb") as f:
        for i in range(target_mib):
            # Vary 8 bytes per MiB so records are non-identical yet super compressible.
            tag = i.to_bytes(8, "little")
            chunk = tag + block[8:]
            f.write(chunk)
            h_orig.update(chunk)
    orig_digest = h_orig.hexdigest()
    assert large.stat().st_size == expected_bytes

    backends = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]
    for backend in backends:
        fg = root / f"over4gib_{backend}.fg"
        run("--no-gpu-session", "--backend", backend, "-l", "lz", "-q", "-o", fg, large, env=env, timeout=180)
        info = json.loads(run("--info", "--json", fg, env=env).stdout.decode("utf-8"))
        assert info["decoded_bytes"] == expected_bytes, (backend, info)
        assert info["checked"] is True, (backend, info)
        # Stream-verify every restored byte through stdout pipe (avoids writing a second 4.1 GiB file).
        h_rec = hashlib.sha256()
        total = 0
        with subprocess.Popen([str(EXE), "-d", "-c", "--backend", "cpu", "-q", str(fg)],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as dec:
            while buf := dec.stdout.read(1 << 20):
                h_rec.update(buf)
                total += len(buf)
            rc = dec.wait(timeout=180)
            err = dec.stderr.read()
            assert rc == 0, (backend, rc, err)
        assert total == expected_bytes, (backend, total, expected_bytes)
        assert h_rec.hexdigest() == orig_digest, f"SHA-256 mismatch on >4 GiB {backend} roundtrip!"
        fg.unlink()
    large.unlink()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="fg-win-") as td:
        root = Path(td)
        rt = root / "rt"
        rt.mkdir()
        env = dict(os.environ, XDG_RUNTIME_DIR=str(rt), NO_COLOR="1")
        test_unicode_paths(root, env)
        test_long_paths(root, env)
        test_readonly_and_filesystem_semantics(root, env)
        test_resource_limits_and_affinity(root, env)
        test_interruption_cleanup(root, env)
        if os.environ.get("FULGUR_TEST_LARGE_4GB", "1") == "1":
            test_large_file_over_4gib(root, env)
    print("cli_windows: Unicode, long-path (>290 chars), read-only -f, timestamps, affinity, CTRL_BREAK, and >4 GiB roundtrips PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
