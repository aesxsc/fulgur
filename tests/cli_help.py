"""Check compiled capabilities without initializing a device or starting a benchmark."""
import os
import subprocess
import sys

exe = sys.argv[1]
cuda, decoder, bwt = (flag == "1" for flag in sys.argv[2:])


def help_text(*args):
    result = subprocess.run([exe, *args], check=True, capture_output=True, timeout=5)
    assert not result.stderr, result.stderr
    return result.stdout


assert help_text("-V") == help_text("--version")
main = help_text("--help")
assert b"--verify" in main and b"--color" in main
assert b"\x1b[" not in main and b"\x1b[" in help_text("--help", "--color=always")
assert main == help_text("--color", "never", "-h") == help_text("--color=always", "-qh")
assert main == help_text("--json", "--color=always", "-h")
assert help_text("--color=always", "-V").splitlines() == [help_text("-V").strip()]
if os.name == "posix" and not exe.lower().endswith(".exe"):
    import select
    master, slave = os.openpty()
    try:
        for changes in ({"NO_COLOR": "1"}, {"TERM": "dumb"}):
            proc = subprocess.Popen([exe, "-h"], stdout=slave,
                                    env={**os.environ, "TERM": "xterm", "NO_COLOR": "", **changes})
            output = b""
            while len(output.replace(b"\r", b"")) < len(main):
                assert select.select([master], [], [], 5)[0]
                output += os.read(master, 8192)
            assert proc.wait(timeout=5) == 0 and output.replace(b"\r", b"") == main
    finally:
        os.close(master)
        os.close(slave)
assert b"fast, balanced, high (default), max-ratio, or extreme" in main
assert b"-V, --version" in main and b"-o, --output PATH" in main
assert b"--stream-checksum" in main and b"--no-stream-checksum" in main
bench = help_text("bench", "--help")
assert b"Usage: fulgur bench" in bench
assert (b"Restore on the CPU or GPU" in main) == decoder
assert (b"auto (default), cpu, or cuda" in main) == cuda
assert (b"auto|cpu|cuda" in bench) == cuda
for output in (main, bench):
    assert (b"--device" in output) == cuda
    assert b"--name=value" in output
    assert b"max-ratio" in output and b"extreme" in output and b"--preset" in output
    assert (b"max-ratio and extreme require the CPU" in output) == (cuda and not bwt)
for alias in ("bench", "-b", "--benchmark"):
    assert help_text(alias, "--backend", "cpu", "-h") == bench
