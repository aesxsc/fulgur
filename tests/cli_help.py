"""Check compiled capabilities without initializing a device or starting a benchmark."""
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
