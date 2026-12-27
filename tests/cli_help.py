"""Check compiled capabilities without initializing a device or starting a benchmark."""
import json
import os
import subprocess
import sys

exe = sys.argv[1]
cuda, decoder, bwt = (flag == "1" for flag in sys.argv[2:])


def help_text(*args, env=None):
    result = subprocess.run([exe, *args], check=True, capture_output=True, timeout=5, env=env)
    assert not result.stderr, result.stderr
    return result.stdout


assert help_text("-V") == help_text("--version")
main = help_text("--help")
assert b"Presets (-l, --level)" in main and b"Examples" in main
assert b"--verify" in main and b"--color" in main
assert b"--no-stream-checksum" in main and b"--stream-checksum" not in main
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
                                    env={**os.environ, "TERM": "xterm", "NO_COLOR": "",
                                         "FULGUR_ASCII": "1", **changes})
            output = b""
            while len(output.replace(b"\r", b"")) < len(main):
                assert select.select([master], [], [], 5)[0]
                output += os.read(master, 8192)
            assert proc.wait(timeout=5) == 0 and output.replace(b"\r", b"") == main
    finally:
        os.close(master)
        os.close(slave)
assert b"lz" in main and b"fast" in main and b"high" in main and b"extreme" in main
assert b"max-ratio" not in main and b"balanced" not in main
assert (b"GPU-native lossless compression" in main) == cuda
assert (b"CPU build" in main) == (not cuda)
assert (b"auto (default), cpu or cuda" in main) == cuda
assert (b"auto (default) or cpu" in main) == (not cuda)
assert (b"--device" in main) == cuda
assert (b"(CPU encode in this build)" in main) == (cuda and not bwt)
assert b"-V, --version" in main and b"-o, --output PATH" in main
assert b"--jsonl" in main and b"--progress WHEN" in main
if (sys.platform.startswith("linux") or sys.platform == "win32") and cuda:
    assert b"fulgur gpu status|stop|warm" in main
    assert b"--no-gpu-session" in main

ver_v = help_text("-V", "-v")
assert ver_v.startswith(help_text("-V"))
assert (b"cuda             yes" in ver_v) == cuda
assert (b"cuda device API  yes" in ver_v) == decoder
assert (b"cuda extreme     yes" in ver_v) == bwt
ver_json = json.loads(help_text("-V", "--json"))
assert ver_json["version"] == help_text("-V").decode().strip().split()[-1]
assert ver_json["features"]["cpu"] is True
assert ver_json["features"]["cuda"] is cuda
assert ver_json["features"]["cuda_device_api"] is decoder
assert ver_json["features"]["cuda_extreme"] is bwt

bench = help_text("bench", "--help")
assert b"Usage: fulgur bench" in bench
assert b"--color MODE" in bench and b"--name=value" in bench
assert b"-q, --quiet" in bench and b"--cold" in bench and b"--warm" in bench
assert b"fast, high, extreme or lz" in bench
assert b"max-ratio" not in bench and b"balanced" not in bench
assert b"Extreme (180 s)" in bench
assert (b"--device" in bench) == cuda
assert (b"auto|cpu|cuda" in bench) == cuda
assert (b"extreme requires the CPU in this build" in bench) == (cuda and not bwt)
for alias in ("bench", "-b", "--benchmark"):
    assert help_text(alias, "--backend", "cpu", "-h") == bench
