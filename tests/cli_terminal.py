"""PTY-driven terminal presentation and CLI contract checks."""
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pty
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import time
from types import SimpleNamespace

if not __debug__:
    sys.exit("Terminal validation requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

EXE = Path(sys.argv[1]).resolve()
ROOT = Path(__file__).resolve().parents[1]
ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]")
SGR = re.compile(rb"\x1b\[[0-9;]*m")
GLYPHS = (
    "\u2713", "\u2717", "\u2192", "\u00b7", "\u2501", "\u2500", "\u2026",
    "\u2823", "\u280b", "\u2819", "\u2839", "\u2838", "\u283c", "\u2834",
    "\u2826", "\u2827", "\u2807", "\u280f", "\u00d7",
)


def base_env(**updates):
    env = dict(os.environ)
    for key in ("NO_COLOR", "CLICOLOR_FORCE", "FORCE_COLOR", "COLORTERM",
                "FULGUR_ASCII", "COLUMNS", "LC_ALL", "LANG", "TERM"):
        env.pop(key, None)
    env["LANG"] = "C.UTF-8"
    env["TERM"] = "xterm-256color"
    env.update({key: value for key, value in updates.items() if value is not None})
    return env


def run(args, *, input_data=None, env=None, cwd=None, status=0, timeout=60):
    result = subprocess.run([str(EXE), *map(str, args)], input=input_data, cwd=cwd,
                            env=env or base_env(), capture_output=True, timeout=timeout)
    assert result.returncode == status, (args, result.returncode, result.stderr[:2048])
    return result


def assert_machine_clean(data, label):
    assert b"\x1b" not in data, (label, data[:200])
    assert b"\r" not in data, (label, data[:200])
    assert data.isascii(), (label, data[:200])
    text = data.decode("ascii")
    assert not any(glyph in text for glyph in GLYPHS), (label, text[:200])


def run_pty(args, *, input_data=None, env=None, cwd=None, cols=80, rows=24,
            tty_out=True, tty_err=True, timeout=60):
    masters, slaves, files = {}, {}, {}
    if input_data is None:
        stdin = subprocess.DEVNULL
    else:
        stdin = tempfile.TemporaryFile()
        stdin.write(input_data)
        stdin.seek(0)
    handles = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    for name, enabled in (("stdout", tty_out), ("stderr", tty_err)):
        if enabled:
            master, slave = pty.openpty()
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
            attrs = termios.tcgetattr(slave)
            attrs[1] &= ~(termios.OPOST | termios.ONLCR)
            attrs[3] &= ~termios.ECHO
            termios.tcsetattr(slave, termios.TCSANOW, attrs)
            masters[name] = master
            slaves[name] = slave
            handles[name] = slave
        else:
            stream = tempfile.TemporaryFile()
            files[name] = stream
            handles[name] = stream
    proc = subprocess.Popen([str(EXE), *map(str, args)], stdin=stdin, cwd=cwd,
                            env=env or base_env(), **handles)
    for slave in slaves.values():
        os.close(slave)
    collected = {"stdout": b"", "stderr": b""}
    pending = {master: name for name, master in masters.items()}
    deadline = time.monotonic() + timeout
    try:
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                raise AssertionError((args, "PTY timeout"))
            ready, _, _ = select.select(list(pending), [], [], min(0.05, remaining))
            for fd in ready:
                try:
                    chunk = os.read(fd, 65536)
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    chunk = b""
                if chunk:
                    collected[pending[fd]] += chunk
                else:
                    pending.pop(fd)
                    os.close(fd)
        proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for master in list(pending):
            try:
                os.close(master)
            except OSError:
                pass
        for stream in files.values():
            stream.seek(0)
            collected[next(name for name, value in files.items() if value is stream)] = stream.read()
            stream.close()
        if input_data is not None:
            stdin.close()
    return SimpleNamespace(returncode=proc.returncode, stdout=collected["stdout"],
                           stderr=collected["stderr"])


def strip_csi(data):
    return ANSI.sub(b"", data)


with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    small_data = b"terminal presentation contract sample\n" * 128
    small = root / "hello.txt"
    small.write_bytes(small_data)
    compressed = root / "hello.fg"
    run(["-q", "--backend", "cpu", "-o", compressed, small])

    # Machine-clean matrix: quiet, JSON, piped stdout and piped stderr stay plain ASCII.
    out_q = root / "quiet.fg"
    quiet = run_pty(["-q", "--backend", "cpu", "-f", "-o", out_q, small])
    assert quiet.returncode == 0 and quiet.stdout == b"" and quiet.stderr == b""
    assert out_q.read_bytes() == compressed.read_bytes()

    out_json = root / "json.fg"
    tty_json = run_pty(["--json", "--backend", "cpu", "-f", "-o", out_json, small])
    assert tty_json.returncode == 0 and tty_json.stderr == b""
    assert_machine_clean(tty_json.stdout, "json tty stdout")
    json.loads(tty_json.stdout)
    assert out_json.read_bytes() == compressed.read_bytes()

    for args in (["--help"], ["--version"], ["--info", compressed], ["--info", "--json", compressed],
                 ["bench", "--help"]):
        result = run(args)
        assert_machine_clean(result.stdout, f"piped stdout {args}")
        assert result.stderr == b"", (args, result.stderr)
    tty_help = run_pty(["--help"], tty_out=True, tty_err=False)
    assert b"\x1b[" in tty_help.stdout and "\u00b7".encode() in tty_help.stdout
    assert tty_help.stderr == b""

    verbose = run(["-v", "--backend", "cpu", "-c", small])
    assert b" [cpu - high]:" in verbose.stderr
    assert b"4,864" in verbose.stderr
    assert_machine_clean(verbose.stderr, "piped verbose stderr")
    failure = run(["--backend", "cpu", "-o", compressed, small], status=1)
    assert failure.stdout == b""
    assert b"error:" in failure.stderr and b"pass -f to replace it" in failure.stderr
    assert_machine_clean(failure.stderr, "piped error stderr")

    # Contract goldens for non-TTY outputs and JSON key order.
    dense = run(["--info", compressed]).stdout.decode()
    pct = f"{100.0 * len(compressed.read_bytes()) / len(small_data):.2f}"
    expected_dense = (f"{compressed}: FULG v10 (checked), {len(compressed.read_bytes())} "
                      f"compressed bytes -> {len(small_data)} decoded bytes ({pct}%, 1 record)\n")
    assert dense == expected_dense, (dense, expected_dense)
    info_json = json.loads(run(["--info", "--json", compressed]).stdout)
    assert list(info_json) == ["path", "format", "version", "checked", "compressed_bytes",
                               "decoded_bytes", "ratio_pct", "stored_pct", "records"]
    assert info_json["format"] == "FULG" and info_json["version"] == 10 and info_json["checked"]
    assert info_json["compressed_bytes"] == len(compressed.read_bytes())
    assert info_json["decoded_bytes"] == len(small_data) and info_json["records"] == 1

    version_info = json.loads(run(["-V", "--json"]).stdout)
    has_archives = bool(version_info.get("features", {}).get("archives", False))
    if has_archives:
        stdout_archive = run(["-q", "--backend", "cpu", "-a", "-o", root / "one.tar.fg", small]).stdout
        assert stdout_archive == b""
        listing = run(["--list", root / "one.tar.fg"])
        assert listing.stdout == f"{len(small_data):12d} hello.txt\n".encode()
        list_json = json.loads(run(["--list", "--json", root / "one.tar.fg"]).stdout)
        assert list(list_json) == ["action", "archive", "backend", "members", "total_members",
                                   "total_bytes", "skipped", "seconds"]
        assert list_json["action"] == "list" and list_json["total_members"] == 1
        assert list_json["total_bytes"] == len(small_data)
    else:
        disabled = run(["-a", "-o", root / "disabled.tar.fg", small], status=2)
        assert b"archive support is disabled" in disabled.stderr
    assert run(["--test", compressed]).stdout == b""
    test_json = json.loads(run(["--test", "--json", compressed]).stdout)
    assert list(test_json) == ["action", "path", "backend", "ok", "compressed_bytes", "seconds"]
    assert test_json["action"] == "test" and test_json["ok"] is True
    assert test_json["compressed_bytes"] == len(compressed.read_bytes())

    out_compile = root / "compile.fg"
    compile_json = json.loads(run(["--json", "--backend", "cpu", "-f", "-o", out_compile, small]).stdout)
    assert list(compile_json) == ["action", "source", "destination", "backend", "input_bytes",
                                  "output_bytes", "stored_pct", "ratio_pct", "mb_per_s", "seconds"]
    assert compile_json["input_bytes"] == len(small_data)
    assert compile_json["output_bytes"] == len(compressed.read_bytes())
    assert run(["-c", "--backend", "cpu", small]).stdout == compressed.read_bytes()
    assert run(["-dc", compressed]).stdout == small_data
    restored_path = root / "restored.txt"
    assert run(["-q", "-d", "-o", restored_path, compressed]).stdout == b""
    assert restored_path.read_bytes() == small_data
    decode_json = json.loads(run(["--json", "-f", "-d", "-o", restored_path, compressed]).stdout)
    assert list(decode_json) == ["action", "source", "destination", "backend", "input_bytes",
                                 "output_bytes", "stored_pct", "ratio_pct", "mb_per_s", "seconds"]
    assert decode_json["output_bytes"] == len(small_data)

    missing = run(["--backend", "cpu", "-o", root / "missing.fg", root / "missing"], status=1)
    assert missing.stdout == b"" and b"cannot open input" in missing.stderr
    assert_machine_clean(missing.stderr, "missing input stderr")
    assert run(["--color=maybe", small], status=2).stdout == b""
    assert run(["-l", "extrme", small], status=2).stdout == b""
    assert run(["--verfy"], status=2).stdout == b""

    # Completed TTY summaries, aligned --info and styled --list.
    summary = run_pty(["-f", "--backend", "cpu", "-l", "high", "-o", root / "summary.fg", small],
                      tty_out=False, tty_err=True)
    assert summary.returncode == 0 and summary.stdout == b""
    summary_text = summary.stderr.decode()
    assert "\u2713" in summary_text and "\u2192" in summary_text and "\u00b7" in summary_text
    assert "%" in summary_text and "\u00d7" in summary_text and "high" in summary_text
    assert "cpu" in summary_text and "\x1b[" in summary_text
    assert "summary.fg" in summary_text

    first, second = root / "batch-a.txt", root / "batch-b.txt"
    first.write_bytes(b"alpha" * 80)
    second.write_bytes(b"beta" * 90)
    batch = run_pty(["--backend", "cpu", "-l", "high", first, second], tty_err=True, tty_out=False)
    assert batch.returncode == 0
    batch_text = batch.stderr.decode()
    assert batch_text.count("\u2713") == 2
    assert "2 files" in batch_text and "0 failed" in batch_text

    aligned = run_pty(["--info", compressed], tty_out=True, tty_err=False)
    aligned_text = aligned.stdout.decode()
    for key in ("format", "stored", "decoded", "records", "integrity",
                "FGIC stream checksum valid", "payload", "not decoded"):
        assert key in aligned_text, aligned_text
    assert "\u2713" in aligned_text and "\u00b7" in aligned_text
    random_source = root / "random.bin"
    random_source.write_bytes(hashlib.shake_128(b"comma-format").digest(2048))
    random_fg = root / "random.fg"
    run(["-q", "--backend", "cpu", "-o", random_fg, random_source])
    random_info = run_pty(["--info", random_fg], tty_out=True, tty_err=False).stdout.decode()
    assert "2,048 bytes" in random_info, random_info

    if has_archives:
        tree = root / "tree"
        tree.mkdir()
        (tree / "a.txt").write_bytes(b"archive member")
        (tree / "link").symlink_to("a.txt")
        archive = root / "styled.tar.fg"
        run(["-q", "--backend", "cpu", "-a", "--symlinks", "-o", archive, tree])
        tty_list = run_pty(["--list", archive], tty_out=True, tty_err=True)
        assert tty_list.returncode == 0
        list_text = tty_list.stdout.decode()
        assert "\x1b[" in list_text and "tree/" in list_text
        assert "\u2192 a.txt" in list_text
        footer = strip_csi(tty_list.stderr).decode()
        assert "members" in footer and "stream verified" in footer and "\u2713" in footer
        assert "\u00b7" in footer
        quiet_list = run_pty(["-q", "--list", archive], tty_out=True, tty_err=True)
        assert quiet_list.stderr == b""
        assert_machine_clean(quiet_list.stdout, "quiet list stdout")

    # Hint for already-compressed input on a TTY.
    copied = root / "copied.fg"
    hinted = run_pty(["-f", "--backend", "cpu", "-o", copied, compressed], tty_err=True, tty_out=False)
    assert hinted.returncode == 0
    assert b"hint: already a Fulgur archive; restore with fulgur -d" in hinted.stderr
    plain_hint = run(["-f", "--backend", "cpu", "-o", root / "copied2.fg", compressed])
    assert b"already a Fulgur archive" not in plain_hint.stderr

    for header in (b"FBW7\x15\x1c", b"FBW8\x15\x1e"):
        bare = root / "bare.bin"
        bare.write_bytes(header + bytes(4))
        result = run_pty(["-f", "--backend", "cpu", "-o", copied, bare], tty_err=True, tty_out=False)
        assert result.returncode == 0 and b"hint: already a Fulgur archive" in result.stderr

    # max-ratio remains a hidden alias for extreme; the note appears once.
    extreme_out, alias_out = root / "extreme.fg", root / "alias.fg"
    run(["-q", "--backend", "cpu", "-l", "extreme", "-o", extreme_out, small])
    alias = run(["--backend", "cpu", "-l", "max-ratio", "-f", "-o", alias_out, small])
    assert alias_out.read_bytes() == extreme_out.read_bytes()
    assert alias.stderr.count(b"preset max-ratio is retired; using extreme") == 1
    assert b"fulgur: note:" in alias.stderr
    assert not SGR.search(alias.stderr) and alias.stderr.isascii()
    quiet_alias = run(["-q", "--backend", "cpu", "-l", "max-ratio", "-f", "-o", alias_out, small])
    assert quiet_alias.stderr == b""
    json_alias = run(["--json", "--backend", "cpu", "-l", "max-ratio", "-f", "-o", alias_out, small])
    assert json_alias.stderr == b"" and json.loads(json_alias.stdout)["action"] == "compress"
    assert run(["--preset", "max-ratio", "-h"]).stdout == run(["--help"]).stdout

    fixture = ROOT / "tests" / "fixtures" / "cpu-max-ratio.fg"
    fixture_info = json.loads(run(["--info", "--json", fixture]).stdout)
    assert fixture_info["format"] == "FBW" and fixture_info["version"] == 53
    assert run(["--test", fixture]).stdout == b""

    # Suggestions and error shape.
    bad_option = run(["--verfy"], status=2)
    assert bad_option.stdout == b""
    bad_option_text = bad_option.stderr.decode()
    assert bad_option_text.startswith("fulgur: error: unknown option --verfy\n")
    assert "  hint: did you mean --verify?\n" in bad_option_text
    assert "See fulgur --help\n" in bad_option_text
    assert_machine_clean(bad_option.stderr, "unknown option stderr")
    bad_preset = run(["-l", "extrme", small], status=2)
    assert bad_preset.stdout == b""
    bad_preset_text = bad_preset.stderr.decode()
    assert bad_preset_text.startswith("fulgur: error: unknown preset 'extrme'\n")
    assert ("hint: did you mean extreme? Presets: fast, balanced, high (default), extreme"
            in bad_preset_text)
    assert_machine_clean(bad_preset.stderr, "unknown preset stderr")

    # Color/progress detection matrix and width handling.
    long_source = root / "long.bin"
    long_source.write_bytes(hashlib.shake_128(b"terminal-progress").digest(32 << 20))

    def slow_run(cols=80, **env_updates):
        target = root / f"long-{cols}-{len(env_updates)}.fg"
        return run_pty(["--backend", "cpu", "-l", "extreme", "-f", "-o", target, long_source],
                       env=base_env(**env_updates), cols=cols, tty_out=False, tty_err=True,
                       timeout=120)

    no_color = slow_run(NO_COLOR="1")
    assert no_color.returncode == 0
    assert b"\r" in no_color.stderr and b"compress" in no_color.stderr
    assert not SGR.search(no_color.stderr)
    assert b"\xe2\x94\x81" in no_color.stderr or b"\xe2\x94\x80" in no_color.stderr

    dumb = slow_run(TERM="dumb")
    assert dumb.returncode == 0
    assert b"\r" not in dumb.stderr and b"\x1b" not in dumb.stderr
    assert b"extreme" in dumb.stderr

    for columns in (40, 80, 200):
        result = slow_run(cols=columns)
        assert result.returncode == 0
        progress_lines = []
        for segment in result.stderr.split(b"\r"):
            plain = strip_csi(segment).split(b"\n", 1)[0].decode("utf-8", errors="strict")
            if "compress" in plain:
                progress_lines.append(plain)
        assert progress_lines, (columns, result.stderr[:500])
        for line in progress_lines:
            assert len(line) <= columns, (columns, len(line), line)
        if columns == 40:
            assert all("\u2501" not in line and "\u2500" not in line and "left" not in line
                       for line in progress_lines)

    ascii_progress = slow_run(cols=80, FULGUR_ASCII="1")
    assert ascii_progress.returncode == 0 and ascii_progress.stderr.isascii()
    assert b"#" in ascii_progress.stderr and b"[" in ascii_progress.stderr
    assert b"\r" in ascii_progress.stderr

    ascii_help = run_pty(["--help"], env=base_env(FULGUR_ASCII="1"), tty_out=True, tty_err=False)
    assert ascii_help.returncode == 0 and ascii_help.stdout.isascii()
    assert b" -- " in ascii_help.stdout or b" - " in ascii_help.stdout
    c_help = run_pty(["--help"], env=base_env(LANG="C", LC_ALL="C"), tty_out=True, tty_err=False)
    assert c_help.returncode == 0 and c_help.stdout.isascii()
    c_info = run_pty(["--info", compressed], env=base_env(LANG="C", LC_ALL="C"),
                     tty_out=True, tty_err=False)
    assert c_info.returncode == 0 and c_info.stdout.isascii()
    c_summary = run_pty(["-f", "--backend", "cpu", "-o", root / "c-locale.fg", small],
                        env=base_env(LANG="C", LC_ALL="C"), tty_out=False, tty_err=True)
    assert c_summary.returncode == 0 and c_summary.stderr.isascii()
    assert b"->" in c_summary.stderr and b"high - cpu" in c_summary.stderr
    ascii_summary = run_pty(["-f", "--backend", "cpu", "-o", root / "ascii.fg", small],
                            env=base_env(FULGUR_ASCII="1"), tty_out=False, tty_err=True)
    assert ascii_summary.returncode == 0 and ascii_summary.stderr.isascii()
    assert b"->" in ascii_summary.stderr and b"high - cpu" in ascii_summary.stderr

    truecolor = run_pty(["--help"], env=base_env(COLORTERM="truecolor"),
                        tty_out=True, tty_err=False)
    assert truecolor.returncode == 0 and b"38;2;" in truecolor.stdout
    forced = run_pty(["--help"], env=base_env(CLICOLOR_FORCE="1"), tty_out=False, tty_err=False)
    assert forced.returncode == 0
    forced_pipe = run(["--info", compressed], env=base_env(CLICOLOR_FORCE="1"))
    assert b"38;2;" in forced_pipe.stdout or b"\x1b[" in forced_pipe.stdout
    forced_never = run(["--color=never", "--info", compressed], env=base_env(CLICOLOR_FORCE="1"))
    assert b"\x1b[" not in forced_never.stdout

    # --progress=never suppresses live progress even on a PTY.
    no_prog = run_pty(["--backend", "cpu", "-l", "extreme", "--progress=never", "-f",
                       "-o", root / "noprog.fg", long_source],
                      tty_out=False, tty_err=True, timeout=120)
    assert no_prog.returncode == 0 and b"\r" not in no_prog.stderr
    assert run(["--progress=invalid", small], status=2).stdout == b""

    # --jsonl streams one JSON object per line and enriches failures with "error".
    jsonl_a, jsonl_b = root / "jl-a.txt", root / "jl-b.txt"
    jsonl_a.write_bytes(b"jsonl alpha" * 64)
    jsonl_b.write_bytes(b"jsonl beta" * 64)
    jsonl_res = run(["--jsonl", "--backend", "cpu", jsonl_a, root / "no-such-file.txt", jsonl_b],
                    status=1)
    lines = [json.loads(line) for line in jsonl_res.stdout.decode().splitlines() if line.strip()]
    assert len(lines) == 3, lines
    assert lines[0]["action"] == "compress" and lines[2]["action"] == "compress"
    assert lines[1]["ok"] is False and "error" in lines[1] and lines[1]["error"]

    # Friendly no-arg usage still includes missing input and exits 2.
    no_args = run_pty([], tty_out=True, tty_err=True)
    assert no_args.returncode == 2 and no_args.stdout == b""
    assert b"missing input" in no_args.stderr and b"Usage:" in no_args.stderr

print("Verified terminal detection, contracts, progress widths, and suggestions.")
