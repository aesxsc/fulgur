"""Verify shell completion scripts cover every documented CLI option and parse cleanly."""

from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {
    "bash": ROOT / "completions" / "fulgur.bash",
    "zsh": ROOT / "completions" / "_fulgur",
    "fish": ROOT / "completions" / "fulgur.fish",
}
OPTION_LINE = re.compile(r"^\s*(?:-[A-Za-z],\s*)?--([a-z][a-z0-9-]*)(?=[\s=,]|$)", re.MULTILINE)
ALSO_OPTION = re.compile(r"\(also\b[^)]*--([a-z][a-z0-9-]*)")
REQUIRED_PRESETS = ("lz", "fast", "high", "extreme")
REQUIRED_BACKENDS = ("auto", "cpu", "cuda")


def extract_options(cli: Path, args: list[str]) -> set[str]:
    result = subprocess.run([str(cli), *args], capture_output=True, text=True, check=True)
    text = result.stdout + "\n" + result.stderr
    opts = {m.group(1) for m in OPTION_LINE.finditer(text)}
    opts.update(m.group(1) for m in ALSO_OPTION.finditer(text))
    return opts


def fish_has_long_option(content: str, name: str) -> bool:
    return bool(re.search(rf"(?:^|\s)-l\s+{re.escape(name)}(?:\s|$)", content, re.MULTILINE))


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <path-to-fulgur>", file=sys.stderr)
        return 2
    cli = Path(sys.argv[1])
    main_opts = extract_options(cli, ["--help"])
    bench_opts = extract_options(cli, ["bench", "--help"])
    all_opts = main_opts | bench_opts
    assert all_opts, "Failed to extract CLI options from --help output"

    for shell, path in SCRIPTS.items():
        assert path.is_file(), f"Missing completion script: {path}"
        content = path.read_text(encoding="utf-8")
        missing = []
        for opt in sorted(all_opts):
            if shell == "fish":
                if not fish_has_long_option(content, opt):
                    missing.append(f"--{opt}")
            else:
                if f"--{opt}" not in content:
                    missing.append(f"--{opt}")
        assert not missing, f"{path.name} is missing options: {', '.join(missing)}"

        for preset in REQUIRED_PRESETS:
            assert preset in content, f"{path.name} is missing preset {preset!r}"
        for backend in REQUIRED_BACKENDS:
            assert backend in content, f"{path.name} is missing backend {backend!r}"
        assert "bench" in content, f"{path.name} is missing bench subcommand"

        exe = shutil.which(shell)
        if exe:
            # Skip Windows System32 WSL stubs (e.g., bash.exe when no WSL distro is installed).
            if sys.platform == "win32" and shell == "bash":
                probe = subprocess.run([exe, "-c", "true"], capture_output=True)
                if probe.returncode != 0:
                    continue
            check = subprocess.run([exe, "-n", str(path)], capture_output=True, text=True)
            assert check.returncode == 0, (
                f"{shell} -n {path.name} failed ({check.returncode}): {check.stderr}"
            )

    print(f"Verified {len(all_opts)} CLI long options across bash, zsh, and fish completions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
