# Install Fulgur

Fulgur ships one standard Linux x86-64 executable (`fulgur-linux-x86_64`) that
uses an NVIDIA GPU automatically when present and runs on plain CPUs with zero
NVIDIA driver or CUDA Toolkit dependencies. A zero-dependency static CPU binary
(`fulgur-linux-x86_64-static`) is also provided for Alpine/musl, older glibc
systems, and CUDA-free environments. All builds share the same `.fg` archive
format. Linux x86-64 release downloads verify against the single aggregate
[`SHA256SUMS`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/SHA256SUMS)
manifest; Windows x64 packages ship matching per-file `.sha256` checksums.

## Universal Linux installer

The [universal installer](../install.sh) (`POSIX sh`, requiring standard
utilities `awk`, `mktemp`, `curl` or `wget`, and `sha256sum`/`shasum`) installs
`fulgur-linux-x86_64` on glibc 2.34+ Linux x86-64 systems (or automatically
selects `fulgur-linux-x86_64-static` on musl / older glibc), verifies the exact
SHA-256 digest against `SHA256SUMS`, validates the staged binary before
replacing any existing copy, and installs to `~/.local/bin/fulgur` (or
`/usr/local/bin/fulgur` as root).

```sh
curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
```

To inspect the script before running, or pass options explicitly:

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/install.sh
less install.sh
sh install.sh --dry-run            # preview selected binary, URL, and destination
sh install.sh --static             # force zero-dependency static CPU binary
sh install.sh --prefix /usr/local  # install into /usr/local/bin/fulgur
sh install.sh --uninstall          # remove the installed binary cleanly
```

Add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile if
`~/.local/bin` is not already on `PATH`.

## Direct downloads and manual verification

Download the executable (or `.deb` / `.rpm`) and `SHA256SUMS` from the
[v0.1.0 release](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0) into one
directory, then verify before installing:

```sh
file=fulgur-linux-x86_64            # or fulgur-linux-x86_64-static
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS &&
  install -Dm755 "$file" "$HOME/.local/bin/fulgur" &&
  fulgur --version
```

Keep `Fulgur-0.1.0-linux-NOTICES.txt` with redistributed standalone binaries.
To remove a standalone install, run `rm "$HOME/.local/bin/fulgur"`.

## Native Linux packages

One runtime package per distribution covers both CPU-only and NVIDIA GPU
machines (`libc6 >= 2.34` / `glibc >= 2.34`, no NVIDIA driver required). The
CUDA-free C development package (`libfulgur-dev` / `fulgur-devel`) installs
cleanly alongside it.

| System | Runtime CLI (GPU + CPU) | CPU C SDK |
| --- | --- | --- |
| Debian / Ubuntu | `fulgur_0.1.0-1_amd64.deb` | `libfulgur-dev_0.1.0-1_amd64.deb` |
| Fedora / Rocky Linux | `fulgur-0.1.0-1.x86_64.rpm` | `fulgur-devel-0.1.0-1.x86_64.rpm` |
| Arch Linux (AUR recipes) | `fulgur-bin` (prebuilt) · `fulgur` (CPU source) · `fulgur-cuda` (CUDA source) | Included in `fulgur` and `fulgur-cuda` |

Verify and install a `.deb` (replace `apt` with `dnf` for `.rpm`):

```sh
file=fulgur_0.1.0-1_amd64.deb
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS && sudo apt install "./$file"
```

Uninstall with `sudo apt remove fulgur` or `sudo dnf remove fulgur`.

## Portable tarballs and C/CUDA SDKs

The portable runtime tarball (`Fulgur-0.1.0-linux-x86_64.tar.gz`) includes the
universal CLI, man page, bash/zsh/fish completions, documentation, third-party
license notices, and an atomic `install.sh` (with `--uninstall`). SDK tarballs
(`-cpu-sdk` and `-cuda-sdk`) add `libfulgur.a`, public headers (`fulgur.h` and,
in the CUDA SDK, `fulgur_cuda.h`), CMake package files, `pkg-config` metadata,
and buildable C/CUDA examples.

```sh
archive=Fulgur-0.1.0-linux-x86_64.tar.gz
if grep -Fx -- "$(sha256sum -- "$archive")" SHA256SUMS >/dev/null; then
    tar -xzf "$archive" && "./${archive%.tar.gz}/install.sh"
else
    printf 'Could not verify SHA-256 for %s\n' "$archive" >&2
    false
fi
```

## Windows x64

Native Windows x64 builds link the MSVC runtime statically (`/MT`), require no
Visual C++ redistributable or CUDA Toolkit installation, include a Windows
long-path manifest, and support full Unicode paths, >4 GiB streams, and
transparent per-user GPU sessions via Windows Named Pipes.

| Package | Contents |
| --- | --- |
| `Fulgur-0.1.0-windows-x64-cuda.zip` | GPU + automatic CPU fallback CLI (SM 75–120 + PTX 75, Extreme BWT), docs, and notices |
| `Fulgur-0.1.0-windows-x64-cpu.zip` | Strictly CUDA-free CPU CLI, docs, and notices |
| `Fulgur-0.1.0-windows-x64-cpu-sdk.zip` | Shared C SDK (`fulgur.dll`, `fulgur.lib`, `fulgur.h`, CMake config, stream example) + CLI |
| `Fulgur-0.1.0-windows-x64-cuda-sdk.zip` | Static C/CUDA SDK (`fulgur.lib`, `fulgur_cuda.h`, CMake config, CUDA example) + CLI |

Verify a downloaded ZIP against its checksum in PowerShell, extract it, and add
its `bin` directory to `PATH`:

```powershell
$zip = 'Fulgur-0.1.0-windows-x64-cuda.zip'
$expected = (Get-Content "$zip.sha256" -Raw).Split(' ', 2)[0]
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw 'SHA-256 mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath "$env:LOCALAPPDATA\Fulgur"
```

When removing or replacing a portable Windows CUDA folder shortly after running
a GPU command, run `fulgur gpu stop` first so the idle background GPU session
releases its executable lock (sessions also exit automatically after 60 s idle).
For Scoop and WinGet packaging workflows, see
[`release/windows-channels.md`](../release/windows-channels.md).

## Package recipes and language bindings

- **Arch Linux AUR** — Prebuilt universal (`fulgur-bin`), CPU source
  (`fulgur`), and CUDA source (`fulgur-cuda`) PKGBUILDs live in
  [`release/arch/`](../release/arch/README.md).
- **Homebrew (macOS & Linux)** — The CPU formula template lives in
  [`release/homebrew/fulgur.rb`](../release/homebrew/fulgur.rb); its `sha256`
  is finalized from the published `fulgur-0.1.0.tar.gz` digest during release
  staging for tap distribution.
- **Python** — Build locally with `pip install ./bindings/python` (CPU, or
  `pip install -Ccmake.define.FULGUR_CUDA=ON ./bindings/python` for GPU
  support) or build portable `manylinux` wheels with `release/python-wheels.sh`.
  See [`bindings/python/README.md`](../bindings/python/README.md).

[Distribution status](../release/distribution.md) · [Build from source](build.md)

## Hardware and platform support

| Target | Status | Requirements |
| --- | --- | --- |
| Linux x86-64 (Universal CLI) | Validated | glibc 2.34+ (`libc`, `libm`, dynamic loader). Runs on plain CPUs with zero driver dependencies; bundles the redistributable NVIDIA CUDA runtime and accelerates automatically on NVIDIA GPUs with compute capability **7.5+** (Turing through Blackwell: native cubins for SM 75, 80, 89, 90, 100, 120 + SM 75 PTX) and a CUDA 13.x-compatible NVIDIA driver (branch 580+) |
| Linux x86-64 (Static CPU) | Validated | Baseline x86-64 CPU (no mandatory AVX); zero shared-library dependencies (glibc and musl/Alpine); CUDA-free |
| Linux x86-64 C / CUDA SDK | Validated | CMake 3.22+ or `pkg-config`; linking the static CUDA SDK requires a matching CUDA Toolkit |
| Linux ARM64 (CPU + NEON) | Validated (NEON SIMD) | Native ARM64 NEON SIMD (`adler32`, `FBW` joint mixer, `v16` rANS refill & delta literals); build from source until native ARM64 release assets are published |
| Alpine / musl Linux | Validated | Both static binary and native source builds pass 100%; worker stack frames stay under 32 KiB for musl's 128 KiB default `pthread` stacks |
| Python bindings | Validated on Linux and Windows | Python 3.9+, `scikit-build-core` + CMake (or `manylinux_2_28_x86_64` wheels) |
| macOS (Apple Silicon & Intel) | Source ready (formula template staged) | Portable CPU + NEON source, `ArchiveLocale` UTF-8 fallback, `@loader_path` RPATH, `release/macos.sh`, Homebrew formula template |
| Windows x64 | Validated | Windows 10/11 x64 (`KERNEL32.dll`, `bcrypt.dll`, `ADVAPI32.dll` only; no VC++ redistributable or CUDA Toolkit required). CUDA package accelerates automatically on NVIDIA GPUs (SM 75–120 + SM 75 PTX, CUDA 13.x-compatible driver branch 580+) with transparent per-user GPU sessions and falls back cleanly to CPU |

Observed tracked device allocations on host-buffer workloads (excluding CUDA
context overhead): **96 MiB** (`lz`), **437 MiB** (`fast`), and **496 MiB**
(`high`). `extreme` adapts its maximum block size to available free VRAM
(64–1,024 MiB; see [usage.md](usage.md#compression-choices)).

## Troubleshooting

- **Wrong version** — Run `command -v fulgur` and `fulgur --version`. A copy in
  `~/.local/bin` earlier on `PATH` shadows `/usr/bin/fulgur`.
- **Executable fails to start on Alpine/musl or older Linux** — Use
  `sh install.sh --static` (`fulgur-linux-x86_64-static`) or
  [build from source](build.md).
- **GPU is not used automatically** — Check `fulgur -V -v` and `nvidia-smi`,
  or run with `-v` to see the automatic backend decision. Confirm a compute
  capability 7.5+ GPU and CUDA 13.x-compatible NVIDIA driver (branch 580+). On
  systems where the CPU is faster than an entry-level GPU, auto mode stays on
  CPU; pass `--backend cuda` to force GPU encoding.
