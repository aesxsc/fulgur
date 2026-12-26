# Install Fulgur

All Linux x86-64 builds share the same `.fg` archive format and verify against
the single aggregate [`SHA256SUMS`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/SHA256SUMS)
manifest. Neither CLI requires the CUDA Toolkit.

## Universal Linux installer

The [universal installer](../install.sh) (`POSIX sh`, requiring standard
utilities `awk`, `mktemp`, `curl` or `wget`, and `sha256sum`/`shasum`) detects
your libc and NVIDIA GPU, downloads the matching `v0.1.0` binary and
`SHA256SUMS`, verifies the exact SHA-256 digest, validates the binary before
swapping it into place, and installs `fulgur` to `~/.local/bin/fulgur` (or
`/usr/local/bin/fulgur` when run as root).

```sh
curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
```

To inspect the script before running, or pass options explicitly:

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/install.sh
less install.sh
sh install.sh --dry-run            # preview edition, URL, and destination
sh install.sh --cpu                # force zero-dependency static CPU binary
sh install.sh --cuda               # force NVIDIA GPU + CPU fallback binary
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
file=fulgur-linux-x86_64-cuda       # or fulgur-linux-x86_64-static
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS &&
  install -Dm755 "$file" "$HOME/.local/bin/fulgur" &&
  fulgur --version
```

Keep `Fulgur-0.1.0-linux-NOTICES.txt` with redistributed binaries. To remove a
standalone install, run `rm "$HOME/.local/bin/fulgur"`.

## Native Linux packages

Download the `.deb` or `.rpm` and `SHA256SUMS` from the release page. To switch
editions, remove the installed runtime first, then install the other runtime.
The CPU development packages (`libfulgur-dev`, `fulgur-devel`) can stay
installed alongside either runtime.

| System | CPU | NVIDIA GPU | CPU C SDK |
| --- | --- | --- | --- |
| Debian / Ubuntu | `fulgur_0.1.0-1_amd64.deb` | `fulgur-cuda_0.1.0-1_amd64.deb` | `libfulgur-dev_0.1.0-1_amd64.deb` |
| Fedora / Rocky Linux | `fulgur-0.1.0-1.x86_64.rpm` | `fulgur-cuda-0.1.0-1.x86_64.rpm` | `fulgur-devel-0.1.0-1.x86_64.rpm` |
| Arch Linux (AUR recipes) | `fulgur`, `fulgur-bin` | `fulgur-cuda`, `fulgur-cuda-bin` | Included in `fulgur` and `fulgur-cuda` |

Verify and install a `.deb` (replace `apt` with `dnf` for `.rpm`):

```sh
file=fulgur-cuda_0.1.0-1_amd64.deb
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS && sudo apt install "./$file"
```

Uninstall with `sudo apt remove fulgur-cuda` or `sudo dnf remove fulgur-cuda`.

## Portable tarballs and C/CUDA SDKs

Portable tarballs include the CLI, man page, bash/zsh/fish completions,
documentation, license notices, and an atomic `install.sh` (with `--uninstall`).
SDK tarballs add `libfulgur.a`, public headers (`fulgur.h` and, in the CUDA
SDK, `fulgur_cuda.h`), CMake package files, `pkg-config` metadata, and
buildable C/CUDA examples.

```sh
archive=Fulgur-0.1.0-linux-x86_64-cuda.tar.gz
if grep -Fx -- "$(sha256sum -- "$archive")" SHA256SUMS >/dev/null; then
    tar -xzf "$archive" && "./${archive%.tar.gz}/install.sh"
else
    printf 'Could not verify SHA-256 for %s\n' "$archive" >&2
    false
fi
```

## Package recipes and language bindings

- **Arch Linux AUR** — Source and prebuilt PKGBUILDs (`fulgur`, `fulgur-bin`,
  `fulgur-cuda`, `fulgur-cuda-bin`) live in [`release/arch/`](../release/arch/README.md).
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
| Linux x86-64 (Static CPU) | Validated | Baseline x86-64 CPU (no mandatory AVX); zero shared-library dependencies (glibc and musl/Alpine) |
| Linux x86-64 (CUDA CLI) | Validated | glibc 2.34+ (`libc`, `libm`, dynamic loader). Falls back cleanly to CPU without a GPU. GPU acceleration requires NVIDIA compute capability **7.5+** (Turing through Blackwell: native cubins for SM 75, 80, 89, 90, 100, 120 + SM 75 PTX) and a CUDA 13.x-compatible NVIDIA driver (branch 580+; validated on RTX 4070 Ti SUPER with driver 620.85.02 / CUDA 13.5) |
| Linux x86-64 C / CUDA SDK | Validated | CMake 3.22+ or `pkg-config`; linking the static CUDA SDK requires a matching CUDA Toolkit |
| Linux ARM64 (CPU + NEON) | Validated (NEON SIMD) | Native ARM64 NEON SIMD (`adler32`, `FBW` joint mixer, `v16` rANS refill & delta literals); build from source until native ARM64 release assets are published |
| Alpine / musl Linux | Validated | Both static binary and native source builds pass 100%; worker stack frames stay under 32 KiB for musl's 128 KiB default `pthread` stacks |
| Python bindings | Validated on Linux | Python 3.9+, `scikit-build-core` + CMake (or `manylinux_2_28_x86_64` wheels) |
| macOS (Apple Silicon & Intel) | Source ready (formula template staged) | Portable CPU + NEON source, `ArchiveLocale` UTF-8 fallback, `@loader_path` RPATH, `release/macos.sh`, Homebrew formula template |
| Windows x64 | Pending native validation | Build from source with Visual Studio 2022 (`docs/build.md`); prebuilt Windows binaries await native Windows validation |

Observed tracked device allocations on host-buffer workloads (excluding CUDA
context overhead): **96 MiB** (`lz`), **437 MiB** (`fast`), and **496 MiB**
(`high`). `extreme` adapts its maximum block size to available free VRAM
(64–1,024 MiB; see [usage.md](usage.md#compression-choices)).

## Troubleshooting

- **Wrong version** — Run `command -v fulgur` and `fulgur --version`. A copy in
  `~/.local/bin` earlier on `PATH` shadows `/usr/bin/fulgur`.
- **CUDA executable fails to start** — Confirm x86-64 glibc 2.34+. On musl or
  older glibc systems, use `sh install.sh --cpu` (`fulgur-linux-x86_64-static`)
  or [build from source](build.md).
- **CLI starts but CUDA is unavailable** — Check `fulgur -V -v` and
  `nvidia-smi`. Confirm a compute capability 7.5+ GPU and CUDA 13.x-compatible
  NVIDIA driver (branch 580+). Pass `--backend cpu` while resolving driver issues.
