# Install Fulgur

All Linux x86-64 builds share the same `.fg` archive format and verify against
the single aggregate [`SHA256SUMS`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS)
manifest. Neither CLI requires the CUDA Toolkit.

## One-line installs (Linux x86-64)

Each command downloads the chosen artifact and `SHA256SUMS` from the
`v0.1.0-rc.4` release, verifies the exact SHA-256 digest before installing, and
places `fulgur` on your `PATH`.

**NVIDIA GPU + CPU fallback** (`~/.local/bin/fulgur`, glibc 2.34+, NVIDIA driver for GPU acceleration):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-linux-x86_64-cuda -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-linux-x86_64-cuda)" SHA256SUMS && install -Dm755 fulgur-linux-x86_64-cuda "$HOME/.local/bin/fulgur"
```

**Static CPU binary** (`~/.local/bin/fulgur`, zero shared-library dependencies — works on Alpine/musl and older Linux):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-linux-x86_64-static -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-linux-x86_64-static)" SHA256SUMS && install -Dm755 fulgur-linux-x86_64-static "$HOME/.local/bin/fulgur"
```

**Debian / Ubuntu** (`.deb` — substitute `fulgur_0.1.0-rc.4-1_amd64.deb` for CPU-only):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-cuda_0.1.0-rc.4-1_amd64.deb -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-cuda_0.1.0-rc.4-1_amd64.deb)" SHA256SUMS && sudo apt install ./fulgur-cuda_0.1.0-rc.4-1_amd64.deb
```

**Fedora / Rocky Linux** (`.rpm` — substitute `fulgur-0.1.0-rc.4-1.x86_64.rpm` for CPU-only):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm)" SHA256SUMS && sudo dnf install ./fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm
```

**Arch Linux (AUR)** — recipes for `fulgur` (CPU source), `fulgur-bin` (CPU
prebuilt), `fulgur-cuda` (CUDA source), and `fulgur-cuda-bin` (CUDA prebuilt)
live in [`release/arch/`](../release/arch/README.md). Once published to the AUR,
install with your AUR helper (for example `yay -S fulgur-cuda-bin` or
`paru -S fulgur`).

Add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile if
`~/.local/bin` is not already on `PATH`.

## Hardware and platform support

| Target | Status | Requirements |
| --- | --- | --- |
| Linux x86-64 (Static CPU) | Validated | Baseline x86-64 CPU (no mandatory AVX); zero shared-library dependencies (works on glibc and musl/Alpine) |
| Linux x86-64 (CUDA CLI) | Validated | glibc 2.34+ (`libc`, `libm`, dynamic loader). Falls back cleanly to CPU without a GPU. GPU acceleration requires NVIDIA compute capability **7.5+** (Turing through Blackwell: native cubins for SM 75, 80, 89, 90, 120 + SM 75 PTX) and a CUDA 13.x-compatible NVIDIA driver (branch 580+ for minor-version compatibility; newer PTX JIT paths may require a current driver; validated on RTX 4070 Ti SUPER with driver 620.85.02 / CUDA 13.5) |
| Linux x86-64 C / CUDA SDK | Validated | CMake 3.22+ or `pkg-config`; linking the static CUDA SDK requires a matching CUDA Toolkit |
| Python bindings (`bindings/python`) | Validated on Linux | Source install (`pip install ./bindings/python`), Python 3.9+, C11/C++17 compiler, optional CUDA Toolkit |
| Windows x64 | Pending native validation | Build from source with Visual Studio 2022 (`docs/build.md`); prebuilt Windows binaries are held until native validation passes |
| Linux ARM64 / macOS | Source-only (unvalidated) | Portable CPU C++17 source; not part of the validated release matrix |

Observed tracked device allocations on host-buffer workloads (excluding CUDA
context overhead): **96 MiB** (`fast`), **437 MiB** (`balanced`), and
**496 MiB** (`high`). `extreme` adapts its maximum block size to available free
VRAM (64–1,024 MiB; see [usage.md](usage.md#compression-choices)).

## Standalone executables

Download `fulgur-linux-x86_64-static` (or `fulgur-linux-x86_64-cuda`) and
`SHA256SUMS` from the same release into one directory. For CUDA, change the
filename suffix from `static` to `cuda`. Use the same shell for both steps.

```bash
file=fulgur-linux-x86_64-static
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS &&
  chmod +x "$file" && "./$file" --version
```

To install or upgrade the verified executable for your account:

```sh
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS &&
  install -Dm755 "$file" "$HOME/.local/bin/fulgur" &&
  export PATH="$HOME/.local/bin:$PATH" &&
  command -v fulgur && fulgur --version
```

To uninstall a per-user standalone copy, run `rm "$HOME/.local/bin/fulgur"`.
Keep `Fulgur-0.1.0-rc.4-linux-NOTICES.txt` with redistributed binaries.

## Native packages

Download the `.deb` or `.rpm` and `SHA256SUMS` from the release page. To switch
editions, remove the installed runtime first, then install the other runtime.
The separate DEB and RPM CPU development packages (`libfulgur-dev`,
`fulgur-devel`) can stay installed alongside either runtime.

| System | CPU | NVIDIA GPU | CPU C SDK |
| --- | --- | --- | --- |
| Debian, Ubuntu | `fulgur` | `fulgur-cuda` | `libfulgur-dev` |
| Fedora, Rocky Linux | `fulgur` | `fulgur-cuda` | `fulgur-devel` |
| Arch Linux (AUR recipes) | `fulgur`, `fulgur-bin` | `fulgur-cuda`, `fulgur-cuda-bin` | Included in `fulgur` and `fulgur-cuda` |

Verify against `SHA256SUMS` in the download directory before installing:

```bash
file=fulgur_0.1.0-rc.4-1_amd64.deb
grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS && sudo apt install "./$file"
```

Replace `sudo apt install` with `sudo dnf install` on Fedora or Rocky Linux.
Uninstall with `sudo apt remove` or `sudo dnf remove`.

[Distribution status](../release/distribution.md)

## Portable archives and SDK packages

The portable tarballs include the CLI, man page, bash/zsh/fish completions,
documentation, license notices, and an atomic `install.sh` (with `--uninstall`).
SDK tarballs additionally include the static library (`libfulgur.a`), public
headers (`fulgur.h`, and `fulgur_cuda.h` in the CUDA SDK), CMake package files,
`pkg-config` metadata, and buildable C/CUDA examples.

Download `Fulgur-0.1.0-rc.4-linux-x86_64-cuda.tar.gz` (portable CUDA runtime),
`Fulgur-0.1.0-rc.4-linux-x86_64-cpu-sdk.tar.gz` (portable CPU CLI + C SDK), or
`Fulgur-0.1.0-rc.4-linux-x86_64-cuda-sdk.tar.gz` (portable CUDA CLI + CUDA SDK)
alongside `SHA256SUMS`:

```sh
archive=Fulgur-0.1.0-rc.4-linux-x86_64-cuda.tar.gz
if grep -Fx -- "$(sha256sum -- "$archive")" SHA256SUMS >/dev/null; then
    tar -xzf "$archive" && "./${archive%.tar.gz}/install.sh"
else
    printf 'Could not verify SHA-256 for %s\n' "$archive" >&2
    false
fi
```

The installer copies the CLI to `~/.local/bin` and man page, completions, and
notices under `~/.local/share` (pass a custom prefix as the first argument to
install elsewhere). Re-running upgrades in place; run
`"./${archive%.tar.gz}/install.sh" --uninstall` to remove managed files while
preserving local edits.

To link an application against an extracted SDK tarball, pass the extracted
directory to `-DCMAKE_PREFIX_PATH` or point `PKG_CONFIG_PATH` at its
`lib/pkgconfig` directory. See the [SDK quick start](build.md#sdk-quick-start).

## Troubleshooting

- **Wrong version** — Run `command -v fulgur` and `fulgur --version`. A copy in
  `~/.local/bin` earlier on `PATH` shadows `/usr/bin/fulgur`.
- **CUDA executable fails to start** — Check for x86-64 glibc 2.34+. On musl or
  older glibc systems, use `fulgur-linux-x86_64-static` or [build from source](build.md).
- **CLI starts but CUDA is unavailable** — Check `fulgur -V -v` and
  `nvidia-smi`. Confirm a compute capability 7.5+ GPU and CUDA 13.x-compatible
  NVIDIA driver. Use `--backend cpu` while resolving driver issues.
