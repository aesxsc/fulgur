# Fulgur distribution guide

## Linux x86-64 release assets

The Linux x86-64 release contains 15 files: 14 downloadable artifacts and one
aggregate `SHA256SUMS` manifest (no redundant per-file `.sha256` sidecars).
See [docs/install.md](../docs/install.md) for one-line installs and hardware
requirements.

| Asset | Purpose | Runtime requirements |
| --- | --- | --- |
| `fulgur-linux-x86_64-cuda` | Standalone CUDA CLI (GPU + CPU fallback) | glibc 2.34+, NVIDIA driver (SM 7.5+) for GPU |
| `fulgur-linux-x86_64-static` | Zero-dependency static CPU CLI | Any Linux x86-64 (including Alpine/musl) |
| `Fulgur-0.1.0-rc.4-linux-x86_64-cuda.tar.gz` | Portable CUDA CLI + man + completions + `install.sh` | glibc 2.34+ |
| `Fulgur-0.1.0-rc.4-linux-x86_64-cpu-sdk.tar.gz` | Portable CPU CLI + static C SDK (`libfulgur.a`, headers, CMake, pkg-config) | glibc 2.34+ |
| `Fulgur-0.1.0-rc.4-linux-x86_64-cuda-sdk.tar.gz` | Portable CUDA CLI + static C/CUDA SDK (`fulgur_cuda.h`, device API) | glibc 2.34+, matching CUDA Toolkit at link time |
| `fulgur_0.1.0-rc.4-1_amd64.deb`, `fulgur-cuda_0.1.0-rc.4-1_amd64.deb`, `libfulgur-dev_0.1.0-rc.4-1_amd64.deb` | Debian / Ubuntu packages | `libc6 (>= 2.34)` (`g++` for `-dev`) |
| `fulgur-0.1.0-rc.4-1.x86_64.rpm`, `fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm`, `fulgur-devel-0.1.0-rc.4-1.x86_64.rpm` | Fedora / Rocky Linux packages | `glibc >= 2.34` (`gcc-c++` for `-devel`) |
| `fulgur-0.1.0-rc.4.tar.gz` | Deterministic sanitized source tarball | CMake 3.26+, C++17 compiler |
| `Fulgur-0.1.0-rc.4-linux-NOTICES.txt` | Consolidated third-party license notices | Redistribute alongside standalone binaries |
| `Fulgur-0.1.0-rc.4-linux-relink.tar.gz` | Static glibc LGPL-2.1 relinking kit and upstream glibc source | Satisfies LGPL-2.1 §4(d) for `fulgur-linux-x86_64-static` |
| `SHA256SUMS` | Aggregate SHA-256 manifest covering all 14 files | Verify with `grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS` |

## Package channels

| Channel | Status | Location |
| --- | --- | --- |
| Arch Linux AUR (`fulgur`, `fulgur-bin`, `fulgur-cuda`, `fulgur-cuda-bin`) | Staged and container-verified; awaiting public launch authorization | [`release/arch/`](arch/README.md) |
| APT / DNF metadata | Local `.deb`/`.rpm` assets verified on Ubuntu 22.04 and Fedora 43; hosted repository helper available | [`release/repositories.sh`](repositories.sh) |
| Homebrew / Nix | Source formulas planned after the public tag is live | — |
| Python (`fulgur`) | Source install via `pip install ./bindings/python`; not yet uploaded to PyPI | [`bindings/python/`](../bindings/python/README.md) |
| Windows x64 | Source build only; prebuilt binaries, WinGet, and Scoop held pending native Windows validation | [`release/windows-channels.md`](windows-channels.md) |

## Redistribution obligations

Keep `Fulgur-0.1.0-rc.4-linux-NOTICES.txt` alongside redistributed standalone
binaries. For `fulgur-linux-x86_64-static` (statically linked against Debian
GNU libc 2.41 under LGPL-2.1-or-later), accompany redistribution with
`Fulgur-0.1.0-rc.4-linux-relink.tar.gz` or a written offer to provide it.
See [licenses/third-party.md](../licenses/third-party.md).

## Rebuilding packages from source

- Portable tarballs: [`release/linux.sh`](linux.sh) (verified reproducible across `umask 022` and `umask 077` by `tests/linux_package_reproducibility.sh`).
- Native `.deb` and `.rpm` packages: [`release/native.sh`](native.sh) (repackages verified portable tarballs without relinking or stripping).
- Standalone binaries, relink kit, and notices: built reproducibly against Ubuntu 22.04 GCC 11.4 and Debian GNU libc 2.41 (`Fulgur-0.1.0-rc.4-linux-relink.tar.gz` ships the full `standalone.sh` recipe and relink instructions).
- AUR recipes: [`release/arch/stage-aur.sh`](arch/stage-aur.sh).
