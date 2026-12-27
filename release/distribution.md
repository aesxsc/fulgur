# Fulgur distribution guide

## Linux x86-64 release assets

The Linux x86-64 `0.1.0` release contains **15 files**: 14 downloadable
artifacts (including `install.sh` and a deterministic CycloneDX 1.5 SBOM with
per-artifact dependency relationships) and one aggregate `SHA256SUMS` manifest
(no redundant per-file `.sha256` sidecars). See
[docs/install.md](../docs/install.md) for one-line installs and hardware
requirements.

| Asset | Purpose | Runtime requirements |
| --- | --- | --- |
| `install.sh` | Universal POSIX `sh` Linux installer (verifies `SHA256SUMS`) | `curl` or `wget`, `sha256sum`/`shasum` |
| `fulgur-linux-x86_64` | Universal Linux x86-64 CLI (GPU + automatic CPU fallback) | glibc 2.34+ (`libc`, `libm`); NVIDIA driver (SM 7.5+, branch 580+) optional |
| `fulgur-linux-x86_64-static` | Zero-dependency static CPU CLI (CUDA-free) | Any Linux x86-64 (including Alpine/musl) |
| `Fulgur-0.1.0-linux-x86_64.tar.gz` | Universal portable CLI + man + completions + notices + `install.sh` | glibc 2.34+ |
| `Fulgur-0.1.0-linux-x86_64-cpu-sdk.tar.gz` | Portable CPU CLI + static C SDK (`libfulgur.a`, headers, CMake, pkg-config) | glibc 2.34+ (CUDA-free) |
| `Fulgur-0.1.0-linux-x86_64-cuda-sdk.tar.gz` | Portable CLI + static C/CUDA SDK (`fulgur_cuda.h`, device & batched APIs) | glibc 2.34+, matching CUDA Toolkit at link time |
| `fulgur_0.1.0-1_amd64.deb`, `libfulgur-dev_0.1.0-1_amd64.deb` | Debian / Ubuntu packages (universal CLI + CUDA-free C SDK) | `libc6 (>= 2.34)` (`g++` for `-dev`) |
| `fulgur-0.1.0-1.x86_64.rpm`, `fulgur-devel-0.1.0-1.x86_64.rpm` | Fedora / Rocky Linux packages (universal CLI + CUDA-free C SDK) | `glibc >= 2.34` (`gcc-c++` for `-devel`) |
| `fulgur-0.1.0.tar.gz` | Deterministic sanitized source tarball (BSD-3-Clause + xxHash) | CMake 3.26+, C++17 compiler |
| `Fulgur-0.1.0-sbom.cdx.json` | Deterministic CycloneDX 1.5 SBOM mapping third-party components to each artifact | JSON |
| `Fulgur-0.1.0-linux-NOTICES.txt` | Consolidated third-party license notices | Redistribute alongside standalone binaries |
| `Fulgur-0.1.0-linux-relink.tar.gz` | Static glibc LGPL-2.1 relinking kit and upstream glibc source | Satisfies LGPL-2.1 §4(d) for `fulgur-linux-x86_64-static` |
| `SHA256SUMS` | Aggregate SHA-256 manifest covering all 14 files | Verify with `grep -Fx -- "$(sha256sum -- "$file")" SHA256SUMS` |

## Windows x64 release assets

Native Windows x64 builds are validated on Windows 11 with Visual Studio 2022
(static `/MT` runtime, zero VC++ redistributable dependencies) and CUDA 13.3
(SM 75/80/89/90/100/120 + SM 75 PTX), with `/experimental:deterministic` and
`/pathmap:` stripping local host paths from static libraries.

| Asset | Purpose | Runtime requirements |
| --- | --- | --- |
| `Fulgur-0.1.0-windows-x64-cuda.zip` | Portable Windows x64 CLI (GPU + automatic CPU fallback, Extreme BWT), docs, notices | Windows 10/11 x64; NVIDIA driver (SM 75+, branch 580+) optional |
| `Fulgur-0.1.0-windows-x64-cpu.zip` | Strictly CUDA-free portable Windows x64 CLI, docs, notices | Windows 10/11 x64 |
| `Fulgur-0.1.0-windows-x64-cpu-sdk.zip` | Relocatable shared C SDK (`fulgur.dll`, `fulgur.lib`, headers, CMake config, stream example) + CLI | Windows 10/11 x64 (CUDA-free; works with `/MD` and `/MT` consumers) |
| `Fulgur-0.1.0-windows-x64-cuda-sdk.zip` | Static C/CUDA SDK (`fulgur.lib`, `fulgur_cuda.h`, CMake config, CUDA device example) + CLI | Windows 10/11 x64, matching CUDA Toolkit at link time |

## Package channels

| Channel | Status | Location |
| --- | --- | --- |
| Arch Linux AUR (`fulgur-bin`, `fulgur`, `fulgur-cuda`) | Staged and container-verified; ready for publication | [`release/arch/`](arch/README.md) |
| APT / DNF metadata | Local `.deb`/`.rpm` assets verified on Ubuntu 22.04 and Fedora 43 | [`release/repositories.sh`](repositories.sh) |
| Homebrew | Source formula ready for Apple Silicon, Intel macOS, and Linux | [`release/homebrew/fulgur.rb`](homebrew/fulgur.rb) |
| Python (`fulgur`) | Source install (`pip install ./bindings/python`) + portable wheel builder (`release/python-wheels.sh`) | [`bindings/python/`](../bindings/python/README.md) |
| Windows x64 | Validated on Windows 11 x64 (CPU, CUDA, SDKs, Python wheels, Scoop/WinGet generators) | [`release/windows-channels.md`](windows-channels.md) |

## Redistribution obligations

Fulgur's source code is licensed under BSD-3-Clause. Prebuilt universal Linux
binaries (`fulgur-linux-x86_64`, `.deb`, `.rpm`, `Fulgur-0.1.0-linux-x86_64.tar.gz`,
and `-cuda-sdk`) statically include redistributable NVIDIA CUDA runtime code,
`libcubwt` (Apache-2.0), `libarchive` (BSD-2-Clause), and `xxHash`
(BSD-2-Clause); users requiring strictly CUDA-free binaries can use
`fulgur-linux-x86_64-static`, `Fulgur-0.1.0-linux-x86_64-cpu-sdk.tar.gz`, or a
`-DFULGUR_CUDA=OFF` source build.

Keep `Fulgur-0.1.0-linux-NOTICES.txt` alongside redistributed standalone
binaries. For `fulgur-linux-x86_64-static` (statically linked against Debian
GNU libc 2.41 under LGPL-2.1-or-later), accompany redistribution with
`Fulgur-0.1.0-linux-relink.tar.gz` or a written offer to provide it.
See [licenses/third-party.md](../licenses/third-party.md).

## Rebuilding packages from source

- Portable tarballs: [`release/linux.sh`](linux.sh) (x86-64 and AArch64; verified reproducible across `umask 022` and `umask 077` by `tests/linux_package_reproducibility.sh`) and [`release/macos.sh`](macos.sh).
- Native `.deb` and `.rpm` packages: [`release/native.sh`](native.sh) (repackages verified portable tarballs without relinking or stripping).
- Standalone binaries, relink kit, and notices: built reproducibly against Ubuntu 22.04 GCC 11.4 and Debian GNU libc 2.41.
- SBOM: [`release/sbom.py`](sbom.py) (`Fulgur-0.1.0-sbom.cdx.json`).
- AUR recipes: [`release/arch/stage-aur.sh`](arch/stage-aur.sh).
- Python wheels: [`release/python-wheels.sh`](python-wheels.sh).
