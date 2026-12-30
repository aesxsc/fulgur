# Distribution

Every Fulgur release publishes one universal download per mainstream platform,
one consolidated CPU/CUDA SDK per platform, a zero-dependency static Linux CPU
fallback, and a single aggregate `SHA256SUMS` manifest.

## Release assets

### Linux x86-64

| Asset | Contents |
| --- | --- |
| `Fulgur-<version>-linux-x86_64.tar.gz` | Universal CLI (glibc 2.34+; GPU + CPU), man page, shell completions, docs, notices |
| `fulgur-linux-x86_64-static` | Zero-dependency musl-static CPU fallback binary (Alpine/musl, older glibc, scratch containers, CUDA-free deployments) |
| `install.sh` | POSIX installer verifying `SHA256SUMS`; installs universal tarball on glibc 2.34+ and falls back to `fulgur-linux-x86_64-static` otherwise (supports `--static`) |
| `fulgur_<version>-1_amd64.deb` | Universal Debian/Ubuntu package |
| `fulgur-<version>-1.x86_64.rpm` | Universal Fedora/RHEL/SUSE package |
| `Fulgur-<version>-linux-x86_64-sdk.tar.gz` | Consolidated static `-fPIC` SDK: CPU (`libfulgur.a`, `Fulgur::fulgur`, `fulgur.pc`) + CUDA (`libfulgur_cuda.a`, `COMPONENTS CUDA` → `Fulgur::cuda`, `fulgur-cuda.pc`) |
| `fulgur-<version>.tar.gz` | Deterministic source tarball |
| `Fulgur-<version>-sbom.cdx.json` | CycloneDX 1.5 software bill of materials |
| `SHA256SUMS` | Single aggregate SHA-256 manifest covering all Linux and Windows release files |

### Windows x64

| Asset | Contents |
| --- | --- |
| `Fulgur-<version>-windows-x64.zip` | Universal CLI (GPU + CPU; direct download, WinGet portable, and Scoop) |
| `Fulgur-<version>-windows-x64-sdk.zip` | Consolidated SDK: shared CPU (`fulgur.dll`/`fulgur.lib`, `Fulgur::fulgur`) + static CUDA (`fulgur_cuda.lib`, `Fulgur::cuda`) |

## Package managers & downstream channels

| Channel | Source in repository |
| --- | --- |
| Arch Linux AUR (`fulgur-bin`) | [`release/arch/fulgur-bin/PKGBUILD`](arch/fulgur-bin/PKGBUILD) · [`release/arch/stage-aur.sh`](arch/stage-aur.sh) |
| Homebrew tap (`aesxsc/tap/fulgur`) | [`release/homebrew/fulgur.rb`](homebrew/fulgur.rb) |
| Nix / Nixpkgs (`pkgs/by-name/fu/fulgur`) | [`release/nix/package.nix`](nix/package.nix) · [`release/nix/README.md`](nix/README.md) |
| Windows WinGet & Scoop | [`release/winget.py`](winget.py) · [`release/scoop.py`](scoop.py) · [`release/windows-channels.md`](windows-channels.md) |
| Hosted APT & DNF/RPM repositories | [`release/repositories.sh`](repositories.sh) |
| Python PyPI (`fulgur-compress` → `import fulgur`) | [`bindings/python/`](../bindings/python/README.md) · [`release/python-wheels.sh`](python-wheels.sh) |
| One-command channel manifest stager | [`release/stage_channels.py`](stage_channels.py) (stamps Homebrew, AUR, Nixpkgs, Scoop, and WinGet from `SHA256SUMS`) |

## Licensing and third-party notices

Fulgur's source code is BSD-3-Clause. Prebuilt universal runtime packages
include redistributable NVIDIA CUDA runtime code, `libcubwt` (Apache-2.0),
`libarchive` (BSD-2-Clause), and `xxHash` (BSD-2-Clause). The static fallback
`fulgur-linux-x86_64-static` links MIT-licensed `musl`, `libarchive`, and
`xxHash` with zero CUDA code. Consolidated SDK archives ship `xxHash`,
`libcubwt`, and NVIDIA CUDA notices without `libarchive`. Every archive ships
its full license notices under `share/doc/Fulgur/` (or `/usr/share/doc/fulgur/`
and `/usr/share/licenses/fulgur/`). See
[licenses/third-party.md](../licenses/third-party.md).

## Rebuilding & combining releases

- Portable Linux tarballs & consolidated SDK: [`release/linux.sh`](linux.sh) (verified bit-identical across `umask 022` and `umask 077` by `tests/linux_package_reproducibility.sh`).
- Static Linux fallback: [`release/standalone.sh`](standalone.sh) (reproducible musl-static build on Alpine Linux).
- Portable macOS tarballs: [`release/macos.sh`](macos.sh).
- Native `.deb` and `.rpm` packages: [`release/native.sh`](native.sh) (repackages the verified universal runtime tarball without relinking).
- Signed APT and DNF/RPM repository snapshots: [`release/repositories.sh`](repositories.sh).
- Windows ZIP & consolidated SDK: [`release/windows.ps1`](windows.ps1).
- Combined Linux + Windows aggregate manifest & SBOM: [`release/merge_release.py`](merge_release.py).
- One-command downstream channel staging (Homebrew, AUR, Nixpkgs, Scoop, WinGet): [`release/stage_channels.py`](stage_channels.py).
- Portable Linux PyPI wheels (`fulgur-compress`): [`release/python-wheels.sh`](python-wheels.sh).
