# Distribution

Each Fulgur release publishes one universal download per mainstream platform,
one consolidated CPU/CUDA SDK per platform, a static Linux CPU fallback, and a
single aggregate `SHA256SUMS` manifest.

## Release assets

### Linux x86-64

| Asset | Contents |
| --- | --- |
| `Fulgur-<version>-linux-x86_64.tar.gz` | Universal CLI (glibc 2.34+, GPU + CPU), man page, shell completions, docs, notices |
| `fulgur-linux-x86_64-static` | Static musl CPU fallback (Alpine/musl, older glibc, scratch containers, CUDA-free hosts) |
| `install.sh` | POSIX installer verifying `SHA256SUMS`; selects the universal tarball on glibc 2.34+ and falls back to the static binary otherwise |
| `fulgur_<version>-1_amd64.deb` | Universal Debian/Ubuntu package |
| `fulgur-<version>-1.x86_64.rpm` | Universal Fedora/RHEL/SUSE package |
| `Fulgur-<version>-linux-x86_64-sdk.tar.gz` | Consolidated static `-fPIC` SDK: CPU (`libfulgur.a`, `Fulgur::fulgur`, `fulgur.pc`) and CUDA (`libfulgur_cuda.a`, `Fulgur::cuda`, `fulgur-cuda.pc`) |
| `fulgur-<version>.tar.gz` | Deterministic source tarball |
| `Fulgur-<version>-sbom.cdx.json` | CycloneDX 1.5 software bill of materials |
| `SHA256SUMS` | Aggregate SHA-256 manifest covering all Linux and Windows release files |

### Windows x64

| Asset | Contents |
| --- | --- |
| `Fulgur-<version>-windows-x64.zip` | Universal CLI (GPU + CPU; direct download, Scoop, and WinGet portable) |
| `Fulgur-<version>-windows-x64-sdk.zip` | Consolidated SDK: shared CPU (`fulgur.dll`/`fulgur.lib`, `Fulgur::fulgur`) and static CUDA (`fulgur_cuda.lib`, `Fulgur::cuda`) |

## Package managers and channels

| Channel | Status | Source in repository |
| --- | --- | --- |
| Signed APT & DNF (`aesxsc/fulgur-repo`) | Live | [`release/repositories.sh`](repositories.sh) |
| Homebrew tap (`aesxsc/tap/fulgur`, CPU source build) | Live | [`release/homebrew/fulgur.rb`](homebrew/fulgur.rb) |
| Scoop (`aesxsc/scoop-bucket`) | Live | [`release/scoop.py`](scoop.py) · [`release/windows-channels.md`](windows-channels.md) |
| PyPI (`fulgur-compress`, Linux x86-64 CPU wheels) | Live | [`bindings/python/`](../bindings/python/README.md) · [`release/python-wheels.sh`](python-wheels.sh) |
| WinGet (`Fulgur.Fulgur`) | Pending PR [`#522335`](https://github.com/microsoft/winget-pkgs/pull/522335) | [`release/winget.py`](winget.py) |
| Nix flake (`github:aesxsc/fulgur`, CPU source build) | Live (`flake.nix`; Nixpkgs [`#609541`](https://github.com/NixOS/nixpkgs/pull/609541) deferred) | [`flake.nix`](../flake.nix) · [`release/nix/package.nix`](nix/package.nix) · [`release/nix/README.md`](nix/README.md) |
| Arch Linux `PKGBUILD` (`fulgur-bin`) | Local `makepkg -si` | [`release/arch/fulgur-bin/PKGBUILD`](arch/fulgur-bin/PKGBUILD) · [`release/arch/stage-aur.sh`](arch/stage-aur.sh) |
| Channel manifest stager | Tool | [`release/stage_channels.py`](stage_channels.py) |

## Licensing and third-party notices

Fulgur's source code is BSD-3-Clause. Prebuilt universal packages include
redistributable NVIDIA CUDA runtime code, `libcubwt` (Apache-2.0), `libarchive`
(BSD-2-Clause), and `xxHash` (BSD-2-Clause). The static fallback links
MIT-licensed `musl`, `libarchive`, and `xxHash` with no CUDA code. Consolidated
SDK archives ship `xxHash`, `libcubwt`, and NVIDIA CUDA notices without
`libarchive`. Every package includes full notices under `share/doc/Fulgur/` (or
`/usr/share/doc/fulgur/` and `/usr/share/licenses/fulgur/`). See
[licenses/third-party.md](../licenses/third-party.md).

## Rebuilding and combining releases

- Linux tarballs and consolidated SDK: [`release/linux.sh`](linux.sh) (reproducibility checked by `tests/linux_package_reproducibility.sh`).
- Static Linux fallback: [`release/standalone.sh`](standalone.sh) (musl-static build on Alpine Linux).
- macOS tarballs: [`release/macos.sh`](macos.sh).
- Native `.deb` and `.rpm` packages: [`release/native.sh`](native.sh) (repackages the universal tarball without relinking).
- Signed APT and DNF snapshots: [`release/repositories.sh`](repositories.sh).
- Windows ZIP and consolidated SDK: [`release/windows.ps1`](windows.ps1).
- Combined Linux + Windows manifest and SBOM: [`release/merge_release.py`](merge_release.py).
- Channel manifest staging: [`release/stage_channels.py`](stage_channels.py).
- Portable Linux PyPI wheels (`fulgur-compress`): [`release/python-wheels.sh`](python-wheels.sh).
