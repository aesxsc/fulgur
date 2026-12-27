# Arch Linux AUR packages

Fulgur provides three AUR packages covering a zero-compile universal binary
(GPU + CPU) and source builds with shared or CUDA development libraries:

| Package | Build | Installs | Dependencies |
| --- | --- | --- | --- |
| [`fulgur-bin`](fulgur-bin/PKGBUILD) | Prebuilt (GPU + CPU) | Universal Linux x86-64 CLI (no CUDA Toolkit required; runs on CPU-only hosts and accelerates on NVIDIA GPUs), man, completions | `glibc>=2.34` (`nvidia-utils` optional at runtime) |
| [`fulgur`](PKGBUILD) | Source (CPU) | CLI, `libfulgur.so`, `fulgur.h`, CMake, pkg-config, man, completions | `glibc`, `libarchive>=3.8` |
| [`fulgur-cuda`](fulgur-cuda/PKGBUILD) | Source (CUDA + BWT) | Locally compiled CUDA CLI (`CUDAARCHS` overrideable), static `-fPIC` `libfulgur.a`, `fulgur.h`, `fulgur_cuda.h`, CMake, `fulgur-cuda.pc`, man, completions | `glibc`, `libarchive>=3.8` (`cuda` at build, `nvidia-utils` optional at runtime) |

All three packages provide `fulgur-cli` and conflict with each other on
`/usr/bin/fulgur`. The CPU source build (`fulgur`) also provides `libfulgur.so`
for downstream packages linked against the shared library.

## Staging verified AUR submissions

Run `stage-aur.sh` against a verified release upload directory containing
`SHA256SUMS` to pin exact release digests and generate `.SRCINFO` for all three
packages without fetching unpublished URLs:

```sh
release/arch/stage-aur.sh https://github.com/aesxsc/fulgur /path/to/upload /path/to/aur-stage 0.1.0
```

Before pushing to `aur.archlinux.org`:
1. Confirm public release assets are live and match every digest in `SHA256SUMS`.
2. Run `makepkg --verifysource` and build each package in a clean Arch environment.
3. Submit only `PKGBUILD` and `.SRCINFO` to each AUR repository.
