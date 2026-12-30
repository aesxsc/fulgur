# Arch Linux AUR package

Fulgur publishes one recommended AUR package:

| Package | Build | Installs | Dependencies |
| --- | --- | --- | --- |
| [`fulgur-bin`](fulgur-bin/PKGBUILD) | Prebuilt (GPU + CPU) | Universal Linux x86-64 CLI (runs on CPU everywhere and accelerates automatically on NVIDIA GPUs without CUDA Toolkit), man page, shell completions, license notices | `glibc>=2.34` (`nvidia-utils` optional at runtime) |

For custom source builds or C/CUDA development libraries on Arch Linux, build
from source following [`docs/build.md`](../../docs/build.md).

## Staging a verified AUR submission

Run `stage-aur.sh` against a verified release upload directory containing
`SHA256SUMS` to pin the release digest and generate `.SRCINFO` without fetching
unpublished URLs:

```sh
release/arch/stage-aur.sh https://github.com/aesxsc/fulgur /path/to/upload /path/to/aur-stage 0.1.0
```

Before pushing to `aur.archlinux.org`:
1. Confirm public release assets are live and match `SHA256SUMS`.
2. Run `makepkg --verifysource` and build the package in a clean Arch environment.
3. Submit only `PKGBUILD` and `.SRCINFO`.
