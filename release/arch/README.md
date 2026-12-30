# Arch Linux packaging

Fulgur maintains one Arch package recipe for the universal prebuilt Linux x86-64
CLI (`fulgur-bin`):

| Package | Build | Installs | Dependencies |
| --- | --- | --- | --- |
| [`fulgur-bin`](fulgur-bin/PKGBUILD) | Prebuilt GPU + CPU | Universal Linux x86-64 CLI (runs on CPU everywhere and uses NVIDIA GPUs automatically without the CUDA Toolkit), man page, shell completions, license notices | `glibc>=2.34` (`nvidia-utils` optional at runtime) |

`fulgur-bin` is not yet published on `aur.archlinux.org`. Until the AUR package
is uploaded, install directly from the pinned `PKGBUILD` in this directory:

```sh
cd release/arch/fulgur-bin
makepkg -si
```

For custom source builds or C/CUDA libraries on Arch Linux, follow
[`docs/build.md`](../../docs/build.md).

## Staging a verified AUR update

Run `stage-aur.sh` against a verified release upload directory containing
`SHA256SUMS` to pin the release digest and generate `.SRCINFO`:

```sh
release/arch/stage-aur.sh https://github.com/aesxsc/fulgur /path/to/upload /path/to/aur-stage 0.1.0
```

Before pushing to `aur.archlinux.org`:
1. Confirm the public release assets match `SHA256SUMS`.
2. Run `makepkg --verifysource` and build in a clean Arch environment.
3. Commit only `PKGBUILD` and `.SRCINFO`.
