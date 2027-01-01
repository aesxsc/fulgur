# Nix packaging

Fulgur provides a root [`flake.nix`](../../flake.nix) for direct installation
and a standalone [`package.nix`](package.nix) following the Nixpkgs
`pkgs/by-name` layout (`pkgs/by-name/fu/fulgur/package.nix`). Upstream Nixpkgs
inclusion ([NixOS/nixpkgs#609541](https://github.com/NixOS/nixpkgs/pull/609541))
was deferred until the project has broader adoption.

## Install with Nix flakes

Run or install the portable CPU binary directly from GitHub (`FULGUR_CUDA=OFF`,
supporting Linux x86-64, Linux ARM64, and macOS):

```sh
nix run github:aesxsc/fulgur -- --version
nix profile install github:aesxsc/fulgur
```

## Local build

Build from a local checkout without flakes:

```sh
nix-build -E 'with import <nixpkgs> {}; callPackage ./release/nix/package.nix {}'
./result/bin/fulgur --version
```

## Staging a release update

Run [`release/stage_channels.py`](../stage_channels.py) against a verified
release upload directory to stamp the new version and SRI `sha256-...` hash
from `fulgur-<version>.tar.gz`:

```sh
python3 release/stage_channels.py \
    --version 0.1.0 \
    --upload-dir path/to/upload \
    --output-dir out/channels
```

The staged derivation is written to
`out/channels/nix/pkgs/by-name/fu/fulgur/package.nix`. Format with `nixfmt` and
verify `nix-build -A fulgur` and `nix-build -A fulgur.tests.version` before
opening a Nixpkgs PR.
