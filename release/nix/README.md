# Nix / Nixpkgs packaging

[`package.nix`](package.nix) follows the Nixpkgs `pkgs/by-name` layout
(`pkgs/by-name/fu/fulgur/package.nix`) and pins the `v0.1.0` source tarball SRI
hash. Upstream inclusion is tracked in
[NixOS/nixpkgs#609541](https://github.com/NixOS/nixpkgs/pull/609541).

## Local build

Build the portable CPU binary directly from this checkout (`FULGUR_CUDA=OFF`,
supporting Linux x86-64, Linux ARM64, and macOS):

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
