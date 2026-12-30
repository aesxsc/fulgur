# Nix / Nixpkgs packaging

[`package.nix`](package.nix) follows the Nixpkgs `pkgs/by-name` layout
(`pkgs/by-name/fu/fulgur/package.nix`) for clean upstream submission to
`NixOS/nixpkgs`.

## Staging a release

Run [`release/stage_channels.py`](../stage_channels.py) against a verified
release upload directory to stamp the exact version and SRI `sha256-...` hash
from `fulgur-<version>.tar.gz`:

```sh
python3 release/stage_channels.py \
    --version 0.1.0 \
    --upload-dir path/to/upload \
    --output-dir out/channels
```

The finalized derivation is written to
`out/channels/nix/pkgs/by-name/fu/fulgur/package.nix`.

## Local build & Nixpkgs submission

```sh
# Local build with nixpkgs:
nix-build -E 'with import <nixpkgs> {}; callPackage ./out/channels/nix/pkgs/by-name/fu/fulgur/package.nix {}'
./result/bin/fulgur --version

# Upstream Nixpkgs PR:
# 1. Copy package.nix to pkgs/by-name/fu/fulgur/package.nix in a NixOS/nixpkgs fork.
# 2. Add your maintainer entry under meta.maintainers (if registered in maintainers/maintainer-list.nix).
# 3. Format with `nixfmt` and verify `nix-build -A fulgur` and `nix-build -A fulgur.tests.version`.
```

Note: The Nixpkgs `package.nix` builds the portable CPU binary (`FULGUR_CUDA=OFF`)
to comply with Nixpkgs unfree/Hydra build defaults and support Linux x86-64,
Linux ARM64, and macOS.
