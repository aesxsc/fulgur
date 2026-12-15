# Homebrew and Nix on Linux

These local x86-64 recipes install the CPU CLI, manual, headers and library.
Neither requires CUDA. They are independent of Homebrew Core and nixpkgs.
Both recipes pin beta.2. Use the matching beta.2 assets even when running
the examples from a newer source checkout.
Run the examples from the source root with `ASSETS` set to the absolute path
of the directory containing the [verified release files](../../docs/install.md).

## Homebrew tap

Use the CPU SDK archive, which contains the CLI and static library. The
generator requires Python 3.11 or newer and checks the pinned SHA-256.

```sh
tap="$(brew --repository)/Library/Taps/local/homebrew-fulgur"
git init -q "$tap"
python3 release/channels/prepare.py "$ASSETS" "$tap"
brew install local/fulgur/fulgur
brew test local/fulgur/fulgur
```

Use `brew --prefix fulgur` for the CMake prefix. Regenerate the formula for
each new release and run `brew upgrade local/fulgur/fulgur`. To remove it,
run `brew uninstall local/fulgur/fulgur` followed by `brew untap local/fulgur`.

For a [dedicated tap](https://docs.brew.sh/How-to-Create-and-Maintain-a-Tap),
run the generator with a separate tap checkout as the second argument and
`--github OWNER/REPOSITORY` naming the approved public source project.
Review the generated `Formula/fulgur.rb` and check the release URL before
submission. The default local formula refers to a directory on this machine
and must stay local.

## Nix

The [derivation](package.nix) builds the source archive with CMake and
libarchive 3.8 or newer, then checks directory extraction. Use a recent
nixpkgs channel. Import the exact archive into the store first so a
sandboxed build does not need access to the download directory.

```sh
nix-store --add-fixed sha256 "$ASSETS/fulgur-0.1.0-beta.2.tar.gz"
nix-build --argstr releaseBase "file:$ASSETS" -E '
  { releaseBase }: (import <nixpkgs> {}).callPackage ./release/channels/package.nix {
    inherit releaseBase;
  }'
./result/bin/fulgur --version
```

The result includes a shared library and both CMake and pkg-config metadata.
Removing the `result` symlink releases this build’s garbage collection root.

For NixOS, copy `package.nix` beside the system configuration and add
`(pkgs.callPackage ./package.nix { inherit releaseBase; })` to
`environment.systemPackages`. Define `releaseBase` in the module as the
approved HTTPS release directory ending in `/releases/download/v0.1.0-beta.2`.
Update the version, hash and directory together on upgrades. Remove the list
entry to uninstall and apply the configuration with `nixos-rebuild switch`.
