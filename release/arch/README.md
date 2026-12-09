# Arch Linux package

This x86-64 recipe installs the CPU `fulgur` CLI, directory archiving through
the system libarchive, and the shared library with its C header and CMake
package files. Compression and decompression work without NVIDIA hardware,
drivers or the CUDA Toolkit. CMake and Ninja build the package, and Python
runs the archive integration checks.

## Local build

Copy `PKGBUILD` and `.SRCINFO` to a scratch directory. Place the reviewed
`fulgur-0.1.0-beta.1.tar.gz` source archive beside them. To recreate that
archive from the corresponding reviewed source commit, set `source_repo` and
`source_revision` and run this command from the scratch directory.

```sh
git -C "$source_repo" archive --format=tar \
  --prefix=fulgur-0.1.0-beta.1/ "$source_revision" |
  gzip -n > fulgur-0.1.0-beta.1.tar.gz
```

With Arch's `base-devel` installed, build as a regular user. `makepkg` checks
the archive's SHA-256, runs the CTest suite and writes a pacman package.

```sh
makepkg --syncdeps --cleanbuild --check
pacman -Qip fulgur-0.1.0beta.1-1-x86_64.pkg.tar.zst
pacman -Qlp fulgur-0.1.0beta.1-1-x86_64.pkg.tar.zst
```

## Release source

Once the release has a public home, set `url` to the project page and use the
immutable release tarball URL in `source`. Retain the source directory name
or update `_source_dir` to match the archive. Verify the downloaded archive
and pin its SHA-256, then regenerate `.SRCINFO` with
`makepkg --printsrcinfo > .SRCINFO` and rebuild in a clean Arch chroot. Keep
the package recipe alongside the source archive so its checksum can pin the
archive bytes.
