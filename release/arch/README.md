# Arch Linux package

This x86-64 recipe installs the CPU `fulgur` CLI, directory archiving through
the system libarchive, and the shared library with its C header and CMake
package files. Compression and decompression work without NVIDIA hardware,
drivers or the CUDA Toolkit. CMake and Ninja build the package, and Python
runs the archive integration checks.

## Local build

Copy `PKGBUILD` and `.SRCINFO` to a scratch directory. Place the reviewed
`fulgur-0.1.0-beta.1.tar.gz` source archive beside them. To recreate it,
set `source_repo` to the reviewed source repository and run these commands
from the scratch directory.

```sh
source_revision=9f04238a103dc99d6b7cad6bc194971e6eb8e589
git -C "$source_repo" archive --format=tar \
  --prefix=fulgur-0.1.0-beta.1/ "$source_revision" |
  gzip -n > fulgur-0.1.0-beta.1.tar.gz
export SOURCE_DATE_EPOCH=$(git -C "$source_repo" show -s --format=%ct "$source_revision")
```

With Arch's `base-devel` installed, build as a regular user. `makepkg` checks
the archive's SHA-256, runs the CTest suite and writes a pacman package.
Install the resulting file with pacman. Use the same command to upgrade an
earlier package.

```sh
makepkg --syncdeps --cleanbuild --check
pacman -Qip fulgur-0.1.0beta.1-2-x86_64.pkg.tar.zst
sudo pacman -U fulgur-0.1.0beta.1-2-x86_64.pkg.tar.zst
fulgur --version
fulgur --help
```

The installed package provides `man fulgur`. CMake projects can use
`find_package(Fulgur CONFIG REQUIRED)` and link `Fulgur::fulgur` with their
usual system search paths. Run `sudo pacman -R fulgur` to remove the package.

## Release source

Once the release has a public home, set `url` to the project page and use the
immutable release tarball URL in `source`. Retain the source directory name
or update `_source_dir` to match the archive. Verify the downloaded archive
and pin its SHA-256, then regenerate `.SRCINFO` with
`makepkg --printsrcinfo > .SRCINFO` and rebuild in a clean Arch chroot. Keep
the package recipe alongside the source archive so its checksum can pin the
archive bytes.
