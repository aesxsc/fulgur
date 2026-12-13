# Arch Linux packages

| Local recipe | Includes | Input |
| --- | --- | --- |
| [fulgur](PKGBUILD) | CPU CLI, shared library, C header, CMake and pkg-config files | `fulgur-0.1.0-beta.1.tar.gz` |
| [fulgur-cuda-bin](fulgur-cuda-bin/PKGBUILD) | CLI with CUDA encoding and CPU fallback | `Fulgur-0.1.0-beta.1-linux-x86_64-cuda.tar.gz` |

Both install `/usr/bin/fulgur` and `man fulgur` on x86-64. Choose one.
The CUDA package preserves the prebuilt executable. GPU encoding needs
a compatible NVIDIA driver. Use the separate CUDA SDK for development.

## Build and install

Copy the chosen `PKGBUILD`, `.SRCINFO` and verified release input into a
clean directory. With Arch's `base-devel` installed, run as a regular user.

```sh
export SOURCE_DATE_EPOCH=1797033600
makepkg --printsrcinfo | cmp - .SRCINFO
makepkg --syncdeps --cleanbuild --check
package=$(makepkg --packagelist | sed -n '1p')
pacman -Qip "$package"
sudo pacman -U "$package"
fulgur --version
```

Use the same pacman command to upgrade. To switch editions, remove the
installed edition with `sudo pacman -R fulgur` or
`sudo pacman -R fulgur-cuda-bin`. Check reverse dependencies first. The
CUDA CLI cannot replace the shared library for an installed application.

For the CPU build, link `Fulgur::fulgur` after `find_package(Fulgur CONFIG REQUIRED)`
or use `pkg-config --cflags --libs fulgur`. CMake and Ninja build the
package, and Python runs the archive tests.

## Prepare AUR submissions

Keep the recipes outside the source tarball they pin. CPU release 19
uses the reviewed source archive from sanitized commit
`4eb5c358f5396d7841f560a51e8b59a1dc299b6d`. To reproduce those bytes,
run in Bash with `pipefail` enabled.

```sh
git -C "$source_repo" archive --format=tar --prefix=fulgur-0.1.0-beta.1/ \
  4eb5c358f5396d7841f560a51e8b59a1dc299b6d |
  gzip -n > fulgur-0.1.0-beta.1.tar.gz
```

Run `release/arch/stage-aur.sh "$project_url" "$assets" "$new_directory"`
with the intended GitHub project URL and the directory containing both
release inputs. The script checks the local hashes and generates separate
`PKGBUILD` and `.SRCINFO` pairs using the versioned release assets. The
new recipes increment `pkgrel` for the changed metadata. No upload occurs.

Before submission, verify name availability, confirm public downloads
match the pinned hashes, run `makepkg --verifysource` without cached inputs,
and build in a clean Arch chroot. Review the
[AUR submission guidelines](https://wiki.archlinux.org/title/AUR_submission_guidelines).
Obtain explicit publication approval. Submit only the two recipe files
for each package.
