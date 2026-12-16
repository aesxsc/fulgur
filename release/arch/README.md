# Arch Linux packages

| Local recipe | Includes | Input |
| --- | --- | --- |
| [fulgur](PKGBUILD) | CPU CLI, shared library, C header, CMake and pkg-config files | `fulgur-0.1.0-beta.3.tar.gz` |
| [fulgur-cuda-bin](fulgur-cuda-bin/PKGBUILD) | CLI with CUDA encoding and CPU fallback | `Fulgur-0.1.0-beta.3-linux-x86_64-cuda.tar.gz` |

Both install `/usr/bin/fulgur` and `man fulgur` on x86-64. Choose one.
The CUDA package preserves the prebuilt executable. GPU encoding needs
a compatible NVIDIA driver. Use the separate CUDA SDK for development.
Downstream Arch packages can depend on `fulgur-cli` to accept either
edition, or on `libfulgur.so` for applications linked to the CPU library.

## Build and install

Copy the chosen `PKGBUILD`, `.SRCINFO` and verified release input into a
clean directory. With Arch's `base-devel` installed, run as a regular user.

```sh
export SOURCE_DATE_EPOCH=1797120000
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

Keep the recipes outside the source tarball they pin. CPU release 1
uses the reviewed source archive from sanitized commit
`cf3dbc26d6d604380b9c3f97dd7e8f4970076165`. To reproduce those bytes,
run in Bash with `pipefail` enabled.

```sh
git -C "$source_repo" archive --format=tar --prefix=fulgur-0.1.0-beta.3/ \
  cf3dbc26d6d604380b9c3f97dd7e8f4970076165 |
  gzip -n > fulgur-0.1.0-beta.3.tar.gz
```

Run `release/arch/stage-aur.sh "$project_url" "$assets" "$new_directory"`
with the intended GitHub project URL and the directory containing both
release inputs. The script checks the local hashes and generates separate
`PKGBUILD` and `.SRCINFO` pairs using the versioned release assets. The
new recipes increment `pkgrel` for the changed metadata. No upload occurs.

The three-argument command reproduces beta.3. For a new candidate,
supply the version without a leading `v` and both SHA-256 values from the
reviewed release manifest. Use the CUDA runtime tarball digest here.

```sh
release/arch/stage-aur.sh "$project_url" "$assets" "$new_directory" \
  "$version" "$source_sha256" "$cuda_runtime_sha256"
```

The destination appears only after both inputs pass verification.

Before submission, verify name availability, confirm public downloads
match the pinned hashes, run `makepkg --verifysource` without cached inputs,
and build in a clean Arch chroot. Review the
[AUR submission guidelines](https://wiki.archlinux.org/title/AUR_submission_guidelines).
Obtain explicit publication approval. Submit only the two recipe files
for each package.
