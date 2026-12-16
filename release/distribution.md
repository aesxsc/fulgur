# Distribution

The first beta targets direct Linux downloads. Package feeds and registry submissions are separate releases.

| Channel | Tested locally | Before publication |
| --- | --- | --- |
| GitHub Releases | Static CPU and CUDA executables, runtime and SDK archives, tagged source and checksums | Verify downloaded files against the reviewed manifest |
| Debian 12, Ubuntu 22.04 | DEB install, upgrade, removal and signed APT feed | Production signing key and HTTPS host |
| Fedora 43, Rocky Linux 9 | RPM install, upgrade, removal and signed DNF feed | Production signing key and HTTPS host |
| Arch Linux | CPU and CUDA packages with pacman, offline AUR builds, installation and removal | Verify public sources and rebuild in clean chroots before AUR submission |
| [Homebrew on Linux](channels/README.md#homebrew-tap) | CPU SDK tap install, formula test and removal | Test the published asset URL and tap upgrades |
| [Nix](channels/README.md#nix) | CPU source build and install check in a container | Test sandboxed fetch and NixOS activation |
| [Windows](windows-channels.md) | WinGet and Scoop manifest fixtures | Native ZIP, installer, SDK, signing and package manager checks |

The Linux container checks exercise CPU fallback in the CUDA package.
They do not measure GPU performance. Windows validation is independent.

## Standalone Linux builds

Extract the release's Linux relink kit. For beta.2, run `chmod u+x relink`
after extraction to enter the directory. To relink the supplied objects,
follow `relink/README`.

For a full rebuild, use the kit's `relink/standalone.sh`. Its checksums
identify the exact source and CUDA inputs for that release. Run the script
with Bash from an empty directory on Ubuntu 22.04 x86-64. Pass the directory
containing the release source and CUDA runtime
tarballs, then a directory containing `libarchive-3.8.11.tar.gz` and the
four glibc files named in the script from the [Debian package pool](https://deb.debian.org/debian/pool/main/g/glibc/).
Use GCC 11.4.0 and libc6-dev 2.35-0ubuntu3.19 for compilation. The final link uses
Debian glibc 2.41-12+deb13u5. The script
checks the pinned inputs and writes both executables, notices, a relink archive and checksums
to `standalone/`. Use the release source asset, as GitHub generates its own
source snapshots with different checksums.

## Build DEB and RPM files

Use Ubuntu 22.04 x86-64 with `dpkg-dev rpm xz-utils` and the three
verified runtime and CPU SDK archives in `assets/`. Export
`MAINTAINER_EMAIL` with the public package contact. Run from the source root.

```sh
bash release/native.sh assets packages
bash release/native.sh assets repeat
cmp packages/SHA256SUMS repeat/SHA256SUMS
```

On main, the two-argument form uses the beta.3 pins. The frozen beta.3
source predates these pins. When building from that tarball or packaging
another release, pass
the version without a leading `v` and the three SHA-256 values from its
reviewed manifest, in runtime CPU, runtime CUDA and CPU SDK order.

```sh
bash release/native.sh assets packages "$version" "$cpu_sha" "$cuda_sha" "$sdk_sha"
```

The script verifies the input checksums and checks the CLI and SDK versions.
For development rehearsals, pass the full version, such as `0.1.0-dev.4`.
Both package formats use `~` for the prerelease suffix so the final release
sorts later. Keep `dev` snapshots out of the beta feed. They sort after
`beta` packages with the same numeric version. The script fixes the build
timestamp, preserves the binaries and installs the RPM library under
`/usr/lib64`. Increment the packaging revision when replacing a published
package. Use `DEB_ONLY=1` for a DEB-only build. Compare unsigned files before
signing.

## Sign a snapshot

Install `apt-utils createrepo-c gnupg` alongside RPM. Review the six
packages and their manifest before signing. Set `FINGERPRINT` to the full
fingerprint of the signing key. Use a disposable key for local tests.

```sh
bash release/repositories.sh packages snapshot "$FINGERPRINT"
```

This creates a new local tree with APT suite `beta`, component `main`,
signed RPM copies and signed repository metadata. Signatures and feed
dates vary. Keep the unsigned build manifest separate from signed files.

To test, mount `packages` at `/packages`, `snapshot` at `/repo` and
[the smoke test](../tests/native-packages.sh) at `/check`, all read-only
in a disposable container. Run `bash /check` as container root with
networking disabled. Mount the previous release at `/previous` for upgrade checks.
Run `bash /check sdk` in an image with a C and C++ toolchain, CMake,
make and pkg-config for downstream integration.

Only after approval, serve the snapshot over HTTPS. Distribute the public
key through a trusted channel and confirm its fingerprint independently.
Scope [APT trust](https://manpages.debian.org/bookworm/apt/apt-secure.8.en.html)
to the feed with `Signed-By`. Enable both package and metadata checks in
[DNF](https://dnf.readthedocs.io/en/latest/conf_ref.html).
Replace the example host before enabling either configuration.

`/etc/apt/sources.list.d/fulgur.sources`

```text
Types: deb
URIs: https://packages.example.org/apt
Suites: beta
Components: main
Architectures: amd64
Signed-By: /etc/apt/keyrings/fulgur.asc
```

`/etc/yum.repos.d/fulgur.repo`

```ini
[fulgur]
name=Fulgur beta
baseurl=https://packages.example.org/rpm/x86_64
gpgkey=file:/etc/pki/rpm-gpg/fulgur.asc
gpgcheck=1
repo_gpgcheck=1
enabled=1
```
