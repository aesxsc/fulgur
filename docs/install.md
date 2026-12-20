# Install Fulgur

| Package | Choose it for |
| --- | --- |
| **CPU runtime** | The CLI on any supported Linux x86-64 machine |
| **CUDA runtime** | The CLI with an NVIDIA GPU and a compatible driver |
| **SDK** | C headers and libraries for your application |

Both runtimes can compress and restore on the CPU. The CUDA CLI needs a
compatible NVIDIA driver for GPU encoding and restoration. The CUDA SDK also needs a
compatible CUDA Toolkit at link time.

## Standalone executables

Download the [executable](../README.md#download--linux-x86-64) and its matching
`.sha256` from the same trusted release. Run these commands in the download
directory. For CUDA, change the filename suffix from `static` to `cuda`.

```bash
file=fulgur-linux-x86_64-static
sha256sum -- "$file" | cmp - "$file.sha256" &&
  chmod +x "$file" && "./$file" --version
```

To install or upgrade the verified executable for your account, run

```sh
sha256sum -- "$file" | cmp - "$file.sha256" &&
  install -Dm755 "$file" "$HOME/.local/bin/fulgur" &&
  export PATH="$HOME/.local/bin:$PATH" &&
  command -v fulgur && fulgur --version
```

If your shell does not already include that directory, add the `export`
line to its startup file. To uninstall this copy, run
`rm "$HOME/.local/bin/fulgur"`. Your archives stay in place.

The CPU executable is statically linked with glibc and runs without a system libc. The CUDA executable
uses the glibc 2.34+ loader, libc and libm. It runs on the CPU without a
GPU and needs an NVIDIA driver for GPU encoding and restoration. Neither CLI needs the
CUDA Toolkit. Keep the Linux notices file with redistributed binaries.

## Native packages

Use one runtime at a time on Linux x86-64. Download the package directly
from the release page. No package repository setup is required.

| System | CPU | NVIDIA GPU | CPU development |
| --- | --- | --- | --- |
| Debian, Ubuntu | `fulgur` | `fulgur-cuda` | `libfulgur-dev` |
| Fedora, Rocky Linux | `fulgur` | `fulgur-cuda` | `fulgur-devel` |
| Arch Linux | `fulgur` | `fulgur-cuda-bin` | Included in `fulgur` |

Get the file and its matching `.sha256` from a trusted release. A checksum
detects damage but cannot authenticate a compromised download site.
Run the check in the download directory, substituting the exact filename.

```bash
file=fulgur_0.1.0-beta.9-1_amd64.deb
sha256sum -- "$file" | cmp - "$file.sha256" && sudo apt install "./$file"
```

On Fedora or Rocky Linux replace `sudo apt install` with `sudo dnf install`.
On Arch use `sudo pacman -U`. Repeat with a newer file to upgrade.
Run `fulgur --version` and check `command -v fulgur` if an older per-user
installation shadows `/usr/bin/fulgur`. To uninstall, use `sudo apt remove`,
`sudo dnf remove` or `sudo pacman -R` followed by the installed package name.

The DEB and RPM development packages provide the static CPU library,
CMake and pkg-config metadata. They work alongside either runtime.
Use the [CUDA SDK archive](#sdk-packages) for the device API.

[Distribution status](../release/distribution.md)

## Linux x86-64

The prebuilt packages target glibc 2.34 or newer. Download the runtime archive
and matching `.sha256` file to the same directory. Use `cuda` in the filename
for the CUDA package.

```sh
archive=Fulgur-0.1.0-beta.9-linux-x86_64-cpu.tar.gz
if read -r expected _ < "$archive.sha256" &&
    checksum=$(sha256sum < "$archive") &&
    [ "${checksum%% *}" = "$expected" ]; then
    tar -xzf "$archive" && "./${archive%.tar.gz}/install.sh"
else
    printf 'Could not verify SHA-256 for %s\n' "$archive" >&2
    false
fi
```

The installer copies the CLI to `~/.local/bin` and installs the manual and
license notices under `~/.local/share`. Add `$HOME/.local/bin` to your shell's
PATH if needed, then run `fulgur --version` or `man fulgur`. Re-running the
installer upgrades the files in place. Pass a prefix as the first argument
to install elsewhere. The installer uses `flock` from util-linux. Use a
local prefix if your filesystem does not support the lock. If an install
or upgrade is interrupted, rerun the same installer with the same prefix
to finish it.

Use the extracted installer to remove a per-user installation. It preserves
files you have modified. Pass the same prefix if you installed elsewhere.

```sh
"./${archive%.tar.gz}/install.sh" --uninstall
```

For portable use, stop after extraction and run
`"./${archive%.tar.gz}/bin/fulgur" --version`.

## Arch Linux

Use the [native packages](#native-packages) with pacman. The CPU build
includes the shared library. Check dependent applications before switching
to the CUDA CLI. The AUR recipes have not been submitted.

## Windows x64

For Windows x64, [build from source](build.md) with Visual Studio.
The Linux packages above cannot be installed on Windows. See the
[Windows packaging guide](../release/windows-channels.md) for native
validation and installer requirements.

## SDK packages

Download the SDK archive and its matching `.sha256` file. Use `cuda` in
the filename for the CUDA SDK.

```sh
archive=Fulgur-0.1.0-beta.9-linux-x86_64-cpu-sdk.tar.gz
if read -r expected _ < "$archive.sha256" &&
    checksum=$(sha256sum < "$archive") &&
    [ "${checksum%% *}" = "$expected" ]; then
    tar -xzf "$archive"
else
    printf 'Could not verify SHA-256 for %s\n' "$archive" >&2
    false
fi
```

The extracted directory is the [CMake prefix](build.md#sdk-quick-start).
It contains the CLI, headers and static library. Both Linux CPU (`fulgur.pc`)
and CUDA (`fulgur-cuda.pc`) SDKs support
[pkg-config](build.md#build-with-pkg-config).

If the SDK archive includes `install.sh`, run it to install the development
files to a persistent Linux prefix (otherwise use the extracted directory
directly as the CMake prefix):

```sh
"./${archive%.tar.gz}/install.sh" "$HOME/.local"
```

Use the SDK installer for upgrades, or pass `--uninstall` before the prefix
to remove it. Point CMake at the destination prefix. Install the runtime in
a separate prefix if you want to maintain it independently.

The Linux CUDA SDK additionally includes `fulgur_cuda.h` for producing
archives from device buffers on a caller-owned CUDA stream. Link that API
with a compatible CUDA Toolkit and use the portable `fulgur.h` API when a
device-buffer integration is unnecessary.
