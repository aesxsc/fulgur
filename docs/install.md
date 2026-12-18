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

Run `./fulgur-linux-x86_64-static data.csv` directly. To use `fulgur` from
any directory, put the verified file on your PATH as `fulgur`, for example
with `install -Dm755 "$file" ~/.local/bin/fulgur`.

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
file=fulgur_0.1.0-beta.6-1_amd64.deb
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

[Homebrew and Nix on Linux](../release/channels/README.md) ·
[Distribution status](../release/distribution.md)

## Linux x86-64

The prebuilt packages target glibc 2.34 or newer. Download the runtime archive
and matching `.sha256` file to the same directory. Use `cuda` in the filename
for the CUDA package.

```sh
archive=Fulgur-0.1.0-beta.6-linux-x86_64-cpu.tar.gz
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

Windows packages await native validation. See the
[WinGet and Scoop instructions](../release/windows-channels.md) for channel status.

Save the portable ZIP or installer and its `.sha256` file
in the same directory. Open PowerShell in that directory and verify the
download. Use `cuda` for the CUDA package or `.exe` for the installer.

```powershell
$package = 'Fulgur-0.1.0-beta.2-windows-x64-cpu.zip'
$expected = ((Get-Content -LiteralPath "$package.sha256" -Raw -ErrorAction Stop).Trim() -split '\s+')[0]
if ((Get-FileHash -LiteralPath $package -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) {
    throw "SHA-256 checksum mismatch for $package"
}
```

For the portable ZIP, extract it into the current directory and run Fulgur.

```powershell
Expand-Archive -LiteralPath $package -DestinationPath . -ErrorAction Stop
$folder = [System.IO.Path]::GetFileNameWithoutExtension($package)
& ".\$folder\bin\fulgur.exe" --version
```

If you downloaded the installer, run the verified `.exe`, open a new terminal,
and run `fulgur --version`.

The [CLI guide](usage.md) assumes `fulgur` is on PATH. For the portable Windows ZIP, use
the full executable path or add its `bin` directory to PATH.

See the [build guide](build.md) to build from source or create packages.
The unpacked packages include the installation, build and command-line guides
at `share/doc/Fulgur/install.md`, `share/doc/Fulgur/build.md` and
`share/doc/Fulgur/usage.md` under the package directory.

## SDK packages

Download the SDK archive and its matching `.sha256` file. Use `cuda` in
the filename for the CUDA SDK.

```sh
archive=Fulgur-0.1.0-beta.6-linux-x86_64-cpu-sdk.tar.gz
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

On Windows, download `Fulgur-0.1.0-beta.2-windows-x64-cpu-sdk.zip` and its
matching `.sha256` file. Use the SDK filename as `$package` in the
[Windows verification and extraction commands](#windows-x64). The extracted
directory is the CMake prefix. It includes the CLI, C headers, CMake package,
MSVC import library and `bin/fulgur.dll`. Keep the DLL alongside your
application when deploying it.
