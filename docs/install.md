# Install Fulgur

| Package | Choose it for |
| --- | --- |
| **CPU runtime** | The CLI on any supported Linux x86-64 machine |
| **CUDA runtime** | The CLI with an NVIDIA GPU and a compatible driver |
| **SDK** | C headers and libraries for your application |

Both runtimes can compress and restore on the CPU. The CUDA CLI needs a
compatible NVIDIA driver for GPU encoding. The CUDA SDK also needs a
compatible CUDA Toolkit at link time.

## Linux x86-64

The prebuilt packages target glibc 2.34 or newer. Download the runtime archive
and matching `.sha256` file to the same directory. Use `cuda` in the filename
for the CUDA package.

```sh
archive=Fulgur-0.1.0-beta.1-linux-x86_64-cpu.tar.gz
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
to install elsewhere.

Use the extracted installer to remove a per-user installation. It preserves
files you have modified. Pass the same prefix if you installed elsewhere.

```sh
"./${archive%.tar.gz}/install.sh" --uninstall
```

For portable use, stop after extraction and run
`"./${archive%.tar.gz}/bin/fulgur" --version`.

## Arch Linux

Download the `fulgur-*.pkg.tar.zst` package and matching SHA-256 sidecar.
Verify it before installing with `sudo pacman -U` followed by the package
filename. This package includes the CPU CLI, C headers and shared library.

## Windows x64

Save the portable ZIP or installer and its `.sha256` file
in the same directory. Open PowerShell in that directory and verify the
download. Use `cuda` for the CUDA package or `.exe` for the installer.

```powershell
$package = 'Fulgur-0.1.0-beta.1-windows-x64-cpu.zip'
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
archive=Fulgur-0.1.0-beta.1-linux-x86_64-cpu-sdk.tar.gz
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
It contains the CLI, headers and static library. The Linux CPU SDK also
supports [pkg-config](build.md#build-with-pkg-config).

The Linux CUDA SDK additionally includes `fulgur_cuda.h` for producing
archives from device buffers on a caller-owned CUDA stream. Link that API
with a compatible CUDA Toolkit and use the portable `fulgur.h` API when a
device-buffer integration is unnecessary.

On Windows, download `Fulgur-0.1.0-beta.1-windows-x64-cpu-sdk.zip` and its
matching `.sha256` file. Use the SDK filename as `$package` in the
[Windows verification and extraction commands](#windows-x64). The extracted
directory is the CMake prefix. It includes the CLI, C headers, CMake package,
MSVC import library and `bin/fulgur.dll`. Keep the DLL alongside your
application when deploying it.
