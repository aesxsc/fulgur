# Fulgur

Fulgur is a lossless compression tool and C library for Linux and Windows.
It compresses files, directories and streams using a CPU or NVIDIA GPU.
Either build can restore archives from both encoders on the CPU.

Fulgur is beta software. The archive format and C API are under active
compatibility review.

## Install

Choose the CPU package for general use. Choose the CUDA package to enable
GPU compression with a supported NVIDIA GPU and driver. Both packages can
compress and restore data on the CPU without a CUDA Toolkit.

**Linux x86-64.** The prebuilt packages target glibc 2.34 or newer and
are tested on Ubuntu 22.04. Save the runtime archive and its `.sha256` file
in the same directory and run the following commands there. For the CUDA
package, use `cuda` in the archive name.

```sh
archive=Fulgur-0.1.0-beta.1-linux-x86_64-cpu.tar.gz
if read -r expected _ < "$archive.sha256" &&
    checksum=$(sha256sum < "$archive") &&
    [ "${checksum%% *}" = "$expected" ]; then
    tar -xzf "$archive" &&
        "./${archive%.tar.gz}/bin/fulgur" --version
else
    printf 'Could not verify SHA-256 for %s\n' "$archive" >&2
    false
fi
```

From the download directory, add the extracted CLI to PATH for this shell
or open its manual directly.

```sh
export PATH="$PWD/${archive%.tar.gz}/bin:$PATH"
man -l "${archive%.tar.gz}/share/man/man1/fulgur.1"
```

To install the verified CLI and manual for your user account, run these
commands from the download directory. Repeating them replaces the copies
at these paths.

```sh
install -Dm755 "${archive%.tar.gz}/bin/fulgur" "$HOME/.local/bin/fulgur" &&
    install -Dm644 "${archive%.tar.gz}/share/man/man1/fulgur.1" "$HOME/.local/share/man/man1/fulgur.1" &&
    "$HOME/.local/bin/fulgur" --version
```

If a new terminal cannot find `fulgur`, add `$HOME/.local/bin` to PATH in
your shell's startup configuration. Use `man fulgur` for the installed
manual. To uninstall, remove `$HOME/.local/bin/fulgur` and
`$HOME/.local/share/man/man1/fulgur.1`.

**Windows x64.** Save the portable ZIP or installer and its `.sha256` file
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

The examples below use `fulgur` on PATH. For the portable Windows ZIP, use
the full executable path or add its `bin` directory to PATH.

See the [build guide](docs/build.md) to build from source or create packages.
The unpacked packages include the build and command-line guides at
`share/doc/Fulgur/build.md` and `share/doc/Fulgur/usage.md` under the
package directory.

## Quick start

Compress an existing file such as `report.bin`, verify the archive, and restore it to a new name.

```sh
fulgur report.bin
fulgur --test report.bin.fg
fulgur -d -o report.restored report.bin.fg
```

Add `--stream-checksum` when creating an archive to protect the complete
compressed stream against corruption. Checked archives require a version
that understands the checked-stream format. The current version also
restores older archives.

Compare the restored bytes with `cmp report.bin report.restored` on Linux
or `fc.exe /b report.bin report.restored` on Windows.

Archive an existing directory `project`, list its members, and extract them
under `restored/project`.

```sh
fulgur -a -o project.tar.fg project/
fulgur --list project.tar.fg
fulgur --test project.tar.fg
fulgur -x -o restored project.tar.fg
```

Pipe compressed data into a second Fulgur process to restore it without
creating an intermediate archive.

```sh
fulgur -c report.bin | fulgur -d -c - > report.streamed
```

On Windows, run the pipeline in Command Prompt or PowerShell 7.4 or later.
Check the exit status of each process when scripting a pipeline. The
[command-line guide](docs/usage.md) covers streaming and exit codes.

Fulgur does not overwrite an existing output by default. Add `--force` when
replacement is intentional. Directory extraction requires a new destination
directory and publishes it only after the archive has been verified. Archive
members are restricted to ordinary files and directories. Symbolic links,
junctions, special files, unsafe names and path traversal are rejected.
See the [command-line guide](docs/usage.md) for more examples.

## Choosing a backend

`--backend auto` is the default for CUDA builds. It uses a small-job software
route to avoid unnecessary GPU startup and selects CUDA when the input and
available device make acceleration worthwhile. Use `--backend cpu` for
portable, predictable execution or `--backend cuda` to require CUDA. A CUDA
failure in an eligible named-file operation can be retried on the CPU before
the output is published.

Compression levels are:

| Level | Use |
| --- | --- |
| `fast` | Default for low latency and small independent blocks |
| `balanced` | General-purpose compression and entropy coding |
| `high` | Longer history and more expensive modeling |
| `max-ratio` | Highest-ratio CPU/GPU path with higher resource use |

Select a level with `-l fast`, `-l balanced`, `-l high`, or `-l max-ratio`.
Use `-v` to report the selected backend, byte counts and elapsed throughput.
Run `fulgur --help` for the complete option list.

## Use the library

On Linux, download the SDK archive and its matching `.sha256` file. For the
CPU SDK, set `archive=Fulgur-0.1.0-beta.1-linux-x86_64-cpu-sdk.tar.gz` in the
[Linux verification and extraction commands](#install). Use `cuda` in the
filename for the CUDA SDK. The extracted directory is the CMake prefix and
includes the CLI, static library, headers and CMake package files. A static
CUDA SDK requires a compatible CUDA Toolkit at link time.

On Windows, follow the [Windows SDK build and packaging steps](docs/build.md#windows-packages)
to create a relocatable software SDK.

Set `CMAKE_PREFIX_PATH` to the extracted or installed SDK directory when
configuring your application.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_tool PRIVATE Fulgur::fulgur)
```

The [SDK quick start](docs/build.md#sdk-quick-start) builds and runs a
complete C application against the installed library.

Include [fulgur.h](include/fulgur.h) for the public C API. It provides bounded
buffer operations, synchronous callback streams, encoder backends and status
codes. Create one encoder context per concurrent compression operation and
reuse a context for independent inputs. Decoding is portable and does not
require CUDA. The installed [format guide](docs/format.md) describes archive
framing and compatibility behavior.

## Performance and validation

Fulgur's performance work compares complete workflows with startup, transfer,
resource use and exact reconstruction included. Results vary by hardware,
backend, input category and process reuse. The [performance notes](docs/performance.md)
contain reproducible development measurements and their limitations.

The [build guide](docs/build.md) covers local tests, software and CUDA builds,
package creation, SDK consumers, fuzzing and release validation. It includes a
pinned dependency build for distributions that ship an older libarchive.

## Project files and license

- `include/fulgur.h` contains the public C API.
- `docs/build.md` explains building, installation and packaging.
- `docs/format.md` explains the stream and archive format.
- `docs/performance.md` records reproducible benchmark methodology.

Fulgur is distributed under the [BSD-3-Clause license](LICENSE). Third-party
components and their notices are listed in
[licenses/third-party.md](licenses/third-party.md).

See the [changelog](CHANGELOG.md) for user-visible changes and the
[contributing guide](CONTRIBUTING.md) for local validation and bug reports.
