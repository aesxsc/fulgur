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

**Linux x86-64.** Save the runtime archive and its `.sha256` file in the
same directory and run the following commands there. For the CUDA package,
use `cuda` in the archive name.

```sh
archive=Fulgur-0.1.0-beta.1-linux-x86_64-cpu.tar.gz
sha256sum -c "$archive.sha256" &&
    tar -xzf "$archive" &&
    "./${archive%.tar.gz}/bin/fulgur" --version
```

**Windows x64.** Run the installer, open a new terminal, and run
`fulgur --version`. For the portable ZIP, extract it and run
`.\bin\fulgur.exe --version` from the extracted directory.

The examples below use `fulgur` on PATH. With an extracted package, use
the full path to the executable or add its `bin` directory to PATH.

Build from source, package Fulgur, or install the CMake SDK with
[the build guide](docs/build.md).

## Quick start

Compress an existing file such as `report.bin`, check its record checksums, and restore it to a new name.

```sh
fulgur report.bin
fulgur --test report.bin.fg
fulgur -d -o report.restored report.bin.fg
```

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
The runtime package includes the [command-line guide](docs/usage.md).
Linux installations also include `man fulgur`. From an extracted Linux
package, open it with `man -l share/man/man1/fulgur.1`.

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

On Linux, extract the `-sdk.tar.gz` package to get the static library,
headers and CMake package files. You can also [build from source](docs/build.md#software-build)
and install with `cmake --install build --prefix /path/to/fulgur-sdk`.
Set `CMAKE_PREFIX_PATH` to the extracted or installed directory when
configuring your application. A static CUDA SDK requires a compatible CUDA
Toolkit at link time. The CPU SDK has no CUDA dependency.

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

Run the local test suite before integrating a change:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The [build guide](docs/build.md) covers software-only builds, CUDA builds,
package creation, SDK consumers, fuzzing and release validation.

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
