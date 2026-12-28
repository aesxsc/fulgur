# Fulgur build and SDK guide

[CPU build](#cpu-build) · [Installed C SDK](#sdk-quick-start) ·
[CUDA build](#cuda-build) · [CUDA device consumer](#cuda-device-consumer) ·
[Python](#python-bindings) · [Packaging](#packaging)

Fulgur uses CMake 3.26+, a C++17 compiler and threads. The archive CLI needs
libarchive 3.8 or later. Python enables the CLI workflow tests. Runtime
packages need neither a compiler nor a CUDA Toolkit.

## CPU build

Use an x64 Developer PowerShell on Windows or a native terminal on Linux. Install
libarchive with headers and make it visible to CMake, for example through a
toolchain file or `CMAKE_PREFIX_PATH`. Ninja uses the same commands on both
platforms.

On Arch Linux, install `base-devel`, `cmake`, `ninja`, `libarchive`, and
`python`. Choose separate build directories for each operating system when
sharing a source checkout. Keep the Linux build directory on a native Linux
filesystem when the source is on a Windows volume.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix out/install
```

If your distribution ships an older libarchive, use the pinned build. This
applies to [Ubuntu 22.04](https://packages.ubuntu.com/source/jammy/libarchive).
Run these commands from the source directory in Bash with CMake 3.26+, Ninja
and a C/C++ compiler installed.

```bash
native=${XDG_CACHE_HOME:-$HOME/.cache}/fulgur
deps=$native/build/deps
cmake -D "WORK_DIR=$deps" -P release/libarchive.cmake
cmake -S . -B "$native/build/source-cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -C "$deps/fulgur-libarchive.cmake"
cmake --build "$native/build/source-cpu"
ctest --test-dir "$native/build/source-cpu" --output-on-failure
cmake --install "$native/build/source-cpu" --prefix out/install
```

The dependency script verifies the upstream tarball's SHA-256. For an offline
build, place `libarchive-3.8.11.tar.gz` in `$deps` before running it. On Windows,
see [Windows packages](#windows-packages) for the native bootstrap commands.

Set `FULGUR_ARCHIVE=OFF` for a library and stream CLI without libarchive.
Set `BUILD_SHARED_LIBS=ON` for a shared library. To consume the installed
library, call `find_package(Fulgur CONFIG REQUIRED)` and link
`Fulgur::fulgur`. Pass the installation prefix in `CMAKE_PREFIX_PATH`.
CMake reports the numeric version in `Fulgur_VERSION` and the full release
identifier, including any prerelease suffix, in `Fulgur_VERSION_STRING`.
At runtime, `fg_version_string()` reports the loaded library's version.
Use `fg_build_features()` to check whether it includes CUDA encoding,
the CUDA device-buffer and decoder API, or CUDA support for Extreme
(`FG_FEATURE_CUDA_EXTREME`).
These flags describe the build. Encoder or decoder creation checks device
availability. Encoding can still fail if the workspace exceeds free VRAM.
The static SDK links the standard library selected when Fulgur was built,
typically libstdc++ on Linux. Make that runtime available to the consumer's
linker. A C-only CMake project can use the SDK directly.
Static CUDA consumers also need a compatible CUDA Toolkit at link time.

Software High writes v10. It works without CUDA and encodes in
batches of up to 8 MiB across the buffer, stream and archive interfaces.
Software LZ and Fast write v7. Choose either preset for a v7-only reader.

### Library-only builds

Use `-DFULGUR_BUILD_CLI=OFF` to build and install the SDK without libarchive.
Add `-DBUILD_TESTING=OFF` to skip the library tests.

To build Fulgur inside an application, place the source under `vendor/fulgur`
and link the same target as the installed SDK.

```cmake
add_subdirectory(vendor/fulgur)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

Embedded builds default to the library alone. The parent project owns tests,
installation and packaging, including distribution of the license notices.
Set `FULGUR_CUDA=ON` to enable GPU support.

## SDK quick start

On Linux, verify the SDK tarball's checksum, extract it, and use the
directory containing `include/fulgur.h` as the SDK prefix. The SDK ships
the static library, CMake package files, CLI, documentation and license
notices. Use the CPU SDK if your application does not need GPU compression.
The CPU example below works with CMake 3.22 on Ubuntu 22.04.
The static CUDA SDK needs a compatible toolkit at link time.

Linux source builds produce position-independent library code (`-fPIC`) by
default so the static library can be linked into shared objects, plugins, and
language extensions. If using an older static SDK built without PIC, rebuild
from source with `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`.

The Linux shared library exports the functions declared in `fulgur.h`.
CUDA builds with `FULGUR_CUDA_DEVICE_API=ON` also install
`fulgur_cuda.h` and export its CUDA functions.

On Windows, verify and extract `Fulgur-0.1.0-windows-x64-cpu-sdk.zip` (shared
`fulgur.dll` + `fulgur.lib`, compatible with both `/MD` and `/MT` consumers) or
`Fulgur-0.1.0-windows-x64-cuda-sdk.zip` (static `/MT` `fulgur.lib` +
`fulgur_cuda.h`), or install a local build with
`cmake --install build --prefix out/install` from x64 Visual Studio Developer
PowerShell.

Create a separate directory for your application and save these two files there.

`CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.22)
project(FulgurExample LANGUAGES C)
find_package(Fulgur CONFIG REQUIRED)
add_executable(roundtrip roundtrip.c)
target_link_libraries(roundtrip PRIVATE Fulgur::fulgur)
```

`roundtrip.c`

```c
#include <fulgur.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char input[] = "Hello from Fulgur";
    size_t compressed_size = 0;
    size_t capacity = fg_compress_checked_bound(sizeof input);
    void *compressed = capacity ? malloc(capacity) : NULL;
    if (!compressed) {
        fputs("Cannot allocate compression buffer\n", stderr);
        return EXIT_FAILURE;
    }

    fg_encoder *encoder = NULL;
    fg_status status = fg_encoder_create_with_backend(&encoder, FG_FAST, FG_BACKEND_CPU, -1);
    if (status == FG_OK) {
        status = fg_compress_checked(encoder, input, sizeof input, compressed, capacity, &compressed_size);
        fg_encoder_destroy(encoder);
    }

    fg_frame_info info = {0};
    info.struct_size = sizeof info;
    if (status == FG_OK)
        status = fg_inspect(compressed, compressed_size, &info);
    if (status != FG_OK) {
        fprintf(stderr, "%s\n", fg_status_string(status));
        free(compressed);
        return EXIT_FAILURE;
    }
    const size_t output_limit = 1u << 20;
    if (info.format != FG_FORMAT_FULG || !(info.flags & FG_FRAME_SIZE_KNOWN) ||
        info.decoded_size > output_limit) {
        fputs("Unsupported frame or restored size\n", stderr);
        free(compressed);
        return EXIT_FAILURE;
    }
    size_t decoded_size = (size_t)info.decoded_size;
    char *restored = malloc(decoded_size ? decoded_size : 1);
    if (!restored) {
        fputs("Cannot allocate restoration buffer\n", stderr);
        free(compressed);
        return EXIT_FAILURE;
    }
    size_t restored_size = 0;
    status = fg_decompress(compressed, compressed_size, restored, decoded_size, &restored_size);
    int match = status == FG_OK && restored_size == sizeof input &&
                memcmp(input, restored, sizeof input) == 0;
    if (match)
        puts(restored);
    else
        fputs("Could not restore the original bytes\n", stderr);
    free(restored);
    free(compressed);
    return match ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

Configure from the application directory. Replace the prefix below with the
absolute path to your Fulgur installation. Omit `-DCMAKE_PREFIX_PATH` for
a system package installed under `/usr`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/path/to/fulgur-sdk"
cmake --build build
./build/roundtrip
```

On Windows, use the installed SDK prefix. Only shared builds need the DLL.

```powershell
$sdk = (Resolve-Path 'C:/path/to/fulgur/out/install').Path
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$sdk"
cmake --build build
if (Test-Path -LiteralPath "$sdk/bin/fulgur.dll") {
    Copy-Item -LiteralPath "$sdk/bin/fulgur.dll" -Destination build
}
.\build\roundtrip.exe
```

The application prints `Hello from Fulgur` after verifying the byte-for-byte
roundtrip. The decoder gets the restored size from the frame and checks it
against the application's 1 MiB limit before allocating memory. Use streaming
when the frame has no declared size or the output is too large for one buffer.

## Stream a file

From the source root, try the [C11 stream consumer](../examples/stream/stream.c)
with CMake 3.22+ and the CPU SDK installed above. For a downloaded SDK,
set `prefix` to its absolute extraction directory instead.

```sh
prefix="$PWD/out/install"
cmake -S examples/stream -B demo-stream -DCMAKE_PREFIX_PATH="$prefix" &&
  cmake --build demo-stream &&
  demo-stream/stream encode README.md > demo-stream/sample.fg &&
  demo-stream/stream decode demo-stream/sample.fg > demo-stream/restored &&
  cmp README.md demo-stream/restored
```

The example links `Fulgur::fulgur`, encodes a checked stream with CPU
Fast and restores it with the pipelined decoder. Read and write errors
propagate through the callbacks to the program's exit status. Keep the
output only if all steps succeed. The SDK also ships the project under
`share/doc/Fulgur/examples/stream`.

Set a suitable output limit in the write callback before accepting untrusted
data. The callbacks are documented in `include/fulgur.h` under your SDK prefix.

Use `fg_compress_checked` with `fg_compress_checked_bound` to write the same
checksummed format as CLI `--stream-checksum` directly into a host buffer.
The same decoder reads both forms. Both capacity bounds return zero if the
required capacity cannot fit in `size_t`. With valid input, buffer operations
report `FG_NO_SPACE` when the destination is too small. Any failure sets the
reported size to zero. Discard the destination contents after a failed buffer
operation.

Streaming callbacks run on the calling thread and can report an error to
abort. A failed operation can leave a partial stream in your output sink.
After a callback aborts compression, reset the input and output to retry with
the same encoder. Publish decoded output only after the decoder returns
`FG_OK`, which includes verification of the stream ending.
Use `fg_compress_stream_checked` to add a whole-stream checksum. Pass zero
to use the standard streaming path or one to let CPU LZ, Fast and
High overlap encoding with callbacks using one extra batch (about 16 MiB
of input and output buffers). CUDA High can read two batches ahead.
Both decoder APIs
verify checked streams automatically.

## Restore a stream with an output limit

This C function reads a Fulgur stream into a staging file. Open `input` and
`staging` as distinct binary streams. Start with an empty staging file in a
location controlled by your application. Set `limit` to the maximum number
of restored bytes your application can accept.

```c
#include <stdio.h>
#include "fulgur.h"

struct restore_io {
    FILE *input;
    FILE *staging;
    size_t remaining;
};

static fg_status read_archive(void *user, void *dst, size_t capacity, size_t *count) {
    struct restore_io *io = user;
    *count = fread(dst, 1, capacity, io->input);
    return ferror(io->input) ? FG_IO_ERROR : FG_OK;
}

static fg_status write_restored(void *user, const void *src, size_t size) {
    struct restore_io *io = user;
    if (size > io->remaining) return FG_NO_SPACE;
    if (fwrite(src, 1, size, io->staging) != size) return FG_IO_ERROR;
    io->remaining -= size;
    return FG_OK;
}

fg_status restore_stream(FILE *input, FILE *staging, size_t limit) {
    struct restore_io io = {input, staging, limit};
    return fg_decompress_stream(read_archive, write_restored, &io);
}
```

For regular files or memory sources, use `fg_decompress_stream_pipelined`
in place of `fg_decompress_stream` to decode independent ranges concurrently.
The portable pipeline uses at most 16 workers, limited by available
threads. Each staging slot reserves its output limit plus a separate
encoded buffer of 17/16 that size. These are buffer limits, excluding
worker stacks, decoder state and caller storage.

| FULG input | Maximum window | Output | Encoded input |
| --- | --- | --- | --- |
| v7 and striped v12, v16–19, v64 | 16 × 8 MiB | 128 MiB | 136 MiB |
| v10 context groups, initial | 4 × 8 MiB | 32 MiB | 34 MiB |
| v10 if the first range is at most 2 MiB and more than four workers are available | 1 × 8 MiB + 15 × 3 MiB | 53 MiB | 56.3125 MiB |

Slots allocate on demand. A range exceeding the slot limits switches to
serial decoding. The CUDA stream decoder uses two slots for GPU-eligible
ranges and has separate device workspaces. Writers run in order on the
calling thread. Use the ordinary decoder for low-memory readers.

`FG_NO_SPACE` here means the output exceeded the application limit.
`FG_IO_ERROR` reports a failed read or write. The decoder propagates these
callback statuses. Even if `restore_stream` returns `FG_OK`, check
`fclose(staging)` for errors from buffered writes before publishing the
staging file. If either step fails, discard the staging file.

## Build with pkg-config

Point `PKG_CONFIG_PATH` at the SDK's `lib/pkgconfig` directory if it is not in
the system search path. The Linux CPU SDK installs `fulgur.pc`, and the Linux
CUDA SDK installs `fulgur-cuda.pc` (override `cuda_root` via
`--define-variable=cuda_root=/opt/cuda` if your CUDA toolkit is outside
`/usr/local/cuda`).

```sh
export PKG_CONFIG_PATH="/path/to/fulgur-sdk/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --modversion fulgur      # CPU SDK
pkg-config --modversion fulgur-cuda # CUDA SDK
```

For example, this Makefile builds `roundtrip.c` against the CPU SDK (use a tab
to indent the recipe, or replace `fulgur` with `fulgur-cuda` for the CUDA SDK):

```make
roundtrip: roundtrip.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(shell pkg-config --cflags fulgur) $< -o $@ $(LDFLAGS) $(shell pkg-config --libs fulgur)
```

## CUDA build

With a compatible CUDA Toolkit and the CPU build prerequisites, run
these commands from the source root for GPU LZ, Fast and High.

```sh
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DFULGUR_CUDA=ON &&
  cmake --build build/cuda &&
  ctest --test-dir build/cuda --output-on-failure &&
  cmake --install build/cuda --prefix "$PWD/out/install-cuda"
```

The CUDA build supports compute capability 7.5 or higher. It includes native
targets for 7.5, 8.0, 8.9, 9.0, 10.0 and 12.0, and compute-7.5 PTX for driver JIT
compilation on newer targets. Both Linux (Arch Linux, CUDA 13.5) and Windows 11
(Visual Studio 2022, CUDA 13.3) hardware validation used an RTX 4070 Ti SUPER
(8.9). The other targets have compile coverage. Consult NVIDIA's driver compatibility tables for driver
requirements. GPU workloads and available VRAM vary by preset. With
`--backend auto`, the CLI can select software if CUDA initialization fails
and retry eligible staged operations on the CPU after an encoding failure.
The C API returns the encoding status to the caller.

Configure with `-DFULGUR_CUDA=ON`. To enable CUDA encoding for
Extreme, also set `-DFULGUR_BWT=ON` and point
`FULGUR_LIBCUBWT_SOURCE_DIR` at the pinned libbsc source subdirectory
`libbsc/bwt/libcubwt`. Other presets use the built-in CUDA code.
[CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)
[Upstream source revision](https://github.com/IlyaGrebnov/libbsc/tree/6542faafd0c235975e77e219c77f8227f770fe91)

To prepare the pinned libbsc source in a fresh Fulgur checkout, run these
commands from the source directory on Linux or in PowerShell.

```sh
git init tools/libbsc
git -C tools/libbsc fetch --depth 1 https://github.com/IlyaGrebnov/libbsc.git 6542faafd0c235975e77e219c77f8227f770fe91
git -C tools/libbsc checkout --detach FETCH_HEAD
```

Use `CMAKE_CUDA_ARCHITECTURES` to override the targets for a development build.
Install the CUDA Toolkit to build and a compatible NVIDIA driver to run. Linux
links the CUDA runtime statically by default. For a self-contained Windows
package, select `CMAKE_CUDA_RUNTIME_LIBRARY=Static`. A shared-runtime build can
instead bundle the matching redistributable via `FULGUR_CUDA_RUNTIME_DLL`.
Both runtime packages support software compression and decompression on systems
without NVIDIA hardware or a CUDA Toolkit.

The CUDA encoder writes FULG v7 for LZ, v17 for Fast and v19 for
High. The portable reader also accepts earlier CUDA archives, including
v12, v16, v18 and v64. Choose LZ for a v7-only reader and disable the
outer stream checksum if the reader predates FGIC.

For repeated CUDA High calls to `fg_compress` with host input, a CUDA
application can allocate reusable page-locked input buffers with
`cudaMallocHost` and read or produce data directly into them. Reuse the
allocation across calls and keep the input valid until `fg_compress`
returns. This can reduce upload time for large inputs. Ordinary host
buffers work with the same API, including when using the software backend.

Host-buffer and streaming encoders use the selected GPU's primary context
and preserve the calling thread's CUDA context. Streaming callbacks can
use or change the application's current CUDA context. Device-buffer
encoding uses allocations and streams from the selected GPU's primary
context.

## CUDA device consumer

CUDA builds enable the CUDA device-buffer SDK (`fulgur_cuda.h`) by default. Set
`-DFULGUR_CUDA_DEVICE_API=OFF` to omit it and the GPU decoder. In a CMake
consumer, use `find_package(Fulgur CONFIG REQUIRED COMPONENTS CUDADevice)`
to require the device API, or request `CUDA` for GPU encoding alone.
With `OPTIONAL_COMPONENTS CUDA CUDADevice`, check `Fulgur_CUDA_FOUND` and
`Fulgur_CUDADevice_FOUND` before compiling optional paths. These flags
describe the installed library, independent of the machine's GPU.

Install the development files and include `fulgur_cuda.h`
from a C or C++ CUDA application linked to `Fulgur::fulgur`. The SDK accepts
device input, writes complete FULG archives into a caller-provided device
buffer, and can order work on the caller's CUDA stream. Choose LZ,
Fast or High and one to eight reusable queues. Extreme requires
the host-buffer or streaming API. Each active queue uses its own device workspace.
The header describes buffer alignment, ownership and completion. The ordinary
`fulgur.h` API remains available in both software and CUDA builds.

Build the [C11 device round trip](../examples/cuda/roundtrip.c) from the
source root with CMake 3.26+ and the CUDA SDK. For a downloaded SDK, set
`prefix` to its absolute extraction directory instead.

```sh
prefix="$PWD/out/install-cuda"
cmake -S examples/cuda -B demo-cuda -DCMAKE_PREFIX_PATH="$prefix" &&
  cmake --build demo-cuda &&
  demo-cuda/device_roundtrip
```

The project requires `CUDADevice` and links `Fulgur::fulgur` and
`CUDA::cudart_static`. The caller owns the device buffers and stream.
It synchronizes before reading lengths and decode status, then checks
the restored length and every byte for LZ, Fast and High. Exit
status **77** means the test was skipped because no suitable device or
driver was available. Only status 0 confirms a successful round trip.
The installed project is under `share/doc/Fulgur/examples/cuda`.

### CUDA decoding

For repeated host-buffer restoration, create a decoder with
`fg_cuda_decoder_create`, call `fg_cuda_decompress_host` once per archive,
then call `fg_cuda_decoder_destroy`. Keep the same device current throughout.
GPU restoration supports eligible FULG v7, v16, v17, v18, v19 and v64
records. Host and callback APIs can fall back to portable decoding.
Direct device-to-device decoding rejects unsupported frames.
The decoder allocates workspaces on first use and keeps them for reuse.
Independent v7 host-buffer restores use about 48 MiB of device memory and
32 MiB of pinned host memory. Resident restores start at about 65 MiB on
the device and under 2 MiB pinned, excluding caller buffers. Linked
records allocate their dependency graph, and super-blocks reserve more
space for shared tables and sequences. A fully populated large resident
restore can use about 454 MiB on the device. Checked streams can request
about 132 MiB on the device and 35 MiB pinned.
Host-buffer decoding also stages compressed input and can pin up to 138 MiB.
Mixed workloads can retain multiple workspaces.
The optional backend output tells
you which path ran. For occasional restores, `fg_decompress` avoids GPU setup.

For device buffers, pass a device-side `fg_cuda_decode_result` to
`fg_cuda_decompress`. With a non-default stream, check submission status,
wait for stream completion and check the result's `status` before using
`written`. A null stream requests synchronous completion.

Use `fg_cuda_decompress_stream` with the same decoder for callback-based
input and output. It accepts ordinary and checked streams, overlaps two
ranges on the GPU and keeps callbacks on the calling thread. The backend
reports CUDA if any range ran on the GPU. Keep the device current during
callbacks and discard all output if the call fails. A checksum error can
arrive after the writer has received data.

## Python bindings

`bindings/python/` builds a zero-dependency CPython extension (`fulgur`) via
`scikit-build-core` and CMake, either directly from the repository tree or
against an installed SDK (`-Ccmake.define.Fulgur_DIR=...`). See
[bindings/python/README.md](../bindings/python/README.md) for host buffer,
NumPy, batch, and `__cuda_array_interface__` usage.

## Packaging

Use the [distribution guide](../release/distribution.md) for Linux release
assets and package channels. Validate each platform on native hardware.

### Windows packages

Use x64 Visual Studio 2022 Developer PowerShell, PowerShell 7, CMake and Ninja.
Build pinned libarchive with static MSVC runtime and without optional CLI tools
or third-party compression libraries. The package only uses libarchive for
tar/PAX. Libarchive 3.8.11 source archive SHA-256 is
`900fe9fc7237c2b04f090f3c3648de8fe597525771f5035016537ce2d667d12b`.
[Libarchive source](https://github.com/libarchive/libarchive/releases/tag/v3.8.11)

From the source directory, prepare the checksum-pinned dependency with
the same script as the native release workflow. It leaves the source,
static library and CMake initial cache under the chosen build directory.

```powershell
$deps = "$PWD/build/release-deps"
cmake -D "WORK_DIR=$deps" -P release/libarchive.cmake
$common = @('-C', "$deps/fulgur-libarchive.cmake", '-DCMAKE_BUILD_TYPE=Release',
    '-DBUILD_SHARED_LIBS=OFF', '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded')
cmake -S . -B build/cpu -G Ninja @common
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
./release/windows.ps1 -Build build/cpu -Output out/packages -Installer
```

For the CUDA package, use the same `$common` flags and set `CUDA_PATH` to
the selected x64 CUDA Toolkit. Check out the pinned libbsc revision from
[CUDA build](#cuda-build) at `tools/libbsc`. On CUDA 13.3+ toolkits for Windows
(where `cudart.lib` provides the static hybrid loader and `cudart_static.lib` is
absent), use `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared` and pass
`FULGUR_CUDA_RUNTIME_DLL` pointing at `$env:CUDA_PATH/bin/x64/cudart64_13.dll`.
On toolkits with `cudart_static.lib`, you can use
`-DCMAKE_CUDA_RUNTIME_LIBRARY=Static` directly.

```powershell
$cubwt = (Resolve-Path tools/libbsc/libbsc/bwt/libcubwt).Path
cmake -S . -B build/cuda -G Ninja @common -DFULGUR_CUDA=ON -DFULGUR_BWT=ON `
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared `
    "-DFULGUR_LIBCUBWT_SOURCE_DIR=$cubwt" "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" `
    "-DFULGUR_CUDA_NOTICE=$env:CUDA_PATH/LICENSE" `
    "-DFULGUR_CUDA_RUNTIME_DLL=$env:CUDA_PATH/bin/x64/cudart64_13.dll"
cmake --build build/cuda
ctest --test-dir build/cuda --output-on-failure
./release/windows.ps1 -Build build/cuda -Output out/packages
./release/windows.ps1 -Build build/cuda -Output out/packages -Sdk
```

The script emits a runtime-only ZIP (`-windows-x64-cuda.zip`) or a static CUDA
SDK ZIP (`-windows-x64-cuda-sdk.zip` with `-Sdk`) and verifies each SHA-256
checksum. Passing `-Installer` on runtime builds also emits an x64 NSIS
installer and verifies its checksum (requires `makensis`). MSVC 19.38+ builds
automatically enable `/experimental:deterministic` and `/pathmap:` so static
`.lib` packages contain no local host build paths. The packages include the
relevant third-party notices.

For a relocatable Windows software SDK, reuse the `$common` options from the
software build and select a shared library. The packaging script writes the
versioned Windows x64 CPU SDK ZIP and verifies its checksum.

```powershell
cmake -S . -B build/sdk -G Ninja @common -DBUILD_SHARED_LIBS=ON
cmake --build build/sdk
ctest --test-dir build/sdk --output-on-failure
./release/windows.ps1 -Build build/sdk -Output out/packages -Sdk
```

Use the extracted package to run the [SDK quick start](#sdk-quick-start).

WinGet manifests use the signed x64 software installer and its SHA-256. After checking the
installer's Authenticode signature, generate the three manifests with
`python release/winget.py INSTALLER.exe RELEASE_URL OUTPUT_DIR` using Python
3.11 or newer. Use `--package-id` to set the registered identifier. The
printed directory is the input to `winget validate --manifest`. Validate
installation, command discovery and uninstallation on a clean Windows
system using the final release bytes.

### Linux packages

For a standalone x86-64 runtime archive, run these Bash commands from the
source directory. Use CMake, Ninja, a C/C++ toolchain, Python 3 and
`readelf` from binutils. The dependency script acquires, verifies and
builds the pinned libarchive. To build offline, place the verified
`libarchive-3.8.11.tar.gz` in the `deps` directory before running the
script. Build with the oldest glibc you intend to support and test the
extracted package there.

```bash
native=${XDG_CACHE_HOME:-$HOME/.cache}/fulgur
deps=$native/build/release-deps
cmake -D "WORK_DIR=$deps" -P release/libarchive.cmake
common=(-C "$deps/fulgur-libarchive.cmake" -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_INSTALL_LIBDIR=lib
        -DBUILD_SHARED_LIBS=OFF '-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc')
cmake -S . -B "$native/build/release-cpu" -G Ninja "${common[@]}"
cmake --build "$native/build/release-cpu"
ctest --test-dir "$native/build/release-cpu" --output-on-failure
bash tests/linux_package_reproducibility.sh "$native/build/release-cpu"
release/linux.sh "$native/build/release-cpu" "$native/packages"
release/linux.sh "$native/build/release-cpu" "$native/packages" --sdk
```

For the CUDA archive, check out the pinned libbsc revision from
[CUDA build](#cuda-build) at `tools/libbsc`. Select a separate build directory and add
`-DFULGUR_CUDA=ON`, `-DFULGUR_BWT=ON`, and
`-DFULGUR_CUDA_DEVICE_API=ON`,
`-DFULGUR_LIBCUBWT_SOURCE_DIR="$PWD/tools/libbsc/libbsc/bwt/libcubwt"`,
and `-DFULGUR_CUDA_NOTICE` pointing to the selected toolkit license.
Keep the default CUDA architecture list for release builds. The script
checks the executable's dynamic dependencies and emits a runtime `tar.gz`
with a SHA-256 checksum. Use `--sdk` for a separate tarball that adds the
static library, public headers, the CUDA device-buffer header and CMake metadata.
CUDA SDK packaging uses GNU binutils to remove process-specific NVCC file
symbols from the staged library and checks that global symbols are unchanged.
Build release artifacts
on the oldest distribution toolchain you intend to support, and use
`CUDAToolkit_ROOT` when configuring a static CUDA SDK consumer if CMake
does not find the toolkit. Distribution packages can use the shared
library, system libarchive and CMake SDK installation.

The local package check creates both archives twice with different umasks,
compares artifact bytes, verifies the checksums and tests the extracted
runtime executable. It also relocates the extracted SDK and builds and
runs a separate C application against it. Run it for each release build.

To verify the exact files selected for distribution, run the install
check from the source revision used to build them. Give it the runtime
archive path and keep the matching SDK archive and both checksum files
alongside it. Run the check on the oldest supported distribution. Use
`--max-glibc 2.34` for Fulgur's portable x86-64 release packages.

```bash
bash tests/linux_package_install.sh \
    "$native/packages/Fulgur-<version>-linux-x86_64-cpu.tar.gz" --max-glibc 2.34
bash tests/linux_package_install.sh \
    "$native/packages/Fulgur-<version>-linux-x86_64.tar.gz" --max-glibc 2.34 --portable-cuda --require-gpu
```

Use `--require-gpu` on the release GPU host to verify CUDA compression
and restoration in the installed CLI, checked streaming through the C API
and the device-buffer example.
Omit it on packaging hosts without a suitable GPU. The device example
still has to compile and link, and the check reports skipped execution.

Run the CUDA check with the toolkit’s `cuobjdump` on PATH. The
`--portable-cuda` check looks for native images for SM 75, 80, 89, 90, 100 and
120 plus SM 75 PTX in the CLI and each CUDA object in the SDK. Omit it
for builds targeting only your local GPU.

## Decoder checks

```sh
cmake -S . -B build/fuzz -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DFULGUR_ARCHIVE=OFF -DFULGUR_FUZZ=ON
cmake --build build/fuzz --target fulgur fg_decode_fuzz
python3 tests/fuzz_corpus.py build/fuzz/fulgur corpus
export UBSAN_OPTIONS=halt_on_error=1
build/fuzz/fg_decode_fuzz corpus -max_total_time=120
```

The seed generator verifies a v7 LZ archive and a v10 High archive
before writing them to `corpus`. The target exercises both buffer and
stream decoding with AddressSanitizer and UndefinedBehaviorSanitizer.
Add small archives from a CUDA v12 or FBW-enabled build to cover those
formats on the CPU.
