# Fulgur build and SDK guide

[CPU build](#cpu-build) · [Installed C SDK](#sdk-quick-start) ·
[CUDA build](#cuda-build) · [CUDA device consumer](#cuda-device-consumer) ·
[Python](#python-bindings) · [Packaging](#packaging)

Fulgur requires CMake 3.26+, a C++17 compiler (C++20 for `rescue/` and the
default test suite), and threads. The archive CLI
requires libarchive 3.8 or later. Python 3 enables the CLI workflow tests.
Prebuilt runtime packages require neither a compiler nor a CUDA Toolkit.

## CPU build

Use an x64 Developer PowerShell on Windows or a native terminal on Linux.
Install libarchive with headers and make it visible to CMake (for example via
`CMAKE_PREFIX_PATH`). Ninja uses the same commands on both platforms.

On Arch Linux, install `base-devel`, `cmake`, `ninja`, `libarchive`, and
`python`. Use separate build directories per OS when sharing a source checkout.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix out/install
```

If your distribution ships an older libarchive (such as Debian 12 or Ubuntu
22.04/24.04), use the pinned bootstrap script (or pass `-DFULGUR_ARCHIVE=OFF`
for a library and stream CLI without libarchive):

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

The bootstrap script verifies the upstream tarball's SHA-256. For an offline
build, place `libarchive-3.8.11.tar.gz` in `$deps` before running it.

Set `FULGUR_ARCHIVE=OFF` for a library and stream CLI without libarchive, or
`BUILD_SHARED_LIBS=ON` for a shared library. To consume an installed SDK, call
`find_package(Fulgur CONFIG REQUIRED)` and link `Fulgur::fulgur`. CMake sets
`Fulgur_VERSION` and `Fulgur_VERSION_STRING`; at runtime, `fg_version_string()`
and `fg_build_features()` report the version and compiled capabilities
(`FG_FEATURE_CUDA`, `FG_FEATURE_CUDA_DEVICE_API`,
`FG_FEATURE_CUDA_EXTREME`).

Software High writes `FULG v10` in batches of up to 8 MiB. Software LZ and
Fast write `FULG v7`.

### Library-only builds

Use `-DFULGUR_BUILD_CLI=OFF` to build and install the SDK without libarchive
(add `-DBUILD_TESTING=OFF` to skip tests). To vendor Fulgur inside another
CMake project:

```cmake
add_subdirectory(vendor/fulgur)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

Embedded builds default to the library alone and leave tests, installation, and
license notice distribution to the parent project. Set `FULGUR_CUDA=ON` to
enable GPU support.

## SDK quick start

Each platform ships one consolidated SDK archive containing both CPU and CUDA
libraries, headers (`include/fulgur.h` and `include/fulgur_cuda.h`), CMake
package config, examples, and license notices (plus `pkg-config` files on
Linux):

- **Linux x86-64:** `Fulgur-0.1.0-linux-x86_64-sdk.tar.gz` ships static `-fPIC`
  `libfulgur.a` (CPU: `Fulgur::fulgur`, `fulgur.pc`) and static `-fPIC`
  `libfulgur_cuda.a` (CUDA: `COMPONENTS CUDA` -> `Fulgur::cuda`,
  `fulgur-cuda.pc`). CPU-only consumers never require a CUDA Toolkit.
- **Windows x64:** `Fulgur-0.1.0-windows-x64-sdk.zip` ships shared CPU
  `fulgur.dll`/`fulgur.lib` (`Fulgur::fulgur`, compatible with `/MD` and `/MT`)
  and static CUDA `fulgur_cuda.lib` (`Fulgur::cuda`, `/MT`).

Verify the archive against `SHA256SUMS`, extract it, and pass the directory
containing `include/fulgur.h` as `CMAKE_PREFIX_PATH`.

Create a separate directory for your application and save these two files:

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
    fg_status status = fg_encoder_create(&encoder, FG_FAST, FG_BACKEND_CPU, -1);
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

Configure and run from the application directory (omit `-DCMAKE_PREFIX_PATH`
for a system package under `/usr`):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/path/to/fulgur-sdk"
cmake --build build
./build/roundtrip
```

On Windows:

```powershell
$sdk = (Resolve-Path 'C:/path/to/fulgur-sdk').Path
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$sdk"
cmake --build build
if (Test-Path -LiteralPath "$sdk/bin/fulgur.dll") {
    Copy-Item -LiteralPath "$sdk/bin/fulgur.dll" -Destination build
}
.\build\roundtrip.exe
```

The application prints `Hello from Fulgur` after checking the frame's declared
size against a 1 MiB cap and verifying the byte-for-byte round trip.

## Stream a file

Build the [C11 stream consumer](../examples/stream/stream.c) against a
downloaded SDK (`prefix=/path/to/Fulgur-0.1.0-linux-x86_64-sdk`, source dir
`"$prefix/share/doc/Fulgur/examples/stream"`) or a local source build
(`prefix="$PWD/out/install"`, source dir `examples/stream`):

```sh
prefix="$PWD/out/install"
cmake -S examples/stream -B demo-stream -DCMAKE_PREFIX_PATH="$prefix" &&
  cmake --build demo-stream &&
  demo-stream/stream encode README.md > demo-stream/sample.fg &&
  demo-stream/stream decode demo-stream/sample.fg > demo-stream/restored &&
  cmp README.md demo-stream/restored
```

The SDK ships this project under `share/doc/Fulgur/examples/stream`.

Buffer bounds (`fg_compress_bound`, `fg_compress_checked_bound`) return zero on
`size_t` overflow. Failed buffer operations return `FG_NO_SPACE` (or another
error), set the written count to zero, and leave destination contents
undefined.

Streaming uses unified flags on `fg_compress_stream()` and
`fg_decompress_stream()`:
- `FG_STREAM_CHECKED`: wrap output in an `FGIC v3` whole-stream XXH3-128
  checksum (decoders verify checked streams automatically).
- `FG_STREAM_PIPELINED`: overlap CPU encoding with callbacks (one extra ~16
  MiB batch; CUDA High reads two batches ahead) or decode independent ranges
  concurrently.

Callbacks run on the calling thread and can return an error status to abort.
Publish decoded output only after `fg_decompress_stream` returns `FG_OK`.

## Restore a stream with an output limit

Open `input` and `staging` as distinct binary streams and bound the restored
byte count in the write callback:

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
    return fg_decompress_stream(read_archive, write_restored, &io, 0);
}
```

Pass `FG_STREAM_PIPELINED` as the final argument to decode independent ranges
concurrently (up to 16 workers; slots allocate on demand and fall back to
serial decoding if a range exceeds slot bounds):

| FULG input | Maximum window | Output | Encoded input |
| --- | --- | --- | --- |
| v7, v17, v19 | 16 × 8 MiB | 128 MiB | 136 MiB |
| v10 context groups, initial | 4 × 8 MiB | 32 MiB | 34 MiB |
| v10 (first range ≤ 2 MiB, > 4 workers) | 1 × 8 MiB + 15 × 3 MiB | 53 MiB | 56.3125 MiB |

Check both the decoder status and `fclose(staging)` before publishing the
staging file.

## Build with pkg-config

Point `PKG_CONFIG_PATH` at the SDK's `lib/pkgconfig` directory. The
consolidated Linux SDK installs both `fulgur.pc` (CPU) and `fulgur-cuda.pc`
(CUDA; override `cuda_root` via `--define-variable=cuda_root=/opt/cuda` if
your toolkit is outside `/usr/local/cuda`):

```sh
export PKG_CONFIG_PATH="/path/to/fulgur-sdk/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --modversion fulgur      # CPU library
pkg-config --modversion fulgur-cuda # CUDA library
```

```make
roundtrip: roundtrip.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(shell pkg-config --cflags fulgur) $< -o $@ $(LDFLAGS) $(shell pkg-config --libs fulgur)
```

## CUDA build

With a compatible CUDA Toolkit and the CPU build prerequisites:

```sh
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DFULGUR_CUDA=ON &&
  cmake --build build/cuda &&
  ctest --test-dir build/cuda --output-on-failure &&
  cmake --install build/cuda --prefix "$PWD/out/install-cuda"
```

The CUDA build targets compute capability 7.5+ with native SASS for SM 75, 80,
89, 90, 100, and 120 plus SM 75 PTX for forward JIT compatibility. Override
`CMAKE_CUDA_ARCHITECTURES` for local development builds.

To enable CUDA Extreme (`FBW v56`), also set `-DFULGUR_BWT=ON` and point
`FULGUR_LIBCUBWT_SOURCE_DIR` at the pinned
[libbsc revision](https://github.com/IlyaGrebnov/libbsc/tree/6542faafd0c235975e77e219c77f8227f770fe91):

```sh
git init tools/libbsc
git -C tools/libbsc fetch --depth 1 https://github.com/IlyaGrebnov/libbsc.git 6542faafd0c235975e77e219c77f8227f770fe91
git -C tools/libbsc checkout --detach FETCH_HEAD
```

Linux links the CUDA runtime statically by default. On Windows CUDA 13.3+
(where `cudart_static.lib` is absent), pass `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared`
and `-DFULGUR_CUDA_RUNTIME_DLL=$env:CUDA_PATH/bin/x64/cudart64_13.dll`.

To build the C/CUDA benchmark executables (`fg_bench`, `fg_device_bench`,
`fg_cuda_batch_bench`), pass `-DFULGUR_BENCHMARK=ON` (and
`-DFULGUR_NVCOMP_ROOT=/path/to/nvcomp` to include `nvCOMP` comparisons).

The CUDA encoder writes `FULG v7` for LZ, `v17` for Fast, `v19` for High, and
`FBW v56` for Extreme. For repeated host-buffer `fg_compress` calls on large
inputs, allocating reusable page-locked input buffers with `cudaMallocHost`
can reduce PCIe upload overhead. Host-buffer and streaming encoders preserve
the calling thread's CUDA context.

## CUDA device consumer

CUDA builds enable `include/fulgur_cuda.h` by default (set
`-DFULGUR_CUDA_DEVICE_API=OFF` to omit it). In CMake consumers:

- Require CUDA encoding and device APIs:
  `find_package(Fulgur CONFIG REQUIRED COMPONENTS CUDA CUDADevice)` and link
  `Fulgur::cuda` (defined in both consolidated SDKs and single-build CUDA
  installs).
- Optional CUDA support:
  `find_package(Fulgur CONFIG REQUIRED OPTIONAL_COMPONENTS CUDA CUDADevice)`
  and check `Fulgur_CUDA_FOUND` / `Fulgur_CUDADevice_FOUND`.

Build the [C11 device round trip](../examples/cuda/roundtrip.c) against an
extracted consolidated SDK (`prefix=/path/to/Fulgur-0.1.0-linux-x86_64-sdk`,
source dir `"$prefix/share/doc/Fulgur/examples/cuda"`) or a local CUDA build:

```sh
prefix="$PWD/out/install-cuda"
cmake -S examples/cuda -B demo-cuda -DCMAKE_PREFIX_PATH="$prefix" &&
  cmake --build demo-cuda &&
  demo-cuda/device_roundtrip
```

Exit status **77** indicates no suitable GPU or driver was present; only status
**0** confirms a completed GPU round trip. On Windows, C++ consumers linking
the static `/MT` `Fulgur::cuda` library should pass
`-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` to match the C runtime. The SDK
ships this project under `share/doc/Fulgur/examples/cuda`.

### CUDA decoding

Use `fg_cuda_decoder_create()` with:
- `fg_cuda_decompress_host()`: host-buffer restore (supports `FULG v7, v17,
  v19` and large `FBW v56` inverse BWT, falling back to CPU for other frames).
- `fg_cuda_decompress()`: direct device-to-device restore (`FULG v7, v17,
  v19`) writing a device-side `fg_cuda_decode_result`. With a non-NULL stream,
  synchronize the stream before reading `result.status` and `result.written`.
- `fg_cuda_decompress_batch()`: single-launch batched device restore (zero
  temporary workspace VRAM and zero host synchronization on non-NULL streams
  when `FG_CUDA_BATCH_LZ_ONLY` is set for `FULG v7`). Pass non-NULL
  `d_statuses`, synchronize the stream, and verify each `d_statuses[i] ==
  FG_OK` before accepting `d_written[i]`.
- `fg_cuda_decompress_stream()`: callback streaming with two overlapping GPU
  ranges and automatic CPU fallback.

Workspaces allocate lazily and persist for reuse (~48 MiB VRAM + 32 MiB pinned
for independent `v7` host restores; ~65–454 MiB VRAM for large resident
super-blocks; ~132 MiB VRAM + 35 MiB pinned for checked streams). Call
`fg_cuda_decoder_trim()` on idle contexts to release retained workspaces.

## Python bindings

`bindings/python/` builds a zero-dependency CPython extension (`fulgur`) via
`scikit-build-core` and CMake, either from source or against an installed SDK
(`-Ccmake.define.Fulgur_DIR=...`). See
[bindings/python/README.md](../bindings/python/README.md).

## Packaging

See [release/distribution.md](../release/distribution.md) for the release asset
layout and package channels.

### Windows packages

From x64 Visual Studio 2022 Developer PowerShell (with PowerShell 7, CMake,
Ninja, CUDA Toolkit, and pinned `tools/libbsc`):

```powershell
$deps = "$PWD/build/release-deps"
cmake -D "WORK_DIR=$deps" -P release/libarchive.cmake
$common = @('-C', "$deps/fulgur-libarchive.cmake", '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded')

# 1. Shared CPU library (for consolidated SDK)
cmake -S . -B build/cpu-sdk -G Ninja @common -DBUILD_SHARED_LIBS=ON
cmake --build build/cpu-sdk
ctest --test-dir build/cpu-sdk --output-on-failure

# 2. Universal static CUDA CLI + static CUDA SDK library
$cubwt = (Resolve-Path tools/libbsc/libbsc/bwt/libcubwt).Path
cmake -S . -B build/cuda -G Ninja @common -DBUILD_SHARED_LIBS=OFF -DFULGUR_CUDA=ON -DFULGUR_BWT=ON `
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared `
    "-DFULGUR_LIBCUBWT_SOURCE_DIR=$cubwt" "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" `
    "-DFULGUR_CUDA_NOTICE=$env:CUDA_PATH/LICENSE" `
    "-DFULGUR_CUDA_RUNTIME_DLL=$env:CUDA_PATH/bin/x64/cudart64_13.dll"
cmake --build build/cuda
ctest --test-dir build/cuda --output-on-failure

# 3. Package universal ZIP + consolidated CPU/CUDA SDK ZIP + SHA256SUMS
./release/windows.ps1 -Build build/cuda -Output out/packages
./release/windows.ps1 -Build build/cpu-sdk -CudaBuild build/cuda -Output out/packages -Sdk
./release/check-windows-package.ps1 -Package out/packages/Fulgur-0.1.0-windows-x64.zip
./release/check-windows-package.ps1 -Package out/packages/Fulgur-0.1.0-windows-x64-sdk.zip
```

MSVC 19.38+ enables `/experimental:deterministic` and `/pathmap:` automatically
so packaged `.lib` files embed no local build paths. Generate Scoop and WinGet
manifests with `release/scoop.py` and `release/winget.py` (see
[release/windows-channels.md](../release/windows-channels.md)).

### Linux packages

Build on the oldest glibc target you intend to support (glibc 2.34 / Ubuntu
22.04 for official releases):

```bash
native=${XDG_CACHE_HOME:-$HOME/.cache}/fulgur
deps=$native/build/release-deps
cmake -D "WORK_DIR=$deps" -P release/libarchive.cmake
common=(-C "$deps/fulgur-libarchive.cmake" -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF
        '-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc')

# CPU library build (for consolidated SDK)
cmake -S . -B "$native/build/release-cpu" -G Ninja "${common[@]}"
cmake --build "$native/build/release-cpu"
ctest --test-dir "$native/build/release-cpu" --output-on-failure

# Universal CUDA + CPU build (for CLI tarball, .deb, .rpm, and CUDA half of SDK)
cmake -S . -B "$native/build/release-cuda" -G Ninja "${common[@]}" \
  -DFULGUR_CUDA=ON -DFULGUR_BWT=ON -DFULGUR_CUDA_DEVICE_API=ON \
  -DFULGUR_LIBCUBWT_SOURCE_DIR="$PWD/tools/libbsc/libbsc/bwt/libcubwt" \
  -DFULGUR_CUDA_NOTICE=/opt/cuda/LICENSE
cmake --build "$native/build/release-cuda"
ctest --test-dir "$native/build/release-cuda" --output-on-failure

# Stage universal runtime tarball, consolidated CPU+CUDA SDK, .deb, and .rpm
release/linux.sh "$native/build/release-cuda" "$native/packages"
release/linux.sh --sdk "$native/build/release-cpu" "$native/build/release-cuda" "$native/packages"
RUNTIME_SHA=$(awk '$2 == "Fulgur-0.1.0-linux-x86_64.tar.gz" {print $1}' "$native/packages/SHA256SUMS")
MAINTAINER_EMAIL="$MAINTAINER_EMAIL" release/native.sh "$native/packages" "$native/native-packages" 0.1.0 "$RUNTIME_SHA"
```

Verify the staged universal tarball and consolidated SDK (pass `--require-gpu`
on a GPU host and keep `cuobjdump` on `PATH` for `--portable-cuda`):

```bash
bash tests/linux_package_install.sh \
    "$native/packages/Fulgur-0.1.0-linux-x86_64.tar.gz" --max-glibc 2.34 --portable-cuda --require-gpu
```

## Decoder fuzzing

```sh
cmake -S . -B build/fuzz -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DFULGUR_ARCHIVE=OFF -DFULGUR_FUZZ=ON
cmake --build build/fuzz --target fulgur fg_decode_fuzz
python3 tests/fuzz_corpus.py build/fuzz/fulgur corpus
export UBSAN_OPTIONS=halt_on_error=1
build/fuzz/fg_decode_fuzz corpus -max_total_time=120
```

`fg_decode_fuzz` exercises buffer and streaming decoding under ASan and UBSan.
Seed `corpus` with additional fixtures from `tests/fixtures/` to cover all
active `FULG` and `FBW` representations.
