# Building Fulgur

Fulgur uses CMake 3.26+, a C++17 compiler and threads. The archive CLI needs
libarchive 3.8 or later. Python enables the archive integration test. Runtime
packages need neither a compiler nor a CUDA Toolkit.

## Software build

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

Set `FULGUR_ARCHIVE=OFF` for a library and stream CLI without libarchive.
Set `BUILD_SHARED_LIBS=ON` for a shared library. To consume the installed
library, call `find_package(Fulgur CONFIG REQUIRED)` and link
`Fulgur::fulgur`. Pass the installation prefix in `CMAKE_PREFIX_PATH`.
Static CUDA consumers also need a compatible CUDA Toolkit at link time.

Set `-DFULGUR_CPU_V10=ON` to enable the experimental software High writer.
It works without CUDA and encodes in batches of up to 8 MiB. It covers
the buffer and streaming C APIs, regular files, pipes, and the compressed
tar/PAX stream inside directory archives. Both decoders accept v10 with
either build setting.
Default software builds write v7 for Fast, Balanced and High.

## CUDA build

The CUDA build supports compute capability 7.5 or higher. It includes native
targets for 7.5, 8.0, 8.9, 9.0 and 12.0, and compute-7.5 PTX for driver JIT
compilation on newer targets. Hardware validation used an RTX 4070 Ti SUPER
(8.9) with CUDA Toolkit 13.3 on Windows and 13.5 on Arch Linux. Other targets
are compiled coverage. Consult NVIDIA's driver compatibility tables for driver
requirements. GPU workloads
and available VRAM vary by preset. The CLI can choose software if CUDA encoder
initialization fails. A failure during encoding is returned to the caller.

Configure with `-DFULGUR_CUDA=ON`. For CUDA acceleration across all four
presets, also set `-DFULGUR_BWT=ON` and point
`FULGUR_LIBCUBWT_SOURCE_DIR` at the pinned libbsc source subdirectory
`libbsc/bwt/libcubwt`. Other presets use the built-in CUDA code.
[CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)
[Upstream source revision](https://github.com/IlyaGrebnov/libbsc/tree/6542faafd0c235975e77e219c77f8227f770fe91)

Use `CMAKE_CUDA_ARCHITECTURES` to override the targets for a development build.
Install the CUDA Toolkit to build and a compatible NVIDIA driver to run. Linux
links the CUDA runtime statically by default. For a self-contained Windows
package, select `CMAKE_CUDA_RUNTIME_LIBRARY=Static`. A shared-runtime build can
instead bundle the matching redistributable via `FULGUR_CUDA_RUNTIME_DLL`.
Both runtime packages support software compression and decompression on systems
without NVIDIA hardware or a CUDA Toolkit.

Set `-DFULGUR_CUDA_V12=ON` in a CUDA build to enable the experimental v12
encoder for the High preset. The CPU decoder reads v12 archives without a GPU
or CUDA runtime. Standard release builds use v7 for CUDA High.

Set `-DFULGUR_CUDA_DEVICE_API=ON` in a CUDA build to enable the experimental
device-buffer SDK. Install the development files and include `fulgur_cuda.h`
from a C or C++ CUDA application linked to `Fulgur::fulgur`. The SDK accepts
device input, writes complete FULG archives into a caller-provided device
buffer, and can order work on the caller's CUDA stream. The header describes
buffer alignment, ownership and completion. The ordinary `fulgur.h` API
remains available in both software and CUDA builds.

## Windows packages

Use x64 Visual Studio 2022 Developer PowerShell, PowerShell 7, CMake and Ninja.
Build pinned libarchive with static MSVC runtime and without optional CLI tools
or third-party compression libraries. The package only uses libarchive for
tar/PAX. Libarchive 3.8.11 source archive SHA-256 is
`900fe9fc7237c2b04f090f3c3648de8fe597525771f5035016537ce2d667d12b`.
[Libarchive source](https://github.com/libarchive/libarchive/releases/tag/v3.8.11)

The native CI workflow prepares this pinned dependency on both platforms
with `cmake -D "WORK_DIR=/absolute/dependency/build/path" -P release/libarchive.cmake`.
Use the resulting `fulgur-libarchive.cmake` as a CMake initial cache with `-C`.

```powershell
$archive = (Resolve-Path tools/libarchive-3.8.11).Path
$archiveBuild = './build/archive'
$disabled = 'WERROR','TEST','TAR','CPIO','CAT','UNZIP','INSTALL','OPENSSL','LZ4','LZO','LZMA','ZLIB','BZip2','LIBB2','ZSTD','ICONV','LIBXML2','EXPAT','ACL','XATTR'
$flags = $disabled | ForEach-Object { "-DENABLE_$_=OFF" }
cmake -S $archive -B $archiveBuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded @flags
cmake --build $archiveBuild --target archive_static
$archiveLib = (Resolve-Path "$archiveBuild/libarchive/archive.lib").Path
$common = @('-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF',
    '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded',
    "-DFULGUR_LIBARCHIVE_SOURCE=$archive", "-DFULGUR_LIBARCHIVE_LIBRARY=$archiveLib")
cmake -S . -B build/cpu -G Ninja @common
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
./release/windows.ps1 -Build build/cpu -Output out/packages -Installer
```

For the unified CUDA package, use the same `$common` flags and make sure
`CUDA_PATH` points to the selected toolkit.

```powershell
$cubwt = (Resolve-Path tools/libbsc/libbsc/bwt/libcubwt).Path
cmake -S . -B build/cuda -G Ninja @common -DFULGUR_CUDA=ON -DFULGUR_BWT=ON `
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Static `
    "-DFULGUR_LIBCUBWT_SOURCE_DIR=$cubwt" "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" `
    "-DFULGUR_CUDA_NOTICE=$env:CUDA_PATH/LICENSE"
cmake --build build/cuda
ctest --test-dir build/cuda --output-on-failure
./release/windows.ps1 -Build build/cuda -Output out/packages -Installer
```

The script emits a runtime-only ZIP and SHA-256 checksum. `-Installer` also
emits an x64 NSIS installer and requires `makensis` (NSIS 3.13 was used for
the beta build). The packages include the relevant third-party notices.

For a relocatable Windows software SDK, configure a separate MSVC Release
build with `-DBUILD_SHARED_LIBS=ON` and the same software build options.
Build it and run `cpack --config build/sdk/CPackConfig.cmake -G ZIP`.
Pass the extracted directory as `CMAKE_PREFIX_PATH` and link to
`Fulgur::fulgur` from `find_package(Fulgur CONFIG REQUIRED)`. Place the
packaged `bin/fulgur.dll` alongside the consuming executable for deployment.

WinGet manifests use the signed x64 software installer and its SHA-256. After checking the
installer's Authenticode signature, generate the three manifests with
`python release/winget.py INSTALLER.exe RELEASE_URL OUTPUT_DIR` using Python
3.11 or newer. Use `--package-id` to set the registered identifier. The
printed directory is the input to `winget validate --manifest`. Validate
installation, command discovery and uninstallation on a clean Windows
system using the final release bytes.

## Linux packages

For a standalone x86-64 runtime archive, use the same verified libarchive
source as above. Build with the oldest glibc you intend to support and
test the extracted package there.

```bash
native=${XDG_CACHE_HOME:-$HOME/.cache}/fulgur
archive=$PWD/tools/libarchive-3.8.11
archive_build=$native/build/libarchive-static
disabled=(WERROR TEST TAR CPIO CAT UNZIP INSTALL OPENSSL LIBB2 LZ4 LZO LZMA
          ZSTD ZLIB BZip2 LIBXML2 BSDXML EXPAT PCREPOSIX PCRE2POSIX XATTR ACL ICONV MD)
flags=()
for option in "${disabled[@]}"; do flags+=("-DENABLE_$option=OFF"); done
cmake -S "$archive" -B "$archive_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF "${flags[@]}"
cmake --build "$archive_build" --target archive_static
common=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
        '-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc'
        "-DFULGUR_LIBARCHIVE_SOURCE=$archive"
        "-DFULGUR_LIBARCHIVE_LIBRARY=$archive_build/libarchive/libarchive.a")
cmake -S . -B "$native/build/release-cpu" -G Ninja "${common[@]}"
cmake --build "$native/build/release-cpu"
ctest --test-dir "$native/build/release-cpu" --output-on-failure
release/linux.sh "$native/build/release-cpu" "$native/packages"
```

For the CUDA archive, select a separate build directory and add
`-DFULGUR_CUDA=ON`, `-DFULGUR_BWT=ON`,
`-DFULGUR_LIBCUBWT_SOURCE_DIR="$PWD/tools/libbsc/libbsc/bwt/libcubwt"`,
and `-DFULGUR_CUDA_NOTICE` pointing to the selected toolkit license.
Use the default CUDA architecture list for release builds. The script
checks the executable's dynamic dependencies and emits a runtime-only
`tar.gz` with a SHA-256 checksum. Distribution packages can use the shared
library, system libarchive and CMake SDK installation.

## Decoder checks

```sh
cmake -S . -B build/fuzz -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DFULGUR_ARCHIVE=OFF -DFULGUR_CPU_V10=ON -DFULGUR_FUZZ=ON
cmake --build build/fuzz --target fulgur fg_decode_fuzz
python3 tests/fuzz_corpus.py build/fuzz/fulgur corpus
export UBSAN_OPTIONS=halt_on_error=1
build/fuzz/fg_decode_fuzz corpus -max_total_time=120
```

The seed generator verifies a v7 Fast archive and a v10 High archive
before writing them to `corpus`. The target exercises both buffer and
stream decoding with AddressSanitizer and UndefinedBehaviorSanitizer.
Add small archives from a CUDA v12 or FBW-enabled build to cover those
formats on the CPU.
