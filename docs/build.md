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

## CUDA build

The release configuration targets CUDA Toolkit 13.3 and compute capability 7.5
or higher. It includes native targets for 7.5, 8.0, 8.9, 9.0 and 12.0, and
compute-7.5 PTX for driver JIT compilation on newer targets. Windows validation
used an RTX 4070 Ti SUPER (8.9). Other targets are compiled coverage. Consult
NVIDIA's driver compatibility tables for driver requirements. GPU workloads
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
links the CUDA runtime statically by default. Windows runtime packages include
the matching redistributable CUDA runtime DLL. CPU-only builds and their SDKs
work without NVIDIA hardware or CUDA.

## Windows packages

Use x64 Visual Studio 2022 Developer PowerShell, PowerShell 7, CMake and Ninja.
Build pinned libarchive with static MSVC runtime and without optional CLI tools
or third-party compression libraries. The package only uses libarchive for
tar/PAX. Libarchive 3.8.11 source archive SHA-256 is
`900fe9fc7237c2b04f090f3c3648de8fe597525771f5035016537ce2d667d12b`.
[Libarchive source](https://github.com/libarchive/libarchive/releases/tag/v3.8.11)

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
    "-DFULGUR_LIBCUBWT_SOURCE_DIR=$cubwt" "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" `
    "-DFULGUR_CUDA_RUNTIME_DLL=$env:CUDA_PATH/bin/x64/cudart64_13.dll" `
    "-DFULGUR_CUDA_NOTICE=$env:CUDA_PATH/LICENSE"
cmake --build build/cuda
ctest --test-dir build/cuda --output-on-failure
./release/windows.ps1 -Build build/cuda -Output out/packages -Installer
```

The script emits a runtime-only ZIP and SHA-256 checksum. `-Installer` also
emits an x64 NSIS installer and requires `makensis` (NSIS 3.13 was used for
the beta build). The packages include the relevant third-party notices.
Use `cmake --install` for headers and library artifacts. WinGet manifests
use the signed installer and its SHA-256.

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
cmake -S . -B build/fuzz -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DFULGUR_ARCHIVE=OFF -DFULGUR_FUZZ=ON
cmake --build build/fuzz --target fg_decode_fuzz
build/fuzz/fg_decode_fuzz corpus -max_total_time=120
```

Seed the fuzzer with small valid archives from each supported preset and with
truncated variants. The target exercises both buffer and stream decoding with
AddressSanitizer and UndefinedBehaviorSanitizer. Use a CPU-only encoder to
seed FULG and an FBW-enabled CUDA build to seed FBW. Both formats decode on the
CPU.
