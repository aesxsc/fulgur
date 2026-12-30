#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
unset PYTHONOPTIMIZE  # The CLI integration tests use assertions.

usage() {
    printf 'Usage: %s RUNTIME_TAR_GZ [--max-glibc VERSION] [--portable-cuda] [--require-gpu]\n' "$0" >&2
    exit 2
}

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

[[ $# -gt 0 ]] || usage
runtime=$1
shift
max_glibc=
portable_cuda=0
require_gpu=0
while (( $# )); do
    case $1 in
        --max-glibc)
            [[ $# -ge 2 && $2 =~ ^[0-9]+(\.[0-9]+)+$ ]] || usage
            max_glibc=$2
            shift 2 ;;
        --require-gpu) require_gpu=1; shift ;;
        --portable-cuda) portable_cuda=1; shift ;;
        *) usage ;;
    esac
done

archive=${runtime##*/}
if [[ $archive =~ ^Fulgur-([0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?)-linux-(x86_64|aarch64)\.tar\.gz$ ]]; then
    version=${BASH_REMATCH[1]}
    arch=${BASH_REMATCH[3]}
    name=${archive%.tar.gz}
    flavor=cuda
    sdk_name="${name}-sdk"
    cuda=1
elif [[ $archive =~ ^Fulgur-([0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?)-linux-(x86_64|aarch64)-cpu\.tar\.gz$ ]]; then
    version=${BASH_REMATCH[1]}
    arch=${BASH_REMATCH[3]}
    name=${archive%.tar.gz}
    flavor=cpu
    sdk_name="${name}-sdk"
    cuda=0
else
    usage
fi
(( cuda || (!portable_cuda && !require_gpu) )) || usage

package_dir=$(cd -- "$(dirname -- "$runtime")" && pwd)
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

for package in "$archive" "$sdk_name.tar.gz"; do
    (
        cd -- "$package_dir"
        [[ -f $package && -f SHA256SUMS ]] || fail "Missing package or SHA256SUMS for $package"
        grep -Fx -- "$(sha256sum -- "$package")" SHA256SUMS >/dev/null ||
            fail "SHA-256 checksum mismatch for $package"
        printf '%s: OK\n' "$package"
    )
done

tar -xzf "$package_dir/$archive" -C "$scratch"
tar -xzf "$package_dir/$sdk_name.tar.gz" -C "$scratch"

installed="$scratch/$name"
sdk="$scratch/relocated sdk"
mv -- "$scratch/$sdk_name" "$sdk"

[[ ! -e "$installed/include/fulgur.h" && -s "$sdk/include/fulgur.h" ]]
cmp -- "$root/LICENSE" "$sdk/share/doc/Fulgur/LICENSE"
cmp -- "$root/LICENSE" "$installed/share/doc/Fulgur/LICENSE"
for notice in third-party.md xxhash-BSD-2-Clause.txt; do
    cmp -- "$root/licenses/$notice" "$sdk/share/doc/Fulgur/$notice"
    cmp -- "$root/licenses/$notice" "$installed/share/doc/Fulgur/$notice"
done
[[ -s "$installed/share/doc/Fulgur/libarchive-COPYING" ]] || fail 'Missing libarchive-COPYING in runtime tarball'

if (( cuda )); then
    for notice in NVIDIA-CUDA-LICENSE libcubwt/AUTHORS libcubwt/LICENSE Apache-2.0.txt libsais-Apache-2.0-LLVM.txt; do
        file="$installed/share/doc/Fulgur/$notice"
        [[ -s $file ]] || fail "Missing or empty notice: $notice"
        cmp -- "$file" "$sdk/share/doc/Fulgur/$notice"
    done
    for notice in Apache-2.0.txt libsais-Apache-2.0-LLVM.txt; do
        cmp -- "$root/licenses/$notice" "$installed/share/doc/Fulgur/$notice"
    done
fi
for document in CHANGELOG.md docs/usage.md docs/benchmark.md docs/build.md docs/install.md docs/format.md; do
    cmp -- "$root/$document" "$installed/share/doc/Fulgur/${document##*/}"
done
cmp -- "$root/docs/fulgur.1" "$installed/share/man/man1/fulgur.1"
cmp -- "$root/completions/fulgur.bash" "$installed/share/bash-completion/completions/fulgur"
cmp -- "$root/completions/_fulgur" "$installed/share/zsh/site-functions/_fulgur"
cmp -- "$root/completions/fulgur.fish" "$installed/share/fish/vendor_completions.d/fulgur.fish"

exe="$installed/bin/fulgur"
if [[ -n $max_glibc ]]; then
    requirements=$(readelf --version-info --wide "$exe")
    latest=$(awk '$2 == "Name:" && $3 ~ /^GLIBC_[0-9]+(\.[0-9]+)+$/ {sub(/^GLIBC_/, "", $3); print $3}' \
        <<< "$requirements" | sort -Vu | tail -1)
    [[ -n $latest ]] || fail "No glibc symbol versions found in $archive"
    [[ $(printf '%s\n' "$latest" "$max_glibc" | sort -V | tail -1) == "$max_glibc" ]] ||
        fail "$archive requires glibc $latest, above the release limit of $max_glibc"
    printf 'Highest required glibc symbol version: %s\n' "$latest"
fi
[[ $("$exe" --version) == "fulgur $version" ]] ||
    fail "The installed CLI version does not match $archive"

consolidated=0
[[ -f "$sdk/lib/libfulgur_cuda.a" ]] && consolidated=1
if [[ $sdk_name == Fulgur-*-linux-*-sdk && $sdk_name != *-cpu-sdk && $sdk_name != *-cuda-sdk ]]; then
    (( consolidated )) || fail "$sdk_name.tar.gz must be a consolidated CPU+CUDA SDK (missing lib/libfulgur_cuda.a)"
    [[ -s "$sdk/lib/cmake/Fulgur/FulgurCudaTargets.cmake" ]] || fail "$sdk_name.tar.gz is missing FulgurCudaTargets.cmake"
fi
cuda_archive="$sdk/lib/libfulgur.a"
(( consolidated )) && cuda_archive="$sdk/lib/libfulgur_cuda.a"

if (( portable_cuda )); then
    python3 "$root/tests/linux_cuda_images.py" "$exe" "$cuda_archive"
fi
if (( require_gpu )); then
    python3 "$root/tests/cli_backend.py" "$exe" --require-gpu
    python3 "$root/tests/cli_benchmark.py" "$exe" --expect-build cuda --require-gpu
else
    python3 "$root/tests/cli_benchmark.py" "$exe" --expect-build "$flavor"
fi

[[ ! -e "$installed/lib/pkgconfig/fulgur.pc" && ! -e "$installed/lib/pkgconfig/fulgur-cuda.pc" ]]
if (( consolidated )); then
    [[ -s "$sdk/lib/libfulgur.a" && -s "$sdk/lib/libfulgur_cuda.a" ]]
    [[ -s "$sdk/include/fulgur.h" && -s "$sdk/include/fulgur_cuda.h" ]]
    [[ -s "$sdk/lib/pkgconfig/fulgur.pc" && -s "$sdk/lib/pkgconfig/fulgur-cuda.pc" ]]
    readelf -Ws "$sdk/lib/libfulgur_cuda.a" > "$scratch/sdk-symbols"
    if grep -E 'FILE[[:space:]]+LOCAL.*tmpxft_.*[.]cudafe1[.]cpp$' "$scratch/sdk-symbols"; then
        fail 'Consolidated SDK CUDA library contains process-specific NVCC file symbols'
    fi
elif (( cuda )); then
    [[ -s "$sdk/lib/pkgconfig/fulgur-cuda.pc" ]]
    readelf -Ws "$sdk/lib/libfulgur.a" > "$scratch/sdk-symbols"
    if grep -E 'FILE[[:space:]]+LOCAL.*tmpxft_.*[.]cudafe1[.]cpp$' "$scratch/sdk-symbols"; then
        fail 'CUDA SDK contains process-specific NVCC file symbols'
    fi
else
    [[ -s "$sdk/lib/pkgconfig/fulgur.pc" ]]
fi

python3 "$root/tests/cli_workflow.py" "$exe" "$cuda"
python3 "$root/tests/archive_cli.py" "$exe" "$exe"

# 1. CPU-only CMake consumer (must link Fulgur::fulgur with ZERO CUDA requirement!)
mkdir -- "$scratch/cpu-consumer"
cp -- "$root/tests/c_api.c" "$scratch/cpu-consumer/"
cat > "$scratch/cpu-consumer/driver.c" <<'C'
int run_consumer(int argc, char **argv);
int main(int argc, char **argv) { return run_consumer(argc, argv); }
C
cat > "$scratch/cpu-consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.26)
project(FulgurCpuConsumer LANGUAGES C)
find_package(Fulgur CONFIG REQUIRED PATHS "${FULGUR_SDK_PREFIX}" NO_DEFAULT_PATH)
if(NOT Fulgur_VERSION_STRING STREQUAL EXPECT_VERSION)
    message(FATAL_ERROR "SDK version '${Fulgur_VERSION_STRING}' differs from '${EXPECT_VERSION}'")
endif()
add_library(binding SHARED c_api.c)
target_compile_features(binding PRIVATE c_std_11)
target_compile_definitions(binding PRIVATE main=run_consumer FG_TEST_VERSION="${EXPECT_VERSION}"
    FG_TEST_CUDA=0 FG_TEST_CUDA_DEVICE=0 FG_TEST_CUDA_EXTREME=0)
target_link_libraries(binding PRIVATE Fulgur::fulgur)
target_link_options(binding PRIVATE LINKER:-z,defs)
add_executable(consumer driver.c)
target_link_libraries(consumer PRIVATE binding)
CMAKE
if (( !cuda || consolidated )); then
    cmake -S "$scratch/cpu-consumer" -B "$scratch/cpu-consumer-build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DFULGUR_SDK_PREFIX=$sdk" "-DEXPECT_VERSION=$version"
    cmake --build "$scratch/cpu-consumer-build"
    "$scratch/cpu-consumer-build/consumer"
fi

# 2. CUDA CMake consumer (COMPONENTS CUDA -> Fulgur::cuda)
if (( cuda )); then
    mkdir -- "$scratch/cuda-consumer"
    cp -- "$root/tests/c_api.c" "$scratch/cuda-consumer/"
    cp -- "$scratch/cpu-consumer/driver.c" "$scratch/cuda-consumer/"
    cat > "$scratch/cuda-consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.26)
project(FulgurCudaConsumer LANGUAGES C)
find_package(Fulgur CONFIG REQUIRED COMPONENTS CUDA CUDADevice
             PATHS "${FULGUR_SDK_PREFIX}" NO_DEFAULT_PATH)
if(NOT Fulgur_CUDA_FOUND OR NOT Fulgur_CUDADevice_FOUND)
    message(FATAL_ERROR "CUDA SDK must provide both CUDA components")
endif()
add_library(binding SHARED c_api.c)
target_compile_features(binding PRIVATE c_std_11)
target_compile_definitions(binding PRIVATE main=run_consumer FG_TEST_VERSION="${EXPECT_VERSION}"
    FG_TEST_CUDA=1 FG_TEST_CUDA_DEVICE=1 FG_TEST_CUDA_EXTREME=1)
target_link_libraries(binding PRIVATE Fulgur::cuda)
target_link_options(binding PRIVATE LINKER:-z,defs)
add_executable(consumer driver.c)
target_link_libraries(consumer PRIVATE binding)
CMAKE
    cmake -S "$scratch/cuda-consumer" -B "$scratch/cuda-consumer-build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DFULGUR_SDK_PREFIX=$sdk" "-DEXPECT_VERSION=$version"
    cmake --build "$scratch/cuda-consumer-build"
    "$scratch/cuda-consumer-build/consumer"
    if (( require_gpu )); then
        "$scratch/cuda-consumer-build/consumer" --cuda
    fi

    diff -r -- "$root/examples/cuda" "$sdk/share/doc/Fulgur/examples/cuda"
    cmake -S "$sdk/share/doc/Fulgur/examples/cuda" -B "$scratch/device-build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DFulgur_DIR=$sdk/lib/cmake/Fulgur" -DCMAKE_C_FLAGS="-Wall -Werror"
    cmake --build "$scratch/device-build"
    status=0
    "$scratch/device-build/device_roundtrip" || status=$?
    if (( status == 77 && !require_gpu )); then
        printf 'Skipped CUDA device execution. The SDK consumer compiled and linked only.\n'
    elif (( status )); then
        fail "Installed CUDA SDK device round trip failed (exit $status)"
    fi
fi

# 3. Stream example (CPU Fulgur::fulgur)
cmake -S "$sdk/share/doc/Fulgur/examples/stream" -B "$scratch/stream-build" -G Ninja \
    "-DCMAKE_PREFIX_PATH=$sdk" -DCMAKE_C_FLAGS="-Wall -Wextra -Werror"
cmake --build "$scratch/stream-build"
stream="$scratch/stream-build/stream"
"$stream" encode "$exe" > "$scratch/encode.fg"
"$exe" -d -c "$scratch/encode.fg" | cmp -- "$exe" -
"$exe" --backend cpu -c "$exe" > "$scratch/from-cli.fg"
"$stream" decode "$scratch/from-cli.fg" | cmp -- "$exe" -
if "$stream" decode "$scratch/from-cli.fg" > /dev/full; then
    fail 'Stream example accepted an output failure'
fi

# 4. SDK quick start extracted directly from docs/build.md
mkdir -- "$scratch/quickstart"
awk -v directory="$scratch/quickstart" '
    /^## SDK quick start$/ { in_quickstart = 1; next }
    in_quickstart && /^## / { exit }
    in_quickstart && /^```(cmake|c)$/ {
        example = directory ($0 == "```cmake" ? "/CMakeLists.txt" : "/roundtrip.c")
        next
    }
    /^```$/ && example { close(example); example = ""; next }
    example { print > example }
' "$installed/share/doc/Fulgur/build.md"
cmake -S "$scratch/quickstart" -B "$scratch/quickstart-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$sdk"
cmake --build "$scratch/quickstart-build"
[[ $("$scratch/quickstart-build/roundtrip") == "Hello from Fulgur" ]]

# 5. pkg-config relocation check (both fulgur and fulgur-cuda when consolidated)
if command -v pkg-config >/dev/null; then
    if [[ -f "$sdk/lib/pkgconfig/fulgur.pc" ]]; then
        [[ $(PKG_CONFIG_PATH="$sdk/lib/pkgconfig" pkg-config --modversion fulgur) == "$version" ]]
        mapfile -t pc_flags < <(python3 -c 'import shlex, sys; print("\n".join(shlex.split(sys.argv[1])))' \
            "$(PKG_CONFIG_PATH="$sdk/lib/pkgconfig" pkg-config --cflags --libs fulgur)")
        cc "$scratch/quickstart/roundtrip.c" -o "$scratch/pc-cpu" "${pc_flags[@]}"
        [[ $("$scratch/pc-cpu") == "Hello from Fulgur" ]]
    fi
    if [[ -f "$sdk/lib/pkgconfig/fulgur-cuda.pc" && -d /opt/cuda ]]; then
        [[ $(PKG_CONFIG_PATH="$sdk/lib/pkgconfig" pkg-config --modversion fulgur-cuda) == "$version" ]]
        mapfile -t pc_cuda_flags < <(python3 -c 'import shlex, sys; print("\n".join(shlex.split(sys.argv[1])))' \
            "$(PKG_CONFIG_PATH="$sdk/lib/pkgconfig" pkg-config --define-variable=cuda_root=/opt/cuda --cflags --libs fulgur-cuda)")
        cc "$sdk/share/doc/Fulgur/examples/cuda/roundtrip.c" -o "$scratch/pc-cuda" "${pc_cuda_flags[@]}"
        if (( require_gpu )); then
            "$scratch/pc-cuda"
        fi
    fi
fi

# 6. Clang + libc++ interop with the GCC-built C ABI
if (( !cuda || consolidated )) && command -v clang++ >/dev/null && clang++ -stdlib=libc++ -x c++ - -o "$scratch/probe" \
    >/dev/null 2>&1 <<< '#include <iostream>
int main() { std::cout << 1; }'; then
    mkdir "$scratch/cxx"
    cp "$scratch/quickstart/roundtrip.c" "$scratch/cxx/"
    cat > "$scratch/cxx/main.cpp" <<'CPP'
#include <fulgur.h>
#include <iostream>
extern "C" int check_roundtrip(void);
int main() {
    std::cout << fg_compress_bound(4096) << std::endl;
    return check_roundtrip();
}
CPP
    cat > "$scratch/cxx/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.22)
project(Consumer LANGUAGES C CXX)
find_package(Fulgur CONFIG REQUIRED PATHS "${FULGUR_SDK_PREFIX}" NO_DEFAULT_PATH)
add_executable(consumer main.cpp roundtrip.c)
set_source_files_properties(roundtrip.c PROPERTIES COMPILE_DEFINITIONS main=check_roundtrip)
target_link_libraries(consumer PRIVATE Fulgur::fulgur)
CMAKE
    cmake -S "$scratch/cxx" -B "$scratch/cxx-build" -G Ninja "-DFULGUR_SDK_PREFIX=$sdk" \
        -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_FLAGS=-stdlib=libc++
    cmake --build "$scratch/cxx-build"
    "$scratch/cxx-build/consumer"
fi

echo "linux_package_install.sh: ALL CHECKS PASSED ($archive + $sdk_name.tar.gz)"
