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
[[ $archive =~ ^Fulgur-([0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?)-linux-x86_64-(cpu|cuda)\.tar\.gz$ ]] || usage
version=${BASH_REMATCH[1]}
name=${archive%.tar.gz}
cuda=0
[[ $name != *-cuda ]] || cuda=1
(( cuda || (!portable_cuda && !require_gpu) )) || usage
package_dir=$(cd -- "$(dirname -- "$runtime")" && pwd)
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

# Replay the first shell example as a user would, with this build's runtime name.
download="$scratch/download"
mkdir -- "$download"
awk '/^```sh$/ { example = 1; next } example && /^```$/ { exit } example' \
    "$root/docs/install.md" | sed "s/^archive=.*/archive=$archive/" > "$download/install-example.sh"
ln -s -- "$package_dir/$archive" "$download/$archive"
ln -s -- "$package_dir/$name-sdk.tar.gz" "$download/$name-sdk.tar.gz"
home="$scratch/user home"
mkdir -- "$home"
(
    cd -- "$download"
    cp -- "$package_dir/$name-sdk.tar.gz.sha256" "$archive.sha256"
    if HOME="$home" sh ./install-example.sh; then
        fail 'The install guide accepted a checksum for a different download'
    fi
    [[ ! -e $name && ! -e "$home/.local/bin/fulgur" ]]
    cp -- "$package_dir/$archive.sha256" "$archive.sha256"
    HOME="$home" sh ./install-example.sh
    [[ -x "$home/.local/bin/fulgur" ]]
)

for package in "$archive" "$name-sdk.tar.gz"; do
    (
        cd -- "$package_dir"
        [[ -f $package && -f $package.sha256 ]] || fail "Missing package or checksum file for $package"
        sha256sum -- "$package" | cmp -s -- "$package.sha256" - ||
            fail "SHA-256 checksum mismatch for $package"
        printf '%s: OK\n' "$package"
    )
done
mv -- "$download/$name" "$scratch/$name"
tar -xzf "$package_dir/$name-sdk.tar.gz" -C "$scratch"

installed="$scratch/$name"
sdk="$scratch/relocated sdk"
mv -- "$scratch/$name-sdk" "$sdk"
[[ ! -e "$installed/include/fulgur.h" && -s "$sdk/include/fulgur.h" ]]
cmp -- "$root/LICENSE" "$sdk/share/doc/Fulgur/LICENSE"
cmp -- "$root/LICENSE" "$installed/share/doc/Fulgur/LICENSE"
for notice in third-party.md xxhash-BSD-2-Clause.txt; do
    cmp -- "$root/licenses/$notice" "$sdk/share/doc/Fulgur/$notice"
    cmp -- "$root/licenses/$notice" "$installed/share/doc/Fulgur/$notice"
done
notices=(libarchive-COPYING)
if (( cuda )); then
    notices+=(NVIDIA-CUDA-LICENSE libcubwt/AUTHORS libcubwt/LICENSE)
    for notice in Apache-2.0.txt libsais-Apache-2.0-LLVM.txt; do
        cmp -- "$root/licenses/$notice" "$installed/share/doc/Fulgur/$notice"
        notices+=("$notice")
    done
fi
for notice in "${notices[@]}"; do
    file="$installed/share/doc/Fulgur/$notice"
    [[ -s $file ]] || fail "Missing or empty notice: $notice"
    cmp -- "$file" "$sdk/share/doc/Fulgur/$notice"
done
for document in CHANGELOG.md docs/usage.md docs/benchmark.md docs/build.md docs/install.md docs/format.md; do
    cmp -- "$root/$document" "$installed/share/doc/Fulgur/${document##*/}"
    cmp -- "$root/$document" "$sdk/share/doc/Fulgur/${document##*/}"
done
for prefix in "$installed" "$sdk"; do
    cmp -- "$root/docs/fulgur.1" "$prefix/share/man/man1/fulgur.1"
done

cmp -- "$root/release/install-linux.sh" "$installed/install.sh"
cmp -- "$installed/install.sh" "$sdk/install.sh"
custom="$scratch/custom prefix"
"$installed/install.sh" "$custom"
cmp -- "$installed/bin/fulgur" "$custom/bin/fulgur"
HOME="$home" "$installed/install.sh"
cmp -- "$installed/share/man/man1/fulgur.1" "$home/.local/share/man/man1/fulgur.1"
diff -r --exclude=.install-sha256 -- "$installed/share/doc/Fulgur" "$home/.local/share/doc/Fulgur"
# Exercise an actual short write during upgrade, even when running as root.
# Ignore SIGXFSZ so install reports EFBIG instead of terminating the shell.
cp -a -- "$custom" "$scratch/before"
mkdir -- "$scratch/upgrade"
cp -a -- "$installed"/{bin,share,install.sh} "$scratch/upgrade/"
printf '%s\n' 'Updated documentation' >> "$scratch/upgrade/share/doc/Fulgur/build.md"
[[ $(stat -c %s "$installed/bin/fulgur") -gt 131072 ]]
if (trap '' XFSZ; ulimit -f 128 && "$scratch/upgrade/install.sh" "$custom") 2>"$scratch/short-write"; then
    fail 'Upgrade accepted a truncated executable'
fi
grep -F 'bin/fulgur' "$scratch/short-write" | grep -F 'File too large'
diff -r -- "$scratch/before" "$custom"
[[ $("$custom/bin/fulgur" --version) == "fulgur $version" ]]
"$installed/install.sh" "$custom"
diff -r -- "$scratch/before" "$custom"
printf '%s\n' 'Custom notes' > "$custom/share/doc/Fulgur/local-notes.txt"
printf '%s\n' 'Edited manual' > "$custom/share/man/man1/fulgur.1"
if "$installed/install.sh" "$custom"; then
    fail 'Installer replaced a locally edited manual'
fi
"$installed/install.sh" --uninstall "$custom"
[[ ! -e "$custom/bin/fulgur" && ! -e "$custom/share/doc/Fulgur/.install-sha256" ]]
[[ $(cat -- "$custom/share/man/man1/fulgur.1") == 'Edited manual' ]]
[[ $(cat -- "$custom/share/doc/Fulgur/local-notes.txt") == 'Custom notes' ]]
if "$installed/install.sh" --uninstall "$custom"; then
    fail 'Uninstaller accepted an unmanaged prefix'
fi
exe="$home/.local/bin/fulgur"
cmp -- "$exe" "$installed/bin/fulgur"
cmp -- "$exe" "$sdk/bin/fulgur"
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
if (( portable_cuda )); then
    python3 "$root/tests/linux_cuda_images.py" "$exe" "$sdk/lib/libfulgur.a"
fi
if (( require_gpu )); then
    python3 "$root/tests/cli_backend.py" "$exe" --require-gpu
    python3 "$root/tests/cli_benchmark.py" "$exe" --expect-build cuda --require-gpu
else
    python3 "$root/tests/cli_benchmark.py" "$exe" --expect-build "${name##*-}"
fi
[[ ! -e "$installed/lib/pkgconfig/fulgur.pc" ]]
if (( cuda )); then
    [[ ! -e "$sdk/lib/pkgconfig/fulgur.pc" ]]
    readelf -Ws "$sdk/lib/libfulgur.a" > "$scratch/sdk-symbols"
    if grep -E 'FILE[[:space:]]+LOCAL.*tmpxft_.*[.]cudafe1[.]cpp$' "$scratch/sdk-symbols"; then
        fail 'CUDA SDK contains process-specific NVCC file symbols'
    fi
else
    [[ -s "$sdk/lib/pkgconfig/fulgur.pc" ]]
fi
python3 "$root/tests/cli_workflow.py" "$exe" "$cuda"
python3 "$root/tests/archive_cli.py" "$exe" "$exe"

mkdir -- "$scratch/consumer"
cp -- "$root/tests/c_api.c" "$scratch/consumer/"
cat > "$scratch/consumer/driver.c" <<'C'
int run_consumer(int argc, char **argv);
int main(int argc, char **argv) { return run_consumer(argc, argv); }
C
cat > "$scratch/consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.26)
project(FulgurConsumer LANGUAGES C)
find_package(Fulgur CONFIG REQUIRED OPTIONAL_COMPONENTS CUDA CUDADevice
             PATHS "${FULGUR_SDK_PREFIX}" NO_DEFAULT_PATH)
if(NOT Fulgur_VERSION_STRING STREQUAL EXPECT_VERSION)
    message(FATAL_ERROR "SDK version '${Fulgur_VERSION_STRING}' differs from '${EXPECT_VERSION}'")
endif()
if(EXPECT_CUDA)
    if(NOT Fulgur_CUDA_FOUND OR NOT Fulgur_CUDADevice_FOUND)
        message(FATAL_ERROR "CUDA SDK must provide both CUDA components")
    endif()
elseif(Fulgur_CUDA_FOUND OR Fulgur_CUDADevice_FOUND)
    message(FATAL_ERROR "CPU SDK advertised CUDA support")
endif()
# Exercise the static SDK from a shared object, as a language binding would.
# The quick start below separately links an executable directly to the SDK.
add_library(binding SHARED c_api.c)
target_compile_features(binding PRIVATE c_std_11)
target_compile_definitions(binding PRIVATE main=run_consumer)
target_link_libraries(binding PRIVATE Fulgur::fulgur)
target_link_options(binding PRIVATE LINKER:-z,defs)
add_executable(consumer driver.c)
target_link_libraries(consumer PRIVATE binding)
CMAKE
cmake -S "$scratch/consumer" -B "$scratch/consumer-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release "-DFULGUR_SDK_PREFIX=$sdk" "-DEXPECT_CUDA=$cuda" "-DEXPECT_VERSION=$version"
cmake --build "$scratch/consumer-build"
"$scratch/consumer-build/consumer"
if (( require_gpu )); then
    "$scratch/consumer-build/consumer" --cuda
fi
if (( cuda )); then
    for file in CMakeLists.txt roundtrip.c; do
        cmp -- "$root/examples/cuda/$file" "$sdk/examples/cuda/$file"
    done
    cmake -S "$sdk/examples/cuda" -B "$scratch/device-build" -G Ninja \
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
' "$sdk/share/doc/Fulgur/build.md"
cmake -S "$scratch/quickstart" -B "$scratch/quickstart-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$sdk"
cmake --build "$scratch/quickstart-build"
[[ $("$scratch/quickstart-build/roundtrip") == "Hello from Fulgur" ]]
if (( !cuda )); then
    # A Clang application using libc++ can consume the GCC-built C ABI.
    if command -v clang++ >/dev/null && clang++ -stdlib=libc++ -x c++ - -o "$scratch/probe" \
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
    else
        printf 'Skipping mixed-runtime consumer check. Install Clang and libc++ to run it.\n'
    fi
    if command -v pkg-config >/dev/null && command -v make >/dev/null; then
        awk '
            /^## Build with pkg-config$/ { in_pkg_config = 1; next }
            in_pkg_config && /^## / { exit }
            in_pkg_config && /^```make$/ { in_makefile = 1; next }
            in_makefile && /^```$/ { exit }
            in_makefile { print }
        ' "$sdk/share/doc/Fulgur/build.md" > "$scratch/quickstart/Makefile"
        (
            export PKG_CONFIG_PATH="$sdk/lib/pkgconfig"
            [[ $(pkg-config --modversion fulgur) == "$version" ]]
            make -C "$scratch/quickstart" roundtrip
            [[ $("$scratch/quickstart/roundtrip") == "Hello from Fulgur" ]]
        )
    else
        printf 'Skipping pkg-config consumer check. Install pkg-config and make to run it.\n'
    fi
fi
printf 'Installed CLI and relocated C SDK verified for %s\n' "$archive"
