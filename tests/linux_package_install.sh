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
if [[ $archive =~ ^Fulgur-([0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?)-linux-x86_64\.tar\.gz$ ]]; then
    version=${BASH_REMATCH[1]}
    name=${archive%.tar.gz}
    flavor=cuda
    sdk_name="${name}-cuda-sdk"
    cuda=1
elif [[ $archive =~ ^Fulgur-([0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?)-linux-x86_64-(cpu|cuda)\.tar\.gz$ ]]; then
    version=${BASH_REMATCH[1]}
    name=${archive%.tar.gz}
    flavor=${BASH_REMATCH[3]}
    sdk_name="${name}-sdk"
    cuda=0
    [[ $flavor != cuda ]] || cuda=1
else
    usage
fi
(( cuda || (!portable_cuda && !require_gpu) )) || usage
package_dir=$(cd -- "$(dirname -- "$runtime")" && pwd)
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

# Find the runtime example by its assignment, independent of guide order.
download="$scratch/download"
mkdir -- "$download"
awk '/^archive=Fulgur-.*[.]tar[.]gz$/ { example = 1 } example && /^```$/ { exit } example' \
    "$root/docs/install.md" | sed "s/^archive=.*/archive=$archive/" > "$download/install-example.sh"
ln -s -- "$package_dir/$archive" "$download/$archive"
ln -s -- "$package_dir/$sdk_name.tar.gz" "$download/$sdk_name.tar.gz"
home="$scratch/user home"
mkdir -- "$home"
(
    cd -- "$download"
    # Verify that SHA256SUMS rejects a mismatched digest for the archive.
    awk -v f="$archive" -v sdk="$sdk_name.tar.gz" '$2 == sdk { print $1 "  " f }' \
        "$package_dir/SHA256SUMS" > SHA256SUMS
    if HOME="$home" sh ./install-example.sh; then
        fail 'The install guide accepted a checksum for a different download'
    fi
    [[ ! -e $name && ! -e "$home/.local/bin/fulgur" ]]
    cp -- "$package_dir/SHA256SUMS" SHA256SUMS
    HOME="$home" sh ./install-example.sh
    [[ -x "$home/.local/bin/fulgur" ]]
)

for package in "$archive" "$sdk_name.tar.gz"; do
    (
        cd -- "$package_dir"
        [[ -f $package && -f SHA256SUMS ]] || fail "Missing package or SHA256SUMS for $package"
        grep -Fx -- "$(sha256sum -- "$package")" SHA256SUMS >/dev/null ||
            fail "SHA-256 checksum mismatch for $package"
        printf '%s: OK\n' "$package"
    )
done
mv -- "$download/$name" "$scratch/$name"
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
    cmp -- "$root/completions/fulgur.bash" "$prefix/share/bash-completion/completions/fulgur"
    cmp -- "$root/completions/_fulgur" "$prefix/share/zsh/site-functions/_fulgur"
    cmp -- "$root/completions/fulgur.fish" "$prefix/share/fish/vendor_completions.d/fulgur.fish"
done

cmp -- "$root/release/install-linux.sh" "$installed/install.sh"
sed "s/^package_kind=runtime$/package_kind=$flavor-sdk/" "$installed/install.sh" |
    cmp -- - "$sdk/install.sh"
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
grep -F '/fulgur' "$scratch/short-write" | grep -F 'File too large'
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

sdk_package=$sdk
sdk="$scratch/installed SDK"
"$installed/install.sh" "$sdk"
mv -- "$sdk_package/include/fulgur.h" "$scratch/fulgur.h"
if "$sdk_package/install.sh" "$sdk"; then
    fail 'Installer accepted an incomplete SDK'
fi
[[ ! -e "$sdk/include/fulgur.h" && ! -e "$sdk/lib/libfulgur.a" ]]
cmp -- "$installed/bin/fulgur" "$sdk/bin/fulgur"
mv -- "$scratch/fulgur.h" "$sdk_package/include/fulgur.h"

# A byte-identical header belonging to another installation stays unmanaged.
install -Dm644 -- "$sdk_package/include/fulgur.h" "$sdk/include/fulgur.h"
if "$sdk_package/install.sh" "$sdk"; then
    fail 'SDK installer adopted an unmanaged header'
fi
rm -- "$sdk/include/fulgur.h"
mkdir -m 750 -- "$sdk/lib"
cp -a -- "$sdk" "$scratch/before-sdk"
[[ $(stat -c %s "$sdk_package/lib/libfulgur.a") -gt 131072 ]]
if (trap '' XFSZ; ulimit -f 128 && "$sdk_package/install.sh" "$sdk") 2>"$scratch/short-write-sdk"; then
    fail 'SDK upgrade accepted a truncated library'
fi
grep -F '/libfulgur.a' "$scratch/short-write-sdk" | grep -F 'File too large'
diff -r -x include -x lib -- "$scratch/before-sdk" "$sdk"
[[ -z $(find "$sdk/include" "$sdk/lib" -type f -print -quit) ]]
"$sdk_package/install.sh" "$sdk"
[[ $(stat -c %a -- "$sdk/lib") == 750 ]]
diff -r -- "$sdk_package/include" "$sdk/include"
diff -r -- "$sdk_package/lib" "$sdk/lib"
examples=share/doc/Fulgur/examples
[[ ! -e "$installed/$examples" ]]
diff -r -- "$sdk_package/$examples" "$sdk/$examples"
diff -r -- "$root/examples/stream" "$sdk/$examples/stream"
if (( !cuda )); then [[ ! -e "$sdk/$examples/cuda" ]]; fi
"$sdk_package/install.sh" "$sdk"
printf '\n/* Local header edit */\n' >> "$sdk/include/fulgur.h"
if "$installed/install.sh" "$sdk"; then
    fail 'Runtime installer replaced an SDK installation'
fi
if "$sdk_package/install.sh" "$sdk"; then
    fail 'SDK upgrade accepted a modified header'
fi
grep -F 'Local header edit' "$sdk/include/fulgur.h"
cp -- "$sdk_package/include/fulgur.h" "$sdk/include/fulgur.h"

move_bin="$scratch/interrupt-bin"
mkdir -- "$move_bin"
cat > "$move_bin/mv" <<'SH'
#!/bin/sh
"$FULGUR_TEST_MV" "$@" || exit "$?"
if [ "$4" = "$FULGUR_TEST_DESTINATION" ]; then kill -TERM "$PPID"; fi
SH
chmod +x "$move_bin/mv"
real_mv=$(command -v mv)
interrupt_install() {
    if PATH="$move_bin:$PATH" FULGUR_TEST_MV="$real_mv" \
        FULGUR_TEST_DESTINATION="$2/$3" "$1/install.sh" "$2"; then
        fail 'The injected interruption did not stop installation'
    fi
    [[ -f "$2/share/doc/Fulgur/.install-sha256.pending" && -f "$2/$3" ]]
}

# A first install has only the pending manifest. The runtime uninstaller
# must discover and remove the SDK paths that were already published.
partial="$scratch/interrupted SDK"
interrupt_install "$sdk_package" "$partial" lib/libfulgur.a
[[ ! -e "$partial/share/doc/Fulgur/.install-sha256" ]]
"$installed/install.sh" --uninstall "$partial"
[[ -z $(find "$partial" -type f -print -quit) ]]

# When testing both flavors together, exercise replacement and removal of
# their different discovery files in the same prefix.
cuda_sdk_archive="$package_dir/Fulgur-$version-linux-x86_64-cuda-sdk.tar.gz"
if (( !cuda )) && [[ -f $cuda_sdk_archive ]]; then
    tar -xzf "$cuda_sdk_archive" -C "$scratch"
    cuda_sdk_package="$scratch/Fulgur-$version-linux-x86_64-cuda-sdk"
    interrupt_install "$cuda_sdk_package" "$sdk" lib/libfulgur.a
    cmp -- "$cuda_sdk_package/lib/libfulgur.a" "$sdk/lib/libfulgur.a"
    if "$sdk_package/install.sh" "$sdk" 2>"$scratch/wrong-retry"; then
        fail 'Resumed an interrupted SDK upgrade using a different package'
    fi
    grep -F 'Rerun it with the same package or uninstall first' "$scratch/wrong-retry"
    cmp -- "$cuda_sdk_package/lib/libfulgur.a" "$sdk/lib/libfulgur.a"
    "$cuda_sdk_package/install.sh" "$sdk"
    [[ ! -e "$sdk/share/doc/Fulgur/.install-sha256.pending" ]]
    [[ -s "$sdk/include/fulgur_cuda.h" && -s "$sdk/lib/pkgconfig/fulgur-cuda.pc" && ! -e "$sdk/lib/pkgconfig/fulgur.pc" ]]
    diff -r -- "$cuda_sdk_package/$examples" "$sdk/$examples"
    cmp -- "$cuda_sdk_package/lib/libfulgur.a" "$sdk/lib/libfulgur.a"
    "$sdk_package/install.sh" "$sdk"
    [[ -s "$sdk/lib/pkgconfig/fulgur.pc" && ! -e "$sdk/lib/pkgconfig/fulgur-cuda.pc" && ! -e "$sdk/include/fulgur_cuda.h" ]]
    [[ ! -e "$sdk/$examples/cuda" ]]
    cmp -- "$sdk_package/lib/libfulgur.a" "$sdk/lib/libfulgur.a"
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
    python3 "$root/tests/cli_benchmark.py" "$exe" --expect-build "$flavor"
fi
[[ ! -e "$installed/lib/pkgconfig/fulgur.pc" && ! -e "$installed/lib/pkgconfig/fulgur-cuda.pc" ]]
if (( cuda )); then
    [[ ! -e "$sdk/lib/pkgconfig/fulgur.pc" && -s "$sdk/lib/pkgconfig/fulgur-cuda.pc" ]]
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
target_compile_definitions(binding PRIVATE main=run_consumer FG_TEST_VERSION="${EXPECT_VERSION}"
    FG_TEST_CUDA=${EXPECT_CUDA} FG_TEST_CUDA_DEVICE=${EXPECT_CUDA} FG_TEST_CUDA_MAX_RATIO=${EXPECT_CUDA})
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
    diff -r -- "$root/examples/cuda" "$sdk/$examples/cuda"
    cmake -S "$sdk/$examples/cuda" -B "$scratch/device-build" -G Ninja \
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

cmake -S "$sdk/$examples/stream" -B "$scratch/stream-build" -G Ninja \
    "-DCMAKE_PREFIX_PATH=$sdk" -DCMAKE_C_FLAGS="-Wall -Wextra -Werror"
cmake --build "$scratch/stream-build"
stream="$scratch/stream-build/stream"
"$stream" encode "$exe" > "$scratch/encode.fg"
"$exe" -d -c "$scratch/encode.fg" | cmp -- "$exe" -
"$exe" --backend cpu --stream-checksum -c "$exe" > "$scratch/from-cli.fg"
"$stream" decode "$scratch/from-cli.fg" | cmp -- "$exe" -
if "$stream" decode "$scratch/from-cli.fg" > /dev/full; then
    fail 'Stream example accepted an output failure'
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
            mkdir "$scratch/pkgconfig"
            cp "$scratch/quickstart/roundtrip.c" "$scratch/pkgconfig/"
            cat > "$scratch/pkgconfig/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.22)
project(Consumer C)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FULGUR REQUIRED IMPORTED_TARGET fulgur)
add_executable(roundtrip roundtrip.c)
target_link_libraries(roundtrip PRIVATE PkgConfig::FULGUR)
CMAKE
            cmake -S "$scratch/pkgconfig" -B "$scratch/pkgconfig-build" -G Ninja
            cmake --build "$scratch/pkgconfig-build"
            [[ $("$scratch/pkgconfig-build/roundtrip") == "Hello from Fulgur" ]]
        )
    else
        printf 'Skipping pkg-config consumer check. Install pkg-config and make to run it.\n'
    fi
fi
printf '\n/* Local header edit */\n' >> "$sdk/include/fulgur.h"
"$sdk_package/install.sh" --uninstall "$sdk"
[[ ! -e "$sdk/bin/fulgur" && ! -e "$sdk/lib/libfulgur.a" &&
    ! -e "$sdk/lib/cmake/Fulgur/FulgurConfig.cmake" && ! -e "$sdk/lib/pkgconfig/fulgur.pc" &&
    ! -e "$sdk/include/fulgur_cuda.h" && ! -e "$sdk/$examples" &&
    ! -e "$sdk/share/doc/Fulgur/.install-sha256" ]]
grep -F 'Local header edit' "$sdk/include/fulgur.h"
printf 'Installed CLI and C SDK verified for %s\n' "$archive"
