#!/usr/bin/env bash
set -euo pipefail
release_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export LC_ALL=C

if (( $# < 2 || $# > 3 )) || { (( $# == 3 )) && [[ $3 != --sdk ]]; }; then
    printf 'Usage: %s BUILD_DIR OUTPUT_DIR [--sdk]\n' "$0" >&2
    exit 2
fi

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

build_dir=$(realpath -e -- "$1")
cache=$build_dir/CMakeCache.txt
config=$build_dir/CPackConfig.cmake
[[ -f $cache && -f $config ]] || fail 'Configure the Fulgur build before packaging.'
cache_bool() {
    local value
    value=$(sed -n "s/^$1:[A-Z]*=//p" "$cache")
    case ${value^^} in
        ON|TRUE|YES|Y|1) echo ON ;;
        OFF|FALSE|NO|N|0) echo OFF ;;
        *) fail "Missing or invalid $1 in CMakeCache.txt. Reconfigure and rebuild." ;;
    esac
}

require_bool() {
    local actual
    actual=$(cache_bool "$1")
    [[ $actual == "$2" ]] || fail "Release packages require -D$1=$2. Reconfigure and rebuild."
}

grep -Fxq 'CMAKE_BUILD_TYPE:STRING=Release' "$cache" ||
    fail 'Use a single-config Release build.'
require_bool BUILD_SHARED_LIBS OFF
require_bool FULGUR_BUILD_CLI ON
require_bool FULGUR_ARCHIVE ON
grep -Eq '^FULGUR_LIBARCHIVE_LIBRARY:FILEPATH=.+\.a$' "$cache" ||
    fail 'Use a matching static libarchive for release packages.'
if [[ ${3:-} == --sdk ]]; then
    # Native packages relocate the portable SDK after extraction.
    grep -Fxq 'CMAKE_INSTALL_LIBDIR:PATH=lib' "$cache" ||
        fail 'Portable SDKs require lib. Reconfigure with -DCMAKE_INSTALL_LIBDIR=lib and rebuild.'
fi

flavor=cpu
cuda=$(cache_bool FULGUR_CUDA)
if [[ $cuda == ON ]]; then
    require_bool FULGUR_CUDA_DEVICE_API ON
    require_bool FULGUR_BWT ON
    grep -Eq '^FULGUR_CUDA_NOTICE:FILEPATH=.+' "$cache" ||
        fail 'Set FULGUR_CUDA_NOTICE to the CUDA Toolkit license.'
    grep -Eq '^FULGUR_LIBCUBWT_SOURCE_DIR:PATH=.+' "$cache" ||
        fail 'Build CUDA packages from libcubwt source to include its objects and notices.'
    flavor=cuda
fi

if ! elf_header=$(readelf -hW "$build_dir/fulgur"); then
    fail 'Use a built Linux ELF executable.'
fi
if grep -Eq 'Machine:.*Advanced Micro Devices X86-64' <<< "$elf_header"; then
    arch=x86_64
    loader=ld-linux-x86-64.so.2
elif grep -Eq 'Machine:.*AArch64' <<< "$elf_header"; then
    arch=aarch64
    loader=ld-linux-aarch64.so.1
else
    fail 'Use a built Linux x86-64 or AArch64 executable.'
fi
dynamic=$(readelf -dW "$build_dir/fulgur")
if grep -Eq '\((RPATH|RUNPATH)\)' <<< "$dynamic"; then
    fail 'The release executable has an embedded dynamic library search path.'
fi
while IFS= read -r needed; do
    case "$needed" in
        libc.so.6|libm.so.6|libdl.so.2|librt.so.1|libpthread.so.0|"$loader") ;;
        *) fail "Unexpected runtime dependency $needed. Link libstdc++ and libgcc statically." ;;
    esac
done < <(sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' <<< "$dynamic")
requirements=$(readelf -VW "$build_dir/fulgur")
latest_glibc=$(awk '$2 == "Name:" && $3 ~ /^GLIBC_[0-9]+(\.[0-9]+)+$/ {sub(/^GLIBC_/, "", $3); print $3}' \
    <<< "$requirements" | sort -V | tail -1)
[[ -n $latest_glibc ]] || fail 'No versioned glibc dependency found in the release executable.'
max_glibc=${FULGUR_MAX_GLIBC:-$( [[ $arch == aarch64 ]] && echo 2.38 || echo 2.34 )}
[[ $(printf '%s\n' "$latest_glibc" "$max_glibc" | sort -V | tail -1) == "$max_glibc" ]] ||
    fail "Release executable requires glibc $latest_glibc. Build against the supported glibc $max_glibc baseline."

version=$(sed -n 's/^set(CPACK_PACKAGE_VERSION "\([^"]*\)")$/\1/p' "$config")
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?$ ]] ||
    fail 'Missing or invalid package version in CPack configuration.'
[[ $("$build_dir/fulgur" --version) == "fulgur $version" ]] ||
    fail "Built executable does not report fulgur $version. Rebuild it before packaging."

mkdir -p -- "$2"
output_dir=$(realpath -e -- "$2")
if [[ ${3:-} == --sdk ]]; then
    name=Fulgur-$version-linux-$arch-$flavor-sdk
    components=()
elif [[ $flavor == cuda ]]; then
    # The CUDA-enabled runtime includes CPU fallback with zero NVIDIA driver
    # requirements and serves as the universal Linux x86-64 distribution.
    name=Fulgur-$version-linux-$arch
    components=(--component Runtime)
else
    name=Fulgur-$version-linux-$arch-cpu
    components=(--component Runtime)
fi
staging=$(mktemp -d -- "$output_dir/.fulgur.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
# CMake creates package directories with the process umask.
umask 022
cmake --install "$build_dir" --prefix "$staging/$name" --strip "${components[@]}"
if [[ ${3:-} == --sdk ]]; then
    sed "s/^package_kind=runtime$/package_kind=$flavor-sdk/" \
        "$release_dir/install-linux.sh" > "$staging/$name/install.sh"
    chmod 755 -- "$staging/$name/install.sh"
else
    install -m 755 -- "$release_dir/install-linux.sh" "$staging/$name/install.sh"
fi
notices=(libarchive-COPYING)
if [[ $flavor == cuda ]]; then
    notices+=(NVIDIA-CUDA-LICENSE libcubwt/AUTHORS libcubwt/LICENSE
              Apache-2.0.txt libsais-Apache-2.0-LLVM.txt)
fi
for notice in "${notices[@]}"; do
    [[ -s "$staging/$name/share/doc/Fulgur/$notice" ]] ||
        fail "Missing or empty package notice: $notice"
done
if [[ ${3:-} == --sdk && $flavor == cuda ]]; then
    [[ -f "$staging/$name/include/fulgur_cuda.h" ]] ||
        fail 'CUDA SDK packages require FULGUR_CUDA_DEVICE_API=ON so the device-buffer header is shipped.'
    # NVCC embeds its process ID in local ELF FILE symbols. Normalize only
    # the staged SDK copy and verify the externally visible symbols survive.
    library=$staging/$name/lib/libfulgur.a
    nm -g "$library" > "$staging/globals"
    objcopy --enable-deterministic-archives --wildcard --strip-symbol='tmpxft_*.cudafe1.cpp' "$library"
    nm -g "$library" | cmp "$staging/globals" -
fi
tar -C "$staging" --sort=name --format=ustar --owner=0 --group=0 --numeric-owner \
    --mtime="@${SOURCE_DATE_EPOCH:-0}" -cf - "$name" |
    gzip -n > "$staging/$name.tar.gz"
mv -- "$staging/$name.tar.gz" "$output_dir/"
(
    cd "$output_dir"
    entry=$(sha256sum "$name.tar.gz")
    if [[ -f SHA256SUMS ]]; then
        grep -Fv "  $name.tar.gz" SHA256SUMS > "$staging/SHA256SUMS" || true
    else
        : > "$staging/SHA256SUMS"
    fi
    printf '%s\n' "$entry" >> "$staging/SHA256SUMS"
    LC_ALL=C sort -k2,2 "$staging/SHA256SUMS" > "$staging/SHA256SUMS.sorted"
    mv -- "$staging/SHA256SUMS.sorted" SHA256SUMS
)
