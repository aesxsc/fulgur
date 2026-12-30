#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
    cat >&2 <<EOF
Usage:
  $0 BUILD_DIR OUTPUT_DIR                     Package universal/CPU runtime tarball
  $0 BUILD_DIR OUTPUT_DIR --sdk               Package single-flavor SDK tarball
  $0 --sdk CPU_BUILD_DIR CUDA_BUILD_DIR OUTPUT_DIR
                                              Package consolidated CPU+CUDA SDK tarball
EOF
    exit 2
}

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

cache_bool() {
    local cache=$1 key=$2 value
    value=$(sed -n "s/^$key:[A-Z]*=//p" "$cache")
    case ${value^^} in
        ON|TRUE|YES|Y|1) echo ON ;;
        OFF|FALSE|NO|N|0) echo OFF ;;
        *) fail "Missing or invalid $key in CMakeCache.txt. Reconfigure and rebuild." ;;
    esac
}

require_bool() {
    local cache=$1 key=$2 expected=$3 actual
    actual=$(cache_bool "$cache" "$key")
    [[ $actual == "$expected" ]] || fail "Release packages require -D$key=$expected. Reconfigure and rebuild."
}

validate_build() {
    local build_dir=$1 expect_sdk=$2
    local cache=$build_dir/CMakeCache.txt
    local config=$build_dir/CPackConfig.cmake
    [[ -f $cache && -f $config ]] || fail "Configure the Fulgur build before packaging: $build_dir"

    grep -Fxq 'CMAKE_BUILD_TYPE:STRING=Release' "$cache" ||
        fail 'Use a single-config Release build.'
    require_bool "$cache" BUILD_SHARED_LIBS OFF
    require_bool "$cache" FULGUR_BUILD_CLI ON
    require_bool "$cache" FULGUR_ARCHIVE ON
    grep -Eq '^FULGUR_LIBARCHIVE_LIBRARY:FILEPATH=.+\.a$' "$cache" ||
        fail 'Use a matching static libarchive for release packages.'
    if (( expect_sdk )); then
        grep -Fxq 'CMAKE_INSTALL_LIBDIR:PATH=lib' "$cache" ||
            fail 'Portable SDKs require lib. Reconfigure with -DCMAKE_INSTALL_LIBDIR=lib and rebuild.'
    fi

    local cuda
    cuda=$(cache_bool "$cache" FULGUR_CUDA)
    if [[ $cuda == ON ]]; then
        require_bool "$cache" FULGUR_CUDA_DEVICE_API ON
        require_bool "$cache" FULGUR_BWT ON
        grep -Eq '^FULGUR_CUDA_NOTICE:FILEPATH=.+' "$cache" ||
            fail 'Set FULGUR_CUDA_NOTICE to the CUDA Toolkit license.'
        grep -Eq '^FULGUR_LIBCUBWT_SOURCE_DIR:PATH=.+' "$cache" ||
            fail 'Build CUDA packages from libcubwt source to include its objects and notices.'
    fi

    local elf_header arch loader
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
    local dynamic
    dynamic=$(readelf -dW "$build_dir/fulgur")
    if grep -Eq '\((RPATH|RUNPATH)\)' <<< "$dynamic"; then
        fail 'The release executable has an embedded dynamic library search path.'
    fi
    local needed
    while IFS= read -r needed; do
        case "$needed" in
            libc.so.6|libm.so.6|libdl.so.2|librt.so.1|libpthread.so.0|"$loader") ;;
            *) fail "Unexpected runtime dependency $needed. Link libstdc++ and libgcc statically." ;;
        esac
    done < <(sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' <<< "$dynamic")
    local requirements latest_glibc max_glibc
    requirements=$(readelf -VW "$build_dir/fulgur")
    latest_glibc=$(awk '$2 == "Name:" && $3 ~ /^GLIBC_[0-9]+(\.[0-9]+)+$/ {sub(/^GLIBC_/, "", $3); print $3}' \
        <<< "$requirements" | sort -V | tail -1)
    [[ -n $latest_glibc ]] || fail 'No versioned glibc dependency found in the release executable.'
    max_glibc=${FULGUR_MAX_GLIBC:-$( [[ $arch == aarch64 ]] && echo 2.38 || echo 2.34 )}
    [[ $(printf '%s\n' "$latest_glibc" "$max_glibc" | sort -V | tail -1) == "$max_glibc" ]] ||
        fail "Release executable requires glibc $latest_glibc. Build against the supported glibc $max_glibc baseline."

    local version
    version=$(sed -n 's/^set(CPACK_PACKAGE_VERSION "\([^"]*\)")$/\1/p' "$config")
    [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?$ ]] ||
        fail 'Missing or invalid package version in CPack configuration.'
    [[ $("$build_dir/fulgur" --version) == "fulgur $version" ]] ||
        fail "Built executable does not report fulgur $version. Rebuild it before packaging."

    VALIDATED_ARCH=$arch
    VALIDATED_VERSION=$version
    VALIDATED_CUDA=$cuda
}

normalize_cuda_archive() {
    local library=$1 work=$2
    nm -g "$library" > "$work/globals"
    objcopy --enable-deterministic-archives --wildcard --strip-symbol='tmpxft_*.cudafe1.cpp' "$library"
    nm -g "$library" | cmp "$work/globals" -
}

pack_tarball() {
    local staging=$1 name=$2 output_dir=$3
    tar -C "$staging" --sort=name --format=ustar --owner=0 --group=0 --numeric-owner \
        --mtime="@${SOURCE_DATE_EPOCH:-0}" -cf - "$name" |
        gzip -n > "$staging/$name.tar.gz"
    mv -- "$staging/$name.tar.gz" "$output_dir/"
    (
        cd "$output_dir"
        local entry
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
}

if (( $# == 4 )) && [[ $1 == --sdk ]]; then
    cpu_build=$(realpath -e -- "$2")
    cuda_build=$(realpath -e -- "$3")
    validate_build "$cpu_build" 1
    cpu_arch=$VALIDATED_ARCH cpu_ver=$VALIDATED_VERSION cpu_cuda=$VALIDATED_CUDA
    [[ $cpu_cuda == OFF ]] || fail 'First consolidated SDK build must be CPU-only (-DFULGUR_CUDA=OFF).'
    validate_build "$cuda_build" 1
    cuda_arch=$VALIDATED_ARCH cuda_ver=$VALIDATED_VERSION cuda_flag=$VALIDATED_CUDA
    [[ $cuda_flag == ON ]] || fail 'Second consolidated SDK build must enable CUDA (-DFULGUR_CUDA=ON).'
    [[ $cpu_arch == "$cuda_arch" && $cpu_ver == "$cuda_ver" ]] ||
        fail 'CPU and CUDA builds must have matching architecture and version.'

    mkdir -p -- "$4"
    output_dir=$(realpath -e -- "$4")
    name="Fulgur-$cpu_ver-linux-$cpu_arch-sdk"
    staging=$(mktemp -d -- "$output_dir/.fulgur.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    umask 022

    # Install CPU Development + Runtime docs base, then layer CUDA SDK library, headers, examples, notices.
    cmake --install "$cpu_build" --prefix "$staging/$name" --strip --component Development
    cmake --install "$cuda_build" --prefix "$staging/cuda" --strip

    install -m 644 "$staging/cuda/include/fulgur_cuda.h" "$staging/$name/include/fulgur_cuda.h"
    install -m 644 "$staging/cuda/lib/libfulgur.a" "$staging/$name/lib/libfulgur_cuda.a"
    normalize_cuda_archive "$staging/$name/lib/libfulgur_cuda.a" "$staging"

    # Point fulgur-cuda.pc at -lfulgur_cuda so both CPU (-lfulgur) and CUDA (-lfulgur_cuda) coexist cleanly.
    sed 's/-lfulgur\b/-lfulgur_cuda/g' "$staging/cuda/lib/pkgconfig/fulgur-cuda.pc" \
        > "$staging/$name/lib/pkgconfig/fulgur-cuda.pc"
    chmod 644 "$staging/$name/lib/pkgconfig/fulgur-cuda.pc"

    # Generate relocatable FulgurCudaTargets.cmake defining Fulgur::cuda -> lib/libfulgur_cuda.a.
    cat > "$staging/$name/lib/cmake/Fulgur/FulgurCudaTargets.cmake" <<'CMAKE'
get_filename_component(_IMPORT_PREFIX "${CMAKE_CURRENT_LIST_FILE}" PATH)
get_filename_component(_IMPORT_PREFIX "${_IMPORT_PREFIX}" PATH)
get_filename_component(_IMPORT_PREFIX "${_IMPORT_PREFIX}" PATH)
get_filename_component(_IMPORT_PREFIX "${_IMPORT_PREFIX}" PATH)
if(_IMPORT_PREFIX STREQUAL "/")
  set(_IMPORT_PREFIX "")
endif()

add_library(Fulgur::cuda STATIC IMPORTED)
set_target_properties(Fulgur::cuda PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_IMPORT_PREFIX}/include"
  INTERFACE_LINK_LIBRARIES "Threads::Threads;$<$<LINK_LANGUAGE:C>:stdc++>;CUDA::cudart_static;$<LINK_ONLY:m>"
  IMPORTED_LOCATION "${_IMPORT_PREFIX}/lib/libfulgur_cuda.a"
)
unset(_IMPORT_PREFIX)
CMAKE
    chmod 644 "$staging/$name/lib/cmake/Fulgur/FulgurCudaTargets.cmake"

    cp -a "$staging/cuda/share/doc/Fulgur/examples/cuda" "$staging/$name/share/doc/Fulgur/examples/"
    for notice in NVIDIA-CUDA-LICENSE Apache-2.0.txt libsais-Apache-2.0-LLVM.txt; do
        install -m 644 "$staging/cuda/share/doc/Fulgur/$notice" "$staging/$name/share/doc/Fulgur/$notice"
    done
    cp -a "$staging/cuda/share/doc/Fulgur/libcubwt" "$staging/$name/share/doc/Fulgur/"

    for f in include/fulgur.h include/fulgur_cuda.h lib/libfulgur.a lib/libfulgur_cuda.a \
             lib/pkgconfig/fulgur.pc lib/pkgconfig/fulgur-cuda.pc \
             lib/cmake/Fulgur/FulgurConfig.cmake lib/cmake/Fulgur/FulgurTargets.cmake \
             lib/cmake/Fulgur/FulgurCudaTargets.cmake \
             share/doc/Fulgur/LICENSE share/doc/Fulgur/NVIDIA-CUDA-LICENSE \
             share/doc/Fulgur/libcubwt/AUTHORS share/doc/Fulgur/libcubwt/LICENSE; do
        [[ -s "$staging/$name/$f" ]] || fail "Missing or empty consolidated SDK file: $f"
    done

    pack_tarball "$staging" "$name" "$output_dir"
    exit 0
fi

if (( $# < 2 || $# > 3 )) || { (( $# == 3 )) && [[ $3 != --sdk ]]; }; then
    usage
fi

build_dir=$(realpath -e -- "$1")
is_sdk=0
[[ ${3:-} == --sdk ]] && is_sdk=1
validate_build "$build_dir" "$is_sdk"
arch=$VALIDATED_ARCH version=$VALIDATED_VERSION cuda=$VALIDATED_CUDA

mkdir -p -- "$2"
output_dir=$(realpath -e -- "$2")
if (( is_sdk )); then
    if [[ $cuda == ON ]]; then
        name="Fulgur-$version-linux-$arch-cuda-sdk"
    else
        name="Fulgur-$version-linux-$arch-cpu-sdk"
    fi
    components=(--component Development)
elif [[ $cuda == ON ]]; then
    name="Fulgur-$version-linux-$arch"
    components=(--component Runtime)
else
    name="Fulgur-$version-linux-$arch-cpu"
    components=(--component Runtime)
fi

staging=$(mktemp -d -- "$output_dir/.fulgur.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
umask 022
cmake --install "$build_dir" --prefix "$staging/$name" --strip "${components[@]}"

notices=()
if (( !is_sdk )); then
    notices+=(libarchive-COPYING)
fi
if [[ $cuda == ON ]]; then
    if (( is_sdk )); then
        cmake --install "$build_dir" --prefix "$staging/rt" --strip --component Runtime
        for notice in NVIDIA-CUDA-LICENSE Apache-2.0.txt libsais-Apache-2.0-LLVM.txt; do
            install -m 644 "$staging/rt/share/doc/Fulgur/$notice" "$staging/$name/share/doc/Fulgur/$notice"
        done
        cp -a "$staging/rt/share/doc/Fulgur/libcubwt" "$staging/$name/share/doc/Fulgur/"
    fi
    notices+=(NVIDIA-CUDA-LICENSE libcubwt/AUTHORS libcubwt/LICENSE
              Apache-2.0.txt libsais-Apache-2.0-LLVM.txt)
fi
for notice in "${notices[@]}"; do
    [[ -s "$staging/$name/share/doc/Fulgur/$notice" ]] ||
        fail "Missing or empty package notice: $notice"
done
if (( is_sdk )) && [[ $cuda == ON ]]; then
    [[ -f "$staging/$name/include/fulgur_cuda.h" ]] ||
        fail 'CUDA SDK packages require FULGUR_CUDA_DEVICE_API=ON.'
    normalize_cuda_archive "$staging/$name/lib/libfulgur.a" "$staging"
fi

pack_tarball "$staging" "$name" "$output_dir"
