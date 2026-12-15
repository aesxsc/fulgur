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
for setting in CMAKE_BUILD_TYPE:STRING=Release BUILD_SHARED_LIBS=OFF FULGUR_ARCHIVE=ON; do
    key=${setting%=*}
    value=${setting#*=}
    if [[ $key == *:* ]]; then
        grep -Fxq "$setting" "$cache"
    else
        grep -Eq "^${key}:[A-Z]+=${value}$" "$cache"
    fi || fail 'Use a single-config Release build with static Fulgur and archive support.'
done
grep -Eq '^FULGUR_LIBARCHIVE_LIBRARY:FILEPATH=.+\.a$' "$cache" ||
    fail 'Use a matching static libarchive for release packages.'

flavor=cpu
if grep -Fxq 'FULGUR_CUDA:BOOL=ON' "$cache"; then
    grep -Fxq 'FULGUR_BWT:BOOL=ON' "$cache" ||
        fail 'The CUDA package requires GPU max-ratio support.'
    grep -Eq '^FULGUR_CUDA_NOTICE:FILEPATH=.+' "$cache" ||
        fail 'Set FULGUR_CUDA_NOTICE to the CUDA Toolkit license.'
    grep -Eq '^FULGUR_LIBCUBWT_SOURCE_DIR:PATH=.+' "$cache" ||
        fail 'Build CUDA packages from libcubwt source to include its objects and notices.'
    flavor=cuda
fi

if ! elf_header=$(readelf -hW "$build_dir/fulgur") ||
   ! grep -Eq 'Machine:.*Advanced Micro Devices X86-64' <<< "$elf_header"; then
    fail 'Use a built Linux x86-64 executable.'
fi
dynamic=$(readelf -dW "$build_dir/fulgur")
if grep -Eq '\((RPATH|RUNPATH)\)' <<< "$dynamic"; then
    fail 'The release executable has an embedded dynamic library search path.'
fi
while IFS= read -r needed; do
    case "$needed" in
        libc.so.6|libm.so.6|libdl.so.2|librt.so.1|libpthread.so.0|ld-linux-x86-64.so.2) ;;
        *) fail "Unexpected runtime dependency $needed. Link libstdc++ and libgcc statically." ;;
    esac
done < <(sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' <<< "$dynamic")

version=$(sed -n 's/^set(CPACK_PACKAGE_VERSION "\([^"]*\)")$/\1/p' "$config")
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?$ ]] ||
    fail 'Missing or invalid package version in CPack configuration.'

mkdir -p -- "$2"
output_dir=$(realpath -e -- "$2")
name=Fulgur-$version-linux-x86_64-$flavor
components=(--component Runtime)
if [[ ${3:-} == --sdk ]]; then
    name+=-sdk
    components=()
fi
staging=$(mktemp -d -- "$output_dir/.fulgur.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
# CMake creates package directories with the process umask.
umask 022
cmake --install "$build_dir" --prefix "$staging/$name" --strip "${components[@]}"
install -m 755 -- "$release_dir/install-linux.sh" "$staging/$name/install.sh"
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
    install -Dm644 -t "$staging/$name/examples/cuda" -- \
        "$release_dir/../examples/cuda/"{CMakeLists.txt,roundtrip.c}
fi
tar -C "$staging" --sort=name --format=ustar --owner=0 --group=0 --numeric-owner \
    --mtime="@${SOURCE_DATE_EPOCH:-0}" -cf - "$name" |
    gzip -n > "$staging/$name.tar.gz"
(
    cd "$staging"
    sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
)
mv -- "$staging/$name.tar.gz" "$staging/$name.tar.gz.sha256" "$output_dir/"
