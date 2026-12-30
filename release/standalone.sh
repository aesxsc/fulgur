#!/usr/bin/env bash
# Build a zero-dependency musl-static Linux x86-64 fallback executable
# (fulgur-linux-x86_64-static) from a verified Fulgur source tarball.
#
# Designed to run inside Alpine Linux x86-64 (e.g. alpine:3.21 with
# build-base, cmake, ninja, binutils) and produce a deterministic,
# MIT-licensed musl static ELF with full UTF-8 directory archive support.
set -euo pipefail
export LC_ALL=C TZ=UTC

usage() {
    echo "Usage: $0 SOURCE_TARBALL OUTPUT_DIR VERSION SOURCE_SHA256 [INPUTS_DIR]" >&2
    exit 2
}
(( $# >= 4 && $# <= 5 )) || usage

source_tar=$(realpath "$1")
[[ -f "$source_tar" ]] || { echo "standalone.sh: missing source tarball: $1" >&2; exit 1; }
output_dir=$2
version=$3
source_sha=$4
inputs_dir=${5:-}
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-(dev|alpha|beta|rc)\.[0-9]+)?$ ]] || usage
[[ $source_sha =~ ^[0-9a-f]{64}$ ]] || usage

actual_sha=$(sha256sum -- "$source_tar" | awk '{print $1}')
[[ $actual_sha == "$source_sha" ]] || {
    echo "standalone.sh: source tarball SHA-256 mismatch ($actual_sha != $source_sha)" >&2
    exit 1
}

export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1797120000}"
export ZERO_AR_DATE=1

work=$(mktemp -d "${TMPDIR:-/tmp}/fulgur-static.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
umask 022

mkdir -p -- "$work/src" "$work/deps" "$work/build"
tar -xzf "$source_tar" --strip-components=1 -C "$work/src"

if [[ -n $inputs_dir ]]; then
    inputs_dir=$(realpath "$inputs_dir")
    [[ -d "$inputs_dir" ]] || { echo "standalone.sh: missing inputs dir: $inputs_dir" >&2; exit 1; }
    if [[ -f "$inputs_dir/libarchive-3.8.11.tar.gz" ]]; then
        cp -- "$inputs_dir/libarchive-3.8.11.tar.gz" "$work/deps/"
    fi
fi

cmake -DWORK_DIR="$work/deps" -P "$work/src/release/libarchive.cmake"
# Static binaries have no host locale database on minimal/scratch containers.
# Patch pinned libarchive to treat archive paths as UTF-8 directly, matching
# Fulgur's FG_STATIC_UTF8_LOCALE adapter.
archive_str="$work/deps/libarchive-3.8.11/libarchive/archive_string.c"
grep -q 'return nl_langinfo(CODESET);' "$archive_str"
sed -i 's/return nl_langinfo(CODESET);/return "UTF-8";/' "$archive_str"
cmake --build "$work/deps/build" --target archive_static

prefix_map="-ffile-prefix-map=$work=."
cmake -S "$work/src" -B "$work/build" -G Ninja \
    -C "$work/deps/fulgur-libarchive.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$prefix_map" \
    -DCMAKE_CXX_FLAGS="-DFG_STATIC_UTF8_LOCALE $prefix_map" \
    -DCMAKE_EXE_LINKER_FLAGS="-static -s -Wl,--build-id=none" \
    -DBUILD_SHARED_LIBS=OFF \
    -DFULGUR_BUILD_CLI=ON \
    -DFULGUR_ARCHIVE=ON \
    -DFULGUR_CUDA=OFF \
    -DFULGUR_BWT=OFF \
    -DBUILD_TESTING=OFF \
    -DCMAKE_POSITION_INDEPENDENT_CODE=OFF
cmake --build "$work/build"

exe="$work/build/fulgur"
readelf -lW "$exe" > "$work/headers"
readelf -dW "$exe" > "$work/dynamic"
if grep -E 'INTERP|NEEDED' "$work/headers" "$work/dynamic"; then
    echo "standalone.sh: binary is not fully static" >&2
    exit 1
fi
grep -E 'GNU_STACK.* RW ' "$work/headers" >/dev/null || {
    echo "standalone.sh: missing non-executable GNU_STACK" >&2
    exit 1
}

[[ $("$exe" --version) == "fulgur $version" ]] || {
    echo "standalone.sh: unexpected version output: $("$exe" --version)" >&2
    exit 1
}

# Verify UTF-8 directory archive and file roundtrip directly inside the static runtime
mkdir -p "$work/utf8/örnek"
cp -- "$work/src/LICENSE" "$work/utf8/örnek/東京"
"$exe" -q -a --verify -o "$work/utf8.tar.fg" "$work/utf8"
"$exe" -q -x -o "$work/utf8-out" "$work/utf8.tar.fg"
diff -r "$work/utf8" "$work/utf8-out/utf8"

mkdir -p -- "$output_dir"
install -m 0755 "$exe" "$output_dir/fulgur-linux-x86_64-static"
echo "Built static Linux x86-64 fallback: $output_dir/fulgur-linux-x86_64-static ($(wc -c < "$output_dir/fulgur-linux-x86_64-static") bytes)"
