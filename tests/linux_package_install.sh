#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
    printf 'Usage: %s RUNTIME_TAR_GZ [--max-glibc VERSION]\n' "$0" >&2
    exit 2
}

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

max_glibc=
case $# in
    1) ;;
    3)
        [[ $2 == --max-glibc && $3 =~ ^[0-9]+(\.[0-9]+)+$ ]] || usage
        max_glibc=$3
        ;;
    *) usage ;;
esac
archive=${1##*/}
[[ $archive =~ ^Fulgur-([0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?)-linux-x86_64-(cpu|cuda)\.tar\.gz$ ]] || usage
version=${BASH_REMATCH[1]}
name=${archive%.tar.gz}
package_dir=$(cd -- "$(dirname -- "$1")" && pwd)
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

for package in "$archive" "$name-sdk.tar.gz"; do
    (
        cd -- "$package_dir"
        [[ -f $package && -f $package.sha256 ]] || fail "Missing package or checksum file for $package"
        sha256sum -- "$package" | cmp -s -- "$package.sha256" - ||
            fail "SHA-256 checksum mismatch for $package"
        printf '%s: OK\n' "$package"
    )
    tar -xzf "$package_dir/$package" -C "$scratch"
done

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
for document in CHANGELOG.md docs/usage.md docs/build.md docs/format.md; do
    cmp -- "$root/$document" "$installed/share/doc/Fulgur/${document##*/}"
    cmp -- "$root/$document" "$sdk/share/doc/Fulgur/${document##*/}"
done
for prefix in "$installed" "$sdk"; do
    cmp -- "$root/docs/fulgur.1" "$prefix/share/man/man1/fulgur.1"
done

exe="$installed/bin/fulgur"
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
cuda=0
[[ $name != *-cuda ]] || cuda=1
python3 "$root/tests/cli_workflow.py" "$exe" "$cuda"
python3 "$root/tests/archive_cli.py" "$exe" "$exe"

mkdir -- "$scratch/consumer"
cp -- "$root/tests/c_api.c" "$scratch/consumer/"
cat > "$scratch/consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.26)
project(FulgurConsumer LANGUAGES C)
find_package(Fulgur CONFIG REQUIRED PATHS "${FULGUR_SDK_PREFIX}" NO_DEFAULT_PATH)
add_executable(consumer c_api.c)
target_compile_features(consumer PRIVATE c_std_11)
target_link_libraries(consumer PRIVATE Fulgur::fulgur)
CMAKE
cmake -S "$scratch/consumer" -B "$scratch/consumer-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release "-DFULGUR_SDK_PREFIX=$sdk"
cmake --build "$scratch/consumer-build"
"$scratch/consumer-build/consumer"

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
printf 'Installed CLI and relocated C SDK verified for %s\n' "$archive"
