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
cuda=0
[[ $name != *-cuda ]] || cuda=1
[[ ! -e "$installed/lib/pkgconfig/fulgur.pc" ]]
if (( cuda )); then
    [[ ! -e "$sdk/lib/pkgconfig/fulgur.pc" ]]
else
    [[ -s "$sdk/lib/pkgconfig/fulgur.pc" ]]
fi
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
if (( !cuda )); then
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
