#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    printf 'Usage: %s RELEASE_BUILD_DIR\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
for mask in 022 077; do
    (
        umask "$mask"
        bash "$root/release/linux.sh" "$1" "$scratch/$mask"
        bash "$root/release/linux.sh" "$1" "$scratch/$mask" --sdk
    )
done

archives=("$scratch/022"/Fulgur-*-linux-x86_64-*.tar.gz)
[[ ${#archives[@]} == 2 ]]
installed=
for archive_path in "${archives[@]}"; do
    archive=${archive_path##*/}
    for artifact in "$archive" "$archive.sha256"; do
        cmp -- "$scratch/022/$artifact" "$scratch/077/$artifact"
        [[ $(stat -c %a -- "$scratch/022/$artifact") == 644 ]]
        [[ $(stat -c %a -- "$scratch/077/$artifact") == 644 ]]
    done
    (cd "$scratch/077" && sha256sum -c -- "$archive.sha256")
    tar -xzf "$scratch/077/$archive" -C "$scratch"
    if [[ $archive != *-sdk.tar.gz ]]; then installed="$scratch/${archive%.tar.gz}"; fi
done

[[ -n $installed ]]
sdk="$scratch/relocated sdk"
mv -- "$installed-sdk" "$sdk"
[[ ! -e "$installed/include/fulgur.h" && -s "$sdk/include/fulgur.h" ]]
[[ -s "$sdk/share/doc/Fulgur/LICENSE" ]]
docs="$installed/share/doc/Fulgur"
for document in LICENSE CHANGELOG.md usage.md build.md format.md; do
    [[ -s "$docs/$document" ]]
done
[[ -s "$installed/share/man/man1/fulgur.1" ]]
exe="$installed/bin/fulgur"
python3 "$root/tests/cli_workflow.py" "$exe"
python3 "$root/tests/archive_cli.py" "$exe" "$exe"

mkdir -- "$scratch/consumer"
cp -- "$root/tests/c_api.c" "$scratch/consumer/"
cat > "$scratch/consumer/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.26)
project(FulgurConsumer LANGUAGES C)
find_package(Fulgur CONFIG REQUIRED PATHS "${FULGUR_SDK_PREFIX}" NO_DEFAULT_PATH)
add_executable(consumer c_api.c)
target_link_libraries(consumer PRIVATE Fulgur::fulgur)
CMAKE
cmake -S "$scratch/consumer" -B "$scratch/consumer-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release "-DFULGUR_SDK_PREFIX=$sdk"
cmake --build "$scratch/consumer-build"
"$scratch/consumer-build/consumer"
