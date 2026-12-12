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
runtime=
for archive_path in "${archives[@]}"; do
    archive=${archive_path##*/}
    for artifact in "$archive" "$archive.sha256"; do
        cmp -- "$scratch/022/$artifact" "$scratch/077/$artifact"
        [[ $(stat -c %a -- "$scratch/022/$artifact") == 644 ]]
        [[ $(stat -c %a -- "$scratch/077/$artifact") == 644 ]]
    done
    if [[ $archive != *-sdk.tar.gz ]]; then runtime="$scratch/077/$archive"; fi
done
bash "$root/tests/linux_package_install.sh" "$runtime"
