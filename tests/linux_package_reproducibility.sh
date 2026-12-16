#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    printf 'Usage: %s RELEASE_BUILD_DIR\n' "$0" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

# Check configuration errors before the packager needs any binaries.
cp "$1/CPackConfig.cmake" "$scratch/"
reject_config() {
    local expected=$1
    shift
    sed "$@" "$source_cache" > "$scratch/CMakeCache.txt"
    if bash "$root/release/linux.sh" "$scratch" "$scratch/out" --sdk 2>"$scratch/error"; then
        echo "Accepted invalid release configuration ($expected)" >&2
        exit 1
    fi
    grep -Fq -- "$expected" "$scratch/error" || { cat "$scratch/error" >&2; exit 1; }
}

source_cache=$1/CMakeCache.txt
reject_config '-DCMAKE_INSTALL_LIBDIR=lib' -e 's/^CMAKE_INSTALL_LIBDIR:PATH=lib$/&64/'
reject_config '-DFULGUR_CPU_V10=ON' -e 's/^FULGUR_CPU_V10:BOOL=.*/FULGUR_CPU_V10:BOOL=OFF/'
reject_config 'invalid FULGUR_CUDA' -e '/^FULGUR_CUDA:/d'
# TRUE must enter CUDA validation even on a CPU-only test host.
cuda_config=(-e 's/^FULGUR_CUDA:BOOL=.*/FULGUR_CUDA:BOOL=TRUE/'
             -e '/^FULGUR_CUDA_V12:/d' -e '/^FULGUR_CUDA_DEVICE_API:/d')
reject_config '-DFULGUR_CUDA_V12=ON' "${cuda_config[@]}" -e '1i FULGUR_CUDA_V12:BOOL=OFF'
reject_config '-DFULGUR_CUDA_DEVICE_API=ON' "${cuda_config[@]}" \
    -e '1i FULGUR_CUDA_V12:BOOL=Yes' -e '1i FULGUR_CUDA_DEVICE_API:BOOL=0'

# Reconfiguring can update CPack metadata while leaving an old binary in place.
cp "$source_cache" "$scratch/CMakeCache.txt"
ln -s "$(realpath -- "$1/fulgur")" "$scratch/fulgur"
sed -i 's/^set(CPACK_PACKAGE_VERSION ".*")$/set(CPACK_PACKAGE_VERSION "99.0.0")/' "$scratch/CPackConfig.cmake"
if bash "$root/release/linux.sh" "$scratch" "$scratch/out" 2>"$scratch/error"; then
    echo 'Packaged a stale executable' >&2
    exit 1
fi
grep -Fq 'does not report fulgur 99.0.0' "$scratch/error" || { cat "$scratch/error" >&2; exit 1; }
[[ ! -e "$scratch/out" ]]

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
