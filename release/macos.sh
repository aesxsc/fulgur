#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

if (( $# < 2 || $# > 3 )) || { (( $# == 3 )) && [[ $3 != --sdk ]]; }; then
    printf 'Usage: %s BUILD_DIR OUTPUT_DIR [--sdk]\n' "$0" >&2
    exit 2
fi

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

build_dir=$(cd -- "$1" && pwd)
cache=$build_dir/CMakeCache.txt
config=$build_dir/CPackConfig.cmake
[[ -f $cache && -f $config ]] || fail 'Configure the Fulgur build before packaging.'
[[ -x $build_dir/fulgur ]] || fail 'Build fulgur before packaging.'

arch=$(uname -m)
case "$arch" in
    arm64|x86_64) ;;
    *) fail "Unsupported macOS architecture: $arch" ;;
esac

if ! lipo -info "$build_dir/fulgur" | grep -q "$arch"; then
    fail "Built binary does not match host architecture $arch."
fi

# Verify no non-system dynamic libraries (e.g. Homebrew Cellar dylibs) leaked in.
while IFS= read -r line; do
    dep=$(printf '%s' "$line" | awk '{print $1}')
    case "$dep" in
        /usr/lib/*|/System/Library/*) ;;
        *) fail "Unexpected macOS dynamic dependency: $dep (link libarchive statically)" ;;
    esac
done < <(otool -L "$build_dir/fulgur" | tail -n +2)

version=$(sed -n 's/^set(CPACK_PACKAGE_VERSION "\([^"]*\)")$/\1/p' "$config")
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?$ ]] ||
    fail 'Missing or invalid package version in CPack configuration.'
[[ $("$build_dir/fulgur" --version) == "fulgur $version" ]] ||
    fail "Built executable does not report fulgur $version."

mkdir -p -- "$2"
output_dir=$(cd -- "$2" && pwd)
name="Fulgur-$version-macos-$arch-cpu"
components=(--component Runtime)
if [[ ${3:-} == --sdk ]]; then
    name+=-sdk
    components=()
fi

staging=$(mktemp -d "${output_dir}/.fulgur.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
umask 022
cmake --install "$build_dir" --prefix "$staging/$name" --strip "${components[@]}"

if [[ ! -s "$staging/$name/share/doc/Fulgur/libarchive-COPYING" ]]; then
    fail 'Missing libarchive-COPYING notice in staged macOS package.'
fi

# Deterministic tarball on BSD/macOS tar (COPYFILE_DISABLE avoids AppleDouble ._ files).
COPYFILE_DISABLE=1 tar -C "$staging" -cf - "$name" | gzip -n > "$staging/$name.tar.gz"
mv -- "$staging/$name.tar.gz" "$output_dir/"
(
    cd "$output_dir"
    entry=$(shasum -a 256 "$name.tar.gz")
    if [[ -f SHA256SUMS ]]; then
        grep -Fv "  $name.tar.gz" SHA256SUMS > "$staging/SHA256SUMS" || true
    else
        : > "$staging/SHA256SUMS"
    fi
    printf '%s\n' "$entry" >> "$staging/SHA256SUMS"
    LC_ALL=C sort -k2,2 "$staging/SHA256SUMS" > "$staging/SHA256SUMS.sorted"
    mv -- "$staging/SHA256SUMS.sorted" SHA256SUMS
)
printf 'Packaged %s/%s.tar.gz\n' "$output_dir" "$name"
