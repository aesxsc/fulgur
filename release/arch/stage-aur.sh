#!/usr/bin/env bash
# Prepare recipe-only AUR directories against locally cached release assets.
set -euo pipefail
usage() {
    echo "Usage: $0 https://github.com/OWNER/fulgur ASSET_DIR NEW_OUTPUT_DIR [VERSION SOURCE_SHA256 CUDA_SHA256]" >&2
    exit 2
}
(( $# == 3 || $# == 6 )) || usage
[[ $1 =~ ^https://github\.com/[[:alnum:]-]+/fulgur$ ]] || usage
project=$1
assets=$(realpath -e "$2")
root=$(dirname "$(realpath "$0")")
output=$(realpath -m "$3")
version=0.1.0-beta.3
if (( $# == 6 )); then
    [[ $4 =~ ^[0-9]+\.[0-9]+\.[0-9]+(-beta\.[0-9]+)?$ &&
       $5 =~ ^[a-f0-9]{64}$ && $6 =~ ^[a-f0-9]{64}$ ]] || usage
    version=$4
fi
[[ ! -e $output && ! -L $output ]] || { echo "Output already exists: $output" >&2; exit 1; }
scratch=$(mktemp -d -- "$output.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
stage() (
    local name=$1 recipe=$2 archive=$3 hash=$4
    mkdir "$scratch/$name"
    cd "$scratch/$name"
    # The public URLs change the metadata, so increment pkgrel for pacman.
    awk -v url="$project" -v archive="$archive" -v version="$version" -v hash="$hash" '
        /^pkgver=/ { print "pkgver=" archver; next }
        /^pkgrel=/ { print "pkgrel=" substr($0, 8) + 1; next }
        /^pkgdesc=/ { print; print "url=\"" url "\""; next }
        /^_source_dir=/ { sub(/[0-9]+\.[0-9]+\.[0-9]+(-beta\.[0-9]+)?/, version) }
        /^source=/ { print "source=(\"$url/releases/download/v" version "/" archive "\")"; next }
        /^sha256sums=/ && hash != "" { print "sha256sums=(\047" hash "\047)"; next }
        { print }
    ' archver="${version/-/}" "$recipe" > PKGBUILD
    makepkg --printsrcinfo > .SRCINFO
    # Only use the preverified asset, never fetch an unpublished URL.
    test -s "$assets/$archive"
    sha256sum -c <<< "$(awk '/sha256sums = / {print $3}' .SRCINFO)  $assets/$archive"
)
stage fulgur "$root/PKGBUILD" "fulgur-$version.tar.gz" "${5:-}"
stage fulgur-cuda-bin "$root/fulgur-cuda-bin/PKGBUILD" "Fulgur-$version-linux-x86_64-cuda.tar.gz" "${6:-}"
mv -T -- "$scratch" "$output"
