#!/usr/bin/env bash
# Prepare recipe-only AUR directories against locally cached release assets.
set -euo pipefail
if (( $# != 3 )) || [[ ! $1 =~ ^https://github\.com/[[:alnum:]-]+/fulgur$ ]]; then
    echo "Usage: $0 https://github.com/OWNER/fulgur ASSET_DIR NEW_OUTPUT_DIR" >&2
    exit 2
fi
project=$1
assets=$(realpath -e "$2")
root=$(dirname "$(realpath "$0")")
output=$(realpath -m "$3")
mkdir -- "$output"
stage() (
    local name=$1 recipe=$2 archive=$3
    local dest="$output/$name"
    mkdir "$dest"
    cd "$dest"
    # The public URLs change the metadata, so increment pkgrel for pacman.
    awk -v url="$project" -v archive="$archive" '
        /^pkgrel=/ { print "pkgrel=" substr($0, 8) + 1; next }
        /^pkgdesc=/ { print; print "url=\"" url "\""; next }
        /^source=/ { print "source=(\"$url/releases/download/v0.1.0-beta.2/" archive "\")"; next }
        { print }
    ' "$recipe" > PKGBUILD
    makepkg --printsrcinfo > .SRCINFO
    test -s "$assets/$archive"
    # Only use the preverified asset, never fetch an unpublished URL.
    sha256sum -c <<< "$(awk '/sha256sums = / {print $3}' .SRCINFO)  $assets/$archive"
)
stage fulgur "$root/PKGBUILD" fulgur-0.1.0-beta.2.tar.gz
stage fulgur-cuda-bin "$root/fulgur-cuda-bin/PKGBUILD" Fulgur-0.1.0-beta.2-linux-x86_64-cuda.tar.gz
