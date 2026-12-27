#!/usr/bin/env bash
# Stage all three AUR package directories (fulgur, fulgur-bin, fulgur-cuda)
# from a verified release upload directory containing SHA256SUMS.
set -euo pipefail

usage() {
    echo "Usage: $0 https://github.com/OWNER/fulgur UPLOAD_DIR NEW_OUTPUT_DIR VERSION" >&2
    exit 2
}

(( $# == 4 )) || usage
[[ $1 =~ ^https://github\.com/[[:alnum:]-]+/fulgur$ ]] || usage
project=$1
assets=$(realpath -e "$2")
root=$(dirname "$(realpath "$0")")
output=$(realpath -m "$3")
version=$4
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-(alpha|beta|rc)\.[0-9]+)?$ ]] || usage
# Pacman sorts 0.1.0rc4 < 0.1.0 cleanly (strip hyphen and dot in prerelease suffix).
archver=$(printf '%s' "$version" | sed -E 's/-(alpha|beta|rc)\.([0-9]+)$/\1\2/')

[[ -f "$assets/SHA256SUMS" ]] || { echo "Missing SHA256SUMS in $assets" >&2; exit 1; }
[[ ! -e $output && ! -L $output ]] || { echo "Output already exists: $output" >&2; exit 1; }

digest_for() {
    local file=$1
    local h
    h=$(awk -v f="$file" '$2 == f { print $1 }' "$assets/SHA256SUMS")
    [[ $h =~ ^[a-f0-9]{64}$ ]] || { echo "Missing SHA-256 for $file in SHA256SUMS" >&2; exit 1; }
    test -s "$assets/$file"
    printf '%s  %s\n' "$h" "$assets/$file" | sha256sum -c - >/dev/null
    printf '%s\n' "$h"
}

src_file="fulgur-${version}.tar.gz"
runtime_file="Fulgur-${version}-linux-x86_64.tar.gz"

src_sha=$(digest_for "$src_file")
runtime_sha=$(digest_for "$runtime_file")

scratch=$(mktemp -d -- "$output.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

stage_one() (
    local name=$1 recipe=$2 hash=$3
    mkdir "$scratch/$name"
    cd "$scratch/$name"
    awk -v url="$project" -v ver="$version" -v archver="$archver" -v hash="$hash" '
        /^pkgver=/ { print "pkgver=" archver; next }
        /^_ver=/ { print "_ver=" ver; next }
        /^url=/ { print "url=\047" url "\047"; next }
        { sub(/\047SKIP\047/, "\047" hash "\047"); print }
    ' "$recipe" > PKGBUILD
    makepkg --printsrcinfo > .SRCINFO
    grep -Fq "sha256sums = $hash" .SRCINFO
)

stage_one fulgur "$root/PKGBUILD" "$src_sha"
stage_one fulgur-bin "$root/fulgur-bin/PKGBUILD" "$runtime_sha"
stage_one fulgur-cuda "$root/fulgur-cuda/PKGBUILD" "$src_sha"

mv -T -- "$scratch" "$output"
echo "Staged 3 AUR packages (fulgur, fulgur-bin, fulgur-cuda) into $output"
