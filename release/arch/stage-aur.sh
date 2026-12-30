#!/usr/bin/env bash
# Stage the recommended AUR package directory (fulgur-bin) from a verified
# release upload directory containing SHA256SUMS.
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
archver=$(printf '%s' "$version" | sed -E 's/-(alpha|beta|rc)\.([0-9]+)$/\1\2/')

[[ -f "$assets/SHA256SUMS" ]] || { echo "Missing SHA256SUMS in $assets" >&2; exit 1; }
[[ ! -e $output && ! -L $output ]] || { echo "Output already exists: $output" >&2; exit 1; }

runtime_file="Fulgur-${version}-linux-x86_64.tar.gz"
runtime_sha=$(awk -v f="$runtime_file" '$2 == f { print $1 }' "$assets/SHA256SUMS")
[[ $runtime_sha =~ ^[a-f0-9]{64}$ ]] || { echo "Missing SHA-256 for $runtime_file in SHA256SUMS" >&2; exit 1; }
test -s "$assets/$runtime_file"
printf '%s  %s\n' "$runtime_sha" "$assets/$runtime_file" | sha256sum -c - >/dev/null

scratch=$(mktemp -d -- "$output.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

mkdir "$scratch/fulgur-bin"
(
    cd "$scratch/fulgur-bin"
    awk -v url="$project" -v ver="$version" -v archver="$archver" -v hash="$runtime_sha" '
        /^pkgver=/ { print "pkgver=" archver; next }
        /^_ver=/ { print "_ver=" ver; next }
        /^url=/ { print "url=\047" url "\047"; next }
        /^sha256sums=/ { print "sha256sums=(\047" hash "\047)"; next }
        { print }
    ' "$root/fulgur-bin/PKGBUILD" > PKGBUILD
    makepkg --printsrcinfo > .SRCINFO
    grep -Fq "sha256sums = $runtime_sha" .SRCINFO
)

mv -T -- "$scratch" "$output"
echo "Staged AUR package (fulgur-bin) into $output"
