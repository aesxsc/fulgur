#!/usr/bin/env bash
# Build an offline signed APT + DNF/RPM repository snapshot from a verified
# release package directory containing the universal .deb, .rpm, and SHA256SUMS.
# Never modifies or publishes the input packages.
set -euo pipefail
export LC_ALL=C TZ=UTC
umask 022

packages=$(realpath -e "${1:?usage: repositories.sh PACKAGES NEW_DIRECTORY SIGNING_FINGERPRINT}")
new_dir="${2:?usage: repositories.sh PACKAGES NEW_DIRECTORY SIGNING_FINGERPRINT}"
key="${3:?provide the 40-hex GPG signing fingerprint}"
[[ $key =~ ^[0-9A-Fa-f]{40}$ ]] || {
    echo "repositories.sh: signing fingerprint must be 40 hex digits" >&2
    exit 2
}

(
    cd "$packages"
    shopt -s nullglob
    debs=(*.deb)
    rpms=(*.rpm)
    [[ ${#debs[@]} == 1 && ${#rpms[@]} == 1 ]] || {
        echo "repositories.sh: expected exactly 1 .deb and 1 .rpm in $packages" >&2
        exit 1
    }
    [[ -f SHA256SUMS && ! -L SHA256SUMS ]] || {
        echo "repositories.sh: missing SHA256SUMS in $packages" >&2
        exit 1
    }
    for package in "${debs[@]}" "${rpms[@]}"; do
        [[ -f $package && ! -L $package ]] || exit 1
        actual=$(sha256sum -- "$package")
        grep -Fx -- "$actual" SHA256SUMS >/dev/null || {
            echo "repositories.sh: SHA256SUMS mismatch for $package" >&2
            exit 1
        }
    done
)

mkdir -- "$new_dir"
cd "$new_dir"
gpg --batch --armor --export "$key" > fulgur.asc
test -s fulgur.asc
mkdir -p apt/pool/main rpm/x86_64
cp -- "$packages"/*.deb apt/pool/main/
cp -- "$packages"/*.rpm rpm/x86_64/

(
    cd apt
    suite=${FULGUR_APT_SUITE:-stable}
    dist=dists/$suite
    index=$dist/main/binary-amd64
    mkdir -p "$index"
    apt-ftparchive packages pool > "$index/Packages"
    gzip -nk "$index/Packages"
    apt-ftparchive -o APT::FTPArchive::Release::Origin=Fulgur \
        -o "APT::FTPArchive::Release::Suite=$suite" \
        -o "APT::FTPArchive::Release::Codename=$suite" \
        -o APT::FTPArchive::Release::Architectures=amd64 \
        -o APT::FTPArchive::Release::Components=main release "$dist" > Release
    mv Release "$dist/"
    gpg --batch -u "$key" --clearsign -o "$dist/InRelease" "$dist/Release"
    gpg --batch -u "$key" -ab "$dist/Release"
    mv "$dist/Release.asc" "$dist/Release.gpg"
)

rpmsign --define "_gpg_name $key" --define "__gpg $(command -v gpg)" --addsign rpm/x86_64/*.rpm
createrepo_c --checksum sha256 rpm/x86_64
gpg --batch -u "$key" -ab rpm/x86_64/repodata/repomd.xml
