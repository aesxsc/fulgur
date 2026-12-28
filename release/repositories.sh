#!/usr/bin/env bash
# Build a new offline snapshot. Never publish or modify the input packages.
set -euo pipefail
export LC_ALL=C TZ=UTC
umask 022
packages=$(realpath -e "${1:?usage: repositories.sh PACKAGES NEW_DIRECTORY SIGNING_FINGERPRINT}")
key=${3:?provide the full signing fingerprint}
[[ $key =~ ^[0-9A-Fa-f]{40}$ ]]
(
    cd "$packages"
    debs=(*.deb)
    rpms=(*.rpm)
    [[ ${#debs[@]} == 2 && ${#rpms[@]} == 2 ]]
    for package in "${debs[@]}" "${rpms[@]}"; do
        [[ -f $package && ! -L $package ]]
    done
    sha256sum *.deb *.rpm | cmp - SHA256SUMS
)
mkdir -- "$2"
cd "$2"
gpg --batch --armor --export "$key" > fulgur.asc
test -s fulgur.asc
mkdir -p apt/pool/main rpm/x86_64
cp "$packages"/*.deb apt/pool/main/
cp "$packages"/*.rpm rpm/x86_64/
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
