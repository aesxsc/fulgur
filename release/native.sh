#!/usr/bin/env bash
# Repackage the audited universal Linux x86-64 runtime tarball into .deb and .rpm packages.
set -euo pipefail
export LC_ALL=C TZ=UTC SOURCE_DATE_EPOCH=1797120000
umask 022
usage() {
    echo "Usage: $0 ASSETS NEW_OUTPUT VERSION RUNTIME_SHA256" >&2
    exit 2
}
(( $# == 4 )) || usage
[[ $3 =~ ^[0-9]+\.[0-9]+\.[0-9]+(-(dev|alpha|beta|rc)\.[0-9]+)?$ ]] || usage
[[ $4 =~ ^[0-9a-f]{64}$ ]] || usage
release=$3 runtime=$4
version=${release/-/\~}
revision=${REVISION:-1}
[[ ${MAINTAINER_EMAIL:?set a public packaging contact} =~ ^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+$ ]]
[[ $revision =~ ^[1-9][0-9]*$ ]]
assets=$(realpath -e "$1")
output=$(realpath -m "$2")
base=Fulgur-$release-linux-x86_64
cd "$assets"
sha256sum -c - <<CHECK
$runtime  $base.tar.gz
CHECK
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar -C "$work" -xzf "$base.tar.gz"
cd "$work"
if ! actual=$("$base/bin/fulgur" --version) || [[ $actual != "fulgur $release" ]]; then
    printf 'The runtime executable must report fulgur %s (got %s)\n' \
        "$release" "${actual:-no version}" >&2
    exit 1
fi

mkdir -- "$output"
name=fulgur
root=$work/$name
usr=$root/usr
doc=$usr/share/doc/$name
mkdir -p "$doc"
summary='Lossless file and directory compression with optional NVIDIA GPU acceleration'
license='BSD-3-Clause AND BSD-2-Clause AND Apache-2.0 AND (Apache-2.0 WITH LLVM-exception) AND LicenseRef-NVIDIA-CUDA'

cp -a "$base"/{bin,share} "$usr/"
cp -a "$usr/share/doc/Fulgur/." "$doc/"
rm -r "$usr/share/doc/Fulgur"
gzip -n -9 "$usr/share/man/man1/fulgur.1"
{
    cat "$doc/LICENSE"
    for notice in xxhash-BSD-2-Clause.txt libarchive-COPYING Apache-2.0.txt \
        libsais-Apache-2.0-LLVM.txt libcubwt/LICENSE libcubwt/AUTHORS NVIDIA-CUDA-LICENSE; do
        if [[ -f "$doc/$notice" ]]; then
            printf '\n===== %s =====\n\n' "$notice"
            cat "$doc/$notice"
        fi
    done
} > "$doc/copyright"

find "$root" -exec touch -d "@$SOURCE_DATE_EPOCH" {} +
mkdir "$root/DEBIAN"
cat > "$root/DEBIAN/control" <<CONTROL
Package: $name
Version: $version-$revision
Architecture: amd64
Section: utils
Priority: optional
Maintainer: Fulgur contributors <$MAINTAINER_EMAIL>
Installed-Size: $(find "$usr" -printf '%y %s\n' | awk '{total += $1=="d" ? 1 : int(($2+1023)/1024)} END{print total}')
Depends: libc6 (>= 2.34)
Description: $summary
 Fulgur accelerates compression on NVIDIA GPUs when available and runs
 seamlessly on plain CPUs with zero driver dependencies.
 See /usr/share/doc/$name for documentation and third-party licenses.
CONTROL
dpkg-deb --root-owner-group -Zxz --build "$root" "$output/"

if [[ ${DEB_ONLY:-0} != 1 ]]; then
    rpmlic=$usr/share/licenses/$name
    mkdir -p "$rpmlic/libcubwt"
    mv "$doc"/{LICENSE,xxhash-BSD-2-Clause.txt,libarchive-COPYING,Apache-2.0.txt,libsais-Apache-2.0-LLVM.txt,NVIDIA-CUDA-LICENSE} "$rpmlic/"
    mv "$doc/libcubwt"/{LICENSE,AUTHORS} "$rpmlic/libcubwt/"
    rmdir "$doc/libcubwt" 2>/dev/null || true
    cat > "$work/pkg.spec" <<SPEC
%global __os_install_post %{nil}
%global _build_id_links none
Name: $name
Version: $version
Release: $revision
Summary: $summary
License: $license
BuildArch: x86_64
Requires: glibc >= 2.34

%description
$summary. Fulgur restores CPU and CUDA archives on any CPU.

%install
mkdir -p %{buildroot}
cp -a "$usr" %{buildroot}/

%files
%doc /usr/share/doc/$name
%license /usr/share/licenses/$name
/usr/bin/fulgur
/usr/share/man/man1/fulgur.1.gz
/usr/share/bash-completion/completions/fulgur
/usr/share/zsh/site-functions/_fulgur
/usr/share/fish/vendor_completions.d/fulgur.fish
SPEC
    rpmbuild -bb --define "_topdir $work/rpm" --define '_buildhost reproducible' \
        --define 'use_source_date_epoch_as_buildtime 1' --define 'clamp_mtime_to_source_date_epoch 1' \
        "$work/pkg.spec"
    cp rpm/RPMS/x86_64/*.rpm "$output/"
fi

cd "$output"
shopt -s nullglob
sha256sum *.deb *.rpm > SHA256SUMS
