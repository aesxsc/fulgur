#!/usr/bin/env bash
# Repackage the audited beta payloads without relinking or stripping them.
set -euo pipefail
export LC_ALL=C TZ=UTC SOURCE_DATE_EPOCH=1797120000
umask 022
assets=$(realpath -e "${1:?usage: native.sh ASSETS NEW_OUTPUT}")
mkdir -- "${2:?missing output directory}"
output=$(realpath "$2")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
version=0.1.0~beta.1
revision=${REVISION:-2}
[[ ${MAINTAINER_EMAIL:?set a public packaging contact} =~ ^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+$ ]]
[[ $revision =~ ^[1-9][0-9]*$ ]]
base=Fulgur-0.1.0-beta.1-linux-x86_64
cd "$assets"
sha256sum -c - <<CHECK
d25308f3cc141f1b27678f64b3b23b35309bba4cfdea5de9704be35f6edb5c99  $base-cpu.tar.gz
468e74488b97dea5c9facb3b516684f3e1046b8de34fa90fd22ee4262e45dfbf  $base-cuda.tar.gz
a447a11114b6046a1319d0c8c2bd5aa293409c9b3e2fc51f3db2954b928f6783  $base-cpu-sdk.tar.gz
CHECK
for flavor in cpu cuda cpu-sdk; do
    tar -C "$work" -xzf "$base-$flavor.tar.gz"
done
cd "$work"
cmp "$base-cpu/bin/fulgur" "$base-cpu-sdk/bin/fulgur"
for name in fulgur fulgur-cuda libfulgur-dev; do
    root=$work/$name
    usr=$root/usr
    doc=$usr/share/doc/$name
    mkdir -p "$doc"
    license='BSD-3-Clause AND BSD-2-Clause'
    depends='libc6 (>= 2.34)'
    conflict=
    rpmname=$name
    rpmdeps='Requires: glibc >= 2.34'
    section=utils
    if [[ $name == libfulgur-dev ]]; then
        summary='Fulgur static CPU library and C headers'
        rpmname=fulgur-devel
        rpmdeps='Requires: gcc-c++'
        depends='g++'
        section=libdevel
        cp -a "$base-cpu-sdk"/{include,lib} "$usr/"
        cp "$base-cpu-sdk/share/doc/Fulgur"/{LICENSE,xxhash-BSD-2-Clause.txt,build.md} "$doc/"
    else
        if [[ $name == fulgur ]]; then
            flavor=cpu
            other=fulgur-cuda
            summary='Lossless file and directory compression'
        else
            flavor=cuda
            other=fulgur
            summary='Lossless compression with optional NVIDIA GPU encoding'
            license+=' AND Apache-2.0 AND (Apache-2.0 WITH LLVM-exception) AND LicenseRef-NVIDIA-CUDA'
        fi
        conflict="Conflicts: $other"
        cp -a "$base-$flavor"/{bin,share} "$usr/"
        cp -a "$usr/share/doc/Fulgur/." "$doc/"
        rm -r "$usr/share/doc/Fulgur"
        gzip -n -9 "$usr/share/man/man1/fulgur.1"
    fi
    cat "$doc/LICENSE" "$doc/xxhash-BSD-2-Clause.txt" > "$doc/copyright"
    if [[ -f $doc/libarchive-COPYING ]]; then
        cat "$doc/libarchive-COPYING" >> "$doc/copyright"
    fi
    find "$root" -exec touch -d "@$SOURCE_DATE_EPOCH" {} +
    mkdir "$root/DEBIAN"
    cat > "$root/DEBIAN/control" <<CONTROL
Package: $name
Version: $version-$revision
Architecture: amd64
Section: $section
Priority: optional
Maintainer: Fulgur contributors <$MAINTAINER_EMAIL>
Installed-Size: $(find "$usr" -printf '%y %s\n' | awk '{total += $1=="d" ? 1 : int(($2+1023)/1024)} END{print total}')
Depends: $depends
${conflict:+$conflict
}Description: $summary
 Fulgur reads archives from both CPU and CUDA encoders on the CPU.
 See /usr/share/doc/$name for documentation and licenses.
CONTROL
    dpkg-deb --root-owner-group -Zxz --build "$root" "$output/"
    if [[ ${DEB_ONLY:-0} == 1 ]]; then continue; fi
    if [[ $name == libfulgur-dev ]]; then
        mv "$usr/lib" "$usr/lib64"
        sed -i 's|/lib/|/lib64/|g' "$usr"/lib64/cmake/Fulgur/FulgurTargets-release.cmake
        mv "$doc" "$usr/share/doc/$rpmname"
    fi
    cat > "$work/pkg.spec" <<SPEC
%global __os_install_post %{nil}
%global _build_id_links none
Name: $rpmname
Version: $version
Release: $revision
Summary: $summary
License: $license
BuildArch: x86_64
$rpmdeps
$conflict

%description
$summary. Fulgur restores CPU and CUDA archives on the CPU.

%install
mkdir -p %{buildroot}
cp -a "$usr" %{buildroot}/

%files
/usr/share/doc/$rpmname
SPEC
    if [[ $name == libfulgur-dev ]]; then
        printf '%s\n' /usr/include/fulgur.h /usr/lib64/libfulgur.a /usr/lib64/cmake/Fulgur /usr/lib64/pkgconfig/fulgur.pc
    else
        printf '%s\n' /usr/bin/fulgur /usr/share/man/man1/fulgur.1.gz
    fi >> "$work/pkg.spec"
    rpmbuild -bb --define "_topdir $work/rpm" --define '_buildhost reproducible' \
        --define 'use_source_date_epoch_as_buildtime 1' --define 'clamp_mtime_to_source_date_epoch 1' \
        "$work/pkg.spec"
done
if [[ ${DEB_ONLY:-0} != 1 ]]; then
    cp rpm/RPMS/x86_64/*.rpm "$output/"
fi
cd "$output"
shopt -s nullglob
sha256sum *.deb *.rpm > SHA256SUMS
