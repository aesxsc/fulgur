#!/usr/bin/env bash
# Repackage audited universal runtime and CPU SDK payloads without relinking or stripping them.
set -euo pipefail
export LC_ALL=C TZ=UTC SOURCE_DATE_EPOCH=1797120000
umask 022
usage() {
    echo "Usage: $0 ASSETS NEW_OUTPUT VERSION RUNTIME_SHA256 CPU_SDK_SHA256" >&2
    exit 2
}
(( $# == 5 )) || usage
[[ $3 =~ ^[0-9]+\.[0-9]+\.[0-9]+(-(dev|alpha|beta|rc)\.[0-9]+)?$ ]] || usage
for digest in "$4" "$5"; do
    [[ $digest =~ ^[0-9a-f]{64}$ ]] || usage
done
release=$3 runtime=$4 sdk=$5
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
$sdk  $base-cpu-sdk.tar.gz
CHECK
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar -C "$work" -xzf "$base.tar.gz"
tar -C "$work" -xzf "$base-cpu-sdk.tar.gz"
cd "$work"
if ! actual=$("$base/bin/fulgur" --version) || [[ $actual != "fulgur $release" ]]; then
    printf 'The runtime executable must report fulgur %s (got %s)\n' \
        "$release" "${actual:-no version}" >&2
    exit 1
fi
grep -Fxq "Version: $release" "$base-cpu-sdk/lib/pkgconfig/fulgur.pc" || {
    echo "CPU SDK version does not match $release" >&2
    exit 1
}
mkdir -- "$output"
for name in fulgur libfulgur-dev; do
    root=$work/$name
    usr=$root/usr
    doc=$usr/share/doc/$name
    mkdir -p "$doc"
    license='BSD-3-Clause AND BSD-2-Clause'
    depends='libc6 (>= 2.34)'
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
        if [[ -d $base-cpu-sdk/share/doc/Fulgur/examples ]]; then
            cp -a "$base-cpu-sdk/share/doc/Fulgur/examples" "$doc/"
        fi
        {
            cat "$doc/LICENSE"
            printf '\n===== xxhash-BSD-2-Clause.txt =====\n\n'
            cat "$doc/xxhash-BSD-2-Clause.txt"
        } > "$doc/copyright"
    else
        summary='Lossless file and directory compression with optional NVIDIA GPU acceleration'
        license+=' AND Apache-2.0 AND (Apache-2.0 WITH LLVM-exception) AND LicenseRef-NVIDIA-CUDA'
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
Description: $summary
 Fulgur accelerates compression on NVIDIA GPUs when available and runs
 seamlessly on plain CPUs with zero driver dependencies.
 See /usr/share/doc/$name for documentation and third-party licenses.
CONTROL
    dpkg-deb --root-owner-group -Zxz --build "$root" "$output/"
    if [[ ${DEB_ONLY:-0} == 1 ]]; then continue; fi
    if [[ $name == libfulgur-dev ]]; then
        mv "$usr/lib" "$usr/lib64"
        sed -i 's|/lib/|/lib64/|g' "$usr"/lib64/cmake/Fulgur/FulgurTargets-release.cmake
        mv "$doc" "$usr/share/doc/$rpmname"
        rpmlic=$usr/share/licenses/$rpmname
        mkdir -p "$rpmlic"
        mv "$usr/share/doc/$rpmname"/{LICENSE,xxhash-BSD-2-Clause.txt} "$rpmlic/"
    else
        rpmlic=$usr/share/licenses/$rpmname
        mkdir -p "$rpmlic/libcubwt"
        mv "$usr/share/doc/$rpmname"/{LICENSE,xxhash-BSD-2-Clause.txt,libarchive-COPYING,Apache-2.0.txt,libsais-Apache-2.0-LLVM.txt,NVIDIA-CUDA-LICENSE} "$rpmlic/"
        mv "$usr/share/doc/$rpmname/libcubwt"/{LICENSE,AUTHORS} "$rpmlic/libcubwt/"
        rmdir "$usr/share/doc/$rpmname/libcubwt" 2>/dev/null || true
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

%description
$summary. Fulgur restores CPU and CUDA archives on any CPU.

%install
mkdir -p %{buildroot}
cp -a "$usr" %{buildroot}/

%files
%doc /usr/share/doc/$rpmname
%license /usr/share/licenses/$rpmname
SPEC
    if [[ $name == libfulgur-dev ]]; then
        printf '%s\n' \
            /usr/include/fulgur.h /usr/lib64/libfulgur.a /usr/lib64/cmake/Fulgur /usr/lib64/pkgconfig/fulgur.pc
    else
        printf '%s\n' \
            /usr/bin/fulgur /usr/share/man/man1/fulgur.1.gz \
            /usr/share/bash-completion/completions/fulgur \
            /usr/share/zsh/site-functions/_fulgur \
            /usr/share/fish/vendor_completions.d/fulgur.fish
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
