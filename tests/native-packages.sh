#!/usr/bin/env bash
# Run only inside disposable containers with local, signed test repositories.
set -euo pipefail
[[ -e /run/.containerenv || -e /.dockerenv ]]
cd "$(mktemp -d)"
if command -v apt-get >/dev/null; then
    echo 'deb [arch=amd64 signed-by=/repo/fulgur.asc] file:/repo/apt beta main' >/tmp/fulgur.list
    manager=(apt-get -y -o Dir::Etc::sourcelist=/tmp/fulgur.list -o Dir::Etc::sourceparts=-)
    "${manager[@]}" update
    dev=libfulgur-dev
    localfile=(/packages/fulgur_*.deb)
else
    root=/repo
    cat >/etc/yum.repos.d/fulgur.repo <<REPO
[fulgur]
name=Fulgur
baseurl=file://$root/rpm/x86_64
gpgkey=file://$root/fulgur.asc
enabled=1
gpgcheck=1
repo_gpgcheck=1
REPO
    manager=(dnf -y --disablerepo='*' --enablerepo=fulgur)
    dev=fulgur-devel
    localfile=(/packages/fulgur-0*.rpm)
fi
installed_cpu_version() {
    if [[ $dev == libfulgur-dev ]]; then
        dpkg-query -W -f='${Version}' fulgur
    else
        rpm -q fulgur
    fi
}

cpu_package_version() {
    if [[ $dev == libfulgur-dev ]]; then
        dpkg-deb -f "$1" Version
    else
        rpm -qp "$1"
    fi
}

if [[ -d /previous ]]; then
    if [[ $dev == libfulgur-dev ]]; then
        previous=(/previous/fulgur_*.deb)
    else
        previous=(/previous/fulgur-0*.rpm)
    fi
    [[ ${#previous[@]} == 1 ]]
    "${manager[@]}" install "${previous[0]}"
    old_version=$(installed_cpu_version)
    [[ $old_version == "$(cpu_package_version "${previous[0]}")" ]]
    fulgur --version
    "${manager[@]}" upgrade fulgur
else
    "${manager[@]}" install fulgur
fi
cli_version=$(fulgur --version)
echo "$cli_version"
[[ $cli_version == "fulgur "* ]]
new_version=$(installed_cpu_version)
[[ $new_version == "$(cpu_package_version "${localfile[0]}")" ]]
if [[ -d /previous ]]; then
    [[ $old_version != "$new_version" ]]
fi
mkdir photos
cp /etc/os-release photos/os
fulgur photos/os
fulgur --test photos/os.fg
fulgur -a --stream-checksum -o photos.tar.fg photos
"${manager[@]}" remove fulgur
test ! -e /usr/bin/fulgur
"${manager[@]}" install fulgur-cuda
[[ $(fulgur --version) == "$cli_version" ]]
fulgur -x -o unpacked photos.tar.fg
sha256sum photos/os photos/os.fg > expected
(cd unpacked && sha256sum -c ../expected)
fulgur --backend cpu -o copy.fg photos/os
"${manager[@]}" remove fulgur-cuda
"${manager[@]}" install fulgur
fulgur -d -o restored copy.fg
sha256sum photos/os | sed 's|photos/os$|restored|' | sha256sum -c -
"${manager[@]}" remove fulgur
if [[ ${1:-} == sdk ]]; then
    "${manager[@]}" install "$dev"
    [[ $(pkg-config --modversion fulgur) == "${cli_version#fulgur }" ]]
    cat >demo.c <<'C'
#include <fulgur.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char input[] = "Fulgur SDK install check";
    char restored[sizeof input];
    size_t written = 0, size = 0;
    size_t capacity = fg_compress_bound(sizeof input);
    void *archive = malloc(capacity);
    fg_encoder *encoder = NULL;
    fg_status status = fg_encoder_create_with_backend(&encoder, FG_FAST, FG_BACKEND_CPU, -1);
    if (status == FG_OK && archive)
        status = fg_compress(encoder, input, sizeof input, archive, capacity, &written);
    if (status == FG_OK && archive)
        status = fg_decompress(archive, written, restored, sizeof restored, &size);
    if (encoder)
        fg_encoder_destroy(encoder);
    free(archive);
    return status != FG_OK || size != sizeof input || memcmp(input, restored, sizeof input);
}
C
    cc demo.c $(pkg-config --cflags --libs fulgur) -o demo
    ./demo
    cat >CMakeLists.txt <<'CMAKE'
cmake_minimum_required(VERSION 3.22)
project(Probe C)
find_package(Fulgur CONFIG REQUIRED)
if(NOT Fulgur_VERSION STREQUAL EXPECT_NUMERIC)
    message(FATAL_ERROR "SDK version differs from installed CLI")
endif()
# The beta.2 SDK only provided a numeric CMake version.
if(NOT EXPECT_RELEASE STREQUAL "0.1.0-beta.2" AND NOT Fulgur_VERSION_STRING STREQUAL EXPECT_RELEASE)
    message(FATAL_ERROR "SDK prerelease identifier differs from installed CLI")
endif()
add_executable(consumer demo.c)
target_link_libraries(consumer PRIVATE Fulgur::fulgur)
CMAKE
    release=${cli_version#fulgur }
    cmake -S . -B build "-DEXPECT_RELEASE=$release" "-DEXPECT_NUMERIC=${release%%-*}"
    cmake --build build
    build/consumer
    "${manager[@]}" remove "$dev"
    test ! -f /usr/include/fulgur.h
fi
echo 'Native package checks passed'
