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
if [[ -d /previous ]]; then
    if [[ $dev == libfulgur-dev ]]; then
        "${manager[@]}" install /previous/fulgur_*.deb
    else
        "${manager[@]}" install /previous/fulgur-0*.rpm
    fi
fi
"${manager[@]}" install "${localfile[@]}"
fulgur --version
if [[ -d /previous ]]; then
    if [[ $dev == libfulgur-dev ]]; then
        [[ $(dpkg-query -W -f='${Version}' fulgur) == "$(dpkg-deb -f "${localfile[0]}" Version)" ]]
    else
        [[ $(rpm -q fulgur) == "$(rpm -qp "${localfile[0]}")" ]]
    fi
fi
mkdir photos
cp /etc/os-release photos/os
fulgur photos/os
fulgur --test photos/os.fg
fulgur -a --stream-checksum -o photos.tar.fg photos
"${manager[@]}" remove fulgur
test ! -e /usr/bin/fulgur
"${manager[@]}" install fulgur-cuda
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
    cat >demo.c <<'C'
#include <fulgur.h>
int main(void) {return !fg_compress_bound(32);}
C
    cc demo.c $(pkg-config --static --cflags --libs fulgur) -o demo
    ./demo
    cat >CMakeLists.txt <<'CMAKE'
cmake_minimum_required(VERSION 3.22)
project(Probe C)
find_package(Fulgur CONFIG REQUIRED)
add_executable(consumer demo.c)
target_link_libraries(consumer PRIVATE Fulgur::fulgur)
CMAKE
    cmake -S . -B build
    cmake --build build
    build/consumer
    "${manager[@]}" remove "$dev"
    test ! -f /usr/include/fulgur.h
fi
echo 'Native package checks passed'
