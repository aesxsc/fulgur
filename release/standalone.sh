#!/usr/bin/env bash
# Run in an empty directory on Ubuntu 22.04 x86-64 with GCC 11,
# libc6-dev, cmake >=3.26, ninja, bash and git. Inputs are local directories.
set -euo pipefail
usage() {
    echo "Usage: $0 ASSETS INPUTS VERSION SOURCE_SHA256 RUNTIME_SHA256" >&2
    exit 2
}
(( $# == 5 )) || usage
assets=$(realpath "${1:?release asset directory required}")
inputs=$(realpath "${2:?libarchive cache directory required}")
version=$3
source_sha=$4
runtime_sha=$5
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-(dev|alpha|beta|rc)\.[0-9]+)?$ ]] || usage
[[ $source_sha =~ ^[0-9a-f]{64}$ && $runtime_sha =~ ^[0-9a-f]{64}$ ]] || usage
export SOURCE_DATE_EPOCH=1797120000 CMAKE_BUILD_PARALLEL_LEVEL=12
source_file=fulgur-$version.tar.gz
runtime_pkg=Fulgur-$version-linux-x86_64
(
    cd "$assets"
    sha256sum -c <<SUMS
$source_sha  $source_file
$runtime_sha  $runtime_pkg.tar.gz
SUMS
)
[[ -z $(ls -A) ]] || { echo "Run in an empty build directory" >&2; exit 1; }
[[ $(dpkg-query -W -f='${Version}' libc6-dev) == 2.35-0ubuntu3.* ]]
test "$(g++ -dumpfullversion)" = 11.4.0
mkdir deps standalone relink
(
    cd "$inputs"
    sha256sum -c <<SUMS
9f2cc9eaafec40954c7120e593376d6c964f531d596005529409dbaffdba16a6  glibc_2.41-12+deb13u5.debian.tar.xz
eba607a62d96947f8b7dbef8606d2e0c87f115393105bcf0f5bc1cee882a1e63  glibc_2.41-12+deb13u5.dsc
f24aa441021121a79266f0d75242706cab8843a47901fefe74527491807f1998  glibc_2.41.orig.tar.xz
858f4d477cc39324f3c6582cdebcf38928fb385bb17b40518c77a7dccd296428  libc6-dev_2.41-12+deb13u5_amd64.deb
SUMS
)
cp "$inputs"/glibc_2.41{.orig.tar.xz,-12+deb13u5.debian.tar.xz,-12+deb13u5.dsc} relink/
cp "$inputs/libc6-dev_2.41-12+deb13u5_amd64.deb" relink/
# Keep the compiler and headers identical to the CPU package. Select the
# pinned startup objects and static libraries only at link time.
dpkg-deb -x relink/libc6-dev_*.deb runtime
lib=$PWD/runtime/usr/lib/x86_64-linux-gnu
sed -i 's|/usr/lib/x86_64-linux-gnu/||g' "$lib/libm.a"
cp "$0" relink/standalone.sh
cp "$inputs/libarchive-3.8.11.tar.gz" deps/
tar -xzf "$assets/$source_file" --strip-components=1
cmake -DWORK_DIR="$PWD/deps" -P release/libarchive.cmake
# The standalone has no host locale database on systems such as Alpine.
# Both sides of the pinned archive adapter use UTF-8 paths directly.
archive=deps/libarchive-3.8.11/libarchive/archive_string.c
grep -q 'return nl_langinfo(CODESET);' "$archive"
sed -i 's/return nl_langinfo(CODESET);/return "UTF-8";/' "$archive"
cmake --build deps/build --target archive_static
cmake -S . -B build -G Ninja -C deps/fulgur-libarchive.cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-DFG_STATIC_UTF8_LOCALE" \
    -DCMAKE_EXE_LINKER_FLAGS="-B$lib/ -L$lib -static -s" \
    -DBUILD_SHARED_LIBS=OFF -DFULGUR_ARCHIVE=ON -DFULGUR_CUDA=OFF \
    -DFULGUR_BWT=OFF -DBUILD_TESTING=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=OFF
cmake --build build
readelf -lW build/fulgur >headers
readelf -dW build/fulgur >dynamic
if grep -E 'INTERP|NEEDED' headers dynamic; then exit 1; fi
grep -E 'GNU_STACK.* RW ' headers
mkdir include/örnek
cp LICENSE include/örnek/東京
build/fulgur -a -o test.fg include
build/fulgur -x -o unpacked test.fg
diff -r include unpacked/include
tar -xzf "$assets/$runtime_pkg.tar.gz"
cp build/fulgur standalone/fulgur-linux-x86_64-static
cp "$runtime_pkg/bin/fulgur" standalone/fulgur-linux-x86_64
cp build/CMakeFiles/fulgur.dir/cli/*.o build/libfulgur.a deps/build/libarchive/libarchive.a relink/
cat >relink/README <<END
Fulgur $version Linux x86-64 standalone CPU executable
Linked with GNU libc 2.41 (Debian 2.41-12+deb13u5), LGPL-2.1 or later.
Use dpkg-source -x glibc_2.41-12+deb13u5.dsc to unpack the library source
and Debian changes. See debian/rules for its build and installation steps.
To relink, use GCC 11.4.0 on Ubuntu 22.04 with these libraries or substitute
your own compatible libc development package. Run in this directory:
dpkg-deb -x libc6-dev_*.deb runtime
lib=\$PWD/runtime/usr/lib/x86_64-linux-gnu
sed -i 's|/usr/lib/x86_64-linux-gnu/||g' "\$lib/libm.a"
g++ -B"\$lib/" -L"\$lib" -O3 -DNDEBUG -static -s main.cpp.o platform_io.cpp.o benchmark.cpp.o gpu_worker.cpp.o gpu_worker_transport.cpp.o gpu_worker_win.cpp.o tar_archive.cpp.o libfulgur.a libarchive.a -lm -o fulgur
With the original Ubuntu 22.04 toolchain this reproduces the release ELF.
See standalone.sh for the build from source and NOTICES for licenses.
END
(
    cd relink
    g++ -B"$lib/" -L"$lib" -O3 -DNDEBUG -static -s main.cpp.o platform_io.cpp.o benchmark.cpp.o gpu_worker.cpp.o gpu_worker_transport.cpp.o gpu_worker_win.cpp.o tar_archive.cpp.o libfulgur.a libarchive.a -lm -o check
    cmp check ../build/fulgur
    rm check
)
cp runtime/usr/share/doc/libc6-dev/copyright relink/glibc-copyright
cp /usr/share/doc/gcc-11/copyright relink/gcc-copyright
cp /usr/share/common-licenses/{LGPL-2.1,GPL-3} relink/
root=$PWD
(
    echo 'The static CPU executable includes GNU libc 2.41 under LGPL-2.1 or later.'
    echo "See Fulgur-$version-linux-relink.tar.gz for glibc source and relinkable objects."
    cd "$runtime_pkg/share/doc/Fulgur"
    for file in LICENSE xxhash-BSD-2-Clause.txt libarchive-COPYING Apache-2.0.txt \
        libsais-Apache-2.0-LLVM.txt libcubwt/LICENSE libcubwt/AUTHORS NVIDIA-CUDA-LICENSE "$root"/relink/{glibc-copyright,LGPL-2.1,gcc-copyright,GPL-3}; do
        printf '\n===== %s =====\n\n' "${file##*/}"
        cat "$file"
    done
) >"standalone/Fulgur-$version-linux-NOTICES.txt"
cp standalone/*-NOTICES.txt relink/NOTICES
tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
    --mode='a=r,u+w,a+X' -cf - relink | gzip -n >"standalone/Fulgur-$version-linux-relink.tar.gz"
cd standalone
sha256sum $(ls -1 fulgur-* *.txt *.tar.gz | LC_ALL=C sort) >SHA256SUMS
