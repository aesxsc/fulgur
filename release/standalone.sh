#!/usr/bin/env bash
# Run in an empty directory on Alpine 3.23 x86-64 with build-base,
# linux-headers, cmake, ninja, bash and git. Inputs are local directories.
set -euo pipefail
assets=$(realpath "${1:?release asset directory required}")
inputs=$(realpath "${2:?libarchive cache directory required}")
export SOURCE_DATE_EPOCH=1797120000 CMAKE_BUILD_PARALLEL_LEVEL=12
source_file=fulgur-0.1.0-beta.1.tar.gz
cuda=Fulgur-0.1.0-beta.1-linux-x86_64-cuda
(
    cd "$assets"
    sha256sum -c <<SUMS
a898bb4eab7f835e8c41410dee6e21013e75dee59ee6da5c18d1997480cce3a3  $source_file
468e74488b97dea5c9facb3b516684f3e1046b8de34fa90fd22ee4262e45dfbf  $cuda.tar.gz
SUMS
)
[[ -z $(ls -A) ]] || { echo "Run in an empty build directory" >&2; exit 1; }
mkdir deps standalone
cp "$inputs/libarchive-3.8.11.tar.gz" deps/
tar -xzf "$assets/$source_file" --strip-components=1
cmake -DWORK_DIR="$PWD/deps" -P release/libarchive.cmake
# musl uses the ELF stack request for worker threads during extraction.
cmake -S . -B build -G Ninja -C deps/fulgur-libarchive.cmake \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS="-static -s -Wl,-z,stack-size=8388608" \
    -DBUILD_SHARED_LIBS=OFF -DFULGUR_ARCHIVE=ON -DFULGUR_CUDA=OFF \
    -DFULGUR_BWT=OFF -DBUILD_TESTING=OFF
cmake --build build
readelf -lW build/fulgur >headers
readelf -dW build/fulgur >dynamic
if grep -E 'INTERP|NEEDED' headers dynamic; then exit 1; fi
grep -E 'GNU_STACK.*0x800000 +RW ' headers
build/fulgur -a -o test.fg include
build/fulgur -x -o unpacked test.fg
diff -r include unpacked/include
tar -xzf "$assets/$cuda.tar.gz"
cp build/fulgur standalone/fulgur-linux-x86_64-static
cp "$cuda/bin/fulgur" standalone/fulgur-linux-x86_64-cuda
musl=$(dirname "$(realpath "$0")")/../licenses/musl-COPYRIGHT.txt
(
    cd "$cuda/share/doc/Fulgur"
    for file in LICENSE xxhash-BSD-2-Clause.txt libarchive-COPYING Apache-2.0.txt \
        libsais-Apache-2.0-LLVM.txt libcubwt/LICENSE libcubwt/AUTHORS NVIDIA-CUDA-LICENSE "$musl"; do
        printf '\n===== %s =====\n\n' "${file##*/}"
        cat "$file"
    done
) >standalone/Fulgur-0.1.0-beta.1-linux-NOTICES.txt
cd standalone
for file in fulgur-* *.txt; do sha256sum "$file" >"$file.sha256"; done
