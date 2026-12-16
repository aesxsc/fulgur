#!/bin/sh
set -eu

usage() {
    printf 'Usage: %s [--uninstall] [PREFIX]\nManage the Fulgur package under PREFIX (default: ~/.local).\n' "$0"
}

package_kind=runtime
remove=false
case ${1-} in
    -h|--help) usage; exit 0 ;;
    --uninstall) remove=true; shift ;;
esac
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ -z "$1" ]; }; then
    usage >&2
    exit 2
fi

prefix=${1:-${HOME:?Set HOME or supply an installation prefix}/.local}
package=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
doc=share/doc/Fulgur
manifest=$prefix/$doc/.install-sha256
pending=$manifest.pending
runtime_files="bin/fulgur share/man/man1/fulgur.1
share/bash-completion/completions/fulgur share/zsh/site-functions/_fulgur
share/fish/vendor_completions.d/fulgur.fish
$doc/CHANGELOG.md $doc/build.md $doc/install.md
$doc/format.md $doc/usage.md $doc/benchmark.md $doc/LICENSE $doc/third-party.md $doc/xxhash-BSD-2-Clause.txt"
optional_files="$doc/libarchive-COPYING $doc/NVIDIA-CUDA-LICENSE $doc/Apache-2.0.txt
$doc/libsais-Apache-2.0-LLVM.txt $doc/libcubwt/AUTHORS $doc/libcubwt/LICENSE"
sdk_common="include/fulgur.h lib/libfulgur.a lib/cmake/Fulgur/FulgurConfig.cmake
lib/cmake/Fulgur/FulgurConfigVersion.cmake lib/cmake/Fulgur/FulgurTargets.cmake
lib/cmake/Fulgur/FulgurTargets-release.cmake
$doc/examples/stream/CMakeLists.txt $doc/examples/stream/stream.c"
cpu_sdk=lib/pkgconfig/fulgur.pc
cuda_sdk="include/fulgur_cuda.h lib/pkgconfig/fulgur-cuda.pc $doc/examples/cuda/CMakeLists.txt $doc/examples/cuda/roundtrip.c"

case $package_kind in
    cpu-sdk) sdk_files="$sdk_common $cpu_sdk"; other_sdk_files=$cuda_sdk ;;
    cuda-sdk) sdk_files="$sdk_common $cuda_sdk"; other_sdk_files=$cpu_sdk ;;
    runtime) sdk_files=; other_sdk_files= ;;
esac

for directory in "$doc" "$doc/libcubwt" \
    share/bash-completion share/bash-completion/completions \
    share/zsh share/zsh/site-functions \
    share/fish share/fish/vendor_completions.d; do
    if [ -L "$prefix/$directory" ]; then
        printf 'Expected a directory at %s\n' "$prefix/$directory" >&2
        exit 1
    fi
done

if ! "$remove"; then mkdir -p -- "$prefix"; fi
if [ ! -d "$prefix" ]; then
    printf 'No Fulgur tarball installation registered under %s\n' "$prefix" >&2
    exit 1
fi
# Lock the directory itself so there is no lock file to remove or replace.
exec 9< "$prefix"
if ! flock -x 9; then
    printf 'Cannot lock installation prefix %s. Use a local filesystem prefix.\n' "$prefix" >&2
    exit 1
fi
for file in "$manifest" "$pending"; do
    if [ -L "$file" ] || { [ -e "$file" ] && [ ! -f "$file" ]; }; then
        printf 'Expected a regular file at %s\n' "$file" >&2
        exit 1
    fi
done
registered_sdk=false
for file in "$manifest" "$pending"; do
    if [ -f "$file" ] && grep -Eq '^[0-9a-f]{64}  include/fulgur[.]h$' "$file"; then
        registered_sdk=true
    fi
done

# Only known paths with matching bytes are managed. An interrupted install
# can leave files from either manifest at their final paths.
owned() {
    [ -f "$prefix/$1" ] && [ ! -L "$prefix/$1" ] || return 1
    checksum_line=$(cd -- "$prefix" && sha256sum -- "$1") || return 1
    for ownership in "$manifest" "$pending"; do
        if [ -f "$ownership" ] && grep -Fqx -- "$checksum_line" "$ownership"; then
            return 0
        fi
    done
    return 1
}

if [ -n "$sdk_files" ] || "$registered_sdk"; then
    for directory in include lib lib/cmake lib/cmake/Fulgur lib/pkgconfig \
        "$doc/examples" "$doc/examples/stream" "$doc/examples/cuda"; do
        if [ -L "$prefix/$directory" ]; then
            printf 'Expected a directory at %s\n' "$prefix/$directory" >&2
            exit 1
        fi
    done
fi

if "$remove"; then
    if [ ! -f "$manifest" ] && [ ! -f "$pending" ]; then
        printf 'No Fulgur tarball installation registered under %s\n' "$prefix" >&2
        exit 1
    fi
    files="$runtime_files $optional_files"
    if "$registered_sdk"; then files="$files $sdk_common $cpu_sdk $cuda_sdk"; fi
    for file in $files; do
        if [ -f "$prefix/$file" ] || [ -L "$prefix/$file" ]; then
            if owned "$file"; then
                rm -- "$prefix/$file"
            else
                printf 'Kept modified file %s\n' "$prefix/$file" >&2
            fi
        fi
    done
    for file in "$pending" "$manifest"; do
        if [ -f "$file" ]; then rm -- "$file"; fi
    done
    rmdir -- "$prefix/$doc/examples/cuda" "$prefix/$doc/examples/stream" \
        "$prefix/$doc/examples" "$prefix/$doc/libcubwt" "$prefix/$doc" \
        "$prefix/share/bash-completion/completions" "$prefix/share/bash-completion" \
        "$prefix/share/zsh/site-functions" "$prefix/share/zsh" \
        "$prefix/share/fish/vendor_completions.d" "$prefix/share/fish" 2>/dev/null || :
    printf 'Removed Fulgur installation from %s\n' "$prefix"
    exit 0
fi

if [ "$package_kind" = runtime ] && "$registered_sdk"; then
    printf 'An SDK is installed under %s. Use an SDK installer to upgrade it.\n' "$prefix" >&2
    exit 1
fi
"$package/bin/fulgur" --version >/dev/null
for file in $runtime_files; do
    if [ ! -f "$package/$file" ]; then
        printf 'Missing runtime file: %s\n' "$package/$file" >&2
        exit 1
    fi
done
for file in $sdk_files; do
    if [ ! -f "$package/$file" ] || [ ! -s "$package/$file" ]; then
        printf 'Missing or empty SDK file: %s\n' "$package/$file" >&2
        exit 1
    fi
done
for file in $sdk_files $other_sdk_files; do
    if { [ -e "$prefix/$file" ] || [ -L "$prefix/$file" ]; } && ! owned "$file"; then
        printf 'Existing SDK file is outside this Fulgur installation or has been modified: %s\n' "$prefix/$file" >&2
        exit 1
    fi
done
for file in $runtime_files $optional_files; do
    if [ -f "$package/$file" ] && { [ -e "$prefix/$file" ] || [ -L "$prefix/$file" ]; }; then
        if ! owned "$file" && { [ ! -f "$prefix/$file" ] || [ -L "$prefix/$file" ] ||
            ! cmp -s -- "$package/$file" "$prefix/$file"; }; then
            printf 'Existing file is outside this Fulgur installation: %s\n' "$prefix/$file" >&2
            exit 1
        fi
    fi
done
mkdir -p -- "$prefix/$doc"
# Finish every copy before replacing any installed file. Stage in each
# destination directory so moves work across mount points within a prefix.
manifest_stage=$(mktemp -d -- "$prefix/$doc/.fulgur.XXXXXXXX")
stage_name=${manifest_stage##*/}
staged_dirs=$doc
cleanup() {
    for directory in $staged_dirs; do
        rm -rf -- "$prefix/$directory/$stage_name"
    done
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
new_manifest=$manifest_stage/.install-sha256

publish_order="${runtime_files#bin/fulgur } $optional_files $sdk_files bin/fulgur"
for file in $publish_order; do
    if [ -f "$package/$file" ]; then
        directory=${file%/*}
        destination=$prefix/$directory/$stage_name
        case " $staged_dirs " in
            *" $directory "*) ;;
            *)
                mkdir -p -- "$prefix/$directory"
                mkdir -m 700 -- "$destination"
                staged_dirs="$staged_dirs $directory"
                ;;
        esac
        mode=644
        if [ "$file" = bin/fulgur ]; then mode=755; fi
        install -m "$mode" -- "$package/$file" "$destination/${file##*/}"
        digest=$(sha256sum < "$destination/${file##*/}")
        printf '%s  %s\n' "${digest%% *}" "$file" >> "$new_manifest"
    fi
done
chmod 644 -- "$new_manifest"
if [ -f "$pending" ]; then
    if ! cmp -s -- "$new_manifest" "$pending"; then
        printf 'An install was interrupted under %s. Rerun it with the same package or uninstall first.\n' "$prefix" >&2
        exit 1
    fi
else
    # Publish the intended ownership before replacing the first payload.
    mv -fT -- "$new_manifest" "$pending"
fi

# Publish the CLI after its documentation, notices and SDK.
for file in $publish_order; do
    staged=$prefix/${file%/*}/$stage_name/${file##*/}
    if [ -f "$staged" ]; then
        mv -fT -- "$staged" "$prefix/$file"
    elif [ -f "$prefix/$file" ] && owned "$file"; then
        rm -- "$prefix/$file"
    fi
done
for file in $other_sdk_files; do
    if owned "$file"; then rm -- "$prefix/$file"; fi
done
mv -fT -- "$pending" "$manifest"
rmdir -- "$prefix/$doc/examples/cuda" "$prefix/$doc/libcubwt" 2>/dev/null || :
printf 'Installed %s\n' "$prefix/bin/fulgur"
if [ -n "$sdk_files" ]; then printf 'Installed SDK under %s\n' "$prefix"; fi
