#!/bin/sh
set -eu

usage() {
    printf 'Usage: %s [--uninstall] [PREFIX]\nManage the CLI, manual and documentation under PREFIX (default: ~/.local).\n' "$0"
}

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
runtime_files="bin/fulgur share/man/man1/fulgur.1 $doc/CHANGELOG.md $doc/build.md $doc/install.md
$doc/format.md $doc/usage.md $doc/benchmark.md $doc/LICENSE $doc/third-party.md $doc/xxhash-BSD-2-Clause.txt"
optional_files="$doc/libarchive-COPYING $doc/NVIDIA-CUDA-LICENSE $doc/Apache-2.0.txt
$doc/libsais-Apache-2.0-LLVM.txt $doc/libcubwt/AUTHORS $doc/libcubwt/LICENSE"

# The manifest only establishes ownership of known paths with matching bytes.
# Never interpret a path supplied by the manifest as an argument to rm.
owned() {
    [ -f "$manifest" ] && [ ! -L "$manifest" ] && [ -f "$prefix/$1" ] && [ ! -L "$prefix/$1" ] &&
        grep -Fqx -- "$(cd -- "$prefix" && sha256sum -- "$1")" "$manifest"
}

for directory in "$doc" "$doc/libcubwt"; do
    if [ -L "$prefix/$directory" ]; then
        printf 'Expected a directory at %s\n' "$prefix/$directory" >&2
        exit 1
    fi
done

if "$remove"; then
    if [ ! -f "$manifest" ] || [ -L "$manifest" ]; then
        printf 'No Fulgur tarball installation registered under %s\n' "$prefix" >&2
        exit 1
    fi
    for file in $runtime_files $optional_files; do
        if [ -f "$prefix/$file" ] || [ -L "$prefix/$file" ]; then
            if owned "$file"; then
                rm -- "$prefix/$file"
            else
                printf 'Kept modified file %s\n' "$prefix/$file" >&2
            fi
        fi
    done
    rm -- "$manifest"
    rmdir -- "$prefix/$doc/libcubwt" "$prefix/$doc" 2>/dev/null || :
    printf 'Removed Fulgur installation from %s\n' "$prefix"
    exit 0
fi

"$package/bin/fulgur" --version >/dev/null
for file in $runtime_files $optional_files; do
    if [ -f "$package/$file" ] && { [ -e "$prefix/$file" ] || [ -L "$prefix/$file" ]; }; then
        if ! owned "$file" && { [ ! -f "$prefix/$file" ] || [ -L "$prefix/$file" ] ||
            ! cmp -s -- "$package/$file" "$prefix/$file"; }; then
            printf 'Existing file is outside this Fulgur installation: %s\n' "$prefix/$file" >&2
            exit 1
        fi
    fi
done
install -d -- "$prefix/bin" "$prefix/share/man/man1" "$prefix/$doc"
new_manifest=$(mktemp -- "$prefix/$doc/.install-sha256.XXXXXXXX")
trap 'rm -f -- "$new_manifest"' EXIT
trap 'exit 1' HUP INT TERM

# Publish the CLI after its documentation and notices.
for file in ${runtime_files#bin/fulgur } $optional_files bin/fulgur; do
    if [ -f "$package/$file" ]; then
        mode=644
        if [ "$file" = bin/fulgur ]; then mode=755; fi
        install -d -- "$prefix/${file%/*}"
        install -m "$mode" -- "$package/$file" "$prefix/$file"
        (cd -- "$prefix" && sha256sum -- "$file") >> "$new_manifest"
    elif [ -f "$prefix/$file" ] && owned "$file"; then
        rm -- "$prefix/$file"
    fi
done
chmod 644 -- "$new_manifest"
mv -fT -- "$new_manifest" "$manifest"
rmdir -- "$prefix/$doc/libcubwt" 2>/dev/null || :
printf 'Installed %s\n' "$prefix/bin/fulgur"
