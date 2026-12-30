#!/usr/bin/env bash
# End-to-end verification of the universal Linux installer (install.sh).
# Usage: bash tests/test_universal_installer.sh [RELEASE_UPLOAD_DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE_UP="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/fulgur/build/release-0.1.0/upload}"
[[ -f "$STAGE_UP/SHA256SUMS" && -f "$STAGE_UP/Fulgur-0.1.0-linux-x86_64.tar.gz" && -f "$STAGE_UP/fulgur-linux-x86_64-static" ]] || {
    echo "error: expected verified release upload dir with SHA256SUMS, universal tarball, and static fallback at $STAGE_UP" >&2
    exit 1
}

sh -n "$ROOT/install.sh"
if command -v dash >/dev/null 2>&1; then
    dash -n "$ROOT/install.sh"
fi

TMP="$(mktemp -d)"
HTTP_PID=""
cleanup() {
    [[ -n "$HTTP_PID" ]] && kill "$HTTP_PID" 2>/dev/null || true
    rm -rf "$TMP"
}
trap cleanup EXIT

# 1. Dry-run and CLI option checks (universal + explicit --static)
DRY="$(sh "$ROOT/install.sh" --dry-run --dir "$TMP/bin")"
grep -q "Fulgur-0.1.0-linux-x86_64.tar.gz" <<< "$DRY"
grep -q "target $TMP/bin/fulgur" <<< "$DRY"

DRY_STATIC="$(sh "$ROOT/install.sh" --dry-run --static --dir "$TMP/bin")"
grep -q "fulgur-linux-x86_64-static" <<< "$DRY_STATIC"

if sh "$ROOT/install.sh" --dry-run --dir /usr/bin >/dev/null 2>&1; then
    echo "FAIL: install.sh allowed --dir /usr/bin" >&2
    exit 1
fi
if sh "$ROOT/install.sh" --dry-run --version '../bad' >/dev/null 2>&1; then
    echo "FAIL: install.sh allowed path-traversal version" >&2
    exit 1
fi

# 2. Local install, static override, safe upgrade (validation before replace), and uninstall
FULGUR_LOCAL_DIR="$STAGE_UP" sh "$ROOT/install.sh" --dir "$TMP/bin"
[[ "$("$TMP/bin/fulgur" --version)" == "fulgur 0.1.0" ]]
echo "installer-roundtrip" > "$TMP/sample.txt"
"$TMP/bin/fulgur" -q --verify -o "$TMP/sample.fg" "$TMP/sample.txt"
"$TMP/bin/fulgur" -q -d -o "$TMP/sample.out" "$TMP/sample.fg"
cmp "$TMP/sample.txt" "$TMP/sample.out"

# Explicit --static install
FULGUR_LOCAL_DIR="$STAGE_UP" sh "$ROOT/install.sh" --static --dir "$TMP/static-bin"
[[ "$("$TMP/static-bin/fulgur" --version)" == "fulgur 0.1.0" ]]
"$TMP/static-bin/fulgur" -q -d -o "$TMP/sample.static.out" "$TMP/sample.fg"
cmp "$TMP/sample.txt" "$TMP/sample.static.out"

# Upgrade with a bad-version binary must fail BEFORE replacing existing working binary
mkdir -p "$TMP/bad-ver/Fulgur-0.1.0-linux-x86_64/bin"
printf '#!/bin/sh\necho "fulgur 9.9.9"\n' > "$TMP/bad-ver/Fulgur-0.1.0-linux-x86_64/bin/fulgur"
chmod +x "$TMP/bad-ver/Fulgur-0.1.0-linux-x86_64/bin/fulgur"
tar -C "$TMP/bad-ver" -czf "$TMP/bad-ver/Fulgur-0.1.0-linux-x86_64.tar.gz" Fulgur-0.1.0-linux-x86_64
(cd "$TMP/bad-ver" && sha256sum Fulgur-0.1.0-linux-x86_64.tar.gz > SHA256SUMS)
if FULGUR_LOCAL_DIR="$TMP/bad-ver" sh "$ROOT/install.sh" --dir "$TMP/bin" >/dev/null 2>&1; then
    echo "FAIL: install.sh accepted mismatched binary version" >&2
    exit 1
fi
[[ "$("$TMP/bin/fulgur" --version)" == "fulgur 0.1.0" ]]

sh "$ROOT/install.sh" --uninstall --dir "$TMP/bin"
[[ ! -e "$TMP/bin/fulgur" ]]
sh "$ROOT/install.sh" --uninstall --dir "$TMP/bin"

# 3. --prefix support
FULGUR_LOCAL_DIR="$STAGE_UP" sh "$ROOT/install.sh" --prefix "$TMP/prefix"
[[ "$("$TMP/prefix/bin/fulgur" --version)" == "fulgur 0.1.0" ]]
sh "$ROOT/install.sh" --uninstall --prefix "$TMP/prefix"
[[ ! -e "$TMP/prefix/bin/fulgur" ]]

# 4. Negative checksum tests: tampered tarball, wrong SHA256SUMS, duplicate entries, missing entry
mkdir -p "$TMP/tampered"
cp "$STAGE_UP/Fulgur-0.1.0-linux-x86_64.tar.gz" "$STAGE_UP/SHA256SUMS" "$TMP/tampered/"
printf '\0' >> "$TMP/tampered/Fulgur-0.1.0-linux-x86_64.tar.gz"
if FULGUR_LOCAL_DIR="$TMP/tampered" sh "$ROOT/install.sh" --dir "$TMP/bad1" >/dev/null 2>&1; then
    echo "FAIL: install.sh accepted tampered tarball" >&2
    exit 1
fi
[[ ! -e "$TMP/bad1/fulgur" ]]

mkdir -p "$TMP/bad-sums"
cp "$STAGE_UP/Fulgur-0.1.0-linux-x86_64.tar.gz" "$TMP/bad-sums/"
printf '%s  Fulgur-0.1.0-linux-x86_64.tar.gz\n' "0000000000000000000000000000000000000000000000000000000000000000" > "$TMP/bad-sums/SHA256SUMS"
if FULGUR_LOCAL_DIR="$TMP/bad-sums" sh "$ROOT/install.sh" --dir "$TMP/bad2" >/dev/null 2>&1; then
    echo "FAIL: install.sh accepted wrong SHA256SUMS" >&2
    exit 1
fi

mkdir -p "$TMP/dup-sums"
cp "$STAGE_UP/Fulgur-0.1.0-linux-x86_64.tar.gz" "$TMP/dup-sums/"
grep "Fulgur-0.1.0-linux-x86_64.tar.gz" "$STAGE_UP/SHA256SUMS" > "$TMP/dup-sums/SHA256SUMS"
grep "Fulgur-0.1.0-linux-x86_64.tar.gz" "$STAGE_UP/SHA256SUMS" >> "$TMP/dup-sums/SHA256SUMS"
if FULGUR_LOCAL_DIR="$TMP/dup-sums" sh "$ROOT/install.sh" --dir "$TMP/bad3" >/dev/null 2>&1; then
    echo "FAIL: install.sh accepted duplicate SHA256SUMS entries" >&2
    exit 1
fi

mkdir -p "$TMP/missing-sums"
cp "$STAGE_UP/Fulgur-0.1.0-linux-x86_64.tar.gz" "$TMP/missing-sums/"
: > "$TMP/missing-sums/SHA256SUMS"
if FULGUR_LOCAL_DIR="$TMP/missing-sums" sh "$ROOT/install.sh" --dir "$TMP/bad4" >/dev/null 2>&1; then
    echo "FAIL: install.sh accepted empty SHA256SUMS" >&2
    exit 1
fi

# 5. Live local HTTP download via curl
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$STAGE_UP" >/dev/null 2>&1 &
HTTP_PID=$!
sleep 0.3
FULGUR_BASE_URL="http://127.0.0.1:$PORT" sh "$ROOT/install.sh" --dir "$TMP/http-bin"
[[ "$("$TMP/http-bin/fulgur" --version)" == "fulgur 0.1.0" ]]
kill "$HTTP_PID" 2>/dev/null || true
wait "$HTTP_PID" 2>/dev/null || true
HTTP_PID=""

# 6. Clean Alpine 3.21 musl container (BusyBox ash + musl -> automatic static fallback + live roundtrip!)
if command -v docker >/dev/null 2>&1 && docker image inspect alpine:3.21 >/dev/null 2>&1; then
    docker run --rm --network=none \
        -v "$ROOT/install.sh:/install.sh:ro" \
        -v "$STAGE_UP:/stage:ro" \
        alpine:3.21 sh -eu -c '
            sh -n /install.sh
            FULGUR_LOCAL_DIR="/stage" sh /install.sh --dir /tmp/alp-bin
            test "$(/tmp/alp-bin/fulgur --version)" = "fulgur 0.1.0"
            echo "alpine-musl-static-roundtrip" > /tmp/in.txt
            /tmp/alp-bin/fulgur -q --verify -o /tmp/in.fg /tmp/in.txt
            /tmp/alp-bin/fulgur -q -d -o /tmp/out.txt /tmp/in.fg
            cmp /tmp/in.txt /tmp/out.txt
            sh /install.sh --uninstall --dir /tmp/alp-bin
            test ! -e /tmp/alp-bin/fulgur
            echo "Alpine 3.21 BusyBox ash automatic static fallback + roundtrip OK"
        '
fi

# 7. Clean Ubuntu 22.04 container (dash + glibc 2.35, ZERO NVIDIA driver -> universal install + roundtrip)
if command -v docker >/dev/null 2>&1 && docker image inspect fulgur-jammy-clean:2026-12-26 >/dev/null 2>&1; then
    docker run --rm --network=none \
        -v "$ROOT/install.sh:/install.sh:ro" \
        -v "$STAGE_UP:/stage:ro" \
        fulgur-jammy-clean:2026-12-26 sh -eu -c '
            sh -n /install.sh
            FULGUR_LOCAL_DIR="/stage" sh /install.sh --dir /tmp/ub-bin
            test "$(/tmp/ub-bin/fulgur --version)" = "fulgur 0.1.0"
            echo "ubuntu-no-driver-roundtrip" > /tmp/in.txt
            /tmp/ub-bin/fulgur -q --verify -o /tmp/in.fg /tmp/in.txt
            /tmp/ub-bin/fulgur -q -d -o /tmp/out.txt /tmp/in.fg
            cmp /tmp/in.txt /tmp/out.txt
            sh /install.sh --uninstall --dir /tmp/ub-bin
            test ! -e /tmp/ub-bin/fulgur
            echo "Ubuntu 22.04 dash real install (universal no-driver + uninstall) OK"
        '
fi

echo "ALL universal installer tests PASSED"
