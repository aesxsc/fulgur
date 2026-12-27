#!/usr/bin/env bash
# Test suite for the root universal installer (install.sh).
# Exercises POSIX sh compatibility, auto-detection, SHA-256 verification,
# corruption/duplicate rejection, validation-before-replace, uninstall, HTTP,
# and clean Alpine/Ubuntu containers.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE_UP="${1:-$HOME/.cache/fulgur/build/release-0.1.0/upload}"
[[ -f "$STAGE_UP/SHA256SUMS" ]] || { echo "Missing staged upload dir: $STAGE_UP" >&2; exit 1; }

TMP="$(mktemp -d)"
HTTP_PID=""
cleanup() {
    [[ -n "$HTTP_PID" ]] && kill "$HTTP_PID" 2>/dev/null || true
    rm -rf "$TMP"
}
trap cleanup EXIT

# 1. Help, dry-run, and argument/system-dir guards
sh "$ROOT/install.sh" --help | grep -q -- '--uninstall'
sh "$ROOT/install.sh" --help | grep -q -- '--static'
DRY_OUT="$(sh "$ROOT/install.sh" --dry-run --static --dir "$TMP/dry")"
echo "$DRY_OUT" | grep -q 'fulgur-linux-x86_64-static'
[[ ! -e "$TMP/dry" ]]

for bad_args in "--prefix=" "--dir=" "--dir /" "--dir /usr/bin" "--dir /usr/bin/" "--uninstall --dir /usr/bin" "--cuda" "--cpu"; do
    # shellcheck disable=SC2086
    if sh "$ROOT/install.sh" $bad_args 2>/dev/null; then
        echo "FAIL: should have rejected: $bad_args" >&2
        exit 1
    fi
done

# 2. Local directory install (--static), roundtrip, and clean uninstall
FULGUR_LOCAL_DIR="$STAGE_UP" sh "$ROOT/install.sh" --static --dir "$TMP/static-bin"
[[ -x "$TMP/static-bin/fulgur" ]]
[[ "$("$TMP/static-bin/fulgur" --version)" == "fulgur 0.1.0" ]]
echo "universal-installer-static-test" > "$TMP/sample.txt"
"$TMP/static-bin/fulgur" -q --verify -o "$TMP/sample.fg" "$TMP/sample.txt"
"$TMP/static-bin/fulgur" -q -d -o "$TMP/restored.txt" "$TMP/sample.fg"
cmp "$TMP/sample.txt" "$TMP/restored.txt"

# Existing working binary MUST be preserved if a subsequent install fails version check
mkdir -p "$TMP/bad-bin-src"
printf '#!/bin/sh\necho "fulgur 9.9.9"\n' > "$TMP/bad-bin-src/fulgur-linux-x86_64-static"
chmod +x "$TMP/bad-bin-src/fulgur-linux-x86_64-static"
(cd "$TMP/bad-bin-src" && sha256sum fulgur-linux-x86_64-static > SHA256SUMS)
if FULGUR_LOCAL_DIR="$TMP/bad-bin-src" sh "$ROOT/install.sh" --static --dir "$TMP/static-bin" 2>"$TMP/ver.err"; then
    echo "FAIL: accepted wrong version binary" >&2
    exit 1
fi
grep -q 'unexpected binary version' "$TMP/ver.err"
[[ "$("$TMP/static-bin/fulgur" --version)" == "fulgur 0.1.0" ]]

sh "$ROOT/install.sh" --uninstall --dir "$TMP/static-bin"
[[ ! -e "$TMP/static-bin/fulgur" ]]
sh "$ROOT/install.sh" --uninstall --dir "$TMP/static-bin"

# 3. Auto-detect selects universal binary on glibc >= 2.34 regardless of GPU presence
AUTO_OUT="$(FULGUR_LOCAL_DIR="$STAGE_UP" sh "$ROOT/install.sh" --prefix "$TMP/auto-prefix")"
echo "$AUTO_OUT" | grep -q 'universal Linux x86-64'
[[ "$("$TMP/auto-prefix/bin/fulgur" --version)" == "fulgur 0.1.0" ]]
sh "$ROOT/install.sh" --uninstall --prefix "$TMP/auto-prefix"
[[ ! -e "$TMP/auto-prefix/bin/fulgur" ]]

# 4. Tampered artifact and duplicate/malformed SHA256SUMS MUST be rejected
mkdir -p "$TMP/tampered"
cp "$STAGE_UP/SHA256SUMS" "$STAGE_UP/fulgur-linux-x86_64-static" "$TMP/tampered/"
printf 'X' >> "$TMP/tampered/fulgur-linux-x86_64-static"
if FULGUR_LOCAL_DIR="$TMP/tampered" sh "$ROOT/install.sh" --static --dir "$TMP/bad-bin" 2>"$TMP/bad.err"; then
    echo "FAIL: accepted tampered binary" >&2
    exit 1
fi
grep -q 'SHA-256 mismatch' "$TMP/bad.err"
[[ ! -e "$TMP/bad-bin/fulgur" ]]

mkdir -p "$TMP/dup"
cp "$STAGE_UP/fulgur-linux-x86_64-static" "$TMP/dup/"
grep '  fulgur-linux-x86_64-static$' "$STAGE_UP/SHA256SUMS" > "$TMP/dup/SHA256SUMS"
grep '  fulgur-linux-x86_64-static$' "$STAGE_UP/SHA256SUMS" >> "$TMP/dup/SHA256SUMS"
if FULGUR_LOCAL_DIR="$TMP/dup" sh "$ROOT/install.sh" --static --dir "$TMP/dup-bin" 2>"$TMP/dup.err"; then
    echo "FAIL: accepted duplicate SHA256SUMS entry" >&2
    exit 1
fi
grep -q 'expected exactly 1 valid SHA256SUMS entry' "$TMP/dup.err"

mkdir -p "$TMP/trunc"
sed 's/^[0-9a-f]/ /' "$STAGE_UP/SHA256SUMS" > "$TMP/trunc/SHA256SUMS"
cp "$STAGE_UP/fulgur-linux-x86_64-static" "$TMP/trunc/"
if FULGUR_LOCAL_DIR="$TMP/trunc" sh "$ROOT/install.sh" --static --dir "$TMP/trunc-bin" 2>"$TMP/trunc.err"; then
    echo "FAIL: accepted malformed SHA256SUMS" >&2
    exit 1
fi
grep -q 'expected exactly 1 valid SHA256SUMS entry' "$TMP/trunc.err"

# 5. Real HTTP download over localhost (tests curl transport end-to-end)
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$STAGE_UP" >/dev/null 2>&1 &
HTTP_PID=$!
sleep 0.3
FULGUR_BASE_URL="http://127.0.0.1:$PORT" sh "$ROOT/install.sh" --static --dir "$TMP/http-bin"
[[ "$("$TMP/http-bin/fulgur" --version)" == "fulgur 0.1.0" ]]
kill "$HTTP_PID" 2>/dev/null || true
wait "$HTTP_PID" 2>/dev/null || true
HTTP_PID=""

# 6. Clean Alpine 3.21 musl container (BusyBox ash + musl -> auto-selects static CPU)
if command -v docker >/dev/null 2>&1 && docker image inspect alpine:3.21 >/dev/null 2>&1; then
    docker run --rm --network=none \
        -v "$ROOT/install.sh:/install.sh:ro" \
        -v "$STAGE_UP:/stage:ro" \
        alpine:3.21 sh -eu -c '
            sh -n /install.sh
            out=$(FULGUR_LOCAL_DIR="/stage" sh /install.sh --dir /tmp/alp-bin)
            echo "$out" | grep -q "static CPU"
            echo "$out" | grep -q "musl or glibc < 2.34"
            test "$(/tmp/alp-bin/fulgur --version)" = "fulgur 0.1.0"
            sh /install.sh --uninstall --dir /tmp/alp-bin
            test ! -e /tmp/alp-bin/fulgur
            echo "Alpine BusyBox ash real install, auto-static & uninstall OK"
        '
fi

# 7. Clean Ubuntu 22.04 container (dash + glibc 2.35, ZERO NVIDIA driver -> auto-selects universal binary!)
if command -v docker >/dev/null 2>&1 && docker image inspect fulgur-jammy-clean:2026-12-26 >/dev/null 2>&1; then
    docker run --rm --network=none \
        -v "$ROOT/install.sh:/install.sh:ro" \
        -v "$STAGE_UP:/stage:ro" \
        fulgur-jammy-clean:2026-12-26 sh -eu -c '
            sh -n /install.sh
            out=$(FULGUR_LOCAL_DIR="/stage" sh /install.sh --dir /tmp/ub-bin)
            echo "$out" | grep -q "universal Linux x86-64"
            test "$(/tmp/ub-bin/fulgur --version)" = "fulgur 0.1.0"
            echo "ubuntu-no-driver-roundtrip" > /tmp/in.txt
            /tmp/ub-bin/fulgur -q --verify -o /tmp/in.fg /tmp/in.txt
            /tmp/ub-bin/fulgur -q -d -o /tmp/out.txt /tmp/in.fg
            cmp /tmp/in.txt /tmp/out.txt
            out2=$(FULGUR_LOCAL_DIR="/stage" sh /install.sh --static --dir /tmp/ub-static)
            echo "$out2" | grep -q "static CPU"
            test "$(/tmp/ub-static/fulgur --version)" = "fulgur 0.1.0"
            sh /install.sh --uninstall --dir /tmp/ub-bin
            sh /install.sh --uninstall --dir /tmp/ub-static
            test ! -e /tmp/ub-bin/fulgur
            test ! -e /tmp/ub-static/fulgur
            echo "Ubuntu 22.04 dash real install (universal no-driver + explicit --static + uninstall) OK"
        '
fi

echo "ALL universal installer tests PASSED"
