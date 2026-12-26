#!/bin/sh
# Universal installer for Fulgur (https://github.com/aesxsc/fulgur).
#
# Usage:
#   curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
#   sh install.sh [--cuda | --cpu] [--prefix DIR | --dir DIR] [--version VER]
#   sh install.sh --uninstall [--prefix DIR | --dir DIR]
#
# Inspect this script before running, or pass --dry-run to preview actions.
set -eu

VERSION="${FULGUR_VERSION:-0.1.0}"
BASE_URL="${FULGUR_BASE_URL:-}"
LOCAL_DIR="${FULGUR_LOCAL_DIR:-}"
EDITION="auto"
ACTION="install"
INSTALL_DIR="${FULGUR_INSTALL_DIR:-}"
DRY_RUN=0
QUIET=0

usage() {
    cat <<'EOF'
Usage: install.sh [options]

Options:
  --cuda            Install the Linux x86-64 NVIDIA GPU + CPU fallback binary
  --cpu             Install the zero-dependency static Linux x86-64 CPU binary
  --prefix DIR      Install into DIR/bin
  --dir DIR         Install directly into DIR (default: ~/.local/bin, or /usr/local/bin as root)
  --version VER     Release version to install (default: 0.1.0)
  --uninstall       Remove fulgur from the target directory
  --dry-run         Print what would be installed without downloading or writing
  -q, --quiet       Suppress informational messages
  -h, --help        Show this help

Environment:
  FULGUR_VERSION      Override release version
  FULGUR_INSTALL_DIR  Override install directory
  FULGUR_BASE_URL     Override release asset base URL (for HTTP/HTTPS mirrors)
  FULGUR_LOCAL_DIR    Install from a local directory containing release assets and SHA256SUMS
EOF
}

say() {
    if [ "$QUIET" -eq 0 ]; then
        printf 'fulgur: %s\n' "$1"
    fi
}

die() {
    printf 'fulgur: error: %s\n' "$1" >&2
    exit 1
}

normalize_dir() {
    d="$1"
    [ -n "$d" ] || die "directory path must not be empty"
    while [ "${d%/}" != "$d" ] && [ "$d" != "/" ]; do
        d="${d%/}"
    done
    printf '%s' "$d"
}

is_system_bin_dir() {
    d="$1"
    if [ -d "$d" ]; then
        d="$(CDPATH='' cd -- "$d" 2>/dev/null && pwd -P 2>/dev/null || printf '%s' "$d")"
    fi
    case "$d" in
        /|/bin|/usr/bin|/sbin|/usr/sbin) return 0 ;;
        *) return 1 ;;
    esac
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --cuda) EDITION="cuda"; shift ;;
        --cpu) EDITION="cpu"; shift ;;
        --prefix)
            [ "$#" -ge 2 ] || die "--prefix requires a directory"
            [ -n "$2" ] || die "--prefix must not be empty"
            p="$(normalize_dir "$2")"
            if [ "$p" = "/" ]; then
                INSTALL_DIR="/bin"
            else
                INSTALL_DIR="${p}/bin"
            fi
            shift 2
            ;;
        --prefix=*)
            val="${1#--prefix=}"
            [ -n "$val" ] || die "--prefix must not be empty"
            p="$(normalize_dir "$val")"
            if [ "$p" = "/" ]; then
                INSTALL_DIR="/bin"
            else
                INSTALL_DIR="${p}/bin"
            fi
            shift
            ;;
        --dir)
            [ "$#" -ge 2 ] || die "--dir requires a directory"
            INSTALL_DIR="$(normalize_dir "$2")"
            shift 2
            ;;
        --dir=*)
            INSTALL_DIR="$(normalize_dir "${1#--dir=}")"
            shift
            ;;
        --version)
            [ "$#" -ge 2 ] || die "--version requires a version string"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#--version=}"
            shift
            ;;
        --uninstall) ACTION="uninstall"; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -q|--quiet) QUIET=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (try --help)" ;;
    esac
done

VERSION="${VERSION#v}"
case "$VERSION" in
    *[!0-9A-Za-z._-]*|""|*/*|*..*)
        die "invalid version: $VERSION"
        ;;
esac

if [ -z "$INSTALL_DIR" ]; then
    if [ "$(id -u)" -eq 0 ]; then
        INSTALL_DIR="/usr/local/bin"
    else
        [ -n "${HOME:-}" ] || die "HOME is not set; pass --dir DIR"
        INSTALL_DIR="$(normalize_dir "$HOME")/.local/bin"
    fi
else
    INSTALL_DIR="$(normalize_dir "$INSTALL_DIR")"
fi

if is_system_bin_dir "$INSTALL_DIR"; then
    die "refusing to modify system directory ${INSTALL_DIR}; use a native package or choose another --dir"
fi

if [ "$ACTION" = "uninstall" ]; then
    TARGET="${INSTALL_DIR}/fulgur"
    if [ ! -e "$TARGET" ] && [ ! -L "$TARGET" ]; then
        say "nothing to remove at $TARGET"
        exit 0
    fi
    [ ! -d "$TARGET" ] || die "target is a directory: $TARGET"
    if [ "$DRY_RUN" -eq 1 ]; then
        say "dry-run: would remove $TARGET"
        exit 0
    fi
    rm -f -- "$TARGET"
    say "removed $TARGET"
    exit 0
fi

OS="$(uname -s 2>/dev/null || printf unknown)"
ARCH="$(uname -m 2>/dev/null || printf unknown)"

case "$ARCH" in
    x86_64|amd64) ARCH="x86_64" ;;
    aarch64|arm64) ARCH="arm64" ;;
esac

if [ "$OS" = "Darwin" ]; then
    die "prebuilt macOS binaries are not yet published for v${VERSION}; build from source with CMake + Ninja (see docs/build.md)"
fi
if [ "$OS" != "Linux" ]; then
    die "unsupported OS: $OS (see https://github.com/aesxsc/fulgur/blob/v${VERSION}/docs/build.md)"
fi
if [ "$ARCH" != "x86_64" ]; then
    die "prebuilt Linux ${ARCH} binaries are not yet published for v${VERSION}; native ARM64 NEON builds cleanly from source (see docs/build.md)"
fi

has_glibc_234() {
    ver=""
    if command -v getconf >/dev/null 2>&1; then
        ver="$(getconf GNU_LIBC_VERSION 2>/dev/null || true)"
    fi
    if [ -z "$ver" ] && command -v ldd >/dev/null 2>&1; then
        first="$(ldd --version 2>&1 | sed -n '1p' || true)"
        case "$first" in
            *GNU\ libc*|*GLIBC*|*glibc*) ver="$first" ;;
        esac
    fi
    [ -n "$ver" ] || return 1
    printf '%s\n' "$ver" | awk '
        match($0, /[0-9]+\.[0-9]+/) {
            split(substr($0, RSTART, RLENGTH), a, ".")
            if (a[1] + 0 > 2 || (a[1] + 0 == 2 && a[2] + 0 >= 34)) exit 0
        }
        { exit 1 }
    '
}

has_nvidia_gpu() {
    if [ -e /dev/nvidiactl ] || [ -e /dev/nvidia0 ]; then
        return 0
    fi
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        return 0
    fi
    return 1
}

if [ "$EDITION" = "auto" ]; then
    if has_glibc_234 && has_nvidia_gpu; then
        EDITION="cuda"
        REASON="Linux x86-64, glibc >= 2.34, NVIDIA GPU detected"
    elif has_glibc_234; then
        EDITION="cpu"
        REASON="Linux x86-64, no NVIDIA GPU detected"
    else
        EDITION="cpu"
        REASON="Linux x86-64, musl or glibc < 2.34 detected"
    fi
else
    if [ "$EDITION" = "cuda" ] && ! has_glibc_234; then
        die "--cuda requires glibc 2.34+; use --cpu for the static binary or build from source"
    fi
    REASON="selected via --${EDITION}"
fi

if [ "$EDITION" = "cuda" ]; then
    ASSET="fulgur-linux-x86_64-cuda"
    LABEL="NVIDIA GPU + CPU fallback"
else
    ASSET="fulgur-linux-x86_64-static"
    LABEL="static CPU"
fi

if [ -n "$LOCAL_DIR" ]; then
    SOURCE_DESC="${LOCAL_DIR%/}/${ASSET}"
else
    if [ -z "$BASE_URL" ]; then
        BASE_URL="https://github.com/aesxsc/fulgur/releases/download/v${VERSION}"
    else
        BASE_URL="${BASE_URL%/}"
    fi
    SOURCE_DESC="${BASE_URL}/${ASSET}"
fi

TARGET="${INSTALL_DIR}/fulgur"

if [ "$DRY_RUN" -eq 1 ]; then
    say "dry-run: ${ASSET} (${LABEL}; ${REASON})"
    say "dry-run: source ${SOURCE_DESC}"
    say "dry-run: target ${TARGET}"
    exit 0
fi

[ ! -d "$TARGET" ] || die "cannot replace directory at ${TARGET}"

fetch_asset() {
    name="$1"
    out="$2"
    if [ -n "$LOCAL_DIR" ]; then
        src="${LOCAL_DIR%/}/${name}"
        [ -f "$src" ] || return 1
        cp -- "$src" "$out"
        return $?
    fi
    url="${BASE_URL}/${name}"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 --connect-timeout 15 -o "$out" "$url"
        return $?
    elif command -v wget >/dev/null 2>&1; then
        wget -q -T 15 -O "$out" "$url"
        return $?
    else
        die "curl or wget is required to download release artifacts"
    fi
}

compute_sha256() {
    file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -- "$file" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -- "$file" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$file" | awk '{print $NF}'
    else
        die "sha256sum, shasum, or openssl is required to verify download integrity"
    fi
}

TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/fulgur-install.XXXXXX")"
chmod 0700 "$TMPDIR_WORK"
STAGE=""
cleanup() {
    rm -rf -- "$TMPDIR_WORK"
    if [ -n "$STAGE" ] && [ -e "$STAGE" ]; then
        rm -f -- "$STAGE"
    fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

say "installing Fulgur ${VERSION} (${LABEL}; ${REASON})"

SUMS_FILE="${TMPDIR_WORK}/SHA256SUMS"
BIN_FILE="${TMPDIR_WORK}/${ASSET}"

fetch_asset "SHA256SUMS" "$SUMS_FILE" \
    || die "failed to fetch SHA256SUMS"
fetch_asset "$ASSET" "$BIN_FILE" \
    || die "failed to fetch ${ASSET}"

# Require exactly one canonical "<64-hex>  <filename>" entry for ASSET (portable across gawk, mawk, BusyBox, BSD awk)
MATCH_COUNT="$(awk -v name="$ASSET" 'NF == 2 && length($1) == 64 && $1 !~ /[^0-9a-f]/ && $0 == ($1 "  " name) { n++ } END { print n + 0 }' "$SUMS_FILE")"
[ "$MATCH_COUNT" -eq 1 ] \
    || die "expected exactly 1 valid SHA256SUMS entry for ${ASSET}, found ${MATCH_COUNT}"

EXPECTED_SHA="$(awk -v name="$ASSET" 'NF == 2 && length($1) == 64 && $1 !~ /[^0-9a-f]/ && $0 == ($1 "  " name) { print $1; exit }' "$SUMS_FILE")"
ACTUAL_SHA="$(compute_sha256 "$BIN_FILE")"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    die "SHA-256 mismatch for ${ASSET} (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})"
fi
say "verified SHA-256 (${ACTUAL_SHA})"

mkdir -p -- "$INSTALL_DIR"
STAGE="$(mktemp "${INSTALL_DIR}/.fulgur.XXXXXX")"
cp -- "$BIN_FILE" "$STAGE"
chmod 0755 "$STAGE"

# Verify staged binary executes and reports the exact expected version BEFORE replacing TARGET
INSTALLED_VER="$("$STAGE" --version)" \
    || die "downloaded binary failed to execute (existing installation untouched)"
if [ "$INSTALLED_VER" != "fulgur ${VERSION}" ]; then
    die "unexpected binary version '${INSTALLED_VER}' (expected 'fulgur ${VERSION}')"
fi

mv -f -- "$STAGE" "$TARGET"
STAGE=""
say "installed ${INSTALLED_VER} to ${TARGET}"

case ":${PATH:-}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        say "note: ${INSTALL_DIR} is not on your PATH; add it to run 'fulgur' directly"
        ;;
esac
