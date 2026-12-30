#!/bin/sh
# Universal Linux x86-64 installer for Fulgur (https://github.com/aesxsc/fulgur).
#
# Usage:
#   curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
#   sh install.sh [--static] [--prefix DIR | --dir DIR] [--version VER]
#   sh install.sh --uninstall [--prefix DIR | --dir DIR]
set -eu

main() {
    VERSION="${FULGUR_VERSION:-0.1.0}"
    BASE_URL="${FULGUR_BASE_URL:-}"
    LOCAL_DIR="${FULGUR_LOCAL_DIR:-}"
    ACTION="install"
    MODE="auto"
    INSTALL_DIR="${FULGUR_INSTALL_DIR:-}"
    DRY_RUN=0
    QUIET=0

    usage() {
        cat <<'EOF'
Usage: install.sh [options]

Options:
  --static          Install the zero-dependency static CPU fallback binary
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
  FULGUR_BASE_URL     Override release asset base URL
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
            --static) MODE="static"; shift ;;
            --prefix)
                [ "$#" -ge 2 ] || die "--prefix requires a directory"
                [ -n "$2" ] || die "--prefix must not be empty"
                p="$(normalize_dir "$2")"
                if [ "$p" = "/" ]; then INSTALL_DIR="/bin"; else INSTALL_DIR="${p}/bin"; fi
                shift 2
                ;;
            --prefix=*)
                val="${1#--prefix=}"
                [ -n "$val" ] || die "--prefix must not be empty"
                p="$(normalize_dir "$val")"
                if [ "$p" = "/" ]; then INSTALL_DIR="/bin"; else INSTALL_DIR="${p}/bin"; fi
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
        die "prebuilt macOS binaries are not published for v${VERSION}; install via Homebrew (brew install aesxsc/tap/fulgur) or build from source (https://github.com/aesxsc/fulgur/blob/v${VERSION}/docs/build.md)"
    fi
    if [ "$OS" != "Linux" ]; then
        die "unsupported OS: $OS (see https://github.com/aesxsc/fulgur/blob/v${VERSION}/docs/build.md)"
    fi
    if [ "$ARCH" != "x86_64" ]; then
        die "prebuilt Linux ${ARCH} binaries are not published for v${VERSION}; build natively from source (https://github.com/aesxsc/fulgur/blob/v${VERSION}/docs/build.md)"
    fi

    has_glibc_234() {
        ver=""
        if command -v getconf >/dev/null 2>&1; then
            raw="$(getconf GNU_LIBC_VERSION 2>/dev/null || true)"
            case "$raw" in
                glibc\ *) ver="${raw#glibc }" ;;
            esac
        fi
        if [ -z "$ver" ] && command -v ldd >/dev/null 2>&1; then
            first="$(ldd --version 2>&1 | sed -n '1p' || true)"
            case "$first" in
                *GNU\ libc*|*GLIBC*|*glibc*)
                    ver="$(printf '%s\n' "$first" | awk '{ print $NF }')"
                    ;;
            esac
        fi
        [ -n "$ver" ] || return 1
        printf '%s\n' "$ver" | awk '
            match($0, /^[0-9]+\.[0-9]+/) {
                split(substr($0, RSTART, RLENGTH), a, ".")
                if (a[1] + 0 > 2 || (a[1] + 0 == 2 && a[2] + 0 >= 34)) exit 0
            }
            { exit 1 }
        '
    }

    PKG_DIR="Fulgur-${VERSION}-linux-x86_64"
    if [ "$MODE" = "static" ] || ! has_glibc_234; then
        KIND="static"
        ASSET="fulgur-linux-x86_64-static"
        DESC="zero-dependency static Linux x86-64 CPU fallback"
    else
        KIND="universal"
        ASSET="${PKG_DIR}.tar.gz"
        DESC="universal Linux x86-64 GPU + CPU"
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
        say "dry-run: ${ASSET} (${DESC})"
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
            return 0
        fi
        url="${BASE_URL}/${name}"
        if command -v curl >/dev/null 2>&1; then
            curl -fsSL --retry 3 --connect-timeout 15 -o "$out" "$url"
        elif command -v wget >/dev/null 2>&1; then
            wget -q -T 15 -O "$out" "$url"
        else
            die "curl or wget is required to download ${url}"
        fi
    }

    sha256_of() {
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum -- "$1" | awk '{ print $1 }'
        elif command -v shasum >/dev/null 2>&1; then
            shasum -a 256 -- "$1" | awk '{ print $1 }'
        else
            die "sha256sum or shasum is required for integrity verification"
        fi
    }

    WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fulgur-install.XXXXXXXX")"
    STAGE_BIN=""
    cleanup() {
        [ -n "$STAGE_BIN" ] && rm -f -- "$STAGE_BIN" 2>/dev/null || true
        rm -rf -- "$WORK_DIR" 2>/dev/null || true
    }
    trap cleanup EXIT
    trap 'cleanup; exit 130' INT
    trap 'cleanup; exit 143' TERM
    trap 'cleanup; exit 129' HUP

    say "downloading ${ASSET}..."
    fetch_asset "$ASSET" "${WORK_DIR}/${ASSET}" || die "failed to download ${SOURCE_DESC}"
    fetch_asset "SHA256SUMS" "${WORK_DIR}/SHA256SUMS" || die "failed to download SHA256SUMS"

    EXPECTED="$(
        awk -v f="$ASSET" '
            {
                sub(/\r$/, "")
                d = substr($0, 1, 64)
                if (length(d) == 64 && d ~ /^[0-9a-f]+$/ && substr($0, 65, 2) == "  " && substr($0, 67) == f) {
                    count++
                    digest = d
                }
            }
            END {
                if (count == 1) print digest
                else exit 1
            }
        ' "${WORK_DIR}/SHA256SUMS"
    )" || die "expected exactly 1 valid SHA256SUMS entry for ${ASSET}"

    ACTUAL="$(sha256_of "${WORK_DIR}/${ASSET}")"
    if [ "$ACTUAL" != "$EXPECTED" ]; then
        die "SHA-256 mismatch for ${ASSET} (expected ${EXPECTED}, got ${ACTUAL})"
    fi
    say "verified SHA-256 (${ACTUAL})"

    if [ "$KIND" = "static" ]; then
        EXTRACTED_BIN="${WORK_DIR}/${ASSET}"
    else
        mkdir -p -- "${WORK_DIR}/extract"
        tar -xzf "${WORK_DIR}/${ASSET}" -C "${WORK_DIR}/extract" || die "failed to extract ${ASSET}"
        EXTRACTED_BIN="${WORK_DIR}/extract/${PKG_DIR}/bin/fulgur"
        [ -f "$EXTRACTED_BIN" ] || die "archive ${ASSET} is missing ${PKG_DIR}/bin/fulgur"
    fi

    # Stage inside the destination directory before running --version so
    # systems with a noexec /tmp verify the staged binary cleanly without
    # modifying an existing target on failure.
    mkdir -p -- "$INSTALL_DIR"
    STAGE_BIN="$(mktemp "${INSTALL_DIR}/.fulgur.install.XXXXXXXX")"
    cp -- "$EXTRACTED_BIN" "$STAGE_BIN"
    chmod 0755 -- "$STAGE_BIN"

    ACTUAL_VER="$("$STAGE_BIN" --version 2>/dev/null || true)"
    if [ "$ACTUAL_VER" != "fulgur ${VERSION}" ]; then
        die "unexpected binary version '${ACTUAL_VER:-<none>}' (expected 'fulgur ${VERSION}')"
    fi

    mv -f -- "$STAGE_BIN" "$TARGET"
    STAGE_BIN=""

    say "installed ${ACTUAL_VER} to ${TARGET}"

    case ":${PATH:-}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            say "note: ${INSTALL_DIR} is not on PATH; add: export PATH=\"${INSTALL_DIR}:\$PATH\""
            ;;
    esac
}

main "$@"
