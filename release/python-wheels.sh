#!/usr/bin/env bash
# Build and verify portable manylinux_2_28 CPU wheels for Fulgur using Docker.
# Usage: release/python-wheels.sh [OUTPUT_DIR] [PY_TAGS...]
# Example: release/python-wheels.sh out/wheels cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT/out/wheels}"
shift || true
if [ "$#" -gt 0 ]; then
    PY_TAGS=("$@")
else
    PY_TAGS=(cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313)
fi

ARCH="$(uname -m)"
IMAGE="${FULGUR_MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_28_${ARCH}}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

echo "Building Fulgur wheels (${PY_TAGS[*]}) in $IMAGE -> $OUT_DIR"
docker run --rm \
    -v "$ROOT:/src:ro" \
    -v "$OUT_DIR:/out:rw" \
    -e SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1797120000}" \
    -e HOST_UID="$(id -u)" \
    -e HOST_GID="$(id -g)" \
    "$IMAGE" bash -euo pipefail -c '
        mkdir -p /work/raw /work/repaired /work/src
        cp -a /src/CMakeLists.txt /src/cmake /src/include /src/src /src/bindings /src/third_party /src/LICENSE /src/licenses /work/src/
        for tag in "$@"; do
            PY="/opt/python/${tag}/bin/python"
            if [ ! -x "$PY" ]; then
                echo "Skipping unavailable interpreter $tag"
                continue
            fi
            echo "=== Building wheel for $tag ==="
            "$PY" -m pip wheel --no-deps -w /work/raw /work/src/bindings/python \
                -Ccmake.define.FULGUR_PYTHON_STATIC_RUNTIME=ON
        done
        for whl in /work/raw/fulgur_compress-*.whl; do
            auditwheel show "$whl"
            auditwheel repair --plat "manylinux_2_28_$(uname -m)" -w /work/repaired "$whl"
        done
        for whl in /work/repaired/fulgur_compress-*.whl; do
            tag="$(basename "$whl" | sed -nE "s/^fulgur_compress-[^-]+-([^-]+-[^-]+)-.*/\1/p")"
            PY="/opt/python/${tag}/bin/python"
            echo "=== Testing $whl ==="
            VENV="/work/venv-${tag}"
            "$PY" -m venv "$VENV"
            "$VENV/bin/pip" install --quiet pytest "$whl"
            "$VENV/bin/pytest" -q /work/src/bindings/python/tests
            "$VENV/bin/pip" uninstall -y --quiet fulgur-compress
        done
        cp -f /work/repaired/fulgur_compress-*.whl /out/
        chown "${HOST_UID}:${HOST_GID}" /out/fulgur_compress-*.whl
    ' -- "${PY_TAGS[@]}"
ls -lh "$OUT_DIR"/fulgur_compress-*.whl
