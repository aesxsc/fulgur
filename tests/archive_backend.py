"""Verify the bounded archive decision on a CLI with a working CUDA backend."""

from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


cli = Path(sys.argv[1]).resolve()
limit = 8 << 20


def invoke(*args, data=None):
    return subprocess.run([cli, *args], input=data, capture_output=True, check=True, timeout=30)


def compress(source, backend, preset):
    return invoke("-v", "-a", "-c", "--backend", backend, "-l", preset, source)


def tar(result):
    assert result.stdout[:8] == b"FGAR\x01\x00\x00\x00"
    return invoke("-d", "-c", "-", data=result.stdout[8:]).stdout


with tempfile.TemporaryDirectory() as directory:
    source = Path(directory) / "payload"
    with source.open("wb") as output:
        output.truncate(limit)
    overhead = len(tar(compress(source, "cpu", "fast"))) - limit
    for delta in (-512, 0, 512):
        size = limit - overhead + delta
        with source.open("r+b") as output:
            output.truncate(size)
        for preset in ("fast", "balanced", "high"):
            backend = "cpu" if delta <= 0 and preset != "high" else "cuda"
            automatic = compress(source, "auto", preset)
            explicit = compress(source, backend, preset)
            assert f" [{backend}]:".encode() in automatic.stderr, automatic.stderr
            assert f" [{backend}]:".encode() in explicit.stderr, explicit.stderr
            assert automatic.stdout == explicit.stdout
            reconstructed = tar(automatic)
            assert len(reconstructed) == limit + delta
            with tarfile.open(fileobj=BytesIO(reconstructed), mode="r:") as archive:
                assert archive.getnames() == [source.name]
                assert archive.extractfile(source.name).read() == bytes(size)

print("Exact TAR size and backend checks passed at the archive cutoff")
