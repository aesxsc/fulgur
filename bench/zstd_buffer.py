"""Verified warm Zstandard buffer baseline with checksum and reusable contexts."""
import argparse
import ctypes as c
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dll", type=Path, default=ROOT / "build/deps/zstd-mt/lib/zstd.dll",
                        help="multithreaded Zstandard DLL")
    parser.add_argument("--corpus", choices=["dev", "real-dev", "real-extended", "real-specialized"],
                        default="dev")
    parser.add_argument("--workers", type=int, action="append", choices=[0, 1, 16, 32])
    args = parser.parse_args()
    zstd = c.CDLL(str(args.dll.resolve()))

    def bind(name, result, *parameters):
        func = getattr(zstd, "ZSTD_" + name)
        func.restype = result
        func.argtypes = parameters
        return func

    ptr, size, num = c.c_void_p, c.c_size_t, c.c_int
    create = bind("createCCtx", ptr)
    free = bind("freeCCtx", size, ptr)
    configure = bind("CCtx_setParameter", size, ptr, num, num)
    bound = bind("compressBound", size, size)
    compress = bind("compress2", size, ptr, ptr, size, ptr, size)
    decompress = bind("decompress", size, ptr, size, ptr, size)
    is_error = bind("isError", c.c_uint, size)
    error_name = bind("getErrorName", c.c_char_p, size)

    def checked(value):
        if is_error(value):
            raise RuntimeError(error_name(value).decode())
        return value

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["file", "codec", "iteration", "bytes", "packed", "host_encode_ms", "host_decode_ms"])
    manifest = ROOT / "bench" / f"{args.corpus}-manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    for row in rows:
        name = row["name"]
        data = (ROOT / "data" / args.corpus / name).read_bytes()
        if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Input differs from the frozen manifest: {name}")
        source = c.c_char_p(data)
        output = c.create_string_buffer(bound(len(data)))
        restored = c.create_string_buffer(len(data))
        for workers in args.workers or [0, 1, 16, 32]:
            ctx = create()
            if not ctx:
                raise MemoryError("ZSTD_createCCtx")
            try:
                for parameter, value in [(100, 3), (201, 1), (400, workers)]:
                    checked(configure(ctx, parameter, value))
                for i in range(5):
                    start = time.perf_counter()
                    packed = checked(compress(ctx, output, len(output), source, len(data)))
                    encode_ms = (time.perf_counter() - start) * 1000
                    start = time.perf_counter()
                    count = checked(decompress(restored, len(restored), output, packed))
                    decode_ms = (time.perf_counter() - start) * 1000
                    if count != len(data) or restored.raw != data:
                        raise RuntimeError(f"Round trip failed: {name}, workers={workers}")
                    writer.writerow([name, f"zstd3-{workers}", i, len(data), packed,
                                     f"{encode_ms:.6f}", f"{decode_ms:.6f}"])
            finally:
                checked(free(ctx))


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
