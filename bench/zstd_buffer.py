"""Verified warm buffer comparison with checksums and reusable encoder contexts."""
import argparse
import ctypes as c
from contextlib import contextmanager, ExitStack
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def fulgur_codec(path, preset):
    lib = c.CDLL(str(path.resolve()))
    ptr, size, num = c.c_void_p, c.c_size_t, c.c_int

    def bind(name, result, *parameters):
        func = getattr(lib, 'fg_' + name)
        func.restype = result
        func.argtypes = parameters
        return func

    create = bind("encoder_create_with_backend", num, c.POINTER(ptr), num, num, num)
    destroy = bind("encoder_destroy", None, ptr)
    bound = bind("compress_bound", size, size)
    compress = bind("compress", num, ptr, ptr, size, ptr, size, c.POINTER(size))
    decompress = bind("decompress", num, ptr, size, ptr, size, c.POINTER(size))
    status_string = bind("status_string", c.c_char_p, num)

    def checked(status):
        if status:
            raise RuntimeError(status_string(status).decode())

    written = size()
    encoder = ptr()
    checked(create(c.byref(encoder), {"fast": 1, "balanced": 2, "high": 3}[preset], 2, -1))

    def encode(output, source, length):
        checked(compress(encoder, source, length, output, len(output), c.byref(written)))
        return written.value

    def decode(restored, output, packed):
        checked(decompress(output, packed, restored, len(restored), c.byref(written)))
        return written.value

    try:
        yield f"fulgur-cpu-{preset}", bound, encode, decode
    finally:
        destroy(encoder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dll", type=Path, default=ROOT / "build/deps/zstd-mt/lib/zstd.dll",
                        help="multithreaded Zstandard DLL")
    parser.add_argument("--corpus", choices=["dev", "real-dev", "real-extended", "real-specialized",
                                             "real-general-v1-dev", "real-general-v2-dev"],
                        default="dev")
    parser.add_argument("--workers", type=int, action="append", choices=[0, 1, 16, 32])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--case", action="append", help="manifest filename to include")
    parser.add_argument("--fulgur", type=Path, help="shared Fulgur library for forced CPU comparison")
    parser.add_argument("--preset", choices=["fast", "balanced", "high"], default="high")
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

    @contextmanager
    def zstd_codec(workers):
        ctx = create()
        if not ctx:
            raise MemoryError("ZSTD_createCCtx")
        try:
            for parameter, value in [(100, 3), (201, 1), (400, workers)]:
                checked(configure(ctx, parameter, value))

            def encode(output, source, length):
                return checked(compress(ctx, output, len(output), source, length))

            def decode(restored, output, packed):
                return checked(decompress(restored, len(restored), output, packed))

            yield f"zstd3-{workers}", bound, encode, decode
        finally:
            checked(free(ctx))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["file", "codec", "iteration", "bytes", "packed", "host_encode_ms", "host_decode_ms"])
    manifest = ROOT / "bench" / f"{args.corpus}-manifest.json"
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    unknown = set(args.case or []) - {row["name"] for row in rows}
    if unknown:
        parser.error(f"unknown manifest files: {', '.join(sorted(unknown))}")
    data_root = args.data_root or ROOT / "data" / args.corpus
    for row in rows:
        name = row["name"]
        if args.case and name not in args.case:
            continue
        data = (data_root / name).read_bytes()
        if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Input differs from the frozen manifest: {name}")
        source = c.c_char_p(data)
        restored = c.create_string_buffer(len(data))
        with ExitStack() as stack:
            codecs = [stack.enter_context(zstd_codec(workers))
                      for workers in args.workers or [0, 1, 16, 32]]
            if args.fulgur:
                codecs.append(stack.enter_context(fulgur_codec(args.fulgur, args.preset)))
            output = c.create_string_buffer(max(codec[1](len(data)) for codec in codecs))
            for i in range(5):
                for offset in range(len(codecs)):
                    label, _, encode, decode = codecs[(offset + i) % len(codecs)]
                    start = time.perf_counter()
                    packed = encode(output, source, len(data))
                    encode_ms = (time.perf_counter() - start) * 1000
                    start = time.perf_counter()
                    count = decode(restored, output, packed)
                    decode_ms = (time.perf_counter() - start) * 1000
                    if count != len(data) or restored.raw != data:
                        raise RuntimeError(f"Round trip failed: {name}, {label}")
                    writer.writerow([name, label, i, len(data), packed,
                                     f"{encode_ms:.6f}", f"{decode_ms:.6f}"])


if __name__ == "__main__":
    from exclusive import entrypoint

    entrypoint(main)
