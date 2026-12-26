"""CUDA runtime tests without an array library."""

import ctypes as ct
from ctypes.util import find_library
from types import SimpleNamespace
from contextlib import ExitStack

import pytest

import fulgur as fg


def test_cpu_only():
    if not fg.features().cuda_device_api:
        for factory in (fg.CudaEncoder, fg.CudaDecoder):
            with pytest.raises(fg.FulgurError) as error:
                factory()
            assert error.value.status == fg.FG_UNSUPPORTED


def check(status):
    assert status == 0, f"CUDA runtime error {status}"


@pytest.fixture(scope="module")
def runtime():
    if not fg.features().cuda_device_api:
        pytest.skip("CUDA device API unavailable")
    for name in (find_library("cudart"), "libcudart.so", "libcudart.so.13",
                 "libcudart.so.12", "cudart64_13.dll", "cudart64_12.dll"):
        if name:
            try:
                rt = ct.CDLL(name)
                break
            except OSError:
                pass
    else:
        pytest.skip("shared CUDA runtime unavailable")
    ptr = ct.c_void_p
    rt.cudaGetDeviceCount.argtypes = [ct.POINTER(ct.c_int)]
    rt.cudaMalloc.argtypes = [ct.POINTER(ptr), ct.c_size_t]
    rt.cudaFree.argtypes = [ptr]
    rt.cudaMemcpy.argtypes = [ptr, ptr, ct.c_size_t, ct.c_int]
    rt.cudaStreamCreate.argtypes = [ct.POINTER(ptr)]
    rt.cudaStreamDestroy.argtypes = [ptr]
    count = ct.c_int()
    if rt.cudaGetDeviceCount(ct.byref(count)) or not count.value:
        pytest.skip("no usable CUDA device")
    return rt


class Buffer:
    def __init__(self, rt, stack, size):
        self.rt = rt
        self.size = size
        self.ptr = ct.c_void_p()
        check(rt.cudaMalloc(ct.byref(self.ptr), size))
        stack.callback(lambda: check(rt.cudaFree(self.ptr)))
        self.__cuda_array_interface__ = dict(
            version=3, data=(self.ptr.value, False), shape=(size,), typestr="|u1"
        )

    def view(self, **changes):
        return SimpleNamespace(__cuda_array_interface__={
            **self.__cuda_array_interface__, **changes
        })

    def put(self, data):
        assert len(data) <= self.size
        check(self.rt.cudaMemcpy(self.ptr, data, len(data), 1))

    def get(self, size):
        assert size <= self.size
        out = ct.create_string_buffer(size)
        check(self.rt.cudaMemcpy(out, self.ptr, size, 2))
        return out.raw


@pytest.fixture
def alloc(runtime):
    with ExitStack() as stack:
        yield lambda n: Buffer(runtime, stack, n)


@pytest.mark.parametrize("mode", ["sync", "explicit", "inferred"])
def test_roundtrip(runtime, alloc, mode):
    data = b"device payload" * 16384
    src = alloc(len(data))
    src.put(data)
    packed = alloc(fg.compress_bound(len(data)))
    dst = alloc(len(data))
    with ExitStack() as stack:
        handle = ct.c_void_p()
        if mode != "sync":
            check(runtime.cudaStreamCreate(ct.byref(handle)))
            stack.callback(lambda: check(runtime.cudaStreamDestroy(handle)))
        if mode == "inferred":
            packed.__cuda_array_interface__["stream"] = handle.value
        stream = handle.value if mode == "explicit" else None
        enc = stack.enter_context(fg.CudaEncoder("lz", queues=2))
        dec = stack.enter_context(fg.CudaDecoder())
        assert enc.device == dec.device == 0
        assert enc.queues == 2 and enc.level == "lz"
        n = enc.compress_into(src, packed, stream)
        assert fg.decompress(packed.get(n)) == data
        frame = packed.view(shape=(n,))
        assert dec.decompress_into(frame, dst, stream) == len(data)
        assert dst.get(len(data)) == data
        assert enc.trim() is None
        assert dec.trim() is None
        n = enc.compress_into(src, packed, stream)
        frame = packed.view(shape=(n,))
        assert dec.decompress_into(frame, dst, stream) == len(data)
        assert dst.get(len(data)) == data
        packed.put(b"BAD!")
        with pytest.raises(fg.FulgurError):
            dec.decompress_into(frame, dst, stream)
    assert enc.closed and dec.closed
    for ctx in (enc, dec):
        with pytest.raises(RuntimeError):
            ctx.trim()


def test_cpu_frame(alloc):
    data = b"a long repeating sequence" * 8192
    frame = fg.compress(data, "lz", "cpu")
    src = alloc(len(frame))
    src.put(frame)
    dst = alloc(len(data))
    with fg.CudaDecoder() as dec:
        assert dec.last_backend == "none"
        assert dec.decompress_host(frame, len(data)) == data
        assert dec.last_backend in ("cuda", "cpu")
        host = bytearray(len(data))
        assert dec.decompress_host_into(frame, host) == len(data)
        assert host == data
        assert dec.decompress_into(src, dst) == len(data)
        assert dst.get(len(data)) == data
        fbw = fg.compress(data, "extreme", "cpu", checked=True)
        assert dec.decompress_host(fbw) == data
        assert dec.last_backend == "cpu"
        with pytest.raises(fg.FulgurError):
            dec.decompress_host(fbw, len(data) - 1)
        assert dec.last_backend == "none"


def test_validation(alloc):
    n = 256
    src = alloc(n)
    dst = alloc(fg.compress_bound(n) + 4)
    host = ct.create_string_buffer(n + 16)
    address = (ct.addressof(host) + 15) & ~15
    with fg.CudaEncoder() as enc, fg.CudaDecoder() as dec:
        for fn in (enc.compress_into, dec.decompress_into):
            for output in (
                dst.view(data=(dst.ptr.value, True)),
                dst.view(data=(dst.ptr.value + 1, False), shape=(dst.size - 1,)),
            ):
                with pytest.raises(ValueError):
                    fn(src, output)
            with pytest.raises(ValueError, match="overlap"):
                fn(dst.view(shape=(n,)), dst.view(data=(dst.ptr.value + 4, False),
                                                  shape=(dst.size - 4,)))
            with pytest.raises(ValueError, match="memory"):
                fn(src.view(data=(address, False)), dst)
            for bad in (-1, 1, 2):
                with pytest.raises(ValueError):
                    fn(src, dst, bad)
        with pytest.raises(ValueError, match="16-byte"):
            enc.compress_into(src.view(data=(src.ptr.value + 1, False), shape=(n - 1,)), dst)
        for fields in (dict(version=1), dict(mask=1), dict(shape=(-1,)), dict(shape=[n]),
                       dict(typestr="|O8"), dict(typestr="|S1"), dict(typestr="<f3"),
                       dict(data=(src.ptr.value, 0)), dict(strides=(2,))):
            with pytest.raises(ValueError):
                enc.compress_into(src.view(**fields), dst)
        with pytest.raises(OverflowError):
            enc.compress_into(src.view(shape=(2**62, 8)), dst)
        with pytest.raises(fg.FulgurError) as error:
            enc.compress_into(src, alloc(1))
        assert error.value.status == fg.FG_NO_SPACE


@pytest.mark.parametrize("level", ["lz", "fast", "high"])
def test_batch_roundtrip(runtime, alloc, level):
    payloads = [
        b"batch chunk zero " * 128,
        b"second chunk with varied bytes " * 512,
        bytes((i * 37) & 255 for i in range(65536)),
        b"A" * 4096,
        b"",
    ]
    srcs = []
    packed = []
    dsts = []
    for data in payloads:
        s = alloc(max(len(data), 16))
        if data:
            s.put(data)
        srcs.append(s.view(shape=(len(data),)))
        packed.append(alloc(fg.compress_bound(len(data)) + 64))
        dsts.append(alloc(max(len(data), 16)))

    handle = ct.c_void_p()
    check(runtime.cudaStreamCreate(ct.byref(handle)))
    try:
        with fg.CudaEncoder(level, queues=2) as enc, fg.CudaDecoder() as dec:
            assert enc.compress_batch_into([], [], stream=handle.value) == []
            assert dec.decompress_batch_into([], [], stream=handle.value) == []
            max_chunk = max(len(p) for p in payloads)
            comp_sizes = enc.compress_batch_into(
                srcs, packed, stream=handle.value, max_chunk_bytes=max_chunk
            )
            assert len(comp_sizes) == len(payloads)
            frames = []
            for i, (data, n) in enumerate(zip(payloads, comp_sizes)):
                raw_frame = packed[i].get(n)
                assert fg.decompress(raw_frame) == data
                frames.append(packed[i].view(shape=(n,)))

            dec_sizes = dec.decompress_batch_into(
                frames,
                dsts,
                stream=handle.value,
                lz_only=(level == "lz"),
                max_chunk_bytes=max_chunk,
            )
            assert dec_sizes == [len(p) for p in payloads]
            for i, data in enumerate(payloads):
                assert dsts[i].get(len(data)) == data

            # Validation: mismatched lengths, negative max_chunk_bytes, cross-item aliases, mutating list, corrupt frame
            with pytest.raises(ValueError):
                enc.compress_batch_into(srcs[:2], packed[:1])
            with pytest.raises(ValueError):
                enc.compress_batch_into(srcs, packed, max_chunk_bytes=-1)
            # Duplicate destination across batch items (I10)
            with pytest.raises(ValueError, match="overlap"):
                enc.compress_batch_into([srcs[0], srcs[1]], [packed[0], packed[0]])
            # Cross-item source/destination alias (I10)
            with pytest.raises(ValueError, match="overlap"):
                enc.compress_batch_into([srcs[0], srcs[1]], [srcs[1], packed[1]])
            # Mutating input list inside __cuda_array_interface__ must not crash (B3)
            mut_dsts = [packed[0], packed[1]]

            class MutatingExporter:
                def __init__(self, inner):
                    self._inner = inner

                @property
                def __cuda_array_interface__(self):
                    mut_dsts.clear()
                    return self._inner.__cuda_array_interface__

            mut_lens = enc.compress_batch_into([MutatingExporter(srcs[0]), srcs[1]], mut_dsts, stream=handle.value)
            assert len(mut_lens) == 2 and all(x > 0 for x in mut_lens)
            packed[1].put(b"BAD!")
            with pytest.raises(fg.FulgurError):
                dec.decompress_batch_into(frames, dsts, lz_only=(level == "lz"))
        with pytest.raises(RuntimeError):
            enc.compress_batch_into([], [])
    finally:
        check(runtime.cudaStreamDestroy(handle))


def test_device_preservation(runtime):
    runtime.cudaGetDevice.argtypes = [ct.POINTER(ct.c_int)]
    runtime.cudaSetDevice.argtypes = [ct.c_int]

    def current():
        device = ct.c_int()
        check(runtime.cudaGetDevice(ct.byref(device)))
        return device.value

    count = ct.c_int()
    check(runtime.cudaGetDeviceCount(ct.byref(count)))
    if count.value < 2:
        pytest.skip("requires a second CUDA device")
    original = current()
    other = (original + 1) % count.value
    raw = b"device selection" * 4096
    with ExitStack() as stack:
        try:
            check(runtime.cudaSetDevice(other))
            src = Buffer(runtime, stack, len(raw))
            src.put(raw)
            packed = Buffer(runtime, stack, fg.compress_bound(len(raw)))
            dst = Buffer(runtime, stack, len(raw))
            check(runtime.cudaSetDevice(original))
            with fg.CudaEncoder("lz", other) as enc, fg.CudaDecoder(other) as dec:
                assert current() == original
                n = enc.compress_into(src, packed)
                assert current() == original
                assert dec.decompress_into(packed.view(shape=(n,)), dst) == len(raw)
                assert current() == original
            assert current() == original
            check(runtime.cudaSetDevice(other))
            assert dst.get(len(raw)) == raw
        finally:
            try:
                check(runtime.cudaSetDevice(other))
                stack.close()
            finally:
                check(runtime.cudaSetDevice(original))
