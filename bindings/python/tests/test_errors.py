from concurrent.futures import ThreadPoolExecutor
from threading import Event
import sys

import pytest

import fulgur as fg


@pytest.mark.parametrize("level", ["high", "extreme"])
def test_integrity(level):
    frame = fg.compress(b"payload" * 100, level=level, checked=True, backend="cpu")
    for bad in (b"invalid!", frame[:-1], frame[:10] + bytes([frame[10] ^ 1]) + frame[11:]):
        for fn in (fg.inspect, fg.decompress):
            with pytest.raises(fg.FulgurError) as error:
                fn(bad)
            assert isinstance(error.value.status, int) and error.value.status != fg.FG_OK


def test_capacity():
    raw = b"abc" * 100
    frame = fg.compress(raw, backend="cpu")
    for fn, data in ((fg.compress_into, raw), (fg.decompress_into, frame)):
        with pytest.raises(fg.FulgurError) as error:
            fn(data, bytearray(1))
        assert error.value.status == fg.FG_NO_SPACE
    with pytest.raises(fg.FulgurError) as error:
        fg.decompress(frame, max_output_size=0)
    assert error.value.status == fg.FG_NO_SPACE


def test_buffers():
    buf = memoryview(bytearray(2048))
    for fn in (fg.compress_into, fg.decompress_into):
        with pytest.raises(ValueError, match="overlap"):
            fn(buf[:100], buf[99:])
        with pytest.raises((TypeError, BufferError)):
            fn(b"input", b"readonly")
        with pytest.raises(BufferError):
            fn(b"input", buf[::2])
    for fn in (fg.compress, fg.decompress, fg.inspect):
        with pytest.raises(BufferError):
            fn(buf[::2])


@pytest.mark.parametrize("opts", [dict(level="other"), dict(level="balanced"),
                                  dict(level="max-ratio"), dict(backend="other"),
                                  dict(device=-2), dict(backend="cpu", device=0)])
def test_invalid(opts):
    for fn in (fg.Encoder, lambda **kw: fg.compress(b"x", **kw)):
        with pytest.raises(ValueError):
            fn(**opts)


def test_closed():
    enc = fg.Encoder(backend="cpu")
    enc.close()
    enc.close()
    with pytest.raises(RuntimeError):
        enc.compress(b"")
    with pytest.raises(RuntimeError):
        enc.__enter__()


@pytest.mark.parametrize("level", ["extreme"])
def test_cuda_fbw_error_hint(level):
    if fg.features().cuda and not fg.features().cuda_extreme:
        with pytest.raises(fg.FulgurError, match="FULGUR_BWT=ON") as err:
            fg.compress(b"x" * 1024, level=level, backend="cuda")
        assert err.value.status == fg.FG_UNSUPPORTED
        with pytest.raises(fg.FulgurError, match="FULGUR_BWT=ON") as err2:
            fg.Encoder(level, backend="cuda")
        assert err2.value.status == fg.FG_UNSUPPORTED


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs Python buffer exporters")
def test_shared_encoder():
    started, resume = Event(), Event()

    class Blocked:
        def __buffer__(self, flags):
            started.set()
            assert resume.wait(5)
            return memoryview(b"payload")

    with fg.Encoder(backend="cpu") as enc, ThreadPoolExecutor(1) as pool:
        result = pool.submit(enc.compress, Blocked())
        try:
            assert started.wait(5)
            with pytest.raises(RuntimeError):
                enc.compress(b"")
            with pytest.raises(RuntimeError):
                enc.close()
        finally:
            resume.set()
        assert fg.decompress(result.result()) == b"payload"
