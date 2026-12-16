import os

import pytest

import fulgur as fg


@pytest.mark.parametrize("level", ["fast", "balanced", "high", "max-ratio"])
@pytest.mark.parametrize("checked", [False, True])
def test_roundtrip(level, checked):
    raw = b"repeat" * 8192
    with fg.Encoder(level, backend="cpu") as enc:
        assert (enc.backend, enc.level, enc.closed) == ("cpu", level, False)
        for data in (b"", raw, bytearray(raw), memoryview(raw)):
            frame = enc.compress(data, checked=checked)
            info = fg.inspect(frame)
            assert info.checked == checked
            if level == "max-ratio":
                assert info.format == fg.FG_FORMAT_FBW and not info.size_known
            else:
                assert info.format == fg.FG_FORMAT_FULG and info.size_known
                assert info.decoded_size == len(data)
            assert fg.decompress(frame, len(data)) == data
            if data:
                with pytest.raises(fg.FulgurError) as error:
                    fg.decompress(frame, len(data) - 1)
                assert error.value.status == fg.FG_NO_SPACE
            buf = bytearray(fg.compress_bound(len(data), checked))
            n = enc.compress_into(data, buf, checked)
            out = bytearray(len(data))
            assert fg.decompress_into(memoryview(buf)[:n], out) == len(data)
            assert out == data
    assert enc.closed


@pytest.mark.parametrize("random", [False, True])
def test_large(random):
    size = 2**20 + 17
    raw = os.urandom(size) if random else b"x" * size
    buf = bytearray(fg.compress_bound(size, checked=True))
    n = fg.compress_into(raw, buf, backend="cpu", checked=True)
    assert fg.decompress(memoryview(buf)[:n]) == raw
    assert fg.decompress(fg.compress(raw, backend="cpu")) == raw


def test_numpy():
    np = pytest.importorskip("numpy")
    src = np.arange(8192, dtype=np.float32).reshape(128, 64)
    dst = np.empty_like(src)
    frame = fg.compress(src, backend="cpu")
    assert fg.decompress_into(frame, dst) == src.nbytes
    assert dst.tobytes() == src.tobytes()
    with pytest.raises((ValueError, BufferError)):
        fg.compress(src.T, backend="cpu")
