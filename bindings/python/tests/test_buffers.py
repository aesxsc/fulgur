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


@pytest.mark.parametrize("checked", [False, True])
def test_batch(checked):
    raw = [b"", bytearray(b"sample"), memoryview(b"abc" * 10000)] * 9
    assert fg.compress_batch([]) == fg.decompress_batch([]) == []
    frames = fg.compress_batch(iter(raw), backend="cpu", checked=checked)
    assert all(fg.inspect(frame).checked == checked for frame in frames)
    assert fg.decompress_batch(frames, max_output_size=30000) == raw
    with pytest.raises(fg.FulgurError) as err:
        fg.decompress_batch(frames, max_output_size=29999)
    assert err.value.status == fg.FG_NO_SPACE
    with fg.Encoder("fast", backend="cpu") as enc:
        with pytest.raises(TypeError):
            enc.compress_batch([b"first", None])
        packed = enc.compress_batch(raw, checked=checked)
        assert all(fg.inspect(frame).checked == checked for frame in packed)
        assert fg.decompress_batch(packed) == raw
        assert fg.decompress_batch(enc.compress_batch([b"x"] * 257)) == [b"x"] * 257
    with pytest.raises(RuntimeError):
        enc.compress_batch([])
    frames[1] = fg.compress(raw[1], level="max-ratio", backend="cpu", checked=checked)
    assert fg.decompress_batch(frames) == raw
    with pytest.raises(fg.FulgurError) as err:
        fg.decompress_batch(frames[:2], max_output_size=5)
    assert err.value.status == fg.FG_NO_SPACE
    with pytest.raises(fg.FulgurError):
        fg.decompress_batch([frames[0], b"BAD!"])
