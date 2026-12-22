import os

import pytest

import fulgur as fg


@pytest.mark.parametrize("level", ["fast", "balanced", "high", "max-ratio", "extreme"])
@pytest.mark.parametrize("checked", [False, True])
def test_roundtrip(level, checked):
    raw = b"repeat" * 8192
    with fg.Encoder(level, backend="cpu") as enc:
        assert (enc.backend, enc.level, enc.closed) == ("cpu", level, False)
        for data in (b"", raw, bytearray(raw), memoryview(raw)):
            frame = enc.compress(data, checked=checked)
            info = fg.inspect(frame)
            assert info.checked == checked
            if level in ("max-ratio", "extreme"):
                assert info.version == (56 if level == "extreme" else 53)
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
    extreme = fg.compress_batch(raw, level="extreme", backend="cpu", checked=checked)
    assert all(fg.inspect(frame).version == 56 for frame in extreme)
    assert fg.decompress_batch(extreme) == raw
    frames[1] = fg.compress(raw[1], level="max-ratio", backend="cpu", checked=checked)
    assert fg.decompress_batch(frames) == raw
    with pytest.raises(fg.FulgurError) as err:
        fg.decompress_batch(frames[:2], max_output_size=5)
    assert err.value.status == fg.FG_NO_SPACE
    with pytest.raises(fg.FulgurError):
        fg.decompress_batch([frames[0], b"BAD!"])


def test_decoder_and_docstrings():
    raw = b"decoder context test " * 256
    frame = fg.compress(raw, backend="cpu", checked=True)
    with fg.Decoder() as dec:
        assert not dec.closed
        assert dec.decompress(frame, max_output_size=len(raw)) == raw
        out = bytearray(len(raw))
        assert dec.decompress_into(frame, out) == len(raw)
        assert out == raw
        assert dec.decompress_batch([frame, frame], max_output_size=len(raw)) == [raw, raw]
        dec.trim()
        assert dec.decompress_batch([frame] * 8, max_output_size=len(raw)) == [raw] * 8
    assert dec.closed
    with pytest.raises(RuntimeError):
        dec.decompress(frame)
    with pytest.raises(RuntimeError):
        dec.trim()
    with pytest.raises(RuntimeError):
        dec.__enter__()
    with fg.Encoder(level="high", backend="cpu") as enc:
        f1 = enc.compress(raw)
        enc.trim()
        assert enc.compress(raw) == f1
    # One-shot encoder cache + explicit clear_cache()
    assert fg.decompress(fg.compress(raw, level="high", backend="cpu")) == raw
    fg.clear_cache()
    assert fg.decompress(fg.compress(raw, level="high", backend="cpu")) == raw
    fg.clear_cache()
    for obj in (fg.compress, fg.decompress, fg.compress_batch, fg.decompress_batch,
                fg.clear_cache, fg.Encoder, fg.Decoder, fg.CudaEncoder, fg.CudaDecoder):
        assert obj.__doc__


def test_cpu_high_periodic_and_small_auto():
    periodic = (b"abcdefgh0123456789" * ((1 << 20) // 18 + 1))[: 1 << 20]
    packed = fg.compress(periodic, level="high", backend="cpu")
    assert len(packed) < len(periodic) // 50
    assert fg.decompress(packed) == periodic
    zeros = b"\x00" * 65536
    small = fg.compress(zeros, level="balanced", backend="auto")
    assert len(small) < 256
    assert fg.decompress(small) == zeros
