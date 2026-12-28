"""Streaming, file-like open(), resource controls, and error detail tests."""

import io
import pytest

import fulgur as fg


@pytest.mark.parametrize("level", ["lz", "fast", "high", "extreme"])
@pytest.mark.parametrize("checked", [False, True])
def test_open_binary_roundtrip(tmp_path, level, checked):
    payload = (b"fulgur streaming line 0123456789\n" * 4096) + bytes(range(256)) * 64
    path = tmp_path / f"sample_{level}_{int(checked)}.fg"
    with fg.open(path, "wb", level=level, backend="cpu", checked=checked) as out:
        for i in range(0, len(payload), 13107):
            out.write(payload[i : i + 13107])
    info = fg.inspect(path.read_bytes())
    assert info.checked == checked
    with fg.open(path, "rb") as inp:
        restored = inp.read()
    assert restored == payload


def test_open_text_roundtrip(tmp_path):
    lines = [f"row {i}: café — αβγ\n" for i in range(500)]
    path = tmp_path / "text.fg"
    with fg.open(path, "wt", level="fast", backend="cpu", encoding="utf-8") as out:
        out.writelines(lines)
    with fg.open(path, "rt", encoding="utf-8") as inp:
        assert inp.readlines() == lines


def test_open_fileobj_and_early_close():
    payload = b"compressible block " * 200000  # ~3.8 MB
    sink = io.BytesIO()
    with fg.open(sink, "wb", level="fast", backend="cpu", checked=True) as out:
        out.write(payload)
    assert not sink.closed
    sink.seek(0)
    with fg.open(sink, "rb") as inp:
        prefix = inp.read(64)
        assert prefix == payload[:64]
    # Early close must not hang or close caller-owned BytesIO
    assert not sink.closed


def test_open_corrupt_raises(tmp_path):
    path = tmp_path / "bad.fg"
    path.write_bytes(b"NOT_A_FULGUR_STREAM" * 16)
    with pytest.raises(fg.FulgurError) as exc:
        with fg.open(path, "rb") as inp:
            inp.read()
    assert exc.value.status != fg.FG_OK


def test_open_mode_validation(tmp_path):
    path = tmp_path / "m.fg"
    for bad in ("r+b", "rtb", "a", "ab", "at"):
        with pytest.raises(ValueError):
            fg.open(path, bad)
    assert not path.exists()
    with pytest.raises(ValueError):
        fg.open(path, "rb", encoding="utf-8")

    # Invalid level/backend/device must fail BEFORE creating or truncating disk files.
    existing = tmp_path / "keep.fg"
    existing.write_bytes(b"original-bytes")
    for kwargs in (
        dict(level="bogus"),
        dict(level="balanced"),
        dict(level="max-ratio"),
        dict(backend="bogus"),
        dict(backend="cpu", device=0),
        dict(backend="cuda", device=-2),
    ):
        with pytest.raises(ValueError):
            fg.open(existing, "wb", **kwargs)
        assert existing.read_bytes() == b"original-bytes"
        with pytest.raises(ValueError):
            fg.open(path, "wb", **kwargs)
        assert not path.exists()

    # TextIOWrapper argument error must close underlying FulgurFile cleanly (no thread leak).
    import threading
    before = threading.active_count()
    with pytest.raises(ValueError):
        fg.open(tmp_path / "bad_nl.fg", "wt", level="fast", backend="cpu", newline="invalid")
    assert threading.active_count() <= before


def test_stream_callback_retained_slice_is_safe():
    payload = b"retain slice ownership test " * 20000
    saved = []

    def saving_writer(chunk):
        saved.append(memoryview(chunk)[:])
        return len(chunk)

    fg.compress_stream(io.BytesIO(payload), saving_writer, level="fast", backend="cpu")
    compressed = b"".join(bytes(v) for v in saved)
    assert fg.decompress(compressed) == payload


def test_stream_writer_invalid_return_rejected():
    payload = b"writer return validation " * 1000
    frame = fg.compress(payload, level="fast", backend="cpu")

    for bad_ret in (False, True, "bad", object()):
        with pytest.raises(TypeError):
            fg.decompress_stream(io.BytesIO(frame), lambda _chunk, r=bad_ret: r)

    class NonBlockingSink:
        def write(self, _chunk):
            return None

    with pytest.raises(BlockingIOError):
        fg.decompress_stream(io.BytesIO(frame), NonBlockingSink())


def test_writer_sticky_error_state():
    class DiskFullSink:
        def write(self, _chunk):
            raise OSError("simulated disk full")

    raw = fg.FulgurFile(DiskFullSink(), "wb", level="fast", backend="cpu")
    # Trigger worker failure and wait for it to fail
    first_err = None
    for _ in range(16):
        try:
            raw.write(b"x" * 262144)
        except OSError as exc:
            first_err = exc
            break
    # Even if queue wasn't full yet, close or a subsequent write must see the sticky error
    if first_err is not None:
        with pytest.raises(OSError, match="simulated disk full"):
            raw.write(b"more data")
    with pytest.raises(OSError, match="simulated disk full"):
        raw.close()


def test_stream_callbacks_and_short_writes():
    payload = b"alpha beta gamma delta " * 20000
    src = io.BytesIO(payload)
    chunks: list[bytes] = []

    def short_writer(mv):
        # Write at most 4096 bytes per call to exercise partial-write looping
        take = min(len(mv), 4096)
        chunks.append(bytes(mv[:take]))
        return take

    fg.compress_stream(src, short_writer, level="fast", backend="cpu", checked=True)
    compressed = b"".join(chunks)
    assert fg.decompress(compressed) == payload

    restored = io.BytesIO()
    with fg.Decoder() as dec:
        dec.decompress_stream(io.BytesIO(compressed), restored, pipelined=True)
    assert restored.getvalue() == payload

    if fg.features().cuda_device_api:
        restored_gpu = io.BytesIO()
        try:
            with fg.CudaDecoder() as cdec:
                cdec.decompress_stream(io.BytesIO(compressed), restored_gpu)
            assert restored_gpu.getvalue() == payload
        except fg.FulgurError:
            pass


def test_stream_callback_exception_propagation():
    class Boom(RuntimeError):
        pass

    def bad_reader(_n):
        raise Boom("read boom")

    with pytest.raises(Boom, match="read boom"):
        fg.compress_stream(bad_reader, io.BytesIO(), level="fast", backend="cpu")

    frame = fg.compress(b"hello" * 1000, level="fast", backend="cpu")

    def bad_writer(_mv):
        raise Boom("write boom")

    with pytest.raises(Boom, match="write boom"):
        fg.decompress_stream(io.BytesIO(frame), bad_writer)


def test_resource_controls_and_error_detail():
    old_threads = fg.get_thread_limit()
    old_mem = fg.get_decode_memory_limit()
    old_vram = fg.get_vram_limit()
    try:
        fg.set_thread_limit(2)
        assert fg.get_thread_limit() == 2
        fg.set_decode_memory_limit(128 << 20)
        assert fg.get_decode_memory_limit() == (128 << 20)
        fg.set_vram_limit(512 << 20)
        assert fg.get_vram_limit() == (512 << 20)

        # Round-trip under explicit limits
        raw = b"resource control payload " * 10000
        packed = fg.compress(raw, level="fast", backend="cpu")
        assert fg.decompress(packed) == raw

        with pytest.raises(fg.FulgurError) as exc:
            fg.set_thread_limit(999)
        assert exc.value.status == fg.FG_INVALID_ARGUMENT
        assert isinstance(exc.value.detail, str) and exc.value.detail
    finally:
        fg.set_thread_limit(old_threads)
        fg.set_decode_memory_limit(old_mem)
        fg.set_vram_limit(old_vram)
