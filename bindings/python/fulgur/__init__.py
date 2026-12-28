"""Lossless compression for host and CUDA buffers."""

from __future__ import annotations

import atexit as _atexit
import builtins as _builtins
from dataclasses import dataclass as _dataclass
import io as _io
import os as _os
import queue as _queue
import sys as _sys
import threading as _threading

_DLL_HANDLES: list[object] = []
if _sys.platform == "win32" and hasattr(_os, "add_dll_directory"):
    _dll_dirs: list[str] = [_os.path.dirname(__file__)]
    _cuda_path = _os.environ.get("CUDA_PATH")
    if _cuda_path:
        _dll_dirs.extend([_os.path.join(_cuda_path, "bin", "x64"), _os.path.join(_cuda_path, "bin")])
    for _d in _dll_dirs:
        if _d and _os.path.isdir(_d):
            try:
                _DLL_HANDLES.append(_os.add_dll_directory(_d))
            except OSError:
                pass

from . import _fulgur
from ._fulgur import (
    __version__,
    FulgurError,
    Encoder,
    Decoder,
    CudaEncoder,
    CudaDecoder,
    build_features,
    compress_bound,
    decompress,
    decompress_batch,
    decompress_into,
    decompress_stream,
    set_thread_limit,
    get_thread_limit,
    set_decode_memory_limit,
    get_decode_memory_limit,
    set_vram_limit,
    get_vram_limit,
    FG_BACKEND_AUTO,
    FG_BACKEND_CPU,
    FG_BACKEND_CUDA,
    FG_BACKEND_NONE,
    FG_BAD_DATA,
    FG_DEFAULT,
    FG_LZ,
    FG_FAST,
    FG_FEATURE_CUDA,
    FG_FEATURE_CUDA_DEVICE_API,
    FG_FEATURE_CUDA_EXTREME,
    FG_FORMAT_FBW,
    FG_FORMAT_FGAR,
    FG_FORMAT_FULG,
    FG_FORMAT_UNKNOWN,
    FG_FRAME_CHECKED,
    FG_FRAME_SIZE_KNOWN,
    FG_GPU_ERROR,
    FG_HIGH,
    FG_INVALID_ARGUMENT,
    FG_IO_ERROR,
    FG_EXTREME,
    FG_NO_MEMORY,
    FG_NO_SPACE,
    FG_OK,
    FG_UNSUPPORTED,
)

__all__ = [
    "__version__",
    "FulgurError",
    "Encoder",
    "Decoder",
    "CudaEncoder",
    "CudaDecoder",
    "build_features",
    "compress_bound",
    "compress",
    "compress_batch",
    "compress_into",
    "compress_stream",
    "decompress",
    "decompress_batch",
    "decompress_into",
    "decompress_stream",
    "set_thread_limit",
    "get_thread_limit",
    "set_decode_memory_limit",
    "get_decode_memory_limit",
    "set_vram_limit",
    "get_vram_limit",
    "open",
    "FulgurFile",
    "clear_cache",
    "FG_BACKEND_AUTO",
    "FG_BACKEND_CPU",
    "FG_BACKEND_CUDA",
    "FG_BACKEND_NONE",
    "FG_BAD_DATA",
    "FG_DEFAULT",
    "FG_LZ",
    "FG_FAST",
    "FG_FEATURE_CUDA",
    "FG_FEATURE_CUDA_DEVICE_API",
    "FG_FEATURE_CUDA_EXTREME",
    "FG_FORMAT_FBW",
    "FG_FORMAT_FGAR",
    "FG_FORMAT_FULG",
    "FG_FORMAT_UNKNOWN",
    "FG_FRAME_CHECKED",
    "FG_FRAME_SIZE_KNOWN",
    "FG_GPU_ERROR",
    "FG_HIGH",
    "FG_INVALID_ARGUMENT",
    "FG_IO_ERROR",
    "FG_EXTREME",
    "FG_NO_MEMORY",
    "FG_NO_SPACE",
    "FG_OK",
    "FG_UNSUPPORTED",
    "FrameInfo",
    "BuildFeatures",
    "inspect",
    "features",
]

_AUTO_SMALL_BYTES = 256 << 10
_CACHE_LOCK = _threading.Lock()
_ENCODER_POOL: dict[tuple[str, str, int], list[Encoder]] = {}
_FORK_ORPHANS: list[object] = []
_CACHE_MAX_PER_KEY = 2
_CACHE_MAX_KEYS = 6


def clear_cache() -> None:
    """Release all cached one-shot Encoder contexts and their GPU/host workspaces."""
    with _CACHE_LOCK:
        pools = list(_ENCODER_POOL.values())
        _ENCODER_POOL.clear()
    for encoders in pools:
        for enc in encoders:
            try:
                enc.close()
            except Exception:
                pass


def _lock_cache_before_fork() -> None:
    _CACHE_LOCK.acquire()


def _unlock_cache_after_parent() -> None:
    _CACHE_LOCK.release()


def _reset_cache_in_child() -> None:
    # Never destroy inherited native/CUDA encoders or reuse an inherited lock
    # after fork(); detach old references so refcounts never hit zero in the
    # child and rebind fresh lock/pool state.
    global _CACHE_LOCK, _ENCODER_POOL
    if _ENCODER_POOL:
        _FORK_ORPHANS.append(_ENCODER_POOL)
    _CACHE_LOCK = _threading.Lock()
    _ENCODER_POOL = {}


_atexit.register(clear_cache)
if hasattr(_os, "register_at_fork"):
    _os.register_at_fork(
        before=_lock_cache_before_fork,
        after_in_parent=_unlock_cache_after_parent,
        after_in_child=_reset_cache_in_child,
    )


def _should_cache(level: str, backend: str, device: int) -> bool:
    return (
        isinstance(level, str)
        and level in ("lz", "fast", "high")
        and isinstance(backend, str)
        and backend in ("auto", "cpu", "cuda")
        and isinstance(device, int)
        and not isinstance(device, bool)
        and (backend == "cuda" or device == -1)
    )


def _acquire_encoder(level: str, backend: str, device: int) -> Encoder:
    key = (level, backend, device)
    with _CACHE_LOCK:
        bucket = _ENCODER_POOL.get(key)
        if bucket:
            return bucket.pop()
    return Encoder(level=level, backend=backend, device=device)


def _release_encoder(key: tuple[str, str, int], enc: Encoder) -> None:
    if enc.closed:
        return
    evicted: list[Encoder] = []
    with _CACHE_LOCK:
        bucket = _ENCODER_POOL.get(key)
        if bucket is None:
            while len(_ENCODER_POOL) >= _CACHE_MAX_KEYS:
                _, old_bucket = _ENCODER_POOL.popitem()
                evicted.extend(old_bucket)
            bucket = []
            _ENCODER_POOL[key] = bucket
        if len(bucket) < _CACHE_MAX_PER_KEY:
            bucket.append(enc)
        else:
            evicted.append(enc)
    for old in evicted:
        try:
            old.close()
        except Exception:
            pass


def _buffer_nbytes(obj: object) -> int | None:
    try:
        with memoryview(obj) as view:
            return view.nbytes
    except TypeError:
        return None


def _scalar_cache_key(
    data: object, level: str, backend: str, device: int
) -> tuple[str, str, int]:
    nbytes = _buffer_nbytes(data)
    eff_backend = "cpu" if (backend == "auto" and nbytes is not None and nbytes < _AUTO_SMALL_BYTES) else backend
    eff_device = -1 if eff_backend == "cpu" else device
    return (level, eff_backend, eff_device)


def compress(
    data: object,
    level: str = "high",
    backend: str = "auto",
    device: int = -1,
    checked: bool = False,
) -> bytes:
    """Compress a C-contiguous host buffer, transparently reusing warm encoders."""
    if not _should_cache(level, backend, device):
        return _fulgur.compress(data, level, backend, device, checked)
    key = _scalar_cache_key(data, level, backend, device)
    enc = _acquire_encoder(*key)
    try:
        return enc.compress(data, checked=checked)
    finally:
        _release_encoder(key, enc)


def compress_into(
    src: object,
    dst: object,
    level: str = "high",
    backend: str = "auto",
    device: int = -1,
    checked: bool = False,
) -> int:
    """Compress src into writable buffer dst and return bytes written."""
    if not _should_cache(level, backend, device):
        return _fulgur.compress_into(src, dst, level, backend, device, checked)
    key = _scalar_cache_key(src, level, backend, device)
    enc = _acquire_encoder(*key)
    try:
        return enc.compress_into(src, dst, checked=checked)
    finally:
        _release_encoder(key, enc)


def compress_batch(
    items: object,
    *,
    level: str = "high",
    backend: str = "auto",
    device: int = -1,
    checked: bool = False,
) -> list[bytes]:
    """Compress an iterable of C-contiguous host buffers in one batch."""
    if not _should_cache(level, backend, device):
        return _fulgur.compress_batch(
            items, level=level, backend=backend, device=device, checked=checked
        )
    if backend == "auto" and isinstance(items, (list, tuple)):
        total = 0
        known = True
        for item in items:
            sz = _buffer_nbytes(item)
            if sz is None:
                known = False
                break
            total += sz
            if total >= _AUTO_SMALL_BYTES:
                break
        eff_backend = "cpu" if (known and total < _AUTO_SMALL_BYTES) else "auto"
    else:
        eff_backend = backend
    eff_device = -1 if eff_backend == "cpu" else device
    enc = _acquire_encoder(level, eff_backend, eff_device)
    try:
        return enc.compress_batch(items, checked=checked)
    finally:
        _release_encoder((level, eff_backend, eff_device), enc)


@_dataclass(frozen=True)
class FrameInfo:
    """Metadata returned by inspect() for a Fulgur frame."""

    format: int
    version: int
    flags: int
    decoded_size: int
    record_count: int

    @property
    def checked(self) -> bool:
        """Whether the frame carries an FGIC whole-stream XXH3-128 checksum."""
        return bool(self.flags & FG_FRAME_CHECKED)

    @property
    def size_known(self) -> bool:
        """Whether decoded_size is known from frame headers before decoding."""
        return bool(self.flags & FG_FRAME_SIZE_KNOWN)


@_dataclass(frozen=True)
class BuildFeatures:
    """Compiled codec capabilities reported by features()."""

    cuda: bool
    cuda_device_api: bool
    cuda_extreme: bool


def inspect(data: object) -> FrameInfo:
    """Inspect framing and any outer checksum without decoding the payload."""
    return FrameInfo(**_fulgur.inspect(data))


def features() -> BuildFeatures:
    """Report compiled codec capabilities without probing the GPU."""
    bits = build_features()
    return BuildFeatures(
        bool(bits & FG_FEATURE_CUDA),
        bool(_fulgur._device_api and bits & FG_FEATURE_CUDA_DEVICE_API),
        bool(bits & FG_FEATURE_CUDA_EXTREME),
    )


def compress_stream(
    reader: object,
    writer: object,
    *,
    level: str = "high",
    backend: str = "auto",
    device: int = -1,
    checked: bool = False,
    pipelined: bool = True,
) -> None:
    """Stream-compress from a file-like reader/callable into a writer."""
    if _should_cache(level, backend, device):
        enc = _acquire_encoder(level, backend, device)
        try:
            enc.compress_stream(reader, writer, checked=checked, pipelined=pipelined)
        finally:
            _release_encoder((level, backend, device), enc)
        return
    with Encoder(level=level, backend=backend, device=device) as enc:
        enc.compress_stream(reader, writer, checked=checked, pipelined=pipelined)


class _StreamAbort(Exception):
    pass


class FulgurFile(_io.RawIOBase):
    """Streaming binary file-like object backed by Fulgur's C streaming codec.

    Supports bounded-memory reading ('rb') and writing ('wb', 'xb') over
    file paths or existing binary file objects.
    """

    def __init__(
        self,
        filename: object,
        mode: str = "rb",
        *,
        level: str = "high",
        backend: str = "auto",
        device: int = -1,
        checked: bool = False,
        pipelined: bool = True,
    ) -> None:
        super().__init__()
        if mode in ("r", "rb"):
            self._mode = "rb"
        elif mode in ("w", "wb", "x", "xb"):
            self._mode = mode if mode.endswith("b") else mode + "b"
        elif mode in ("a", "ab"):
            raise ValueError(
                f"append mode {mode!r} is not supported (Fulgur archives do not allow concatenated streams)"
            )
        else:
            raise ValueError(f"invalid mode: {mode!r}")

        if self._mode != "rb":
            if not isinstance(level, str):
                raise TypeError("level must be a str")
            if level == "balanced":
                raise ValueError(
                    "balanced was promoted to 'fast'; use level='fast' (or level='lz' for raw LZ)"
                )
            if level == "max-ratio":
                raise ValueError("max-ratio was retired; use level='extreme'")
            if level not in ("lz", "fast", "high", "extreme"):
                raise ValueError(f"unknown level: {level!r}")
            if not isinstance(backend, str):
                raise TypeError("backend must be a str")
            if backend not in ("auto", "cpu", "cuda"):
                raise ValueError(f"unknown backend: {backend!r}")
            if not isinstance(device, int) or isinstance(device, bool) or device < -1:
                raise ValueError(f"invalid CUDA device: {device!r}")
            if backend != "cuda" and device != -1:
                raise ValueError("device requires backend='cuda'")

        self._owns_raw = False
        if isinstance(filename, (str, bytes, _os.PathLike)):
            self._raw = _builtins.open(filename, self._mode)
            self._owns_raw = True
        else:
            self._raw = filename

        self._level = level
        self._backend = backend
        self._device = device
        self._checked = checked
        self._pipelined = pipelined
        self._queue: _queue.Queue[bytes | None] = _queue.Queue(maxsize=4)
        self._error: BaseException | None = None
        self._abort = _threading.Event()
        self._eof = False
        self._leftover = b""
        self._worker: _threading.Thread | None = None
        self._started = False
        self._closed = False

        if self._mode == "rb":
            self._start_reader()
        else:
            self._start_writer()

    def _start_reader(self) -> None:
        def _worker() -> None:
            def _write_cb(chunk: object) -> None:
                if self._abort.is_set():
                    raise _StreamAbort()
                data = bytes(chunk)
                while not self._abort.is_set():
                    try:
                        self._queue.put(data, timeout=0.05)
                        return
                    except _queue.Full:
                        continue
                raise _StreamAbort()

            try:
                decompress_stream(self._raw, _write_cb, pipelined=self._pipelined)
            except _StreamAbort:
                pass
            except BaseException as exc:
                self._error = exc
            finally:
                while True:
                    try:
                        self._queue.put(None, timeout=0.05)
                        break
                    except _queue.Full:
                        if self._abort.is_set():
                            try:
                                self._queue.get_nowait()
                            except _queue.Empty:
                                pass

        self._worker = _threading.Thread(target=_worker, daemon=True)
        self._worker.start()
        self._started = True

    def _start_writer(self) -> None:
        buf = bytearray()

        def _worker() -> None:
            def _read_cb(n: int) -> bytes:
                if self._abort.is_set():
                    raise _StreamAbort()
                while not buf:
                    item = self._queue.get()
                    if item is None:
                        return b""
                    buf.extend(item)
                take = min(n, len(buf))
                out = bytes(buf[:take])
                del buf[:take]
                return out

            try:
                compress_stream(
                    _read_cb,
                    self._raw,
                    level=self._level,
                    backend=self._backend,
                    device=self._device,
                    checked=self._checked,
                    pipelined=self._pipelined,
                )
            except _StreamAbort:
                pass
            except BaseException as exc:
                self._error = exc

        self._worker = _threading.Thread(target=_worker, daemon=True)
        self._worker.start()
        self._started = True

    def readable(self) -> bool:
        return self._mode == "rb"

    def writable(self) -> bool:
        return self._mode != "rb"

    def readinto(self, b: object) -> int:
        if self._closed:
            raise ValueError("I/O operation on closed file")
        if self._mode != "rb":
            raise _io.UnsupportedOperation("not readable")
        mv = memoryview(b).cast("B")
        cap = len(mv)
        if cap == 0:
            return 0
        if not self._leftover and not self._eof:
            item = self._queue.get()
            if item is None:
                self._eof = True
            else:
                self._leftover = item
        if self._leftover:
            take = min(cap, len(self._leftover))
            mv[:take] = self._leftover[:take]
            self._leftover = self._leftover[take:]
            return take
        if self._worker is not None:
            self._worker.join()
        if self._error is not None:
            raise self._error
        return 0

    def write(self, b: object) -> int:
        if self._closed:
            raise ValueError("I/O operation on closed file")
        if self._mode == "rb":
            raise _io.UnsupportedOperation("not writable")
        if self._error is not None:
            raise self._error
        if self._worker is not None and not self._worker.is_alive():
            raise FulgurError("compression stream terminated unexpectedly")
        data = bytes(b)
        if not data:
            return 0
        while True:
            if self._error is not None:
                raise self._error
            if self._worker is not None and not self._worker.is_alive():
                if self._error is not None:
                    raise self._error
                raise FulgurError("compression stream terminated unexpectedly")
            try:
                self._queue.put(data, timeout=0.05)
                return len(data)
            except _queue.Full:
                continue

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        err: BaseException | None = self._error
        try:
            if self._started and self._worker is not None:
                if self._mode == "rb":
                    self._abort.set()
                    while self._worker.is_alive():
                        try:
                            self._queue.get_nowait()
                        except _queue.Empty:
                            self._worker.join(timeout=0.05)
                    self._worker.join()
                    if err is None and self._error is not None:
                        err = self._error
                else:
                    while self._worker.is_alive():
                        try:
                            self._queue.put(None, timeout=0.05)
                            break
                        except _queue.Full:
                            if self._error is not None:
                                break
                    self._worker.join()
                    if self._error is not None:
                        err = self._error
        finally:
            if self._owns_raw:
                try:
                    self._raw.close()
                except BaseException as close_exc:
                    if err is None:
                        err = close_exc
            super().close()
        if err is not None:
            raise err


def open(
    filename: object,
    mode: str = "rb",
    *,
    level: str = "high",
    backend: str = "auto",
    device: int = -1,
    checked: bool = False,
    pipelined: bool = True,
    encoding: str | None = None,
    errors: str | None = None,
    newline: str | None = None,
) -> object:
    """Open a Fulgur-compressed file in binary or text mode."""
    if "t" in mode:
        if "b" in mode:
            raise ValueError(f"invalid mode: {mode!r}")
        bin_mode = mode.replace("t", "b")
        raw = FulgurFile(
            filename,
            bin_mode,
            level=level,
            backend=backend,
            device=device,
            checked=checked,
            pipelined=pipelined,
        )
        try:
            buffered = _io.BufferedReader(raw) if bin_mode == "rb" else _io.BufferedWriter(raw)
            return _io.TextIOWrapper(buffered, encoding=encoding, errors=errors, newline=newline)
        except BaseException:
            raw.close()
            raise
    if encoding is not None or errors is not None or newline is not None:
        raise ValueError("encoding, errors, and newline are only valid in text mode")
    raw = FulgurFile(
        filename,
        mode,
        level=level,
        backend=backend,
        device=device,
        checked=checked,
        pipelined=pipelined,
    )
    try:
        return _io.BufferedReader(raw) if raw.readable() else _io.BufferedWriter(raw)
    except BaseException:
        raw.close()
        raise
