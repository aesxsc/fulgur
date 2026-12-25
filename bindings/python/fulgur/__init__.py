"""Lossless compression for host and CUDA buffers."""

from __future__ import annotations

import atexit as _atexit
from dataclasses import dataclass as _dataclass
import os as _os
import threading as _threading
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
    FG_BACKEND_AUTO,
    FG_BACKEND_CPU,
    FG_BACKEND_CUDA,
    FG_BACKEND_NONE,
    FG_BAD_DATA,
    FG_BALANCED,
    FG_FAST,
    FG_FEATURE_CUDA,
    FG_FEATURE_CUDA_DEVICE_API,
    FG_FEATURE_CUDA_MAX_RATIO,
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
    FG_MAX_RATIO,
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
    "decompress",
    "decompress_batch",
    "decompress_into",
    "clear_cache",
    "FG_BACKEND_AUTO",
    "FG_BACKEND_CPU",
    "FG_BACKEND_CUDA",
    "FG_BACKEND_NONE",
    "FG_BAD_DATA",
    "FG_BALANCED",
    "FG_FAST",
    "FG_FEATURE_CUDA",
    "FG_FEATURE_CUDA_DEVICE_API",
    "FG_FEATURE_CUDA_MAX_RATIO",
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
    "FG_MAX_RATIO",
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
        and level in ("fast", "balanced", "high")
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
    nbytes = _buffer_nbytes(data)
    eff_backend = "cpu" if (backend == "auto" and nbytes is not None and nbytes < _AUTO_SMALL_BYTES) else backend
    eff_device = -1 if eff_backend == "cpu" else device
    enc = _acquire_encoder(level, eff_backend, eff_device)
    try:
        return enc.compress(data, checked=checked)
    finally:
        _release_encoder((level, eff_backend, eff_device), enc)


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
    nbytes = _buffer_nbytes(src)
    eff_backend = "cpu" if (backend == "auto" and nbytes is not None and nbytes < _AUTO_SMALL_BYTES) else backend
    eff_device = -1 if eff_backend == "cpu" else device
    enc = _acquire_encoder(level, eff_backend, eff_device)
    try:
        return enc.compress_into(src, dst, checked=checked)
    finally:
        _release_encoder((level, eff_backend, eff_device), enc)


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
    cuda_max_ratio: bool


def inspect(data: object) -> FrameInfo:
    """Inspect framing and any outer checksum without decoding the payload."""
    return FrameInfo(**_fulgur.inspect(data))


def features() -> BuildFeatures:
    """Report compiled codec capabilities without probing the GPU."""
    bits = build_features()
    return BuildFeatures(
        bool(bits & FG_FEATURE_CUDA),
        bool(_fulgur._device_api and bits & FG_FEATURE_CUDA_DEVICE_API),
        bool(bits & FG_FEATURE_CUDA_MAX_RATIO),
    )
