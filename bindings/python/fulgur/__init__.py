"""Lossless compression for host and CUDA buffers."""

from __future__ import annotations

from dataclasses import dataclass as _dataclass
from . import _fulgur
from ._fulgur import (
    __version__,
    FulgurError,
    Encoder,
    CudaEncoder,
    CudaDecoder,
    build_features,
    compress_bound,
    compress,
    compress_batch,
    compress_into,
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


class Decoder:
    """Portable host-buffer decoder context matching Encoder and CudaDecoder."""

    def __init__(self) -> None:
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether close() has been called on this decoder."""
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("context is closed")

    def close(self) -> None:
        """Mark the decoder context closed."""
        self._closed = True

    def __enter__(self) -> "Decoder":
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def decompress(self, data: object, max_output_size: int | None = None) -> bytes:
        """Decompress a Fulgur frame on the host."""
        self._require_open()
        return decompress(data, max_output_size=max_output_size)

    def decompress_into(self, src: object, dst: object) -> int:
        """Decompress a Fulgur frame into writable buffer dst and return bytes written."""
        self._require_open()
        return decompress_into(src, dst)

    def decompress_batch(
        self, items: object, *, max_output_size: int | None = None
    ) -> list[bytes]:
        """Decompress an iterable of Fulgur frames on the host in one batch."""
        self._require_open()
        return decompress_batch(items, max_output_size=max_output_size)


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
