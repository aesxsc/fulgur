"""Lossless compression for host and CUDA buffers."""

from dataclasses import dataclass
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
    FG_NO_MEMORY,
    FG_NO_SPACE,
    FG_OK,
    FG_UNSUPPORTED,
)

__all__ = [
    "__version__",
    "FulgurError",
    "Encoder",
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
    "FG_NO_MEMORY",
    "FG_NO_SPACE",
    "FG_OK",
    "FG_UNSUPPORTED",
    "FrameInfo",
    "BuildFeatures",
    "inspect",
    "features",
]


@dataclass(frozen=True)
class FrameInfo:
    format: int
    version: int
    flags: int
    decoded_size: int
    record_count: int

    @property
    def checked(self) -> bool:
        return bool(self.flags & FG_FRAME_CHECKED)

    @property
    def size_known(self) -> bool:
        return bool(self.flags & FG_FRAME_SIZE_KNOWN)


@dataclass(frozen=True)
class BuildFeatures:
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
