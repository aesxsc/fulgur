from dataclasses import dataclass
import io
import os
from types import TracebackType
from typing import Any, Callable, Final, Iterable, Literal, Optional, Protocol, Sequence, Union, overload

_Level = Literal["lz", "fast", "high", "extreme"]
_Backend = Literal["auto", "cpu", "cuda"]
_PathLike = Union[str, bytes, os.PathLike[Any]]

class _CudaArray(Protocol):
    @property
    def __cuda_array_interface__(self) -> dict: ...

__version__: str
FG_BACKEND_AUTO: Final[int]
FG_BACKEND_CPU: Final[int]
FG_BACKEND_CUDA: Final[int]
FG_BACKEND_NONE: Final[int]
FG_BAD_DATA: Final[int]
FG_DEFAULT: Final[int]
FG_LZ: Final[int]
FG_FAST: Final[int]
FG_FEATURE_CUDA: Final[int]
FG_FEATURE_CUDA_DEVICE_API: Final[int]
FG_FEATURE_CUDA_EXTREME: Final[int]
FG_FORMAT_FBW: Final[int]
FG_FORMAT_FGAR: Final[int]
FG_FORMAT_FULG: Final[int]
FG_FORMAT_UNKNOWN: Final[int]
FG_FRAME_CHECKED: Final[int]
FG_FRAME_SIZE_KNOWN: Final[int]
FG_GPU_ERROR: Final[int]
FG_HIGH: Final[int]
FG_INVALID_ARGUMENT: Final[int]
FG_IO_ERROR: Final[int]
FG_EXTREME: Final[int]
FG_NO_MEMORY: Final[int]
FG_NO_SPACE: Final[int]
FG_OK: Final[int]
FG_UNSUPPORTED: Final[int]

class FulgurError(Exception):
    status: int
    detail: str

@dataclass(frozen=True)
class FrameInfo:
    format: int
    version: int
    flags: int
    decoded_size: int
    record_count: int
    @property
    def checked(self) -> bool: ...
    @property
    def size_known(self) -> bool: ...

@dataclass(frozen=True)
class BuildFeatures:
    cuda: bool
    cuda_device_api: bool
    cuda_extreme: bool

def features() -> BuildFeatures: ...
def build_features() -> int: ...
def clear_cache() -> None: ...
def inspect(data: object) -> FrameInfo: ...
def compress_bound(size: int, checked: bool = ...) -> int: ...
def compress_batch(items: Iterable[object], *, level: _Level = ..., backend: _Backend = ...,
                   device: int = ..., checked: bool = ...) -> list[bytes]: ...
def decompress_batch(items: Iterable[object], *, max_output_size: Optional[int] = ...) -> list[bytes]: ...
def compress(data: object, level: _Level = ..., backend: _Backend = ...,
             device: int = ..., checked: bool = ...) -> bytes: ...
def compress_into(src: object, dst: object, level: _Level = ..., backend: _Backend = ...,
                  device: int = ..., checked: bool = ...) -> int: ...
def decompress(data: object, max_output_size: Optional[int] = ...) -> bytes: ...
def decompress_into(src: object, dst: object) -> int: ...
def compress_stream(
    reader: object,
    writer: object,
    *,
    level: _Level = ...,
    backend: _Backend = ...,
    device: int = ...,
    checked: bool = ...,
    pipelined: bool = ...,
) -> None: ...
def decompress_stream(reader: object, writer: object, *, pipelined: bool = ...) -> None: ...
def set_thread_limit(threads: int) -> None: ...
def get_thread_limit() -> int: ...
def set_decode_memory_limit(bytes: int) -> None: ...
def get_decode_memory_limit() -> int: ...
def set_vram_limit(bytes: int) -> None: ...
def get_vram_limit() -> int: ...

class FulgurFile(io.RawIOBase):
    def __init__(
        self,
        filename: Union[_PathLike, io.BufferedIOBase, io.RawIOBase, Any],
        mode: str = ...,
        *,
        level: _Level = ...,
        backend: _Backend = ...,
        device: int = ...,
        checked: bool = ...,
        pipelined: bool = ...,
    ) -> None: ...

@overload
def open(
    filename: Union[_PathLike, Any],
    mode: Literal["r", "rb"] = ...,
    *,
    level: _Level = ...,
    backend: _Backend = ...,
    device: int = ...,
    checked: bool = ...,
    pipelined: bool = ...,
    encoding: None = ...,
    errors: None = ...,
    newline: None = ...,
) -> io.BufferedReader: ...
@overload
def open(
    filename: Union[_PathLike, Any],
    mode: Literal["w", "wb", "x", "xb"],
    *,
    level: _Level = ...,
    backend: _Backend = ...,
    device: int = ...,
    checked: bool = ...,
    pipelined: bool = ...,
    encoding: None = ...,
    errors: None = ...,
    newline: None = ...,
) -> io.BufferedWriter: ...
@overload
def open(
    filename: Union[_PathLike, Any],
    mode: Literal["rt", "wt", "xt"],
    *,
    level: _Level = ...,
    backend: _Backend = ...,
    device: int = ...,
    checked: bool = ...,
    pipelined: bool = ...,
    encoding: Optional[str] = ...,
    errors: Optional[str] = ...,
    newline: Optional[str] = ...,
) -> io.TextIOWrapper: ...

class _Context:
    @property
    def closed(self) -> bool: ...
    def close(self) -> None: ...
    def __exit__(self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException],
                 traceback: Optional[TracebackType], /) -> None: ...

class Encoder(_Context):
    def trim(self) -> None: ...
    def __init__(self, level: _Level = ..., backend: _Backend = ..., device: int = ...) -> None: ...
    def __enter__(self) -> Encoder: ...
    @property
    def backend(self) -> Literal["cpu", "cuda"]: ...
    @property
    def level(self) -> _Level: ...
    def compress_batch(self, items: Iterable[object], *, checked: bool = ...) -> list[bytes]: ...
    def compress(self, data: object, checked: bool = ...) -> bytes: ...
    def compress_into(self, src: object, dst: object, checked: bool = ...) -> int: ...
    def compress_stream(self, reader: object, writer: object, *, checked: bool = ..., pipelined: bool = ...) -> None: ...

class Decoder(_Context):
    def trim(self) -> None: ...
    def __init__(self) -> None: ...
    def __enter__(self) -> Decoder: ...
    def decompress(self, data: object, max_output_size: Optional[int] = ...) -> bytes: ...
    def decompress_into(self, src: object, dst: object) -> int: ...
    def decompress_batch(self, items: Iterable[object], *, max_output_size: Optional[int] = ...) -> list[bytes]: ...
    def decompress_stream(self, reader: object, writer: object, *, pipelined: bool = ...) -> None: ...

class CudaEncoder(_Context):
    def trim(self) -> None: ...
    def __init__(self, level: Literal["lz", "fast", "high"] = ...,
                 device: int = ..., queues: int = ...) -> None: ...
    def __enter__(self) -> CudaEncoder: ...
    @property
    def device(self) -> int: ...
    @property
    def level(self) -> _Level: ...
    @property
    def queues(self) -> int: ...
    def compress_into(self, src: _CudaArray, dst: _CudaArray, stream: Optional[int] = ...) -> int: ...
    def compress_batch_into(self, srcs: Sequence[_CudaArray], dsts: Sequence[_CudaArray], *,
                            stream: Optional[int] = ..., max_chunk_bytes: int = ...) -> list[int]: ...

class CudaDecoder(_Context):
    def trim(self) -> None: ...
    def __init__(self, device: int = ...) -> None: ...
    def __enter__(self) -> CudaDecoder: ...
    @property
    def device(self) -> int: ...
    @property
    def last_backend(self) -> Literal["cuda", "cpu", "none"]: ...
    def decompress_host(self, src: object, max_output_size: Optional[int] = ...) -> bytes: ...
    def decompress_host_into(self, src: object, dst: object) -> int: ...
    def decompress_into(self, src: _CudaArray, dst: _CudaArray, stream: Optional[int] = ...) -> int: ...
    def decompress_batch_into(self, srcs: Sequence[_CudaArray], dsts: Sequence[_CudaArray], *,
                              stream: Optional[int] = ..., lz_only: bool = ...,
                              max_chunk_bytes: int = ...) -> list[int]: ...
    # pipelined is accepted for Decoder API parity; GPU stream decode always
    # uses bounded CUDA workspaces.
    def decompress_stream(self, reader: object, writer: object, *, pipelined: bool = ...) -> None: ...
