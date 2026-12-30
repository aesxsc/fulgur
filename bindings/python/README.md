# Fulgur for Python

Python bindings for Fulgur (`import fulgur`) supporting buffers, NumPy arrays,
`fulgur.open()` streaming, and optional zero-copy CUDA device arrays.

## Install

### Prebuilt Linux x86-64 CPU wheels (PyPI)

```sh
python -m pip install fulgur-compress
```

The PyPI package (`fulgur-compress`) ships portable `manylinux` **CPU-only**
wheels for Linux x86-64 (Python 3.10–3.13) and imports as `fulgur`.

For **CUDA acceleration and GPU device arrays**, or for **Windows, macOS, and
ARM64**, install from a source checkout below.

### Build from source

From the repository root (Python 3.10+, CMake 3.26+, C11 and C++17 compilers):

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./bindings/python
```

### Quick check

```python
import fulgur as fg

data = b"sample data" * 10000
frame = fg.compress(data, checked=True)
info = fg.inspect(frame)
assert info.checked
restored = fg.decompress(frame, max_output_size=len(data))
assert restored == data
```

Set `max_output_size` from your application's byte budget when decoding
untrusted input. `inspect()` validates framing and any outer `FGIC` checksum,
but payload integrity is guaranteed only after decompression succeeds. When
`info.size_known` is false (for example on `FBW` frames), decompression grows
its output within the limit. Codec errors raise `fg.FulgurError` with an
integer `status` (such as `fg.FG_NO_SPACE`) and an optional `detail` string
from `fg_get_last_error()`. Discard destination buffers after failure.

## Streaming files and resource controls

Use `fulgur.open()` for standard binary (`"rb"`, `"wb"`) or text (`"rt"`,
`"wt"`) streaming with bounded memory over file paths or file objects:

```python
import fulgur as fg

with fg.open("events.jsonl.fg", "wt", level="high", checked=True, encoding="utf-8") as out:
    for i in range(10000):
        out.write(f'{{"id": {i}, "ok": true}}\n')

with fg.open("events.jsonl.fg", "rt", encoding="utf-8") as inp:
    first_line = inp.readline()
```

For callback or file-like streaming without a background thread, use
`fg.compress_stream(reader, writer, ...)` and
`fg.decompress_stream(reader, writer, ...)` (or `Encoder.compress_stream`,
`Decoder.decompress_stream`, `CudaDecoder.decompress_stream`).

Process-wide resource caps mirror the CLI flags (`-T`, `--memlimit`,
`--vram-limit`):

```python
fg.set_thread_limit(8)                  # cap internal CPU workers (0 = auto/cgroup)
fg.set_decode_memory_limit(1 << 30)     # 1 GiB host decode RAM ceiling
fg.set_vram_limit(2 << 30)              # 2 GiB CUDA workspace VRAM ceiling
```

## CUDA and SDK builds

Build in a fresh virtual environment. CUDA builds require a matching CUDA
Toolkit and host compiler. The extension has no Python runtime dependencies.

### CUDA host and device APIs

```sh
python -m pip install ./bindings/python -Ccmake.define.FULGUR_CUDA=ON
```

Accelerates `lz`, `fast`, and `high`; `extreme` runs on CPU unless built with
`FULGUR_BWT=ON`.

On Windows with Visual Studio 2022 and CUDA 13.x, run from an x64 Developer
PowerShell with Ninja (`$env:CMAKE_GENERATOR = "Ninja"`) and pass
`-Ccmake.define.CMAKE_CUDA_RUNTIME_LIBRARY=Shared` (plus
`-Ccmake.define.CMAKE_C_COMPILER=cl` and `-Ccmake.define.CMAKE_CXX_COMPILER=cl`
if MinGW is on `PATH`).

### CUDA Extreme (`FBW v56`)

Fetch [the pinned libcubwt source](https://github.com/aesxsc/fulgur/blob/main/docs/build.md#cuda-build) first:

```sh
python -m pip install ./bindings/python \
    -Ccmake.define.FULGUR_CUDA=ON \
    -Ccmake.define.FULGUR_BWT=ON \
    -Ccmake.define.FULGUR_LIBCUBWT_SOURCE_DIR="$PWD/tools/libbsc/libbsc/bwt/libcubwt"
```

### Link against an installed SDK

Point CMake at the directory containing `FulgurConfig.cmake`. Pass
`-Ccmake.define.FULGUR_CUDA=ON` with a consolidated CPU+CUDA SDK to link
`Fulgur::cuda` instead of CPU-only `Fulgur::fulgur`:

```sh
python -m pip install ./bindings/python \
    -Ccmake.define.Fulgur_DIR="$PWD/out/install/lib/cmake/Fulgur"

# Consolidated CPU+CUDA SDK with GPU acceleration:
python -m pip install ./bindings/python \
    -Ccmake.define.Fulgur_DIR="/path/to/fulgur-sdk/lib/cmake/Fulgur" \
    -Ccmake.define.FULGUR_CUDA=ON
```

Or set `-Ccmake.define.FULGUR_USE_SYSTEM_FULGUR=ON` to search CMake's package
path. Make shared SDK libraries visible to the runtime loader. Linux defaults
to static CUDA linking; pass `-Ccmake.define.CMAKE_CUDA_RUNTIME_LIBRARY=Shared`
for a shared CUDA runtime. Importing `fulgur` and calling `fulgur.features()`
never probe GPUs.

## Host buffers

Presets are `"fast"`, `"high"` (default), `"extreme"`, and `"lz"`. One-shot
`compress()` and `compress_into()` with `backend="auto"` run on CPU below
256 KiB and try CUDA above that threshold. A reusable `Encoder` with
`backend="auto"` selects CUDA at creation when available and keeps its backend
and workspaces across calls. Select `backend="cpu"` explicitly or
`backend="cuda", device=0` for a specific GPU. Use `Decoder` or module-level
`decompress()` / `decompress_into()` / `decompress_batch()` for portable CPU
restoration. CUDA `extreme` requires `features().cuda_extreme`; otherwise
`backend="auto"` uses CPU and `backend="cuda"` raises `FulgurError`
(`FG_UNSUPPORTED`).

```python
import fulgur as fg
import numpy as np

src = np.arange(4096, dtype=np.float32)
dst = np.empty_like(src)
packed = bytearray(fg.compress_bound(src.nbytes, checked=True))
with fg.Encoder("fast", backend="cpu") as encoder:
    n = encoder.compress_into(src, packed, checked=True)
    written = fg.decompress_into(memoryview(packed)[:n], dst)
assert written == src.nbytes
assert dst.tobytes() == src.tobytes()
```

C-contiguous buffers are borrowed directly without copies. Destinations must be
writable and disjoint from inputs. Preserve shape and dtype separately. Codec
calls release the GIL; keep buffers exclusive until return and use one context
per concurrent operation.

### Batching small buffers

Compress or restore many independent buffers in one call with `compress_batch`
and `decompress_batch`. CPU encoders parallelize across threads; CUDA encoders
batch `lz` tiles on GPU and use concurrent queues for `fast` and `high`.

```python
import fulgur as fg

buf1, buf2, buf3 = b"one" * 100, b"two" * 200, b"three" * 300
frames = fg.compress_batch([buf1, buf2, buf3], checked=True)
restored = fg.decompress_batch(frames, max_output_size=1 << 20)
assert restored == [buf1, buf2, buf3]
```

## CUDA arrays

When built with the CUDA device API, Fulgur accepts `__cuda_array_interface__`
v2+ exporters (CuPy, PyTorch). Payloads stay in VRAM; each call synchronizes
and reads back only the byte count or decode status.

```python
import fulgur as fg
import cupy as cp

with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True) as stream:
    src = cp.arange(65536, dtype=cp.int32)
    packed = cp.empty(fg.compress_bound(src.nbytes), dtype=cp.uint8)
    dst = cp.empty_like(src)
    with fg.CudaEncoder("high", device=0) as enc, fg.CudaDecoder(0) as dec:
        n = enc.compress_into(src, packed, stream=stream.ptr)
        written = dec.decompress_into(packed[:n], dst, stream=stream.ptr)
    assert written == src.nbytes
    assert cp.array_equal(src, dst).item()
```

With PyTorch CUDA tensors, pass contiguous detached tensors and the current
stream:

```python
import fulgur as fg
import torch

stream = torch.cuda.Stream(device=0)
with torch.cuda.stream(stream):
    src = torch.arange(65536, device="cuda:0", dtype=torch.int32)
    packed = torch.empty(fg.compress_bound(src.nbytes), device=src.device, dtype=torch.uint8)
    dst = torch.empty_like(src)
    with fg.CudaEncoder("high", device=0) as enc, fg.CudaDecoder(0) as dec:
        n = enc.compress_into(src, packed, stream=stream.cuda_stream)
        written = dec.decompress_into(packed[:n], dst, stream=stream.cuda_stream)
    assert written == src.nbytes
    assert torch.equal(src, dst)
```

### Batched GPU arrays

For many independent device buffers (columnar pages, tile caches, KV-cache
blocks), `CudaEncoder.compress_batch_into` and
`CudaDecoder.decompress_batch_into` launch a single GPU batch. On `lz`
(with `lz_only=True` for decoding), the underlying native kernels use zero
temporary workspace VRAM; the Python wrapper stages small temporary device
descriptor arrays for pointer/size marshaling and synchronizes the stream to
return Python byte counts:

```python
import fulgur as fg
import cupy as cp

with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True) as stream:
    src_chunks = [cp.arange(16384, dtype=cp.uint32) + i for i in range(4)]
    dst_chunks = [cp.empty(fg.compress_bound(c.nbytes), dtype=cp.uint8) for c in src_chunks]
    out_chunks = [cp.empty_like(c) for c in src_chunks]
    with fg.CudaEncoder("lz", device=0) as enc, fg.CudaDecoder(0) as dec:
        comp_sizes = enc.compress_batch_into(src_chunks, dst_chunks, stream=stream.ptr)
        frames = [dst[:n] for dst, n in zip(dst_chunks, comp_sizes)]
        dec_sizes = dec.decompress_batch_into(frames, out_chunks, stream=stream.ptr, lz_only=True)
    assert all(n == c.nbytes for n, c in zip(dec_sizes, src_chunks))
    assert all(cp.array_equal(a, b).item() for a, b in zip(src_chunks, out_chunks))
```

Arrays must be separate, unmasked, contiguous numeric allocations on the
selected GPU (16-byte aligned inputs, 4-byte aligned outputs). With
`stream=None`, Fulgur uses the exporter's nonzero stream when present; pass `0`
for synchronous execution on ready buffers or a live stream handle greater than
2 (reserved stream values 1 and 2 are rejected).

Device encoding supports `lz`, `fast`, and `high`. Direct device decoding
accepts complete bare `FULG v7`, `v17`, and `v19` frames; for other frames or
host buffers, use `CudaDecoder.decompress_host` or `decompress_host_into` and
inspect `last_backend` (`"cuda"`, `"cpu"`, or `"none"`). Call `enc.trim()` or
`dec.trim()` on idle contexts to release device workspaces. Recreate the
decoder after `FG_GPU_ERROR` or `FG_NO_MEMORY`.

Run tests from the repository root with `python -m pytest bindings/python/tests`.
