# Fulgur for Python

## Install

Install prebuilt portable CPU wheels from PyPI (`fulgur-compress` provides the
`fulgur` import module):

```sh
python -m pip install fulgur-compress
```

Or build from source (repository root, Python 3.10+ with C11 and C++17
compilers):

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./bindings/python
```

Try a checked round trip in that environment.

```python
import fulgur as fg

data = b"sample data" * 10000
frame = fg.compress(data, checked=True)
info = fg.inspect(frame)
assert info.checked
restored = fg.decompress(frame, max_output_size=len(data))
assert restored == data
```

Choose `max_output_size` from your application's byte budget before
decoding untrusted input. Inspection validates framing and any
outer checksum. Only trust payloads after successful decompression. If
`info.size_known` is false, as for FBW frames, decompression grows its output
within the limit. Codec errors raise `fg.FulgurError` with an integer
`status` (for example `fg.FG_NO_SPACE`) and optional `detail` string populated
from the C runtime's `fg_get_last_error()`. Discard destination contents after
failure.

## Streaming files and resource controls

Use `fulgur.open()` for standard Python binary (`"rb"`, `"wb"`) or text
(`"rt"`, `"wt"`) streaming with bounded memory over file paths or existing
file objects:

```python
import fulgur as fg

with fg.open("events.jsonl.fg", "wt", level="high", checked=True, encoding="utf-8") as out:
    for i in range(10000):
        out.write(f'{{"id": {i}, "ok": true}}\n')

with fg.open("events.jsonl.fg", "rt", encoding="utf-8") as inp:
    first_line = inp.readline()
```

For callback- or file-like streaming without an intermediate background thread,
call `fg.compress_stream(reader, writer, ...)` and
`fg.decompress_stream(reader, writer, ...)` (or `Encoder.compress_stream`,
`Decoder.decompress_stream`, `CudaDecoder.decompress_stream`).

Process-wide resource limits mirror the CLI flags (`-T`, `--memlimit`,
`--vram-limit`):

```python
fg.set_thread_limit(8)                  # cap internal CPU workers (0 = auto/cgroup)
fg.set_decode_memory_limit(1 << 30)     # 1 GiB host decode RAM ceiling
fg.set_vram_limit(2 << 30)              # 2 GiB CUDA workspace VRAM ceiling
```

## Alternative builds

Choose one of these builds in a fresh virtual environment instead of
the default install. CUDA builds require a compatible Toolkit and host
compiler. The extension has no Python runtime dependencies.

### CUDA host and device APIs

```sh
python -m pip install ./bindings/python -Ccmake.define.FULGUR_CUDA=ON
```

This accelerates LZ, Fast and High. Extreme runs on the CPU.

On Windows with Visual Studio 2022 and CUDA 13.x, build from an x64 Developer
PowerShell using Ninja (`$env:CMAKE_GENERATOR = "Ninja"`) and pass
`-Ccmake.define.CMAKE_CUDA_RUNTIME_LIBRARY=Shared` (and
`-Ccmake.define.CMAKE_C_COMPILER=cl`, `-Ccmake.define.CMAKE_CXX_COMPILER=cl` if
MinGW is also on `PATH`).

### CUDA Extreme (FBW v56)

Prepare [the pinned libcubwt source](../../docs/build.md#cuda-build) first.

```sh
python -m pip install ./bindings/python \
    -Ccmake.define.FULGUR_CUDA=ON \
    -Ccmake.define.FULGUR_BWT=ON \
    -Ccmake.define.FULGUR_LIBCUBWT_SOURCE_DIR="$PWD/tools/libbsc/libbsc/bwt/libcubwt"
```

### Installed SDK

For a [local or consolidated SDK install](../../docs/build.md#sdk-quick-start),
point CMake to the directory containing `FulgurConfig.cmake`. Pass
`-Ccmake.define.FULGUR_CUDA=ON` when linking against a consolidated CPU+CUDA
SDK to select `Fulgur::cuda` (without it, the consolidated SDK selects the
CPU-only `Fulgur::fulgur` target).

```sh
python -m pip install ./bindings/python \
    -Ccmake.define.Fulgur_DIR="$PWD/out/install/lib/cmake/Fulgur"

# Consolidated CPU+CUDA SDK with GPU acceleration:
python -m pip install ./bindings/python \
    -Ccmake.define.Fulgur_DIR="/path/to/fulgur-sdk/lib/cmake/Fulgur" \
    -Ccmake.define.FULGUR_CUDA=ON
```

Alternatively use `-Ccmake.define.FULGUR_USE_SYSTEM_FULGUR=ON` to search
the CMake package path. Make shared SDK libraries available to the runtime
loader. For a shared CUDA runtime, set
`-Ccmake.define.CMAKE_CUDA_RUNTIME_LIBRARY=Shared`. Linux defaults to static
CUDA linking. Importing Fulgur and calling `fulgur.features()` do not probe
GPUs. `fulgur.__version__` identifies the linked codec.

## Host buffers

Use `fast`, `high` (default), `extreme`, or `lz`. One-shot `compress`
and `compress_into` calls with `backend="auto"` use CPU directly for buffers
under 256 KiB and try CUDA above that threshold. A reusable `Encoder` with
`backend="auto"` selects CUDA at creation (falling back to CPU) and keeps its
backend and workspaces between calls. Select `backend="cpu"` for software
encoding or `backend="cuda", device=0` for a specific GPU. Use `Decoder` (or
module-level `decompress` / `decompress_into` / `decompress_batch`) for portable
host decoding. CUDA `extreme` requires `features().cuda_extreme` (built with
`FULGUR_BWT=ON` and `libcubwt`, or linked against a release CUDA SDK); otherwise
`backend="auto"` keeps the requested preset on CPU and `backend="cuda"` raises
`FulgurError` (`FG_UNSUPPORTED`).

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

The binding borrows C-contiguous buffers directly. Destinations must be writable
and disjoint from inputs. Preserve shape and dtype separately. Codec calls release
the GIL. Keep buffers exclusive until return and use one context per concurrent
operation. A reusable encoder owns its workspace. Use `with` as above
or call `close()` when finished.

### Batching many small buffers

Compress or restore many independent buffers in one call with `compress_batch`
(`Encoder.compress_batch`) and `decompress_batch`. CPU encoders parallelize
across threads; CUDA encoders batch LZ tiles on the GPU and run concurrent
queues for Fast and High.

```python
import fulgur as fg

buf1, buf2, buf3 = b"one" * 100, b"two" * 200, b"three" * 300
frames = fg.compress_batch([buf1, buf2, buf3], checked=True)
restored = fg.decompress_batch(frames, max_output_size=1 << 20)
assert restored == [buf1, buf2, buf3]
```

## CUDA arrays

With the CUDA device API enabled, use trusted `__cuda_array_interface__`
exporters (version 2 or newer). Payloads stay on the GPU. Each call waits for
completion and reads back only the byte count or decode result.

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

PyTorch CUDA tensors can be passed directly. Use contiguous detached tensors
and pass the current stream when the exporter omits it:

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

For many independent device buffers (chunked columnar pages, tile caches,
KV-cache blocks), call `CudaEncoder.compress_batch_into` and
`CudaDecoder.decompress_batch_into` to launch a single GPU batch with zero
temporary workspace VRAM on `lz`:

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

Use separate, unmasked, contiguous numeric allocations on the selected GPU.
Encoder inputs require 16-byte alignment and destinations require 4-byte
alignment. The exporter must describe valid allocation bounds and live pointers.
With `stream=None`, Fulgur uses the advertised nonzero stream if present.
Conflicting streams require explicit ordering and a stream argument. Pass
`0` for synchronous operation on ready buffers or a live handle greater than
2 for ordered work. Reserved stream values 1 and 2 are rejected, including
in array metadata. Use an explicit non-default CuPy stream as shown above.

Device encoding supports LZ, Fast and High. Direct device decoding accepts complete FULG v7, v17, and v19 frames. For other frames or host data,
use `CudaDecoder.decompress_host` or `decompress_host_into`. Check
`last_backend` for `"cuda"`, `"cpu"` or `"none"`. Call `enc.trim()` or
`dec.trim()` on idle contexts to release retained high-water device workspaces.
Recreate the decoder after `FG_GPU_ERROR` or `FG_NO_MEMORY`.

After installation run `python -m pytest bindings/python/tests` from the
repository root. GPU tests use the shared CUDA runtime through ctypes.
