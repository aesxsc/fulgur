# Fulgur for Python

Fulgur compresses contiguous buffers and restores their exact bytes. The CPython
extension requires Python 3.9 or newer and has no Python runtime dependencies.

## Install

From the repository root, with C11 and C++17 compilers available, choose one
build. The CUDA build also requires a compatible CUDA toolkit and host compiler.

```sh
# Portable CPU build
python -m pip install ./bindings/python

# CUDA host and device APIs (Fast, Balanced, High on GPU; extreme on CPU)
python -m pip install ./bindings/python -Ccmake.define.FULGUR_CUDA=ON

# Optional: add CUDA extreme (FBW v54) from a local libcubwt checkout
python -m pip install ./bindings/python \
    -Ccmake.define.FULGUR_CUDA=ON \
    -Ccmake.define.FULGUR_BWT=ON \
    -Ccmake.define.FULGUR_LIBCUBWT_SOURCE_DIR=/path/to/libcubwt

# Installed SDK (also works with the standalone bindings source; a release CUDA SDK includes CUDA extreme)
python -m pip install ./bindings/python -Ccmake.define.Fulgur_DIR=/opt/fulgur/lib/cmake/Fulgur
```

Alternatively set `-Ccmake.define.FULGUR_USE_SYSTEM_FULGUR=ON` to use CMake's
package search path. Make shared SDK libraries available to the runtime loader.
For a shared CUDA runtime, set `-Ccmake.define.CMAKE_CUDA_RUNTIME_LIBRARY=Shared`.
Linux defaults to static CUDA linking. Importing Fulgur and calling
`fulgur.features()` do not probe GPUs. `fulgur.__version__` identifies the linked codec.

## Host buffers

```python
import fulgur as fg

data = b"sample data" * 10000
frame = fg.compress(data, checked=True)
info = fg.inspect(frame)
assert info.checked
assert fg.decompress(frame, max_output_size=len(data)) == data
```

Set an output limit for untrusted inputs. Inspection validates framing and any
outer checksum. Only trust payloads after successful decompression. If
`info.size_known` is false, as for FBW frames, decompression grows its output
within the limit. Codec errors raise `fg.FulgurError` with an integer
`status`, for example `fg.FG_NO_SPACE`. Discard destination contents after failure.

Use `fast`, `balanced`, `high` (default), or `extreme`. One-shot `compress`
and `compress_into` calls with `backend="auto"` use CPU directly for buffers
under 256 KiB and try CUDA above that threshold. A reusable `Encoder` with
`backend="auto"` selects CUDA at creation (falling back to CPU) and keeps its
backend and workspaces between calls. Select `backend="cpu"` for software
encoding or `backend="cuda", device=0` for a specific GPU. Use `Decoder` (or
module-level `decompress` / `decompress_into` / `decompress_batch`) for portable
host decoding. CUDA `extreme` requires `features().cuda_max_ratio` (built with
`FULGUR_BWT=ON` and `libcubwt`, or linked against a release CUDA SDK); otherwise
`backend="auto"` keeps the requested preset on CPU and `backend="cuda"` raises
`FulgurError` (`FG_UNSUPPORTED`). The deprecated `level="max-ratio"` remains
accepted for FBW v53 compatibility and emits a `DeprecationWarning`.

```python
import numpy as np

src = np.arange(4096, dtype=np.float32)
dst = np.empty_like(src)
packed = bytearray(fg.compress_bound(src.nbytes, checked=True))
with fg.Encoder("balanced", backend="cpu") as encoder:
    n = encoder.compress_into(src, packed, checked=True)
    assert fg.decompress_into(memoryview(packed)[:n], dst) == src.nbytes
assert dst.tobytes() == src.tobytes()
```

The binding borrows C-contiguous buffers directly. Destinations must be writable
and disjoint from inputs. Preserve shape and dtype separately. Codec calls release
the GIL. Keep buffers exclusive until return and use one context per concurrent
operation. Contexts support explicit `close()` and `with`.

### Batching many small buffers

Compress or restore many independent buffers in one call with `compress_batch`
(`Encoder.compress_batch`) and `decompress_batch`. CPU encoders parallelize
across threads; CUDA encoders coalesce Fast tiles into single-wave GPU batches
and run concurrent queues for Balanced and High.

```python
frames = fg.compress_batch([buf1, buf2, buf3], checked=True)
restored = fg.decompress_batch(frames, max_output_size=1 << 20)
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
        assert dec.decompress_into(packed[:n], dst, stream=stream.ptr) == src.nbytes
    assert cp.array_equal(src, dst).item()
```

PyTorch CUDA tensors can be passed directly. Use contiguous detached tensors
and pass the current stream when the exporter omits it.

```python
import fulgur as fg
import torch

src = torch.arange(65536, device="cuda:0", dtype=torch.int32)
packed = torch.empty(fg.compress_bound(src.nbytes), device=src.device, dtype=torch.uint8)
with fg.CudaEncoder(device=0) as enc:
    n = enc.compress_into(src, packed, stream=torch.cuda.current_stream(0).cuda_stream)
```

Use separate, unmasked, contiguous numeric allocations on the selected GPU.
Encoder inputs require 16-byte alignment and destinations require 4-byte
alignment. The exporter must describe valid allocation bounds and live pointers.
With `stream=None`, Fulgur uses the advertised nonzero stream if present.
Conflicting streams require explicit ordering and a stream argument. Pass
`0` for synchronous operation on ready buffers or a live handle greater than
2 for ordered work. Reserved stream values 1 and 2 are rejected, including
in array metadata. Use an explicit non-default CuPy stream as shown above.

Device encoding supports Fast, Balanced and High. Direct device decoding accepts
complete FULG versions 7, 16, 17, 18 and 64. For other frames or host data,
use `CudaDecoder.decompress_host` or `decompress_host_into`. Check
`last_backend` for `"cuda"`, `"cpu"` or `"none"`. Call `enc.trim()` or
`dec.trim()` on idle contexts to release retained high-water device workspaces.
Recreate the decoder after `FG_GPU_ERROR` or `FG_NO_MEMORY`.

After installation run `python -m pytest bindings/python/tests` from the
repository root. GPU tests use the shared CUDA runtime through ctypes.
