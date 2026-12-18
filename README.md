# ![Fulgur](assets/fulgur-masthead.svg)

Lossless compression for NVIDIA GPUs and CPUs — CLI, zero-dependency Python
package, and standalone C/CUDA library. Every archive compressed on a GPU
restores byte-for-byte on any CPU with no CUDA or NVIDIA driver required.

[Quick start](#quick-start) · [Performance](#performance) ·
[Download](#download--linux-x86-64) · [C & CUDA SDK](#c--cuda-sdk) ·
[Build from source](docs/build.md)

## Quick start

Original files are kept by default, every CLI output carries a whole-stream
XXH3-128 checksum (opt-in via `checked=True` in the C/Python APIs), and Fulgur
automatically picks CPU for small files and your NVIDIA GPU for large files and
batches:

```sh
fulgur dataset.csv                        # writes dataset.csv.fg
fulgur --info dataset.csv.fg              # inspect format, ratio, and stream checksum
fulgur -d -o restored.csv dataset.csv.fg  # restores exact original bytes on any CPU or GPU
fulgur -a -o backup.tar.fg logs/          # pack a whole directory
fulgur bench                              # benchmark your own CPU & GPU in ~20 seconds
```

Need to compress a directory of hundreds of files individually? Pass `-r` —
Fulgur batches small files across CPU cores or GPU queues automatically:

```sh
mkdir -p compressed && fulgur -r --output-dir-flat compressed data/
```

### Python (host buffers & zero-copy GPU tensors)

Install the zero-dependency CPython extension (`bindings/python`, Python 3.9+):

```sh
python -m pip install ./bindings/python -Ccmake.define.FULGUR_CUDA=ON
```

```python
import fulgur as fg

packed = fg.compress(data)                      # bytes, bytearray, memoryview, or NumPy
raw = fg.decompress(packed)
frames = fg.compress_batch([buf1, buf2, buf3])  # parallel CPU or coalesced GPU batch

# Zero-copy GPU tensors (CuPy / PyTorch) — data never leaves VRAM
with fg.CudaEncoder("high") as enc, fg.CudaDecoder() as dec:
    n = enc.compress_into(gpu_src, gpu_buf, stream=stream_ptr)
    dec.decompress_into(gpu_buf[:n], gpu_out, stream=stream_ptr)
```

[CLI reference](docs/usage.md) · [Python guide](bindings/python/README.md) ·
[Built-in benchmark](docs/benchmark.md)

## Performance

Every measurement below verifies byte-exact reconstruction.

[![Fulgur performance: GPU host SDK, GPU device memory, and command line.](assets/performance-overview.svg)](docs/performance.md)

- **GPU Host SDK** (3.54 GB, PCIe transfers included): Fulgur High is **2.71× faster** to encode (**4.69 vs 1.73 GB/s**), **1.66× faster** to restore on GPU, and **11.3% smaller** than nvCOMP Zstd-256k; Fulgur Balanced beats nvCOMP LZ4 on encode (**2.22×**, **6.20 GB/s**), restore (**1.48×**, **9.51 GB/s**), and size (**−20.8%**).
- **GPU Device Memory** (734 MB, zero host copies): Fulgur High is **2.00× faster** than nvCOMP Zstd-256k (**5.21 vs 2.61 GB/s** — even outpacing nvCOMP LZ4 at **4.99 GB/s** while storing **53.9% vs 77.4%**), **1.29× faster** to restore (**18.73 vs 14.55 GB/s**), and **12.4% smaller**. Fulgur Balanced encodes at **7.92 GB/s** (**1.59×** nvCOMP LZ4), and Fast encodes at **12.89 GB/s** and restores at **22.31 GB/s**.
- **CLI batches & small files**: Single-process multi-file batch hits **2.52 GB/s** encode / **2.01 GB/s** restore at **61.7%** vs 32-thread `zstd -3 -T0` (1.56 / 1.71 GB/s, 67.3%). On 100–1,000 small-file directories, batched `fulgur -r` runs **1.15–2.24× faster** than `zstd -3 -T0`, and warm `fg_compress_batch` hits **2.94 GB/s** (CUDA Fast) on 1,000 × 64 KiB buffers.
- **Cold single-file CLI** (33 unseen files, 4.60 GB): Default `fulgur` beats `zstd -6 -T0` on both speed (**+25%**) and size (**−46.7 MB**). LZ4 and `zstd -1` remain faster on cold single files, and Zstandard stores repetitive logs and plain text smaller.

[Full benchmarks, category breakdowns, and replay scripts](docs/performance.md)

## Download · Linux x86-64

CPU and CUDA editions share the `.fg` format. The static CPU executable has no
shared-library dependencies. The CUDA executable requires glibc 2.34+ and a
compatible NVIDIA driver (verified on Turing through Blackwell, SM 7.5–12.0,
including multi-GPU hosts) and falls back to CPU when no GPU is present.

| Package | CPU | NVIDIA GPU |
| --- | --- | --- |
| **Standalone** | [**Static executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur-linux-x86_64-static) | [**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur-linux-x86_64-cuda) |
| Debian · Ubuntu | [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur_0.1.0-beta.6-1_amd64.deb) | [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur-cuda_0.1.0-beta.6-1_amd64.deb) |
| Fedora · Rocky | [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur-0.1.0-beta.6-1.x86_64.rpm) | [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur-cuda-0.1.0-beta.6-1.x86_64.rpm) |
| Arch Linux | [CPU package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur-0.1.0beta.6-1-x86_64.pkg.tar.zst) | [CUDA package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/fulgur-cuda-bin-0.1.0beta.6-1-x86_64.pkg.tar.zst) |
| C SDK | [CPU SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/Fulgur-0.1.0-beta.6-linux-x86_64-cpu-sdk.tar.gz) | [CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/Fulgur-0.1.0-beta.6-linux-x86_64-cuda-sdk.tar.gz) |

[Install and verify](docs/install.md#standalone-executables) ·
[SHA256SUMS](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/SHA256SUMS) ·
[Notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.6/Fulgur-0.1.0-beta.6-linux-NOTICES.txt) ·
[All downloads](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0-beta.6) ·
[Build from source](docs/build.md)

## C & CUDA SDK

Link from C or C++ with CMake or `pkg-config` (`fulgur` / `fulgur-cuda`). The
software library builds without CUDA.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

- **Host buffers & batches** ([`fulgur.h`](include/fulgur.h)) — Single-buffer,
  batched (`fg_compress_batch`, `fg_decompress_batch`), checked, and
  allocation-free inspection (`fg_inspect`, `fg_inspect_stream`).
- **Streaming I/O** ([`fulgur.h`](include/fulgur.h)) — Synchronous read/write
  callbacks with pipelined CPU/CUDA execution and bounded memory.
- **CUDA device buffers** ([`fulgur_cuda.h`](include/fulgur_cuda.h)) —
  Zero-copy VRAM compression and decompression on a caller-provided
  `cudaStream_t`, plus workspace trimming (`fg_cuda_encoder_trim`,
  `fg_cuda_decoder_trim`).

[C SDK quick start](docs/build.md#sdk-quick-start) ·
[pkg-config](docs/build.md#build-with-pkg-config) ·
[Format specification](docs/format.md)

## Format compatibility

Newer Fulgur readers decode all earlier `.fg` formats. Upgrade readers before
enabling a writer that uses a newer format version (`v17` for CUDA Balanced and
`v18` for CUDA High require `0.1.0-beta.4` or newer; use `-l fast` for `v7`
compatibility with older readers). Run `fulgur --info archive.fg` to inspect
version, inner archive format, checksum status, and decoded size without
extracting.

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
