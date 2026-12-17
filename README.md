# ![Fulgur](assets/fulgur-masthead.svg)

Fulgur is a lossless compressor for files, directories and streams, with a CLI
and a standalone C library. It runs on NVIDIA GPUs and CPUs. Every archive
compressed on a GPU restores byte-for-byte on a CPU without CUDA or an NVIDIA
driver.

[Download](#download--linux-x86-64) · [Quick start](#quick-start) ·
[Performance](#performance) · [C & CUDA SDK](#c--cuda-sdk) ·
[Python](#python) · [Build from source](docs/build.md)

## Performance

Throughput depends on encoder reuse, data transfers and process startup. All
measurements below verify byte-exact reconstruction; timing boundaries are
documented per workload.

[![Fulgur performance overview: warm GPU host SDK vs nvCOMP 6.1 and cold single-file CLI vs Zstandard 1.6.0 and LZ4 1.11.1.](assets/performance-overview.svg)](docs/performance.md)

- **Warm GPU host SDK** (15 real files, 3.54 GB, host–GPU transfers included):
  Fulgur High encodes at **4.46 GB/s**, restores on GPU at **9.43 GB/s** and
  stores **61.7%** — **2.5× faster** to encode, **1.6× faster** to restore and
  **11.3% smaller** than nvCOMP Zstandard-256k (1.76 / 5.79 GB/s, 69.5%), while
  beating nvCOMP LZ4 on all three axes. Fulgur Balanced reaches **5.77 GB/s**
  encode / **9.26 GB/s** GPU restore at **64.1%**; Fast reaches **6.50 GB/s**
  at 83.0% (larger than nvCOMP LZ4's 81.0%).
- **Single-process CLI batch** (15 real files, 3.54 GB, RAM-backed with stream
  checksums): Fulgur High runs at **2,517 MB/s** encode / **2,005 MB/s**
  restore at **61.7%** stored, beating 32-thread `zstd -3 -T0` on encode
  (1,560 MB/s), restore (1,709 MB/s) and size (67.3%).
- **Cold single-file CLI** (33 unseen holdout files, 4.60 GB, fresh process per
  file): Default `fulgur` (`auto` + `high`) runs at **1,161 MB/s** encode /
  **1,613 MB/s** restore at **58.65%** stored — beating `zstd -6 -T0` on both
  speed (+25%) and size (−46.7 MB) and saving **115.8 MB (−4.1%)** vs
  `zstd -3 -T0`. Zstandard 1 and LZ4 remain faster for cold single-file speed,
  and Zstandard compresses repetitive logs and plain text smaller.

[Full benchmarks, device-memory results, per-file breakdowns and replay scripts](docs/performance.md)

## Quick start

Compress, inspect, verify and restore a file (defaults to `high` preset with
automatic CPU/GPU routing and whole-stream XXH3-128 checksums):

```sh
fulgur data.csv
fulgur --info data.csv.fg
fulgur --test data.csv.fg
fulgur -d -o restored.csv data.csv.fg
cmp data.csv restored.csv
```

Original files are kept by default (`-k`), existing destinations are protected
unless `-f` is given, and shell completions ship for Bash, Zsh and Fish.

Automatic backend selection uses the CPU on smaller single-file jobs (under
256 MiB for `high`/`balanced` or 1 GiB for `fast` on wide CPUs) to avoid CUDA
startup overhead, and switches to the GPU for larger files and batches. Force
GPU execution with `--backend cuda`:

```sh
fulgur --backend cuda -l high -v dataset.bin
```

| Task | Command |
| --- | --- |
| Compress one file | `fulgur data.csv` |
| Choose speed or ratio | `fulgur -l fast data.csv` · `fulgur -l high data.csv` |
| Compress many files in one process | `fulgur -l high monday.db tuesday.db wednesday.db` |
| Pack and extract a directory | `fulgur -a -o photos.tar.fg photos/` · `fulgur -x -o restored photos.tar.fg` |
| List archive contents | `fulgur --list -v photos.tar.fg` |
| Inspect metadata without decoding | `fulgur --info photos.tar.fg` |
| Stream through pipes | `fulgur < data.bin > data.bin.fg` · `fulgur -dc a.fg b.fg > joined.bin` |
| Local hardware benchmark | `fulgur bench` |

`fulgur bench` runs a ~22-second self-contained diagnostic across CPU and CUDA
paths on generated data and verifies every restored byte.

[CLI reference](docs/usage.md) · [Streams and pipes](docs/usage.md#streams-and-scripts) ·
[Integrity](docs/usage.md#verify-an-archive) · [Benchmark guide](docs/benchmark.md)

## Download · Linux x86-64

CPU and CUDA editions share the `.fg` format. The static CPU executable has no
shared-library dependencies. The CUDA executable requires glibc 2.34+ and a
compatible NVIDIA driver for GPU acceleration (verified across Turing through
Blackwell, SM 7.5–12.0, including multi-GPU hosts), and falls back to the CPU
when no GPU is present.

| Package | CPU | NVIDIA GPU |
| --- | --- | --- |
| **Standalone** | [**Static executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur-linux-x86_64-static) | [**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur-linux-x86_64-cuda) |
| Debian · Ubuntu | [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur_0.1.0-beta.4-1_amd64.deb) | [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur-cuda_0.1.0-beta.4-1_amd64.deb) |
| Fedora · Rocky | [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur-0.1.0-beta.4-1.x86_64.rpm) | [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur-cuda-0.1.0-beta.4-1.x86_64.rpm) |
| Arch Linux | [CPU package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur-0.1.0beta.4-1-x86_64.pkg.tar.zst) | [CUDA package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/fulgur-cuda-bin-0.1.0beta.4-1-x86_64.pkg.tar.zst) |
| C SDK | [CPU SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/Fulgur-0.1.0-beta.4-linux-x86_64-cpu-sdk.tar.gz) | [CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/Fulgur-0.1.0-beta.4-linux-x86_64-cuda-sdk.tar.gz) |

[Install and verify](docs/install.md#standalone-executables) ·
[SHA256SUMS](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/SHA256SUMS) ·
[Notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.4/Fulgur-0.1.0-beta.4-linux-NOTICES.txt) ·
[All downloads](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0-beta.4) ·
[Build from source](docs/build.md)

## C & CUDA SDK

Link Fulgur from C or C++ with CMake or `pkg-config`. The software library
builds without CUDA.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

- **Host buffers** ([`fulgur.h`](include/fulgur.h)) — Reusable encoders,
  checked buffers and structural inspection (`fg_inspect`, `fg_inspect_stream`).
- **Streaming I/O** ([`fulgur.h`](include/fulgur.h)) — Synchronous read/write
  callbacks with pipelined CPU/CUDA execution and bounded memory.
- **CUDA device buffers** ([`fulgur_cuda.h`](include/fulgur_cuda.h)) —
  Zero-copy compression and decompression between GPU allocations on a
  caller-provided `cudaStream_t`.

[C SDK quick start](docs/build.md#sdk-quick-start) ·
[pkg-config](docs/build.md#build-with-pkg-config) ·
[Format specification](docs/format.md)

## Python

Install the CPython extension (`bindings/python`, Python 3.9+, zero runtime
dependencies) for zero-copy host buffers (NumPy, `memoryview`, `bytearray`) and
zero-copy CUDA device arrays (`__cuda_array_interface__` for CuPy and PyTorch):

```sh
python -m pip install ./bindings/python -Ccmake.define.FULGUR_CUDA=ON
```

```python
import fulgur as fg

frame = fg.compress(data, checked=True)
restored = fg.decompress(frame, max_output_size=len(data))

# Zero-copy GPU device buffers (CuPy / PyTorch)
with fg.CudaEncoder("high", device=0) as enc, fg.CudaDecoder(0) as dec:
    n = enc.compress_into(d_src, d_packed, stream=stream_ptr)
    dec.decompress_into(d_packed[:n], d_out, stream=stream_ptr)
```

[Python binding guide](bindings/python/README.md)

## Format compatibility

Newer Fulgur readers decode all earlier `.fg` formats. Upgrade readers before
enabling a writer that uses a newer format version (`v17` for CUDA Balanced and
`v18` for CUDA High require a `0.1.0-beta.4` or newer reader; use `-l fast` for
`v7` compatibility with older readers).

Run `fulgur --info archive.fg` to inspect format version, inner archive codec,
checksum status and decoded size without extracting.

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
