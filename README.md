# ![Fulgur](assets/fulgur-masthead.svg)

Fast, high-density lossless compression for NVIDIA GPUs and CPUs — beating
nvCOMP on speed and size, outpacing multi-threaded Zstandard, and restoring
every GPU archive byte-for-byte on any CPU without CUDA or an NVIDIA driver.

[Quick start](#quick-start) · [Performance](#performance) ·
[Download](#download--linux-x86-64) · [C & CUDA SDK](#c--cuda-sdk) ·
[Build from source](docs/build.md)

## Quick start

Use **High** for everyday compression or **Extreme** when archive size comes
first. The CLI keeps the original, adds a whole-stream XXH3-128 checksum and
selects a backend automatically.

```sh
fulgur dataset.csv                        # High writes dataset.csv.fg
fulgur --preset extreme archive.tar       # Extreme writes archive.tar.fg
fulgur --info archive.tar.fg              # inspect without extracting
fulgur -d -o restored.tar archive.tar.fg  # restore on a CPU
fulgur -a -o backup.tar.fg logs/          # pack a directory
fulgur bench                              # measure this machine
```

To compress files individually, use `-r`. Fulgur batches small files automatically.

```sh
mkdir -p compressed && fulgur -r --output-dir-flat compressed data/
```

### Python (host buffers & zero-copy GPU tensors)

Install the Python 3.9+ extension with CUDA support for Fast, Balanced and High.
Extreme runs on the CPU with this build. For CUDA Extreme, use the
[CUDA SDK or build with libcubwt](bindings/python/README.md).

```sh
python -m pip install ./bindings/python -Ccmake.define.FULGUR_CUDA=ON
```

```python
import fulgur as fg

data = b"Fulgur" * 1000
packed = fg.compress(data, level="extreme", checked=True)
assert fg.decompress(packed) == data
```

For GPU tensors, pass device buffers and a CUDA stream directly.

```python
with fg.CudaEncoder("high") as enc, fg.CudaDecoder() as dec:
    n = enc.compress_into(gpu_src, gpu_buf, stream=stream_ptr)
    dec.decompress_into(gpu_buf[:n], gpu_out, stream=stream_ptr)
```

[CLI reference](docs/usage.md) · [Python guide](bindings/python/README.md) ·
[Built-in benchmark](docs/benchmark.md)

## Performance

### Extreme on Wikipedia text

**Fulgur Extreme** (`--preset extreme`) compressed `enwik9` to
**190,843,307 bytes** (**1.5267 bpb**) on CUDA — **44.5 MB smaller** than
`zstd -19 -T0` at **2.87×** the encode speed (**64.80 vs 22.60 MB/s**), and
**42.6 MB smaller** than `xz -6 -T0` at **1.86×** the encode speed
(**64.80 vs 34.84 MB/s**). Zstandard and XZ decode faster.

CUDA Extreme also produced smaller archives in less time than `zstd -19 -T0`
on the [CPython and Go tarballs and Whisper Tiny weights](docs/performance.md#extreme-on-archives-and-model-weights).
On Whisper Tiny it stored **42.69%** of the input against **49.36%** for
Zstandard. High edged out Extreme at **42.68%** on those weights.

Matt Mahoney’s [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html)
uses 1,000,000,000 bytes of Wikipedia XML. These are archive sizes alone.
The official score also counts the packaged decompressor.

| Encoder | Archive bytes | Stored | Bits/byte | Encode MB/s | CPU decode MB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA)** | 190,843,307 | 19.084% | 1.5267 | 64.80 | 144.02 |
| `xz -6` | 233,403,104 | 23.340% | 1.8672 | 34.84 | 1,361.21 |
| `zstd -19` | 235,328,939 | 23.533% | 1.8826 | 22.60 | 1,410.92 |
| **Fulgur Extreme (CPU)** | 237,582,123 | 23.758% | 1.9007 | 15.03 | 218.99 |
| `bzip2 -9` | 253,977,891 | 25.398% | 2.0318 | 22.36 | 46.96 |
| **Fulgur High (CUDA)** | 274,830,954 | 27.483% | 2.1986 | 2,179.41 | 2,474.53 |
| `zstd -3` | 312,109,709 | 31.211% | 2.4969 | 1,715.21 | 1,341.48 |
| **Fulgur High (CPU)** | 312,506,867 | 31.251% | 2.5001 | 883.55 | 2,465.90 |

Each encode and decode starts a fresh process with files on Linux tmpfs.
Fulgur uses the CPU-only decoder for every archive. Peers use their native
decoders. All restores passed MD5 and byte-for-byte comparisons on a
Ryzen 9 5900XT and RTX 4070 Ti SUPER.

[Full enwik9 and enwik8 results, wall times and flags](docs/performance.md#large-text-compression-benchmark)

### High for throughput

On `enwik9`, CUDA High led every encoder tested at **2,179.41 MB/s** encode
and **2,474.53 MB/s** portable CPU decode — faster than `lz4 -1`
(1,957.18 / 2,216.17 MB/s) in both directions while storing **27.48%**
instead of **50.63%**, and beating `zstd -3 -T0` on both speed and size
(−37.3 MB).

On the [33-file holdout](docs/performance.md#one-process-per-file) (4.60 GB,
fresh process per file), default High stored **58.32%** at **1,362 MB/s**
encode and **1,896 MB/s** decode — beating `zstd -6 -T0` by **62.2 MB**
(59.67%) and **+54.6%** encode speed, and beating `zstd -3 -T0` across
**10 of 14 categories** (**−131.3 MB**). LZ4 1 and `zstd -1 -T0` remain
faster on cold single-file encodes.

In **one CLI batch** of 15 files (3.54 GB on tmpfs), High encoded at
**2,405 MB/s** and decoded at **1,962 MB/s**, storing **61.68%**.
`zstd -3 -T0` reached 1,477 and 1,697 MB/s and stored 67.27%.
On [1,000 files of 64 KiB each](docs/performance.md#small-directories),
`fulgur -r` encoded at 322.6 MB/s against 215.1 MB/s for `zstd -3 -T0 -r`.

With **reused host buffers**, High encoded at **4.79 GB/s** and decoded
at **9.73 GB/s** including PCIe transfers, saving **277.6 MB** against
nvCOMP Zstd-256k on 3.54 GB. With **data in GPU memory**, High reached
**5.42 GB/s** encode and **19.29 GB/s** decode on 734 MB. Fast led encoding
at **13.23 GB/s**. nvCOMP LZ4 led GPU decoding at **39.56 GB/s**.

[![Host SDK, device memory and single-file CLI results](assets/performance-overview.svg)](docs/performance.md)

[All benchmarks and category results](docs/performance.md)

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

Newer Fulgur readers decode earlier `.fg` formats. Run `fulgur --info archive.fg`
to inspect the version, inner archive format, checksum status and decoded size
without extracting the file.

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
