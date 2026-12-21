# ![Fulgur](assets/fulgur-masthead.svg)

**Compress on an NVIDIA GPU. Restore on any CPU.** Fulgur is a lossless
compressor for files, pipes, and CUDA buffers. An archive written by the GPU
encoder is an ordinary `.fg` file; the static CPU executable restores it on
machines with no NVIDIA driver.

On the billion-byte Wikipedia benchmark `enwik9`, the default **High** preset
compresses on the GPU in 0.48 s and stores 27.2% of the input (12.8% smaller
than `zstd -3`), then restores on a CPU in 0.41 s (1.80× faster than `zstd -3`
decompresses its own output). For archival storage, **Extreme** packs the same
billion bytes into **16.4%** of the original size (29.7% smaller than `xz -6`
at 5.2× the encode speed).

[Download](#download--linux-x86-64) · [Performance](#performance) ·
[Usage](#usage) · [C & CUDA SDK](#c--cuda-sdk) ·
[Format & recovery](#format--recovery) · [Build from source](docs/build.md)

```sh
fulgur --verify dataset.csv                  # write dataset.csv.fg, read it back, then publish
fulgur --info dataset.csv.fg                 # format version, checksum status, decoded size
fulgur -d -o restored.csv dataset.csv.fg     # restore on any CPU
fulgur bench --compare zstd,lz4,xz ./data/   # byte-verified benchmark on your own files
```

## Performance

Measured with Fulgur 0.1.0-rc.1 on Linux with a Ryzen 9 5900XT (16 cores) and
an RTX 4070 Ti SUPER (CUDA 13.5). Every restored byte was verified outside the
timed interval. Throughput uses decimal MB/s or GB/s of uncompressed input, and
each section states its execution boundary. Raw trials live in
[`bench/public/`](bench/public/).

### `enwik9` (1,000,000,000 bytes)

Fresh CLI process per direction, files on tmpfs. All Fulgur archives were
restored with the static CPU-only executable.

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| **Fulgur Extreme** (CUDA) | 164,034,776 | 16.4% | 189 | 171 |
| `xz -6 -T0` | 233,403,104 | 23.3% | 36 | 1,514 |
| `zstd -19 -T0` | 235,328,939 | 23.5% | 24 | 1,407 |
| **Fulgur High** (CUDA) | 272,070,421 | 27.2% | 2,082 | 2,449 |
| Fulgur High (CPU) | 309,150,001 | 30.9% | 819 | 2,507 |
| `zstd -3 -T0` | 312,109,709 | 31.2% | 1,965 | 1,360 |
| `lz4 -1` | 506,335,921 | 50.6% | 2,163 | 2,263 |

Extreme trades restore speed (171 MB/s on CPU, slower than every peer here
except `bzip2 -9`) for archival density. Runs over 5 s executed once; faster
entries are medians of three runs.

[![enwik9 archive size, encode throughput, and CPU restore speed](assets/performance-enwik9.svg)](docs/performance.md#large-text-compression-benchmark)

<details>
<summary>Reproduce</summary>

```sh
python3 bench/wikipedia.py enwik9 results.json \
  --cpu ./fulgur-linux-x86_64-static --cuda ./fulgur-linux-x86_64-cuda \
  --mode cuda-high --mode cuda-extreme --mode cpu-high --mode cpu-extreme \
  --mode zstd3 --mode zstd19 --mode xz --mode bzip2 --mode gzip --mode lz4
```

</details>

### Real-world corpora

High compared against `zstd -3 -T0` across three frozen corpora on tmpfs, with
every Fulgur archive restored by the static CPU executable.

| Corpus | Boundary | Fulgur High | `zstd -3` | Throughput (enc / dec MB/s) |
| --- | --- | ---: | ---: | --- |
| 33 unseen files, 14 categories (4.60 GB) | process per file | **57.67%** (`auto`) | 61.17% | 1,115 / 1,992 vs 1,472 / 1,591 |
| 18 production files (10.37 GB) | process per file | **36.43%** (`cuda`) | 40.71% | 1,611 / 2,313 vs 1,883 / 1,703 |
| 15 files (3.54 GB) | one batch command | **60.78%** (`auto`) | 67.27% | 2,362 / 2,071 vs 1,548 / 1,720 |

On the frozen 33-file holdout, default High (`--backend auto`) produced smaller
archives than `zstd -3` in 11 of 14 categories, stayed within 0.05% on
documents (+0.04% relative), and used more space on logs (+4.20%) and plain
text (+4.29%). With `--backend cuda`, High stored 56.90% and beat `zstd -3` in
all 14 categories.

The 18-file 2026 suite spans BF16/FP32/Q4 ML weights, observability logs,
tabular CSV, an Ubuntu 24.04 OCI rootfs, Linux 6.12, firmware blobs, raw PCM
and RGB media, and `enwik9`. High saved 443.5 MB over `zstd -3` while restoring
1.36× faster on CPU; `zstd -3` stored slightly less on precompressed media and
encoded faster in aggregate. On `HDFS.log` (1.58 GB), CUDA Extreme reached
3.98% stored at 428 MB/s encode and 524 MB/s CPU restore.

<details>
<summary>Reproduce</summary>

```sh
python3 bench/run.py holdout.json --suite fulgur \
  --corpus real-general-v2-holdout --scratch-root /dev/shm \
  --fulgur ./fulgur-linux-x86_64-cuda --fulgur-decoder ./fulgur-linux-x86_64-static \
  --fulgur-point auto-high --fulgur-point cuda-high --fulgur-point cpu-high \
  --cpu-configuration zstd3-auto --cpu-configuration zstd6-auto --cpu-configuration lz4-1-auto

python3 bench/run.py workloads-2026.json --suite fulgur \
  --corpus real-workloads-2026 --runs 1 --scratch-root /dev/shm \
  --fulgur ./fulgur-linux-x86_64-cuda --fulgur-decoder ./fulgur-linux-x86_64-static \
  --fulgur-point auto-high --fulgur-point cuda-high --fulgur-point cpu-high \
  --cpu-configuration zstd3-auto --cpu-configuration zstd6-auto --cpu-configuration lz4-1-auto

python3 bench/batch_compare.py ./fulgur-linux-x86_64-cuda batch.json \
  --corpus real-general-v1-dev --scratch-root /dev/shm \
  --decoder ./fulgur-linux-x86_64-static --restore-file
```

</details>

### CUDA SDK vs nvCOMP 6.1

Reused encoders, with context initialization excluded from the timed interval.

| Boundary | Fulgur High | Encode | GPU decode | Peer reference |
| --- | ---: | ---: | ---: | --- |
| Host buffers, PCIe included (15 files, 3.54 GB) | **60.78%** | 4.49 GB/s | 9.74 GB/s | nvCOMP Zstd-256k: 69.51% at 1.77 / 5.85 GB/s |
| Resident VRAM, zero host copies (7 samples, 734 MB) | **52.85%** | 4.79 GB/s | 17.09 GB/s | nvCOMP LZ4: 77.43% at 5.12 / **39.22 GB/s** |

From host memory, High and Balanced were smaller and faster in both directions
than every nvCOMP 6.1 setting tested (one verbatim-heavy file decoded on CPU in
the High host run). On data already in VRAM, nvCOMP LZ4 and GDeflate 1 decode
faster than every Fulgur preset.

[![Throughput and archive size across GPU SDK and CLI workloads](assets/performance-overview.svg)](docs/performance.md)

<details>
<summary>Reproduce</summary>

```sh
python3 bench/gpu_compare.py ./build/fg_bench host.json \
  --corpus real-general-v1-dev \
  --codec fulgur-high --codec fulgur-balanced --codec fulgur-fast \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd \
  --codec nvcomp-zstd-256k --repeats 3 --sdk-decode

python3 bench/gpu_resident_compare.py ./build/fg_device_bench ./build/fg_bench \
  ~/fulgur-bench/general-v1/real-general-v1-dev device.json --scratch-root /dev/shm \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd-256k
```

</details>

[Full performance tables, 2026 workloads, and losing cases](docs/performance.md) ·
[Raw trials](bench/public/) · [Built-in benchmark](docs/benchmark.md)

## Usage

| Preset | Intended workload | Restore path |
| --- | --- | --- |
| `fast` | Peak throughput over archive size | CPU or GPU |
| `balanced` | Smaller output at near-Fast speed | CPU or GPU |
| **`high`** (default) | General files, pipes, backups, ML weights | CPU or GPU |
| `extreme` | Archival storage where size outweighs restore speed | CPU |

```sh
fulgur -l extreme archive.tar                    # write archive.tar.fg
fulgur -a -o backup.tar.fg logs/                 # pack a directory into a tar.fg archive
fulgur --list backup.tar.fg                      # verify and list members
fulgur -x -o recovered backup.tar.fg             # extract into a new directory
fulgur -a --sfx -o release.run ./app/            # checksummed self-extracting archive
fulgur -r --output-dir-flat compressed/ data/    # compress files individually in one batch
```

Source files are kept by default; `--rm` removes a source file only after
`--verify` confirms a byte-exact readback through the portable CPU decoder.
[CLI reference](docs/usage.md) · [Compression choices](docs/usage.md#compression-choices)

## Download · Linux x86-64

The CPU and CUDA editions share the `.fg` format. The static CPU executable has
no shared-library dependencies. The CUDA executable requires glibc 2.34+ and a
compatible NVIDIA driver for GPU acceleration, and falls back to CPU when no
GPU is present. [Verified GPU architectures](docs/performance.md#verified-gpu-architectures)

| Package | CPU | NVIDIA GPU |
| --- | --- | --- |
| **Standalone** | [**Static executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur-linux-x86_64-static) | [**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur-linux-x86_64-cuda) |
| Debian · Ubuntu | [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur_0.1.0-rc.1-1_amd64.deb) | [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur-cuda_0.1.0-rc.1-1_amd64.deb) |
| Fedora · Rocky | [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur-0.1.0-rc.1-1.x86_64.rpm) | [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur-cuda-0.1.0-rc.1-1.x86_64.rpm) |
| Arch Linux | [CPU package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur-0.1.0rc.1-1-x86_64.pkg.tar.zst) | [CUDA package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/fulgur-cuda-bin-0.1.0rc.1-1-x86_64.pkg.tar.zst) |
| C SDK | [CPU SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/Fulgur-0.1.0-rc.1-linux-x86_64-cpu-sdk.tar.gz) | [CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/Fulgur-0.1.0-rc.1-linux-x86_64-cuda-sdk.tar.gz) |

[Install and verify](docs/install.md#standalone-executables) ·
[SHA256SUMS](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/SHA256SUMS) ·
[Notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.1/Fulgur-0.1.0-rc.1-linux-NOTICES.txt) ·
[All downloads](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0-rc.1) ·
[Build from source](docs/build.md)

## C & CUDA SDK

Link from C or C++ with CMake or `pkg-config` (`fulgur` / `fulgur-cuda`). The
software library builds without CUDA.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

- **Host buffers and batches** ([`fulgur.h`](include/fulgur.h)) — Single-buffer,
  batched (`fg_compress_batch`, `fg_decompress_batch`), checked mode, and
  allocation-free inspection (`fg_inspect`, `fg_inspect_stream`).
- **Streaming I/O** ([`fulgur.h`](include/fulgur.h)) — Synchronous read/write
  callbacks with pipelined CPU or CUDA execution and bounded memory.
- **CUDA device buffers** ([`fulgur_cuda.h`](include/fulgur_cuda.h)) —
  VRAM-to-VRAM compression and decompression on a caller-provided
  `cudaStream_t`, with workspace trimming (`fg_cuda_encoder_trim`,
  `fg_cuda_decoder_trim`).

### Python

Build from an unpacked source tree with Python 3.9+, Python development
headers, and C11/C++17 compilers. CUDA builds accept CuPy arrays and PyTorch
tensors directly on Fast, Balanced, and High.

```sh
python -m pip install ./bindings/python
```

```python
import fulgur as fg

packed = fg.compress(data, level="high", checked=True)
assert fg.decompress(packed) == data
```

[C SDK quick start](docs/build.md#sdk-quick-start) ·
[pkg-config](docs/build.md#build-with-pkg-config) ·
[Python guide](bindings/python/README.md) ·
[CUDA arrays](bindings/python/README.md#cuda-arrays)

## Format & recovery

- **Wire specification** ([`docs/format.md`](docs/format.md)) — Complete
  version matrix, byte layouts, coding stages, checksum trailers, and recovery
  rules.
- **Compatibility fixtures** ([`tests/fixtures/`](tests/fixtures/README.md)) —
  25 SHA-256-pinned archives spanning `FULG` 1–19 and `FBW` 51–56 across CPU,
  CUDA, checked, unchecked, streaming, and tar-archive paths. Newer readers
  decode every earlier format.
- **Standalone rescue decoder** ([`rescue/`](rescue/README.md)) — One C++20
  source file and two bundled headers, requiring no CMake, CUDA, or external
  libraries. Recovers files, pipes, and raw `.tar` streams with `--info` and
  `--test`:

```sh
g++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue
```

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md) · [BSD 3-Clause](LICENSE) ·
[Third-party notices](licenses/third-party.md)

## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
