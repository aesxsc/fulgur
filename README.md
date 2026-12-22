# ![Fulgur](assets/fulgur-masthead.svg)

**Compress on an NVIDIA GPU. Restore on any CPU.** Fulgur is a lossless
compressor for files, pipes, and CUDA buffers. An archive written by the GPU
encoder is an ordinary `.fg` file; the static CPU executable restores it on
machines with no NVIDIA driver.

On the billion-byte Wikipedia benchmark `enwik9`, the default **High** preset
runs daemonless in a single CLI process in 0.48 s (`auto`, 27.4% stored via
adaptive CPU→GPU handoff, **2,094 MB/s** — faster than `lz4 -1` at 0.49 s) or
0.48 s (`cuda`, 27.2% stored, 12.8% smaller than `zstd -3`), and restores on
any CPU in 0.43 s (1.73× faster than `zstd -3` decompresses its own output).
For archival storage, **Extreme** packs the same billion bytes into **16.4%**
of the original size (29.7% smaller than `xz -6` at 4.85× the encode speed).
On smaller files, default daemonless `auto` compresses immediately on the CPU
without waiting on CUDA driver startup, launching GPU initialization
asynchronously only when hardware-aware cost modeling predicts a win. An
optional per-user Linux resident worker (`fulgur daemon`) removes the NVIDIA
driver startup floor altogether for repeated CLI runs.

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

Measured with Fulgur 0.1.0-rc.2 on Linux with a Ryzen 9 5900XT (16 cores) and
an RTX 4070 Ti SUPER (CUDA 13.5). Every restored byte was verified outside the
timed interval. Throughput uses decimal MB/s or GB/s of uncompressed input, and
each section states its execution boundary. Raw trials live in
[`bench/public/`](bench/public/).

### `enwik9` (1,000,000,000 bytes)

Fresh daemonless CLI process per direction, files on tmpfs. All Fulgur archives
were restored with the static CPU-only executable.

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| **Fulgur Extreme** (CUDA) | 164,034,776 | 16.4% | 174 | 166 |
| `xz -6 -T0` | 233,403,104 | 23.3% | 36 | 1,486 |
| `zstd -19 -T0` | 235,328,939 | 23.5% | 24 | 1,414 |
| **Fulgur High** (CUDA) | 272,070,421 | 27.2% | 2,071 | 2,299 |
| **Fulgur High** (daemonless `auto`) | 273,645,700 | 27.4% | **2,094** | **2,338** |
| Fulgur High (CPU) | 309,150,001 | 30.9% | 805 | 2,429 |
| `zstd -3 -T0` | 312,109,709 | 31.2% | 1,822 | 1,351 |
| `lz4 -1` | 506,335,921 | 50.6% | 2,044 | 2,213 |

Extreme trades restore speed (166 MB/s on CPU, slower than every peer here
except `bzip2 -9`) for archival density. Runs over 5 s executed once; faster
entries are medians of three runs.

[![enwik9 archive size, encode throughput, and CPU restore speed](assets/performance-enwik9.svg)](docs/performance.md#large-text-compression-benchmark)

<details>
<summary>Reproduce</summary>

```sh
python3 bench/wikipedia.py enwik9 results.json \
  --cpu ./fulgur-linux-x86_64-static --cuda ./fulgur-linux-x86_64-cuda \
  --mode auto-high --mode cuda-high --mode cuda-extreme --mode cpu-high --mode cpu-extreme \
  --mode zstd3 --mode zstd19 --mode xz --mode bzip2 --mode gzip --mode lz4
```

</details>

### Everyday daemonless CLI, folders & optional resident worker

On Linux, NVIDIA's kernel driver imposes an unavoidable ~150–175 ms cold
context-setup floor per fresh process across both CUDA and Vulkan Compute.
Default `fulgur` (`--backend auto`, no daemon) hides that floor without fixed
size cutoffs: CPU compression begins immediately, CUDA initializes
asynchronously only when remaining work and live CPU throughput predict a win,
and large streams hand off mid-stream into wire-compatible `FULG v19`/`v17`/`v7`
records. Directory archives (`-a`) stream straight through the same path, and
recursive runs (`-r`) initialize CUDA at most once per invocation.

| Workload (tmpfs, fresh CLI) | Daemonless `auto` | Resident `auto` | Cold `cuda` | `zstd -3 -T0` | `lz4 -1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 MB (`go.tar` slice) | **5.9 ms** (11.8%) | 5.5 ms (11.8%) | 175.6 ms (9.6%) | 4.7 ms (11.2%) | 2.1 ms (22.2%) |
| 8 MB (`go.tar` slice) | **13.7 ms** (9.8%) | 13.8 ms (9.8%) | 174.9 ms (7.9%) | 16.0 ms (9.6%) | 7.8 ms (18.8%) |
| 16 MB (`go.tar` slice) | **31.3 ms** (23.2%) | 27.9 ms (23.2%) | 176.5 ms (19.0%) | 39.8 ms (23.7%) | 15.2 ms (36.4%) |
| 151 MB (`whisper-tiny` FP32) | **97.1 ms** (42.7%) | **49.9 ms** (42.7%) | 227.4 ms (42.7%) | 150.6 ms (58.4%) | 113.8 ms (94.1%) |
| 1,000 MB (`enwik9`) | **488.6 ms** (27.4%) | **295.5 ms** (27.2%) | 491.9 ms (27.2%) | 559.8 ms (31.2%) | 528.2 ms (50.6%) |
| Folder `-a` (9,764 files, 212 MB) | **339.6 ms** (24.5%) | — | 341.8 ms (23.9%) | 206.2 ms (27.0%) | 265.2 ms (40.4%) |
| Folder `-r` (60 × 4 MB, 240 MB) | **337.4 ms** (25.4%) | — | 346.1 ms (24.9%) | — | — |

On 32–200 MB cold single files on a 16-core host, `zstd -3 -T0` and `lz4 -1`
finish faster than daemonless Fulgur while storing more bytes; starting the
optional per-user resident worker (`fulgur daemon start`) brings 64 MB to
**26.8 ms** and 200 MB to **69.2 ms**, and raises aggregate 33-file holdout
encoding from 1,073 MB/s to **2,622 MB/s** (**1.87× faster than `zstd -3`**
and **1.49× faster than `lz4 -1`**).

[![Everyday single-process CLI latency and holdout comparison](assets/performance-daemonless.svg)](docs/performance.md#daemonless-single-process-cli-and-optional-resident-worker)

<details>
<summary>Reproduce</summary>

```sh
python3 bench/daemonless_compare.py daemonless.json \
  --cuda ./fulgur-linux-x86_64-cuda --cpu ./fulgur-linux-x86_64-static
```

</details>

### Real-world corpora

High compared against `zstd -3 -T0` across three frozen corpora on tmpfs, with
every Fulgur archive restored by the static CPU executable.

| Corpus | Boundary | Fulgur High | `zstd -3` | Throughput (enc / dec MB/s) |
| --- | --- | ---: | ---: | --- |
| 33 unseen files, 14 categories (4.60 GB) | daemonless, 1 proc/file | **57.61%** (`auto`) | 61.17% | 1,073 / 1,930 vs 1,402 / 1,606 |
| 33 unseen files, 14 categories (4.60 GB) | resident worker, 1 proc/file | **56.93%** (`auto`) | 61.17% | **2,622** / 1,850 vs 1,402 / 1,606 |
| 18 production files (10.37 GB) | daemonless, 1 proc/file | **36.70%** (`auto`) | 40.71% | 1,776 / 2,375 vs 1,841 / 1,700 |
| 18 production files (10.37 GB) | resident worker, 1 proc/file | **36.43%** (`auto`) | 40.71% | **3,176** / 2,310 vs 1,841 / 1,700 |
| 15 files (3.54 GB) | one batch command | **60.93%** (`auto`) | 67.27% | 2,339 / 1,712 vs 1,439 / 1,674 |

On the frozen 33-file holdout, default daemonless High (`--backend auto`)
produced smaller archives than `zstd -3` in **12 of 14 categories** (−163.7 MB
overall), stayed within 0.05% on documents (+0.04% relative), and used more
space only on small plain-text files (+4.29%). With `--backend cuda`, High
stored 56.90% and beat `zstd -3` in all 14 categories; with the optional
resident worker active, default `auto` reached 56.93% at 2,622 MB/s encode.

The 18-file 2026 suite spans BF16/FP32/Q4 ML weights, observability logs,
tabular CSV, an Ubuntu 24.04 OCI rootfs, Linux 6.12, firmware blobs, raw PCM
and RGB media, and `enwik9`. Daemonless `auto` saved 415.4 MB over `zstd -3`
at 1,776 MB/s encode and 2,375 MB/s CPU restore (1.40× faster restore); CUDA
High and resident `auto` saved 443.5 MB (36.43% stored), with resident `auto`
reaching **3,176 MB/s** encode (**1.73× faster than `zstd -3`** and **1.59×
faster than `lz4 -1`**). `zstd -3` stored slightly less on precompressed media.
On `HDFS.log` (1.58 GB), CUDA Extreme reached 3.98% stored at 507 MB/s encode
and 531 MB/s CPU restore.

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
| Host buffers, PCIe included (15 files, 3.54 GB) | **60.78%** | 4.48 GB/s | 9.59 GB/s | nvCOMP Zstd-256k: 69.51% at 1.78 / 5.87 GB/s |
| Resident VRAM, zero host copies (7 samples, 734 MB) | **52.85%** | 4.80 GB/s | 17.16 GB/s | nvCOMP LZ4: 77.43% at 5.13 / **39.11 GB/s** |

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
| **Standalone** | [**Static executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur-linux-x86_64-static) | [**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur-linux-x86_64-cuda) |
| Debian · Ubuntu | [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur_0.1.0-rc.2-1_amd64.deb) | [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur-cuda_0.1.0-rc.2-1_amd64.deb) |
| Fedora · Rocky | [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur-0.1.0-rc.2-1.x86_64.rpm) | [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur-cuda-0.1.0-rc.2-1.x86_64.rpm) |
| Arch Linux | [CPU package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur-0.1.0rc.2-1-x86_64.pkg.tar.zst) | [CUDA package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/fulgur-cuda-bin-0.1.0rc.2-1-x86_64.pkg.tar.zst) |
| C SDK | [CPU SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/Fulgur-0.1.0-rc.2-linux-x86_64-cpu-sdk.tar.gz) | [CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/Fulgur-0.1.0-rc.2-linux-x86_64-cuda-sdk.tar.gz) |

[Install and verify](docs/install.md#standalone-executables) ·
[SHA256SUMS](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/SHA256SUMS) ·
[Notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.2/Fulgur-0.1.0-rc.2-linux-NOTICES.txt) ·
[All downloads](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0-rc.2) ·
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
