# Performance

| Workload | Fulgur result | Reference |
| --- | --- | --- |
| [`enwik9` (1.00 GB)](#enwik9) | High: 27.2% stored at 2,092 / 2,441 MB/s; Extreme: 17.6% at 185 / 179 MB/s | `zstd -3`: 31.2% at 1,952 / 1,373 MB/s; `xz -6`: 23.3% at 37 / 1,457 MB/s |
| [33-file holdout (4.60 GB)](#one-process-per-file) | Default High: 57.55% stored at 1,088 / 1,686 MB/s | `zstd -3`: 61.17% at 1,449 / 1,574 MB/s (12 of 14 categories smaller) |
| [18 production files (10.37 GB)](#18-production-files-2026) | CUDA High: 36.43% stored at 1,458 / 2,374 MB/s | `zstd -3`: 40.71% at 1,751 / 1,707 MB/s (−443.5 MB) |
| [GPU host buffers (3.54 GB)](#reused-encoders-on-host-buffers) | High: 60.78% stored at 4,492 / 9,743 MB/s (PCIe included) | nvCOMP Zstd-256k: 69.51% at 1,772 / 5,855 MB/s |
| [GPU device memory (734 MB)](#data-already-on-the-gpu) | High: 52.85% stored at 4,792 / 17,087 MB/s (VRAM only) | nvCOMP LZ4: 77.43% at 5,119 / 39,221 MB/s |

> **Provenance.** Measured with Fulgur 0.1.0-rc.1 on Linux with a Ryzen 9 5900XT
> (16 cores, 32 logical CPUs) and an RTX 4070 Ti SUPER with CUDA 13.5. Rates use
> uncompressed bytes and decimal MB/s or GB/s. Stored percentage is archive bytes
> divided by input bytes. Every measurement includes a separate byte-for-byte
> check of the restored data outside the timed interval. Raw trials are in
> `bench/public/rc1-*.json`.

Choose the section matching your execution boundary:

- **Command line** — [Wikipedia `enwik9`](#large-text-compression-benchmark),
  [18 production files (2026)](#18-production-files-2026),
  [33-file holdout](#one-process-per-file), or
  [single-command batches](#one-command-for-many-files).
- **CUDA SDK** — [host buffers including PCIe transfers](#reused-encoders-on-host-buffers)
  or [data already in GPU memory](#data-already-on-the-gpu).

## Large Text Compression Benchmark

Matt Mahoney’s [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html)
uses the first billion bytes of the English Wikipedia XML dump. The official
score adds a ZIP containing the decompressor to the `enwik9` archive size.
These tables count **archive bytes only** and report bits per input byte as
eight times the stored fraction. Rows are ordered by archive size.

### enwik9

1,000,000,000 bytes · MD5 `e206c3450ac99950df65bf70ef61a12d`

| Encoder | Archive bytes | Stored | Bits/byte | Encode s | Encode MB/s | CPU decode s | CPU decode MB/s | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA)** | 176,222,371 | 17.622% | 1.4098 | 5.4162 | 184.63 | 5.5934 | 178.78 | 1 |
| **Fulgur Extreme (CPU)** | 187,754,706 | 18.775% | 1.5020 | 120.4927 | 8.30 | 7.3549 | 135.96 | 1 |
| `xz -6` | 233,403,104 | 23.340% | 1.8672 | 27.1958 | 36.77 | 0.6862 | 1,457.30 | 1 |
| `zstd -19` | 235,328,939 | 23.533% | 1.8826 | 42.0051 | 23.81 | 0.7134 | 1,401.69 | 1 |
| `bzip2 -9` | 253,977,891 | 25.398% | 2.0318 | 44.7435 | 22.35 | 21.3584 | 46.82 | 1 |
| **Fulgur High (CUDA)** | 272,070,421 | 27.207% | 2.1766 | 0.4780 | 2,092.01 | 0.4096 | 2,441.14 | 3 |
| **Fulgur High (CPU)** | 307,010,794 | 30.701% | 2.4561 | 1.2615 | 792.68 | 0.5779 | 1,730.34 | 3 |
| `zstd -3` | 312,109,709 | 31.211% | 2.4969 | 0.5122 | 1,952.40 | 0.7282 | 1,373.21 | 3 |
| `gzip -6` | 323,742,882 | 32.374% | 2.5899 | 25.3333 | 39.47 | 2.5520 | 391.86 | 1 |
| `lz4 -1` | 506,335,921 | 50.634% | 4.0507 | 0.4635 | 2,157.31 | 0.4424 | 2,260.55 | 3 |

![enwik9 archive size, encode throughput, and CPU restore speed](../assets/performance-enwik9.svg)

### Choosing a preset for text

On `enwik9`, CUDA Extreme (`FBW v55`, 256 MiB members) stored 95,848,050 fewer
bytes than CUDA High (176,222,371 versus 272,070,421 bytes, 35.2% smaller),
encoding at 184.6 MB/s and restoring on a CPU at 178.8 MB/s. CUDA High encoded
at 2,092 MB/s and restored on a CPU at 2,441 MB/s (faster CPU restore than
`lz4 -1`). CPU High (`FULG v10`) stored 307,010,794 bytes — 5.10 MB smaller
than `zstd -3` — and CPU Extreme stored 187,754,706 bytes in bounded memory.

### How to read the text results

Each direction starts a fresh CLI process on Arch Linux. Input, archive, and
restored file all live on tmpfs (`/dev/shm`). Wall time includes process
startup, file I/O, and shutdown. The input MD5 is checked before timing. After
each decode, the runner checks the canonical MD5 and compares every byte outside
the timed interval.

Fulgur uses `-f --backend cuda` or `-f --backend cpu` with `-l high` or
`-l extreme`. The CPU-only executable handles CPU encoding and all Fulgur
restores (`-d -f -o restored`). Peers use their own decoders. Zstandard 1.6.0
and XZ 5.8.5 use `-T0` in both directions. Fulgur and LZ4 1.11.1 select worker
counts automatically. `gzip` 1.15 and `bzip2` 1.0.8 run single-threaded.

### Losing cases

Extreme restores on the CPU at 179 MB/s (CUDA archive) or 136 MB/s (CPU
archive), slower than every peer except `bzip2 -9`. CPU-only Extreme encodes
at 8.3 MB/s (serial 64 MiB sorting to stay under 800 MiB RSS), slower than
every peer. CPU-only High encodes at 793 MB/s, slower than `zstd -3` (1,952 MB/s)
and `lz4 -1` (2,157 MB/s).

### Reproduce

Use Python 3.11+ with `psutil`, the uncompressed `enwik9` file, and at least
3 GB free in `/dev/shm`. The [harness](../bench/wikipedia.py) checks the input
digest before timing and compares every restored byte.

```sh
python3 bench/wikipedia.py enwik9 results.json \
  --cpu ./fulgur-linux-x86_64-static --cuda ./fulgur-linux-x86_64-cuda \
  --mode cuda-high --mode cuda-extreme --mode cpu-high --mode cpu-extreme \
  --mode zstd3 --mode zstd19 --mode xz --mode bzip2 --mode gzip --mode lz4
```

[Exact times, commands, and verification for each trial](../bench/public/rc1-ltcb.json)

## 18 production files (2026)

The frozen `real-workloads-2026` suite spans 18 real files totaling **10.37 GB**
(10,369,035,949 bytes), disjoint from `real-general-v2-holdout`. It includes
`enwik9` (also reported separately above), BF16/FP32/Q4 ML weights,
observability logs, tabular CSV and JSONL, an uncompressed Ubuntu 24.04 OCI
rootfs layer, Linux 6.12, firmware blobs, Go toolchain, NetCDF arrays, raw PCM
audio, raw RGB images, Apache Parquet, and precompressed media. Each direction
runs in a fresh process on tmpfs with portable CPU restoration.

### Aggregate (all 18 files, 10.37 GB)

| Encoder | Archive bytes | Stored | Encode MB/s | CPU decode MB/s |
| --- | ---: | ---: | ---: | ---: |
| **Fulgur High (CUDA)** | 3,777,240,998 | 36.43% | 1,458 | 2,374 |
| **Fulgur High (auto)** | 3,788,523,484 | 36.54% | 1,482 | 2,334 |
| **Fulgur High (CPU)** | 3,972,897,053 | 38.32% | 955 | 2,081 |
| `zstd -6 -T0` | 4,078,785,422 | 39.34% | 1,268 | 1,778 |
| `zstd -3 -T0` | 4,220,734,624 | 40.71% | 1,751 | 1,707 |
| `lz4 -1 -T0` | 5,467,165,463 | 52.73% | 1,385 | 2,478 |

![Modern 2026 workloads: archive size compared with zstd -3](../assets/performance-workloads-2026.svg)

### Selected files: CUDA High vs `zstd -3` and CUDA Extreme

| Workload | Category | Size | CUDA High | `zstd -3` | CUDA Extreme (enc / dec MB/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| `enwik9` | Knowledge text | 1.00 GB | 27.2% | 31.2% | **17.6%** (185 / 179) |
| `smollm2-135m-bf16.safetensors` | ML weights (BF16) | 269 MB | **67.1%** | 78.2% | 67.5% (46 / 74) |
| `bert-base-uncased.safetensors` | ML weights (FP32) | 440 MB | **83.4%** | 92.5% | 84.1% (38 / 27) |
| `whisper-tiny.safetensors` | ML weights (FP32) | 151 MB | 42.7% | 58.4% | **42.6%** (65 / 94) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | ML weights (Q4) | 491 MB | **95.2%** | 97.2% | — |
| `HDFS.log` | Observability logs | 1.58 GB | 7.6% | 9.6% | **4.8%** (331 / 381) |
| `ghcn-2020.csv` | Tabular CSV | 1.33 GB | **10.7%** | 14.1% | — |
| `ubuntu-24.04-oci-amd64-root.tar` | OCI container rootfs | 84 MB | 28.0% | 31.8% | **24.8%** (68 / 84) |
| `go-1.25.1-linux.tar` | Toolchain | 217 MB | 21.9% | 25.7% | **18.4%** (104 / 116) |
| `linux-6.12.tar` | Source tree | 1.55 GB | **12.0%** | 14.3% | — |
| `librispeech-dev.s16le` | Raw PCM16 audio | 621 MB | 65.7% | 80.4% | **59.7%** (53 / 74) |
| `kodak-rgb.tar` | Raw RGB images | 28 MB | 54.5% | 66.4% | **46.8%** (39 / 60) |
| `nyc-yellow-2025-01.parquet` | Columnar Parquet | 59 MB | 99.5% | 99.6% | — |
| `librispeech-dev.flac` | Precompressed audio | 359 MB | 94.0% | **93.8%** | — |

### Losing cases

On floating-point safetensors checkpoints (`smollm2-135m-bf16.safetensors` and
`bert-base-uncased.safetensors`), CUDA High is both smaller and substantially
faster than CUDA Extreme (19–37× faster encode and 29–80× faster restore);
use `high` for floating-point model weights. On precompressed media
(`librispeech-dev.flac`, `big-buck-bunny.ogv`), `zstd -3` stored 0.02–0.20%
fewer relative bytes and encoded faster. Across all 18 files, `zstd -3 -T0` led
aggregate encode speed (1,751 versus 1,482 MB/s for `auto-high`), and `lz4 -1`
led aggregate restore (2,478 versus 2,374 MB/s).

[All 18-file High/CPU/peer trials](../bench/public/rc1-workloads-2026.json) ·
[Extreme 2026 trials](../bench/public/rc1-workloads-2026-extreme.json) ·
[Frozen 2026 manifest](../bench/real-workloads-2026-manifest.json)

## One process per file

The frozen holdout contains 33 files in 14 categories (4.60 GB). Each encode
and decode starts a new process. The harness prehashes the inputs and writes
archives and restored files to tmpfs, then checks every restored byte outside
the timed interval. Fulgur uses the indicated backend and preset with stream
checksums, and a separate CPU-only executable restores every Fulgur archive.
Zstandard and LZ4 use `-T0` for encoding.

The first three columns use total bytes and the sum of per-file median times
from three rounds. The last three give each file equal weight within its
category and each category equal weight overall, using arithmetic means for
stored fractions and geometric means for rates (MB/s).

| Encoder | Stored | Encode | Decode | Category mean stored | Category encode | Category decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fulgur High (auto) | 57.55% | 1,088 | 1,686 | 48.66% | 477 | 718 |
| Fulgur Balanced (auto) | 61.94% | 1,379 | 1,962 | 58.51% | 615 | 852 |
| Fulgur Fast (auto) | 73.44% | 1,554 | 2,059 | 66.12% | 723 | 998 |
| Fulgur High (CPU) | 59.44% | 742 | 1,389 | 49.13% | 439 | 681 |
| Fulgur High (CUDA) | 56.90% | 613 | 1,815 | 47.17% | 118 | 789 |
| LZ4 1 | 72.12% | 1,816 | 2,208 | 65.58% | 1,101 | 1,179 |
| Zstandard 1 | 64.63% | 1,719 | 1,770 | 53.91% | 923 | 1,097 |
| Zstandard 3 | 61.17% | 1,449 | 1,574 | 51.89% | 655 | 1,000 |
| Zstandard 6 | 59.67% | 958 | 1,644 | 50.36% | 394 | 1,039 |

![Single-file CLI throughput and archive sizes](../assets/performance-holdout.svg)

### Archive size by category

All percentages below are relative archive-size differences,
`(Fulgur / zstd - 1) * 100`. Default High (`auto-high`) produced smaller
archives than `zstd -3 -T0` in **12 of 14 categories**, saving **166.6 MB**
(5.93% smaller overall) while restoring faster, and beat `zstd -6 -T0` by
**97.5 MB** at 1.14× the encode speed. With `--backend cuda`, High stored
56.90% and beat `zstd -3 -T0` in all **14 of 14 categories**.

The largest default reductions versus `zstd -3 -T0` were in audio (−21.14%),
databases (−19.66%), binary assets (−15.52%), numerical data (−12.43%),
structured CSV (−6.95%), and logs (−5.80%). Default High stayed within 0.01%
on documents (+2,132 bytes, +0.00%) and used more space on plain text (+2.96%
relative to `zstd -3`, or +1.09 percentage points pooled).

![Archive size differences between High and Zstandard 3 by category](../assets/performance-cli.svg)

[All 891 trials](../bench/public/rc1-holdout-cli.json) ·
[Holdout files and hashes](../bench/real-general-v2-holdout-manifest.json)

### Losing cases

Default High (`auto-high`) lost on size to `zstd -3 -T0` for plain text
(+2.96% relative) and was 2,132 bytes larger on documents (+0.00%).
`zstd -3 -T0` encoded faster in aggregate (1,449 versus 1,088 MB/s) and in
category-weighted means (655 versus 477 MB/s). `LZ4 1` led both throughputs
(1,816 / 2,208 MB/s) while storing 72.12% of the input. Forced `--backend cuda`
encoded slower than CPU High (613 versus 742 MB/s) on this many-small-file
workload because of CUDA context initialization per process.

### Reproduce

Acquire the holdout with the frozen manifest, then run three rounds with
separate processes and a CPU-only decoder:

```sh
python3 bench/run.py results.json --suite fulgur \
  --corpus real-general-v2-holdout \
  --data-root ~/fulgur-bench/general-v2 --scratch-root /dev/shm \
  --fulgur ./fulgur-linux-x86_64-cuda --fulgur-decoder ./fulgur-linux-x86_64-static \
  --fulgur-point auto-high --fulgur-point auto-balanced --fulgur-point auto-fast \
  --fulgur-point cpu-high --fulgur-point cuda-high \
  --cpu-configuration zstd1-auto --cpu-configuration zstd3-auto \
  --cpu-configuration zstd6-auto --cpu-configuration lz4-1-auto
```

The [holdout manifest](../bench/real-general-v2-holdout-manifest.json) lists
acquisition parameters and hash checks. The [harness](../bench/run.py) records
per-file trials and verification status.

## One command for many files

A single process compresses 15 named files (3.54 GB) into separate archives.
A second process restores the batch. Inputs, archives, and outputs are on
tmpfs. Each row uses separate medians from three rotated runs with whole-stream
checksums. Fulgur uses High with automatic backend selection and the CPU-only
decoder.

| Encoder | Archive bytes | Stored | Encode s | Encode MB/s | Decode s | Decode MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fulgur High | 2,154,152,502 | 60.78% | 1.501 | 2,362 | 1.711 | 2,071 |
| `zstd -3 -T0` | 2,384,218,897 | 67.27% | 2.289 | 1,548 | 2.061 | 1,720 |
| `zstd -3 -T32` | 2,384,218,897 | 67.27% | 2.290 | 1,548 | 2.077 | 1,706 |

[Batch trials and flags](../bench/public/rc1-batch.json)

### Losing cases

None in this comparison: High produced 230,066,395 fewer bytes (9.65% smaller)
than both `zstd -3` modes and ran 1.53× faster on encode and 1.20× faster on
restore. Only High and `zstd -3` (`-T0` and `-T32`) were tested in this run.

### Reproduce

Acquire the `real-general-v1-dev` manifest inputs, then run the batch harness
with a CPU-only decoder so every restored file is verified:

```sh
python3 bench/batch_compare.py ./fulgur-linux-x86_64-cuda results.json \
  --corpus real-general-v1-dev --data-root ~/fulgur-bench/general-v1 \
  --scratch-root /dev/shm --decoder ./fulgur-linux-x86_64-static --restore-file
```

[Batch harness](../bench/batch_compare.py) ·
[Acquisition guide](../bench/GENERAL-V1.md)

## Reused encoders on host buffers

The SDK starts with the same 15 files in host memory (3.54 GB). Both Fulgur and
nvCOMP 6.1 use GPU encoding and GPU decoding (in Fulgur High, one
incompressible-heavy input, `luxembourg-261210.osm.pbf`, restored through the
SDK's CPU fallback path). Rates are the median of three rotated runs including
PCIe transfers and synchronization, with context creation outside the timed
interval.

| Encoder | Archive bytes | Stored | Encode MB/s | SDK decode MB/s | Peak host GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fulgur High | 2,154,152,142 | 60.78% | 4,492 | 9,743 | 3.60 |
| Fulgur Balanced | 2,271,643,016 | 64.09% | 6,378 | 9,595 | 3.59 |
| Fulgur Fast | 2,919,292,125 | 82.37% | 6,954 | 8,217 | 3.60 |
| nvCOMP Zstd-256k | 2,463,636,091 | 69.51% | 1,772 | 5,855 | 3.56 |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1,962 | 6,189 | 3.56 |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2,556 | 6,432 | 4.65 |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2,850 | 6,498 | 3.56 |

High and Balanced produced smaller archives and higher throughput in both
directions than every nvCOMP setting tested. Fast led encoding throughput
but stored a larger fraction than nvCOMP LZ4.

![Warm host-buffer rates including transfers](../assets/performance-host.svg)

[Host trials and category results](../bench/public/rc1-warm-host.json)

### Losing cases

Fulgur Fast stored 82.37% of the input, more than every nvCOMP setting tested
(nvCOMP LZ4 was 80.96%, nvCOMP Zstd 71.13%), and its 8,217 MB/s decode trailed
High and Balanced. Fulgur High and Balanced did not lose a size or throughput
metric to the nvCOMP configurations in this run.

### Reproduce

Build `fg_bench` with `FULGUR_CUDA=ON`, `FULGUR_BENCHMARK=ON`, and
`FULGUR_NVCOMP_ROOT` pointing at nvCOMP 6.1, then run:

```sh
python3 bench/gpu_compare.py ./build/fg_bench host.json \
  --corpus real-general-v1-dev --data-root ~/fulgur-bench/general-v1 \
  --codec fulgur-high --codec fulgur-balanced --codec fulgur-fast \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd \
  --codec nvcomp-zstd-256k --repeats 3 --sdk-decode
```

[Host-buffer harness](../bench/gpu_compare.py)

## Data already on the GPU

Rates use the sum of per-sample median times after one warm-up. The device test
starts with seven samples in VRAM (734 MB total, up to 128 MiB each). Encoding
ends with a complete archive in VRAM; GPU decoding ends with the restored data
in VRAM.

| Encoder | Archive bytes | Stored | Encode MB/s | GPU decode MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 387,726,401 | 52.85% | 4,792 | 17,087 |
| Fulgur Balanced | 415,009,068 | 56.56% | 8,155 | 17,889 |
| Fulgur Fast | 576,303,960 | 78.55% | 12,271 | 22,583 |
| nvCOMP Zstd-256k | 451,395,269 | 61.52% | 2,688 | 14,699 |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 4,179 | 30,617 |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 5,119 | 39,221 |

High stored 14.1% fewer bytes than nvCOMP Zstd-256k at 1.78× encode speed and
1.16× GPU decode speed. Balanced beat nvCOMP LZ4 on encode speed while storing
27.0% fewer bytes. For GPU decoding, nvCOMP LZ4 and GDeflate 1 led all three
Fulgur presets.

![Device-to-device throughput and archive sizes](../assets/performance-device.svg)

[Device trials and sample hashes](../bench/public/rc1-resident.json)

### Losing cases

On VRAM-resident data, nvCOMP LZ4 and GDeflate 1 decoded faster than every
Fulgur preset (39,221 and 30,617 MB/s versus High at 17,087 MB/s). Fulgur Fast
stored 78.55% of the input, more than every nvCOMP setting tested (nvCOMP LZ4
was 77.43%, Zstd-256k 61.52%). High and Balanced still stored fewer bytes and
encoded faster than nvCOMP Zstd-256k.

### Reproduce

Build `fg_device_bench` and `fg_bench` with the pinned nvCOMP 6.1 SDK, then
run the resident comparison with the seven development files or their first
128 MiB:

```sh
python3 bench/gpu_resident_compare.py ./build/fg_device_bench ./build/fg_bench \
  ~/fulgur-bench/general-v1/real-general-v1-dev device.json --scratch-root /dev/shm \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd-256k
```

[Device harness](../bench/gpu_resident_compare.py) ·
[Device trials and sample hashes](../bench/public/rc1-resident.json)

## Verified GPU architectures

Architecture qualification covered native tests, Compute Sanitizer memory
checks, cross-architecture comparisons, and CPU-only restoration. The
performance figures above use the RTX 4070 Ti SUPER; the other GPUs were
qualified separately for correctness during development.

| Architecture | Compute capability | Hardware |
| --- | --- | --- |
| Turing | SM 7.5 | Two GTX 1660 SUPER cards |
| Ampere | SM 8.0 | A100 PCIe |
| Ada Lovelace | SM 8.9 | RTX 4070 Ti SUPER |
| Hopper | SM 9.0 | H100 PCIe |
| Blackwell | SM 12.0 | RTX 5090 |

### Losing cases

Only the RTX 4070 Ti SUPER has published performance figures. The other
architectures were qualified for correctness and restoration, not for speed, so
no cross-GPU throughput claim is made. Native Windows validation is tracked
separately and is not covered by these Linux trials.

### Reproduce

Run the native CUDA test suite on each architecture and restore every archive
with the static CPU-only executable:

```sh
ctest --test-dir build-cuda --output-on-failure
./fulgur-linux-x86_64-static -t archive.fg
```

[CUDA image qualification](../tests/linux_cuda_images.py) ·
[Release validation workflow](../.github/workflows/release-validation.yml)
