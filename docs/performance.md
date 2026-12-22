# Performance

| Workload | Fulgur result | Reference |
| --- | --- | --- |
| [`enwik9` (1.00 GB)](#enwik9) | High: 27.4% (daemonless `auto`) at 2,094 / 2,338 MB/s, 27.2% (`cuda`) at 2,071 / 2,299 MB/s; Extreme: 16.4% at 174 / 166 MB/s | `zstd -3`: 31.2% at 1,822 / 1,351 MB/s; `xz -6`: 23.3% at 36 / 1,486 MB/s |
| [Daemonless CLI & folders](#daemonless-single-process-cli-and-optional-resident-worker) | 1–16 MB: 5.9–31.3 ms cold; 1,000 MB: 489 ms cold / 296 ms resident; 240 MB `-r` folder: 337 ms (single CUDA init) | `zstd -3`: 4.7–39.8 ms (1–16 MB), 560 ms (1,000 MB); cold CUDA: 175–177 ms (1–16 MB) |
| [33-file holdout (4.60 GB)](#one-process-per-file) | Daemonless `auto`: 57.61% at 1,073 / 1,930 MB/s; resident `auto`: 56.93% at 2,622 / 1,850 MB/s | `zstd -3`: 61.17% at 1,402 / 1,606 MB/s; `lz4 -1`: 72.12% at 1,760 / 2,239 MB/s |
| [18 production files (10.37 GB)](#18-production-files-2026) | Daemonless `auto`: 36.70% at 1,776 / 2,375 MB/s; resident `auto`: 36.43% at 3,176 / 2,310 MB/s | `zstd -3`: 40.71% at 1,841 / 1,700 MB/s (−415 to −443 MB) |
| [GPU host buffers (3.54 GB)](#reused-encoders-on-host-buffers) | High: 60.78% stored at 4,482 / 9,593 MB/s (PCIe included) | nvCOMP Zstd-256k: 69.51% at 1,776 / 5,867 MB/s |
| [GPU device memory (734 MB)](#data-already-on-the-gpu) | High: 52.85% stored at 4,805 / 17,159 MB/s (VRAM only) | nvCOMP LZ4: 77.43% at 5,130 / 39,115 MB/s |

> **Provenance.** Measured with Fulgur 0.1.0-rc.2 on Linux with a Ryzen 9 5900XT
> (16 cores, 32 logical CPUs) and an RTX 4070 Ti SUPER with CUDA 13.5. Rates use
> uncompressed bytes and decimal MB/s or GB/s. Stored percentage is archive bytes
> divided by input bytes. Every measurement includes a separate byte-for-byte
> check of the restored data outside the timed interval. Raw trials are in
> `bench/public/rc2-*.json`.

Choose the section matching your execution boundary:

- **Command line** — [Wikipedia `enwik9`](#large-text-compression-benchmark),
  [daemonless CLI, folders & optional resident worker](#daemonless-single-process-cli-and-optional-resident-worker),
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
| **Fulgur Extreme (CUDA)** | 164,034,776 | 16.403% | 1.3123 | 5.7390 | 174.25 | 6.0206 | 166.10 | 1 |
| **Fulgur Extreme (CPU)** | 186,281,303 | 18.628% | 1.4903 | 83.1086 | 12.03 | 9.7521 | 102.54 | 1 |
| `xz -6` | 233,403,104 | 23.340% | 1.8672 | 27.8144 | 35.95 | 0.6728 | 1,486.29 | 1 |
| `zstd -19` | 235,328,939 | 23.533% | 1.8826 | 41.7062 | 23.98 | 0.7074 | 1,413.61 | 1 |
| `bzip2 -9` | 253,977,891 | 25.398% | 2.0318 | 44.7622 | 22.34 | 21.3307 | 46.88 | 1 |
| **Fulgur High (CUDA)** | 272,070,421 | 27.207% | 2.1766 | 0.4828 | 2,071.22 | 0.4350 | 2,298.81 | 3 |
| **Fulgur High (daemonless `auto`)** | 273,645,700 | 27.365% | 2.1892 | 0.4775 | 2,094.32 | 0.4278 | 2,337.77 | 3 |
| **Fulgur High (CPU)** | 309,150,001 | 30.915% | 2.4732 | 1.2416 | 805.42 | 0.4118 | 2,428.53 | 3 |
| `zstd -3` | 312,109,709 | 31.211% | 2.4969 | 0.5490 | 1,821.58 | 0.7402 | 1,350.97 | 3 |
| `gzip -6` | 323,742,882 | 32.374% | 2.5899 | 25.2829 | 39.55 | 2.6220 | 381.38 | 1 |
| `lz4 -1` | 506,335,921 | 50.634% | 4.0507 | 0.4894 | 2,043.52 | 0.4519 | 2,213.11 | 3 |

![enwik9 archive size, encode throughput, and CPU restore speed](../assets/performance-enwik9.svg)

### Choosing a preset for text

On `enwik9`, CUDA Extreme (`FBW v56`, member-trained reverse-lexicographical
word dictionary and 1 GiB GPU block sort) stored 108,035,645 fewer bytes than
CUDA High (164,034,776 versus 272,070,421 bytes, 39.7% smaller), encoding at
174.3 MB/s and restoring on a CPU at 166.1 MB/s. Daemonless `auto` High started
immediately on CPU `v19` (capped to 4 threads during `cuInit` to avoid NVRM
mutex contention) and handed off mid-stream to GPU at **2,094 MB/s** (273.6 MB,
restoring at 2,338 MB/s — faster than `lz4 -1` in both directions). CUDA High
encoded at 2,071 MB/s and restored on a CPU at 2,299 MB/s. CPU High
(`FULG v10`) stored 309,150,001 bytes — 2.96 MB smaller than `zstd -3` — and
restored at 2,429 MB/s, while CPU Extreme stored 186,281,303 bytes in bounded
memory.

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

Extreme restores on the CPU at 166 MB/s (CUDA archive) or 103 MB/s (CPU
archive), slower than every peer except `bzip2 -9`. CPU-only Extreme encodes
at 12.0 MB/s (serial 64 MiB sorting to stay under 800 MiB RSS), slower than
every peer. CPU-only High encodes at 805 MB/s, slower than `zstd -3` (1,822 MB/s)
and `lz4 -1` (2,044 MB/s).

### Reproduce

Use Python 3.11+ with `psutil`, the uncompressed `enwik9` file, and at least
3 GB free in `/dev/shm`. The [harness](../bench/wikipedia.py) checks the input
digest before timing and compares every restored byte.

```sh
python3 bench/wikipedia.py enwik9 results.json \
  --cpu ./fulgur-linux-x86_64-static --cuda ./fulgur-linux-x86_64-cuda \
  --mode auto-high --mode cuda-high --mode cuda-extreme --mode cpu-high --mode cpu-extreme \
  --mode zstd3 --mode zstd19 --mode xz --mode bzip2 --mode gzip --mode lz4
```

[Exact times, commands, and verification for each trial](../bench/public/rc2-ltcb.json)

## Daemonless single-process CLI and optional resident worker

On Linux without persistence mode, NVIDIA's kernel resource manager imposes an
unavoidable ~101–175 ms cold device-setup floor per fresh process across both
CUDA and Vulkan Compute. Default `fulgur` (`--backend auto`, daemon stopped)
starts compressing immediately on the CPU, launches CUDA initialization
asynchronously only when hardware-aware cost modeling predicts a win, hands off
mid-stream into wire-compatible `FULG v19`/`v17`/`v7` records, and overlaps
final GPU teardown with CPU tail encoding or `--verify`.

### Single-file cold crossover (1 MB to 1,000 MB, High, tmpfs)

| Input | Daemonless `auto` | Resident `auto` | Cold `cuda` | CPU High | `zstd -3 -T0` | `lz4 -1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `go-1MB` | **5.9 ms** (11.8%, cpu) | 5.5 ms (11.8%) | 175.6 ms (9.6%) | 5.4 ms (11.8%) | 4.7 ms (11.2%) | 2.1 ms (22.2%) |
| `go-8MB` | **13.7 ms** (9.8%, cpu) | 13.8 ms (9.8%) | 174.9 ms (7.9%) | 13.5 ms (9.8%) | 16.0 ms (9.6%) | 7.8 ms (18.8%) |
| `go-16MB` | **31.3 ms** (23.2%, cpu) | 27.9 ms (23.2%) | 176.5 ms (19.0%) | 30.6 ms (23.2%) | 39.8 ms (23.7%) | 15.2 ms (36.4%) |
| `go-32MB` | 54.4 ms (31.0%, cpu) | **17.4 ms** (26.6%) | 190.5 ms (26.6%) | 52.3 ms (31.0%) | 47.7 ms (32.0%) | 22.8 ms (46.1%) |
| `go-64MB` | 93.7 ms (33.2%, cpu) | **26.8 ms** (28.4%) | 194.1 ms (28.4%) | 94.2 ms (33.2%) | 61.1 ms (34.4%) | 38.4 ms (49.5%) |
| `go-128MB` | 158.0 ms (27.6%, cpu) | **46.8 ms** (23.3%) | 225.9 ms (23.3%) | 162.4 ms (27.6%) | 90.1 ms (28.4%) | 70.7 ms (42.7%) |
| `whisper-151MB` | **97.1 ms** (42.7%, cpu) | **49.9 ms** (42.7%) | 227.4 ms (42.7%) | 96.0 ms (42.7%) | 150.6 ms (58.4%) | 113.8 ms (94.1%) |
| `go-200MB` | 270.9 ms (24.3%, cuda) | **69.2 ms** (23.1%) | 248.4 ms (23.1%) | 236.3 ms (26.6%) | 132.2 ms (27.2%) | 106.4 ms (41.5%) |
| `enwik9-1000MB` | **488.6 ms** (27.4%, cuda) | **295.5 ms** (27.2%) | 491.9 ms (27.2%) | 1,272.0 ms (30.9%) | 559.8 ms (31.2%) | 528.2 ms (50.6%) |

With CPU affinity restricted to 4 threads (`taskset -c 0-3`), the predictive
router automatically lowers the GPU handoff point without any hardcoded limit:
`go-64MB` hands off to CUDA in **224.9 ms** (30.03%) versus **311.4 ms** (33.21%)
on CPU, and `go-128MB` completes in **247.1 ms** (24.07%) versus **528.1 ms**
(27.60%) on CPU (**2.14× faster**).

### Folder compression (`-a` archive & `-r` recursive, daemonless)

| Folder workload | Daemonless `auto` | Cold `cuda` | CPU High | `tar \| zstd -3` |
| --- | ---: | ---: | ---: | ---: |
| `real-dev` `-a` (16 files, 38.7 MB) | **69.5 ms** (54.0%, cpu) | 207.1 ms (51.8%) | 60.4 ms (53.4%) | 46.0 ms (53.7%) |
| `cpython` 1× `-a` (4,882 files, 106 MB) | **175.9 ms** (27.3%, cpu) | 267.1 ms (23.9%) | 156.8 ms (26.5%) | 122.4 ms (27.1%) |
| `cpython` 2× `-a` (9,764 files, 212 MB) | **339.6 ms** (24.5%, cuda) | 341.8 ms (23.9%) | 297.0 ms (26.4%) | 206.2 ms (27.0%) |
| `mixed 60×4 MB` `-r` (60 files, 240 MB) | **337.4 ms** (25.4%, 51 cuda / 9 cpu) | 346.1 ms (24.9%) | 476.7 ms (27.7%) | — |
| `cpython` 2× `-r` (9,764 × 21.7 KB, 212 MB) | **1,829.4 ms** (29.7%, cpu) | 2,196.5 ms (30.2%) | 1,764.9 ms (29.7%) | — |

In `-r` recursive mode, CUDA is initialized at most once per invocation: early
medium files compress immediately on CPU during GPU startup and remaining files
offload to the shared GPU encoder, while tiny standalone files (`< 128 KiB`
average per batch) remain on multi-core CPU `v10` where both speed and density
beat per-file GPU launches.

![Everyday single-process CLI latency and holdout comparison](../assets/performance-daemonless.svg)

### Losing cases

On 32–200 MB cold single files on a 16-core host, `zstd -3 -T0` and `lz4 -1`
encode faster than daemonless Fulgur (though storing larger archives), and
`tar | zstd -3` finishes faster than `-a` TAR archiving on the `real-dev` and
`cpython` source trees. When repeated cold CLI invocations dominate, running
`fulgur daemon start` keeps one primary CUDA context warm and removes the
driver-setup gap across all sizes.

[All daemonless, narrow-affinity, folder, and resident trials](../bench/public/rc2-daemonless.json) ·
[Resident Holdout-33 trials](../bench/public/rc2-holdout-resident.json)

## 18 production files (2026)

The frozen `real-workloads-2026` suite spans 18 real files totaling **10.37 GB**
(10,369,035,949 bytes), disjoint from `real-general-v2-holdout`. It includes
`enwik9` (also reported separately above), BF16/FP32/Q4 ML weights,
observability logs, tabular CSV and JSONL, an uncompressed Ubuntu 24.04 OCI
rootfs layer, Linux 6.12, firmware blobs, Go toolchain, NetCDF arrays, raw PCM
audio, raw RGB images, Apache Parquet, and precompressed media. Each direction
runs in a fresh process on tmpfs (2 rounds, per-file median) with portable CPU
restoration.

### Aggregate (all 18 files, 10.37 GB)

| Encoder | Archive bytes | Stored | Encode MB/s | CPU decode MB/s |
| --- | ---: | ---: | ---: | ---: |
| **Fulgur High (resident CUDA)** | 3,777,240,998 | 36.43% | **3,191** | 2,325 |
| **Fulgur High (resident `auto`)** | 3,777,314,320 | 36.43% | **3,176** | 2,310 |
| **Fulgur High (CUDA)** | 3,777,240,998 | 36.43% | 1,526 | 2,357 |
| **Fulgur High (daemonless `auto`)** | 3,805,376,171 | 36.70% | 1,776 | 2,375 |
| **Fulgur High (CPU)** | 4,054,676,703 | 39.10% | 1,024 | **2,513** |
| `zstd -6 -T0` | 4,078,785,422 | 39.34% | 1,350 | 1,766 |
| `zstd -3 -T0` | 4,220,734,624 | 40.71% | 1,841 | 1,700 |
| `lz4 -1 -T0` | 5,467,165,463 | 52.73% | 1,999 | 2,470 |

![Modern 2026 workloads: archive size compared with zstd -3](../assets/performance-workloads-2026.svg)

### Selected files: CUDA High vs `zstd -3` and CUDA Extreme

| Workload | Category | Size | CUDA High | `zstd -3` | CUDA Extreme (enc / dec MB/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| `enwik9` | Knowledge text | 1.00 GB | 27.2% | 31.2% | **16.4%** (174 / 166) |
| `smollm2-135m-bf16.safetensors` | ML weights (BF16) | 269 MB | **67.1%** | 78.2% | 67.5% (53 / 87) |
| `bert-base-uncased.safetensors` | ML weights (FP32) | 440 MB | **83.4%** | 92.5% | 84.1% (42 / 26) |
| `whisper-tiny.safetensors` | ML weights (FP32) | 151 MB | 42.7% | 58.4% | **42.7%** (73 / 106) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | ML weights (Q4) | 491 MB | **95.2%** | 97.2% | — |
| `HDFS.log` | Observability logs | 1.58 GB | 7.6% | 9.6% | **4.0%** (507 / 531) |
| `ghcn-2020.csv` | Tabular CSV | 1.33 GB | **10.7%** | 14.1% | — |
| `ubuntu-24.04-oci-amd64-root.tar` | OCI container rootfs | 84 MB | 28.0% | 31.8% | **24.8%** (75 / 84) |
| `go-1.25.1-linux.tar` | Toolchain | 217 MB | 21.9% | 25.7% | **18.4%** (117 / 117) |
| `linux-6.12.tar` | Source tree | 1.55 GB | **12.0%** | 14.3% | — |
| `librispeech-dev.s16le` | Raw PCM16 audio | 621 MB | 65.7% | 80.4% | **59.5%** (59 / 83) |
| `kodak-rgb.tar` | Raw RGB images | 28 MB | 54.5% | 66.4% | **46.8%** (40 / 70) |
| `nyc-yellow-2025-01.parquet` | Columnar Parquet | 59 MB | 99.5% | 99.6% | — |
| `librispeech-dev.flac` | Precompressed audio | 359 MB | 94.0% | **93.8%** | — |

### Losing cases

On floating-point safetensors checkpoints (`smollm2-135m-bf16.safetensors` and
`bert-base-uncased.safetensors`), CUDA High is both smaller and substantially
faster than CUDA Extreme; use `high` for floating-point model weights. On
precompressed media (`librispeech-dev.flac`, `big-buck-bunny.ogv`), `zstd -3`
stored 0.02–0.20% fewer relative bytes and encoded faster. Across all 18 files
when running daemonless, `lz4 -1` (1,999 MB/s) and `zstd -3 -T0` (1,841 MB/s)
led aggregate encode speed versus daemonless `auto-high` (1,776 MB/s), while
resident `auto-high` led all encoders at 3,176 MB/s and Fulgur CPU High led
aggregate restore (2,513 MB/s versus `lz4 -1` at 2,470 MB/s).

[All 18-file High/CPU/peer trials](../bench/public/rc2-workloads-2026.json) ·
[Resident 18-file trials](../bench/public/rc2-workloads-2026-resident.json) ·
[Extreme 2026 trials](../bench/public/rc2-workloads-2026-extreme.json) ·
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
| Fulgur High (resident `auto`) | 56.93% | 2,622 | 1,850 | 48.00% | 962 | 841 |
| Fulgur Balanced (resident `auto`) | 59.16% | 2,617 | 1,940 | 53.99% | 906 | 834 |
| Fulgur High (resident CUDA) | 56.90% | 2,569 | 1,841 | 47.17% | 997 | 792 |
| Fulgur High (daemonless `auto`) | 57.61% | 1,073 | 1,930 | 48.75% | 475 | 900 |
| Fulgur Balanced (daemonless `auto`) | 62.85% | 1,372 | 1,999 | 58.96% | 601 | 858 |
| Fulgur Fast (daemonless `auto`) | 74.11% | 1,561 | 2,094 | 66.25% | 698 | 988 |
| Fulgur High (CPU) | 59.88% | 803 | 1,899 | 49.36% | 458 | 912 |
| Fulgur High (daemonless CUDA) | 56.90% | 617 | 1,828 | 47.17% | 119 | 774 |
| LZ4 1 | 72.12% | 1,760 | 2,239 | 65.58% | 1,055 | 1,212 |
| Zstandard 1 | 64.63% | 1,652 | 1,794 | 53.91% | 886 | 1,101 |
| Zstandard 3 | 61.17% | 1,402 | 1,606 | 51.89% | 640 | 1,028 |
| Zstandard 6 | 59.67% | 947 | 1,656 | 50.36% | 392 | 1,043 |

![Single-file CLI throughput and archive sizes](../assets/performance-holdout.svg)

### Archive size by category

All percentages below are relative archive-size differences,
`(Fulgur / zstd - 1) * 100`. Default daemonless High (`auto-high`) produced
smaller archives than `zstd -3 -T0` in **12 of 14 categories**, saving
**163.7 MB** (5.82% smaller overall) while restoring 1.20× faster, and beat
`zstd -6 -T0` by **94.6 MB** at 1.13× the encode speed. With `--backend cuda`,
High stored 56.90% and beat `zstd -3 -T0` in all **14 of 14 categories**. With
the optional resident GPU worker active, default `auto-high` stored 56.93% at
**2,622 MB/s** (**1.87× faster than `zstd -3 -T0`** and **1.49× faster than
`lz4 -1`**).

The largest default reductions versus `zstd -3 -T0` were in audio (−21.14%),
databases (−18.71%), binary assets (−15.65%), numerical data (−12.11%),
structured CSV (−6.74%), executables (−5.74%), source (−5.10%), small files
(−4.04%), and logs (−3.47%). Default daemonless High stayed within 0.05% on
documents (+39,944 bytes, +0.04%) and used more space only on small plain-text
files (+108,676 bytes, +4.29% relative).

![Archive size differences between High and Zstandard 3 by category](../assets/performance-cli.svg)

[All 891 daemonless trials](../bench/public/rc2-holdout-cli.json) ·
[Resident Holdout-33 trials](../bench/public/rc2-holdout-resident.json) ·
[Holdout files and hashes](../bench/real-general-v2-holdout-manifest.json)

### Losing cases

Default daemonless High (`auto-high`) lost on size to `zstd -3 -T0` for plain
text (+4.29% relative) and was 39,944 bytes larger on documents (+0.04%).
`zstd -3 -T0` encoded faster in aggregate (1,402 versus 1,073 MB/s) and in
category-weighted means (640 versus 475 MB/s) when running daemonless. `LZ4 1`
led both throughputs against daemonless runs (1,760 / 2,239 MB/s) while storing
72.12% of the input. Forced daemonless `--backend cuda` encoded slower than CPU
High (617 versus 803 MB/s) on this many-small-file workload because of CUDA
context initialization per process.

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
| Fulgur High | 2,159,504,893 | 60.93% | 1.515 | 2,339 | 2.070 | 1,712 |
| `zstd -3 -T0` | 2,384,218,897 | 67.27% | 2.463 | 1,439 | 2.118 | 1,674 |
| `zstd -3 -T32` | 2,384,218,897 | 67.27% | 2.509 | 1,412 | 2.131 | 1,664 |

[Batch trials and flags](../bench/public/rc2-batch.json)

### Losing cases

None in this comparison: High produced 224,714,004 fewer bytes (9.43% smaller)
than both `zstd -3` modes and ran 1.63× faster on encode and slightly faster on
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
| Fulgur High | 2,154,152,142 | 60.78% | 4,482 | 9,593 | 3.59 |
| Fulgur Balanced | 2,271,643,016 | 64.09% | 6,295 | 9,445 | 3.59 |
| Fulgur Fast | 2,919,292,125 | 82.37% | 6,937 | 8,159 | 3.59 |
| nvCOMP Zstd-256k | 2,463,636,091 | 69.51% | 1,776 | 5,867 | 3.56 |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1,961 | 6,178 | 3.56 |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2,563 | 6,422 | 4.65 |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2,856 | 6,517 | 3.56 |

High and Balanced produced smaller archives and higher throughput in both
directions than every nvCOMP setting tested. Fast led encoding throughput
but stored a larger fraction than nvCOMP LZ4.

![Warm host-buffer rates including transfers](../assets/performance-host.svg)

[Host trials and category results](../bench/public/rc2-warm-host.json)

### Losing cases

Fulgur Fast stored 82.37% of the input, more than every nvCOMP setting tested
(nvCOMP LZ4 was 80.96%, nvCOMP Zstd 71.13%), and its 8,159 MB/s decode trailed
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
| Fulgur High | 387,726,401 | 52.85% | 4,805 | 17,159 |
| Fulgur Balanced | 415,009,068 | 56.56% | 8,033 | 17,880 |
| Fulgur Fast | 576,303,960 | 78.55% | 12,285 | 22,886 |
| nvCOMP Zstd-256k | 451,395,269 | 61.52% | 2,700 | 14,773 |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 4,183 | 30,779 |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 5,130 | 39,115 |

High stored 14.1% fewer bytes than nvCOMP Zstd-256k at 1.78× encode speed and
1.16× GPU decode speed. Balanced beat nvCOMP LZ4 on encode speed while storing
27.0% fewer bytes. For GPU decoding, nvCOMP LZ4 and GDeflate 1 led all three
Fulgur presets.

![Device-to-device throughput and archive sizes](../assets/performance-device.svg)

[Device trials and sample hashes](../bench/public/rc2-resident.json)

### Losing cases

On VRAM-resident data, nvCOMP LZ4 and GDeflate 1 decoded faster than every
Fulgur preset (39,115 and 30,779 MB/s versus High at 17,159 MB/s). Fulgur Fast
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
[Device trials and sample hashes](../bench/public/rc2-resident.json)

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
