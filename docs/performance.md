# Performance

For a single file, start with [cold `enwik9`](#enwik9). For repeated commands,
compare [cold and warm CLI runs](#one-process-per-file). For an application,
choose the boundary where your data lives: [host memory](#reused-encoders-on-host-buffers),
[whole VRAM buffers](#data-already-on-the-gpu), or
[batched device chunks](#batched-device-buffers).

![Host SDK, device buffers and single-file CLI results with separate speed scales](../assets/performance-overview.svg)

## Reading the results

- **Machine and binaries.** Linux x86-64, Ryzen 9 5900XT (16 cores / 32
  threads), RTX 4070 Ti SUPER, CUDA 13.5. CLI measurements used native `0.1.0`
  CUDA and CPU-shared release builds (SHA-256 prefixes `379796c1` and
  `657b0954`). [Raw JSON](../bench/public/) identifies the executables,
  including the separate SDK benchmark binaries.
- **Integrity.** Each timed comparison required a complete byte comparison
  outside the timers. CLI times include startup, file I/O and process exit.
  Outputs went to tmpfs without a durability flush. Each codec restored its own
  output. All Fulgur CLI restores used the CPU-only build.
- **Units.** Rates use original bytes and decimal MB or GB. Stored is the
  complete archive size divided by input size. For CLI sizes we use the
  **largest total in any one complete round per configuration** and carry that
  round's files through every subtotal. Adaptive handoff can change archive
  bytes; this policy keeps an actual set of outputs together.
- **Timing.** For multi-file CLI runs, divide total input by the sum of
  per-file median times, separately for each direction. Parentheses show
  min–max throughput across complete rounds. The central estimate can fall
  outside that interval because different files reach their medians in
  different rounds.
- **Comparisons.** A speed difference under 2% or overlapping trial ranges
  means parity. A size difference within 0.5% of the reference counts as parity
  even when exact byte counts differ.

## Large Text Compression Benchmark

### enwik9

The [Wikipedia harness](../bench/wikipedia.py) stages 1,000,000,000 bytes on
tmpfs. Each direction starts a fresh process (`--no-daemon`). The harness
checks MD5 and runs `cmp` after each pair. If both first times are under five
seconds it runs three pairs and reports separate medians; otherwise one run.

| Encoder | Archive bytes | Encode s | CPU restore s |
| --- | ---: | ---: | ---: |
| High · cold auto | 273,641,579 | 0.481 (0.471–0.489) | 0.438 (0.437–0.446) |
| High · forced CUDA | 272,066,300 | 0.468 (0.456–0.468) | 0.435 (0.434–0.435) |
| High · CPU | 309,150,001 | 1.234 (1.227–1.236) | 0.428 (0.423–0.429) |
| zstd -3 -T0 | 312,109,709 | 0.581 (0.579–0.607) | 0.743 (0.742–0.755) |
| lz4 -1 | 506,335,921 | 0.485 (0.484–0.487) | 0.447 (0.445–0.464) |

Cold `auto` High matched `lz4 -1` in both timing directions (**0.481 s** vs
0.485 s encode, ranges 0.471–0.489 vs 0.484–0.487; **0.438 s** vs 0.447 s CPU
restore, ranges 0.437–0.446 vs 0.445–0.464) while cutting archive size nearly
in half (**273.6 MB** against LZ4's **506.3 MB**). High restored at **1.70×**
Zstandard level 3's rate. With a warm GPU session (`v010-daemonless.json`),
High encoded `enwik9` in **0.284 s (3,521 MB/s)** at 272.1 MB.

![enwik9 archive size, encode speed, and CPU restore speed](../assets/performance-enwik9.svg)

### Single observations

| Encoder | Archive bytes | Encode s | CPU restore s |
| --- | ---: | ---: | ---: |
| Extreme · CUDA | 164,034,776 | 6.428 | 5.045 |
| Extreme · CPU | 186,281,303 | 91.766 | 9.302 |
| xz -6 -T0 | 233,403,104 | 28.844 | 0.728 |
| zstd -19 -T0 | 235,328,939 | 43.739 | 0.747 |
| bzip2 -9 | 253,977,891 | 45.063 | 22.284 |
| gzip -6 | 323,742,882 | 25.276 | 2.579 |

CUDA Extreme cut `enwik9` to **164.0 MB** against **233.4 MB** for `xz -6`
(and parallelized `restore_words` + 32-thread `bwt_forward_links` cut CPU
restore from 6.33 s in RC.4 to **5.045 s**). `xz -6` and `zstd -19` still
restore much faster on CPU (0.73–0.75 s).

[Text trials, command templates and hashes](../bench/public/v010-ltcb.json)

## One process per file

The frozen [holdout](../bench/real-general-v2-holdout-manifest.json) has 33
files in 14 categories, totaling 4,596,643,260 bytes. The
[production suite](../bench/real-workloads-2026-manifest.json) has 18 files
totaling 10,369,035,949 bytes and includes `enwik9`. The
[CLI harness](../bench/run.py) reads prechecked source files, writes named
archives and restores to tmpfs, rotates configuration order, and compares every
restored byte before recording a trial.

**Cold** means isolated commands (`FULGUR_GPU_SESSION=0`). **Warm** means a
fresh CLI connects to an existing per-user GPU session (`FULGUR_GPU_SESSION=1`).
Warm comparisons reference Zstandard and LZ4 from the matching cold suite.

### Frozen holdout · three rounds

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High (warm session) | 2,615,621,559 | 56.90% | 2,844 (2,807–2,841) | 1,749 (1,738–1,756) |
| Fulgur High (warm CUDA) | 2,615,621,559 | 56.90% | 2,843 (2,815–2,846) | 1,746 (1,728–1,755) |
| Fulgur High (cold auto) | 2,648,753,671 | 57.62% | 1,038 (1,016–1,042) | 1,875 (1,858–1,885) |
| Fulgur High (cold CUDA) | 2,615,621,559 | 56.90% | 601 (591–607) | 1,735 (1,717–1,736) |
| Fulgur High (CPU) | 2,752,475,369 | 59.88% | 760 (749–778) | 1,965 (1,946–1,991) |
| zstd -6 -T0 | 2,742,775,522 | 59.67% | 879 (871–885) | 1,643 (1,635–1,651) |
| zstd -3 -T0 | 2,811,922,005 | 61.17% | 1,194 (1,187–1,194) | 1,592 (1,579–1,597) |
| lz4 -1 -T0 | 3,315,109,706 | 72.12% | 1,789 (1,786–1,791) | 2,174 (2,131–2,176) |

Warm High `auto` encoded at **2.38×** `zstd -3 -T0` and **1.59×** `lz4 -1 -T0`
with exact parity against warm forced CUDA (`2,844` vs `2,843 MB/s`). Warm High
saved **196.3 MB** vs `zstd -3` with smaller byte totals in **14/14
categories**. Cold `auto` lost to `zstd -3` and `lz4 -1` on single-file cold
encode speed (dominated by cold CUDA initialization on medium files), and LZ4
restored faster on CPU.

![Cold and warm High archive sizes relative to Zstandard by holdout category](../assets/performance-holdout.svg)

[Cold holdout and peers](../bench/public/v010-holdout-cli.json) ·
[Warm holdout](../bench/public/v010-holdout-resident.json)

## 18 production files (2026)

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High (warm session) | 3,777,022,031 | 36.43% | 3,295 (3,285–3,306) | 2,205 (2,194–2,216) |
| Fulgur High (warm CUDA) | 3,777,022,031 | 36.43% | 3,317 (3,309–3,325) | 2,204 (2,196–2,211) |
| Fulgur High (cold auto) | 3,804,746,615 | 36.69% | 1,763 (1,759–1,768) | 2,284 (2,278–2,290) |
| Fulgur High (cold CUDA) | 3,777,022,031 | 36.43% | 1,545 (1,535–1,555) | 2,213 (2,207–2,220) |
| Fulgur High (CPU) | 4,054,676,703 | 39.10% | 1,020 (1,019–1,021) | 2,423 (2,412–2,433) |
| zstd -6 -T0 | 4,078,785,422 | 39.34% | 1,261 (1,256–1,266) | 1,760 (1,760–1,761) |
| zstd -3 -T0 | 4,220,734,624 | 40.71% | 1,607 (1,591–1,623) | 1,698 (1,697–1,698) |
| lz4 -1 -T0 | 5,467,165,463 | 52.73% | 2,016 (2,008–2,023) | 2,429 (2,423–2,436) |

In two rounds, warm `auto` High saved **443.7 MB** against `zstd -3 -T0` at
**2.05×** its encode throughput and **1.63×** LZ4's. Even cold `auto` High
(**1,763 MB/s**) outperformed `zstd -3 -T0` (`1,607 MB/s`) while saving
**416.0 MB**. The [Extreme subset](../bench/public/v010-workloads-2026-extreme.json)
records 10 SHA-256-verified production files, including `ghcn-2020.csv`
(**5.07%**, 67.6 MB) and `openalex-sources-2026-02-09.jsonl` (**2.30%**,
212.6 KB); on dense FP32/BF16 ML weights (`bert-base-uncased.safetensors`,
`smollm2-135m-bf16.safetensors`), CUDA High stores less than CUDA Extreme.

![All production files, cold and warm High relative to Zstandard level 3](../assets/performance-workloads-2026.svg)

[Cold production and peers](../bench/public/v010-workloads-2026.json) ·
[Warm production](../bench/public/v010-workloads-2026-resident.json)

<details>
<summary>Compare both CLI suites graphically</summary>

![CLI throughput, round ranges and archive shares for both corpora](../assets/performance-cli.svg)

</details>

### Archival BWT comparison

The [BWT harness](../bench/bwt_compare.py) compares Fulgur Extreme (CUDA) and
High (CUDA) against `bsc` 3.4.1 (OpenMP CPU and `-G` CUDA GPU), `bzip3` 1.5.5
(`-j 32` across 16 MiB, 64 MiB, and 256 MiB blocks), `xz -6 -T0`, and
`zstd -19 -T0` across four real-world files totaling **5.46 GB** on tmpfs
(`enwik9`, `HDFS.log`, `linux-6.12.tar`, and `ghcn-2020.csv`). Every restored
file was SHA-256 verified on the CPU outside the timed intervals (`contaminated: false`).

| Encoder | Total (5.46 GB in) | Stored | Encode MB/s | CPU restore MB/s | `enwik9` | `HDFS.log` | `linux-6.12.tar` | `ghcn-2020.csv` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA)** | **437.5 MB** | **8.02%** | 228 | 319 | **164.0 MB** | **62.8 MB** | 143.1 MB | **67.6 MB** |
| `bzip3 -b 256 -j 32` | 520.9 MB | 9.55% | 67 | 80 | 175.2 MB | 82.3 MB | 142.2 MB | 121.1 MB |
| `bsc -b128 -e2 -G` (GPU) | 521.0 MB | 9.55% | **457** | 437 | 180.2 MB | 80.8 MB | **141.8 MB** | 118.2 MB |
| `bsc -b128 -e2` (CPU) | 521.0 MB | 9.55% | 97 | 433 | 180.2 MB | 80.8 MB | **141.8 MB** | 118.2 MB |
| `bzip3 -b 64 -j 32` | 533.1 MB | 9.77% | 108 | 209 | 185.7 MB | 86.5 MB | 142.8 MB | 118.2 MB |
| `bsc` default (CPU) | 548.7 MB | 10.05% | 119 | 551 | 195.7 MB | 87.6 MB | 145.9 MB | 119.5 MB |
| `bzip3` default (`-j 32`) | 555.6 MB | 10.18% | 126 | 285 | 198.6 MB | 90.3 MB | 146.0 MB | 120.7 MB |
| `xz -6 -T0` | 582.7 MB | 10.68% | 62 | 1,632 | 233.4 MB | 100.3 MB | 150.9 MB | 98.0 MB |
| `zstd -19 -T0` | 593.1 MB | 10.87% | 27 | **1,915** | 235.3 MB | 98.3 MB | 152.5 MB | 107.0 MB |

Fulgur Extreme produced the smallest total across the 5.46 GB set (**437.5 MB**,
saving **83.4 MB** over `bzip3 -b 256` and **83.5 MB** over `bsc -b128 -e2 -G`,
and **145–156 MB** over `xz -6` and `zstd -19`), winning `enwik9`, `HDFS.log`,
and `ghcn-2020.csv` (**67.6 MB**, **−31%** smaller than `xz -6` via `FBW v56`'s
existing `short_striped` filter — zero wire change, 100% compatible with
existing decoders). Trade-offs: GPU `bsc -b128 -e2 -G` is faster in both
directions and wins `linux-6.12.tar` by 1.3 MB, and `xz -6` / `zstd -19`
restore far faster on CPU.

![Archival BWT and LZMA2 comparison across 5.46 GB](../assets/performance-bwt.svg)

[BWT raw trials and per-file commands](../bench/public/v010-bwt-compare.json)

### Realistic 6-command workflow

The [session workflow report](../bench/public/v010-daemonless.json) verifies
every output via SHA-256 across three full repetitions of a six-command mixed
sequence (528.7 MB total: `go-8MB`, `go-217MB`, `go-40MB`, `whisper-151MB`,
`cpython-110MB`, `go-2MB`):

| Mode | Total time (median & range) | Throughput | Stored |
| --- | ---: | ---: | ---: |
| Fulgur High (warm session, zero flags) | **170 ms** (170–173 ms) | **3,103 MB/s** | 28.23% |
| Fulgur High (cold → warm, zero flags) | **394 ms** (333–395 ms) | 1,341 MB/s | 28.79% |
| `lz4 -1` | 302 ms (301–304 ms) | 1,751 MB/s | 55.46% |
| `zstd -3 -T0` | 536 ms (535–536 ms) | 987 MB/s | 35.44% |
| Fulgur High (`--no-gpu-session`) | 576 ms (572–607 ms) | 917 MB/s | 29.51% |

![Realistic 6-command CLI workflow](../assets/performance-daemonless.svg)

## One command for many files

The [batch harness](../bench/batch_compare.py) compresses 15 named files
(3.54 GB) into separate archives in one process and restores them in a second
process on tmpfs over three rotated rounds ([raw trials](../bench/public/v010-batch.json)):

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| High · auto | 2,159,498,138 | 60.93% | 2,479 (2,434–2,482) | 1,844 (1,835–1,855) |
| zstd -3 -T0 | 2,384,218,897 | 67.27% | 1,478 (1,461–1,485) | 1,704 (1,689–1,706) |
| zstd -3 -T32 | 2,384,218,897 | 67.27% | 1,449 (1,433–1,451) | 1,706 (1,701–1,711) |

## Reused encoders on host buffers

The [15 development files](../bench/real-general-v1-dev-manifest.json) total
3,544,209,877 bytes. Each call starts and ends with host buffers, including
PCIe transfers and synchronization, excluding initialization and the first warm-up
call across three rotated runs ([raw trials](../bench/public/v010-warm-host.json)):

| Encoder | Archive bytes | Stored | Encode GB/s | SDK restore GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 2,154,145,444 | 60.78% | 4.57 (4.57–4.58) | 9.80 (9.79–9.80) |
| Fulgur Balanced | 2,271,643,016 | 64.09% | 6.27 (6.25–6.29) | 9.66 (9.64–9.67) |
| Fulgur Fast | 2,882,703,632 | 81.34% | 6.60 (6.55–6.64) | 8.34 (8.34–8.36) |
| nvCOMP Zstd 256 KiB | 2,463,636,091 | 69.51% | 1.77 (1.77–1.77) | 5.85 (5.84–5.85) |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1.96 (1.95–1.96) | 6.17 (6.14–6.17) |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2.55 (2.55–2.55) | 6.41 (6.36–6.43) |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2.84 (2.80–2.85) | 6.44 (6.36–6.49) |

High and Balanced stored fewer bytes and ran faster **in both directions** than
all four tested `nvCOMP 6.1` configurations. Across the 45 High host
observations, Fulgur tracked **496 MiB peak explicit device allocations** with
**131 ms** median initialization. The SDK used CPU fallback for
`luxembourg-261210.osm.pbf` on all three Fulgur presets.

![Host-buffer results including transfers and SDK CPU fallback](../assets/performance-host.svg)

## Data already on the GPU

The [device harness](../bench/gpu_resident_compare.py) takes seven samples of
up to 128 MiB each from the development set (733,691,750 bytes total). Both
timers start with ready device buffers and end at synchronized completion in
VRAM, excluding PCIe transfers ([raw trials](../bench/public/v010-resident.json)):

| Encoder | Archive bytes | Stored | Encode GB/s | GPU decode GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 387,755,579 | 52.85% | 5.14 (5.10–5.18) | 20.10 (20.08–20.21) |
| Fulgur Balanced | 415,009,068 | 56.56% | 8.24 (8.24–8.26) | 19.51 (19.40–19.60) |
| Fulgur Fast | 566,236,474 | 77.18% | 8.96 (8.95–8.97) | 37.35 (37.22–37.50) |
| nvCOMP Zstd 256 KiB | 451,395,269 | 61.52% | 2.68 (2.67–2.69) | 14.67 (14.59–14.69) |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 4.18 (4.17–4.18) | 30.16 (30.07–30.21) |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 5.13 (5.11–5.14) | 39.23 (38.78–39.30) |

In `0.1.0`, **Fulgur Fast** matches `nvCOMP LZ4` density within the 0.5% parity
band (**77.18%** vs 77.43%, smaller observed archive) while encoding **1.75×
faster** (**8.96** vs 5.13 GB/s) and decoding at **37.35 GB/s** (**+70.6%**
over RC.4 via 64-way parallel speculative v7 scanning), surpassing
`nvCOMP GDeflate 1` (30.16 GB/s) and closing within 4.8% of `nvCOMP LZ4`
(39.23 GB/s) while retaining per-tile Adler-32 integrity and portable CPU
decoding. **Fulgur High** reaches **20.10 GB/s** GPU decode (**1.37×**
`nvCOMP Zstd-256k`) at **52.85%** stored and **5.14 GB/s** encode (**1.92×**
Zstd-256k).

![Device-to-device encode and GPU decode rates with warm iteration ranges](../assets/performance-device.svg)

## Batched device buffers

`fg_cuda_compress_batch` and `fg_cuda_decompress_batch` process independent
device pointer arrays in a single launch with **zero temporary workspace VRAM**
and **zero host synchronization** on non-NULL streams for `FG_FAST`. Benchmarked
via `fg_cuda_batch_bench` across 6 real-world files (up to 64 MiB each,
394.7 MB / 376.4 MiB total, 5 repeats, byte-verified; [raw trials](../bench/public/v010-cuda-batch.json)):

| Chunk size | Codec | Stored | Encode GB/s | Decode GB/s | Temp VRAM |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 KiB | **Fulgur Fast Batch** | **78.26%** | **9.72** | 42.72 | **0 B** |
| 16 KiB | `nvCOMP 6.1 LZ4` | 79.40% | 7.55 | 60.91 | caller-allocated |
| 16 KiB | `nvCOMP 6.1 Snappy` | 75.53% | 9.75 | **118.89** | caller-allocated |
| 16 KiB | `nvCOMP 6.1 Zstd` | 65.41% | 3.12 | 26.96 | caller-allocated |
| 64 KiB | **Fulgur Fast Batch** | **78.17%** | **9.34** | 48.79 | **0 B** |
| 64 KiB | `nvCOMP 6.1 LZ4` | 78.33% | 6.38 | 37.03 | caller-allocated |
| 64 KiB | `nvCOMP 6.1 Snappy` | 74.91% | 7.29 | **109.03** | caller-allocated |
| 64 KiB | `nvCOMP 6.1 Zstd` | 64.44% | 2.77 | 17.84 | caller-allocated |
| 256 KiB | **Fulgur Fast Batch** | 78.14% | **6.81** | 27.33 | **0 B** |
| 256 KiB | `nvCOMP 6.1 LZ4` | 77.83% | 2.64 | 11.16 | caller-allocated |
| 256 KiB | `nvCOMP 6.1 Snappy` | 74.75% | 3.39 | **48.13** | caller-allocated |
| 256 KiB | `nvCOMP 6.1 Zstd` | 63.58% | 2.37 | 10.39 | caller-allocated |

Every compressed chunk produced by `fg_cuda_compress_batch` is a standalone,
Adler-32 verified `.fg` frame decodable on any CPU. Trade-off: `nvCOMP Snappy`
decodes faster across all three chunk sizes without checksum verification.

![Batched CUDA Device API vs nvCOMP 6.1](../assets/performance-batch.svg)

## Reproduce

Use the [build guide](build.md) to prepare separate CPU and CUDA builds (`CPU`
and `CUDA`). Use a quiet Linux host with `/dev/shm` scratch space:

```sh
python3 bench/wikipedia.py data/validation/enwik9 text.json --dataset enwik9 \
  --cpu "$CPU" --cuda "$CUDA" \
  --mode auto-high --mode cuda-high --mode cpu-high --mode zstd3 --mode lz4 \
  --mode cuda-extreme --mode cpu-extreme --mode xz --mode zstd19 --mode bzip2 --mode gzip

python3 bench/gpu_resident_compare.py ./build/fg_device_bench ./build/fg_bench \
  "$DEV/real-general-v1-dev" device.json --scratch-root /dev/shm \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd-256k

./build/fg_cuda_batch_bench "$DEV/real-general-v1-dev/censusdp1tract.sqlite" 65536 67108864 5
```
