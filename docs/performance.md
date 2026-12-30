# Performance

Measurements are grouped by execution boundary so CLI processes and in-process
SDK calls are never conflated:

- **Single-file CLI:** [`enwik9`](#large-text-compression-benchmark),
  [18 production files](#18-production-files-2026),
  [33-file multi-category suite](#33-file-multi-category-suite),
  [archival BWT & LZMA2](#archival-bwt-and-lzma2-comparison-546-gb),
  [Silesia](#silesia-corpus-12-canonical-files-2119-mb),
  [supplementary archival](#supplementary-9-file-archival-comparison-195-gb),
  and [session workflow](#realistic-6-command-workflow).
- **Multi-file CLI:** [one command for 15 files](#one-command-for-many-files).
- **In-process C/CUDA SDK:** [host buffers](#reused-encoders-on-host-buffers),
  [resident VRAM](#data-already-on-the-gpu), and
  [batched VRAM](#batched-device-buffers).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-overview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-overview-light.svg">
  <img alt="Host SDK, device buffers and single-file CLI results with separate speed scales" src="../assets/performance-overview-light.svg" width="100%">
</picture>

## Methodology and test environment

- **Hardware, builds, and provenance:** Linux x86-64, Ryzen 9 5900XT (16 cores
  / 32 threads), RTX 4070 Ti SUPER, CUDA 13.5. Flagship suites
  (`v010-workloads-2026*.json`, `v010-holdout-*.json`, `v010-ltcb.json`,
  `v010-bwt-compare.json`, `v010-silesia.json`, `v010-unseen-holdout.json`)
  used the final `0.1.0` CUDA release binary (`2227746f…`) and separate
  CPU-only binary (`8a6c04a6…`). The 6-command session workflow
  (`v010-daemonless.json`), 15-file batch (`v010-batch.json`), and forced
  `--backend cpu` `cpu-high` rows in the 18- and 33-file CLI suites were
  captured with an earlier pre-release `0.1.0` CUDA-capable executable
  (`4924080a…`, verified with the same `8a6c04a6…` CPU-only decoder); `cpu-high`
  rows therefore represent forced CPU encoding on that executable rather than
  the static musl or standalone CPU-only binary. [Raw JSON](../bench/public/)
  records binary SHA-256 digests and tool versions (`zstd 1.6.0`, `lz4 1.11.1`,
  `xz 5.8.5`, `7-Zip 26.06`, `bzip3 1.5.5`, `bsc 3.4.1`, `nvCOMP 6.1`).
- **Thread counts:** Multithreaded CPU tools ran with automatic threading on
  the 16C/32T host (`zstd -T0`, `lz4 -T0`, `xz -T0`, `7z -mmt=on`, `bsc`, and
  Fulgur `--backend cpu`) unless an explicit thread count is shown
  (`bzip3 -j 32`, `zstd -3 -T32`, single-threaded `gzip -6` and `bzip2 -9`, and
  `lz4 -1` default multithreading in `enwik9` and Silesia). Ordinary `zstd -d`
  and `lz4 -d` restores omit explicit thread flags.
- **Cold vs. warm routing:** **Cold** runs pass `--no-gpu-session` (or
  `FULGUR_GPU_SESSION=0`), paying full process and CUDA startup on every
  command. **Warm** runs let a fresh CLI reuse an active per-user GPU session
  (`FULGUR_GPU_SESSION=1`). Note that `bench/run.py` did not record
  `FULGUR_GPU_SESSION` inside per-trial JSON metadata, and the cold multi-file
  JSON files (`v010-workloads-2026.json`, `v010-holdout-cli.json`) recorded
  CPU/peer rounds before CUDA rounds rather than rotating all configurations
  together. With `--backend auto`, small inputs complete on CPU while larger
  inputs route to CUDA; **CPU** rows force `--backend cpu`.
- **Verification:** CLI multi-file (`bench/run.py`), Wikipedia
  (`bench/wikipedia.py`), archival (`bwt_compare.py`, `silesia_compare.py`,
  `unseen_holdout_compare.py`), host SDK, and resident VRAM harnesses verify
  100% of restored bytes on every trial outside the timers (`cmp` or SHA-256).
  The batched CUDA harness (`fg_cuda_batch_bench`) verifies the warmup pass per
  configuration; the session-workflow harness (`bench/daemonless_compare.py`)
  verifies the last output of repeated single-file runs and the final round of
  each 6-command sequence. CLI times cover process spawn, I/O to tmpfs without
  fsync, and exit. All Fulgur CLI restores used the CPU-only build except the
  explicitly labeled `GPU restore` Extreme rows.
- **Aggregation:** Rates use original decimal bytes (MB/s or GB/s). Stored is
  archive bytes divided by input bytes. For multi-file CLI runs, sizes use the
  largest complete round per configuration so adaptive handoff outputs stay
  consistent; throughput divides total input by the sum of per-file medians,
  with min–max complete-round throughput in parentheses. Differences within 2%
  speed (or overlapping round ranges) or 0.5% size count as parity.
- **Windows x64 notes:** The 14 raw JSON files in `bench/public/` cover Linux
  only. In pre-release native Windows 11 validation on identical Ryzen 9 5900XT
  + RTX 4070 Ti SUPER hardware (MSVC 19.44, WDDM), archives were bit-identical
  and large-file workflows (`enwik9`, 5.46 GB BWT), 128 MiB resident VRAM,
  batched VRAM, and checked CUDA streaming matched Linux, while small
  boundaries showed WDDM launch latency (~0.25–0.45 ms on 16 MiB calls,
  amortized at 128 MiB), ~4 ms `CreateProcessW` + NTFS temp overhead on short
  CLI calls, and ~10–15% single-thread MSVC vs. GCC 16.2 CPU codegen
  differences on `high` and `extreme`.

## Large Text Compression Benchmark

### enwik9 (1,000,000,000 bytes)

The [Wikipedia harness](../bench/wikipedia.py) stages `enwik9` on tmpfs, runs
fresh cold CLI processes (`--no-gpu-session`), and checks both MD5 and `cmp`
after every pair. When both first times are under 5 s, it runs three pairs and
reports separate medians; otherwise one run.

| Encoder | Threads / mode | Archive bytes | Encode s | CPU restore s |
| --- | --- | ---: | ---: | ---: |
| Fulgur High (warm session) | warm `cuda` (2 rounds) | 269,922,634 | 0.276 (0.272–0.281) | 0.402 (0.390–0.414) |
| Fulgur High (cold auto) | cold `auto` | 271,524,187 | 0.501 (0.500–0.501) | 0.423 (0.418–0.435) |
| Fulgur High (forced CUDA) | cold `cuda` | 269,922,634 | 0.494 (0.490–0.510) | 0.425 (0.416–0.434) |
| Fulgur High (CPU) | CPU · auto | 309,150,001 | 1.224 (1.219–1.248) | 0.461 (0.441–0.463) |
| `zstd -3 -T0` | CPU · `-T0` | 312,109,709 | 0.565 (0.556–0.575) | 0.747 (0.747–0.774) |
| `lz4 -1` | CPU · default MT | 506,335,921 | 0.487 (0.483–0.493) | 0.453 (0.451–0.461) |

Cold `auto` High cuts **40.6 MB (-13.0%)** off `zstd -3 -T0` while beating it in
both encode (**0.501 s** vs 0.565 s) and CPU restore (**0.423 s** vs 0.747 s,
**1.77×** faster), and restores faster than `lz4 -1` at roughly half the size
(271.5 MB vs 506.3 MB). Even CPU-only High stores 3.0 MB less than `zstd -3`
and restores **1.62×** faster on CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-frontier-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-frontier-light.svg">
  <img alt="enwik9 archive size vs CLI compression speed" src="../assets/performance-frontier-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-enwik9-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-enwik9-light.svg">
  <img alt="enwik9 archive size, encode speed, and CPU restore speed" src="../assets/performance-enwik9-light.svg" width="100%">
</picture>

### Single archival observations (`enwik9`)

| Encoder | Threads / mode | Archive bytes | Encode s | CPU restore s |
| --- | --- | ---: | ---: | ---: |
| Fulgur Extreme (CUDA) | cold `cuda` | 163,945,283 | 6.359 | 4.921 |
| Fulgur Extreme (CPU) | CPU · auto | 185,784,129 | 74.728 | 8.764 |
| `xz -6 -T0` | CPU · `-T0` | 233,403,104 | 30.187 | 0.755 |
| `zstd -19 -T0` | CPU · `-T0` | 235,328,939 | 45.600 | 0.779 |
| `bzip2 -9` | CPU · 1T | 253,977,891 | 46.126 | 22.841 |
| `gzip -6` | CPU · 1T | 323,742,882 | 25.726 | 2.613 |

CUDA Extreme compresses `enwik9` to **163.9 MB**, compared with 210.6 MB for
`7z -mx=9`, 213.7 MB for `zstd --ultra -22`, 214.2 MB for `xz -9e`, and
233.4 MB for `xz -6`. The `enwik9` and frontier charts plot the matched
`v010-bwt-compare.json` run (**6.22 s** encode, **4.73 s** CPU restore,
**4.06 s** GPU restore alongside `7z`, `xz -9e`, `bzip3`, and `bsc`), while the
table above records the separate `v010-ltcb.json` capture (6.359 s / 4.921 s).
Including the 3-file C++20 rescue decoder (~119 KB `.tar.xz` source; ~258 KB
binary), the self-contained LTCB footprint is **164.06 MB** source /
**164.20 MB** binary. `xz` and `zstd` restore faster on CPU.

[Raw `enwik9` trials](../bench/public/v010-ltcb.json) ·
[Warm session `enwik9` trials](../bench/public/v010-workloads-2026-resident.json)

## 18 production files (2026)

The [production suite](../bench/real-workloads-2026-manifest.json) totals
10,369,035,949 bytes across 18 real-world files (source trees, ML weights,
logs, CSV telemetry, Parquet, audio, Wikipedia). The [CLI harness](../bench/run.py)
runs one fresh process per file on tmpfs over two rotated rounds:

| Encoder | Mode / threads | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Fulgur Fast | warm `auto` | 3,894,783,892 | 37.56% | 3,903 (3,807–4,004) | 2,051 (2,038–2,065) |
| Fulgur High | warm `auto` | 3,775,405,170 | 36.41% | 3,120 (3,048–3,196) | 2,031 (2,029–2,033) |
| Fulgur High | warm `cuda` | 3,773,803,617 | 36.39% | 3,211 (3,189–3,233) | 2,041 (2,034–2,048) |
| Fulgur LZ | warm `auto` | 5,841,966,996 | 56.34% | 3,362 (3,343–3,380) | 2,490 (2,484–2,497) |
| Fulgur Fast | cold `auto` | 4,012,095,676 | 38.69% | 2,110 (2,103–2,117) | 2,137 (2,131–2,144) |
| Fulgur High | cold `auto` | 3,793,882,583 | 36.59% | 1,799 (1,768–1,831) | 2,099 (2,097–2,102) |
| Fulgur High | cold `cuda` | 3,773,803,617 | 36.39% | 1,538 (1,537–1,539) | 2,070 (2,070–2,071) |
| Fulgur High | CPU · auto | 4,054,676,703 | 39.10% | 1,030 (1,030–1,030) | 2,241 (2,239–2,244) |
| `zstd -6 -T0` | CPU · `-T0` | 4,078,785,422 | 39.34% | 1,168 (1,159–1,177) | 1,723 (1,711–1,736) |
| `zstd -3 -T0` | CPU · `-T0` | 4,220,734,624 | 40.71% | 1,522 (1,520–1,525) | 1,650 (1,639–1,661) |
| `lz4 -1 -T0` | CPU · `-T0` | 5,467,165,463 | 52.73% | 1,936 (1,936–1,937) | 2,318 (2,300–2,337) |

Warm `auto` Fast reaches **3,903 MB/s** (**2.02×** `lz4 -1 -T0` at **1.57 GB
smaller**, and **2.56×** `zstd -3 -T0` at **326 MB smaller**). Warm `auto` High
saves **445.3 MB (-10.6%)** against `zstd -3 -T0` at **2.05×** its encode
speed. Cold `auto` Fast (**2,110 MB/s**) and cold `auto` High (**1,799 MB/s**)
beat `lz4 -1 -T0` and `zstd -3 -T0` respectively even without a warm session.
Without a GPU, CPU-only High stores less than `zstd -6 -T0` (39.10% vs 39.34%)
and restores at **2,241 MB/s** (**1.36×** `zstd -3`).

The [Extreme subset](../bench/public/v010-workloads-2026-extreme.json) covers
10 SHA-256-verified production files, including `ghcn-2020.csv` (**5.07%**,
67.6 MB), `openalex-sources-2026-02-09.jsonl` (**2.36%**, 218.6 KB),
`librispeech-dev.s16le` (**53.81%**, 334.0 MB via 8-tap differential LMS PCM
prefilter), and `smollm2-135m-bf16.safetensors` (**67.07%**, 180.5 MB). On
dense FP32 weights (`bert-base-uncased.safetensors`), CUDA High stores less
than CUDA Extreme.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-cli-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-cli-hero-light.svg">
  <img alt="18 production files everyday CLI throughput and archive size" src="../assets/performance-cli-hero-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-workloads-2026-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-workloads-2026-light.svg">
  <img alt="All 18 production files, cold and warm High relative to Zstandard level 3" src="../assets/performance-workloads-2026-light.svg" width="100%">
</picture>

[Cold production and peers](../bench/public/v010-workloads-2026.json) ·
[Warm production](../bench/public/v010-workloads-2026-resident.json)

## 33-file multi-category suite

The [33-file suite](../bench/real-general-v2-holdout-manifest.json) spans 14
file categories totaling 4,596,643,260 bytes (three rotated rounds on tmpfs):

| Encoder | Mode / threads | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Fulgur Fast | warm `auto` | 2,724,778,536 | 59.28% | 2,852 (2,523–2,857) | 1,741 (1,711–1,769) |
| Fulgur High | warm `auto` | 2,621,013,426 | 57.02% | 2,695 (2,461–2,648) | 1,719 (1,702–1,735) |
| Fulgur High | warm `cuda` | 2,615,271,845 | 56.90% | 2,700 (2,443–2,693) | 1,715 (1,693–1,732) |
| Fulgur LZ | warm `auto` | 3,512,575,077 | 76.42% | 2,499 (2,410–2,496) | 2,096 (2,079–2,101) |
| Fulgur Fast | cold `auto` | 2,888,706,228 | 62.84% | 1,432 (1,326–1,486) | 1,853 (1,834–1,848) |
| Fulgur High | cold `auto` | 2,647,044,370 | 57.59% | 1,214 (1,064–1,279) | 1,722 (1,698–1,726) |
| Fulgur High | cold `cuda` | 2,615,271,845 | 56.90% | 831 (577–962) | 1,697 (1,691–1,698) |
| Fulgur High | CPU · auto | 2,752,475,369 | 59.88% | 818 (801–826) | 1,760 (1,740–1,769) |
| `zstd -6 -T0` | CPU · `-T0` | 2,742,775,522 | 59.67% | 822 (810–830) | 1,613 (1,567–1,621) |
| `zstd -3 -T0` | CPU · `-T0` | 2,811,922,005 | 61.17% | 1,127 (1,120–1,128) | 1,556 (1,545–1,556) |
| `lz4 -1 -T0` | CPU · `-T0` | 3,315,109,706 | 72.12% | 1,679 (1,654–1,682) | 2,074 (2,039–2,070) |

Warm `auto` High runs at **2.39×** `zstd -3 -T0` and **1.61×** `lz4 -1 -T0`,
saving **190.9 MB** vs `zstd -3` with smaller byte totals in **14/14
categories**. Warm Fast hits **2,852 MB/s** (**2.53×** `zstd -3`, 87.1 MB
smaller). Cold `auto` High records a higher median than `zstd -3` (1,214 vs
1,127 MB/s) while saving **164.9 MB**, though its round range (1,064–1,279)
overlaps `zstd -3` (1,120–1,128), placing encode speed at parity under the
range rule. CPU High (`--backend cpu`) matches `zstd -6 -T0` on encode speed
(818 vs 822 MB/s) and stored size (59.88% vs 59.67%) while restoring faster on
CPU (1,760 vs 1,613 MB/s). `lz4 -1 -T0` remains faster on cold encode and CPU
restore.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-holdout-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-holdout-light.svg">
  <img alt="Cold and warm High archive sizes relative to Zstandard across 14 categories" src="../assets/performance-holdout-light.svg" width="100%">
</picture>

[Cold 33-file suite and peers](../bench/public/v010-holdout-cli.json) ·
[Warm 33-file suite](../bench/public/v010-holdout-resident.json)

<details>
<summary>Compare both CLI suites graphically</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-cli-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-cli-light.svg">
  <img alt="CLI throughput, round ranges and archive shares for both corpora" src="../assets/performance-cli-light.svg" width="100%">
</picture>

</details>

## Archival BWT and LZMA2 comparison (5.46 GB)

The [BWT harness](../bench/bwt_compare.py) compares Fulgur Extreme (CUDA
encode, with both portable CPU restore and GPU inverse-BWT restore) against
`bsc 3.4.1`, `bzip3 1.5.5`, `xz 5.8.5`, `7-Zip 26.06`, and `zstd 1.6.0` across
four real-world files totaling **5.46 GB** on tmpfs (`enwik9`, `HDFS.log`,
`linux-6.12.tar`, `ghcn-2020.csv`), SHA-256 verified outside timers:

| Encoder | Total (5.46 GB in) | Stored | Encode MB/s | Restore MB/s | `enwik9` | `HDFS.log` | `linux-6.12.tar` | `ghcn-2020.csv` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CPU restore)** | **437.9 MB** | **8.02%** | 236 | 336 | **163.9 MB** | **62.8 MB** | 143.6 MB | **67.6 MB** |
| **Fulgur Extreme (GPU restore)** | **437.9 MB** | **8.02%** | 241 | 414 | **163.9 MB** | **62.8 MB** | 143.6 MB | **67.6 MB** |
| `bzip3 -b 256 -j 32` | 520.9 MB | 9.55% | 67 | 80 | 175.2 MB | 82.3 MB | 142.2 MB | 121.1 MB |
| `bsc -b128 -e2 -G` (GPU) | 521.0 MB | 9.55% | **421** | 434 | 180.2 MB | 80.8 MB | 141.8 MB | 118.2 MB |
| `xz -9e -T0` | 531.1 MB | 9.73% | 8 | 987 | 214.2 MB | 85.9 MB | **139.9 MB** | 91.1 MB |
| `bzip3 -b 64 -j 32` | 533.1 MB | 9.77% | 107 | 205 | 185.7 MB | 86.5 MB | 142.8 MB | 118.2 MB |
| `7z -mx=9` (LZMA2) | 543.0 MB | 9.95% | 16 | 761 | 210.6 MB | 95.4 MB | 141.0 MB | 96.0 MB |
| `zstd --ultra -22 -T0` | 553.1 MB | 10.13% | 4 | 1,513 | 213.7 MB | 92.2 MB | 143.6 MB | 103.6 MB |
| `xz -6 -T0` | 582.7 MB | 10.68% | 62 | 1,552 | 233.4 MB | 100.3 MB | 150.9 MB | 98.0 MB |
| `zstd -19 -T0` | 593.1 MB | 10.87% | 28 | **1,884** | 235.3 MB | 98.3 MB | 152.5 MB | 107.0 MB |

Fulgur Extreme saves **83.0 MB** over `bzip3 -b 256` and GPU `bsc`, **93.2 MB**
over `xz -9e` at **30.6×** its encode speed, **105.1 MB** over `7z -mx=9` at
**15.2×** its speed, and **115.2 MB** over `zstd --ultra -22` at **62.9×** its
speed (ratios computed from unrounded elapsed times), winning `enwik9`,
`HDFS.log`, and `ghcn-2020.csv`. Tradeoffs: `xz -9e` (139.9 MB) and `7z -mx=9`
(141.0 MB) beat Extreme on `linux-6.12.tar` (143.6 MB), GPU `bsc` encodes
faster, and `xz`, `7z`, and `zstd` restore faster on CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-bwt-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-bwt-light.svg">
  <img alt="Archival BWT and LZMA2 comparison across 5.46 GB" src="../assets/performance-bwt-light.svg" width="100%">
</picture>

[Raw BWT trials and commands](../bench/public/v010-bwt-compare.json)

## Silesia corpus (12 canonical files, 211.9 MB)

The [Silesia harness](../bench/silesia_compare.py) runs fresh cold CLI
processes (`--no-gpu-session` for Fulgur) on tmpfs with SHA-256 verification:

| Encoder | Total (211.9 MB in) | Stored | Encode s | CPU restore s |
| --- | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA, cold)** | **44.62 MB** | **21.05%** | 10.24 | 4.08 |
| `bzip3 -b 64 -j 32` | 46.43 MB | 21.91% | 10.45 | 13.00 |
| `bsc -b64 -e2` (CPU / GPU) | 46.54 MB | 21.96% | **2.66** / 3.79 | 1.16 / 1.18 |
| `xz -9e -T0` | 48.46 MB | 22.86% | 62.76 | 1.26 |
| `7z -mx=9` (LZMA2) | 48.76 MB | 23.01% | 26.07 | 1.32 |
| `xz -6 -T0` | 49.41 MB | 23.31% | 33.37 | 1.01 |
| `zstd --ultra -22 -T0` | 52.37 MB | 24.71% | 76.89 | 0.28 |
| `zstd -19 -T0` | 52.90 MB | 24.96% | 46.91 | 0.22 |
| **Fulgur High (CUDA, cold)** | **56.87 MB** | **26.83%** | 2.31 | 0.27 |
| `zstd -3 -T0` | 66.22 MB | 31.24% | 0.57 | **0.19** |
| `lz4 -1` | 100.34 MB | 47.35% | 0.20 | 0.21 |

Fulgur Extreme leads total Silesia density at **44.62 MB (21.05%)**, ahead of
`bzip3 -b 64` by 1.81 MB (with 3.18× faster CPU restore), `bsc -b64 -e2` by
1.92 MB, `xz -9e` by 3.84 MB, `7z -mx=9` by 4.14 MB, and `zstd --ultra -22` by
7.75 MB. Everyday High stores 9.35 MB (-14.1%) less than `zstd -3`. Per-file
tradeoffs: Extreme wins `ooffice` and `xml` outright and leads the aggregate;
`7z -mx=9` wins `mozilla` and `sao`; `xz -9e` wins `samba`; `bzip3` wins
`dickens`, `mr`, `reymont`, and `x-ray`; `bsc` wins `nci`, `osdb`, and
`webster`. Cold `--no-gpu-session` pays 12× CUDA startups across the 12 small
files, so `bsc` encodes faster on Silesia.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-silesia-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-silesia-light.svg">
  <img alt="Silesia corpus archive size and timings" src="../assets/performance-silesia-light.svg" width="100%">
</picture>

[Raw Silesia trials](../bench/public/v010-silesia.json)

## Supplementary 9-file archival comparison (1.95 GB)

The [supplementary manifest](../bench/unseen-holdout-manifest.json) evaluates
nine diverse files totaling 1.95 GB that were not used for Extreme filter
tuning (Ruby and Rust tarballs, French and English prose, NOAA telemetry,
NetCDF-4 scientific grids, Godot binary assets, FP32 weights, and 4-bit LLM
weights). Run cold (`--no-gpu-session`) via the
[supplementary harness](../bench/unseen_holdout_compare.py):

| Encoder | Total (1.95 GB in) | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA, cold)** | **1,420.5 MB** | **72.97%** | 45 | 116 |
| `bzip3 -b 64 -j 32` | 1,427.8 MB | 73.35% | 34 | 45 |
| `bsc -b128 -e2 -G` (GPU) | 1,431.3 MB | 73.53% | 147 | 119 |
| **Fulgur High (CUDA, cold)** | **1,432.0 MB** | **73.56%** | **765** | **1,657** |
| `7z -mx=9` (LZMA2) | 1,437.0 MB | 73.82% | 15 | 123 |
| `xz -6 -T0` | 1,456.8 MB | 74.83% | 38 | 675 |
| `zstd -19 -T0` | 1,466.4 MB | 75.33% | 26 | 1,599 |
| `zstd -3 -T0` | 1,512.6 MB | 77.70% | 1,094 | 1,785 |

Fulgur Extreme leads the set at **1,420.5 MB (72.97%)**, 7.3 MB ahead of
`bzip3 -b 64` with 2.58× faster CPU restore. Everyday High (1,432.0 MB at
765 MB/s) matches `7z -mx=9` (1,437.0 MB, -0.35%, size parity under the 0.5%
rule) at **50×** its encode speed, driven by FP32 and quantized weights
(`mpnet.safetensors` and `qwen2.5-0.5b-instruct-q4_k_m.gguf`). Per-file losses:
`7z -mx=9` wins `godot-demo-assets.tar` and `ruby-3.4.5.tar`; `bsc` wins
`rust-1.90.tar` and `ncep-air-2023.nc`; `bzip3` wins both prose files; and
everyday High beats Extreme on both neural-weight files.

[Raw supplementary archival trials](../bench/public/v010-unseen-holdout.json)

## Realistic 6-command workflow

The [session workflow report](../bench/public/v010-daemonless.json) times three
repetitions of a 6-command mixed sequence totaling 528.7 MB (`go-8MB`,
`go-217MB`, `go-40MB`, `whisper-151MB`, `cpython-110MB`, `go-2MB`):

| Mode | Total time (median & range) | Throughput | Stored |
| --- | ---: | ---: | ---: |
| Fulgur High (warm session, zero flags) | **214 ms** (212–216 ms) | **2,466 MB/s** | 28.07% |
| Fulgur High (cold -> warm, zero flags) | **422 ms** (384–427 ms) | 1,254 MB/s | 28.56% |
| `lz4 -1` | 309 ms (308–312 ms) | 1,712 MB/s | 55.46% |
| `zstd -3 -T0` | 555 ms (555–562 ms) | 953 MB/s | 35.44% |
| Fulgur High (`--no-gpu-session`) | 612 ms (610–645 ms) | 864 MB/s | 29.43% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-daemonless-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-daemonless-light.svg">
  <img alt="Realistic 6-command CLI workflow" src="../assets/performance-daemonless-light.svg" width="100%">
</picture>

## One command for many files

The [batch harness](../bench/batch_compare.py) compresses 15 files (3.54 GB) in
one process and restores them in a second process on tmpfs over three rotated
rounds ([raw trials](../bench/public/v010-batch.json)):

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High (`auto`) | 2,155,187,146 | 60.81% | 2,334 (1,997–2,391) | 2,105 (1,978–2,151) |
| `zstd -3 -T0` | 2,384,218,897 | 67.27% | 1,427 (1,376–1,433) | 1,675 (1,667–1,680) |
| `zstd -3 -T32` | 2,384,218,897 | 67.27% | 1,385 (1,382–1,389) | 1,669 (1,656–1,680) |

## Reused encoders on host buffers

*In-process SDK boundary (excludes process startup and filesystem I/O).* Across
the [15 development files](../bench/real-general-v1-dev-manifest.json)
(3,544,209,877 bytes), each call starts and ends in host RAM, including PCIe
transfers and synchronization, excluding initialization and the first warm-up
call across three rotated runs ([raw trials](../bench/public/v010-warm-host.json)):

| Encoder | Archive bytes | Stored | Encode GB/s | SDK restore GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 2,154,096,755 | 60.78% | 4.44 (4.30–4.49) | 9.41 (9.22–9.51) |
| Fulgur Fast | 2,272,152,460 | 64.11% | 5.93 (5.72–6.00) | 9.11 (8.59–9.37) |
| Fulgur LZ | 2,919,292,125 | 82.37% | 6.35 (6.19–6.43) | 7.70 (7.47–7.79) |
| `nvCOMP 6.1` Zstd 256 KiB | 2,463,636,091 | 69.51% | 1.57 (1.53–1.61) | 5.43 (5.23–5.52) |
| `nvCOMP 6.1` Zstd | 2,521,147,330 | 71.13% | 1.76 (1.73–1.79) | 5.86 (5.77–5.94) |
| `nvCOMP 6.1` GDeflate 1 | 2,703,945,724 | 76.29% | 2.29 (2.23–2.34) | 6.04 (5.74–6.15) |
| `nvCOMP 6.1` LZ4 | 2,869,391,083 | 80.96% | 2.57 (2.55–2.62) | 6.19 (5.89–6.28) |

High and Fast beat all four `nvCOMP 6.1` configurations on size, encode speed,
and decode speed simultaneously. Tracked peak explicit device allocations on
High are **496 MiB**, with **134 ms** median initialization across 45 runs
(134.25 ms). The SDK fell back to CPU on incompressible
`luxembourg-261210.osm.pbf` across all three presets.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-host-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-host-light.svg">
  <img alt="Host-buffer SDK results including PCIe transfers" src="../assets/performance-host-light.svg" width="100%">
</picture>

## Data already on the GPU

*In-process VRAM SDK boundary (excludes PCIe transfers).* The
[device harness](../bench/gpu_resident_compare.py) samples seven inputs up to
128 MiB each (733,691,750 bytes total) from ready VRAM buffers to synchronized
completion ([raw trials](../bench/public/v010-resident.json)):

| Encoder | Archive bytes | Stored | Encode GB/s | GPU decode GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 387,761,372 | 52.85% | 4.99 | 19.50 |
| Fulgur Fast | 415,134,438 | 56.58% | 7.33 | 18.49 |
| Fulgur LZ | 576,303,960 | 78.55% | 11.96 | 36.96 |
| `nvCOMP 6.1` Zstd 256 KiB | 451,395,269 | 61.52% | 2.43 | 13.54 |
| `nvCOMP 6.1` GDeflate 1 | 507,400,204 | 69.16% | 3.77 | 28.24 |
| `nvCOMP 6.1` LZ4 | 568,097,295 | 77.43% | 4.66 | 36.89 |

Fulgur LZ encodes **2.57× faster** than `nvCOMP LZ4` (11.96 vs 4.66 GB/s) and
matches its decode speed (36.96 vs 36.89 GB/s) while retaining per-tile
Adler-32 checksums and portable CPU decoding (`nvCOMP LZ4` stores 1.1 pp less).
Fulgur High decodes at **19.50 GB/s** (**1.44×** `nvCOMP Zstd-256k`) at 52.85%
stored and 2.05× its encode speed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-device-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-device-light.svg">
  <img alt="Device-to-device encode and GPU decode rates" src="../assets/performance-device-light.svg" width="100%">
</picture>

## Batched device buffers

*In-process VRAM SDK boundary.* `fg_cuda_compress_batch` (`FG_LZ`) and
`fg_cuda_decompress_batch` (with `FG_CUDA_BATCH_LZ_ONLY`) process independent
device pointer arrays in a single launch with **0 B temporary workspace VRAM**
and zero host synchronization on non-NULL streams (whole-buffer resident
`fg_cuda_compress` and default mixed-format batch decode allocate reusable
device workspaces). Measured with `fg_cuda_batch_bench` across 6 real-world
files (394.7 MB total, 5 repeats, warmup pass byte-verified per configuration;
[raw trials](../bench/public/v010-cuda-batch.json)):

| Chunk size | Codec | Stored | Encode GB/s | Decode GB/s | Temp VRAM |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 KiB | **Fulgur LZ Batch** | 79.72% | **18.93** | 42.95 | **0 B** |
| 16 KiB | `nvCOMP 6.1` LZ4 | 79.40% | 7.55 | 61.10 | caller-allocated |
| 16 KiB | `nvCOMP 6.1` Snappy | 75.53% | 9.78 | **118.53** | caller-allocated |
| 16 KiB | `nvCOMP 6.1` Zstd | 65.41% | 3.13 | 27.05 | caller-allocated |
| 64 KiB | **Fulgur LZ Batch** | 79.62% | **17.76** | 49.84 | **0 B** |
| 64 KiB | `nvCOMP 6.1` LZ4 | 78.33% | 6.42 | 37.17 | caller-allocated |
| 64 KiB | `nvCOMP 6.1` Snappy | 74.91% | 7.29 | **109.34** | caller-allocated |
| 64 KiB | `nvCOMP 6.1` Zstd | 64.44% | 2.78 | 17.92 | caller-allocated |
| 256 KiB | **Fulgur LZ Batch** | 79.60% | **13.97** | 27.03 | **0 B** |
| 256 KiB | `nvCOMP 6.1` LZ4 | 77.83% | 2.65 | 11.17 | caller-allocated |
| 256 KiB | `nvCOMP 6.1` Snappy | 74.75% | 3.40 | **48.31** | caller-allocated |
| 256 KiB | `nvCOMP 6.1` Zstd | 63.58% | 2.38 | 10.42 | caller-allocated |

Every compressed chunk is a standalone, Adler-32 verified `.fg` frame decodable
on any CPU. At 64 KiB, Fulgur LZ Batch encodes **2.77× faster** than
`nvCOMP LZ4` and decodes **1.34× faster**; at 256 KiB, **5.27× faster** encode
and **2.42× faster** decode. Tradeoffs: `nvCOMP Snappy` decodes faster without
checksum verification, and `nvCOMP LZ4` stores 0.3–1.8 pp less across chunks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-batch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-batch-light.svg">
  <img alt="Batched CUDA Device API vs nvCOMP 6.1" src="../assets/performance-batch-light.svg" width="100%">
</picture>

## Reproduce

Prepare CPU and CUDA builds via [`docs/build.md`](build.md). Include
`-DFULGUR_BENCHMARK=ON` (and `-DFULGUR_NVCOMP_ROOT=/path/to/nvcomp` for
`nvCOMP` baselines) to build `fg_bench`, `fg_device_bench`, and
`fg_cuda_batch_bench`, and `-DFULGUR_BWT=ON` with `FULGUR_LIBCUBWT_SOURCE_DIR`
for CUDA Extreme. Stage the public real-world corpora with
`bench/real_corpus.py` (see [`bench/GENERAL-V1.md`](../bench/GENERAL-V1.md)):

```sh
# 18-file production CLI (cold vs warm session) and 33-file suite
FULGUR_GPU_SESSION=0 python3 bench/run.py prod-cold.json --suite fulgur \
  --fulgur "$CUDA" --fulgur-decoder "$CPU" --corpus real-workloads-2026 \
  --data-root "$DATA" --scratch-root /dev/shm --runs 2 \
  --fulgur-point auto-fast --fulgur-point auto-high --fulgur-point cuda-high --fulgur-point cpu-high

"$CUDA" gpu warm
FULGUR_GPU_SESSION=1 python3 bench/run.py prod-warm.json --suite fulgur \
  --fulgur "$CUDA" --fulgur-decoder "$CPU" --corpus real-workloads-2026 \
  --data-root "$DATA" --scratch-root /dev/shm --runs 2 \
  --fulgur-point auto-fast --fulgur-point auto-high --fulgur-point cuda-high --fulgur-point auto-lz
"$CUDA" gpu stop

# enwik9 (LTCB)
python3 bench/wikipedia.py data/validation/enwik9 text.json --dataset enwik9 \
  --cpu "$CPU" --cuda "$CUDA" \
  --mode auto-high --mode cuda-high --mode cpu-high --mode zstd3 --mode lz4 \
  --mode cuda-extreme --mode cpu-extreme --mode xz --mode zstd19 --mode bzip2 --mode gzip

# Resident VRAM and batched CUDA Device API (built in build/cuda with -DFULGUR_BENCHMARK=ON)
python3 bench/gpu_resident_compare.py ./build/cuda/fg_device_bench ./build/cuda/fg_bench \
  "$DEV/real-general-v1-dev" device.json --scratch-root /dev/shm \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd-256k

./build/cuda/fg_cuda_batch_bench "$DEV/real-general-v1-dev/censusdp1tract.sqlite" 65536 67108864 5
```
