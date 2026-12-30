# Performance

For a single file, start with [`enwik9`](#large-text-compression-benchmark).
For repeated commands, compare [cold and warm CLI runs](#one-process-per-file).
For an application, choose the boundary where your data lives:
[host memory](#reused-encoders-on-host-buffers),
[whole VRAM buffers](#data-already-on-the-gpu), or
[batched device chunks](#batched-device-buffers).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-overview-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-overview-light.svg">
  <img alt="Host SDK, device buffers and single-file CLI results with separate speed scales" src="../assets/performance-overview-light.svg" width="100%">
</picture>

## Reading the results

- **Machine and binaries.** Linux x86-64, Ryzen 9 5900XT (16 cores / 32
  threads), RTX 4070 Ti SUPER, CUDA 13.5. Suites were captured across final
  `0.1.0` native CUDA and CPU-shared release validation builds on the same
  machine. [Raw JSON](../bench/public/) records the exact executable SHA-256
  hashes for the everyday CLI, Wikipedia, Silesia, supplementary archival, and
  warm-host/resident SDK suites (and tool version strings in
  `v010-bwt-compare.json`).
- **Integrity.** Each timed comparison verified every restored byte outside the
  timers (direct byte comparison/`cmp` in the everyday CLI, SDK, and Wikipedia
  harnesses; SHA-256 verification in the archival BWT, Silesia, and
  supplementary harnesses). CLI times include startup, file I/O and process
  exit. Outputs went to tmpfs without a durability flush. Each codec restored
  its own output. All Fulgur CLI restores used the CPU-only build except the
  explicitly labeled `GPU restore` Extreme rows.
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
- **Windows x64 notes.** On identical Ryzen 9 5900XT + RTX 4070 Ti SUPER
  hardware under Windows 11 (MSVC 19.44, WDDM), Fulgur produces bit-exact
  archives and matches or exceeds Linux on large-file workflows (`enwik9`,
  5.46 GB BWT), 128 MiB resident VRAM, batched VRAM, and checked CUDA
  streaming. Fixed Windows platform overheads remain on small-buffer and
  short-CLI boundaries: ~0.25–0.45 ms WDDM launch/sync latency on 16 MiB
  device-API calls (amortized away at 128 MiB), ~4 ms `CreateProcessW` startup
  plus NTFS vs. Linux `tmpfs` temp I/O on 24 MiB single-file CLI round trips,
  and ~10–15% single-thread MSVC vs. GCC 16.2 CPU codegen on `high`/`extreme`.

## Large Text Compression Benchmark

### enwik9

The [Wikipedia harness](../bench/wikipedia.py) stages 1,000,000,000 bytes on
tmpfs. Each direction starts a fresh process (`--no-gpu-session`). The harness
checks MD5 and runs `cmp` after each pair. If both first times are under five
seconds it runs three pairs and reports separate medians; otherwise one run.

| Encoder | Archive bytes | Encode s | CPU restore s |
| --- | ---: | ---: | ---: |
| High · cold auto | 271,524,187 | 0.501 (0.500–0.501) | 0.423 (0.418–0.435) |
| High · forced CUDA | 269,922,634 | 0.494 (0.490–0.510) | 0.425 (0.416–0.434) |
| High · CPU | 309,150,001 | 1.224 (1.219–1.248) | 0.461 (0.441–0.463) |
| zstd -3 -T0 | 312,109,709 | 0.565 (0.556–0.575) | 0.747 (0.747–0.774) |
| lz4 -1 | 506,335,921 | 0.487 (0.483–0.493) | 0.453 (0.451–0.461) |

Cold `auto` High cut **40.6 MB (−13.0%)** off `zstd -3 -T0` while beating it
in both encode (**0.501 s** vs 0.565 s) and CPU restore (**0.423 s** vs 0.747 s,
**1.77×** faster), and beat `lz4 -1` CPU restore (**0.423 s** vs 0.453 s) at
roughly half the archive size (**271.5 MB** against LZ4's **506.3 MB**).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-frontier-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-frontier-light.svg">
  <img alt="enwik9 speed-density Pareto frontier and CPU restore speed" src="../assets/performance-frontier-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-enwik9-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-enwik9-light.svg">
  <img alt="enwik9 archive size, encode speed, and CPU restore speed" src="../assets/performance-enwik9-light.svg" width="100%">
</picture>

### Single observations

| Encoder | Archive bytes | Encode s | CPU restore s |
| --- | ---: | ---: | ---: |
| Extreme · CUDA | 163,945,283 | 6.359 | 4.921 |
| Extreme · CPU | 185,784,129 | 74.728 | 8.764 |
| xz -6 -T0 | 233,403,104 | 30.187 | 0.755 |
| zstd -19 -T0 | 235,328,939 | 45.600 | 0.779 |
| bzip2 -9 | 253,977,891 | 46.126 | 22.841 |
| gzip -6 | 323,742,882 | 25.726 | 2.613 |

CUDA Extreme cut `enwik9` to **163.9 MB** against **210.6 MB** for `7z -mx=9`,
**213.7 MB** for `zstd --ultra -22`, **214.2 MB** for `xz -9e`, and **233.4 MB**
for `xz -6`. The `enwik9` and frontier charts above plot the matched
`v010-bwt-compare.json` run (where Extreme finishes `enwik9` in **6.22 s**
encode, **4.73 s** CPU restore, and **4.06 s** GPU restore alongside `7z`,
`xz -9e`, `bzip3`, and `bsc`), whereas the single-observation table reflects
the separate `v010-ltcb.json` capture (**6.359 s / 4.921 s**). Including the
standalone 3-file C++20 rescue decoder (`~119 KB` source `.tar.xz`;
`~258 KB` binary), the self-contained LTCB footprint is
**164.06 MB** source / **164.20 MB** binary. `xz` and `zstd` still restore much
faster on CPU.

[Text trials, command templates and hashes](../bench/public/v010-ltcb.json)

## One process per file

The frozen [33-file multi-category suite](../bench/real-general-v2-holdout-manifest.json)
spans 14 file categories totaling 4,596,643,260 bytes (originally frozen as a
validation set and re-evaluated across release candidates to track regressions).
The [production suite](../bench/real-workloads-2026-manifest.json) has 18 files
totaling 10,369,035,949 bytes and includes `enwik9`. The
[CLI harness](../bench/run.py) reads prechecked source files, writes named
archives and restores to tmpfs, rotates configuration order, and compares every
restored byte before recording a trial.

**Cold** means isolated commands (`FULGUR_GPU_SESSION=0`). **Warm** means a
fresh CLI connects to an existing per-user GPU session (`FULGUR_GPU_SESSION=1`).
Warm comparisons reference Zstandard and LZ4 from the matching cold suite.

### 33-file multi-category suite · three rounds

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur Fast (warm session) | 2,724,778,536 | 59.28% | 2,852 (2,523–2,857) | 1,741 (1,711–1,769) |
| Fulgur High (warm session) | 2,621,013,426 | 57.02% | 2,695 (2,461–2,648) | 1,719 (1,702–1,735) |
| Fulgur High (warm CUDA) | 2,615,271,845 | 56.90% | 2,700 (2,443–2,693) | 1,715 (1,693–1,732) |
| Fulgur LZ (warm session) | 3,512,575,077 | 76.42% | 2,499 (2,410–2,496) | 2,096 (2,079–2,101) |
| Fulgur Fast (cold auto) | 2,888,706,228 | 62.84% | 1,432 (1,326–1,486) | 1,853 (1,834–1,848) |
| Fulgur High (cold auto) | 2,647,044,370 | 57.59% | 1,214 (1,064–1,279) | 1,722 (1,698–1,726) |
| Fulgur High (cold CUDA) | 2,615,271,845 | 56.90% | 831 (577–962) | 1,697 (1,691–1,698) |
| Fulgur High (CPU) | 2,752,475,369 | 59.88% | 818 (801–826) | 1,760 (1,740–1,769) |
| zstd -6 -T0 | 2,742,775,522 | 59.67% | 822 (810–830) | 1,613 (1,567–1,621) |
| zstd -3 -T0 | 2,811,922,005 | 61.17% | 1,127 (1,120–1,128) | 1,556 (1,545–1,556) |
| lz4 -1 -T0 | 3,315,109,706 | 72.12% | 1,679 (1,654–1,682) | 2,074 (2,039–2,070) |

Warm High `auto` encoded at **2.39×** `zstd -3 -T0` and **1.61×** `lz4 -1 -T0`
while saving **190.9 MB** vs `zstd -3` with smaller byte totals in **14/14
categories**. Warm Fast reached **2,852 MB/s** at **59.28%** — **2.53×** faster
and **87.1 MB smaller** than `zstd -3 -T0` (and faster + 788 MB smaller than
warm `lz` because writing less archive data dominates CLI I/O). Cold `auto`
High (**1,214 MB/s**) beat `zstd -3 -T0` (**1,127 MB/s**) even from a cold
start while saving **164.9 MB**, though `lz4 -1 -T0` remained faster on cold
encode and CPU restore.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-holdout-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-holdout-light.svg">
  <img alt="Cold and warm High archive sizes relative to Zstandard across 14 categories" src="../assets/performance-holdout-light.svg" width="100%">
</picture>

[Cold 33-file suite and peers](../bench/public/v010-holdout-cli.json) ·
[Warm 33-file suite](../bench/public/v010-holdout-resident.json)

## 18 production files (2026)

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur Fast (warm session) | 3,894,783,892 | 37.56% | 3,903 (3,807–4,004) | 2,051 (2,038–2,065) |
| Fulgur High (warm session) | 3,775,405,170 | 36.41% | 3,120 (3,048–3,196) | 2,031 (2,029–2,033) |
| Fulgur High (warm CUDA) | 3,773,803,617 | 36.39% | 3,211 (3,189–3,233) | 2,041 (2,034–2,048) |
| Fulgur LZ (warm session) | 5,841,966,996 | 56.34% | 3,362 (3,343–3,380) | 2,490 (2,484–2,497) |
| Fulgur Fast (cold auto) | 4,012,095,676 | 38.69% | 2,110 (2,103–2,117) | 2,137 (2,131–2,144) |
| Fulgur High (cold auto) | 3,793,882,583 | 36.59% | 1,799 (1,768–1,831) | 2,099 (2,097–2,102) |
| Fulgur High (cold CUDA) | 3,773,803,617 | 36.39% | 1,538 (1,537–1,539) | 2,070 (2,070–2,071) |
| Fulgur High (CPU) | 4,054,676,703 | 39.10% | 1,030 (1,030–1,030) | 2,241 (2,239–2,244) |
| zstd -6 -T0 | 4,078,785,422 | 39.34% | 1,168 (1,159–1,177) | 1,723 (1,711–1,736) |
| zstd -3 -T0 | 4,220,734,624 | 40.71% | 1,522 (1,520–1,525) | 1,650 (1,639–1,661) |
| lz4 -1 -T0 | 5,467,165,463 | 52.73% | 1,936 (1,936–1,937) | 2,318 (2,300–2,337) |

In two rounds, warm `auto` Fast reached **3,903 MB/s** (**2.02×** `lz4 -1 -T0`
at **1.57 GB smaller**, and **2.56×** `zstd -3 -T0` at **326 MB smaller**),
while warm `auto` High saved **445.3 MB (−10.6%)** against `zstd -3 -T0` at
**2.05×** its encode throughput. Cold `auto` Fast reached **2,110 MB/s**
(**1.09×** `lz4 -1 -T0` even from a cold start at **1.46 GB smaller**), and
cold `auto` High (**1,799 MB/s**) beat `zstd -3 -T0` (`1,522 MB/s`) in both
directions while saving **426.9 MB**. The
[Extreme subset](../bench/public/v010-workloads-2026-extreme.json) records 10
SHA-256-verified production files, including `ghcn-2020.csv` (**5.07%**,
67.6 MB), `openalex-sources-2026-02-09.jsonl` (**2.36%**, 218.6 KB),
`librispeech-dev.s16le` (**53.81%**, 334.0 MB via 8-tap differential LMS
prefilter), and `smollm2-135m-bf16.safetensors` (**67.07%**, 180.5 MB); on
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

<details>
<summary>Compare both CLI suites graphically</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-cli-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-cli-light.svg">
  <img alt="CLI throughput, round ranges and archive shares for both corpora" src="../assets/performance-cli-light.svg" width="100%">
</picture>

</details>

### Archival BWT & LZMA2 comparison (5.46 GB)

The [BWT harness](../bench/bwt_compare.py) compares Fulgur Extreme (CUDA, both
portable CPU restore and CUDA GPU inverse-BWT restore) and High (CUDA) against
`bsc` 3.4.1 (OpenMP CPU and `-G` CUDA GPU), `bzip3` 1.5.5 (`-j 32` across
16 MiB, 64 MiB, and 256 MiB blocks), `xz -6`/`-9e -T0`, `7z -mx=9` (LZMA2), and
`zstd -19`/`--ultra -22 -T0` across four real-world files totaling **5.46 GB**
on tmpfs (`enwik9`, `HDFS.log`, `linux-6.12.tar`, and `ghcn-2020.csv`). Every
restored file was SHA-256 verified outside the timed intervals
(`contaminated: false`).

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

Fulgur Extreme produced the smallest total across the 5.46 GB set (**437.9 MB**,
saving **83.0 MB** over `bzip3 -b 256` and `bsc -b128 -e2 -G`, **93.2 MB** over
`xz -9e` at **29.5×** its encode speed, **105.1 MB** over `7z -mx=9` at
**14.8×** its speed, and **115.2 MB** over `zstd --ultra -22` at **59×** its
speed), winning `enwik9`, `HDFS.log`, and `ghcn-2020.csv`. On all four large
files, GPU-accelerated inverse BWT (**414 MB/s** aggregate, up 2.28× on GPU
unBWT kernel time) beats portable CPU restore (`336 MB/s`) while verifying
every `FBW` checkpoint identically. Trade-offs: `xz -9e` (`139.9 MB`) and
`7z -mx=9` (`141.0 MB`) beat Extreme on `linux-6.12.tar` (`143.6 MB`), GPU
`bsc -b128 -e2 -G` encodes faster, and `xz`/`7z`/`zstd` restore faster on CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-bwt-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-bwt-light.svg">
  <img alt="Archival BWT and LZMA2 comparison across 5.46 GB" src="../assets/performance-bwt-light.svg" width="100%">
</picture>

[BWT raw trials and per-file commands](../bench/public/v010-bwt-compare.json)

### Silesia corpus (12 canonical files, 211.9 MB)

The [Silesia harness](../bench/silesia_compare.py) stages the 12 canonical
Silesia files (211,938,580 B) on tmpfs and runs each compressor and CPU
decompressor in fresh cold CLI processes (`--no-gpu-session` for Fulgur,
SHA-256 verified outside timers, `contaminated: false`).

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

Fulgur Extreme leads total Silesia density at **44.62 MB (21.05%)**, beating
`bzip3 -b 64` by **1.81 MB** (while encoding faster and restoring **3.18×**
faster on CPU), `bsc -b64 -e2` by **1.92 MB**, `xz -9e` by **3.84 MB**
(**6.1×** faster even cold), `7z -mx=9` by **4.14 MB** (**2.5×** faster), and
`zstd --ultra -22` by **7.75 MB** (**7.5×** faster). Everyday Fulgur High
stores **9.35 MB (−14.1%)** less than `zstd -3`. Per-file trade-offs: Extreme
wins two individual files outright (`ooffice` and `xml`) and leads the
aggregate by combining `mozilla` (`14.34 MB`, −557 KB vs earlier pre-release),
`sao` (`4.60 MB` via lag-28 delta), `mr` (`2.18 MB` via 8-tap LMS PCM), and
`x-ray` (`3.78 MB`); `7z -mx=9` wins `mozilla` (`13.34 MB`) and `sao` (`4.41 MB`),
`xz -9e` wins `samba` (`3.74 MB` vs `3.98 MB`), `bzip3` wins `dickens`, `mr`,
`reymont`, and `x-ray`, and `bsc` wins `nci`, `osdb`, and `webster`. `bsc`
encodes faster on Silesia's 5–51 MB files, and cold `--no-gpu-session` pays
12× CUDA startup across the 12 small files (making GPU inverse BWT slower than
CPU restore on Silesia).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-silesia-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-silesia-light.svg">
  <img alt="Silesia corpus (12 files, 211.9 MB) archive size and timings" src="../assets/performance-silesia-light.svg" width="100%">
</picture>

[Silesia raw trials and per-file breakdown](../bench/public/v010-silesia.json)

### Supplementary 9-file archival comparison (1.95 GB)

The [supplementary archival manifest](../bench/unseen-holdout-manifest.json)
evaluates Extreme and High against archival peers across nine diverse real-world
files totaling **1.95 GB** that were not used for Extreme filter tuning (files
overlap with earlier everyday `high`/CLI manifests): Ruby and Rust source
tarballs (`ruby-3.4.5.tar`, `rust-1.90.tar`), French and English prose
(`hugo-les-miserables.txt`, `gutenberg.tar`), NOAA weather telemetry
(`725030-14732-2022.isd`), NetCDF-4 scientific grids (`ncep-air-2023.nc`),
mixed binary game assets (`godot-demo-assets.tar`), FP32 weights
(`mpnet.safetensors`), and 4-bit quantized LLM weights
(`qwen2.5-0.5b-instruct-q4_k_m.gguf`). Run via the
[supplementary archival harness](../bench/unseen_holdout_compare.py)
(`--no-gpu-session`, SHA-256 verified, `contaminated: false`):

| Encoder | Total (1.95 GB in) | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA, cold)** | **1,420.5 MB** | **72.97%** | 45 | 116 |
| `bzip3 -b 64 -j 32` | 1,427.8 MB | 73.35% | 34 | 45 |
| **Fulgur High (CUDA, cold)** | **1,432.0 MB** | **73.56%** | **765** | **1,657** |
| `bsc -b128 -e2 -G` (GPU) | 1,431.3 MB | 73.53% | 147 | 119 |
| `7z -mx=9` (LZMA2) | 1,437.0 MB | 73.82% | 15 | 123 |
| `xz -6 -T0` | 1,456.8 MB | 74.83% | 38 | 675 |
| `zstd -19 -T0` | 1,466.4 MB | 75.33% | 26 | 1,599 |
| `zstd -3 -T0` | 1,512.6 MB | 77.70% | 1,094 | 1,785 |

**Fulgur Extreme** leads the 1.95 GB set at **1,420.5 MB (72.97%)**, beating
`bzip3 -b 64` (`1,427.8 MB`, **−7.3 MB / −0.51%**, while encoding **1.3×**
faster and restoring **2.58×** faster on CPU), GPU `bsc -b128 -e2 -G`
(`1,431.3 MB`), `7z -mx=9` (`1,437.0 MB`), `xz -6`, and `zstd -19`. Everyday
**Fulgur High** (**1,432.0 MB** at **765 MB/s** cold encode / **1,657 MB/s**
CPU restore) beats `7z -mx=9` (`1,437.0 MB`) at **51×** its encode speed and
reaches size parity with GPU `bsc` (`1,431.3 MB`), driven by FP32 and quantized
weights (`mpnet.safetensors` `364.5 MB` High / `365.8 MB` Extreme vs `393.0 MB`
`7z -mx=9` and `401.1 MB` `xz -6`). Per-file losses: `7z -mx=9` wins
`godot-demo-assets.tar` (`204.0` vs `216.0 MB`) and `ruby-3.4.5.tar` (`16.47`
vs `17.51 MB`); `bsc` wins `rust-1.90.tar` (`21.82` vs `22.00 MB`) and
`ncep-air-2023.nc` (`315.9` vs `318.1 MB`); `bzip3` wins both prose files
(`hugo-les-miserables.txt` `0.775` vs `0.777 MB`, `gutenberg.tar` `1.126` vs
`1.143 MB`); and everyday Fulgur High beats Extreme on both `mpnet.safetensors`
(`364.5` vs `365.8 MB`) and 4-bit quantized `qwen2.5-0.5b-instruct-q4_k_m.gguf`
(`467.7` vs `478.8 MB`, beating every other tested codec).

[Supplementary archival raw trials](../bench/public/v010-unseen-holdout.json)

### Realistic 6-command workflow

The [session workflow report](../bench/public/v010-daemonless.json) verifies
every output via SHA-256 across three full repetitions of a six-command mixed
sequence (528.7 MB total: `go-8MB`, `go-217MB`, `go-40MB`, `whisper-151MB`,
`cpython-110MB`, `go-2MB`):

| Mode | Total time (median & range) | Throughput | Stored |
| --- | ---: | ---: | ---: |
| Fulgur High (warm session, zero flags) | **214 ms** (212–216 ms) | **2,466 MB/s** | 28.07% |
| Fulgur High (cold → warm, zero flags) | **422 ms** (384–427 ms) | 1,254 MB/s | 28.56% |
| `lz4 -1` | 309 ms (308–312 ms) | 1,712 MB/s | 55.46% |
| `zstd -3 -T0` | 555 ms (555–562 ms) | 953 MB/s | 35.44% |
| Fulgur High (`--no-gpu-session`) | 612 ms (610–645 ms) | 864 MB/s | 29.43% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-daemonless-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-daemonless-light.svg">
  <img alt="Realistic 6-command CLI workflow" src="../assets/performance-daemonless-light.svg" width="100%">
</picture>

## One command for many files

The [batch harness](../bench/batch_compare.py) compresses 15 named files
(3.54 GB) into separate archives in one process and restores them in a second
process on tmpfs over three rotated rounds ([raw trials](../bench/public/v010-batch.json)):

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| High · auto | 2,155,187,146 | 60.81% | 2,334 (1,997–2,391) | 2,105 (1,978–2,151) |
| zstd -3 -T0 | 2,384,218,897 | 67.27% | 1,427 (1,376–1,433) | 1,675 (1,667–1,680) |
| zstd -3 -T32 | 2,384,218,897 | 67.27% | 1,385 (1,382–1,389) | 1,669 (1,656–1,680) |

## Reused encoders on host buffers

The [15 development files](../bench/real-general-v1-dev-manifest.json) total
3,544,209,877 bytes. Each call starts and ends with host buffers, including
PCIe transfers and synchronization, excluding initialization and the first warm-up
call across three rotated runs ([raw trials](../bench/public/v010-warm-host.json)):

| Encoder | Archive bytes | Stored | Encode GB/s | SDK restore GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 2,154,096,755 | 60.78% | 4.44 (4.30–4.49) | 9.41 (9.22–9.51) |
| Fulgur Fast | 2,272,152,460 | 64.11% | 5.93 (5.72–6.00) | 9.11 (8.59–9.37) |
| Fulgur LZ | 2,919,292,125 | 82.37% | 6.35 (6.19–6.43) | 7.70 (7.47–7.79) |
| nvCOMP Zstd 256 KiB | 2,463,636,091 | 69.51% | 1.57 (1.53–1.61) | 5.43 (5.23–5.52) |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1.76 (1.73–1.79) | 5.86 (5.77–5.94) |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2.29 (2.23–2.34) | 6.04 (5.74–6.15) |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2.57 (2.55–2.62) | 6.19 (5.89–6.28) |

High and Fast stored fewer bytes and ran faster **in both directions** than
all four tested `nvCOMP 6.1` configurations. Across the High host
observations, Fulgur tracked **496 MiB peak explicit device allocations** with
**141 ms** median initialization (`141.1 ms` across 45 `fulgur-high` trials). The SDK used CPU fallback for
`luxembourg-261210.osm.pbf` on all three Fulgur presets.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-host-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-host-light.svg">
  <img alt="Host-buffer results including transfers and SDK CPU fallback" src="../assets/performance-host-light.svg" width="100%">
</picture>

## Data already on the GPU

The [device harness](../bench/gpu_resident_compare.py) takes seven samples of
up to 128 MiB each from the development set (733,691,750 bytes total). Both
timers start with ready device buffers and end at synchronized completion in
VRAM, excluding PCIe transfers ([raw trials](../bench/public/v010-resident.json)):

| Encoder | Archive bytes | Stored | Encode GB/s | GPU decode GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 387,761,372 | 52.85% | 4.99 | 19.50 |
| Fulgur Fast | 415,134,438 | 56.58% | 7.33 | 18.49 |
| Fulgur LZ | 576,303,960 | 78.55% | 11.96 | 36.96 |
| nvCOMP Zstd 256 KiB | 451,395,269 | 61.52% | 2.43 | 13.54 |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 3.77 | 28.24 |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 4.66 | 36.89 |

**Fulgur LZ** encodes **2.57× faster** than `nvCOMP LZ4` (**11.96** vs
4.66 GB/s) and decodes at **36.96 GB/s** (matching `nvCOMP LZ4`'s 36.89 GB/s
via 64-way parallel speculative v7 scanning), surpassing `nvCOMP GDeflate 1`
(28.24 GB/s) and retaining per-tile Adler-32 integrity and portable CPU
decoding (with `nvCOMP LZ4` storing 1.1 pp less). **Fulgur Fast** cuts archive
size by **20.8 pp** vs `nvCOMP LZ4` (**56.58%** vs 77.43%) while still encoding
**1.57× faster** (**7.33 GB/s**). **Fulgur High** reaches **19.50 GB/s** GPU
decode (**1.44×** `nvCOMP Zstd-256k`) at **52.85%** stored and **4.99 GB/s**
encode (**2.05×** Zstd-256k).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-device-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-device-light.svg">
  <img alt="Device-to-device encode and GPU decode rates with warm iteration ranges" src="../assets/performance-device-light.svg" width="100%">
</picture>

## Batched device buffers

`fg_cuda_compress_batch` and `fg_cuda_decompress_batch` process independent
device pointer arrays in a single launch with **zero temporary workspace VRAM**
and **zero host synchronization** on non-NULL streams for `FG_LZ`. Benchmarked
via `fg_cuda_batch_bench` across 6 real-world files (up to 64 MiB each,
394.7 MB / 376.4 MiB total, 5 repeats, byte-verified; [raw trials](../bench/public/v010-cuda-batch.json)):

| Chunk size | Codec | Stored | Encode GB/s | Decode GB/s | Temp VRAM |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 KiB | **Fulgur LZ Batch** | 79.72% | **18.93** | 42.95 | **0 B** |
| 16 KiB | `nvCOMP 6.1 LZ4` | 79.40% | 7.55 | 61.10 | caller-allocated |
| 16 KiB | `nvCOMP 6.1 Snappy` | 75.53% | 9.78 | **118.53** | caller-allocated |
| 16 KiB | `nvCOMP 6.1 Zstd` | 65.41% | 3.13 | 27.05 | caller-allocated |
| 64 KiB | **Fulgur LZ Batch** | 79.62% | **17.76** | 49.84 | **0 B** |
| 64 KiB | `nvCOMP 6.1 LZ4` | 78.33% | 6.42 | 37.17 | caller-allocated |
| 64 KiB | `nvCOMP 6.1 Snappy` | 74.91% | 7.29 | **109.34** | caller-allocated |
| 64 KiB | `nvCOMP 6.1 Zstd` | 64.44% | 2.78 | 17.92 | caller-allocated |
| 256 KiB | **Fulgur LZ Batch** | 79.60% | **13.97** | 27.03 | **0 B** |
| 256 KiB | `nvCOMP 6.1 LZ4` | 77.83% | 2.65 | 11.17 | caller-allocated |
| 256 KiB | `nvCOMP 6.1 Snappy` | 74.75% | 3.40 | **48.31** | caller-allocated |
| 256 KiB | `nvCOMP 6.1 Zstd` | 63.58% | 2.38 | 10.42 | caller-allocated |

Every compressed chunk produced by `fg_cuda_compress_batch` is a standalone,
Adler-32 verified `.fg` frame decodable on any CPU. At 64 KiB, **Fulgur LZ
Batch** encodes **2.77× faster** than `nvCOMP LZ4` (**17.76** vs 6.42 GB/s)
and decodes **1.34× faster** (**49.84** vs 37.17 GB/s); at 256 KiB, it encodes
**5.27× faster** (**13.97** vs 2.65 GB/s) and decodes **2.42× faster**
(**27.03** vs 11.17 GB/s). Trade-off: `nvCOMP Snappy` decodes faster across
all three chunk sizes without checksum verification, and `nvCOMP LZ4` stores
0.3–1.8 pp less across chunks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-batch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-batch-light.svg">
  <img alt="Batched CUDA Device API vs nvCOMP 6.1" src="../assets/performance-batch-light.svg" width="100%">
</picture>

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
