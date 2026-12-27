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
  threads), RTX 4070 Ti SUPER, CUDA 13.5. CLI measurements used native `0.1.0`
  CUDA and CPU-shared release builds. [Raw JSON](../bench/public/) records the
  exact executable SHA-256 hashes, including the separate SDK benchmark
  binaries.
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
tmpfs. Each direction starts a fresh process (`--no-daemon`). The harness
checks MD5 and runs `cmp` after each pair. If both first times are under five
seconds it runs three pairs and reports separate medians; otherwise one run.

| Encoder | Archive bytes | Encode s | CPU restore s |
| --- | ---: | ---: | ---: |
| High · cold auto | 274,018,358 | 0.528 (0.483–0.546) | 0.438 (0.433–0.447) |
| High · forced CUDA | 272,066,300 | 0.505 (0.474–0.566) | 0.444 (0.441–0.448) |
| High · CPU | 309,150,001 | 1.269 (1.268–1.359) | 0.439 (0.437–0.440) |
| zstd -3 -T0 | 312,109,709 | 0.607 (0.594–0.620) | 0.740 (0.738–0.746) |
| lz4 -1 | 506,335,921 | 0.489 (0.487–0.491) | 0.451 (0.447–0.453) |

Cold `auto` High beat `zstd -3 -T0` in both directions (**0.528 s** vs 0.607 s
encode; **0.438 s** vs 0.740 s CPU restore, **1.69×** faster) while cutting
**38.1 MB**, and matched `lz4 -1` CPU restore (**0.438 s** vs 0.451 s) at
nearly half the archive size (**274.0 MB** against LZ4's **506.3 MB**). With a
warm GPU session (`v010-daemonless.json`), High encoded `enwik9` in **0.284 s
(3,521 MB/s)** at 272.1 MB.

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
| Extreme · CUDA | 164,034,776 | 6.950 | 5.464 |
| Extreme · CPU | 186,281,303 | 100.270 | 9.511 |
| xz -6 -T0 | 233,403,104 | 29.181 | 0.750 |
| zstd -19 -T0 | 235,328,939 | 44.091 | 0.739 |
| bzip2 -9 | 253,977,891 | 45.040 | 22.398 |
| gzip -6 | 323,742,882 | 25.325 | 2.601 |

CUDA Extreme cut `enwik9` to **164.0 MB** against **233.4 MB** for `xz -6`
(with parallelized `restore_words` + 32-thread `bwt_forward_links`). `xz -6`
and `zstd -19` still restore much faster on CPU (0.74–0.75 s).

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
| Fulgur Fast (warm session) | 2,706,833,966 | 58.89% | 2,941 (2,913–2,939) | 1,626 (1,610–1,692) |
| Fulgur High (warm session) | 2,615,621,559 | 56.90% | 2,745 (2,635–2,739) | 1,615 (1,597–1,687) |
| Fulgur High (warm CUDA) | 2,615,621,559 | 56.90% | 2,692 (2,567–2,683) | 1,630 (1,596–1,674) |
| Fulgur LZ (warm session) | 3,512,575,077 | 76.42% | 2,538 (2,421–2,549) | 1,702 (1,668–1,736) |
| Fulgur Fast (cold auto) | 2,888,796,618 | 62.85% | 1,333 (1,128–1,345) | 1,678 (1,651–1,703) |
| Fulgur High (cold auto) | 2,652,514,551 | 57.71% | 955 (896–957) | 1,742 (1,723–1,745) |
| Fulgur High (cold CUDA) | 2,615,621,559 | 56.90% | 594 (478–554) | 1,613 (1,603–1,619) |
| Fulgur High (CPU) | 2,752,475,369 | 59.88% | 762 (750–780) | 1,847 (1,820–1,859) |
| zstd -6 -T0 | 2,742,775,522 | 59.67% | 847 (835–855) | 1,615 (1,570–1,618) |
| zstd -3 -T0 | 2,811,922,005 | 61.17% | 1,143 (1,138–1,147) | 1,554 (1,538–1,561) |
| lz4 -1 -T0 | 3,315,109,706 | 72.12% | 1,650 (1,643–1,666) | 2,063 (2,026–2,085) |

Warm High `auto` encoded at **2.40×** `zstd -3 -T0` and **1.66×** `lz4 -1 -T0`
while saving **196.3 MB** vs `zstd -3` with smaller byte totals in **14/14
categories**. Warm Fast reached **2,941 MB/s** at **58.89%** — faster and
**105 MB smaller** than `zstd -3 -T0` (and faster + 806 MB smaller than warm
`lz` because writing half the archive bytes dominates CLI I/O). Cold `auto`
High lost to `zstd -3` and `lz4 -1` on single-file cold encode speed
(dominated by cold CUDA initialization on medium files), and LZ4 restored
faster on CPU.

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
| Fulgur Fast (warm session) | 3,896,472,354 | 37.58% | 4,032 (3,958–4,109) | 2,266 (2,256–2,276) |
| Fulgur High (warm session) | 3,777,022,031 | 36.43% | 3,192 (3,170–3,215) | 2,266 (2,257–2,275) |
| Fulgur High (warm CUDA) | 3,777,022,031 | 36.43% | 3,258 (3,230–3,286) | 2,251 (2,245–2,257) |
| Fulgur LZ (warm session) | 5,841,966,996 | 56.34% | 3,206 (3,170–3,242) | 2,186 (2,183–2,188) |
| Fulgur Fast (cold auto) | 4,013,904,138 | 38.71% | 1,710 (1,666–1,757) | 2,291 (2,272–2,312) |
| Fulgur High (cold auto) | 3,813,896,346 | 36.78% | 1,652 (1,546–1,775) | 2,326 (2,315–2,337) |
| Fulgur High (cold CUDA) | 3,777,022,031 | 36.43% | 1,417 (1,381–1,455) | 2,291 (2,284–2,299) |
| Fulgur High (CPU) | 4,054,676,703 | 39.10% | 1,000 (993–1,006) | 2,482 (2,480–2,483) |
| zstd -6 -T0 | 4,078,785,422 | 39.34% | 1,240 (1,234–1,246) | 1,767 (1,763–1,771) |
| zstd -3 -T0 | 4,220,734,624 | 40.71% | 1,475 (1,378–1,586) | 1,696 (1,692–1,700) |
| lz4 -1 -T0 | 5,467,165,463 | 52.73% | 2,009 (1,996–2,022) | 2,422 (2,415–2,429) |

In two rounds, warm `auto` Fast reached **4,032 MB/s** (**2.01×** `lz4 -1 -T0`
at **1.57 GB smaller**, and **2.73×** `zstd -3 -T0` at **324 MB smaller**),
while warm `auto` High saved **443.7 MB** against `zstd -3 -T0` at **2.16×**
its encode throughput. Even cold `auto` High (**1,652 MB/s**) outperformed
`zstd -3 -T0` (`1,475 MB/s`) while saving **406.8 MB**. The
[Extreme subset](../bench/public/v010-workloads-2026-extreme.json) records 10
SHA-256-verified production files, including `ghcn-2020.csv` (**5.07%**,
67.6 MB) and `openalex-sources-2026-02-09.jsonl` (**2.30%**, 212.6 KB); on
dense FP32/BF16 ML weights (`bert-base-uncased.safetensors`,
`smollm2-135m-bf16.safetensors`), CUDA High stores less than CUDA Extreme.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/performance-bwt-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/performance-bwt-light.svg">
  <img alt="Archival BWT and LZMA2 comparison across 5.46 GB" src="../assets/performance-bwt-light.svg" width="100%">
</picture>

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
| Fulgur High | 2,154,145,444 | 60.78% | 4.57 (4.55–4.60) | 9.76 (9.70–9.77) |
| Fulgur Fast | 2,271,643,016 | 64.09% | 6.31 (6.26–6.33) | 9.64 (9.63–9.65) |
| Fulgur LZ | 2,919,292,125 | 82.37% | 6.71 (6.65–6.73) | 8.11 (8.12–8.14) |
| nvCOMP Zstd 256 KiB | 2,463,636,091 | 69.51% | 1.77 (1.77–1.77) | 5.83 (5.82–5.84) |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1.95 (1.95–1.95) | 6.13 (6.12–6.15) |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2.56 (2.55–2.56) | 6.40 (6.37–6.41) |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2.84 (2.84–2.84) | 6.47 (6.46–6.49) |

High and Fast stored fewer bytes and ran faster **in both directions** than
all four tested `nvCOMP 6.1` configurations. Across the High host
observations, Fulgur tracked **496 MiB peak explicit device allocations** with
**131 ms** median initialization. The SDK used CPU fallback for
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
| Fulgur High | 387,755,579 | 52.85% | 5.17 | 20.16 |
| Fulgur Fast | 415,009,068 | 56.56% | 8.27 | 19.56 |
| Fulgur LZ | 576,303,960 | 78.55% | 12.14 | 37.03 |
| nvCOMP Zstd 256 KiB | 451,395,269 | 61.52% | 2.67 | 14.69 |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 4.18 | 30.81 |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 5.14 | 39.70 |

**Fulgur LZ** encodes **2.36× faster** than `nvCOMP LZ4` (**12.14** vs
5.14 GB/s) and decodes at **37.03 GB/s** (**+65%** vs RC.4 via 64-way parallel
speculative v7 scanning), surpassing `nvCOMP GDeflate 1` (30.81 GB/s) and
retaining per-tile Adler-32 integrity and portable CPU decoding (with
`nvCOMP LZ4` storing 1.1 pp less and decoding at 39.70 GB/s). **Fulgur Fast**
cuts archive size by **20.9 pp** vs `nvCOMP LZ4` (**56.56%** vs 77.43%) while
still encoding **1.61× faster** (**8.27 GB/s**). **Fulgur High** reaches
**20.16 GB/s** GPU decode (**1.37×** `nvCOMP Zstd-256k`) at **52.85%** stored
and **5.17 GB/s** encode (**1.94×** Zstd-256k).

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
