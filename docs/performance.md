# Performance

For a single file, start with [cold `enwik9`](#enwik9). For repeated commands,
compare [cold and warm CLI runs](#one-process-per-file). For an application,
choose the boundary where your data lives, [host memory](#reused-encoders-on-host-buffers)
or [VRAM](#data-already-on-the-gpu).

![Host SDK, device buffers and single-file CLI results with separate speed scales](../assets/performance-overview.svg)

## Reading the results

- **Machine and binaries.** Linux x86-64, Ryzen 9 5900XT, RTX 4070 Ti SUPER,
  CUDA 13.5. The CLI measurements used native 0.1.0-rc.4 CUDA and CPU-shared
  release builds (SHA-256 prefixes `518d6ee5` and `b9bab1c5`). The portable
  Jammy static binary was not timed. [Raw JSON](../bench/public/) identifies
  the executables, including the separate SDK benchmark binaries.
- **Integrity.** Each timed comparison required a complete byte comparison outside
  the timers. CLI times include startup, file I/O and process exit. Outputs
  went to tmpfs without a durability flush. Each codec restored its own output.
  All Fulgur CLI restores used the CPU-only build.
- **Units.** Rates use original bytes and decimal MB or GB. Stored is the
  complete archive size divided by input size. For CLI sizes we use the
  **largest total in any one complete round per configuration** and carry
  that round's files through every subtotal. Adaptive handoff can change
  archive bytes. This policy keeps an actual set of outputs together.
- **Timing.** For multi-file CLI runs, divide total input by the sum of
  per-file median times, separately for each direction. Parentheses show
  min–max throughput across complete rounds. The central estimate can fall
  outside that interval because different files reach their medians in
  different rounds. SDK aggregation is described below.
- **Comparisons.** A speed difference under 2% or overlapping trial ranges
  means parity. We compare unrounded values and require repeated runs for
  speed claims. A size difference within 0.5% of the reference counts as
  parity even when exact byte counts differ.

## Large Text Compression Benchmark

### enwik9

The [Wikipedia harness](../bench/wikipedia.py) stages 1,000,000,000 bytes on
tmpfs. Each direction starts a fresh process. Fulgur disables session reuse
(`--no-daemon` in the recorded command). The harness checks MD5 and runs
`cmp` after each pair. If both first times are under five seconds it runs
three pairs and reports separate medians. Otherwise it stops after one.

| Encoder | Archive bytes | Encode s | CPU restore s |
| --- | ---: | ---: | ---: |
| High · cold auto | 273,641,579 | 0.509 (0.499–0.518) | 0.463 (0.461–0.467) |
| High · forced CUDA | 272,066,300 | 0.512 (0.494–0.535) | 0.453 (0.445–0.454) |
| High · CPU | 309,150,001 | 1.285 (1.245–1.287) | 0.462 (0.450–0.478) |
| zstd -3 -T0 | 312,109,709 | 0.557 (0.547–0.558) | 0.748 (0.748–0.757) |
| lz4 -1 | 506,335,921 | 0.509 (0.505–0.513) | 0.450 (0.445–0.451) |

Cold `auto` High and LZ4 tied on encode time. High stored **273.6 MB** against
LZ4's **506.3 MB**. High restored at **1.62×** Zstandard level 3's rate.
LZ4 restored slightly faster than cold `auto` High. Forcing CUDA produced
a 272.1 MB archive whose CPU restore time was at parity with LZ4.

![Cold process timings and full trial ranges for High and the repeated peers](../assets/performance-daemonless.svg)

### Single observations

| Encoder | Archive bytes | Encode s | CPU restore s |
| --- | ---: | ---: | ---: |
| Extreme · CUDA | 164,034,776 | 5.998 | 6.331 |
| Extreme · CPU | 186,281,303 | 76.292 | 10.197 |
| xz -6 -T0 | 233,403,104 | 30.351 | 0.701 |
| zstd -19 -T0 | 235,328,939 | 44.137 | 0.723 |
| bzip2 -9 | 253,977,891 | 46.440 | 22.090 |
| gzip -6 | 323,742,882 | 26.148 | 2.628 |

CUDA Extreme cut the archive to **164.0 MB** against **233.4 MB** for xz.
The CPU spent 6.331 s restoring Extreme and 0.701 s restoring xz. These
single observations establish no throughput multiplier.

[Text trials, command templates and hashes](../bench/public/rc4-ltcb.json)

## One process per file

The frozen [holdout](../bench/real-general-v2-holdout-manifest.json) has
33 files in 14 categories, totaling 4,596,643,260 bytes. The
[production suite](../bench/real-workloads-2026-manifest.json) has 18 files
totaling 10,369,035,949 bytes and includes `enwik9`. Treat these as separate
comparisons. The [CLI harness](../bench/run.py) reads prechecked source files
and writes named archives and restores to tmpfs. It rotates configuration
order and compares every restored byte before recording a trial.

**Cold** means isolated commands. **Warm** means a fresh CLI connects to
an existing per-user GPU session. The `-resident.json` suffix here refers
to that session. Input still comes from files. The frozen reports record
identical `auto` flags for both runs, without an independent log of worker
state or per-file routing. Warm comparisons use Zstandard and LZ4 from the
matching cold suite. Neither peer uses the Fulgur session.

### Frozen holdout · three rounds

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High (warm session) | 2,615,621,559 | 56.90% | 2,673 (2,636–2,666) | 1,860 (1,820–1,864) |
| Fulgur High (warm CUDA) | 2,615,621,559 | 56.90% | 2,678 (2,675–2,687) | 1,838 (1,827–1,854) |
| Fulgur High (cold auto) | 2,650,203,929 | 57.66% | 1,016 (990–1,058) | 1,872 (1,856–1,898) |
| Fulgur High (cold CUDA) | 2,615,621,559 | 56.90% | 567 (550–576) | 1,773 (1,711–1,797) |
| Fulgur High (CPU) | 2,752,475,369 | 59.88% | 831 (805–818) | 1,881 (1,811–1,903) |
| zstd -6 -T0 | 2,742,775,522 | 59.67% | 897 (863–917) | 1,603 (1,581–1,631) |
| zstd -3 -T0 | 2,811,922,005 | 61.17% | 1,346 (1,322–1,380) | 1,536 (1,506–1,560) |
| lz4 -1 -T0 | 3,315,109,706 | 72.12% | 1,696 (1,651–1,698) | 2,103 (2,063–2,115) |

Warm High `auto` encoded at **1.99×** the rate of `zstd -3 -T0` and
**1.58×** that of `lz4 -1 -T0`. Its 2,673 MB/s is at parity with warm
`cuda` at 2,678 MB/s. Cold `auto` lost to both peers on encode speed.
LZ4 restored faster than High in either session state.

Cold `auto` High totals ranged from 2,647,361,162 to 2,650,203,929 bytes.
The larger total gives **57.66%** stored and saves **161.7 MB** against
Zstandard level 3. Warm High saved **196.3 MB**, with smaller byte totals
in **14/14 categories**. Documents and already-compressed files fall
within size parity. Cold High lost on plain text (+4.29%) and wrote 39,944
more bytes on documents (also parity).

![Cold and warm High archive sizes relative to Zstandard by holdout category](../assets/performance-holdout.svg)

[Cold holdout and peers](../bench/public/rc4-holdout-cli.json) ·
[Warm holdout](../bench/public/rc4-holdout-resident.json)

## 18 production files (2026)

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High (warm session) | 3,777,022,031 | 36.43% | 3,028 (3,011–3,046) | 2,104 (2,020–2,196) |
| Fulgur High (warm CUDA) | 3,777,022,031 | 36.43% | 3,021 (2,996–3,047) | 2,132 (2,099–2,166) |
| Fulgur High (cold auto) | 3,805,325,003 | 36.70% | 1,731 (1,696–1,767) | 2,361 (2,360–2,361) |
| Fulgur High (cold CUDA) | 3,777,022,031 | 36.43% | 1,523 (1,513–1,534) | 2,311 (2,308–2,314) |
| Fulgur High (CPU) | 4,054,676,703 | 39.10% | 1,030 (1,020–1,040) | 2,401 (2,368–2,436) |
| zstd -6 -T0 | 4,078,785,422 | 39.34% | 1,321 (1,321–1,322) | 1,717 (1,707–1,727) |
| zstd -3 -T0 | 4,220,734,624 | 40.71% | 1,758 (1,742–1,774) | 1,651 (1,642–1,659) |
| lz4 -1 -T0 | 5,467,165,463 | 52.73% | 1,969 (1,957–1,981) | 2,371 (2,367–2,376) |

In two rounds, warm `auto` High saved **443.7 MB** against `zstd -3 -T0`,
with **1.72×** its encode throughput and **1.54×** LZ4's. Warm forced CUDA
and `auto` were at parity. Cold `auto` matched Zstandard on encode speed
and saved **415.4 MB**. LZ4 restored faster than warm High.

Cold High lost to Zstandard on structured JSONL (+3.93%). The Parquet
file was slightly larger cold and slightly smaller warm, both within
parity. Precompressed media and scientific arrays also landed within
size parity as categories. The [Extreme subset](../bench/public/rc4-workloads-2026-extreme.json)
covers eight files with one SHA-256-checked observation each. Comparing
archive bytes only, CUDA High stored less than CUDA Extreme on SmolLM2
and BERT. Whisper Tiny was within size parity, with Extreme slightly smaller.

![All production files, cold and warm High relative to Zstandard level 3](../assets/performance-workloads-2026.svg)

[Cold production and peers](../bench/public/rc4-workloads-2026.json) ·
[Warm production](../bench/public/rc4-workloads-2026-resident.json)

<details>
<summary>Compare both CLI suites graphically</summary>

![CLI throughput, round ranges and archive shares for both corpora](../assets/performance-cli.svg)

</details>

### Archival BWT comparison

The [BWT harness](../bench/bwt_compare.py) compares Fulgur Extreme (CUDA) and
High (CUDA) against `bsc` 3.4.1 (OpenMP CPU and `-G` CUDA GPU), `bzip3` 1.5.5
(`-j 32` across default 16 MiB, 64 MiB, and 256 MiB blocks), `xz -6 -T0`, and
`zstd -19 -T0` across four real-world files totaling **5.46 GB** on tmpfs
(`enwik9`, `HDFS.log`, `linux-6.12.tar`, and `ghcn-2020.csv`). Every restored
file was SHA-256 verified on the CPU outside the timed intervals (all four runs
uncontaminated).

| Encoder | Total (5.46 GB in) | Stored | Encode MB/s | CPU restore MB/s | `enwik9` | `HDFS.log` | `linux-6.12.tar` | `ghcn-2020.csv` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA)** | **491.1 MB** | **9.00%** | 251 | 289 | **164.0 MB** | **62.8 MB** | 143.1 MB | 121.2 MB |
| `bzip3 -b 256 -j 32` | 520.9 MB | 9.55% | 70 | 88 | 175.2 MB | 82.3 MB | 142.2 MB | 121.1 MB |
| `bsc -b128 -e2 -G` (GPU) | 521.0 MB | 9.55% | **433** | 472 | 180.2 MB | 80.8 MB | **141.8 MB** | 118.2 MB |
| `bsc -b128 -e2` (CPU) | 521.0 MB | 9.55% | 98 | 476 | 180.2 MB | 80.8 MB | **141.8 MB** | 118.2 MB |
| `bzip3 -b 64 -j 32` | 533.1 MB | 9.77% | 113 | 234 | 185.7 MB | 86.5 MB | 142.8 MB | 118.2 MB |
| `bsc` default (CPU) | 548.7 MB | 10.05% | 119 | 598 | 195.7 MB | 87.6 MB | 145.9 MB | 119.5 MB |
| `bzip3` default (`-j 32`) | 555.6 MB | 10.18% | 129 | 306 | 198.6 MB | 90.3 MB | 146.0 MB | 120.7 MB |
| `xz -6 -T0` | 582.7 MB | 10.68% | 66 | 1,739 | 233.4 MB | 100.3 MB | 150.9 MB | **98.0 MB** |
| `zstd -19 -T0` | 593.1 MB | 10.87% | 28 | **1,942** | 235.3 MB | 98.3 MB | 152.5 MB | 107.0 MB |

Fulgur Extreme produced the smallest total across the 5.46 GB set and led both
`enwik9` (−11.2 MB vs `bzip3 -b 256`, −16.1 MB vs `bsc -b128 -e2 -G`) and
`HDFS.log` (−18.0 MB vs `bsc`, 3.98% stored at 496 / 538 MB/s). GPU
`bsc -b128 -e2 -G` was faster in both directions, `xz -6` and `zstd -19`
restored far faster on CPU, and LZMA2 (`xz -6`) beat all BWT compressors on
repeating-column CSV (`ghcn-2020.csv`).

![Archival BWT and LZMA2 comparison across 5.46 GB](../assets/performance-bwt.svg)

[BWT raw trials and per-file commands](../bench/public/rc4-bwt-compare.json)

### Realistic 6-command workflow and portable binary check

The refreshed [session workflow report](../bench/public/rc4-daemonless.json)
verifies every output from Fulgur, `zstd -3 -T0`, and `lz4 -1` via SHA-256
across three full repetitions of a six-command mixed sequence (528.7 MB total:
`go-8MB`, `go-217MB`, `go-40MB`, `whisper-151MB`, `cpython-110MB`, `go-2MB`):

| Mode | Total time (median & range) | Throughput | Stored |
| --- | ---: | ---: | ---: |
| Fulgur High (warm session, zero flags) | **169 ms** (169–169 ms) | **3,123 MB/s** | 28.23% |
| Fulgur High (cold → warm, zero flags) | **374 ms** (345–379 ms) | 1,414 MB/s | 28.79% |
| `lz4 -1` | 289 ms (286–291 ms) | 1,827 MB/s | 55.46% |
| `zstd -3 -T0` | 407 ms (405–408 ms) | 1,298 MB/s | 35.44% |
| Fulgur High (`--no-gpu-session`) | 582 ms (579–615 ms) | 909 MB/s | 29.64% |

![Realistic 6-command CLI workflow](../assets/performance-daemonless.svg)

A paired cross-check of the distributed portable Ubuntu 22.04 binaries against
the native GCC 16.2 benchmark binaries on `enwik9` (3 rounds, tmpfs, SHA-256
verified) confirmed bit-identical compressed output: portable CUDA High encoded
at **2,255 MB/s** (0.443 s) vs native 2,045 MB/s (0.489 s); portable static CPU
High encoded at **788 MB/s** vs native 807 MB/s and restored at **2,305 MB/s**
(0.434 s) vs native 2,663 MB/s (0.376 s).

## One command for many files

The [batch harness](../bench/batch_compare.py) compresses 15 named files
(3.54 GB) into separate archives in one process. A second process restores
them. Files are on tmpfs. Rates use separate median whole-batch times and
ranges over three rotated rounds. High uses automatic routing and stream
checksums. The [batch trials](../bench/public/rc4-batch.json) cover only
High and the two Zstandard settings below.

| Encoder | Archive bytes | Stored | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: | ---: |
| High · auto | 2,160,521,946 | 60.96% | 2,221 (2,132–2,412) | 1,925 (1,870–2,007) |
| zstd -3 -T0 | 2,384,218,897 | 67.27% | 1,502 (1,337–1,511) | 1,637 (1,571–1,651) |
| zstd -3 -T32 | 2,384,218,897 | 67.27% | 1,456 (1,445–1,481) | 1,596 (1,594–1,639) |

## Reused encoders on host buffers

The [15 development files](../bench/real-general-v1-dev-manifest.json) total
3,544,209,877 bytes. Each call starts and ends with host buffers. Timing
includes PCIe transfers and synchronization. Initialization and the first
call are excluded. The [host harness](../bench/gpu_compare.py) rotates
codecs over three runs. It sums per-file median times pooled across four
warm iterations per run. The range uses complete runs with each file's
four iterations reduced to a median. Archive bytes sum per-file warm medians.

| Encoder | Archive bytes | Stored | Encode GB/s | SDK restore GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 2,154,145,444 | 60.78% | 4.48 (4.38–4.57) | 9.58 (9.23–9.75) |
| Fulgur Balanced | 2,271,643,016 | 64.09% | 6.09 (5.94–6.18) | 9.42 (9.11–9.55) |
| Fulgur Fast | 2,919,292,125 | 82.37% | 6.60 (6.23–6.79) | 7.94 (7.38–8.14) |
| nvCOMP Zstd 256 KiB | 2,463,636,091 | 69.51% | 1.71 (1.66–1.76) | 5.83 (5.63–5.88) |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1.92 (1.85–1.95) | 6.10 (5.87–6.16) |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2.47 (2.39–2.53) | 6.22 (5.99–6.38) |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2.79 (2.72–2.83) | 6.46 (6.29–6.49) |

High and Balanced both stored fewer bytes and ran faster **in both directions**
than all four tested nvCOMP 6.1 configurations on this workload. Across the 45
High host observations, Fulgur tracked **496 MiB peak explicit device
allocations** (excluding CUDA runtime/driver context overhead) with **133 ms**
median initialization. The SDK used CPU fallback for
`luxembourg-261210.osm.pbf` on all three Fulgur presets. Fast stored more than
any of the nvCOMP configurations.

![Host-buffer results including transfers and SDK CPU fallback](../assets/performance-host.svg)

[Host trials and per-call decode backends](../bench/public/rc4-warm-host.json)

## Data already on the GPU

The [device harness](../bench/gpu_resident_compare.py) takes seven samples
of up to 128 MiB each from the development set, starting at byte zero
(733,691,750 bytes total). Both timers start with ready device buffers
and end at synchronized completion in VRAM. PCIe transfers are excluded.
Fulgur uses two queues. After one warm-up, sum per-sample medians for
archive bytes and times. Ranges use the four corresponding warm iteration
totals. The samples and timing boundary both differ from the host test.

| Encoder | Archive bytes | Stored | Encode GB/s | GPU decode GB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 387,755,579 | 52.85% | 5.00 (4.97–5.04) | 17.92 (17.60–18.22) |
| Fulgur Balanced | 415,009,068 | 56.56% | 8.07 (7.79–8.10) | 17.83 (17.78–17.87) |
| Fulgur Fast | 576,303,960 | 78.55% | 11.80 (11.63–11.96) | 21.89 (21.70–22.60) |
| nvCOMP Zstd 256 KiB | 451,395,269 | 61.52% | 2.62 (2.60–2.64) | 14.57 (14.42–14.78) |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 3.99 (3.97–4.00) | 30.26 (29.40–30.28) |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 4.94 (4.88–4.97) | 38.51 (36.34–39.06) |

High and nvCOMP LZ4 encoded at parity (**5.00 vs 4.94 GB/s**), storing
**52.85% vs 77.43%**. LZ4 and GDeflate 1 decoded faster than every tested
Fulgur preset. Fast again stored more bytes than any tested nvCOMP setting.

![Device-to-device encode and GPU decode rates with warm iteration ranges](../assets/performance-device.svg)

[Device trials and sample hashes](../bench/public/rc4-resident.json)

## Reproduce

Use the [build guide](build.md) to prepare separate CPU and CUDA builds.
Set `CPU` and `CUDA` to their executable paths. Downloaded executables give
a comparable replay with different hashes. Use a quiet Linux host, check
available tmpfs space and keep the conditions files alongside each report.

```sh
python3 bench/wikipedia.py enwik9 text.json --cpu "$CPU" --cuda "$CUDA" \
  --mode auto-high --mode cuda-high --mode cpu-high --mode zstd3 --mode lz4 \
  --mode cuda-extreme --mode cpu-extreme --mode xz --mode zstd19 --mode bzip2 --mode gzip
```

For the frozen holdout set `DATA` to the directory containing
`real-general-v2-holdout/`. Install the peer CLIs on `PATH`. Record session
status and environment separately for each pass.

```sh
FULGUR_GPU_SESSION=0 python3 bench/run.py cold.json --suite fulgur \
  --corpus real-general-v2-holdout --data-root "$DATA" --scratch-root /dev/shm \
  --fulgur "$CUDA" --fulgur-decoder "$CPU" --runs 3 \
  --fulgur-point auto-high --fulgur-point auto-balanced --fulgur-point auto-fast \
  --fulgur-point cpu-high --fulgur-point cuda-high \
  --cpu-configuration zstd1-auto --cpu-configuration zstd3-auto \
  --cpu-configuration zstd6-auto --cpu-configuration lz4-1-auto

"$CUDA" gpu warm && "$CUDA" gpu status &&
  FULGUR_GPU_SESSION=1 python3 bench/run.py warm.json --suite fulgur \
    --corpus real-general-v2-holdout --data-root "$DATA" --scratch-root /dev/shm \
    --fulgur "$CUDA" --fulgur-decoder "$CPU" --runs 3 \
    --fulgur-point auto-high --fulgur-point auto-balanced \
    --fulgur-point auto-fast --fulgur-point cuda-high
```

For the development suite set `DEV` to the parent of `real-general-v1-dev/`.
Build `fg_bench` and `fg_device_bench` with `FULGUR_CUDA=ON`,
`FULGUR_BENCHMARK=ON` and `FULGUR_NVCOMP_ROOT` pointing to nvCOMP 6.1.

```sh
python3 bench/batch_compare.py "$CUDA" batch.json --decoder "$CPU" --restore-file \
  --corpus real-general-v1-dev --data-root "$DEV" --scratch-root /dev/shm

python3 bench/gpu_compare.py ./build/fg_bench host.json \
  --corpus real-general-v1-dev --data-root "$DEV" \
  --codec fulgur-high --codec fulgur-balanced --codec fulgur-fast \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd \
  --codec nvcomp-zstd-256k --repeats 3 --sdk-decode

python3 bench/gpu_resident_compare.py ./build/fg_device_bench ./build/fg_bench \
  "$DEV/real-general-v1-dev" device.json --scratch-root /dev/shm \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd-256k
```
