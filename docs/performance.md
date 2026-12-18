# Performance

## Single-file command line (33 unseen holdout files · 4.60 GB)

Default `fulgur` (`high` preset with `auto` backend routing and whole-stream
XXH3-128 checksums) runs at **1,161 MB/s** encode and **1,613 MB/s** restore at
**58.65%** stored across 33 unseen real files (4.60 GB). It beats 32-thread
`zstd -6 -T0` on both speed (+25%) and size (**46.7 MB smaller**), saves
**115.8 MB (−4.1%)** against `zstd -3 -T0` while restoring faster, and beats
CPU-only High on both speed (+20%) and size (−3.4%). On files 256 MiB and
larger (6 files, 3.10 GB), `auto` routes to CUDA High at **1,317 MB/s** and
**68.23%** stored vs `cpu-high` at 984 MB/s / 71.33% and `zstd -6 -T0` at
1,088 MB/s / 70.63%.

Zstandard 1 and LZ4 remain faster for cold single-file throughput, and LZ4 leads
restore speed. On repetitive logs (+14.8% vs `zstd -3`), plain text (+5.2%) and
WAV audio (+2.2%), Zstandard stores smaller archives; Fulgur leads on SQLite
databases (−15.2%), numerical/SDR data (−12.2%), binary assets (−10.6%),
structured CSV (−4.9%), small files (−2.8%) and game assets (−2.6%).

![Single-file command-line performance across 33 unseen holdout files (4.60 GB). Default Fulgur High beats Zstandard 6 on both speed and size.](../assets/performance-beta3.svg)

Rates below are in MB/s. The first three columns use byte totals.
The last three give each category equal weight, with equal votes for
files within each category. Those columns use arithmetic means of
stored fractions and geometric means of rates at both steps.

| Encoder | Stored | Encode | Restore | Equal categories stored | Encode | Restore |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur High (default `auto`)** | **58.65%** | **1,161** | **1,613** | **51.36%** | **551** | **837** |
| Fulgur Balanced (`auto`) | 61.94% | 1,255 | 1,587 | 58.51% | 619 | 759 |
| Fulgur Fast (`auto`) | 73.44% | 1,493 | 1,548 | 66.12% | 732 | 833 |
| Fulgur CPU High | 60.75% | 966 | 1,615 | 51.93% | 536 | 840 |
| Fulgur CUDA High (forced) | 57.51% | 587 | 1,534 | 47.54% | 113 | 704 |
| Zstandard 6 (`-T0`) | 59.67% | 929 | 1,646 | 50.36% | 388 | 1,034 |
| Zstandard 3 (`-T0`) | 61.17% | 1,330 | 1,583 | 51.89% | 626 | 1,011 |
| Zstandard 1 (`-T0`) | 64.63% | 1,652 | 1,796 | 53.91% | 892 | 1,104 |
| LZ4 1 (`-T0`) | 72.12% | 1,715 | 2,193 | 65.58% | 1,032 | 1,154 |

Each encode and restore starts a fresh process on an AMD Ryzen 9 5900XT (32
threads) with an NVIDIA RTX 4070 Ti SUPER (CUDA 13.5). Both Fulgur and
Zstandard 1.6.0 write whole-stream checksums; Zstandard and LZ4 1.11.1 use
`-T0`. Inputs were prehashed, archives and restored files written to `/dev/shm`
tmpfs, and restored bytes verified outside timing. Rates use per-file medians
from three rounds.

[All 891 trials](../bench/public/release-holdout-cli.json)

## Throughput by execution boundary

How often do you start the encoder? On the same 15 files (3.54 GB), Fulgur High
runs at **2,517 MB/s** encode / **2,005 MB/s** restore in a single CLI batch
and **4,685 MB/s** encode / **9,634 MB/s** GPU restore with reused host-buffer
SDK contexts (including host–GPU transfers). Choose the boundary closest to
your workload.

[Category breakdown](#archive-size-by-category) · [One batch](#one-command-for-many-files) · [Warm host buffers](#reused-encoders-on-host-buffers) ·
[Device buffers](#data-already-on-the-gpu) · [SDK streams](#bounded-streaming-through-the-cuda-sdk) ·
[CPU buffers](#reused-cpu-buffers) · [Verified GPUs](#verified-gpu-architectures) · [Reproduce](#reproduce-the-comparisons)

## Archive size by category

Across all 14 categories of the frozen Holdout-33 suite (4.60 GB), default
Fulgur High (`auto`) saved **4.1%** (115.8 MB) relative to Zstandard 3 (`-T0`).
Structured binary, database, and numerical files show the largest gains;
long-range repetitive logs and plain text favor Zstandard.

![Relative archive sizes for all 14 Holdout-33 categories. Fulgur saves most on SQLite, numerical/SDR and binary assets; Zstandard stores smaller logs and plain text.](../assets/performance-cli.svg)

## Reused encoders on host buffers

On 15 real development files (3.54 GB), warm Fulgur High and Balanced contexts
beat nvCOMP 6.1 LZ4, GDeflate 1, and Zstandard across encode speed, GPU restore
speed, and archive size simultaneously (all including host–GPU transfers and
checksum verification). Fulgur Fast encodes fastest (**6.86 GB/s**) and
restores faster (**8.04 GB/s**) than nvCOMP LZ4, at a 1.66-point larger archive
fraction (82.62% vs 80.96%).

![Encoding throughput, GPU restore throughput and archive fraction for reused encoders on host buffers vs nvCOMP 6.1.](../assets/performance-host.svg)

| Encoder | Archive bytes | Stored | Encode MB/s | GPU restore MB/s | Peak host GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Fulgur High** | **2,186,070,119** | **61.68%** | **4,685** | **9,634** | **3.58** |
| **Fulgur Balanced** | **2,271,643,016** | **64.09%** | **6,195** | **9,507** | **3.58** |
| **Fulgur Fast** | 2,928,181,056 | 82.62% | **6,855** | **8,036** | **3.58** |
| nvCOMP Zstd-256k | 2,463,636,091 | 69.51% | 1,727 | 5,793 | 3.54 |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1,909 | 6,137 | 3.54 |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2,501 | 6,390 | 4.63 |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2,791 | 6,429 | 3.54 |

The whole-buffer harness starts with the complete input in host memory and
counts transfers and synchronization across 3 rotated repeats. Both Fulgur
(`fg_cuda_decompress_host`) and nvCOMP restore on the GPU; every restored byte
is verified.

[Warm host SDK trials and category results](../bench/public/release-warm-host.json)

## Data already on the GPU

The device benchmark starts with input on the GPU and times complete VRAM-to-VRAM
compression and GPU decompression across seven real samples (734 MB total, up to
128 MiB per file). Every preset is verified byte-for-byte.

![Input fraction stored and throughput for Fulgur and three nvCOMP settings on device buffers.](../assets/performance-device.svg)

| Encoder | Input stored | Encode GB/s | GPU restore GB/s |
| --- | ---: | ---: | ---: |
| **Fulgur High** | **53.90%** | **5.21** | **18.73** |
| **Fulgur Balanced** | **56.56%** | **7.92** | **17.74** |
| **Fulgur Fast** | 78.89% | **12.89** | **22.31** |
| nvCOMP Zstandard, 256 KiB chunks | 61.52% | 2.61 | 14.55 |
| nvCOMP GDeflate 1 | 69.16% | 4.05 | 30.27 |
| nvCOMP LZ4 | 77.43% | 4.99 | 39.70 |

Fulgur High beats nvCOMP Zstandard-256k across encode (**2.00×**), GPU restore
(**1.29×**), and archive size (**−12.4%**), and outpaces nvCOMP LZ4 encode
(**5.21 vs 4.99 GB/s**) while storing **30.4% fewer bytes**. Fulgur Balanced
encodes **1.59×** faster than nvCOMP LZ4 while storing **27.0% fewer bytes**.
Fulgur Fast encodes at **12.89 GB/s** (**2.58×** nvCOMP LZ4) and restores at
**22.31 GB/s**; nvCOMP LZ4 and GDeflate lead raw VRAM restore bandwidth.

[Device trials, sample hashes and per-file results](../bench/public/release-resident.json)

## Workload slices

The large-stream slice includes the SQLite database, the Alpine ISO and
the MAWI capture. High wrote 4.5% fewer bytes than Zstandard 3 and
encoded at 1,443 MB/s versus 1,528 MB/s. The mixed-entropy slice finished
within 0.2% of Zstandard's size with lower throughput. On the two
incompressible inputs, Zstandard encoded almost 5.4 times as fast as
High for a 0.2% size difference.

Process startup dominates small-file compression. Across 32
real files under 64 KiB, Fast encoded at 2.4 MB/s versus 3.9 MB/s for
Zstandard and 6.3 MB/s for LZ4. Fast's median first output took 2.59 ms,
versus 1.70 ms and 1.01 ms. The 18 fixed 4 KiB or 64 KiB blocks from
development files showed the same order. Those commands include process
startup and output verification, so they measure application-visible
latency.

[Small-file trials](../bench/public/beta1-small-file.json) ·
[Small-block trials](../bench/public/beta1-small-block.json)

## Bounded streaming through the CUDA SDK

The installed CUDA SDK led the tested nvCOMP settings in warm throughput,
time to first payload and archive size on both named streams. On the
MAWI capture it compressed at **3,727 MB/s** and wrote a **264.6 MiB**
archive. The fastest nvCOMP setting ran at 1,771 MB/s and wrote 424.9 MiB.
These measurements include file reads, host and device transfers, and
writes to a RAM-backed scratch file.

| Input | Encoder | Archive MiB | Warm encode MB/s | Warm first payload ms | Peak host MiB | Sampled GPU increase MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Alpine ISO | Fulgur High | 1,100.8 | 2,499 | 4.8 | 220 | 276 |
| Alpine ISO | nvCOMP LZ4 | 1,113.0 | 2,328 | 7.7 | 323 | 70 |
| Alpine ISO | nvCOMP GDeflate 1 | 1,112.1 | 1,990 | 9.4 | 338 | 182 |
| Alpine ISO | nvCOMP Zstandard | 1,105.6 | 1,105 | 25.2 | 320 | 710 |
| MAWI PCAP | Fulgur High | 264.6 | 3,727 | 5.3 | 220 | 276 |
| MAWI PCAP | nvCOMP LZ4 | 424.9 | 1,771 | 7.4 | 324 | 70 |
| MAWI PCAP | nvCOMP GDeflate 1 | 385.4 | 1,629 | 8.0 | 338 | 182 |
| MAWI PCAP | nvCOMP Zstandard | 292.7 | 713 | 22.7 | 322 | 710 |

The harness checks every restored byte. Fulgur uses a whole-stream
checksum and nvCOMP uses checksummed frames. Warm results time the
second call on each encoder. The Fulgur rows use the median from its
three paired runs. Encoder construction took 126–148 ms for Fulgur and
137–144 ms for nvCOMP at the reported medians. The first call then
reached its first payload in 18–20 ms for Fulgur and 24–43 ms for nvCOMP.
The separate memory diagnostic records process peak RSS and samples
device memory relative to a baseline after encoder construction.
The restore timings in the trials include a fresh decoder process and
bounded pipe verification.

[Streaming trials with LZ4](../bench/public/beta1-sdk-lz4.json) ·
[GDeflate](../bench/public/beta1-sdk-gdeflate.json) ·
[Zstandard](../bench/public/beta1-sdk-zstd.json)

## Reused CPU buffers

CPU High encoded all four files faster than single-threaded Zstandard 3.
With 32 Zstandard workers, Zstandard was faster on all four. The
portable Fulgur buffer decoder restored three of the four files faster
than the single-threaded Zstandard decoder. The Freedoom case favored
Zstandard.

| Input | Encode MB/s, Fulgur / Zstandard 0 / 32 workers | Restore MB/s, Fulgur / Zstandard 0 / 32 workers |
| --- | ---: | ---: |
| SQLite | 457 / 220 / 2,598 | 1,536 / 1,209 / 1,224 |
| Alpine ISO | 1,957 / 831 / 3,815 | 10,483 / 7,976 / 7,561 |
| Freedoom | 544 / 274 / 805 | 824 / 1,258 / 1,278 |
| MAWI PCAP | 698 / 342 / 3,334 | 2,154 / 1,325 / 1,306 |

Zstandard 0 workers uses its single-threaded encoder. Fulgur can restore
independent ranges in parallel through its buffer API. File and callback
stream restoration uses a different path with bounded buffering. The
buffer decoder totals do not predict CLI restoration speeds. CPU High
wrote smaller archives on SQLite and Freedoom. Zstandard stored less on
the Alpine ISO and MAWI capture.

[CPU buffer trials](../bench/public/beta1-cpu-sdk.csv)

## One command for many files

For 15 separate named archives in one process (3.54 GB on `/dev/shm`), Fulgur
High compressed at **2,517 MB/s** (1.41 s) and restored at **2,005 MB/s**
(1.77 s) with **61.68%** stored (2,186.1 MB), beating 32-thread `zstd -3 -T0`
on encode (**1,560 MB/s**, 2.27 s), restore (**1,709 MB/s**, 2.07 s) and size
(**67.27%**, 2,384.2 MB — 198 MB saved). Both commands read and write named
files with whole-stream checksums on the same RAM-backed volume.

[Named batch trials](../bench/public/release-batch.json)

### Small many-file directories & SDK batches

When compressing directories of many small files (`fulgur -r`), the CLI groups
regular files up to 2 MiB into parallel I/O and `fg_compress_batch` chunks.
Tested on `/dev/shm` slices of `censusdp1tract.sqlite` (single CLI process,
`--output-dir-flat`, checked outputs):

| Workload | Default `fulgur -r` (`auto-high`) | `zstd -3 -T0 -r` | Speedup |
| --- | ---: | ---: | ---: |
| 100 × 512 KiB (52.4 MB) | **416 MB/s** (126 ms) | 186 MB/s (282 ms) | **2.24×** |
| 500 × 128 KiB (65.5 MB) | **416 MB/s** (158 ms) | 237 MB/s (276 ms) | **1.75×** |
| 1,000 × 64 KiB (65.5 MB) | **252 MB/s** (260 ms) | 220 MB/s (298 ms) | **1.15×** |

In the warm C/CUDA SDK (`fg_compress_batch` / `fg_decompress_batch` on
1,000 × 64 KiB checked buffers = 65.5 MB), coalesced GPU Fast (`v7` single-wave
super-batching across up to 512 tiles) encodes at **2,941 MB/s** (22.3 ms) and
restores at **12,052 MB/s** (5.4 ms); 8-queue CUDA High reaches **735 MB/s**
encode / **3,916 MB/s** restore at 66.9% stored, and multi-threaded CPU High
reaches **873 MB/s** encode / **1,774 MB/s** restore.

## LZMA2 on small files

A separate named file-to-file run compared the same 32 small files with
7-Zip's LZMA2 level 5. LZMA2 stored 133,819 bytes, Zstandard 3 stored
135,177, and Fulgur Fast stored 169,276. Fulgur encoded at 2.9 MB/s
and restored at 3.3 MB/s. LZMA2 with automatic threading ran at 1.8 and
2.4 MB/s; Zstandard with automatic threading ran at 5.3 and 7.7 MB/s.
This measures one archive per input. A solid 7-Zip archive for a directory
can exploit repetition across files and would answer a different question.

[Named small-file trials](../bench/public/beta1-lzma2.json)

## Verified GPU architectures

Every native CUDA target compiled into release binaries has been tested on
physical NVIDIA hardware with full test suites, `compute-sanitizer memcheck`,
and cross-architecture byte-exact wire verification:

| Architecture | Compute capability | Verified hardware | Notes |
| --- | --- | --- | --- |
| Turing | SM 7.5 | 2× GTX 1660 SUPER (6 GiB) | Minimum supported CC 7.5; multi-GPU device selection and context preservation |
| Ampere | SM 8.0 | A100 PCIe (40 GiB) | Datacenter HBM2e; bit-identical archives |
| Ada Lovelace | SM 8.9 | RTX 4070 Ti SUPER (16 GiB) | Reference benchmark host above |
| Hopper | SM 9.0 | H100 PCIe (80 GiB) | Datacenter HBM3; 12.9 GB/s SDK decode, 17.0 GB/s device decode (`fulgur bench`) |
| Blackwell | SM 12.0 | RTX 5090 (32 GiB) | PCIe Gen 5; up to 49.1 GB/s device decode on real-file scaling tests |

All five generations produce bit-for-bit identical archives and restore
portably on CPU-only builds.

## Reproduce the comparisons

The Linux replays used a Ryzen 9 5900XT, 32 logical CPUs, an RTX 4070 Ti
SUPER and CUDA 13.5. References were Zstandard 1.6.0, LZ4 1.11.1,
nvCOMP 6.1.0.15 and 7-Zip 26.06. The linked reports include executable
hashes and individual trials. Use the pinned manifests to replay the
same inputs and check the reconstructed bytes. The 15 development
categories and eight frozen holdout categories use separate sources.

| Measurement set | Tested Fulgur release | Report |
| --- | --- | --- |
| Single-file CLI (33 files, 4.60 GB) | `v0.1.0-beta.3` | [`beta3-cli.json`](../bench/public/beta3-cli.json) |
| Warm host, device, batch, streaming & small files (15 files, 3.54 GB) | `v0.1.0-beta.1` | [`beta1-*.json`](../bench/public/) |

[Dataset sources and licenses](../bench/GENERAL-V1.md) ·
[Replay commands](../bench/BETA-REPLAY.md) ·
[Earlier measurements](performance-history.md)
