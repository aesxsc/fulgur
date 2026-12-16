# Performance

## Single-file command line (33 files · 4.60 GB)

CUDA High wrote **56.2 MB less** than Zstandard 6 across 33 files (4.60 GB).
It stored less in 12 of 14 categories. Executables and small files favored
Zstandard, which also restored faster in every category. LZ4 led both speed
columns. Fast beat its encoding rate on audio and databases.

![Single-file command-line performance across 33 real files (4.60 GB). CUDA High stores 58.45% of input; LZ4 restores at 2.19 GB/s.](../assets/performance-beta3.svg)

Rates below are in MB/s. The first three columns use byte totals.
The last three give each category equal weight, with equal votes for
files within each category. Those columns use arithmetic means of
stored fractions and geometric means of rates at both steps.

| Encoder | Stored | Encode | Restore | Equal categories stored | Encode | Restore |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast, auto | 73.44% | 1,526 | 984 | 66.12% | 833 | 982 |
| CPU High | 60.75% | 962 | 1,208 | 51.93% | 569 | 940 |
| CUDA Balanced | 59.02% | 508 | 928 | 48.78% | 98 | 658 |
| CUDA High | 58.45% | 601 | 924 | 48.16% | 116 | 674 |
| LZ4 1 | 72.12% | 1,687 | 2,189 | 65.58% | 1,031 | 1,180 |
| Zstandard 1 | 64.63% | 1,573 | 1,785 | 53.91% | 862 | 1,083 |
| Zstandard 3 | 61.17% | 1,345 | 1,574 | 51.89% | 619 | 1,007 |
| Zstandard 6 | 59.67% | 924 | 1,641 | 50.36% | 382 | 1,030 |

Each encode and restore starts a fresh process on a Ryzen 9 5900XT
with an RTX 4070 Ti SUPER. The CUDA executable selects the
restore backend automatically. Zstandard 1.6.0 and LZ4 1.11.1 use
`-T0`. Inputs were prehashed, archives and restored files written to
tmpfs, and restored bytes checked outside timing. Rates use per-file
median times from three rounds. CUDA High encoded at 573–600 MB/s
across whole rounds and Zstandard 6 at 921–937 MB/s. Small differences
are inconclusive. The v2 holdout includes some earlier holdout files.

[All 792 trials](../bench/public/beta3-cli.json) ·
[Replay and per-file report](../bench/BETA-REPLAY.md#linux-beta3)

## Throughput by execution boundary

How often do you start the encoder? On the same 15 files, High compressed
at **798 MB/s** in separate processes, **2,475 MB/s** in a single batch
and **4,622 MB/s** with a warm CUDA encoder and host buffers. The three
tests change the I/O path as well as the lifetime of the encoder. Choose
the one closest to your application.

[Cold CLI](#from-the-command-line) · [One batch](#one-command-for-many-files) · [Warm host buffers](#reused-encoders-on-host-buffers) ·
[Device buffers](#data-already-on-the-gpu) · [SDK streams](#bounded-streaming-through-the-cuda-sdk) ·
[CPU buffers](#reused-cpu-buffers) · [Reproduce](#reproduce-the-comparisons)

## From the command line

High saved **3.8%** against Zstandard 3 on 3.54 GB of general-purpose
development inputs and **1.9%** on an independent 2.01 GB holdout.
Zstandard led aggregate compression and restoration throughput. High
compressed the SQLite database at 1,682 MB/s versus 1,490 MB/s and wrote
19.4% fewer bytes. It also compressed the packet capture slightly faster,
with a 3.9% larger archive. The chart includes every development category.

![Relative archive sizes for all 15 development categories. Fulgur saves most on SQLite, SDR and genomic data. Its largest increases are for packet capture, fonts and game assets.](../assets/performance-cli.svg)

| Corpus | Encoder | Archive bytes | Encode MB/s | Restore MB/s |
| --- | --- | ---: | ---: | ---: |
| Development | Fulgur Fast, auto | 3,007,415,131 | 763 | 1,131 |
| Development | Fulgur High, auto | 2,292,905,150 | 798 | 486 |
| Development | Zstandard 3, auto threads | 2,384,218,897 | 1,381 | 1,630 |
| Development | LZ4 1, auto threads | 2,851,962,922 | 1,292 | 1,879 |
| Holdout | Fulgur High, auto | 1,340,648,176 | 769 | 520 |
| Holdout | Zstandard 3, auto threads | 1,365,948,029 | 1,366 | 1,580 |

Each figure uses three process-cold, cache-warm trials per file. Encoding
reads a named file and writes a checksummed archive to a bounded memory
pipe. Restoration times archive feeding and byte verification through
pipes using a separately built CPU-only Fulgur binary. Rates divide
total input bytes by the sum of per-file median times. Development
stored/input fractions with equal category weights were 62.92% for High
and 64.32% for Zstandard 3.

In development, median time to the first encoded bytes was 3.37 ms
for Fast, 110.54 ms for High, and 8.07 ms for Zstandard 3. Peak encoder
RSS was 233, 159, and 287 MiB respectively. High's portable decoder
peaked at 15.5 MiB, with a median of 3.42 ms to first output. Many short
files favor avoiding GPU initialization. See the
[current backend cutoffs](usage.md#compression-choices) for named inputs.

[Development trials](../bench/public/beta1-cli.json) ·
[Holdout trials](../bench/public/beta1-holdout.json)

## Reused encoders on host buffers

On the same 15 inputs, the warm CUDA High path produced smaller archives
and compressed faster than the three tested nvCOMP settings. nvCOMP
restored faster with the GPU. Fulgur restored on the CPU.

![Encoding throughput and archive fraction for four reused encoders on host buffers. Values are reported below.](../assets/performance-host.svg)

| Encoder | Archive bytes | Encode MB/s | Restore MB/s | Peak host GiB |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 2,292,918,059 | 4,622 | 2,949 | 3.49 |
| nvCOMP LZ4 | 2,869,391,083 | 2,844 | 6,486 | 3.56 |
| nvCOMP GDeflate 1 | 2,703,945,724 | 2,562 | 6,439 | 4.65 |
| nvCOMP Zstandard, 256 KiB chunks | 2,463,636,091 | 1,774 | 5,892 | 3.56 |

The whole-buffer harness starts with the complete input in host memory and
counts transfers and synchronization. It verifies complete output buffers
and includes checksums on all formats. First use is recorded separately.
The host peak includes the input, archive and restoration buffers held by
the harness. Fulgur tracked 136.5 MiB of device allocations and 8 MiB of
pinned memory at peak.

[Warm host trials and category results](../bench/public/beta1-warm-host.json)

A separate NVML sample during the Alpine ISO case measured a GPU memory
increase of 0.54 GiB for Fulgur, 3.84 GiB for nvCOMP LZ4, 11.46 GiB for
GDeflate and 5.55 GiB for nvCOMP Zstandard. These peaks include driver
allocations and device buffers owned by the harness.

[Device memory sample](../bench/public/beta1-warm-memory.json)

## Data already on the GPU

The device benchmark starts with input on the GPU and stops when the
complete compressed output is ready there. It uses the first 128 MiB or
the entire file, whichever is smaller, from seven development categories.
The harness verifies complete output outside the encode timer. Fulgur
writes smaller archives at the tested settings and leads encoding across
these samples. nvCOMP also supports restoration directly to GPU memory.

![Input fraction stored and throughput for Fulgur and three nvCOMP settings on device buffers.](../assets/performance-device.svg)

| Encoder | Input stored | Encode GB/s | Device restore GB/s |
| --- | ---: | ---: | ---: |
| Fulgur High | 57.27% | 5.25 | — |
| nvCOMP LZ4 | 77.43% | 5.10 | 39.49 |
| nvCOMP GDeflate 1 | 69.16% | 4.18 | 30.82 |
| nvCOMP Zstandard, 256 KiB chunks | 61.52% | 2.69 | 14.78 |

[Device trials, sample hashes and per-file results](../bench/public/beta1-resident.json)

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

For 15 separate named archives in one process, High compressed at 2,475
MB/s and Zstandard 3 at 1,532 MB/s with automatic threading. The checked
Fulgur archives totaled 2.293 GB versus 2.384 GB. Portable Fulgur restore
ran at 461 MB/s versus 1,658 MB/s for Zstandard. Both commands read and
wrote named files on the same RAM-backed volume. The comparison measures
the benefit of reusing process state without measuring a particular SSD.

[Named batch trials](../bench/public/beta1-batch.json)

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
