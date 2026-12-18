# Performance

Choose the measurement that matches how you run Fulgur.

- **Command line** — [Wikipedia text](#large-text-compression-benchmark), [archives and model weights](#extreme-on-archives-and-model-weights), [individual files](#one-process-per-file) or [batches](#one-command-for-many-files).
- **CUDA SDK** — [host buffers including PCIe transfers](#reused-encoders-on-host-buffers) or [data already in GPU memory](#data-already-on-the-gpu).

The Linux host used a Ryzen 9 5900XT (16 cores, 32 logical CPUs) and an
RTX 4070 Ti SUPER with CUDA 13.5. Rates use uncompressed bytes and decimal
MB/s or GB/s. Stored percentage is archive bytes divided by input bytes.
Every measurement includes a separate check of the restored data.

## Large Text Compression Benchmark

Matt Mahoney’s [Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html)
uses the first billion bytes of the English Wikipedia XML dump. The official
score adds a ZIP containing the decompressor to the `enwik9` archive size.
These tables count **archive bytes only** and give bits per input byte
as eight times the stored fraction. Rows are ordered by archive size.

### enwik9

1,000,000,000 bytes · MD5 `e206c3450ac99950df65bf70ef61a12d`

| Encoder | Archive bytes | Stored | Bits/byte | Encode s | Encode MB/s | CPU decode s | CPU decode MB/s | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA)** | 190,843,307 | 19.084% | 1.5267 | 15.4325 | 64.80 | 6.9435 | 144.02 | 1 |
| `xz -6` | 233,403,104 | 23.340% | 1.8672 | 28.7060 | 34.84 | 0.7346 | 1,361.21 | 1 |
| `zstd -19` | 235,328,939 | 23.533% | 1.8826 | 44.2436 | 22.60 | 0.7088 | 1,410.92 | 1 |
| **Fulgur Extreme (CPU)** | 237,582,123 | 23.758% | 1.9007 | 66.5295 | 15.03 | 4.5663 | 218.99 | 1 |
| `bzip2 -9` | 253,977,891 | 25.398% | 2.0318 | 44.7199 | 22.36 | 21.2925 | 46.96 | 1 |
| **Fulgur High (CUDA)** | 274,830,954 | 27.483% | 2.1986 | 0.4588 | 2,179.41 | 0.4041 | 2,474.53 | 3 |
| `zstd -3` | 312,109,709 | 31.211% | 2.4969 | 0.5830 | 1,715.21 | 0.7454 | 1,341.48 | 3 |
| **Fulgur High (CPU)** | 312,506,867 | 31.251% | 2.5001 | 1.1318 | 883.55 | 0.4055 | 2,465.90 | 3 |
| `gzip -6` | 323,742,882 | 32.374% | 2.5899 | 25.7267 | 38.87 | 2.6570 | 376.37 | 1 |
| `lz4 -1` | 506,335,921 | 50.634% | 4.0507 | 0.5109 | 1,957.18 | 0.4512 | 2,216.17 | 3 |

### enwik8

First 100,000,000 bytes of `enwik9` · MD5 `a1fa5ffddb56f4953e226637dabbb36a`

| Encoder | Archive bytes | Stored | Bits/byte | Encode s | Encode MB/s | CPU decode s | CPU decode MB/s | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA)** | 22,121,594 | 22.122% | 1.7697 | 1.8655 | 53.60 | 0.7431 | 134.57 | 3 |
| `xz -6` | 26,665,156 | 26.665% | 2.1332 | 9.9652 | 10.03 | 0.1780 | 561.83 | 1 |
| `zstd -19` | 26,944,227 | 26.944% | 2.1555 | 15.2442 | 6.56 | 0.0817 | 1,223.58 | 1 |
| **Fulgur Extreme (CPU)** | 27,116,895 | 27.117% | 2.1694 | 7.2808 | 13.73 | 0.5118 | 195.37 | 1 |
| `bzip2 -9` | 29,008,758 | 29.009% | 2.3207 | 4.3961 | 22.75 | 2.3311 | 42.90 | 3 |
| **Fulgur High (CUDA)** | 31,363,526 | 31.364% | 2.5091 | 0.2154 | 464.24 | 0.0651 | 1,537.14 | 3 |
| `zstd -3` | 35,445,335 | 35.445% | 2.8356 | 0.0890 | 1,124.01 | 0.0850 | 1,176.30 | 3 |
| **Fulgur High (CPU)** | 35,451,930 | 35.452% | 2.8362 | 0.1328 | 752.95 | 0.0511 | 1,955.87 | 3 |
| `gzip -6` | 36,518,329 | 36.518% | 2.9215 | 3.0576 | 32.71 | 0.2963 | 337.46 | 3 |
| `lz4 -1` | 57,004,012 | 57.004% | 4.5603 | 0.0636 | 1,571.27 | 0.0562 | 1,780.52 | 3 |

### How to read the text results

Each direction starts a fresh CLI process on Arch Linux. Input, archive and
restored file all live on tmpfs (`/dev/shm`). Wall time includes process
startup, file I/O and shutdown. For shell redirection the output file is
opened before launch. The input MD5 is checked before timing. After each
decode, the runner checks the canonical MD5 and compares every byte outside
the timed interval.

Fulgur uses `-f --backend cuda` or `-f --backend cpu` with `-l high` or
`-l extreme`. The CPU-only build handles CPU encoding and all Fulgur restores
(`-d -f -o restored`). Peers use their own decoders. Zstandard 1.6.0 and
XZ 5.8.5 use `-T0` in both directions. Zstandard selected 16 compression
workers and reported single-threaded decompression. XZ could use all 32
logical CPUs. Fulgur and LZ4 1.11.1 select worker counts automatically.
gzip 1.15 and bzip2 1.0.8 run single-threaded.

The runner tested `enwik8` first and repeated any group flagged for
background activity. If the first encode and decode each took under five
seconds, the table uses separate medians of three paired runs. Slower
pairs ran once.
[Exact times, commands and verification for each trial](../bench/public/release-ltcb.json)

## Extreme on archives and model weights

`fulgur --preset extreme` uses reversible prefilters and block sorting.
The CUDA encoder works with blocks up to 64 MiB. The CPU encoder uses
smaller blocks, so archive sizes can differ. Both restore on a CPU.

The same tmpfs CLI procedure applies here. Each encoder cell shows **stored
percentage (encode MB/s)**. The last column gives CPU decode MB/s for the
CUDA Extreme archive.

| Input | Bytes | CUDA High | CUDA Extreme | `zstd -19 -T0` | Extreme CPU decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cpython-3.13.0.tar` | 110,161,920 | 23.32% (482.1) | 20.97% (32.9) | 21.09% (11.0) | 85.9 |
| `go-1.25.1-linux.tar` | 217,456,128 | 22.29% (899.7) | 18.54% (57.0) | 19.06% (20.7) | 89.0 |
| `whisper-tiny.safetensors` | 151,061,672 | 42.68% (681.5) | 42.69% (32.4) | 49.36% (6.1) | 116.2 |

[Inputs, MD5s and individual trials](../bench/public/release-examples.json)

## One process per file

The frozen holdout contains 33 files in 14 categories (4.60 GB).
Each encode and decode starts a new process. The harness prehashes the
inputs and writes archives and restored files to tmpfs. It checks every
restored byte after timing. Fulgur uses the indicated backend and preset
with stream checksums and the same executable for decoding.
Zstandard and LZ4 use `-T0` for encoding.

The first three metrics use total bytes and the sum of per-file median
times from three rounds. The last three give each file equal weight within
its category and each category equal weight overall. Both steps use
arithmetic means for stored fractions and geometric means for rates (MB/s).

| Encoder | Stored | Encode | Decode | Category mean stored | Category encode | Category decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fulgur High (auto) | 58.32% | 1,362 | 1,896 | 49.24% | 567 | 905 |
| Fulgur Balanced (auto) | 61.94% | 1,418 | 1,860 | 58.51% | 603 | 802 |
| Fulgur Fast (auto) | 73.44% | 1,426 | 1,969 | 66.12% | 676 | 929 |
| Fulgur High (CPU) | 60.30% | 971 | 1,907 | 49.75% | 523 | 900 |
| Fulgur High (CUDA) | 57.51% | 949 | 1,737 | 47.54% | 195 | 738 |
| LZ4 1 | 72.12% | 1,688 | 2,169 | 65.58% | 1,021 | 1,127 |
| Zstandard 1 | 64.63% | 1,577 | 1,792 | 53.91% | 833 | 1,071 |
| Zstandard 3 | 61.17% | 1,196 | 1,580 | 51.89% | 566 | 1,014 |
| Zstandard 6 | 59.67% | 882 | 1,642 | 50.36% | 361 | 1,031 |

![Single-file CLI throughput and archive sizes](../assets/performance-holdout.svg)

### Archive size by category

High produced smaller archives than `zstd -3 -T0` in 10 of 14 categories,
saving **131.3 MB** (−4.67%) overall while encoding and decoding faster
(and beating `zstd -6 -T0` by **62.2 MB** at **1.55×** the encode speed).
The largest reductions versus `zstd -3 -T0` were in audio (−21.14%),
databases (−15.43%), binary assets (−12.73%), and numerical data (−12.43%).
High used more space for logs (+14.59%), plain text (+4.77%), source code
(+0.78%), and documents (+0.09%).

![Archive size differences between High and Zstandard 3 by category](../assets/performance-cli.svg)

[All 891 trials](../bench/public/release-holdout-cli.json) ·
[Holdout files and hashes](../bench/real-general-v2-holdout-manifest.json)

## One command for many files

A single process compresses 15 named files (3.54 GB) into separate
archives. A second process restores the batch. Inputs, archives and
outputs are on tmpfs. Each row uses separate medians from three rotated
runs with whole-stream checksums. Fulgur uses High with automatic backend
selection and the CPU-only decoder.

| Encoder | Archive bytes | Stored | Encode s | Encode MB/s | Decode s | Decode MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fulgur High | 2,186,070,479 | 61.68% | 1.474 | 2,405 | 1.806 | 1,962 |
| `zstd -3 -T0` | 2,384,218,897 | 67.27% | 2.399 | 1,477 | 2.088 | 1,697 |
| `zstd -3 -T32` | 2,384,218,897 | 67.27% | 2.451 | 1,446 | 2.086 | 1,699 |

[Batch trials and flags](../bench/public/release-batch.json)

### Small directories

Each directory contains consecutive slices from the start of
`censusdp1tract.sqlite`. The harness runs `fulgur -q -r` and
`zstd -q -3 -T0 -r` with `--output-dir-flat` on tmpfs. The Fulgur decoder is CPU-only.
Each rate is in MB/s and uses the median of three fresh processes, one per directory
per direction. The runner restores every file and checks the concatenated
bytes and MD5 in filename order.

| Directory | High encode | High decode | Zstd 3 encode | Zstd 3 decode |
| --- | ---: | ---: | ---: | ---: |
| 100 × 512 KiB | 428.2 | 951.9 | 180.6 | 745.0 |
| 500 × 128 KiB | 507.2 | 1,022.7 | 220.3 | 598.4 |
| 1,000 × 64 KiB | 322.6 | 802.3 | 215.1 | 513.5 |

[Directory trials and commands](../bench/public/release-examples.json)

## Reused encoders on host buffers

The SDK starts with the same 15 files in host memory. Both Fulgur and
nvCOMP 6.1 use the GPU for encoding and decoding. The median of three
rotated runs includes PCIe transfers and synchronization. Context creation
is outside the timing interval.

| Encoder | Archive bytes | Stored | Encode MB/s | GPU decode MB/s | Peak host GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fulgur High | 2,186,070,119 | 61.68% | 4,791 | 9,730 | 3.59 |
| Fulgur Balanced | 2,271,643,016 | 64.09% | 6,342 | 9,609 | 3.59 |
| Fulgur Fast | 2,928,181,056 | 82.62% | 6,893 | 8,075 | 3.59 |
| nvCOMP Zstd-256k | 2,463,636,091 | 69.51% | 1,775 | 5,857 | 3.56 |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1,960 | 6,173 | 3.56 |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2,561 | 6,433 | 4.65 |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2,852 | 6,495 | 3.56 |

High and Balanced produced smaller archives and higher throughput in both
directions than every nvCOMP setting tested. Fast led encoding throughput
but stored a larger fraction than nvCOMP LZ4.

![Warm host-buffer rates including transfers](../assets/performance-host.svg)

[Host trials and category results](../bench/public/release-warm-host.json)

## Data already on the GPU

Rates use the sum of per-sample median times after one warm-up.
The device test starts with seven samples in VRAM (734 MB total, up to
128 MiB each). Encoding ends with a complete archive in VRAM. GPU decoding
ends with the restored data in VRAM.

| Encoder | Archive bytes | Stored | Encode MB/s | GPU decode MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 395,491,465 | 53.90% | 5,422 | 19,294 |
| Fulgur Balanced | 415,009,068 | 56.56% | 8,128 | 17,935 |
| Fulgur Fast | 578,813,572 | 78.89% | 13,230 | 22,602 |
| nvCOMP Zstd-256k | 451,395,269 | 61.52% | 2,674 | 14,690 |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 4,170 | 30,871 |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 5,119 | 39,556 |

High compressed faster than nvCOMP LZ4 and stored fewer bytes. For GPU
decoding, nvCOMP LZ4 and GDeflate led all three Fulgur presets.

![Device-to-device throughput and archive sizes](../assets/performance-device.svg)

[Device trials and sample hashes](../bench/public/release-resident.json)

## Verified GPU architectures

The release targets passed native tests, Compute Sanitizer memory checks
and cross-architecture archive comparisons on the following GPUs. The
resulting archives also restored on CPU-only builds.

| Architecture | Compute capability | Hardware |
| --- | --- | --- |
| Turing | SM 7.5 | Two GTX 1660 SUPER cards |
| Ampere | SM 8.0 | A100 PCIe |
| Ada Lovelace | SM 8.9 | RTX 4070 Ti SUPER |
| Hopper | SM 9.0 | H100 PCIe |
| Blackwell | SM 12.0 | RTX 5090 |
