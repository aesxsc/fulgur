# Performance

| Workload | Fulgur result | Context |
| --- | --- | --- |
| [Wikipedia `enwik9`](#enwik9) | High: 274,830,954 bytes, 2,071 MB/s encode, 2,396 MB/s CPU restore | Smaller than `zstd -3` and at least as fast in both directions |
| [33 real files from 2026](#one-process-per-file) | High stored 58.32% of 4.60 GB at 1,196 MB/s encode, 1,994 MB/s decode | Beats `zstd -3` in 10 of 14 categories; loses on logs, plain text, source and documents |
| [GPU SDK host buffers](#reused-encoders-on-host-buffers) | High stored 61.68% at 4,802 MB/s encode, 9,666 MB/s decode including PCIe | Smaller and faster than every nvCOMP setting tested |

> **Provenance.** Measured with Fulgur 0.1.0-beta.8 on Linux with a Ryzen 9 5900XT
> (16 cores, 32 logical CPUs) and an RTX 4070 Ti SUPER with CUDA 13.5. Rates use
> uncompressed bytes and decimal MB/s or GB/s. Stored percentage is archive bytes
> divided by input bytes. Every measurement includes a separate check of the
> restored data. Raw trials are in `bench/public/beta8-*.json`.

Choose the measurement that matches how you run Fulgur.

- **Command line** — [Wikipedia text](#large-text-compression-benchmark), [archives and model weights](#extreme-on-archives-and-model-weights), [individual files](#one-process-per-file), [batches](#one-command-for-many-files) or [small directories](#small-directories).
- **CUDA SDK** — [host buffers including PCIe transfers](#reused-encoders-on-host-buffers) or [data already in GPU memory](#data-already-on-the-gpu).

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
| **Fulgur Extreme (CUDA)** | 190,843,307 | 19.084% | 1.5267 | 8.0293 | 124.54 | 6.9393 | 144.11 | 1 |
| `xz -6` | 233,403,104 | 23.340% | 1.8672 | 29.1976 | 34.25 | 0.7151 | 1,398.36 | 1 |
| `zstd -19` | 235,328,939 | 23.533% | 1.8826 | 43.7334 | 22.87 | 0.7188 | 1,391.21 | 1 |
| **Fulgur Extreme (CPU)** | 237,582,123 | 23.758% | 1.9007 | 15.8102 | 63.25 | 4.5987 | 217.45 | 1 |
| `bzip2 -9` | 253,977,891 | 25.398% | 2.0318 | 44.5157 | 22.46 | 21.1346 | 47.32 | 1 |
| **Fulgur High (CUDA)** | 274,830,954 | 27.483% | 2.1986 | 0.4829 | 2,070.73 | 0.4174 | 2,395.52 | 3 |
| `zstd -3` | 312,109,709 | 31.211% | 2.4969 | 0.5375 | 1,860.57 | 0.7407 | 1,349.99 | 3 |
| **Fulgur High (CPU)** | 312,506,867 | 31.251% | 2.5001 | 1.1393 | 877.73 | 0.3926 | 2,547.42 | 3 |
| `gzip -6` | 323,742,882 | 32.374% | 2.5899 | 25.4296 | 39.32 | 2.5735 | 388.58 | 1 |
| `lz4 -1` | 506,335,921 | 50.634% | 4.0507 | 0.4948 | 2,020.88 | 0.4524 | 2,210.39 | 3 |

### enwik8

First 100,000,000 bytes of `enwik9` · MD5 `a1fa5ffddb56f4953e226637dabbb36a`

| Encoder | Archive bytes | Stored | Bits/byte | Encode s | Encode MB/s | CPU decode s | CPU decode MB/s | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fulgur Extreme (CUDA)** | 22,121,594 | 22.122% | 1.7697 | 1.1308 | 88.43 | 0.7084 | 141.17 | 3 |
| `xz -6` | 26,665,156 | 26.665% | 2.1332 | 10.9771 | 9.11 | 0.1983 | 504.36 | 1 |
| `zstd -19` | 26,944,227 | 26.944% | 2.1555 | 16.6346 | 6.01 | 0.0862 | 1,159.42 | 1 |
| **Fulgur Extreme (CPU)** | 27,116,895 | 27.117% | 2.1694 | 1.4982 | 66.75 | 0.5024 | 199.04 | 3 |
| `bzip2 -9` | 29,008,758 | 29.009% | 2.3207 | 4.6378 | 21.56 | 2.4075 | 41.54 | 3 |
| **Fulgur High (CUDA)** | 31,363,526 | 31.364% | 2.5091 | 0.2150 | 465.19 | 0.0661 | 1,511.84 | 3 |
| `zstd -3` | 35,445,335 | 35.445% | 2.8356 | 0.0959 | 1,042.47 | 0.0848 | 1,179.62 | 3 |
| **Fulgur High (CPU)** | 35,451,930 | 35.452% | 2.8362 | 0.1351 | 740.03 | 0.0530 | 1,886.44 | 3 |
| `gzip -6` | 36,518,329 | 36.518% | 2.9215 | 3.1378 | 31.87 | 0.3084 | 324.30 | 3 |
| `lz4 -1` | 57,004,012 | 57.004% | 4.5603 | 0.0643 | 1,556.25 | 0.0556 | 1,800.13 | 3 |

### Choosing a preset for text

On `enwik9`, CUDA Extreme stored 83,987,647 fewer bytes than CUDA High
(190,843,307 versus 274,830,954 bytes, 30.6% smaller), but encoded 16.6×
more slowly (124.54 versus 2,070.73 MB/s) and restored on a CPU 16.6× more
slowly (144.11 versus 2,395.52 MB/s). CPU High and CPU Extreme show the same
tradeoff: Extreme is 23.97% smaller, encodes 13.9× more slowly and restores
11.7× more slowly. At 100 MB, CPU High finished before CUDA High; at 1 GB,
CUDA High was more than twice as fast.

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

### Losing cases

Extreme restores at 144 MB/s on CUDA (CPU archive) or 217 MB/s on the CPU,
slower than every peer except `bzip2 -9`. The CPU encoder is slower than
`zstd -3`, `gzip -6`, `lz4 -1` and both High configurations; High on the CPU
also encodes at 878 MB/s, slower than `zstd -3` (1,861 MB/s) and `lz4 -1`
(2,021 MB/s). Extreme is the smallest archive, but it trades away encode and
restore speed for that size.

### Reproduce

Use Python 3.11+ with `psutil`, the uncompressed `enwik9` file and at least
3 GB free in `/dev/shm`. Run on an idle host with enough available RAM for the
encoder and temporary files. The [harness](../bench/wikipedia.py) checks the
input digest before timing and compares every restored byte.

```sh
python3 bench/wikipedia.py enwik9 results.json \
  --cpu ./fulgur-linux-x86_64-static --cuda ./fulgur-linux-x86_64-cuda \
  --mode cuda-high --mode cuda-extreme --mode cpu-high --mode cpu-extreme \
  --mode zstd3 --mode zstd19 --mode xz --mode bzip2 --mode gzip --mode lz4
```

Add `--dataset enwik8` to test the first 100 MB. Each run needs a new output
name. Check the adjacent conditions file if the command exits with status 75
due to background activity.

[Exact times, commands and verification for each trial](../bench/public/beta8-ltcb.json)

## Extreme on archives and model weights

`fulgur --preset extreme` uses reversible prefilters and block sorting.
The CUDA encoder works with blocks up to 64 MiB. The CPU encoder uses
smaller blocks, so archive sizes can differ. Both restore on a CPU.

The same tmpfs CLI procedure applies here. Each encoder cell shows **stored
percentage (encode MB/s)**. The last column gives CPU decode MB/s for the
CUDA Extreme archive.

| Input | Bytes | CUDA High | CUDA Extreme | `zstd -19 -T0` | Extreme CPU decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cpython-3.13.0.tar` | 110,161,920 | 23.32% (510.8) | 20.97% (51.9) | 21.09% (11.7) | 88.9 |
| `go-1.25.1-linux.tar` | 217,456,128 | 22.29% (888.9) | 18.54% (95.2) | 19.06% (23.7) | 89.2 |
| `whisper-tiny.safetensors` | 151,061,672 | 42.68% (669.0) | 42.64% (19.4) | 49.36% (6.5) | 134.0 |

[Inputs, MD5s and individual trials](../bench/public/beta8-examples.json)

### Losing cases

Extreme saves little on `whisper-tiny.safetensors` (42.64% versus 42.68% for
High) while encoding at 19.4 MB/s instead of 669.0 MB/s, and it restores only
on the CPU at 88.9–134.0 MB/s. It is 5–34× slower to encode than High on these
three inputs.

### Reproduce

Fetch the three inputs and verify their MD5 digests from the trial record,
then time each process on tmpfs with the same commands:

```sh
for f in cpython-3.13.0.tar go-1.25.1-linux.tar whisper-tiny.safetensors; do
  fulgur -f --backend cuda -l high -o "$f.high.fg" "$f"
  fulgur -f --backend cuda -l extreme -o "$f.extreme.fg" "$f"
  fulgur -q -d -o "$f.restored" "$f.extreme.fg"
  cmp "$f" "$f.restored"
  zstd -19 -T0 -f -o "$f.zst" "$f"
done
```

[Archive paths and provenance](../bench/public/beta8-examples.json) ·
[Development corpus](../bench/GENERAL-V1.md)

## One process per file

The frozen holdout contains 33 files in 14 categories (4.60 GB).
Each encode and decode starts a new process. The harness prehashes the
inputs and writes archives and restored files to tmpfs. It checks every
restored byte after timing. Fulgur uses the indicated backend and preset
with stream checksums. A separate CPU-only executable restores every Fulgur archive.
Zstandard and LZ4 use `-T0` for encoding.

The first three metrics use total bytes and the sum of per-file median
times from three rounds. The last three give each file equal weight within
its category and each category equal weight overall. Both steps use
arithmetic means for stored fractions and geometric means for rates (MB/s).

| Encoder | Stored | Encode | Decode | Category mean stored | Category encode | Category decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fulgur High (auto) | 58.32% | 1,196 | 1,994 | 49.24% | 553 | 924 |
| Fulgur Balanced (auto) | 61.94% | 1,291 | 1,976 | 58.51% | 594 | 846 |
| Fulgur Fast (auto) | 73.44% | 1,545 | 2,085 | 66.12% | 708 | 971 |
| Fulgur High (CPU) | 60.30% | 1,021 | 1,950 | 49.75% | 541 | 926 |
| Fulgur High (CUDA) | 57.51% | 611 | 1,837 | 47.54% | 117 | 774 |
| LZ4 1 | 72.12% | 1,830 | 2,225 | 65.58% | 1,073 | 1,187 |
| Zstandard 1 | 64.63% | 1,721 | 1,803 | 53.91% | 906 | 1,084 |
| Zstandard 3 | 61.17% | 1,426 | 1,603 | 51.89% | 643 | 1,013 |
| Zstandard 6 | 59.67% | 962 | 1,656 | 50.36% | 391 | 1,044 |

![Single-file CLI throughput and archive sizes](../assets/performance-holdout.svg)

### Archive size by category

High produced smaller archives than `zstd -3 -T0` in 10 of 14 categories,
saving **131.3 MB** (−4.67%) overall while decoding faster
(and beating `zstd -6 -T0` by **62.2 MB** at **1.24×** the encode speed).
The largest reductions versus `zstd -3 -T0` were in audio (−21.14%),
databases (−15.43%), binary assets (−12.73%), and numerical data (−12.43%).
High used more space for logs (+14.59%), plain text (+4.77%), source code
(+0.78%), and documents (+0.09%).

![Archive size differences between High and Zstandard 3 by category](../assets/performance-cli.svg)

[All 891 trials](../bench/public/beta8-holdout-cli.json) ·
[Holdout files and hashes](../bench/real-general-v2-holdout-manifest.json)

### Losing cases

High lost on size to `zstd -3 -T0` for logs (+14.59%), plain text (+4.77%),
source code (+0.78%) and documents (+0.09%). `zstd -3 -T0` also encoded
faster in aggregate (1,426 versus 1,196 MB/s) and in category-weighted means
(643 versus 553 MB/s), and `LZ4 1` led both throughputs (1,830/2,225 MB/s)
while storing 72.12% of the input. CUDA High encoded slower than CPU High
(611 versus 1,021 MB/s) on this many-small-file workload.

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

A single process compresses 15 named files (3.54 GB) into separate
archives. A second process restores the batch. Inputs, archives and
outputs are on tmpfs. Each row uses separate medians from three rotated
runs with whole-stream checksums. Fulgur uses High with automatic backend
selection and the CPU-only decoder.

| Encoder | Archive bytes | Stored | Encode s | Encode MB/s | Decode s | Decode MB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fulgur High | 2,186,070,479 | 61.68% | 1.456 | 2,435 | 1.675 | 2,116 |
| `zstd -3 -T0` | 2,384,218,897 | 67.27% | 2.260 | 1,568 | 2.082 | 1,703 |
| `zstd -3 -T32` | 2,384,218,897 | 67.27% | 2.290 | 1,548 | 2.078 | 1,705 |

[Batch trials and flags](../bench/public/beta8-batch.json)

### Losing cases

None in this comparison: High produced 198,148,418 fewer bytes than both
`zstd -3` modes and was faster in both directions. The batch tests only High
against Zstandard 3 with `-T0` and `-T32`; other presets and codecs were not
included in these trials.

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

## Small directories

Each directory contains consecutive slices from the start of
`censusdp1tract.sqlite`. The harness runs `fulgur -q -r` and
`zstd -q -3 -T0 -r` with `--output-dir-flat` on tmpfs. The Fulgur decoder is CPU-only.
Each rate is in MB/s and uses the median of three fresh processes, one per directory
per direction. The runner restores every file and checks the concatenated
bytes and MD5 in filename order.

| Directory | High encode | High decode | Zstd 3 encode | Zstd 3 decode |
| --- | ---: | ---: | ---: | ---: |
| 100 × 512 KiB | 484.9 | 1,228.4 | 181.1 | 753.6 |
| 500 × 128 KiB | 512.1 | 920.1 | 226.4 | 596.8 |
| 1,000 × 64 KiB | 324.0 | 817.1 | 220.8 | 521.5 |

[Directory trials and commands](../bench/public/beta8-examples.json)

### Losing cases

High beat `zstd -3 -T0 -r` on both encode and decode throughput for every
directory size tested. No losing case was recorded; the comparison covers
only High against `zstd -3 -T0` on these three directories.

### Reproduce

Slice the first bytes of `censusdp1tract.sqlite` into the three directory
sizes, then run both recursive commands into flat output directories on
tmpfs and compare the restored bytes and concatenated MD5 in filename order:

```sh
fulgur -q -r -l high --backend auto --output-dir-flat out/high slices-100x512k/
zstd -q -3 -T0 -r --output-dir-flat out/zstd slices-100x512k/
```

[Directory trials and commands](../bench/public/beta8-examples.json)

## Reused encoders on host buffers

The SDK starts with the same 15 files in host memory. Both Fulgur and
nvCOMP 6.1 use the GPU for encoding and decoding. The median of three
rotated runs includes PCIe transfers and synchronization. Context creation
is outside the timing interval.

| Encoder | Archive bytes | Stored | Encode MB/s | GPU decode MB/s | Peak host GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fulgur High | 2,186,070,119 | 61.68% | 4,802 | 9,666 | 3.59 |
| Fulgur Balanced | 2,271,643,016 | 64.09% | 6,312 | 9,540 | 3.59 |
| Fulgur Fast | 2,928,181,056 | 82.62% | 6,854 | 8,073 | 3.59 |
| nvCOMP Zstd-256k | 2,463,636,091 | 69.51% | 1,773 | 5,839 | 3.56 |
| nvCOMP Zstd | 2,521,147,330 | 71.13% | 1,958 | 6,165 | 3.56 |
| nvCOMP GDeflate 1 | 2,703,945,724 | 76.29% | 2,558 | 6,426 | 4.65 |
| nvCOMP LZ4 | 2,869,391,083 | 80.96% | 2,848 | 6,495 | 3.55 |

High and Balanced produced smaller archives and higher throughput in both
directions than every nvCOMP setting tested. Fast led encoding throughput
but stored a larger fraction than nvCOMP LZ4.

![Warm host-buffer rates including transfers](../assets/performance-host.svg)

[Host trials and category results](../bench/public/beta8-warm-host.json)

### Losing cases

Fulgur Fast stored 82.62% of the input, more than every nvCOMP setting tested
(nvCOMP LZ4 was 80.96%, nvCOMP Zstd 71.13%), and its 8,073 MB/s decode
trailed High and Balanced. Fulgur High and Balanced did not lose a size or
throughput metric to the nvCOMP configurations in this run.

### Reproduce

Build `fg_bench` with `FULGUR_CUDA=ON`, `FULGUR_BENCHMARK=ON` and
`FULGUR_NVCOMP_ROOT` pointing at nvCOMP 6.1, then run the host comparison and
the SDK-decoded comparison separately (the frozen run records memory samples
with a separate `--memory-sample` pass):

```sh
python3 bench/gpu_compare.py ./build/fg_bench host.json \
  --corpus real-general-v1-dev --data-root ~/fulgur-bench/general-v1 \
  --codec fulgur-high --codec fulgur-balanced --codec fulgur-fast \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd \
  --codec nvcomp-zstd-256k --repeats 3

python3 bench/gpu_compare.py ./build/fg_bench host-decode.json \
  --corpus real-general-v1-dev --data-root ~/fulgur-bench/general-v1 \
  --codec fulgur-high --codec fulgur-balanced --codec fulgur-fast \
  --repeats 3 --sdk-decode
```

[Host-buffer harness](../bench/gpu_compare.py)

## Data already on the GPU

Rates use the sum of per-sample median times after one warm-up.
The device test starts with seven samples in VRAM (734 MB total, up to
128 MiB each). Encoding ends with a complete archive in VRAM. GPU decoding
ends with the restored data in VRAM.

| Encoder | Archive bytes | Stored | Encode MB/s | GPU decode MB/s |
| --- | ---: | ---: | ---: | ---: |
| Fulgur High | 395,491,465 | 53.90% | 5,397 | 19,114 |
| Fulgur Balanced | 415,009,068 | 56.56% | 8,154 | 17,751 |
| Fulgur Fast | 578,813,572 | 78.89% | 13,188 | 22,671 |
| nvCOMP Zstd-256k | 451,395,269 | 61.52% | 2,674 | 14,612 |
| nvCOMP GDeflate 1 | 507,400,204 | 69.16% | 4,162 | 30,704 |
| nvCOMP LZ4 | 568,097,295 | 77.43% | 5,100 | 39,538 |

High compressed faster than nvCOMP LZ4 and stored fewer bytes. For GPU
decoding, nvCOMP LZ4 and GDeflate led all three Fulgur presets.

![Device-to-device throughput and archive sizes](../assets/performance-device.svg)

[Device trials and sample hashes](../bench/public/beta8-resident.json)

### Losing cases

On VRAM-resident data, nvCOMP LZ4 and GDeflate 1 decoded faster than every
Fulgur preset (39,538 and 30,704 MB/s versus High at 19,114 MB/s).
Fulgur Fast stored 78.89% of the input, more than every nvCOMP setting
tested (nvCOMP LZ4 was 77.43%, Zstd-256k 61.52%). High and Balanced still
stored fewer bytes and encoded faster than the nvCOMP configurations.

### Reproduce

Build `fg_device_bench` and `fg_bench` with the pinned nvCOMP 6.1 SDK, then
run the resident comparison with the seven development files or their first
128 MiB:

```sh
python3 bench/gpu_resident_compare.py ./build/fg_device_bench ./build/fg_bench \
  ~/fulgur-bench/general-v1 device.json --scratch-root /dev/shm \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd-256k
```

[Device harness](../bench/gpu_resident_compare.py) ·
[Device trials and sample hashes](../bench/public/beta8-resident.json)

## Verified GPU architectures

The architecture qualification runs covered native tests, Compute Sanitizer
memory checks, cross-architecture comparisons and CPU-only restoration.
The figures above use the RTX 4070 Ti SUPER. The other GPUs were
tested separately during development.

| Architecture | Compute capability | Hardware |
| --- | --- | --- |
| Turing | SM 7.5 | Two GTX 1660 SUPER cards |
| Ampere | SM 8.0 | A100 PCIe |
| Ada Lovelace | SM 8.9 | RTX 4070 Ti SUPER |
| Hopper | SM 9.0 | H100 PCIe |
| Blackwell | SM 12.0 | RTX 5090 |

### Losing cases

Only the RTX 4070 Ti SUPER has published performance figures. The
other architectures were qualified for correctness and restoration, not for
speed, so no cross-GPU throughput claim is made. Windows native validation
was performed separately and is not claimed by these Linux trials.

### Reproduce

Run the native CUDA test suite on each architecture and restore every archive
with the static CPU-only executable:

```sh
ctest --test-dir build-cuda --output-on-failure
./fulgur-linux-x86_64-static -t archive.fg
```

[CUDA image qualification](../tests/linux_cuda_images.py) ·
[Release validation workflow](../.github/workflows/release-validation.yml)
