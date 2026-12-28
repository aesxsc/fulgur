# ![Fulgur](assets/fulgur-masthead.svg)

**Compress at GPU speed. Decompress anywhere.**

Fulgur is a general-purpose lossless compressor built around NVIDIA GPUs for
files, streams, directories, and CUDA device memory. Every `.fg` archive
restores byte-for-byte on plain x86-64 or ARM64 CPUs with no GPU or NVIDIA
driver.

On a single RTX 4070 Ti SUPER, Fulgur Fast compresses 10.37 GB of real-world
workloads at **4.03 GB/s** (warm session). That is twice the speed of
`lz4 -1 -T0` with **1.57 GB smaller** archives, and 2.7× faster than
`zstd -3 -T0` while still beating it on size.

For archival storage, Fulgur Extreme packs 1 GB of Wikipedia (`enwik9`) into
**164 MB** (**22% smaller** than `7z -mx=9` and `xz -9e` at **20× their speed**)
and leads the 12-file Silesia corpus (**45.43 MB**, **21.44%**) ahead of
`bzip3`, `bsc`, `xz -9e`, `7z -mx=9`, and `zstd --ultra -22`.

### Install on Linux

Downloads the universal Linux x86-64 build (uses your NVIDIA GPU when present,
runs on plain CPU otherwise; falls back to the static CPU build on Alpine/musl
or older glibc), verifies its checksum, and installs cleanly (`--uninstall`
removes it):

```sh
curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
```

**Direct downloads:**
[Linux x86-64 binary](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64) ·
[Static CPU binary](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64-static) ·
[`.deb` / `.rpm` & checksums](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0) ·
[Windows x64](docs/install.md#windows-x64) ·
[Install guide](docs/install.md) ·
[Build from source](docs/build.md)

### First run

```sh
fulgur dataset.csv                   # writes dataset.csv.fg (original kept)
fulgur -d -o out.csv dataset.csv.fg  # restores byte-for-byte on any CPU
fulgur -a -o backup.tar.fg logs/     # checksummed directory archive
tar -I fulgur -cf snap.tar.fg src/   # drop-in GNU tar filter
```

## Performance

Measured on a 16-core Ryzen 9 5900XT and RTX 4070 Ti SUPER (CUDA 13.5) on
tmpfs, with multithreaded CPU peers at full thread count where supported
(`-T0` / `-j 32`) and every restored file byte-verified outside timers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-frontier-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-frontier-light.svg">
  <img alt="1 GB of Wikipedia (enwik9): archive size vs. compression speed" src="assets/performance-frontier-light.svg" width="100%">
</picture>

On `enwik9` (1.00 GB), cold `auto` High already beats `zstd -3` in both size
and speed (274 MB in 0.53 s, restoring on plain CPU in 0.44 s), while a warm
GPU session finishes in 0.28 s (3.52 GB/s). Archival Extreme reaches 164 MB on
`enwik9` and 438.0 MB across our 5.46 GB archival suite (82.9 MB smaller than
`bzip3 -b 256` and GPU `bsc`, 93–115 MB smaller than `xz -9e`, `7z -mx=9`, and
`zstd --ultra -22` at 13×–61× their speed, restoring at 337 MB/s on CPU or
362 MB/s with GPU inverse BWT); `bsc -G` encodes faster, `xz -9e` wins
`linux-6.12.tar`, and `xz`/`7z`/`zstd` restore faster on CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-cli-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-cli-hero-light.svg">
  <img alt="Everyday CLI across 18 production files (10.37 GB)" src="assets/performance-cli-hero-light.svg" width="100%">
</picture>

Across 18 real-world production files (10.37 GB), warm Fast hits 4.03 GB/s at
37.6% stored, and default High reaches 3.19 GB/s while saving 444 MB over
`zstd -3`. Across our 33-file multi-category suite (4.60 GB), warm High is
smaller than `zstd -3` in all 14 categories at 2.74 GB/s aggregate, while very
small files remain faster on CPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-gpu-sdk-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-gpu-sdk-light.svg">
  <img alt="Batched CUDA device memory vs. nvCOMP 6.1" src="assets/performance-gpu-sdk-light.svg" width="100%">
</picture>

In batched device memory with zero temporary workspace VRAM, `FG_LZ` reaches
17.8 GB/s encode and 49.8 GB/s decode at 64 KiB (14.0 and 27.0 GB/s at 256 KiB)
while every chunk stays a checksummed, CPU-decodable `.fg` frame (`nvCOMP Snappy`
decodes faster without per-chunk checksums). On host buffers (3.54 GB, PCIe
included, with SDK CPU fallback on one incompressible PBF file), High
(4.57 / 9.76 GB/s, 60.8%) and Fast (6.31 / 9.64 GB/s, 64.1%) beat every tested
`nvCOMP 6.1` preset on size and both speeds.

[Full benchmark tables & methodology](docs/performance.md) ·
[Benchmark your own data (`fulgur bench`)](docs/benchmark.md) ·
[Raw JSON trials](bench/public/)

## Features

- **GPU compression, portable CPU restore.** Accelerate encoding on NVIDIA GPUs
  (Turing through Blackwell, no CUDA Toolkit required at runtime) and decompress
  byte-for-byte on plain x86-64 or ARM64 CPUs, including zero-dependency static
  Linux binaries.
- **Zero-flag speed across file sizes.** Small inputs stay on CPU, cold large
  files race CPU while warming the GPU, and Linux and Windows CUDA hosts
  automatically reuse a lightweight per-user GPU session that trims VRAM after
  5 s and exits after 60 s idle (auto-suppressed in CI, Kubernetes, and SLURM).
- **Drop-in Unix workflow.** Stream over stdin/stdout or `tar -I fulgur`, pack
  checksummed directory trees (`-a`), compress recursive batches (`-r`), create
  self-extracting archives (`--sfx`), copy single-file permissions and
  timestamps on restore, and emit machine-readable `--jsonl` progress.
- **Verified durability by default.** CLI archives default to an XXH3-128 stream
  checksum; pass `--verify` to decode-check before publishing, or `--rm` to
  verify, fsync, and check file identity before removing sources.
- **Built for shared servers and containers.** Cap threads (`-T`, honoring
  cgroup v2/v1 CPU quotas and affinity), RAM (`--memlimit`), and GPU memory
  (`--vram-limit`), with worker stack frames under 32 KiB for Alpine/musl.
- **Built-in self-benchmarking.** Run `fulgur bench --full` for a ~1-minute
  shareable report across six representative workloads (CPU and GPU), or
  `fulgur bench --compare zstd,lz4,xz ./data/` on your own files.
- **Embeddable SDKs and long-term recovery.** Link a zero-CUDA C library, launch
  zero-workspace batched VRAM kernels on your own `cudaStream_t`, stream from
  Python/NumPy/PyTorch/CuPy, and rely on permanent backward decoding backed by a
  standalone 3-file C++20 rescue decoder.

## Presets

- **`high`** *(default)* — Everyday compression: smaller than `zstd -3` across
  both real-world suites, multi-GB/s on GPU, fast portable CPU restore.
- **`fast`** — Peak everyday throughput (4.03 GB/s warm GPU on the 18-file
  suite) while staying smaller than `zstd -3`.
- **`extreme`** — Archival storage via GPU BWT and exact filter selection
  (`FBW v56`), with portable multi-core CPU restore and optional GPU inverse
  BWT on `>= 32 MiB` archives.

Pass `-l lz` (`FG_LZ`) for low-VRAM streaming or zero-workspace batched GPU
buffers. [CLI reference](docs/usage.md)

## How it works

**GPU matching, CPU-parallel entropy.** Fast GPU compressors usually trade away
compression ratio to keep threads independent. Fulgur splits inputs into
256 KiB slices so warps can search for long matches and parse tokens
cooperatively, picks per-block literal and offset encodings from lightweight
sample statistics, and packs symbols into a 32-lane interleaved rANS stream.
That interleaved layout maps directly onto multi-core x86-64 and ARM64 NEON
CPUs on decode ([`v16_encoder.cuh`](src/v16_encoder.cuh),
[`v16_cpu_decoder.h`](src/v16_cpu_decoder.h)).

**1 GiB GPU BWT with parallel CPU or GPU restore.** For archival compression,
`extreme` runs the Burrows–Wheeler transform on blocks up to 1 GiB directly on
the GPU, uses stratified exact BWT+Joint scoring to pick member-trained word
tables, striped tabular/numeric transforms, or byte-plane gathers, and finishes
with a cache-aligned joint context mixer. Embedded self-synchronizing
checkpoints let plain CPUs invert 1 GiB blocks across all cores, while CUDA
builds can accelerate inverse BWT on the GPU for `>= 32 MiB` archives
([`fbw_encoder.h`](src/fbw_encoder.h), [`bwt_inverse.h`](src/bwt_inverse.h),
[`fbw_unbwt.cuh`](src/fbw_unbwt.cuh)).

**Hiding CUDA's cold start.** Initializing CUDA takes ~128 ms on our test host,
long enough to make small-file CLIs feel sluggish. On cold runs, Fulgur begins
compressing on the CPU immediately while warming the GPU in the background,
handing off mid-stream only when the input is large enough to win
([`hybrid.h`](src/hybrid.h)). On Linux and Windows CUDA hosts, a lightweight
per-user session stays warm between commands with zero flags, trims VRAM after
5 s, and exits cleanly after 60 s idle (`fulgur gpu status|stop` or
`--no-gpu-session`).

**Zero-workspace batched VRAM.** In the batched CUDA API, Fulgur compresses and
decompresses caller-owned device pointer arrays in a single kernel launch per
operation on your `cudaStream_t` with 0 B of temporary VRAM (using
`FG_CUDA_BATCH_LZ_ONLY` on decode), producing standalone `.fg` frames readable
on either GPU or CPU ([`gpu.cu`](src/gpu.cu)).

[Format specification](docs/format.md)

## C, CUDA, and Python

Link via CMake (`Fulgur::fulgur`) or `pkg-config` (`fulgur` / `fulgur-cuda`).
The portable CPU library has no CUDA dependency and keeps worker stack frames
under 32 KiB for Alpine/musl.

- **C Host & Streaming API** ([`include/fulgur.h`](include/fulgur.h)) —
  Single-buffer, batched, and callback streaming; allocation-free frame
  inspection; thread, RAM, and VRAM caps; thread-local structured diagnostics
  (`fg_get_last_error`).
- **CUDA Device & Batched API** ([`include/fulgur_cuda.h`](include/fulgur_cuda.h)) —
  Whole-buffer and pointer-array batched VRAM calls on caller-owned
  `cudaStream_t` queues ([`examples/cuda/roundtrip.c`](examples/cuda/roundtrip.c)).
- **Python bindings** ([`bindings/python/`](bindings/python/README.md)) —
  Typed CPython extension (`py.typed`), `fulgur.open()` streaming, NumPy
  buffers, and zero-copy CuPy/PyTorch CUDA tensors:

```python
import fulgur as fg

with fg.open("events.jsonl.fg", "wt", level="high", checked=True) as f:
    f.write('{"event": "ready"}\n')

with fg.CudaEncoder("lz") as enc, fg.CudaDecoder() as dec:
    sizes = enc.compress_batch_into(gpu_srcs, gpu_dsts, stream=stream_ptr)
    dec.decompress_batch_into([d[:n] for d, n in zip(gpu_dsts, sizes)], gpu_outs, stream=stream_ptr, lz_only=True)
```

[SDK quick start](docs/build.md#sdk-quick-start) ·
[Python guide](bindings/python/README.md) ·
[Compatibility & ABI policy](docs/compatibility.md)

## Long-term recovery

- **Permanent backward decoding** ([`docs/format.md`](docs/format.md)) — Newer
  readers decode every prior `FULG`, `FBW`, `FGIC`, and `FGAR` format version.
- **Standalone rescue decoder** ([`rescue/`](rescue/README.md)) — Three files,
  zero external dependencies:
  `g++ -std=c++20 -O2 -pthread rescue/fulgur_rescue.cpp -o fulgur-rescue`
- **Compatibility fixtures** ([`tests/fixtures/`](tests/fixtures/README.md)) —
  25 SHA-256-pinned archives verified in CTest against both `libfulgur` and
  `fulgur-rescue`.

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
