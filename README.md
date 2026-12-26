# ![Fulgur](assets/fulgur-masthead.svg)

**Compress on an NVIDIA GPU. Decompress on any CPU.**

Fulgur is a lossless compressor for files, pipes, directories, and CUDA device
memory — shipped as a standalone CLI, a C/CUDA SDK, and zero-dependency Python
bindings. Every `.fg` archive written on a GPU restores byte-for-byte on any
CPU (x86-64 or ARM64 NEON) with no CUDA or NVIDIA driver, and ships with a
3-file standalone C++20 rescue decoder.

[Install](#install) · [Quick start](#quick-start) · [Performance](#performance) ·
[How it works](#how-it-works) · [C, CUDA, and Python](#c-cuda-and-python) ·
[Format & recovery](#format-and-recovery)

---

- **Everyday speed (`enwik9`, 1.00 GB):** Cold **High** finishes in **0.481 s**
  encode / **0.438 s** CPU restore — matching `lz4 -1` (`0.485 / 0.447 s`,
  overlapping ranges) at **nearly half the size** (**273.6 MB** vs 506.3 MB)
  and **1.70× faster CPU restore than `zstd -3`**. With a warm GPU session,
  `enwik9` compresses in **0.284 s (3.52 GB/s)**.
- **Archival density (5.46 GB across 4 real files):** **Extreme** packs
  `enwik9`, `HDFS.log`, `linux-6.12.tar`, and `ghcn-2020.csv` into **437.5 MB
  (8.02%)** — **83.4 MB smaller** than `bzip3 -b 256` and **83.5 MB smaller**
  than GPU `bsc -b128 -e2 -G`, and **145–156 MB smaller** than `xz -6` and
  `zstd -19`. On `ghcn-2020.csv` (1.33 GB), Extreme hits **67.6 MB (5.07%,
  19.7×)** — **31% smaller than `xz -6`** at 4× the encode speed.
- **Direct CUDA & batched device memory vs `nvCOMP 6.1`:** On host buffers
  (3.54 GB, PCIe included), **High** (**4.57 / 9.80 GB/s**, 60.78%) beats
  every `nvCOMP 6.1` preset on size and both speeds. In VRAM, **Fast** matches
  `nvCOMP LZ4` density (**77.18%** vs 77.43%, within 0.5% parity with smaller
  observed bytes) at **1.75× encode** (**8.96 GB/s**) and **37.35 GB/s**
  decode. With the zero-temp-VRAM batched device API (`fg_cuda_compress_batch`),
  **Fast** matches `nvCOMP LZ4` density at **64 KiB** (**78.17%** vs 78.33%)
  while running **1.46× faster encode** (**9.34** vs 6.38 GB/s) and **1.32×
  faster decode** (**48.79** vs 37.03 GB/s), and **2.58× / 2.45× faster at
  256 KiB**.

[![enwik9 archive size, encode speed, and CPU restore speed](assets/performance-enwik9.svg)](docs/performance.md#large-text-compression-benchmark)

## Install

Direct Linux x86-64 executables:
[**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64-cuda) (NVIDIA SM 7.5+ GPU + CPU fallback, glibc 2.34+) ·
[**Static CPU executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64-static) (zero dependencies, works on Alpine/musl) ·
[**SHA256SUMS**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/SHA256SUMS) ·
[**All release assets**](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0)

Each command downloads the artifact and single aggregate `SHA256SUMS`, verifies
the exact digest, and installs `fulgur`:

**NVIDIA GPU + CPU fallback** (`~/.local/bin/fulgur`, no CUDA Toolkit required):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64-cuda -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-linux-x86_64-cuda)" SHA256SUMS && install -Dm755 fulgur-linux-x86_64-cuda "$HOME/.local/bin/fulgur"
```

**Static CPU binary** (`~/.local/bin/fulgur`, any Linux x86-64 including Alpine):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64-static -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-linux-x86_64-static)" SHA256SUMS && install -Dm755 fulgur-linux-x86_64-static "$HOME/.local/bin/fulgur"
```

**Debian / Ubuntu** (`.deb` — substitute `fulgur_0.1.0-1_amd64.deb` for CPU-only):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-cuda_0.1.0-1_amd64.deb -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-cuda_0.1.0-1_amd64.deb)" SHA256SUMS && sudo apt install ./fulgur-cuda_0.1.0-1_amd64.deb
```

**Fedora / Rocky Linux** (`.rpm` — substitute `fulgur-0.1.0-1.x86_64.rpm` for CPU-only):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-cuda-0.1.0-1.x86_64.rpm -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-cuda-0.1.0-1.x86_64.rpm)" SHA256SUMS && sudo dnf install ./fulgur-cuda-0.1.0-1.x86_64.rpm
```

<details>
<summary>All downloads: Arch AUR, Homebrew, SDK tarballs, source archive, SBOM, notices, and LGPL relink kit</summary>

- **Arch Linux AUR recipes** ([`release/arch/`](release/arch/README.md)): `fulgur` (CPU source + `libfulgur.so`), `fulgur-bin` (CPU prebuilt), `fulgur-cuda` (CUDA + BWT source), `fulgur-cuda-bin` (CUDA prebuilt).
- **Homebrew formula template** ([`release/homebrew/fulgur.rb`](release/homebrew/fulgur.rb)): CPU source build template for Apple Silicon, Intel macOS, and Linux (populated with the published tarball SHA-256 on release cutover).
- **Debian / Ubuntu**: [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur_0.1.0-1_amd64.deb) · [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-cuda_0.1.0-1_amd64.deb) · [CPU SDK `libfulgur-dev`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/libfulgur-dev_0.1.0-1_amd64.deb)
- **Fedora / Rocky Linux**: [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-0.1.0-1.x86_64.rpm) · [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-cuda-0.1.0-1.x86_64.rpm) · [CPU SDK `fulgur-devel`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-devel-0.1.0-1.x86_64.rpm)
- **Portable tarballs (with `install.sh`, man page, shell completions)**: [CUDA runtime](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-linux-x86_64-cuda.tar.gz) · [CPU CLI + C SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-linux-x86_64-cpu-sdk.tar.gz) · [CUDA CLI + C/CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-linux-x86_64-cuda-sdk.tar.gz)
- **Source, provenance & compliance**: [Source tarball](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-0.1.0.tar.gz) · [CycloneDX 1.5 SBOM](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-sbom.cdx.json) · [Consolidated notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-linux-NOTICES.txt) · [Static glibc LGPL relink kit](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-linux-relink.tar.gz)

</details>

[Full install & hardware compatibility matrix](docs/install.md) · [Build from source (Linux, macOS, Windows)](docs/build.md)

## Quick start

```sh
fulgur dataset.csv                             # writes dataset.csv.fg (original kept)
fulgur -d -o restored.csv dataset.csv.fg       # exact restore on any CPU
fulgur -l extreme archive.tar                  # archival BWT+CM density (restores on CPU)
fulgur -a -o backup.tar.fg logs/               # pack a directory into a checksummed tar.fg
tar -I fulgur -cf snapshot.tar.fg src/         # drop-in GNU tar filter
fulgur -a --sfx -o release.run ./app/          # checksummed self-extracting executable
fulgur bench --compare zstd,lz4,xz ./data/     # byte-verified benchmark on your own files
```

Every output carries an XXH3-128 whole-stream checksum (`FGIC`) and preserves
single-file permissions and timestamps across compression and restoration.
`--rm` verifies full readback and fsyncs before removing a compressed source
file (and refuses symbolic links); `--sync` enables fsync durability on any
run. Resource controls (`-T`/`--threads` with automatic Linux cgroup/affinity
detection, `--memlimit`, `--vram-limit`) keep shared servers and containers
predictable. On Linux, CUDA builds reuse a per-user GPU session automatically
across interactive commands (trimming at 5 s, exiting at 60 s, suppressed
automatically in CI/Kubernetes/SLURM; inspect with `fulgur gpu status` or opt
out with `--no-gpu-session`).
[CLI reference](docs/usage.md) · [Built-in benchmark](docs/benchmark.md)

## Performance

Measured on Linux (Ryzen 9 5900XT 16C/32T, RTX 4070 Ti SUPER, CUDA 13.5) with
files on tmpfs and byte-exact verification on every restored output. All
multi-threaded peers use all CPU threads (`-T0` / `-j 32` / OpenMP).

### Everyday CLI

- **Unseen 33-file holdout (4.60 GB, 14 categories):** Warm High `auto` stores
  **56.90%** (smaller than `zstd -3 -T0` in **14/14 categories**, −196.3 MB)
  at **2,844 MB/s** (**2.38×** `zstd -3 -T0`, **1.59×** `lz4 -1 -T0`, parity
  with forced CUDA at 2,843 MB/s). Cold `auto` averages **1,038 MB/s**
  (`57.62%`) across isolated cold processes.
- **18 production files (10.37 GB — ML weights, OCI rootfs, logs, kernel, firmware):**
  Warm High `auto` saves **443.7 MB** vs `zstd -3 -T0` (**36.43%** vs 40.71%)
  at **3,295 MB/s** (**2.05×** `zstd -3`, **1.63×** `lz4 -1`) with **1.30×**
  faster CPU restore. Even cold `auto` (**1,763 MB/s**) beats `zstd -3 -T0`
  (`1,607 MB/s`) while saving 416.0 MB.
- **Realistic 6-command workflow (528.7 MB, zero flags):** Cold→warm finishes
  in **394 ms** (`28.79%`) vs `zstd -3 -T0` at `536 ms` (`35.44%`); warm
  repeats hit **170 ms (3.10 GB/s)** — **1.77× faster than `lz4 -1`** at half
  the archive size.

[![Realistic 6-command CLI workflow](assets/performance-daemonless.svg)](docs/performance.md#single-file-cli-corpora)

### Archival BWT vs `bsc`, `bzip3`, `xz`, and `zstd -19`

Across 5.46 GB of real-world archival data (`enwik9`, `HDFS.log`,
`linux-6.12.tar`, `ghcn-2020.csv`), **Fulgur Extreme (CUDA)** writes the
smallest aggregate (**437.5 MB / 8.02%**) at **228 MB/s** encode and
**319 MB/s** CPU restore — **83.4 MB smaller** than `bzip3 -b 256 -j 32`
(at 3.4× encode / 4.0× decode speed), **83.5 MB smaller** than GPU
`bsc -b128 -e2 -G`, and **145–156 MB smaller** than `xz -6 -T0` and
`zstd -19 -T0`.

- `enwik9` (1.00 GB): **164.0 MB (16.40%)** — smallest tested (−11.2 MB vs `bzip3`, −69.4 MB vs `xz -6`)
- `HDFS.log` (1.58 GB): **62.8 MB (3.98%)** @ **408 / 522 MB/s** — smallest tested (−18.0 MB vs `bsc`)
- `ghcn-2020.csv` (1.33 GB): **67.6 MB (5.07%)** @ **251 / 357 MB/s** — **−30.4 MB (−31%) smaller than `xz -6`** and **−50.6 MB (−43%) smaller than `bsc`/`bzip3`**
- `linux-6.12.tar` (1.55 GB): **143.1 MB (9.25%)** — beats `xz -6` (150.9 MB) and `zstd -19` (152.5 MB); GPU `bsc -b128 -e2 -G` leads slightly at 141.8 MB

Trade-offs: GPU `bsc -b128 -e2 -G` encodes and decodes faster (`457 / 437
MB/s`), and `xz -6` / `zstd -19` restore faster on CPU (`1.6–1.9 GB/s`).

[![Archival BWT and LZMA2 comparison across 5.46 GB](assets/performance-bwt.svg)](docs/performance.md#archival-bwt-comparison)

### CUDA SDK & Batched Device API vs `nvCOMP 6.1`

- **Host buffers (15 files, 3.54 GB, PCIe included):** High stores **60.78%**
  at **4.57 GB/s** encode and **9.80 GB/s** SDK restore (496 MiB peak tracked
  device allocations, 131 ms median init) — smaller and faster in both
  directions than `nvCOMP Zstd-256k` (`1.77 / 5.85 GB/s`, 69.51%),
  `GDeflate 1` (`2.55 / 6.41 GB/s`, 76.29%), and `LZ4` (`2.84 / 6.44 GB/s`,
  80.96%).
- **VRAM-resident whole buffers (7 samples, 734 MB, zero host copies):** High
  encodes at **5.14 GB/s** and decodes at **20.10 GB/s** at **52.85%** stored.
  Fast matches `nvCOMP LZ4` density (**77.18%** vs 77.43%, within the 0.5%
  parity band with smaller observed bytes) at **8.96 GB/s** encode (**1.75×**
  LZ4) and **37.35 GB/s** decode (`nvCOMP LZ4` decodes at 39.23 GB/s without
  per-tile checksums).
- **Batched device pointer arrays (`fg_cuda_compress_batch` / `decompress_batch`, 394.7 MB / 376.4 MiB across 6 files, 0 B temp VRAM):**
  At **64 KiB**, Fast matches `nvCOMP LZ4` density (**78.17%** vs 78.33%,
  smaller observed archive) while running **1.46× faster encode** (**9.34** vs
  6.38 GB/s) and **1.32× faster decode** (**48.79** vs 37.03 GB/s). At **256 KiB**,
  Fast runs **2.58× faster encode** (**6.81** vs 2.64 GB/s) and **2.45× faster
  decode** (**27.33** vs 11.16 GB/s).

[![Batched CUDA Device API vs nvCOMP 6.1](assets/performance-batch.svg)](docs/performance.md#batched-device-buffers)

[Full tables, methodology, and losing cases](docs/performance.md) · [Raw trials & chart generator](bench/public/)

## How it works

Two clean compression pipelines sit behind one CLI and C ABI:

- **High / Balanced / Fast (`FULG`):** GPU-parallel LZ matching and optimal
  cover parsing ([`cover_parse.cuh`](src/cover_parse.cuh),
  [`wavefront_parse.cuh`](src/wavefront_parse.cuh)) feed 32-lane striped rANS
  superblocks ([`v16_encoder.cuh`](src/v16_encoder.cuh)). Restores run on up to
  16 CPU workers (SSE2 on x86-64, NEON on ARM64;
  [`v16_cpu_decoder.h`](src/v16_cpu_decoder.h)) or in VRAM via 64-way parallel
  speculative scanning and warp-parallel pointer-jumping match resolution
  ([`cuda_high_decoder.cuh`](src/cuda_high_decoder.cuh),
  [`warp_restore.cuh`](src/warp_restore.cuh)). Cold CLI files start on CPU and
  hand off mid-stream to GPU inside the same wire format
  ([`cpu_encoder_v19.cpp`](src/cpu_encoder_v19.cpp), [`hybrid.h`](src/hybrid.h)).
- **Extreme (`FBW v56`):** Reversible structured filters (column/stripe LZP,
  word dictionaries, BCJ, delta/PCM; [`filters55.h`](src/filters55.h)) feed
  GPU BWT via `libcubwt` ([`fbw.cu`](src/fbw.cu)) and adaptive joint range
  coding ([`joint.h`](src/joint.h)), restoring on up to 32 CPU threads through
  [`bwt_inverse.h`](src/bwt_inverse.h).

## C, CUDA, and Python

Link from C or C++ via CMake (`Fulgur::fulgur`) or `pkg-config` (`fulgur` /
`fulgur-cuda`). The software library builds with zero CUDA dependencies and
keeps thread stack frames under 32 KiB for musl/Alpine and small-stack workers.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

- **Host buffers, batches, streaming & diagnostics** ([`include/fulgur.h`](include/fulgur.h)) —
  Single-buffer, batched (`fg_compress_batch`), callback streaming,
  allocation-free inspection (`fg_inspect`), resource limits
  (`fg_set_thread_limit`, `fg_set_decode_memory_limit`, `fg_set_vram_limit`),
  and structured thread-local errors (`fg_get_last_error`).
- **Zero-copy & batched CUDA device SDK** ([`include/fulgur_cuda.h`](include/fulgur_cuda.h)) —
  Whole-buffer (`fg_cuda_compress`) and pointer-array batched
  (`fg_cuda_compress_batch` / `fg_cuda_decompress_batch`) VRAM operations on
  caller-owned `cudaStream_t` queues ([`examples/cuda/roundtrip.c`](examples/cuda/roundtrip.c)).
- **Python bindings** ([`bindings/python/`](bindings/python/README.md)) —
  Zero-dependency CPython extension with typed stubs (`py.typed`), `fulgur.open()`
  binary/text streaming, NumPy buffers, parallel batches, and zero-copy
  CuPy/PyTorch tensors (`compress_into` and `compress_batch_into`):

```python
import fulgur as fg

with fg.open("events.jsonl.fg", "wt", level="high", checked=True) as f:
    f.write('{"event": "ready"}\n')

with fg.CudaEncoder("fast") as enc, fg.CudaDecoder() as dec:
    sizes = enc.compress_batch_into(gpu_srcs, gpu_dsts, stream=stream_ptr)
    dec.decompress_batch_into([d[:n] for d, n in zip(gpu_dsts, sizes)], gpu_outs, stream=stream_ptr, fast_only=True)
```

[C SDK quick start](docs/build.md#sdk-quick-start) · [Stream example](examples/stream/stream.c) · [Python guide](bindings/python/README.md) · [Compatibility & ABI policy](docs/compatibility.md)

## Format and recovery

- **Complete wire specification & policy** ([`docs/format.md`](docs/format.md),
  [`docs/compatibility.md`](docs/compatibility.md)) — Full version matrix
  (`FULG` v1–v19, `FBW` v51–v56, `FGIC`, `FGAR`). Newer readers decode all
  earlier archives; `0.1.0` adds zero breaking wire changes over `0.1.0-rc.*`.
- **Standalone rescue decoder** ([`rescue/`](rescue/README.md)) — Three files,
  zero dependencies (no CMake, no CUDA, no libarchive). Recovers files, pipes,
  and raw `.tar` streams:

```sh
g++ -std=c++20 -O2 -pthread rescue/fulgur_rescue.cpp -o fulgur-rescue
```

- **25 SHA-256-pinned compatibility fixtures** ([`tests/fixtures/`](tests/fixtures/README.md)) —
  Verified against both the library and the standalone rescue decoder in CTest.

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
