# ![Fulgur](assets/fulgur-masthead.svg)

**Compress on an NVIDIA GPU. Decompress on any CPU.**

Fulgur is a lossless compressor for Linux files, pipes, directories, and CUDA
device memory — shipped as a standalone CLI, a C/CUDA SDK, and zero-dependency
Python bindings. Every `.fg` archive written on a GPU restores byte-for-byte on
any CPU with no CUDA or NVIDIA driver, and ships with a 3-file standalone C++20
rescue decoder.

[Install](#install) · [Quick start](#quick-start) · [Performance](#performance) ·
[How it works](#how-it-works) · [C, CUDA, and Python](#c-cuda-and-python) ·
[Format & recovery](#format-and-recovery)

---

On 1 GB of Wikipedia (`enwik9`), **High** matches `lz4 -1` cold (**0.51 s**) and
hits **3.5 GB/s** (**0.29 s**) with a warm GPU session — at **half LZ4's size**
(**272 MB** vs 506 MB) while decompressing **1.6× faster on CPU than `zstd -3`**.
For archival density, **Extreme** packs `enwik9` into **164.0 MB (16.4%)** —
smaller than `bzip3 -b 256` (175.2 MB, at 4× the speed), GPU `bsc -b128 -e2 -G`
(180.2 MB), `xz -6` (233.4 MB), and `zstd -19` (235.3 MB).

[![enwik9 archive size, encode speed, and CPU restore speed](assets/performance-enwik9.svg)](docs/performance.md#large-text-compression-benchmark)

## Install

Direct Linux x86-64 executables:
[**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-linux-x86_64-cuda) (NVIDIA SM 7.5+ GPU + CPU fallback, glibc 2.34+) ·
[**Static CPU executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-linux-x86_64-static) (zero dependencies, works on Alpine/musl) ·
[**SHA256SUMS**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS) ·
[**All 15 release assets**](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0-rc.4)

Each one-liner below downloads the binary and aggregate `SHA256SUMS`, verifies
the exact digest, and installs `fulgur`:

**NVIDIA GPU + CPU fallback** (`~/.local/bin/fulgur`, no CUDA Toolkit required):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-linux-x86_64-cuda -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-linux-x86_64-cuda)" SHA256SUMS && install -Dm755 fulgur-linux-x86_64-cuda "$HOME/.local/bin/fulgur"
```

**Static CPU binary** (`~/.local/bin/fulgur`, any Linux x86-64 including Alpine):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-linux-x86_64-static -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-linux-x86_64-static)" SHA256SUMS && install -Dm755 fulgur-linux-x86_64-static "$HOME/.local/bin/fulgur"
```

**Debian / Ubuntu** (`.deb` — substitute `fulgur_0.1.0-rc.4-1_amd64.deb` for CPU-only):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-cuda_0.1.0-rc.4-1_amd64.deb -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-cuda_0.1.0-rc.4-1_amd64.deb)" SHA256SUMS && sudo apt install ./fulgur-cuda_0.1.0-rc.4-1_amd64.deb
```

**Fedora / Rocky Linux** (`.rpm` — substitute `fulgur-0.1.0-rc.4-1.x86_64.rpm` for CPU-only):

```sh
curl -fsSLO https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm -O https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/SHA256SUMS && grep -Fx -- "$(sha256sum -- fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm)" SHA256SUMS && sudo dnf install ./fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm
```

<details>
<summary>All downloads: Arch AUR recipes, SDK tarballs, source archive, notices, and LGPL relink kit</summary>

- **Arch Linux AUR recipes** ([`release/arch/`](release/arch/README.md)): `fulgur` (CPU source + `libfulgur.so`), `fulgur-bin` (CPU prebuilt), `fulgur-cuda` (CUDA + BWT source), `fulgur-cuda-bin` (CUDA prebuilt).
- **Debian / Ubuntu**: [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur_0.1.0-rc.4-1_amd64.deb) · [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-cuda_0.1.0-rc.4-1_amd64.deb) · [CPU SDK `libfulgur-dev`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/libfulgur-dev_0.1.0-rc.4-1_amd64.deb)
- **Fedora / Rocky Linux**: [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-0.1.0-rc.4-1.x86_64.rpm) · [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-cuda-0.1.0-rc.4-1.x86_64.rpm) · [CPU SDK `fulgur-devel`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-devel-0.1.0-rc.4-1.x86_64.rpm)
- **Portable tarballs (with `install.sh`, man page, shell completions)**: [CUDA runtime](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/Fulgur-0.1.0-rc.4-linux-x86_64-cuda.tar.gz) · [CPU CLI + C SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/Fulgur-0.1.0-rc.4-linux-x86_64-cpu-sdk.tar.gz) · [CUDA CLI + C/CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/Fulgur-0.1.0-rc.4-linux-x86_64-cuda-sdk.tar.gz)
- **Source & compliance**: [Source tarball](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/fulgur-0.1.0-rc.4.tar.gz) · [Consolidated notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/Fulgur-0.1.0-rc.4-linux-NOTICES.txt) · [Static glibc LGPL relink kit](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-rc.4/Fulgur-0.1.0-rc.4-linux-relink.tar.gz)

</details>

[Full install & hardware compatibility matrix](docs/install.md) · [Build from source (Linux & Windows)](docs/build.md)

## Quick start

```sh
fulgur dataset.csv                             # writes dataset.csv.fg (original kept)
fulgur -d -o restored.csv dataset.csv.fg       # exact restore on any CPU
fulgur -l extreme archive.tar                  # archival BWT+CM density (restores on CPU)
fulgur -a -o backup.tar.fg logs/               # pack a directory into a checksummed tar.fg
fulgur -a --sfx -o release.run ./app/          # checksummed self-extracting executable
fulgur bench --compare zstd,lz4,xz ./data/     # byte-verified benchmark on your own files
```

Every output carries an XXH3-128 whole-stream checksum (`FGIC`) and preserves
single-file permissions and timestamps across compression and restoration.
`--rm` verifies full readback before removing a compressed source file and
refuses symbolic links. On Linux, CUDA builds keep a per-user GPU session warm
automatically across commands (trimming idle workspaces at 5 s and exiting at
60 s; inspect with `fulgur gpu status` or opt out with `--no-gpu-session`).
[CLI reference](docs/usage.md) · [Built-in benchmark](docs/benchmark.md)

## Performance

Measured on Linux (Ryzen 9 5900XT, 16 cores / 32 threads, RTX 4070 Ti SUPER,
CUDA 13.5) with files on tmpfs and byte-exact verification on every restored
output. All multi-threaded peers use all CPU threads (`-T0` / `-j 32` / OpenMP).

### Everyday CLI

- **Unseen 33-file holdout (4.60 GB, 14 categories):** With a warm session,
  High `auto` stores **56.90%** (12 category size wins, 2 ties within 0.5%,
  0 losses vs `zstd -3 -T0`) at **2,673 MB/s** (**1.99×** faster than
  `zstd -3 -T0`, parity with forced CUDA at 2,678 MB/s). Cold `auto` averages
  **1,016 MB/s** (`57.66%`) across single-file cold starts.
- **18 production files (10.37 GB — ML weights, OCI rootfs, logs, kernel, firmware):**
  Warm High `auto` saves **443.7 MB** vs `zstd -3 -T0` (**36.43%** vs 40.71%)
  at **3,028 MB/s** (**1.72×** faster) with **1.43×** faster CPU restore.
- **Realistic 6-command workflow (528.7 MB, zero flags):** Cold→warm finishes
  in **374 ms** (`28.79%`) vs `zstd -3 -T0` at `407 ms` (`35.44%`); warm
  repeats hit **169 ms (3.12 GB/s)** — **1.71× faster than `lz4 -1`** at half
  the archive size.

[![Realistic 6-command CLI workflow](assets/performance-daemonless.svg)](docs/performance.md#single-file-cli-corpora)

### Archival BWT vs `bsc`, `bzip3`, `xz`, and `zstd -19`

Across 5.46 GB of real-world archival data (`enwik9`, `HDFS.log`,
`linux-6.12.tar`, `ghcn-2020.csv`), **Fulgur Extreme (CUDA)** writes the
smallest aggregate (**491.1 MB / 9.00%**) at **251 MB/s** encode and
**289 MB/s** CPU restore — **30 MB smaller** than both `bzip3 -b 256 -j 32`
(3.6× encode / 3.3× decode speed) and GPU `bsc -b128 -e2 -G`, and **92–102 MB
smaller** than `xz -6 -T0` and `zstd -19 -T0`. On `HDFS.log` (1.58 GB),
Extreme reaches **3.98% (62.8 MB)** at **496 / 538 MB/s**.

Trade-offs: GPU `bsc -b128 -e2 -G` is faster (`433 / 472 MB/s`), `xz -6` and
`zstd -19` restore faster on CPU (`1.7–1.9 GB/s`), and LZMA2 (`xz -6`, `7.35%`)
still leads repeating-column tabular CSV (`ghcn-2020.csv`).

[![Archival BWT and LZMA2 comparison across 5.46 GB](assets/performance-bwt.svg)](docs/performance.md#archival-bwt-comparison)

### CUDA SDK vs nvCOMP 6.1

- **Host memory (15 files, 3.54 GB, PCIe transfers included):** High stores
  **60.78%** at **4.48 GB/s** encode and **9.58 GB/s** SDK restore (496 MiB
  peak tracked device allocations, 133 ms median init) — smaller and faster in
  both directions than nvCOMP Zstd-256k (**1.71 / 5.83 GB/s**, 69.51%) and
  nvCOMP LZ4 (**2.79 / 6.46 GB/s**, 80.96%).
- **VRAM-resident (7 samples, 734 MB, zero host copies):** High encodes at
  **5.00 GB/s** (matching nvCOMP LZ4 at 4.94 GB/s) and decodes at
  **17.92 GB/s** at **52.85%** stored vs LZ4's 77.43%. Fast reaches
  **11.80 GB/s** encode and **21.89 GB/s** decode; nvCOMP LZ4 leads pure VRAM
  decode at **38.51 GB/s**.

[![Host SDK, VRAM device buffers, and CLI overview](assets/performance-overview.svg)](docs/performance.md)

CLI benchmarks used native 0.1.0-rc.4 builds; cross-checking the portable
download binaries on `enwik9` confirmed identical output bytes, 2,255 MB/s cold
CUDA encode, and 2,305 MB/s static CPU restore.
[Full tables, methodology, and losing cases](docs/performance.md) · [Raw trials & chart generator](bench/public/)

## How it works

Fulgur pairs two clean, independently documented compression pipelines behind
one CLI and C ABI:

- **High / Balanced / Fast (`FULG`):** GPU-parallel LZ matching and optimal
  cover parsing ([`cover_parse.cuh`](src/cover_parse.cuh),
  [`wavefront_parse.cuh`](src/wavefront_parse.cuh)) feed 32-lane striped rANS
  superblocks ([`v16_encoder.cuh`](src/v16_encoder.cuh)). Restores run on up to
  16 CPU workers ([`v16_cpu_decoder.h`](src/v16_cpu_decoder.h)) or in VRAM via
  warp-parallel pointer-jumping match resolution
  ([`cuda_high_decoder.cuh`](src/cuda_high_decoder.cuh),
  [`warp_restore.cuh`](src/warp_restore.cuh)). Large cold files start on CPU
  and hand off mid-stream to GPU inside the same wire format
  ([`cpu_encoder_v19.cpp`](src/cpu_encoder_v19.cpp), [`hybrid.h`](src/hybrid.h)).
- **Extreme (`FBW v56`):** Reversible structured filters
  ([`filters55.h`](src/filters55.h)) and per-block learned dictionaries feed
  GPU BWT via `libcubwt` ([`fbw.cu`](src/fbw.cu)) and adaptive joint range
  coding ([`joint.h`](src/joint.h)), restoring on CPU through
  [`bwt_inverse.h`](src/bwt_inverse.h).

## C, CUDA, and Python

Link from C or C++ via CMake (`Fulgur::fulgur`) or `pkg-config` (`fulgur` /
`fulgur-cuda`). The software library builds with zero CUDA dependencies.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

- **Host buffers, batches & streaming** ([`include/fulgur.h`](include/fulgur.h)) —
  Single-buffer, batched (`fg_compress_batch`), callback streaming, and
  allocation-free inspection (`fg_inspect`).
- **Zero-copy CUDA device SDK** ([`include/fulgur_cuda.h`](include/fulgur_cuda.h)) —
  VRAM-to-VRAM compression and decompression on caller-owned `cudaStream_t`
  queues ([`examples/cuda/roundtrip.c`](examples/cuda/roundtrip.c)).
- **Python bindings** ([`bindings/python/`](bindings/python/README.md)) —
  Zero-dependency CPython extension supporting `bytes`, NumPy, parallel
  batches, and zero-copy CuPy/PyTorch tensors via `__cuda_array_interface__`:

```python
import fulgur as fg

packed = fg.compress(data, level="high", checked=True)
assert fg.decompress(packed) == data

with fg.CudaEncoder("high") as enc, fg.CudaDecoder() as dec:
    n = enc.compress_into(gpu_src, gpu_buf, stream=stream_ptr)
    dec.decompress_into(gpu_buf[:n], gpu_out, stream=stream_ptr)
```

[C SDK quick start](docs/build.md#sdk-quick-start) · [Stream example](examples/stream/stream.c) · [Python guide](bindings/python/README.md)

## Format and recovery

- **Complete wire specification** ([`docs/format.md`](docs/format.md)) — Full
  version matrix (`FULG` v1–v19, `FBW` v51–v56, `FGIC`, `FGAR`), byte layouts,
  and coding algorithms. Newer readers decode all earlier formats.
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
