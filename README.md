# ![Fulgur](assets/fulgur-masthead.svg)

**GPU-accelerated lossless compression that restores on any CPU.**

Fulgur compresses files, streams, directories, and CUDA device memory. It uses
NVIDIA GPUs automatically when available and restores every `.fg` archive
byte-for-byte on plain x86-64 or ARM64 CPUs with no GPU or driver.

Across 18 real-world files totaling 10.37 GB on an RTX 4070 Ti SUPER and
16-core Ryzen 9, the default `high` preset cuts **10.6% (445 MB)** off
`zstd -3 -T0` while encoding **2.05× faster** with a warm GPU session
(**3.12 GB/s** vs `1.52 GB/s`), beating `zstd -3` even from a cold start
(**1.80 GB/s**), and restoring faster on plain CPU (**2.03–2.10 GB/s** vs
`1.65 GB/s`). Without a GPU, CPU-only `high` compresses smaller than
`zstd -6 -T0` and restores at **2.24 GB/s**.

For archival storage, `extreme` packs 1 GB of Wikipedia (`enwik9`) into
**163.9 MB** in **6.2 s** and restores it in **4.1 s** on GPU or **4.7 s** on
CPU, beating `bzip3 -b 256` (175.2 MB), GPU `bsc` (180.2 MB), `7z -mx=9`
(210.6 MB), `zstd --ultra -22` (213.7 MB), and `xz -9e` (214.2 MB).

## Install

### Linux x86-64 (universal GPU + CPU)

```sh
curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
```

Installs the universal binary on glibc 2.34+ systems and falls back
automatically to the static musl CPU binary on Alpine or older glibc. GPU
acceleration requires an SM 75+ NVIDIA GPU and driver branch 580+; CPU mode
needs no GPU or driver.

Direct downloads:
[`.tar.gz`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-linux-x86_64.tar.gz) ·
[`.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur_0.1.0-1_amd64.deb) ·
[`.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-0.1.0-1.x86_64.rpm) ·
[static CPU](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64-static) ·
[Windows x64 `.zip`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-windows-x64.zip) ·
[all assets & checksums](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0)

### Package managers

**Debian / Ubuntu** (signed APT repository, universal GPU + CPU):

```sh
sudo install -dm755 /etc/apt/keyrings
curl -fsSL https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/fulgur.asc | sudo gpg --dearmor -o /etc/apt/keyrings/fulgur.gpg
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/fulgur.gpg] https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/apt stable main" | sudo tee /etc/apt/sources.list.d/fulgur.list
sudo apt update && sudo apt install fulgur
```

**Fedora / RHEL 9+** (signed DNF repository, universal GPU + CPU):

```sh
printf '[fulgur]\nname=Fulgur\nbaseurl=https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/rpm/$basearch\nenabled=1\ngpgcheck=1\nrepo_gpgcheck=1\ngpgkey=https://raw.githubusercontent.com/aesxsc/fulgur-repo/gh-pages/fulgur.asc\n' | sudo tee /etc/yum.repos.d/fulgur.repo >/dev/null
sudo dnf install fulgur
```

**Homebrew** (macOS and Linux CPU source build), **Scoop** (Windows x64 GPU + CPU), and **PyPI** (Linux x86-64 CPU wheels, imported as `fulgur`):

```sh
brew install aesxsc/tap/fulgur

scoop bucket add fulgur https://github.com/aesxsc/scoop-bucket
scoop install fulgur

python -m pip install fulgur-compress
```

See [`docs/install.md`](docs/install.md) for Windows ZIP setup, Arch `PKGBUILD`,
Nix flake (`nix profile install github:aesxsc/fulgur`), pending WinGet package,
and hardware requirements, or [`docs/build.md`](docs/build.md) to build from
source.

## Usage

```sh
fulgur report.bin                                     # writes report.bin.fg, keeps original
fulgur -d --backend cpu -o restored.bin report.bin.fg # restores on plain CPU
fulgur -l extreme --verify archive.tar                # archival density with CPU readback check
fulgur -a -o backup.tar.fg logs/                      # checksummed directory archive
fulgur -x -o restored backup.tar.fg                   # verify and extract safely
tar -I fulgur -cf backup.tar.fg src/                  # GNU tar compression filter
fulgur bench --full                                   # benchmark your own machine (~1-2 min)
```

| Preset | Role | Notes |
| --- | --- | --- |
| `high` *(default)* | Everyday files, builds, backups | Strong density with fast GPU encode and CPU restore |
| `fast` | High-throughput pipelines and logs | Fastest warm CLI throughput while beating `zstd -3` on size |
| `extreme` | Archival storage | BWT, reversible prefilters, joint coding; CPU restore and GPU inverse BWT on large files |
| `lz` | VRAM-resident and batched CUDA SDKs | Peak GPU throughput; 0 B temp VRAM on batched LZ |

- **Automatic routing and GPU session:** `--backend auto` finishes small inputs
  on CPU and engages CUDA on larger workloads. After a GPU command, `fulgur`
  keeps a per-user helper alive for 60 s so follow-up commands skip CUDA
  startup (auto-disabled in CI, Kubernetes, and SLURM; disable manually with
  `--no-gpu-session` or `FULGUR_GPU_SESSION=0`).
- **Integrity and durability:** CLI archives include a whole-stream XXH3-128
  checksum (`FGIC`). Add `--verify` for readback verification, `--sync` for
  fsync durability, or `--rm` to verify and sync before removing the source.
- **Workflows and caps:** Pipes, recursive batches (`-r`), safe directory
  archives (`-a`/`-x`/`--list`), self-extracting bundles (`--sfx`),
  `--json`/`--jsonl`, and explicit `-T`, `--memlimit`, and `--vram-limit` caps.
  See [`docs/usage.md`](docs/usage.md).

## Performance

Ryzen 9 5900XT (16C/32T), RTX 4070 Ti SUPER, CUDA 13.5, tmpfs. CLI suites
byte-verify every trial outside the timers; batched CUDA and session-workflow
harnesses verify complete outputs per configuration. Full tables, trial ranges,
33-file category breakdowns, provenance notes, and reproduction commands live
in [`docs/performance.md`](docs/performance.md).

### CLI (one fresh process per file)

| 18 production files · 10.37 GB | Mode / threads | Stored | Encode | CPU restore |
| --- | --- | ---: | ---: | ---: |
| Fulgur `fast` | warm session · `auto` | **37.56%** | **3.90 GB/s** | 2.05 GB/s |
| Fulgur `high` | warm session · `auto` | **36.41%** | **3.12 GB/s** | 2.03 GB/s |
| Fulgur `high` | cold start · `auto` | 36.59% | 1.80 GB/s | 2.10 GB/s |
| Fulgur `high` | CPU · auto | 39.10% | 1.03 GB/s | 2.24 GB/s |
| `zstd -6 -T0` | CPU · `-T0` | 39.34% | 1.17 GB/s | 1.72 GB/s |
| `zstd -3 -T0` | CPU · `-T0` | 40.71% | 1.52 GB/s | 1.65 GB/s |
| `lz4 -1 -T0` | CPU · `-T0` | 52.73% | 1.94 GB/s | **2.32 GB/s** |

*Cold `auto` finishes smaller files on CPU (`FULG v10`, slightly larger and
faster to restore on CPU), whereas warm `auto` routes them to CUDA (`v19`).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-cli-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-cli-hero-light.svg">
  <img alt="Everyday CLI throughput and archive size across 18 production files" src="assets/performance-cli-hero-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-frontier-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-frontier-light.svg">
  <img alt="enwik9 archive size vs CLI compression speed" src="assets/performance-frontier-light.svg" width="100%">
</picture>

Across four large archival inputs totaling 5.46 GB (`enwik9`, `HDFS.log`,
`linux-6.12.tar`, `ghcn-2020.csv`), `extreme` stores **437.9 MB (8.02%)** at
236 MB/s encode, 336 MB/s CPU restore, and **414 MB/s GPU restore**, ahead of
`bzip3 -b 256` (520.9 MB), GPU `bsc` (521.0 MB), `xz -9e` (531.1 MB),
`7z -mx=9` (543.0 MB), and `zstd --ultra -22` (553.1 MB). `extreme` also leads
total density on the 12-file Silesia corpus (**44.62 MB / 21.05%**) and the
9-file supplementary archival suite (**1,420.5 MB / 72.97%**).

### CUDA SDK (in-process buffers, not CLI)

In-process C/CUDA SDK rates exclude process startup and filesystem I/O and
compare directly against `nvCOMP 6.1` on the same GPU:

| SDK boundary | Fulgur | Stored | Encode | GPU / SDK decode | `nvCOMP 6.1` reference |
| --- | --- | ---: | ---: | ---: | --- |
| Host buffers (PCIe incl., 3.54 GB) | `high` / `fast` | 60.8% / 64.1% | **4.44 / 5.93 GB/s** | **9.41 / 9.11 GB/s** | LZ4: 2.57 / 6.19 GB/s (81.0%) |
| Resident VRAM (PCIe excl., 734 MB) | `lz` / `high` | 78.6% / 52.9% | **11.96 / 4.99 GB/s** | **36.96 / 19.50 GB/s** | LZ4: 4.66 / 36.89 GB/s (77.4%) |
| Batched VRAM (64 KiB, 0 B temp VRAM*) | `lz` batch | 79.6% | **17.76 GB/s** | **49.84 GB/s** | LZ4: 6.42 / 37.17 GB/s (78.3%) |

*\*Native `fg_cuda_compress_batch` (`FG_LZ`) and `fg_cuda_decompress_batch`
(`FG_CUDA_BATCH_LZ_ONLY`) use 0 B temporary workspace VRAM; whole-buffer
resident `fg_cuda_compress` retains reusable device scratch. See
[`docs/performance.md`](docs/performance.md#batched-device-buffers) for
16 KiB and 256 KiB batches (where `nvCOMP LZ4` decodes faster at 16 KiB).*

<details>
<summary>Batched CUDA VRAM chart (Fulgur vs nvCOMP 6.1)</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-gpu-sdk-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-gpu-sdk-light.svg">
  <img alt="CUDA Device SDK batched VRAM throughput vs nvCOMP 6.1" src="assets/performance-gpu-sdk-light.svg" width="100%">
</picture>

</details>

**Tradeoffs:** Cold single-file CLI runs pay CUDA startup latency, `xz`, `7z`,
and `zstd` restore archival inputs faster on CPU, `bsc -G` encodes BWT faster,
and `nvCOMP Snappy` decodes faster in VRAM without checksums. Detailed losing
cases live in [`docs/performance.md`](docs/performance.md).

## C, CUDA, and Python SDKs

Each platform ships one consolidated SDK archive with CMake
(`Fulgur::fulgur` for CPU, `COMPONENTS CUDA` for `Fulgur::cuda`), runnable C
examples, and `pkg-config` files (`fulgur.pc`, `fulgur-cuda.pc`) on Linux
([`docs/build.md`](docs/build.md#sdk-quick-start)).

- **C11 host and streaming API** ([`include/fulgur.h`](include/fulgur.h)):
  Single-buffer, batched, and flags-based streaming APIs, allocation-free
  `fg_inspect()`, resource caps, and thread-local `fg_get_last_error()`.
- **CUDA device API** ([`include/fulgur_cuda.h`](include/fulgur_cuda.h)):
  Whole-buffer and pointer-array batched VRAM compression and decompression on
  caller-owned `cudaStream_t` queues.
- **Python bindings** ([`bindings/python/`](bindings/python/README.md)):
  `pip install fulgur-compress` provides Linux x86-64 CPU wheels (imported as
  `fulgur`). Build from source with `-Ccmake.define.FULGUR_CUDA=ON` for CUDA
  acceleration and zero-copy CuPy/PyTorch tensors.

```python
import fulgur as fg

data = b"Hello from Fulgur\n" * 1000
frame = fg.compress(data, checked=True)
assert fg.decompress(frame, max_output_size=len(data)) == data
```

## Recovery and compatibility

Starting with `0.1.0`, every release and the three-file zero-dependency C++20
[standalone rescue decoder](rescue/README.md) decode all archives written by
`0.1.0` and earlier public releases
([`docs/compatibility.md`](docs/compatibility.md)), pinned against 21 SHA-256
[compatibility fixtures](tests/fixtures/README.md). Save `rescue/` alongside
long-term backups so recovery requires only a C++20 compiler.

<details>
<summary>Architecture overview</summary>

- **GPU-native super-blocks (`fast`, `high`):** 256 KiB super-blocks parse and
  encode in parallel on CUDA across 32-lane warp-interleaved 16-bit rANS
  streams, with adaptive 4/8-class 16-model literal contexts, warp-parallel
  periodic rANS, 4 KiB-parallel x86-64 BCJ, and `SUB-rep0` literal prediction.
  The same 32-lane layout decodes directly with AVX2/SSE2 and ARM64 NEON SIMD
  on CPU ([`src/gpu.cu`](src/gpu.cu), [`src/v16_cpu_decoder.h`](src/v16_cpu_decoder.h)).
- **Archival compression (`extreme`):** Reversible filters (byte-plane gathers,
  lag-`d` deltas, striped LZP, word dictionaries, x86/ARM64/8-tap differential
  LMS PCM) feed GPU BWT on blocks up to 1 GiB raw (640 MiB transformed) with a
  cache-aligned joint context mixer and contextual 1 MiB nested `v49` LZ
  fallback. Embedded checkpoints enable multi-core CPU and cycle-safe GPU
  inverse BWT ([`src/fbw_encoder.h`](src/fbw_encoder.h),
  [`src/bwt_inverse.h`](src/bwt_inverse.h), [`src/fbw_unbwt.cuh`](src/fbw_unbwt.cuh)).
- **Wire specification:** [`docs/format.md`](docs/format.md).

</details>

[Docs](docs/README.md) · [BSD 3-Clause](LICENSE) ·
[Third-party notices](licenses/third-party.md) · [Changelog](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Credits

- [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
