# ![Fulgur](assets/fulgur-masthead.svg)

**Compress at GPU speed. Decompress anywhere.**

Fulgur is a lossless compressor for files, streams, directories, and CUDA
device memory. It uses NVIDIA GPUs when available and restores every `.fg`
archive byte-for-byte on plain x86-64 or ARM64 CPUs with no GPU or NVIDIA
driver.

On an RTX 4070 Ti SUPER across 18 real-world files (10.37 GB), the default
`high` preset compresses at **1.80 GB/s** from a cold start and **3.12 GB/s**
with a warm GPU session — cutting **10.6% (445 MB) off `zstd -3 -T0`**
(`1.52 GB/s`). With a warm session, `fast` reaches **3.90 GB/s** (**2.02×**
`lz4 -1 -T0` at **1.57 GB smaller**).

For archival storage, `extreme` packs 1 GB of Wikipedia (`enwik9`) into
**163.9 MB** in **6.2 s** (and restores in **4.1 s** on GPU) — **6% smaller**
than `bzip3 -b 256`, **9% smaller** than GPU `bsc`, and **22% smaller** than
`7z -mx=9` and `xz -9e`.

## Install

**Linux x86-64** — universal GPU + CPU installer:

```sh
curl -fsSL https://github.com/aesxsc/fulgur/releases/latest/download/install.sh | sh
```

Direct downloads:
[`.tar.gz`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-linux-x86_64.tar.gz) ·
[`.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur_0.1.0-1_amd64.deb) ·
[`.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-0.1.0-1.x86_64.rpm) ·
[static CPU binary](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-linux-x86_64-static)

**Windows x64** — download
[`Fulgur-0.1.0-windows-x64.zip`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0/Fulgur-0.1.0-windows-x64.zip),
extract it, and add `bin\` to `PATH`.

[All release assets & checksums](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0) ·
[Install guide](docs/install.md) ·
[Arch packaging](release/arch/README.md) ·
[Build from source](docs/build.md)

## First run

```sh
fulgur -V -v
printf 'Hello from Fulgur\n' > hello.txt
fulgur hello.txt                                # creates hello.txt.fg (keeps original)
fulgur -d -o restored.txt hello.txt.fg          # restores on CPU
cmp hello.txt restored.txt
```

Directories, pipes, and GNU `tar`:

```sh
fulgur -a -o backup.tar.fg logs/                # checksummed directory archive
fulgur -x -o restored backup.tar.fg             # verify and extract safely
tar -I fulgur -cf backup.tar.fg src/            # standard tar filter
fulgur bench --full                             # benchmark your own machine (~1–2 min)
```

**Keep your backups readable offline.** Save the three-file
[standalone rescue decoder](rescue/README.md) alongside your archives — recovery
requires only a C++20 compiler, with zero dependencies.

## Performance

Ryzen 9 5900XT (16C/32T) + RTX 4070 Ti SUPER, CUDA 13.5, tmpfs, byte-exact
verification on every restored file. Full tables, cold-start ranges, losing
categories, and reproduction scripts are in
[`docs/performance.md`](docs/performance.md).

| 18 files · 10.37 GB | Stored | Encode | CPU restore |
| --- | ---: | ---: | ---: |
| Fulgur `fast` (warm session) | **37.56%** | **3.90 GB/s** | 2.05 GB/s |
| Fulgur `fast` (cold start) | 38.69% | 2.11 GB/s | 2.14 GB/s |
| Fulgur `high` (warm session) | **36.41%** | **3.12 GB/s** | 2.03 GB/s |
| Fulgur `high` (cold start) | 36.59% | 1.80 GB/s | 2.10 GB/s |
| `zstd -3 -T0` | 40.71% | 1.52 GB/s | 1.65 GB/s |
| `lz4 -1 -T0` | 52.73% | 1.94 GB/s | **2.32 GB/s** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-cli-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-cli-hero-light.svg">
  <img alt="18-file production CLI throughput and archive size" src="assets/performance-cli-hero-light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-frontier-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-frontier-light.svg">
  <img alt="enwik9 speed-density Pareto frontier and CPU restore speed" src="assets/performance-frontier-light.svg" width="100%">
</picture>

- **Archival (5.46 GB, 4 files):** `extreme` achieves **437.9 MB (8.02%)** at
  236 MB/s encode, 336 MB/s CPU restore, and **414 MB/s GPU restore** — smaller
  than `bzip3 -b 256` (520.9 MB), GPU `bsc -b128 -e2 -G` (521.0 MB), `xz -9e`
  (531.1 MB), `7z -mx=9` (543.0 MB), and `zstd --ultra -22` (553.1 MB). On the
  12-file Silesia corpus (211.9 MB), `extreme` leads at **44.62 MB (21.05%)**;
  on the 9-file supplementary archival suite (1.95 GB), `extreme` leads at
  **1,420.5 MB (72.97%)** and everyday `high` (**1,432.0 MB** at 765 MB/s)
  beats `7z -mx=9`.
- **CUDA SDK vs `nvCOMP 6.1`:** Batched VRAM `lz` (64 KiB chunks, zero
  temporary workspace VRAM) reaches **17.76 / 49.84 GB/s** vs `nvCOMP LZ4`
  (`6.42 / 37.17 GB/s`); resident VRAM `lz` reaches **11.96 / 36.96 GB/s**.
- **Tradeoffs:** Cold single-file runs pay CUDA startup overhead, `xz`/`7z`/`zstd`
  restore archival files faster on CPU, and `nvCOMP Snappy` decodes faster in
  VRAM. Full losing-category tables and VRAM/CPU-only notes are in
  [`docs/performance.md`](docs/performance.md).

<details>
<summary>Batched CUDA VRAM chart (Fulgur vs nvCOMP 6.1)</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/performance-gpu-sdk-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/performance-gpu-sdk-light.svg">
  <img alt="Batched CUDA device-buffer throughput vs nvCOMP 6.1" src="assets/performance-gpu-sdk-light.svg" width="100%">
</picture>

</details>

## Presets and runtime

| Preset | Best for | Notes |
| --- | --- | --- |
| `high` *(default)* | Everyday files, builds, backups | Strong density with fast GPU encode and CPU restore |
| `fast` | High-throughput pipelines and logs | Fastest warm CLI throughput while beating `zstd -3` on size |
| `extreme` | Archival storage | BWT + reversible filters + joint coding; portable CPU restore and GPU inverse BWT on large archives |
| `lz` | VRAM-resident and batched CUDA SDKs | Peak GPU throughput with zero temporary workspace VRAM |

- **Automatic GPU routing & helper:** `--backend auto` finishes small inputs on
  CPU and engages CUDA on larger workloads. After a GPU command, `fulgur` keeps
  a per-user helper alive for 60 s so subsequent commands skip CUDA startup
  (disable with `--no-gpu-session` or `FULGUR_GPU_SESSION=0`).
- **Integrity checks by default:** CLI archives include a whole-stream XXH3-128
  checksum (`FGIC`). Use `--verify` for readback verification, `--sync` for
  durable writes, or `--rm` to verify and sync before removing the source.
- **Workflows & controls:** Single files, pipes, `tar -I fulgur`, recursive
  batches (`-r`), safe directory archives (`-a`/`-x`/`--list`), self-extracting
  bundles (`--sfx`), `--json`/`--jsonl`, and explicit `-T`, `--memlimit`, and
  `--vram-limit` caps. See [`docs/usage.md`](docs/usage.md).

<details>
<summary>How it works</summary>

- **GPU-native super-blocks (`fast`, `high`):** 256 KiB super-blocks are parsed
  and encoded in parallel on CUDA across 32-lane warp-interleaved 16-bit rANS
  streams, with adaptive 4/8-class 16-model literal contexts, warp-parallel
  periodic rANS, 4 KiB-parallel x86-64 BCJ, and `SUB-rep0` literal prediction.
  The same 32-lane layout maps cleanly to x86-64 AVX2/SSE2 and ARM64 NEON SIMD
  on CPU ([`gpu.cu`](src/gpu.cu), [`v16_cpu_decoder.h`](src/v16_cpu_decoder.h)).
- **GPU-accelerated archival compression (`extreme`):** Reversible filters
  (byte-plane gathers, lag-`d` deltas, striped LZP, word dictionaries,
  x86/ARM64/8-tap differential LMS PCM) feed GPU BWT on blocks up to 1 GiB of
  original data (≤640 MiB transformed) with a cache-aligned joint context mixer
  and contextual 1 MiB nested `v49` LZ fallback. Embedded checkpoints enable
  multi-core CPU and cycle-safe GPU inverse BWT
  ([`fbw_encoder.h`](src/fbw_encoder.h), [`bwt_inverse.h`](src/bwt_inverse.h),
  [`fbw_unbwt.cuh`](src/fbw_unbwt.cuh)).
- **Wire specification:** [`docs/format.md`](docs/format.md).

</details>

## C, CUDA, and Python SDKs

Each platform ships one consolidated SDK archive containing both CPU and CUDA
libraries, CMake config (`Fulgur::fulgur` for CPU, `COMPONENTS CUDA` →
`Fulgur::cuda` for GPU), `pkg-config` (`fulgur.pc`, `fulgur-cuda.pc`), and
runnable C examples ([`docs/build.md`](docs/build.md#sdk-quick-start)).

- **C11 host & streaming API** ([`include/fulgur.h`](include/fulgur.h)):
  Single-buffer, batched, and flags-based streaming compression/decompression,
  `fg_inspect()`, resource caps, and `fg_get_last_error()`.
- **CUDA device API** ([`include/fulgur_cuda.h`](include/fulgur_cuda.h)):
  Whole-buffer and pointer-array batched VRAM compression/decompression on
  caller-owned `cudaStream_t` queues.
- **Python bindings** ([`bindings/python/`](bindings/python/README.md)): Install
  from a source checkout with `python -m pip install ./bindings/python` (not yet
  on PyPI; supports NumPy, `fulgur.open()` streaming, and zero-copy
  CuPy/PyTorch CUDA tensors).

```python
import fulgur as fg

data = b"Hello from Fulgur\n" * 1000
frame = fg.compress(data, checked=True)
assert fg.decompress(frame, max_output_size=len(data)) == data
```

## Long-term recovery & compatibility

Starting with `0.1.0`, every release and its accompanying
[standalone rescue decoder](rescue/README.md) decode all archives written by
`0.1.0` and earlier public releases
([`docs/compatibility.md`](docs/compatibility.md)), backed by 21 SHA-256-pinned
[compatibility fixtures](tests/fixtures/README.md).

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
