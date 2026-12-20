<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fulgur-masthead-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/fulgur-masthead-light.svg">
  <img alt="Fulgur — GPU in. Any CPU out." src="assets/fulgur-masthead.svg" width="100%">
</picture>

**Lightning-fast compression on NVIDIA GPUs. Restores on any CPU.**

Fulgur turns a billion bytes of Wikipedia into a smaller archive than `zstd -3` in under half a second, and a laptop with no GPU unpacks it faster than zstd does.

```console
$ fulgur enwik9
✓ enwik9 → enwik9.fg    1.00 GB → 275 MB   27.5% · 3.64×   2.07 GB/s   high · cuda
$ scp enwik9.fg laptop: && ssh laptop fulgur -d enwik9.fg     # no NVIDIA driver
✓ enwik9.fg → enwik9    275 MB → 1.00 GB                   2.40 GB/s   cpu
```

## Why Fulgur

- **GPU-native.** The encoder runs on the GPU: 4.8 GB/s from host memory, 5.4 GB/s on data already in VRAM, smaller than every nvCOMP setting tested.
- **Portable restore.** One `.fg` format; the static CPU binary has zero dependencies.
- **Built to last.** [Open wire spec](docs/format.md), [22 pinned fixtures](tests/fixtures/README.md), a 159 KB single-file [rescue decoder](rescue/README.md).

## Try it in 60 seconds

```sh
curl -LO https://github.com/aesxsc/fulgur/releases/latest/download/fulgur-linux-x86_64-static
chmod +x fulgur-linux-x86_64-static && sudo mv fulgur-linux-x86_64-static /usr/local/bin/fulgur
fulgur bench --compare zstd,lz4,xz ~/your-data/
```

Every row is byte-verified, and your own data decides.

## Performance

Measured with Fulgur 0.1.0-beta.8 on a Ryzen 9 5900XT and RTX 4070 Ti SUPER; raw trials in `bench/public/`.

### A billion bytes of Wikipedia

On `enwik9`, High stores 274,830,954 bytes at 2,071 MB/s on CUDA and restores at 2,396 MB/s on a CPU, beating `zstd -3` on size and both speeds. Extreme stores 190,843,307 bytes but restores at 144 MB/s, slower than `xz -6`, `zstd -19` and High, and CPU-only High encodes at 878 MB/s, slower than `zstd -3` and `lz4 -1`.

[![Enwik9 archive size against encode throughput and CPU restore speed](assets/performance-enwik9.svg)](docs/performance.md#large-text-compression-benchmark)

<details>
<summary>Reproduce</summary>

```sh
python3 bench/wikipedia.py enwik9 results.json \
  --cpu ./fulgur-linux-x86_64-static --cuda ./fulgur-linux-x86_64-cuda \
  --mode cuda-high --mode cuda-extreme --mode cpu-high --mode cpu-extreme \
  --mode zstd3 --mode zstd19 --mode xz --mode bzip2 --mode gzip --mode lz4
```

</details>

### 33 real files from 2026

Across 33 files in 14 categories, High stored 58.32% of the input, beating `zstd -3` in 10 of 14 categories and restoring faster overall. It lost on logs (+14.59%), plain text (+4.77%), source code (+0.78%) and documents (+0.09%).

<details>
<summary>Reproduce</summary>

```sh
python3 bench/run.py results.json --suite fulgur \
  --corpus real-general-v2-holdout \
  --fulgur ./fulgur-linux-x86_64-cuda --fulgur-decoder ./fulgur-linux-x86_64-static \
  --fulgur-point auto-high --fulgur-point auto-balanced --fulgur-point auto-fast \
  --fulgur-point cpu-high --fulgur-point cuda-high \
  --cpu-configuration zstd1-auto --cpu-configuration zstd3-auto \
  --cpu-configuration zstd6-auto --cpu-configuration lz4-1-auto
```

</details>

### GPU SDK: host buffers and VRAM

With reused host buffers, High reached 4,802 MB/s encoding and 9,666 MB/s decoding including PCIe transfers, smaller than every nvCOMP setting tested. On data already in VRAM, High reached 5,397 MB/s encode and 19,114 MB/s GPU decode, but nvCOMP LZ4 led device decode at 39,538 MB/s and GDeflate 1 reached 30,704 MB/s.

[![CLI, host buffers and GPU memory compared](assets/performance-overview.svg)](docs/performance.md#reused-encoders-on-host-buffers)

<details>
<summary>Reproduce</summary>

```sh
python3 bench/gpu_compare.py ./build/fg_bench host.json \
  --corpus real-general-v1-dev \
  --codec fulgur-high --codec fulgur-balanced --codec fulgur-fast \
  --codec nvcomp-zstd-256k --codec nvcomp-zstd --codec nvcomp-gdeflate-1 --codec nvcomp-lz4

python3 bench/gpu_resident_compare.py ./build/fg_device_bench ./build/fg_bench \
  ~/fulgur-bench/general-v1 device.json --scratch-root /dev/shm \
  --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 --codec nvcomp-zstd-256k
```

</details>

## Presets

| Preset | Pick it when | enwik9 stored |
| --- | --- | --- |
| `fast` | throughput is everything | — |
| `balanced` | you want smaller files at near-Fast speed | — |
| **`high`** (default) | everyday files, pipes, backups | 27.5% |
| `extreme` | long-term storage; slower encode, CPU restore | 19.1% |

Figures come from the frozen runs only. Cells show “—” when no verified figure exists. See [compression choices](docs/usage.md#compression-choices).

## Everyday commands

```sh
fulgur --verify dataset.csv                     # verify round trip before publishing
fulgur -l extreme archive.tar                   # write archive.tar.fg
fulgur -a -o backup.tar.fg logs/                # pack a directory
fulgur --list backup.tar.fg                     # verify and list the contents
fulgur -x -o recovered backup.tar.fg            # extract to a new directory
fulgur -a --sfx -o release.run ./app/           # checksummed self-extracting archive
fulgur bench --compare zstd,lz4,xz ./dataset/   # compare against local codecs
mkdir -p compressed && fulgur -r --output-dir-flat compressed data/
```

## Install · Linux x86-64

CPU and CUDA editions share the `.fg` format. The static CPU executable has no
shared-library dependencies. The CUDA executable requires glibc 2.34+ and a
compatible NVIDIA driver for acceleration. It falls back to CPU when no GPU is present.
[GPU compatibility](docs/performance.md#verified-gpu-architectures)

| Package | CPU | NVIDIA GPU |
| --- | --- | --- |
| **Standalone** | [**Static executable**](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur-linux-x86_64-static) | [**CUDA executable**](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur-linux-x86_64-cuda) |
| Debian · Ubuntu | [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur_amd64.deb) | [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur-cuda_amd64.deb) |
| Fedora · Rocky | [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur.x86_64.rpm) | [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur-cuda.x86_64.rpm) |
| Arch Linux | [CPU package](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur-x86_64.pkg.tar.zst) | [CUDA package](https://github.com/aesxsc/fulgur/releases/latest/download/fulgur-cuda-bin-x86_64.pkg.tar.zst) |
| C SDK | [CPU SDK](https://github.com/aesxsc/fulgur/releases/latest/download/Fulgur-linux-x86_64-cpu-sdk.tar.gz) | [CUDA SDK](https://github.com/aesxsc/fulgur/releases/latest/download/Fulgur-linux-x86_64-cuda-sdk.tar.gz) |

[Install and verify](docs/install.md#standalone-executables) ·
[SHA256SUMS](https://github.com/aesxsc/fulgur/releases/latest/download/SHA256SUMS) ·
[Notices](https://github.com/aesxsc/fulgur/releases/latest/download/Fulgur-linux-NOTICES.txt) ·
[All downloads](https://github.com/aesxsc/fulgur/releases/latest) ·
[Build from source](docs/build.md)

## C & CUDA SDK

Link from C or C++ with CMake or `pkg-config` (`fulgur` / `fulgur-cuda`). The
software library builds without CUDA.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

- **Host buffers & batches** ([`fulgur.h`](include/fulgur.h)) — Single-buffer,
  batched (`fg_compress_batch`, `fg_decompress_batch`), checked, and
  allocation-free inspection (`fg_inspect`, `fg_inspect_stream`).
- **Streaming I/O** ([`fulgur.h`](include/fulgur.h)) — Synchronous read/write
  callbacks with pipelined CPU/CUDA execution and bounded memory.
- **CUDA device buffers** ([`fulgur_cuda.h`](include/fulgur_cuda.h)) —
  Zero-copy VRAM compression and decompression on a caller-provided
  `cudaStream_t`, plus workspace trimming (`fg_cuda_encoder_trim`,
  `fg_cuda_decoder_trim`).

[C SDK quick start](docs/build.md#sdk-quick-start) ·
[pkg-config](docs/build.md#build-with-pkg-config) ·
[Format specification](docs/format.md)

### Python

From the unpacked source tree, build the CPU extension with Python 3.9+,
Python development headers and C11 and C++17 compilers.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install ./bindings/python
```

```python
import fulgur as fg

data = b"Fulgur" * 1000
packed = fg.compress(data, level="extreme", checked=True)
assert fg.decompress(packed) == data
```

For GPU tensors, [build with CUDA](bindings/python/README.md#install)
and try the [CuPy and PyTorch examples](bindings/python/README.md#cuda-arrays).
Fast, Balanced and High support device buffers. GPU compression with the
archival presets uses the host API and a CUDA build with libcubwt.

## Built to last

Every `.fg` and `FBW` archive is designed for independent long-term recovery:

- **Zero-dependency rescue decoder** ([`rescue/`](rescue/README.md)) — Build a
  standalone ~159 KB C++20 reader in one command with no CMake, CUDA, or
  external libraries (`g++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue`).
  Recovers files, pipes, and raw `.tar` streams with `--info` and `--test`.
- **Complete wire specification** ([`docs/format.md`](docs/format.md)) — Full
  version matrix, byte layouts, coding algorithms, checksum trailers, and
  recovery instructions.
- **Permanent compatibility fixtures** ([`tests/fixtures/`](tests/fixtures/README.md)) —
  22 SHA-256-pinned archives spanning CPU, CUDA, SPPE, WPPE, Extreme, checked,
  unchecked, streaming, and tar-archive paths.
- **Independent verification & safe deletion** — Pass `--verify` for
  bounded-memory byte-exact comparison against the source through the portable
  CPU decoder; compressing with `--rm` requires successful verification before
  removing the source.

Newer Fulgur readers decode earlier `.fg` formats. Run `fulgur --info archive.fg`
to inspect the version, inner archive format, checksum status and decoded size
without extracting the file.

[CLI reference](docs/usage.md) · [Performance](docs/performance.md) ·
[Built-in benchmark](docs/benchmark.md) · [Format](docs/format.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md) · [License](LICENSE) ·
[Third-party notices](licenses/third-party.md)

## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
