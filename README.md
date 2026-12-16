# ![Fulgur](assets/fulgur-masthead.svg)

**Lossless compression on the CPU or an NVIDIA GPU.** Fulgur packs files,
directories and streams into `.fg` archives. Every archive opens on a CPU.

[**Linux beta.3 · 33 files**](docs/performance.md#linux-beta3) · CUDA High wrote
**2.1% fewer bytes** than Zstandard 6. Zstandard encoded faster, 924 vs 601 MB/s.

[![Fulgur High vs the comparison codec, GB/s and percent of input stored. Device 5.25 at 57.3% vs LZ4 5.10 at 77.4%. Host 4.62 at 64.7% vs LZ4 2.84 at 81.0%. Batch 2.48 at 64.7% vs Zstandard 1.53 at 67.3%.](assets/performance-overview.svg)](docs/performance.md)

*Beta.1 · RTX 4070 Ti SUPER · Ryzen 9 5900XT · [7 device samples](docs/performance.md#data-already-on-the-gpu) ·
[15 files, warm transfers included](docs/performance.md#reused-encoders-on-host-buffers) ·
[15 files on RAM disk](docs/performance.md#one-command-for-many-files)*

nvCOMP decoded faster on the GPU. Zstandard led in batch decoding and
[separate CLI invocations](docs/performance.md#from-the-command-line).

## Download · Linux x86-64

**Upgrade readers first.** CUDA Balanced and High write v16 in beta.3, and
v17 (Balanced) / v18 (High) in current source builds. To read v17 or v18,
build the CPU or CUDA reader from [current source](docs/build.md#software-build).

| | CPU | NVIDIA GPU |
| --- | --- | --- |
| **Standalone** | [**Static executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur-linux-x86_64-static) | [**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur-linux-x86_64-cuda) |
| Debian · Ubuntu | [CPU .deb](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur_0.1.0-beta.3-1_amd64.deb) | [CUDA .deb](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur-cuda_0.1.0-beta.3-1_amd64.deb) |
| Fedora · Rocky | [CPU .rpm](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur-0.1.0-beta.3-1.x86_64.rpm) | [CUDA .rpm](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur-cuda-0.1.0-beta.3-1.x86_64.rpm) |
| Arch Linux | [CPU package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur-0.1.0beta.3-2-x86_64.pkg.tar.zst) | [CUDA package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/fulgur-cuda-bin-0.1.0beta.3-2-x86_64.pkg.tar.zst) |
| C SDK | [CPU SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/Fulgur-0.1.0-beta.3-linux-x86_64-cpu-sdk.tar.gz) | [CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/Fulgur-0.1.0-beta.3-linux-x86_64-cuda-sdk.tar.gz) |

The static executable runs without shared libraries. The CUDA executable needs
glibc 2.34+ and a compatible NVIDIA driver for GPU compression and restoration.

[Install](docs/install.md#standalone-executables) · [Checksums](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/SHA256SUMS) ·
[Notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.3/Fulgur-0.1.0-beta.3-linux-NOTICES.txt) · [All release assets](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0-beta.3) · [Build from source](docs/build.md)

## Quick start

```sh
fulgur data.csv
fulgur -d -o restored.csv data.csv.fg
```

```sh
fulgur -a -o photos.tar.fg photos/
fulgur --list photos.tar.fg
fulgur -x -o restored photos.tar.fg
```

**Batch compression** · One process, one archive per file.

```sh
fulgur -l high monday.db tuesday.db wednesday.db
```

[CLI reference](docs/usage.md) · [Streams and pipes](docs/usage.md#streams-and-scripts) ·
[Archive integrity](docs/usage.md#verify-an-archive)

## [Benchmark](docs/benchmark.md)

```sh
fulgur bench
```

Compare CPU and CUDA encoding on the same generated inputs. Every archive
is decoded and checked byte for byte.

## C SDK

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

Use [`fulgur.h`](include/fulgur.h) for reusable encoders, memory buffers
and streaming callbacks. [`fulgur_cuda.h`](include/fulgur_cuda.h) writes
compressed data directly to device memory on your CUDA stream.

[Complete C example](docs/build.md#sdk-quick-start) · [Archive format](docs/format.md) ·
[Benchmarks](docs/performance.md) · [Release notes](release/notes/v0.1.0-beta.3.md)

---

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
