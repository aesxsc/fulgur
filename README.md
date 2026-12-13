# ![Fulgur](assets/fulgur-masthead.svg)

**Lossless compression on the CPU or an NVIDIA GPU.** Fulgur packs files,
directories and streams into `.fg` archives. Every archive opens on a CPU.

[![Fulgur High compression in GB/s. Device buffers 5.25 vs 5.10 for nvCOMP LZ4. Host buffers 4.62 vs 2.84 for nvCOMP LZ4. Batch 2.48 vs 1.53 for Zstandard 3.](assets/performance-overview.svg)](docs/performance.md)

*RTX 4070 Ti SUPER · Ryzen 9 5900XT · [7 device samples](docs/performance.md#data-already-on-the-gpu) ·
[15 files, warm transfers included](docs/performance.md#reused-encoders-on-host-buffers) ·
[15 files on RAM disk](docs/performance.md#one-command-for-many-files)*

High compressed the host buffers to **64.7%** of their original size versus **81.0%** for nvCOMP LZ4.
nvCOMP decoded faster on the GPU. Zstandard led in batch decoding and
[separate CLI invocations](docs/performance.md#from-the-command-line).

## Install

Run from the folder containing your [verified Linux package](docs/install.md#native-packages).

| Linux x86-64 | Local CPU package |
| --- | --- |
| Debian · Ubuntu | `sudo apt install ./fulgur_0.1.0~beta.1-2_amd64.deb` |
| Fedora · Rocky | `sudo dnf install ./fulgur-0.1.0~beta.1-2.x86_64.rpm` |
| Arch | `sudo pacman -U ./fulgur-0.1.0beta.1-19-x86_64.pkg.tar.zst` |

[CUDA packages](docs/install.md#native-packages) · [Homebrew and Nix](release/channels/README.md) ·
[Portable builds](docs/install.md#linux-x86-64) · [Build from source](docs/build.md)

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

## C SDK

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

Use [`fulgur.h`](include/fulgur.h) for reusable encoders, memory buffers
and streaming callbacks. [`fulgur_cuda.h`](include/fulgur_cuda.h) writes
compressed data directly to device memory on your CUDA stream.

[Complete C example](docs/build.md#sdk-quick-start) · [Archive format](docs/format.md) ·
[Benchmarks](docs/performance.md) · [Release notes](release/notes/v0.1.0-beta.1.md)

---

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
