# Fulgur

![Fulgur wordmark beside five tracks folding into a .fg stream](assets/fulgur-masthead.svg)

**Lossless compression for files, directories and streams.** Fulgur can
compress on an NVIDIA GPU or run entirely in software. Either encoder
produces `.fg` archives you can restore on a CPU. Use the CLI on Linux
or link the C library into your application.

[Install on Linux](docs/install.md#linux-x86-64) ·
[Command reference](docs/usage.md) ·
[C SDK](docs/build.md#sdk-quick-start) ·
[Performance](docs/performance.md)

## Where CUDA pays off

If your application keeps an encoder alive, Fulgur can use that GPU time
to write fewer bytes. On 15 real-world files, a reused CUDA encoder ran at
**4.62 GB/s** from host memory and wrote **2.29 GB** of archives. It led
encoding throughput and archive size against the three nvCOMP settings
shown below.

![Warm host encoding trade-off across four codecs. Fulgur High is at 4.62 GB/s and stores 64.7% of the input. The three nvCOMP settings encode at 1.77–2.84 GB/s and store 69.5–81.0%.](assets/performance-host.svg)

*Whole buffers in host memory. Transfers and synchronization count.
nvCOMP restored faster on the GPU. Separate process-cold CLI trials
favored Zstandard on aggregate throughput.*
[Results by workload and commands to reproduce them](docs/performance.md).

## Try a round trip

On Linux x86-64, use the CPU runtime for a software-only install or the
CUDA runtime for NVIDIA GPU encoding. Follow the
[download, checksum and install steps](docs/install.md#linux-x86-64).
The per-user installer puts `fulgur` in `~/.local/bin`.

```sh
fulgur -l high report.bin
fulgur --test report.bin.fg
fulgur -d -o report.restored report.bin.fg
cmp report.bin report.restored
```

Fulgur keeps the input and protects an existing destination. The CUDA
build chooses a backend automatically. Add `-v` to see which encoder
ran or `--backend cuda` to require the GPU.

For a directory, create an archive and extract it into a new directory.

```sh
fulgur --archive -o project.tar.fg project/
fulgur --list project.tar.fg
fulgur --extract -o restored project.tar.fg
```

## Keep an encoder around

The [C SDK quick start](docs/build.md#sdk-quick-start) includes a complete
example. Point `CMAKE_PREFIX_PATH` at the extracted SDK and link its
CMake target.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

Use [`fulgur.h`](include/fulgur.h) for byte buffers and callback streams.
For a pipeline that already holds its input on an NVIDIA GPU,
[`fulgur_cuda.h`](include/fulgur_cuda.h) can write compressed output to
device memory on a stream your application owns. Both interfaces write
archives that the portable decoder can restore.

## Reference

[Documentation index](docs/README.md) · [Format reference](docs/format.md) ·
[Changelog](CHANGELOG.md) · [Beta release notes](release/notes/v0.1.0-beta.1.md)

[BSD 3-Clause license](LICENSE) · [Third-party notices](licenses/third-party.md)
