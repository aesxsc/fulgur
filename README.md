# ![Fulgur](assets/fulgur-masthead.svg)

**Compress on an NVIDIA GPU. Unpack on any CPU.** Fulgur is a lossless
compressor for files, pipes and CUDA buffers. The same `.fg` archive travels
from a GPU server to a laptop with no NVIDIA driver.

In beta.8, [one billion bytes of Wikipedia](#a-billion-bytes-of-wikipedia) took **0.48 s**
to compress with High and **0.42 s** to restore on the CPU. High beat
`zstd -3` on size and both speeds on that run. For the smallest file,
Extreme packed the same billion bytes into **190,843,307 bytes**.

[Quick start](#quick-start) · [Performance](#performance) ·
[Download](#download--linux-x86-64) · [C & CUDA SDK](#c--cuda-sdk) ·
[Build from source](docs/build.md)

## Quick start

### Compress the compressor

[Install Fulgur](#download--linux-x86-64) on Linux, then run all five
presets on the executable itself.

```sh
binary=$(command -v fulgur)
fulgur bench --quick --extended "$(readlink -f "$binary")"
```

Each row gets an `OK` after a byte-for-byte check. Look for the smallest
archive and the fastest restore. They often come from different presets.
Run `fulgur bench --extended dataset.csv` to compare them on your own data.

### Verify your first archive

Try a file named `dataset.csv`.
Fulgur keeps the original. `--verify` reads back the compressed data before
the archive appears at its final path. A successful `cmp` prints nothing.

```sh
fulgur --verify dataset.csv
fulgur --info dataset.csv.fg
fulgur -d -o restored.csv dataset.csv.fg
cmp dataset.csv restored.csv
```

### Choose a workflow

Leave the preset at **High** for everyday use. Choose **Extreme** for
long-term storage when a smaller archive is worth a slower restore.
**Max-ratio** can restore faster than Extreme. Both archival
presets restore on the CPU. [Compare presets](docs/usage.md#compression-choices).

```sh
fulgur -l extreme archive.tar                     # write archive.tar.fg
fulgur -a -o backup.tar.fg logs/                  # pack a directory
fulgur --list backup.tar.fg                       # verify and list the contents
fulgur -x -o recovered backup.tar.fg              # extract to a new directory
fulgur -a --sfx -o release.run ./app/             # checksummed self-extracting archive
fulgur bench --compare zstd,lz4,xz ./dataset/     # compare against local codecs on your data
```

To compress files individually, use `-r`. Fulgur batches small files automatically.

```sh
mkdir -p compressed && fulgur -r --output-dir-flat compressed data/
```

### Python

From the unpacked [source archive](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-0.1.0-beta.9.tar.gz),
build the CPU extension with Python 3.9+, Python development headers and
C11 and C++17 compilers.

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

[CLI reference](docs/usage.md) · [Python guide](bindings/python/README.md) ·
[Built-in benchmark](docs/benchmark.md)

## Performance

The figures on this page come from the frozen beta.8 benchmark runs.

### A billion bytes of Wikipedia

On `enwik9`, moving from High to Max-ratio saved 82.7 MB and took
CPU restore time from 0.42 to 5.32 seconds. Extreme shaved off a further
1.3 MB and restored in 6.94 seconds.

| Encoder | Archive bytes | Encode MB/s | CPU restore MB/s |
| --- | ---: | ---: | ---: |
| Fulgur Extreme (CUDA) | 190,843,307 | 125 | 144 |
| Fulgur Max-ratio (CUDA) | 192,152,561 | 165 | 188 |
| `xz -6` | 233,403,104 | 34 | 1,398 |
| `zstd -19` | 235,328,939 | 23 | 1,391 |
| Fulgur High (CUDA) | 274,830,954 | 2,071 | 2,396 |
| `zstd -3` | 312,109,709 | 1,861 | 1,350 |
| Fulgur High (CPU) | 312,506,867 | 878 | 2,547 |
| `lz4 -1` | 506,335,921 | 2,021 | 2,210 |

Each direction ran in a new process on
Linux with files in RAM, a Ryzen 9 5900XT and an RTX 4070 Ti SUPER.
Every restored file matched the original byte for byte. Slower pairs
ran once. [Full results, commands and enwik8](docs/performance.md#large-text-compression-benchmark).

### Mixed files and GPU buffers

Across 33 files in 14 categories, High stored **58.32%** of the input.
Zstandard 3 stored **61.17%** and encoded faster when starting a process
per file. High restored faster overall. Logs and plain text favored
Zstandard for size.

When compressing many files, pass them together. In a separate
[15-file batch](docs/performance.md#one-command-for-many-files), High
encoded at **2,435 MB/s** and restored at **2,116 MB/s**.

With reusable host buffers, High reached **4,802 MB/s** encoding and
**9,666 MB/s** decoding including GPU transfers. For data already in GPU
memory, nvCOMP LZ4 led decoding.

[![CLI, host buffers and GPU memory compared](assets/performance-overview.svg)](docs/performance.md)

[Explore all results](docs/performance.md) · [Benchmark your own files](docs/benchmark.md)

## Download · Linux x86-64

CPU and CUDA editions share the `.fg` format. The static CPU executable has no
shared-library dependencies. The CUDA executable requires glibc 2.34+ and a
compatible NVIDIA driver for acceleration. It falls back to CPU when no GPU is present.
[GPU compatibility](docs/performance.md#verified-gpu-architectures)

| Package | CPU | NVIDIA GPU |
| --- | --- | --- |
| **Standalone** | [**Static executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-linux-x86_64-static) | [**CUDA executable**](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-linux-x86_64-cuda) |
| Debian · Ubuntu | [CPU `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur_0.1.0-beta.9-1_amd64.deb) | [CUDA `.deb`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-cuda_0.1.0-beta.9-1_amd64.deb) |
| Fedora · Rocky | [CPU `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-0.1.0-beta.9-1.x86_64.rpm) | [CUDA `.rpm`](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-cuda-0.1.0-beta.9-1.x86_64.rpm) |
| Arch Linux | [CPU package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-0.1.0beta.9-1-x86_64.pkg.tar.zst) | [CUDA package](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/fulgur-cuda-bin-0.1.0beta.9-1-x86_64.pkg.tar.zst) |
| C SDK | [CPU SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/Fulgur-0.1.0-beta.9-linux-x86_64-cpu-sdk.tar.gz) | [CUDA SDK](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/Fulgur-0.1.0-beta.9-linux-x86_64-cuda-sdk.tar.gz) |

[Install and verify](docs/install.md#standalone-executables) ·
[SHA256SUMS](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/SHA256SUMS) ·
[Notices](https://github.com/aesxsc/fulgur/releases/download/v0.1.0-beta.9/Fulgur-0.1.0-beta.9-linux-NOTICES.txt) ·
[All downloads](https://github.com/aesxsc/fulgur/releases/tag/v0.1.0-beta.9) ·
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

## Recoverability & format compatibility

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

[BSD 3-Clause](LICENSE) · [Third-party notices](licenses/third-party.md) ·
[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
## Credits
• [@aeeravsar](https://github.com/aeeravsar) (Sponsor)
