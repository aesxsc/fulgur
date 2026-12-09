# Fulgur

Fulgur is a lossless file and directory compressor with a CUDA encoder, a
complete software backend, and a C library. Both backends create the same
archive formats. Decoding runs on the CPU.

## Install

- Linux x86-64. Extract the runtime archive and run `bin/fulgur` from the
  extracted directory.
- Windows x64. Run the installer, then open a new terminal and run `fulgur`.
  For a portable installation, extract the ZIP and run `bin\fulgur.exe`.

Choose the CUDA package to use a supported NVIDIA GPU with a compatible
driver. The CPU package works without a GPU or graphics driver. Both can
decode archives produced on either platform.
[Build and package Fulgur](docs/build.md)

## Performance

On the 12-file development corpus, Fulgur High with CUDA used 0.98% fewer
bytes than Zstandard 1.6.0 level 3 on both systems. Zstandard encoded and
decoded faster overall. Throughput includes process startup.

| System | Fulgur encode | Zstandard encode | Fulgur decode | Zstandard decode |
| --- | ---: | ---: | ---: | ---: |
| Arch Linux | 16.8 MB/s | 298.2 MB/s | 438.9 MB/s | 623.5 MB/s |
| Windows 11 | 20.3 MB/s | 210.1 MB/s | 183.5 MB/s | 300.1 MB/s |

Both runs used a Ryzen 9 5900XT and GeForce RTX 4070 Ti SUPER. Every trial
reconstructed the original bytes. [Corpus, raw trials and reproduction](docs/performance.md#reproduce-the-beta-comparison)

## Use

```text
fulgur results.bin
fulgur -d -o restored.bin results.bin.fg
fulgur -l max-ratio --backend cpu results.bin
fulgur -a -o backup.tar.fg "Project assets" notes.txt
fulgur --list backup.tar.fg
fulgur --test backup.tar.fg
fulgur -x -o restored backup.tar.fg
```

Compressing a directory produces a `.tar.fg` file. Single-file output leaves
the source in place, and replacing a file requires `-f`. Extraction creates
a new directory and rejects existing destinations. It preserves relative paths,
empty directories, modification times, and ordinary permissions where supported.
Symbolic links, junctions, and special filesystem objects are rejected.
[Format and archive behavior](docs/format.md)

Use `-c` for binary output and `-` for standard input. Use `-v` to see
the encoder selected for a job. `--backend cuda` requires CUDA and reports
an error if acceleration is unavailable. `--backend cpu` forces software
execution. `fulgur --help` lists the available options.

| Preset | Intended use |
| --- | --- |
| `fast` | Small independent blocks and low encoding overhead |
| `balanced` | Default for general files, with byte entropy coding |
| `high` | Longer history and separate models for match fields |
| `max-ratio` | Block sorting or LZ selected per member, with higher memory use |

Identical inputs can produce different compressed sizes on different backends.

## Library and contributions

Use [fulgur.h](include/fulgur.h) and link `Fulgur::fulgur` from an installed
CMake package. Keep an encoder context per concurrent operation, and reuse it
for independent inputs. The buffer and callback APIs decode on the CPU and can
run concurrently with independent inputs and outputs.

Build and run the CPU tests before submitting a change. For codec changes,
include exact reconstruction checks and record complete output sizes and timing
boundaries. See [building and packaging](docs/build.md). Fulgur uses the
BSD-3-Clause [license](LICENSE). Dependencies have
[separate notices](licenses/third-party.md).
