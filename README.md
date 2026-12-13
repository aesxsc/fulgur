# ![Fulgur](assets/fulgur-masthead.svg)

**Fulgur is a lossless compressor for files, directories and streams.**
Compress on the CPU or an NVIDIA GPU. Every `.fg` archive opens with
the CPU decoder, so you can pack a database with CUDA on a workstation
and restore it on a laptop without a GPU.

[Install](#install) · [CLI guide](docs/usage.md) · [Performance](#performance) ·
[C SDK](#c-sdk) · [Docs](docs/README.md)

## Install

For **Linux x86-64** with glibc 2.34 or newer, download the
[beta runtime](release/notes/v0.1.0-beta.1.md#choose-a-package) and its
`.sha256` file into the same directory.
For GPU compression, use `cuda` in place of `cpu` below. You’ll need a
compatible NVIDIA driver.

```sh
version=0.1.0-beta.1
dir=Fulgur-$version-linux-x86_64-cpu
file=$dir.tar.gz
sum=$(sha256sum "$file") &&
  echo "$sum" |
  cmp - "$file.sha256" &&
  tar -xzf "$file" &&
  "./$dir/install.sh"
```

The installer puts `fulgur` in `~/.local/bin`. Make sure that directory is
on your `PATH`, then run `fulgur --version`.

[Other installs](docs/install.md) · [Build from source](docs/build.md)

## Try it on a file

Use a file you already have, such as this README. Fulgur keeps the
original and refuses to overwrite an existing destination.

```sh
fulgur README.md
fulgur --test README.md.fg
fulgur -d -o restored.md README.md.fg
cmp README.md restored.md
```

The default preset is `fast`. For a larger job, try **High** and add
`-v` to see which encoder ran. Pass several files in one command to pay the
startup cost once and get a separate archive for each file.

```sh
fulgur -v -l high monday.db tuesday.db wednesday.db
```

In automatic mode, High keeps regular files on the CPU when the whole
job fits in 4 MiB. Use `--backend cuda` to require
the GPU or `--backend cpu` to stay in software.

### Pack a directory

```sh
fulgur -a --stream-checksum -o photos.tar.fg photos/
fulgur --list photos.tar.fg
fulgur -x -o restored photos.tar.fg
```

The files land in `restored/photos/`. Extraction checks the archive before
making the new directory visible. The optional whole-stream checksum also
catches missing or reordered records. Directory archives accept regular
files and directories, and reject symlinks and special files.

See [what metadata survives extraction](docs/usage.md#archive-contents-and-metadata)
or [how to restore from a pipe](docs/usage.md#streams-and-scripts).

## Performance

A long-running application can keep a CUDA encoder alive between jobs.
On **3.54 GB across 15 workloads**, Fulgur High compressed at **4.62 GB/s**
and stored **64.7%** of the input. It wrote smaller archives than all three
nvCOMP settings below. On restore, all three GPU decoders
outpaced Fulgur’s CPU decoder.

[![Reused encoders on host buffers. Fulgur High encoded at 4.62 GB/s and restored at 2.95 GB/s. The three nvCOMP settings encoded at 1.77–2.84 GB/s and restored at 5.89–6.49 GB/s.](assets/performance-host.svg)](docs/performance.md#reused-encoders-on-host-buffers)

*RTX 4070 Ti SUPER · Ryzen 9 5900XT · Host buffers, including transfers,
synchronization and checksums. First use measured separately.*

### What changes at the command line?

With a fresh process for each file, High compressed at **798 MB/s** against **1,381 MB/s** for Zstandard 3 with
automatic threading. High wrote 3.8% fewer bytes overall and 1.9% fewer
on an independent holdout. Against the same Zstandard setting, High wrote a **19.4% smaller**
SQLite archive and a **3.9% larger** packet capture archive.

[All 15 workloads](docs/performance.md#from-the-command-line) ·
[Device buffers](docs/performance.md#data-already-on-the-gpu) ·
[Batch jobs](docs/performance.md#one-command-for-many-files) ·
[Reproduce the results](bench/BETA-REPLAY.md)

## C SDK

Point `CMAKE_PREFIX_PATH` at the extracted SDK and link your target.

```cmake
find_package(Fulgur CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE Fulgur::fulgur)
```

For in-memory data, size the output with `fg_compress_bound` and reuse
an `fg_encoder` across calls to `fg_compress`. For a stream, supply read
and write callbacks. High can read up to two batches ahead while keeping
both callbacks on the calling thread.

```c
fg_status pack(fg_encoder *encoder, fg_read_fn read,
               fg_write_fn write, void *io)
{
    return fg_compress_stream_checked(encoder, read, write, io, 1);
}
```

The last argument enables pipelining. If the input already lives on the
GPU, the [CUDA API](include/fulgur_cuda.h) can write the compressed bytes
directly to device memory on your own CUDA stream.

[Build a complete C example](docs/build.md#sdk-quick-start) ·
[Public header](include/fulgur.h) · [Format reference](docs/format.md)

## License

Fulgur uses the [BSD 3-Clause license](LICENSE).
See the [third-party notices](licenses/third-party.md) for bundled code.
