# Using Fulgur

[Install the CLI](install.md) · [Build from source](build.md) ·
[Built-in benchmark](benchmark.md) · [Link the C SDK](build.md#sdk-quick-start) · [Beta.2 notes](../release/notes/v0.1.0-beta.2.md) · [Beta.3 changes](../release/notes/v0.1.0-beta.3.md)

## What’s inside an archive?

```sh
fulgur -a --stream-checksum -o photos.tar.fg photos/
```

This command packs the directory into a tar stream and compresses it.
The first eight bytes tell the CLI to expect a directory. The next eight
tell the decoder to check the entire compressed stream, including the
order of its records.

![A checked directory archive in byte order. FGAR precedes FGIC and the compressed tar stream. The final XXH3-128 checksum covers FGIC and the compressed stream.](../assets/archive-flow.svg)

Run `fulgur --test photos.tar.fg` to check the archive without extracting it.
If you’re writing a reader, the [format reference](format.md) describes the
headers, block layouts and termination rules. A checksum can catch accidental
damage. It cannot establish who wrote the file.

## Working with files

- [Compress several files at once](usage.md#compress-and-restore-files) or
  [bundle them into one archive](usage.md#archive-a-directory).
- [Restore from a pipe](usage.md#streams-and-scripts) and handle partial output.
- [Choose a preset and backend](usage.md#compression-choices) using
  [measurements from real workloads](performance.md).

## Embedding the library

Start with the [C round trip](build.md#sdk-quick-start). The
[portable API](../include/fulgur.h) accepts byte buffers and synchronous
callbacks. For large streams, [limit the decoded output](build.md#restore-a-stream-with-an-output-limit)
before committing it to storage. The [CUDA header](../include/fulgur_cuda.h)
covers applications that already manage device memory.

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) · [Changelog](../CHANGELOG.md)
