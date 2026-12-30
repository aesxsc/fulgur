# Using Fulgur

| Task | Start here |
| --- | --- |
| [Install](install.md) | Choose a binary, package repository, or SDK, or [build from source](build.md). |
| [Compress](usage.md#compress-and-restore-files) | [Choose a preset](usage.md#compression-choices), process files individually, or [pack a directory](usage.md#archive-a-directory). |
| [Restore](usage.md#verify-an-archive) | Test before extraction and [handle pipe output safely](usage.md#streams-and-scripts). |
| [Benchmark](benchmark.md) | Compare local tools on your files or read the [published results](performance.md). |
| [Integrate](build.md#sdk-quick-start) | Use the C SDK, [limit decoded output](build.md#restore-a-stream-with-an-output-limit), compress [CUDA buffers](build.md#cuda-device-consumer), or [install Python bindings](../bindings/python/README.md). |
| [Format](format.md) | Wire framing, block layouts, versions, and checksums. |
| [Compatibility](compatibility.md) | Permanent decoding guarantee, C ABI policy, and CUDA driver support. |
| [Recover](../rescue/README.md) | Compile the 3-file standalone C++20 decoder offline. |

## What is inside an archive?

```sh
fulgur -a --stream-checksum -o photos.tar.fg photos/
```

This command packs the directory into a tar stream and compresses it. The
8-byte `FGAR` header identifies the directory archive. The next 8 bytes open
`FGIC`, which protects the order and contents of the inner `FULG` or `FBW`
stream with a trailing XXH3-128 checksum.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/archive-flow-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/archive-flow-light.svg">
  <img alt="A checked directory archive in byte order: FGAR, FGIC, compressed tar stream, and trailing XXH3-128 checksum" src="../assets/archive-flow-light.svg" width="100%">
</picture>

Run `fulgur --test photos.tar.fg` to verify an archive without extracting it.
See the [format reference](format.md) for header and block layouts. Checksums
detect accidental corruption; they do not authenticate the sender.

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) · [Changelog](../CHANGELOG.md)
