# Using Fulgur

| Task | Start here |
| --- | --- |
| [Install](install.md) | Choose a Linux or Windows binary, package, or SDK, or [build from source](build.md). |
| [Compress](usage.md#compress-and-restore-files) | [Choose a preset](usage.md#compression-choices), process files individually or [pack a directory](usage.md#archive-a-directory). |
| [Restore](usage.md#verify-an-archive) | Test before extraction and [handle pipe output safely](usage.md#streams-and-scripts). |
| [Benchmark](benchmark.md) | Compare local tools on your files or read the [published results](performance.md). |
| [Integrate](build.md#sdk-quick-start) | Try the C SDK, [limit decoded output](build.md#restore-a-stream-with-an-output-limit), use [CUDA buffers](build.md#cuda-device-consumer) or [install Python bindings](../bindings/python/README.md). |
| [Format](format.md) | Identify wrappers, records, versions and checksums. |
| [Compatibility](compatibility.md) | Archive longevity, C API/ABI stability policy, and CUDA driver guarantees. |
| [Recover](../rescue/README.md) | Build the independent CPU decoder and recover a file or tar stream. |

## What’s inside an archive?

```sh
fulgur -a --stream-checksum -o photos.tar.fg photos/
```

This command packs the directory into a tar stream and compresses it.
The eight-byte FGAR header identifies the directory archive. The next
eight bytes open FGIC, which protects the order and contents of the inner
FULG or FBW stream with a trailing XXH3-128 checksum.

![A checked directory archive in byte order. FGAR precedes FGIC and the compressed tar stream. The final XXH3-128 checksum covers FGIC and the compressed stream.](../assets/archive-flow.svg)

Run `fulgur --test photos.tar.fg` to check the archive without extracting it.
If you’re writing a reader, the [format reference](format.md) describes the
headers, block layouts and termination rules. A checksum can catch accidental
damage. It cannot establish who wrote the file.

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) · [Changelog](../CHANGELOG.md)
