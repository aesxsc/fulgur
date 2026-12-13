# Fulgur documentation

![Files, tar archives and application buffers enter the CPU or CUDA encoder. Their .fg streams are restored by a portable CPU decoder.](../assets/archive-flow.svg)

| For | Start here |
| --- | --- |
| Installing a binary or SDK | [Installation](install.md) |
| Compressing, restoring or scripting | [Command reference](usage.md) |
| Building from source or linking the library | [Build and C SDK](build.md) |
| Reading or writing the archive format | [Format reference](format.md) |
| Choosing a backend for a workload | [Performance and reproducibility](performance.md) |

## Source map

- [`cli/`](../cli/) contains the command-line tools and directory archive handling.
- [`include/`](../include/) contains the public C and CUDA headers.
- [`src/`](../src/) contains the codecs, backends and stream implementation.
- [`bench/`](../bench/) contains the benchmark and replay tooling.
- [`release/`](../release/) contains the package builders and release notes.
