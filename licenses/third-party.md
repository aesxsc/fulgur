# Third-party licenses

| Component | Where it is used | License or accompanying materials |
| --- | --- | --- |
| xxHash v0.8.4 | Stream checksums in the library, CLI, and rescue reader | [BSD-2-Clause](xxhash-BSD-2-Clause.txt) |
| libarchive 3.8.11 | Tar/PAX support in Linux and Windows CLI packages | Upstream `COPYING` with component notices |
| libcubwt from libbsc 3.4.1 (`6542faa`) | Optional CUDA BWT encoder in CUDA CLI and SDK builds | [Apache-2.0](Apache-2.0.txt) |
| libsais in the same source distribution | Upstream libbsc dependency notices in CUDA BWT packages | [Apache-2.0 with LLVM exception](libsais-Apache-2.0-LLVM.txt) |
| NVIDIA CUDA runtime | Universal CUDA executables and consolidated SDKs | NVIDIA CUDA license (`NVIDIA-CUDA-LICENSE`) |
| GCC runtime libraries | Linux binaries linked with static GCC runtime code | GCC copyright, GPL, and GCC Runtime Library Exception |
| musl 1.2.5 | Static Linux CPU fallback (`fulgur-linux-x86_64-static`) | MIT |

## Stream checksum

The library includes the unmodified xxHash v0.8.4 header, copyright
2012–2023 Yann Collet, under the BSD 2-Clause license. The pinned revision is
`c87183a77d67f7d37e3d2d1b7eaac5e7c695e4f0` and the header's SHA-256 is
`3dc8d161e867a62d3417f7885b55fdaded8b7b497e2f165d05c94f4fe24f2ca4`. Runtime and
SDK packages include [xxhash-BSD-2-Clause.txt](xxhash-BSD-2-Clause.txt).
[Upstream source](https://raw.githubusercontent.com/Cyan4973/xxHash/c87183a77d67f7d37e3d2d1b7eaac5e7c695e4f0/xxhash.h)

## Optional CUDA BWT dependency

The optional CUDA Extreme encoder uses `libcubwt` from `libbsc` 3.4.1, Git
revision `6542faa`, under Apache License 2.0 (alongside upstream `libsais`
notices under Apache-2.0 with LLVM exception):

- `libbsc`, copyright 2009–2026 Ilya Grebnov.
- `libcubwt`, copyright 2022–2025 Ilya Grebnov.
- `libsais`, copyright 2021–2026 Ilya Grebnov.

The public Fulgur API, CPU encoder, and CPU/rescue decoders use Fulgur's
BSD-3-Clause license. [libbsc sources](https://github.com/IlyaGrebnov/libbsc/tree/6542faa)

## CLI archive & static fallback dependencies

Linux and Windows CLI packages statically link `libarchive` 3.8.11 for standard
tar/PAX directory archives and install its `COPYING` notice. The compression
library itself (`libfulgur`) does not link `libarchive`.
[libarchive release](https://github.com/libarchive/libarchive/releases/tag/v3.8.11)

The zero-dependency static Linux fallback (`fulgur-linux-x86_64-static`) is
built against MIT-licensed `musl` 1.2.5 and links `libarchive` and `xxHash`
with no NVIDIA CUDA code or glibc LGPL relink obligation.
