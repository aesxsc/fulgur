# Third-party licenses

| Component | Where it is used | License or accompanying materials |
| --- | --- | --- |
| xxHash v0.8.4 | Stream checksums in the library, CLI and rescue reader | [BSD-2-Clause](xxhash-BSD-2-Clause.txt) |
| libarchive 3.8.11 | Tar/PAX support in both Linux portable CLI packages and the Windows archive CLI | Upstream `COPYING` with component notices |
| libcubwt from libbsc 3.4.1 (`6542faa`) | Optional CUDA BWT encoder in CUDA CLI and SDK builds | Apache-2.0 |
| libsais in the same source distribution | Upstream libbsc dependency notices in CUDA BWT packages | Apache-2.0 with LLVM exception |
| NVIDIA CUDA runtime | CUDA executables and applications linked with the static CUDA runtime | NVIDIA CUDA license and supplement |
| GCC runtime libraries | Linux binaries linked with GCC runtime code | GCC copyright, GPL and applicable GCC Runtime Library Exception notices |
| GNU libc 2.41 | Static Linux CPU executable | LGPL-2.1+ and the matching Linux relink archive |

For standalone Linux downloads, keep `Fulgur-0.1.0-rc.4-linux-NOTICES.txt`
with the executables. The static CPU build also has a
[relink kit](../release/distribution.md#standalone-linux-builds).
Check the notices for the exact build you redistribute.

## Stream checksum

The library includes the unmodified xxHash v0.8.4 header, copyright
2012–2023 Yann Collet, under the BSD 2-Clause license. The pinned revision is
`c87183a77d67f7d37e3d2d1b7eaac5e7c695e4f0` and the header's SHA-256 is
`3dc8d161e867a62d3417f7885b55fdaded8b7b497e2f165d05c94f4fe24f2ca4`. Runtime and SDK packages include the
[license notice](xxhash-BSD-2-Clause.txt).
[Upstream source](https://raw.githubusercontent.com/Cyan4973/xxHash/c87183a77d67f7d37e3d2d1b7eaac5e7c695e4f0/xxhash.h)

## Optional CUDA BWT dependency

The optional CUDA encoder uses libcubwt from libbsc 3.4.1, Git revision 6542faa. libcubwt provides the CUDA Burrows-Wheeler transform and is licensed under Apache License 2.0. Builds can compile libcubwt directly or link a CUDA-enabled libbsc. The upstream libbsc distribution also contains libsais with the LLVM exception.

- libbsc, copyright 2009–2026 Ilya Grebnov.
- libcubwt, copyright 2022–2025 Ilya Grebnov.
- libsais, copyright 2021–2026 Ilya Grebnov.

The corresponding upstream license copies are shipped with optional encoder builds. The public Fulgur API and CPU decoder use Fulgur's BSD-3-Clause license. [libbsc sources](https://github.com/IlyaGrebnov/libbsc/tree/6542faa)

## CLI archive dependency

Both Linux portable CLI editions and the Windows CLI use libarchive 3.8.11 for the standard tar/PAX
layer in the CLI. Its source distribution includes BSD-style and other
component notices and the build installs its `COPYING` file. The compression
library itself does not link libarchive. [libarchive release](https://github.com/libarchive/libarchive/releases/tag/v3.8.11)

The standalone CPU executable includes GNU libc 2.41 (LGPL-2.1 or later).
The Linux notices file includes its license and the GCC runtime notices.
The matching Linux relink archive contains the glibc source, Debian changes,
relinkable objects and instructions. Keep both files with redistributions
of the static executable.
