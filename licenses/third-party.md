# Optional CUDA BWT dependency

The optional CUDA encoder uses libcubwt from libbsc 3.4.1, Git revision 6542faa. libcubwt provides the CUDA Burrows-Wheeler transform and is licensed under Apache License 2.0. Builds can compile libcubwt directly or link a CUDA-enabled libbsc. The upstream libbsc distribution also contains libsais with the LLVM exception.

- libbsc, copyright 2009–2026 Ilya Grebnov.
- libcubwt, copyright 2022–2025 Ilya Grebnov.
- libsais, copyright 2021–2026 Ilya Grebnov.

The corresponding upstream license copies are shipped with optional encoder builds. The public Fulgur API and CPU decoder use Fulgur's BSD-3-Clause license. [libbsc sources](https://github.com/IlyaGrebnov/libbsc/tree/6542faa)

## CLI archive dependency

The supported Windows build uses libarchive 3.8.11 for the standard tar/PAX
layer in the CLI. Its source distribution includes BSD-style and other
component notices and the build installs its `COPYING` file. The compression
library itself does not link libarchive. [libarchive release](https://github.com/libarchive/libarchive/releases/tag/v3.8.11)
