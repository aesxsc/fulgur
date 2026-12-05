# Optional CUDA BWT dependency

The tested optional encoder links libbsc 3.4.1, Git revision 6542faa, from the upstream libbsc repository. Its libcubwt implementation provides the CUDA Burrows-Wheeler transform. Both are licensed under Apache License 2.0. The upstream libbsc distribution also contains libsais with the LLVM exception.

- libbsc, copyright 2009–2026 Ilya Grebnov.
- libcubwt, copyright 2022–2025 Ilya Grebnov.
- libsais, copyright 2021–2026 Ilya Grebnov.

The corresponding upstream license copies are shipped with optional encoder builds. The public Fulgur API and CPU decoder use Fulgur's BSD-3-Clause license. [libbsc sources](https://github.com/IlyaGrebnov/libbsc/tree/6542faa)
