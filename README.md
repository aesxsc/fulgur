# Fulgur

Fulgur is an experimental CUDA lossless compressor with a portable CPU decoder, C ABI, and streaming CLI. The high preset uses ordered LZ matching, separate rANS control models, and up to 8 MiB of linked history. The encoder reuses fixed-size GPU batches to bound resource use for inputs of any file size. See the [benchmark protocol](bench/PROTOCOL.md) and the [experimental format](docs/format.md).

- **Fast** uses independent 8 KiB LZ records.
- **Balanced** uses 16 KiB records with byte rANS.
- **High** adds linked history, repeat distances, and separate rANS models for literals and match fields.

## Build on Windows

Use an x64 Visual Studio 2022 Developer PowerShell with MSVC, Ninja, CMake, and CUDA Toolkit 13.3. The tested configuration targets SM 8.9. Set `CMAKE_CUDA_ARCHITECTURES` explicitly for another supported GPU.

```powershell
cmake -S . -B build-ninja -G Ninja "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DCMAKE_BUILD_TYPE=Release
cmake --build build-ninja
ctest --test-dir build-ninja --output-on-failure
```

Add `-DBUILD_SHARED_LIBS=ON` for a DLL. For a CPU-only build, configure with `-DFULGUR_CUDA=OFF`. It uses the same decoder, header, and executable commands without a CUDA runtime dependency. Examples:

```powershell
build-ninja/fulgur.exe -l balanced input.bin
build-ninja/fulgur.exe -l high -o input-high.fg input.bin
build-ninja/fulgur.exe -d -o restored.bin input.bin.fg
build-ninja/fulgur.exe --help
```

File output is staged beside its destination and published on success. Existing output requires `-f`. Standard input uses `-` and standard output uses `-c`. When piping with older PowerShell versions, use a binary-safe process runner for the pipe.

## Library

Include [fulgur.h](include/fulgur.h) and link the `libfulgur` CMake target. Create one `fg_encoder` per concurrent compression operation and reuse it across requests. `fg_compress_bound` sizes an output buffer and returns zero if the bound overflows. The buffer decoder accepts caller-provided storage. The stream decoder uses bounded record storage and callbacks for arbitrarily long streams. Decode is synchronous, requires no context, and can run concurrently on independent buffers.

For manual linking and use outside the source tree, run `cmake --install build-ninja --prefix out/fulgur`. The install contains the header, library, executable, and BSD license. Integrators distributing CUDA builds should document the runtime dependencies of their selected toolkit and build.

See the API header for ownership, status, and callback semantics. Discard output on failure. The format is experimental; future incompatible changes will change the version.

## Reproduce benchmarks

Populate `data/dev` with `py -3 bench/corpus.py` and run the file suite with `py -3 bench/run.py out/fulgur-cli.json --suite fulgur --fulgur build-ninja/fulgur.exe --preset fast --preset balanced --preset high`. Run `./bench/prepare.ps1` to acquire and verify the official [Zstandard 1.6.0](https://github.com/meta/zstd/releases/tag/v1.6.0) and [7-Zip 26.06](https://github.com/ip7z/7zip/releases/tag/26.06) x64 benchmark binaries.

Configure `-DFULGUR_BENCHMARK=ON` to build `fg_bench`. It reports host and CUDA-event timings for verified file buffers. Run `./bench/prepare.ps1 -Nvcomp` for the optional NVIDIA reference. Set `FULGUR_NVCOMP_ROOT` to the printed directory and add its `bin` subdirectory to the benchmark process PATH. Fulgur's CLI and library build independently of nvCOMP.

The Fulgur source is BSD-3-Clause. CUDA toolkit components, including the bundled CCCL headers used at build time, are subject to their respective NVIDIA and CCCL licenses. Baseline tools and corpora are acquired separately and retain their own terms.
