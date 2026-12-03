# Fulgur

Fulgur is an experimental CUDA lossless compressor with a portable CPU decoder, C ABI, and streaming CLI. It encodes independently decodable LZ records and uses fixed-size batches so file size is independent of device memory requirements. See the [benchmark protocol](bench/PROTOCOL.md) and the [experimental format](docs/format.md).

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
build-ninja/fulgur.exe -d -o restored.bin input.bin.fg
build-ninja/fulgur.exe --help
```

File output is staged beside its destination and published on success. Existing output requires `-f`. Standard input uses `-` and standard output uses `-c`. When piping with older PowerShell versions, use a binary-safe process runner for the pipe.

## Library

Include [fulgur.h](include/fulgur.h) and link the `libfulgur` CMake target. Create one `fg_encoder` per concurrent compression operation and reuse it across requests. `fg_compress_bound` sizes an output buffer and returns zero if the bound overflows. The buffer decoder accepts caller-provided storage. The stream decoder uses bounded record storage and callbacks for arbitrarily long streams. Decode is synchronous, requires no context, and can run concurrently on independent buffers.

See the API header for ownership, status, and callback semantics. Discard output on failure. The format is experimental; future incompatible changes will change the version.

The Fulgur source is BSD-3-Clause. CUDA toolkit components, including the bundled CCCL headers used at build time, are subject to their respective NVIDIA and CCCL licenses. Baseline tools and corpora are acquired separately and retain their own terms.
