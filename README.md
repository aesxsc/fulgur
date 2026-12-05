# Fulgur

Fulgur is an experimental CUDA lossless compressor with a portable CPU decoder, C ABI, and streaming CLI. The high preset uses ordered LZ matching, separate rANS control models, and up to 8 MiB of linked history. The encoder reuses fixed-size GPU batches to bound resource use for inputs of any file size. On the frozen validation corpus, the optional max-ratio preset encoded at 126.2 MB/s and stored 6.68% fewer bytes than full-CPU LZMA2 at 31.1 MB/s. The Zstandard 3 throughput target remains open. [Integrated validation](bench/results/production-v53-frozen.md) [Benchmark protocol](bench/PROTOCOL.md) [Format](docs/format.md)

- **Fast** uses independent 8 KiB LZ records.
- **Balanced** uses 16 KiB records with byte rANS.
- **High** adds linked history, repeat distances, and separate rANS models for literals and match fields.
- **Max-ratio** uses FBW v53, with GPU block sorting or adaptive LZ selected per member. It requires the optional encoder build.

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

Configure with `-DFULGUR_FRONTIER_PARSER=ON` to try the parallel GPU parser with the `high` preset. It writes the existing v7 format and needs no decoder changes. On the 712 MB development stream it encoded at 1,162–1,182 MB/s and stored 1,015 additional bytes compared with the default parser. [Trial data](bench/results/neon-verified-parse-frontier-stream.json)

### Optional max-ratio encoder

Build a CUDA-enabled libbsc using the version in the [third-party notices](licenses/third-party.md). Supply the library and its libcubwt header in an isolated include directory. This keeps the upstream file named `version` outside the C++ standard header search path.

```powershell
$headerDir = (New-Item -ItemType Directory -Force out/cubwt-headers).FullName
Copy-Item -LiteralPath tools/libbsc/libbsc/bwt/libcubwt/libcubwt.cuh -Destination $headerDir
cmake -S . -B build-bwt-ninja -G Ninja "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DCMAKE_BUILD_TYPE=Release -DFULGUR_BWT=ON -DFULGUR_LIBCUBWT_INCLUDE_DIR="$headerDir" -DFULGUR_LIBBSC_LIBRARY="$PWD/build-bsc-ninja/libbsc.lib"
cmake --build build-bwt-ninja
ctest --test-dir build-bwt-ninja --output-on-failure
build-bwt-ninja/fulgur.exe -l max-ratio -o input-max.fg input.bin
```

`FG_MAX_RATIO` returns `FG_UNSUPPORTED` in builds with the optional encoder disabled. Each FBW member consumes at most 64 MiB of input. Each context reuses its GPU and host workspaces. The CUDA-free build can decode its output.

## Library

Include [fulgur.h](include/fulgur.h) and link the `libfulgur` CMake target. Create one `fg_encoder` per concurrent compression operation and reuse it across requests. `fg_compress_bound` sizes an output buffer and returns zero if the bound overflows. The buffer decoder accepts caller-provided storage. The stream decoder uses bounded record storage and callbacks for arbitrarily long streams. Decode is synchronous, requires no context, and can run concurrently on independent buffers. Both decode APIs and the CLI recognize FBW v51 and v53 archives. The default build writes FULG v7.

For manual linking and use outside the source tree, run `cmake --install build-ninja --prefix out/fulgur`. The install contains the header, library, executable, and BSD license. Integrators distributing CUDA builds should document the runtime dependencies of their selected toolkit and build.

See the API header for ownership, status, and callback semantics. Discard output on failure. The format is experimental; future incompatible changes will change the version.

## Reproduce benchmarks

Install the benchmark monitor with `py -3 -m pip install psutil`. Populate `data/dev` with `py -3 bench/corpus.py` and run the file suite with `py -3 bench/run.py out/fulgur-cli.json --suite fulgur --fulgur build-ninja/fulgur.exe --preset fast --preset balanced --preset high`. Acquire the official x64 comparator binaries with `py -3 bench/exclusive.py --resource -- pwsh -NoProfile -File bench/prepare.ps1`. [Zstandard 1.6.0](https://github.com/meta/zstd/releases/tag/v1.6.0) [7-Zip 26.06](https://github.com/ip7z/7zip/releases/tag/26.06)

Configure `-DFULGUR_BENCHMARK=ON` to build `fg_bench`. Run it through `py -3 bench/exclusive.py -- build-ninja/fg_bench.exe FILE ...` for verified host and CUDA-event measurements. Pass `-Nvcomp` to the gated preparation command for the optional NVIDIA reference. Set `FULGUR_NVCOMP_ROOT` to the printed directory and add its `bin` subdirectory to the benchmark process PATH. [Benchmark protocol](bench/PROTOCOL.md)

The Fulgur source is BSD-3-Clause. CUDA toolkit components, including the bundled CCCL headers used at build time, are subject to their respective NVIDIA and CCCL licenses. Baseline tools and corpora are acquired separately and retain their own terms.
