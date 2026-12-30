# Contributing to Fulgur

Contributions are welcome, including CPU-only work. All contributions are
licensed under Fulgur's [BSD 3-Clause License](LICENSE).

## Source layout

| Path | Contents |
| --- | --- |
| `include/` | Public C11 (`fulgur.h`) and CUDA device (`fulgur_cuda.h`) headers |
| `src/` | Core codecs (`FULG`, `FBW`), CPU and CUDA encoders/decoders, hybrid routing |
| `cli/` | `fulgur` CLI, directory archives (`libarchive`), GPU session worker, `fulgur bench` |
| `rescue/` | Zero-dependency 3-file C++20 offline rescue decoder |
| `bindings/python/` | CPython extension, `fulgur.open()` streaming, CUDA array interface |
| `tests/` | CTest suites (`fast`, `extended`, `release`) and 21 frozen `0.1.0` fixtures |
| `bench/` | Benchmark harnesses and public JSON baselines |
| `release/` | Linux, Windows, and macOS packaging, package-manager manifests, SBOM |

## Build and test locally

Push and pull-request CI (`.github/workflows/ci.yml`) runs Linux CPU builds
(including directory archives), shared-library ABI checks, universal installer
end-to-end tests, Clang ASan/UBSan tests, Python binding tests, and packaging
checks. Run local tests for CUDA or Windows paths before opening a PR.

### Quick CPU build (no CUDA Toolkit or libarchive required)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFULGUR_CUDA=OFF -DFULGUR_ARCHIVE=OFF
cmake --build build
ctest --test-dir build -L fast --output-on-failure
```

Directory archive support (`-DFULGUR_ARCHIVE=ON`, the default) requires
`libarchive >= 3.8`. On Debian 12 or Ubuntu 22.04/24.04, bootstrap the pinned
version first:

```sh
cmake -D "WORK_DIR=$PWD/build-archive/deps" -P release/libarchive.cmake
cmake -S . -B build-archive -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -C build-archive/deps/fulgur-libarchive.cmake -DFULGUR_ARCHIVE=ON
cmake --build build-archive
ctest --test-dir build-archive --output-on-failure
```

If you change decoder code under `src/` or `include/fulgur.h`, regenerate and
verify the standalone rescue snapshot:

```sh
python3 rescue/refresh.py
python3 tests/rescue_compat.py build/fulgur --rescue-bin build/fulgur-rescue
```

For decoder or parser changes, also run the sanitizer-backed fuzz target in
[`docs/build.md`](docs/build.md#decoder-fuzzing).

## Submitting a change

1. Fork the repository, create a branch from `main`, and keep commits focused.
2. Open a pull request describing the problem, approach, and local test
   commands you ran (note any CUDA or Windows paths you could not run locally).
3. **Format or ABI changes:** Open an issue first. Any wire extension must
   preserve decoding of all `0.1.0+` archives and add a frozen vector to
   [`tests/fixtures/`](tests/fixtures/README.md).
4. **Performance changes:** Include reproducible before-and-after measurements
   with byte-exact verification and report any losing categories.

## Report a bug

Open an issue with `fulgur -V -v`, OS, exact command or SDK call, expected
behavior, and error output (plus GPU and driver version for CUDA issues). Use a
small non-sensitive reproducer. For security issues, see
[`SECURITY.md`](SECURITY.md).

## Share benchmark results

```text
Fulgur and peer versions, exact commands:
OS, CPU, GPU, driver, and storage:
Input source, file count, and total bytes:
Backend, preset, threads, and GPU session state:
Timed work (startup, I/O, transfers, synchronization):
Trial count, median, range, and compressed bytes:
Byte comparison method and outcome:
```
