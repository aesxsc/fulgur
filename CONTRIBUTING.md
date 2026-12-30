# Contributing to Fulgur

Contributions are welcome — including CPU-only work. All contributions are
licensed under Fulgur's [BSD 3-Clause License](LICENSE).

## Source layout

| Path | Contents |
| --- | --- |
| `include/` | Public C11 (`fulgur.h`) and CUDA device (`fulgur_cuda.h`) headers |
| `src/` | Core codecs (`FULG`, `FBW`), CPU & CUDA encoders/decoders, hybrid routing |
| `cli/` | `fulgur` CLI, directory archives (`libarchive`), GPU session worker, `fulgur bench` |
| `rescue/` | Zero-dependency 3-file C++20 offline rescue decoder |
| `bindings/python/` | CPython extension, streaming `fulgur.open()`, CUDA array interface |
| `tests/` | CTest suites (`fast`, `extended`, `release`) and 21 frozen `0.1.0` fixtures |
| `bench/` | Reproducible benchmark harnesses and public JSON baselines |
| `release/` | Linux/Windows/macOS packaging, AUR/Homebrew/Scoop/WinGet, SBOM |

## Build and test locally

Note: Fulgur does **not** run hosted CI on pull requests — please run the local
checks below before opening a PR.

### Quick CPU build (no CUDA Toolkit or libarchive required)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFULGUR_CUDA=OFF -DFULGUR_ARCHIVE=OFF
cmake --build build
ctest --test-dir build -L fast --output-on-failure
```

To include directory archive support (`-DFULGUR_ARCHIVE=ON`, the default),
`libarchive >= 3.8` is required. On Debian 12 or Ubuntu 22.04/24.04 (which ship
older libarchive), bootstrap the pinned version first:

```sh
cmake -D "WORK_DIR=$PWD/build/deps" -P release/libarchive.cmake
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -C build/deps/fulgur-libarchive.cmake
cmake --build build
ctest --test-dir build --output-on-failure
```

If you modify decoder code under `src/`, regenerate and verify the standalone
rescue snapshot:

```sh
python3 rescue/refresh.py
python3 tests/rescue_compat.py build/fulgur --rescue-bin build/fulgur-rescue
```

For decoder or parser changes, also run the sanitizer-backed fuzz target
documented in [`docs/build.md`](docs/build.md#decoder-fuzzing).

## Submitting a change

1. Fork the repository, create a branch from `main`, and keep commits focused.
2. Open a pull request describing the problem, your approach, and the exact
   commands/tests you ran (if you could not test a CUDA or Windows path, note
   that in the PR).
3. **Format or ABI changes:** Open an issue first to discuss compatibility.
   Any format extension must preserve permanent decoding of all `0.1.0+`
   archives and add a frozen vector to [`tests/fixtures/`](tests/fixtures/README.md).
4. **Performance changes:** Include reproducible before-and-after measurements
   with byte-exact verification and report any losing categories.

## Report a bug

Open an issue with your Fulgur version (`fulgur -V -v`), OS, exact command or
SDK call, expected behavior, and error output (plus GPU and driver version for
CUDA issues). Use a small non-sensitive reproducer. For suspected security
vulnerabilities, follow [`SECURITY.md`](SECURITY.md).

## Share benchmark results

```text
Fulgur and peer versions, exact commands:
OS, CPU, GPU, driver and storage:
Input source, file count and total bytes:
Backend, preset and GPU session state:
Timed work (startup, I/O, transfers, synchronization):
Trial count, median, range and compressed bytes:
Byte comparison method and outcome:
```
