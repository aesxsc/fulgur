# Contributing to Fulgur

## Test a change on CPU

Follow the [CPU build prerequisites](docs/build.md#cpu-build). From the
source root, build and test without a CUDA Toolkit or GPU.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFULGUR_CUDA=OFF &&
  cmake --build build &&
  ctest --test-dir build --output-on-failure &&
  cmake --install build --prefix "$PWD/out/install"
```

For SDK changes, [build the installed stream consumer](docs/build.md#stream-a-file)
and compare its restored output. Test CUDA changes on supported hardware.

Include a regression test for behavior changes. Preserve portable decoding
of existing archives. For a format extension, add a [compatibility fixture](tests/fixtures/README.md)
with generation notes, lengths and hashes. Keep existing fixtures unchanged.
Check the CLI and independent reader from the source root.

```sh
python3 tests/rescue_compat.py build/fulgur c++
```

## Report a bug

Report ordinary bugs in the public repository's Issues tab. Include the
Fulgur version, operating system, command or SDK calls, expected behavior,
and error output. For a CUDA issue, also include the GPU and driver version.
Use a small input you can share. An archive can contain sensitive filenames
and data even when compressed. Use the [private reporting process](SECURITY.md)
for suspected security vulnerabilities.

## Share benchmark results

Copy this template into your report. Verify every restore before reporting
size or speed and include cases where performance regressed. The
[benchmark guide](docs/benchmark.md) explains the timing boundaries.

```text
Fulgur and peer versions, exact commands:
OS, CPU, GPU, driver and storage:
Input source, file count and total bytes:
Backend, preset and GPU session state:
Timed work (startup, I/O, transfers, synchronization):
Trial count, median, range and compressed bytes:
Byte comparison method and outcome:
```
