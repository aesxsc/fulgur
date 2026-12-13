# Contributing to Fulgur

Start with the [build guide](docs/build.md) and run the local test suite
with `ctest --test-dir build --output-on-failure`. A software-only build
is enough for work on the portable decoder and ordinary CLI workflows.
For a CUDA change, also run the relevant tests on a supported GPU.

Report ordinary bugs in the public repository's Issues tab. Include the
Fulgur version, operating system, command or SDK calls, expected behavior,
and error output. For a CUDA issue, also include the GPU and driver version.
Use a small input you can share. An archive can contain sensitive filenames
and data even when compressed. Use the [private reporting process](SECURITY.md)
for suspected security vulnerabilities.

Include a regression test for behavior changes. Preserve portable decoding
and existing archive compatibility. For performance changes, record the
hardware, input, commands and timing boundary. Verify byte-exact restoration
before reporting speed or size. See the [performance notes](docs/performance.md)
for a reproducible comparison.
