# Offline recovery

Save `fulgur_rescue.cpp`, `decoder.h`, and `xxhash.h` alongside long-term
backups. Recovery requires only a C++20 compiler and standard library, with no
external dependencies or installed copy of Fulgur.

Place `backup.fg` in `rescue/` and choose a new output filename in a trusted
directory:

```sh
cd rescue &&
  c++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue &&
  ./fulgur-rescue --info backup.fg &&
  ./fulgur-rescue --test backup.fg &&
  ./fulgur-rescue backup.fg recovered &&
  sha256sum recovered
```

On Windows, from an x64 Developer Command Prompt inside `rescue/`:

```bat
cl /std:c++20 /O2 /EHsc fulgur_rescue.cpp /Fe:fulgur-rescue.exe
```

**Discard all output unless recovery exits 0.** Named output refuses to
overwrite existing files, and interruptions can leave partial files. For a
pipe, run `./fulgur-rescue - - < backup.fg > recovered`; redirection can emit
bytes before final verification.

`--info` scans framing and any `FGIC` checksum; `--test` decodes fully without
writing output. Recovery checks record checksums and any whole-stream XXH3-128
digest. Bare streams without `FGIC` cannot detect dropped or reordered records,
so compare SHA-256 against a trusted original digest when available. Memory
scales with block size: an `FBW v56` member can expand up to 1 GiB and require
up to 2.5 GiB for inverse sort links.

## Directory archives

For `FGAR` (typically `.tar.fg`), recovery writes the raw POSIX tar/PAX stream.
Inspect paths and links before extracting into a new directory:

```sh
cd rescue &&
  ./fulgur-rescue files.tar.fg files.tar &&
  tar -tvf files.tar
```

```sh
cd rescue && mkdir restored && tar -xf files.tar -C restored
```

## Compatibility and maintenance

Decodes `FULG` versions `7`, `10`, `17`, `19`, and nested `49`; `FBW` version
`56`; `FGIC` version `3`; and `FGAR` version `1`. See the
[wire specification](../docs/format.md) and
[frozen fixtures](../tests/fixtures/). Only one complete stream per input is
accepted.

Maintainers regenerate the snapshot from the repository root with
`python3 rescue/refresh.py`. The compatibility suite verifies that `rescue/`
matches the library sources and builds from only the three C++ files.
