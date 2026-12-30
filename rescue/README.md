# Recover a Fulgur file offline

Save `fulgur_rescue.cpp`, `decoder.h`, and `xxhash.h` together with your
backups. You need only a C++20 compiler and its standard runtime — recovery
works offline without an installed copy of Fulgur.

Run each example from the source root. Place `backup.fg` in `rescue/`
and choose a **new output name** in a trusted directory.

```sh
cd rescue &&
  c++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue &&
  ./fulgur-rescue --info backup.fg &&
  ./fulgur-rescue --test backup.fg &&
  ./fulgur-rescue backup.fg recovered &&
  sha256sum recovered
```

On Windows, run `cd rescue` in an x64 Developer Command Prompt, then:

```bat
cl /std:c++20 /O2 /EHsc fulgur_rescue.cpp /Fe:fulgur-rescue.exe
```

**Discard all output unless recovery exits with status zero.** Named output
refuses existing files, and interruptions can leave partial files. For a pipe,
use `cd rescue && ./fulgur-rescue - - < backup.fg > recovered-from-pipe`.
Redirection can overwrite files and emit bytes before final verification.

`--info` scans framing and any `FGIC` checksum. `--test` decodes fully without
writing output. Recovery verifies record checksums and any whole-stream
XXH3-128 checksum. Bare streams can lose or reorder intact records undetected;
compare SHA-256 against a trusted original digest when available. Limit
available output space on untrusted inputs. Memory scales with block size —
an `FBW v56` member can expand up to 1 GiB and use up to 2.5 GiB for inverse
sort links.

## Directory archives

For `FGAR` (usually `.tar.fg`), recovery writes the original POSIX tar/PAX
stream. Inspect paths and links and extract only trusted contents into a new
directory:

```sh
cd rescue &&
  ./fulgur-rescue files.tar.fg files.tar &&
  tar -tvf files.tar
```

```sh
cd rescue && mkdir restored && tar -xf files.tar -C restored
```

## Compatibility and maintenance

Reads `FULG` versions `7`, `10`, `17`, `19`, and nested `49`, `FBW` version
`56`, `FGIC` version `3`, and `FGAR` version `1`. See the
[wire specification](../docs/format.md) and
[permanent fixtures](../tests/fixtures/). Only one complete stream per input
is accepted. Keep the original if the version is newer or recovery fails.

Maintainers regenerate the snapshot from the repository root with
`python3 rescue/refresh.py`. The compatibility suite verifies that `rescue/`
matches the library sources and builds from only the three C++ files. Recovery
itself requires no Python.
