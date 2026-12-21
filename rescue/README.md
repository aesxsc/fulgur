# Recover a Fulgur file offline

Keep this directory with your backups. From inside it, build with a C++20
compiler and its standard runtime. No downloads or installed Fulgur needed.
The two local headers contain the portable reader and xxHash with their licenses.

```sh
g++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue
```

You can substitute `clang++`. In a Windows x64 Developer Command Prompt try
`cl /std:c++20 /O2 /EHsc fulgur_rescue.cpp /Fe:fulgur-rescue.exe`.

```sh
./fulgur-rescue --info backup.fg
./fulgur-rescue --test backup.fg
./fulgur-rescue backup.fg recovered
./fulgur-rescue - - < backup.fg > recovered-from-pipe
sha256sum recovered
```

Use a new output name in a trusted directory. Shell redirection can overwrite
files. The reader refuses existing named outputs and attempts to remove failed
ones. An interruption can leave a partial file. Discard **all** output unless
the process exits with status zero. Pipe output can precede checksum verification.

`--info` scans framing and any FGIC checksum. Streaming means the format can
be read sequentially. FBW size is reported as unknown. `--test` fully decodes
without writing. Recovery also verifies record integrity and any whole-stream
XXH3-128 checksum. Bare streams can lose or reorder intact records undetected.
Compare the SHA-256 with a trusted original digest when available. Checksums
cannot authenticate data. Limit available output space on untrusted inputs.
Memory depends on block size, even for small compressed files. Allow several
GiB for a large Extreme member. A v56 block may expand to 1 GiB and
use up to 2.5 GiB for inverse sort links.

## Directory archives

For FGAR (usually `.tar.fg`) the result is the original POSIX tar/PAX stream.
The rescue reader verifies compression and leaves tar validation to your tar
tool. Inspect paths and links and extract only trusted contents in a new directory.

```sh
./fulgur-rescue files.tar.fg files.tar
tar -tf files.tar
mkdir restored
tar -xf files.tar -C restored
```

## Compatibility and audit scope

Reads FULG 1–7, 10, 12, 16–19, 35, 36, 49, 50 and 64, FBW 51, 53, 54 and 55,
FGIC 3 and FGAR 1. See the [wire specification](../docs/format.md) and
[permanent examples](../tests/fixtures/). Only one complete stream per input
is accepted. Keep the original if the version is newer or recovery fails.

Static review of the portable paths covered record and history limits, sizes
before allocation, entropy tables and lanes, offsets, bit shifts and padding,
BWT indexes, filter lengths, checksum scope and EOF handling. No new memory
safety defect was identified in the reviewed paths. The compatibility suite
uses exact digests, corruption and truncation cases. Linux sanitizer checks
and bounded mutation fuzzing provide sample coverage, not a proof of safety.

Maintainers can regenerate the snapshot from the repository root with
`python3 rescue/refresh.py`. The compatibility test checks it for drift and
builds from only the three C++ files. Recovery itself requires no Python.
