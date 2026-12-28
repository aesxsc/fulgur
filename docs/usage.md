# Fulgur on the command line

## Compress and restore files

With an existing `report.bin` and two unused output names, run

```sh
fulgur --verify report.bin &&
  fulgur -d -o report.restored report.bin.fg &&
  cmp report.bin report.restored
```

Fulgur keeps the original. It reads back the staged archive before publishing
`report.bin.fg`. The separate restore lets you compare the result yourself.

| To check an existing archive | Command |
| --- | --- |
| Inspect framing, sizes and the FGIC checksum if present, without decoding | `fulgur --info report.bin.fg` |
| Decode fully and check integrity without writing restored data | `fulgur --test report.bin.fg` |

For a quick option list, run `fulgur --help`.
The installed Linux reference is `man fulgur`.
Run `fulgur -V` or `fulgur --version` to check the build version. Combine with
`-v` (`fulgur -V -v`) for compiled feature lines or `--json` (`fulgur -V --json`)
for machine-readable capabilities without initializing CUDA.

Long options that take a value accept a space or an equals sign, including
in `fulgur bench`. For example, `--level high`, `--preset high`, `--level=high`
and `-lhigh` select the same preset. Use named presets instead of numbers.

For files and streams, `--output=FILE`, `-o FILE` and `-oFILE` set the
destination. You can group short flags as in `-dc`. Within a group, `-l`
or `-o` takes the rest of the argument as its value, or the next argument
if nothing follows. For example, `fulgur -qclhigh input` compresses quietly
to stdout and `fulgur -doresult input.fg` restores to `result`.

[Files](#compress-and-restore-files) · [Directories](#archive-a-directory) ·
[Integrity](#verify-an-archive) · [Pipes](#streams-and-scripts) ·
[Presets and backends](#compression-choices)

### Verify before publishing

Run `fulgur --verify report.bin` to reopen the closed staging file and decode
it with the portable CPU decoder, including after CUDA compression. Fulgur
compares every byte and the exact length with the open source file using a
256 KiB comparison buffer. It rechecks file identity, size and modification
times. A mismatch or decode failure discards the staged output and preserves
the source and any previous destination, even with `--force`.

Use `--verify` with named inputs and a named output. Save stdin to a file
first. For an existing archive use `--test`.

For `fulgur --verify logs/` or `-a --verify`, Fulgur compares the decoded
tar stream's length and XXH3-128 digest with those of the exact tar bytes
fed to the encoder. It uses bounded memory and creates no temporary tar.
This checks the generated stream without rereading the directory or comparing
each member to disk.

### Remove regular files after success

Fulgur keeps sources by default (`-k`, `--keep`). With `--rm`, it syncs and
publishes each named output, checks that the published output inode matches the
staged file, and verifies the source did not change before removing it. A sync
or verification failure leaves the source in place.

- Compression automatically performs the full readback verification above for
  every file, including batch and recursive jobs.
- Decompression requires a successful decode and checks all integrity metadata
  present in the stream (`FGIC` whole-stream checksum and per-record checksums).
- Single-file permissions and timestamps are preserved across both compression
  and decompression (see [Permissions and timestamps](#permissions-and-timestamps)).
- Symbolic links, directory archives, stdin, and stdout are rejected by `--rm`
  (both the symlink and its target remain untouched).
- Destructive operations assume the source and destination directories are not
  concurrently modified by other processes.

### Terminal output

Fulgur detects terminal capabilities once per stream and renders the CLI and
`fulgur bench` consistently.

| Decision | Rule |
| --- | --- |
| Color off | `--color=never`, `-q`, `--json`, or binary output (`-c`, `-o -`, `-O`) for that stdout stream |
| Color forced | `--color=always`, or nonempty `CLICOLOR_FORCE` or `FORCE_COLOR` (additive) |
| Color auto | Stream is a TTY, `NO_COLOR` is unset or empty, and `TERM` is not `dumb` |
| Truecolor | Color is on and `COLORTERM` is `truecolor` or `24bit` (or `WT_SESSION` is set on Windows Terminal); otherwise ANSI-16 |
| UTF-8 glyphs | POSIX: UTF-8 `LC_CTYPE` with `TERM` not `linux`; Windows: console code page 65001. `FULGUR_ASCII=1` forces ASCII |
| Progress | `--progress=auto` (default): stderr is a TTY, `TERM` is not `dumb`, and neither `-q` nor `--json`/`--jsonl` is set. `--progress=always` forces progress unless `-q` is set; `--progress=never` disables it |
| Width | Terminal size from `ioctl` or the console API, then `COLUMNS`, then 80; clamped to 60–160 columns |

`--color=auto` styles each terminal stream independently. Redirected
diagnostics stay plain. `--color=always` forces styling, including captured
help and `--info` output, and `--color=never` disables styling. `NO_COLOR` on
its own disables color but not progress. `FULGUR_ASCII=1` keeps output in
7-bit ASCII with ASCII glyphs and bars. Below 60 columns Fulgur drops the
progress bar and ETA. `fulgur bench` accepts the same `--color` values and
honors the same environment variables. `-q` and `--json` disable styling and
progress. Binary output and `--version` stay plain.

### Multiple files

Pass several files to process them in one invocation. Use `--json` for
a JSON object or array on stdout,
or `--jsonl` for streaming newline-delimited JSON (one object per completed
item in constant memory) across `--info`, `--list`, `--test`, compression,
decompression, archiving, and extraction.

`--info` reads files and pipes through EOF with bounded memory. It checks
framing and verifies the whole-stream checksum when present. For FGAR it
shows the inner format and version (`inner_format` and `inner_version` in
JSON). Use `--test` to decode and check the contents.

Compression, archiving, decompression and inspection report `stored_pct` in
JSON. Successful readback adds `"verified": true` to the record. The stored
percentage is 100 times compressed bytes divided by decoded bytes, or
`null` for empty or unknown decoded sizes. Archives use the decoded tar size.
The existing `ratio_pct` uses output divided by input for codec operations
and compressed divided by decoded for inspection. Verbose decompression
reports restored bytes, elapsed time and throughput.

When an attempted operation fails, its JSON/JSONL record contains `path`,
`"ok": false`, and an `"error"` reason string when available. Preflight
validation errors (such as missing trees or colliding `--output-dir-flat`
destination names) abort before processing, writing the diagnostic to stderr
and exiting non-zero with no per-file JSON records. Batch results stay in input
order. Error messages still go to stderr, and the exit status signals failure.
Replacing an existing output file requires `--force`.
Files named as inputs in the same batch are protected even with `--force`.
### Permissions and timestamps

Staging files are always created privately at mode `0600` during writes and
readback verification, then finalized on the open file descriptor before
publication:

- **Single regular files (compress and decompress, including `-r` batches):**
  Fulgur preserves the input file's permission bits (`st_mode & 0777`,
  deliberately stripping setuid, setgid, and sticky bits) and access and
  modification timestamps (`futimens` on POSIX; creation, access, and write
  timestamps via `SetFileTime` on Windows). This ensures a `--rm` compress and
  decompress round trip keeps executable scripts (`0755`), read-only files
  (`0444`), and historical mtimes intact. Note that `.fg` single-file streams
  themselves do not store POSIX metadata internally; permissions and timestamps
  travel on the filesystem inode (use `-a` directory archives when metadata
  must survive transfer across filesystems that strip attributes).
- **Directory archives (`-a`), stdin-to-file, and single-file SFX extraction:**
  Named output files default to mode `0600` (honoring a stricter umask) so
  archive payloads cannot transiently expose private files. `--sfx` launchers
  apply `(0755 & ~umask) | 0100`.
- **Filesystems without POSIX modes:** Metadata preservation is best-effort so
  compression still succeeds on FAT32/exFAT mounts.

Compress stable files or use a filesystem snapshot. Fulgur aborts if it
detects a named source file changing during compression. If a process is
abruptly killed (`SIGKILL` or power loss), look for leftover `.fulgur-*.tmp`
files in the destination directory and remove them safely. Standalone sparse
files (such as VM disk images) are read and restored as ordinary byte streams,
allocating zero ranges on restore.

Use `-r`/`--recursive` for individual files in a tree. It cannot be combined
with `-a`, `-x`, `--list`, `-o` or `-c`. Compression skips
`.fg` files in the tree. Restoration, inspection and testing select them.
Use `--include GLOB` and `--exclude GLOB` to select files by path relative
to each input directory. Explicit file arguments match by basename. An
excluded directory is skipped with all its contents. If a selected tree
cannot be scanned, Fulgur reports the error before processing the batch.

```sh
fulgur -r --include '*.log' --exclude cache logs/
fulgur -r --test logs/
fulgur --info --json report.bin.fg
```

Use `--output-dir-flat` to send individual outputs to an existing directory.
It uses the input basenames, adding `.fg` on compression and removing it on
restoration. Exact duplicate output names are rejected before processing.
For directory archives, use `--extract -o DIRECTORY` instead.

```sh
mkdir -p packed restored
fulgur --output-dir-flat packed app.log server.log
fulgur -d --output-dir-flat restored packed/*.fg
```

Use `--json` for a summary on stdout, or `-v` for diagnostics
on stderr. File compression and restoration report `seconds` for codec work
(excluding process and CUDA runtime initialization) and `mb_per_s` in
uncompressed bytes per second divided by one million.
JSON displays invalid UTF-8 bytes in filenames as `U+FFFD`. File operations
use the original filename bytes.

## Self-extracting archives

`fulgur --sfx report.pdf` writes `report.pdf.run` on POSIX or `report.pdf.exe`
on Windows. Use `-o` to choose a different name. To bundle a directory and
verify the staged output before publication, run

```sh
fulgur -a --sfx --verify -o app.run ./app
./app.run --info
./app.run -t
./app.run -l
./app.run -C restored
```

With no arguments the executable extracts into the current directory.
`-C DIR` or `--output-dir DIR` selects a new or existing directory.
For a single file, `-o PATH` overrides the stored basename. Existing files
are protected unless you pass `-f` or `--force`. Publication into an existing
tree happens one file or subtree at a time. Use a new directory for atomic
archive publication. The extractor never runs restored files or scripts.

Use `-t` or `--test` to decode and verify without writing files, `--info`
to inspect sizes and the SFX checksum, and `-l` or `--list` to list directory
archives. Use `-q` or `--quiet` to hide status and `-h` or `--help` for usage.

Only run executables from trusted sources. The checksum detects damage
to the payload and metadata. It cannot authenticate executable code.
By default the stub is a copy of the running Fulgur binary, including its
platform and library requirements. A shared build may need libfulgur and
other libraries at the destination. For a portable Linux x86-64 bundle,
use a trusted SFX-capable standalone build, for example
`fulgur --sfx --sfx-stub fulgur-linux-x86_64-static report.pdf`.
This also lets a CUDA encoder package a CPU extractor. Directory bundles
require archive support in the stub. Use the target platform's executable
suffix and preserve execute permissions when copying.

## Archive a directory

```text
fulgur -a -o project.tar.fg project
fulgur --list -v project.tar.fg
fulgur --test project.tar.fg
fulgur -x -o restored project.tar.fg
fulgur -x --include '**/*.c' --strip-components 1 -o subset project.tar.fg
fulgur -x -O --include 'project/README.md' project.tar.fg > project-readme.txt
```

A single directory defaults to a `.tar.fg` archive. Use `-a` to bundle
paths into one archive. Multiple inputs require `-o PATH` or `-c`.
Extraction requires a new directory, even with `--force`. Filter members on
creation, listing, or extraction with repeatable `--include GLOB` and
`--exclude GLOB` patterns (`*`, `?`, `**`). Use `--strip-components N` to drop
leading directory prefixes during extraction or listing, and `-O`/`--to-stdout`
to stream selected regular members directly to standard output. In the
example, the original files appear under `restored/project`.

## Archive contents and metadata

Directory archives accept regular files and directories by default; symbolic
links and special files cause compression and extraction to fail. Pass
`--symlinks` to store and restore safe relative intra-archive symbolic links
(absolute or root-escaping targets and symlink traversals are always rejected),
or `-L`/`--dereference` during archive creation to follow symbolic links with
directory cycle detection.
Hard-linked files are archived as independent copies, and sparse files are
read as ordinary byte streams.
For cross-platform safety across POSIX and Windows, archive member pathnames
must be relative UTF-8 paths without control characters, `\ : * ? " < > |`,
trailing spaces or dots, or reserved Windows device names (`CON`, `NUL`,
`COM1`, etc.).
Archives omit ownership, ACLs and extended attributes. Restore preserves
modification times to the precision available in the archive and destination
filesystem. On POSIX filesystems, it restores regular-file permission bits
and gives the extracting user full access to restored directories. Filesystems
such as FAT can apply their own permission and timestamp rules.

## Verify an archive

`--test` decodes the stream, checks record checksums and verifies the stream
ending without writing an output file. Builds with archive support also check
tar structure and whether each member has a safe relative path. Extraction
additionally checks for conflicts between member paths on the destination
filesystem and requires enough free space and permission to write there.

The CLI adds an FGIC whole-stream checksum by default for files, pipes,
batches and directory archives. Testing and restoring verify the presence
and order of records. Use `--no-stream-checksum` for older readers that
require unwrapped streams. Per-record checksums still apply.
`--stream-checksum` explicitly enables the default. The two switches are
mutually exclusive and apply only to compression and archive creation.
When decoding to standard output, check the exit status before keeping the
restored bytes. With a named destination, verification finishes before the
destination is created or replaced.
Named output is checked for write errors before publication. Publication uses
the operating system's normal writeback policy. A successful exit can occur
before the filesystem has committed the output to persistent storage.

If you need an independent checksum to compare after storage or transfer, use
`sha256sum report.bin.fg > report.bin.fg.sha256` to save one and
`sha256sum -c report.bin.fg.sha256` to check it.

## Streams and scripts

```text
fulgur < report.bin > report.bin.fg
fulgur --test < report.bin.fg
fulgur -d < report.bin.fg > report.restored
fulgur -dc app.2.log.fg app.1.log.fg app.log.fg > app.combined.log
```

Fulgur also plugs straight into GNU `tar` as a compression filter (just like
`zstd` or `xz`) for workflows that need standard tar flags, ACLs, or streaming
pipelines:

```sh
tar -I fulgur -cf backup.tar.fg src/
tar -I 'fulgur -l extreme' -cf archive.tar.fg src/
tar -I 'fulgur -d' -xf backup.tar.fg
```

With no input argument or a single `-`, Fulgur reads from standard input.
Compression and decompression then write to stdout by default. Use `-o PATH`
to write to a file, or `-c` or `-o -` to write to stdout. With `-d`, these
stdout options restore inputs in argument order and stop at the first error.
A `-` in the list reads stdin at that position. Diagnostics go to stderr.
Treat pipe and redirected output as provisional until Fulgur exits
successfully. A late checksum failure can leave partial or corrupt bytes. If a downstream reader closes
early, Fulgur reports an output error and exits with status 1. A failed or
interrupted archive listing can also leave partial output. For a staged file output, give
Fulgur the destination path using `-o`. Choose a separate output path when
reading from a file, including when the shell redirects that file to standard
input.

Use `-x -o DIRECTORY -` to extract a directory archive from standard input.
For a named pipe, give its path in place of `-`. With a named `.tar.fg` file,
omitting `-o` derives the directory name by removing both suffixes.
`--list` writes member names to standard output directly.
When restoring with `-d` to a named destination, Fulgur detects directory
archives automatically from regular input files.

On Windows, use Command Prompt for shell input redirection. PowerShell 7.4
or later supports binary stdout redirection and pipes between native
programs. In older PowerShell versions, use `-o` for file output.
[PowerShell redirection reference](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_redirection)

Exit status is 0 on success, 1 when an operation fails, and 2 for invalid
arguments. A handled interrupt returns 130. A handled SIGTERM on Linux returns
143. Use `--` before filenames that start with a dash. To open a file named
`-`, give its path as `./-`.

## Compression choices

| Preset | When to use it |
| --- | --- |
| `high` (default) | Everyday compression and frequent restores (`FULG v19` GPU / `v10` CPU) |
| `fast` | High throughput with strong ratio (`FULG v17` GPU / `v7` CPU) |
| `extreme` | Archival density (`FBW v56`): GPU-accelerated BWT encode & restore, portable CPU restore |
| `lz` | Raw GPU-native LZ (`FULG v7`) for minimum VRAM and maximum GPU/batched throughput |

`extreme` uses reversible structured filters, Burrows–Wheeler block sorting, and
adaptive joint coding (`FBW v56`). Every archive restores portably on any CPU;
on NVIDIA GPUs, large archives (`>= 32 MiB` compressed in `--backend auto`, or
any `>= 8 MiB` member under `--backend cuda` / `fg_cuda_decoder`) automatically
accelerate inverse BWT on the GPU, avoiding the ~2 GiB host link table while
preserving full checkpoint verification. On GPUs, the encoder automatically
selects its maximum block size based on available free VRAM at encoding time
(other GPU workloads reduce free VRAM and lower the selected tier):

| Free GPU VRAM | Maximum `extreme` block size |
| --- | --- |
| Below 3 GiB | 64 MiB |
| 3–6 GiB | 128 MiB |
| 6–12 GiB | 256 MiB |
| 12–14 GiB | 512 MiB |
| 14 GiB or more | 1,024 MiB (when block dictionary shrinks to ≤ 640 MiB; otherwise 512 MiB) |

Restoring a 1 GiB block on CPU can require several GiB of RAM (including up to
2.5 GiB for inverse sort links). CPU encoding keeps a 64 MiB block limit.
Older readers need an upgrade to decode v56. To measure the tradeoff on a
representative archive, compare its size and time a restore.

```sh
fulgur -l extreme --verify -o extreme.fg sample.tar
wc -c sample.tar extreme.fg
time fulgur -dc extreme.fg > /dev/null
```

### Compatibility

The pre-release preset names `balanced` and `max-ratio` are retired. Passing
either name exits with status 2 and a migration hint (`fast` replaces
`balanced`; `extreme` replaces `max-ratio`). Archives written by earlier
releases (`FULG v1–v19`, `FBW v51–v56`) decode permanently. In the C ABI, enum
value `4` is permanently reserved.

Use `-v` to see which backend handled a compression job and how many bytes were processed.
In CUDA builds, `-v` also explains automatic encoder selection on stderr,
including when small inputs favor the CPU or CUDA is unavailable. Both `-q` and
`--json` suppress this explanation.

Run `fulgur -V -v` to see which backends your build supports. CPU builds
accept `auto` and `cpu` for all four presets. CUDA encoding at `extreme`
requires a build with `FULGUR_BWT=ON`.

### Backend selection

With `--backend auto`, LZ, Fast and High can start on the CPU while
CUDA initializes. Small jobs can finish entirely on the CPU. Larger jobs
can switch to GPU encoding mid-stream. The resulting archive still restores
on the CPU.

Use `--backend cuda` to require accelerated encoding or `--backend cpu` to
select software explicitly. Set `FULGUR_AUTO_LIMIT_MIB` to bypass adaptive
hybrid routing with a fixed regular-file software cutoff in MiB for automation
or deterministic testing. With GPU decoding enabled, auto tries CUDA on restore
for regular compressed inputs of at least 1,280 MiB, including regular files
redirected to stdin. If CUDA fails with a device or allocation error, auto
can retry on the CPU for named output, integrity tests and JSON listings.
Retry requires a seekable regular input and a staged named output; non-seekable
stdin streams, direct stdout output (`-c` / `-o -`), and text archive listings
emit bytes in a single pass and cannot automatically rewind after a mid-stream
CUDA error. Use `fulgur -d -v --backend cuda file.fg` to request GPU decode
explicitly. The CUDA decoder copies and verifies verbatim ranges on the CPU.
The reported backend is `cuda` if any range ran on the GPU.

Portable pipelined restore processes up to sixteen 8 MiB striped ranges
at once (including on unknown-size pipes). For archival streams it delivers the
first member immediately, then can decode up to three independent unfiltered LZ
members together. Each can hold 64 MiB of restored data plus its compressed
record. The decoder calls the writer in archive order. Applications that need
to minimize buffering can use `fg_decompress_stream` to process one member at a
time.

### Resource limits and durability

Fulgur supports explicit resource caps for shared servers, containers, and
batch schedulers, plus explicit disk durability:

- **`-T N`, `--threads N`** (or `FULGUR_THREADS=N`): Cap internal CPU worker
  pools to `1..256` threads. `0` (default) uses automatic detection, honoring
  CPU affinity masks (`sched_getaffinity` on Linux, `GetProcessAffinityMask` on
  Windows) and Linux cgroup v2/v1 CPU quotas.
- **`--memlimit SIZE`** (or `FULGUR_MEMLIMIT=SIZE`): Cap host decode RAM for
  large `FBW`/Extreme blocks and pipelined stream decoders (accepts `K`, `M`,
  `G`, `KiB`, `MiB`, `GiB` suffixes; `0` = unlimited).
- **`--vram-limit SIZE`** (or `FULGUR_MAX_VRAM_MIB=N`): Cap GPU workspace
  allocations for CUDA encoders and decoders (`0` = automatic device budget).
- **`--sync`**: Flush staged output files (`fsync` / `FlushFileBuffers`) and
  parent directories (including extracted archive files and directories under
  `-x`) to durable storage before publication, without removing source files
  (`--rm` implies `--sync`).

### Transparent GPU session (Linux and Windows)

Linux and Windows CUDA builds reuse a per-user GPU session across invocations.
By default, an automatic session trims idle workspaces after 5 seconds
and exits after 60 seconds of inactivity. A session started by
`fulgur gpu warm` defaults to a 300-second idle timeout. Use
`--trim SECONDS` and `--idle SECONDS` with `warm` to change these timers
for a new session. `--idle 0` disables idle exit.

`--no-gpu-session` disables reuse for one command. CUDA remains eligible
and runs in the calling process if selected.

```sh
fulgur gpu status                   # inspect PID, device, state, and timers
fulgur gpu warm                     # pre-warm the GPU session explicitly
fulgur gpu stop                     # stop the session cleanly
fulgur --no-gpu-session file.bin    # opt out and run CUDA in-process
```

Set `FULGUR_GPU_SESSION=0` to disable transparent GPU sessions globally (or `1`
to enable). The legacy `fulgur daemon start|status|stop`, `--daemon`,
`--no-daemon`, and `FULGUR_DAEMON` spellings remain accepted aliases. On Linux,
the session socket uses mode `0600` inside a `0700` `$XDG_RUNTIME_DIR/fulgur/`
directory (falling back to `/run/user/<uid>/fulgur` or `0700`
`/tmp/fulgur-<uid>/fulgur`) and verifies `SO_PEERCRED`, binary identity, and
CUDA environment compatibility. On Windows, the session listens on a per-user
SDDL-protected Named Pipe (`PIPE_REJECT_REMOTE_CLIENTS` with client `EqualSid`
verification), transfers regular-file handles via `DuplicateHandle`, and
streams pipes through unnamed shared-memory sections.

See the [benchmark guide](benchmark.md) for cold and warm comparisons.

See the [format guide](format.md) for stream and directory archive details.
