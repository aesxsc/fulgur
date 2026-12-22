# Fulgur on the command line

`fulgur FILE` writes `FILE.fg` and keeps the original. Named output is
published after success. For a quick option list, run `fulgur --help`.
The installed Linux reference is `man fulgur`.
Run `fulgur -V` or `fulgur --version` to check the build version.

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

## Compress and restore files

```text
fulgur -l high report.bin
fulgur --info report.bin.fg
fulgur --test report.bin.fg
fulgur -d -o report.restored report.bin.fg
cmp report.bin report.restored
```

Compression leaves source files in place (`-k`/`--keep`, the default). Pass
`--rm` to remove regular source files after Fulgur syncs and publishes the
replacement. If syncing fails, Fulgur reports the error and keeps the source.
`--rm` requires regular files. Directory archiving and extraction keep their inputs.

### Verify before publishing

Run `fulgur --verify report.bin` to reopen the closed staging file and decode
it with the portable CPU decoder, including after CUDA compression. Fulgur
compares every byte and the exact length with the open source file using a
256 KiB comparison buffer. It rechecks file identity, size and modification
times. A mismatch or decode failure discards the staged output and preserves
the source and any previous destination, even with `--force`.

Compression with `--rm` always performs this check for each file, including
recursive and batch jobs. Decompression with `--rm` relies on successful
decoding and the checksums present in the stream. Use `--test` to check an
existing archive. `--verify` requires compression with named input and output
files. Save stdin to a file first and use `-o FILE` instead of stdout.

For `fulgur --verify logs/` or `-a --verify`, Fulgur compares the decoded
tar stream's length and XXH3-128 digest with those of the exact tar bytes
fed to the encoder. It uses bounded memory and creates no temporary tar.
This checks the generated stream without rereading the directory or comparing
each member to disk. Directory archives do not support `--rm`.

### Terminal output

Fulgur detects terminal capabilities once per stream and renders the CLI and
`fulgur bench` consistently.

| Decision | Rule |
| --- | --- |
| Color off | `--color=never`, `-q`, `--json`, or binary output (`-c`, `-o -`, `-O`) for that stdout stream |
| Color forced | `--color=always`, or nonempty `CLICOLOR_FORCE` or `FORCE_COLOR` (additive) |
| Color auto | Stream is a TTY, `NO_COLOR` is unset or empty, and `TERM` is not `dumb` |
| Truecolor | Color is on and `COLORTERM` is `truecolor` or `24bit`; otherwise ANSI-16 |
| UTF-8 glyphs | POSIX: UTF-8 `LC_CTYPE` with `TERM` not `linux`; Windows: console code page 65001. `FULGUR_ASCII=1` forces ASCII |
| Progress | stderr is a TTY, `TERM` is not `dumb`, and neither `-q` nor `--json` is set; independent of color and `NO_COLOR` |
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

Use `-r`/`--recursive` to compress, inspect, test, or restore files in a tree
individually instead of bundling them into a `.tar.fg` archive. Pass multiple
files to process each in one invocation. Use `--info` to inspect archive
metadata without decompressing, and `--json` for machine-readable output across
`--info`, `--list`, `--test`, compression, decompression, archiving, and
extraction.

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

When an attempted operation fails, its JSON record contains `path` and
`"ok": false`. Preflight validation errors (such as missing trees or colliding
`--output-dir-flat` destination names) abort before processing, writing the
diagnostic to stderr and exiting non-zero with no per-file JSON records. Batch
results stay in input order. Error messages still go to stderr, and the exit
status signals failure.
Replacing an existing output file requires `--force`.
Files named as inputs in the same batch are protected even with `--force`.
On POSIX filesystems that support permission bits, named output files
start at mode `0600` and honor a more restrictive umask. This also applies
to files replaced by `--force`. Set sharing permissions after the command
succeeds if other users need access.
Compress stable files or use a filesystem snapshot. Fulgur aborts if it
detects a named source file changing during compression. Standalone sparse
files (such as VM disk images) are read and restored as ordinary byte streams,
allocating zero ranges on restore.

Use `-r` to process a directory one file at a time. Compression skips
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
fulgur -x -O --include 'README.md' project.tar.fg > README.md
```

Use `-a` with `-o` to bundle multiple paths in one archive. Filter members on
creation, listing, or extraction with repeatable `--include GLOB` and
`--exclude GLOB` patterns (`*`, `?`, `**`). Use `--strip-components N` to drop
leading directory prefixes during extraction or listing, and `-O`/`--to-stdout`
to stream selected regular members directly to standard output. Directory
extraction requires a new destination and keeps the archived names. In the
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

With no input argument or a single `-`, Fulgur reads from standard input.
Compression and decompression then write to stdout by default. Use `-o PATH`
to write to a file, or `-c` or `-o -` to write to stdout. With `-d`, these
stdout options restore inputs in argument order and stop at the first error.
A `-` in the list reads stdin at that position. Diagnostics go to stderr.
Check the exit status before using output from an operation. A failed stream can leave
partial data in a pipe or shell redirection. If a downstream reader closes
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
| `high` (default) | Everyday compression and frequent restores |
| `fast` | Write throughput matters most |
| `balanced` | Trade some speed for smaller files than `fast` |
| `extreme` | Spend more time on compression to reduce storage |

`extreme` restores on the CPU and uses reversible filters and adaptive
joint coding (FBW v56). On GPUs with enough free memory, a block can
cover up to 1 GiB when a dictionary learned from that block reduces it
to at most 640 MiB. Other blocks cover up to 512 MiB. Restoring a large
block can require several GiB of RAM, including up to 2.5 GiB for inverse
sort links. CPU encoding keeps the 64 MiB block limit.
Older readers need an upgrade to decode v56. To measure the tradeoff on a
representative archive, compare its size and time a restore.

```sh
fulgur -l extreme --verify -o extreme.fg sample.tar
wc -c sample.tar extreme.fg
time fulgur -dc extreme.fg > /dev/null
```

### Compatibility

`max-ratio` is retired on the command line. `fulgur -l max-ratio` maps to
`extreme` and prints one note to stderr (suppressed by `-q` and `--json`).
Archives written by the retired preset (FBW v53) restore forever with current
readers. The C ABI value `FG_MAX_RATIO` and Python `level="max-ratio"` remain
deprecated ABI-compatible interfaces with their existing FBW v53 semantics.

Use `-v` to see which backend handled a compression job and how many bytes were processed.
In CUDA builds, `-v` also explains automatic encoder selection on stderr,
including when small inputs favor the CPU or CUDA is unavailable. Both `-q` and
`--json` suppress this explanation.

Run `fulgur --help` to see which backends your build supports. CPU builds
accept `auto` and `cpu` for all four presets. CUDA encoding at `extreme`
requires a build with `FULGUR_BWT=ON`.

In CUDA builds with `--backend auto` (without a resident worker), Fulgur uses
adaptive daemonless hybrid execution for `high`, `balanced`, and `fast` instead
of fixed size cutoffs:

- **Immediate CPU start & mid-stream GPU handoff.** Compression starts
  immediately on the CPU without waiting for CUDA initialization. A
  hardware-aware cost model (using the calling process's CPU affinity and
  measured live per-batch CPU throughput) starts CUDA initialization
  asynchronously only when remaining work justifies the cold driver setup cost.
  Small inputs finish on the CPU (`FULG v10`/`v7`) without ever initializing
  CUDA; larger files, pipes, and directory archives hand off seamlessly
  mid-stream into wire-compatible `FULG v19`/`v17`/`v7` records within the same
  single archive.
- **Directory archives (`-a`) and recursive trees (`-r`).** Directory archives
  stream straight into the hybrid compressor without an 8 MiB blocking probe
  stall. Recursive `-r` runs initialize CUDA at most once per invocation: early
  medium/large files compress on the CPU while CUDA initializes, subsequent
  eligible files offload to the shared GPU encoder, and tiny standalone files
  (`< 128 KiB` average per batch) stay on multi-core CPU `v10`.
- **Overlapped teardown.** On the final job of a standalone CLI run, GPU
  teardown overlaps with CPU tail encoding or `--verify`/`--rm` post-processing.
- **Graceful fallback.** If CUDA is unavailable or fails mid-stream, encoding
  continues or retries cleanly on the CPU.

Use `--backend cuda` to require accelerated encoding or `--backend cpu` to
select software explicitly. Set `FULGUR_AUTO_LIMIT_MIB` to bypass adaptive
hybrid routing with a fixed regular-file software cutoff in MiB for automation
or deterministic testing. With GPU decoding enabled, auto tries CUDA on restore
for regular compressed inputs of at least 1,280 MiB, including regular files
redirected to stdin. If CUDA fails with a device or allocation error, auto
can retry on the CPU for named output, integrity tests and JSON listings.
Retry requires a seekable regular input. Text listings and extracted bytes
sent directly to stdout are emitted in a single pass. Use
`fulgur -d -v --backend cuda file.fg` to request it explicitly. The CUDA
decoder copies and verifies verbatim ranges on the CPU. The reported
backend is `cuda` if any range ran on the GPU.

Portable pipelined restore processes up to eight 8 MiB striped ranges
at once. For archival streams it delivers the first member immediately,
then can decode up to three independent unfiltered LZ members together.
Each can hold 64 MiB of restored data plus its compressed record.
The decoder calls the writer in archive order. Applications that need
to minimize buffering can use `fg_decompress_stream` to process one
member at a time.

### Resident CUDA worker (Linux)

Cold CUDA process initialization is dominated by NVIDIA driver and primary
context setup (~130–200 ms per fresh process). On Linux CUDA builds, Fulgur
includes a per-user resident GPU worker that keeps one initialized primary
CUDA context warm across independent CLI invocations:

```sh
fulgur daemon start                 # start per-user worker (trim 5 s, idle exit 300 s)
fulgur daemon status                # inspect PID, device, state, and timers
fulgur daemon stop                  # shut down cleanly
```

The worker listens on a private `0600` UNIX domain socket inside a `0700`
`$XDG_RUNTIME_DIR/fulgur/` directory, verifies peer credentials (`SO_PEERCRED`)
and binary/CUDA environment compatibility, and receives open file descriptors
via `SCM_RIGHTS`. All path validation, staging files, `--verify`, atomic
publication, and `--rm` remain inside the invoking CLI process.

- Plain `fulgur` connects to an already-running compatible worker automatically
  without ever spawning one in the background.
- Pass `--daemon` (or set `FULGUR_DAEMON=1`) to auto-start the worker on demand
  with a 60 s idle timeout (`FULGUR_DAEMON_IDLE_SECONDS`, `FULGUR_DAEMON_TRIM_SECONDS`).
- Pass `--no-daemon` (or set `FULGUR_DAEMON=0`) to bypass any running worker.
- When a warm worker is running, `--backend auto` lowers regular-file GPU
  cutoffs to 16 / 32 / 128 MiB (`high` / `balanced` / `fast`) on 16+ threads
  and 4 / 8 / 32 MiB on fewer threads, unless `FULGUR_AUTO_LIMIT_MIB` is set.
- Idle GPU workspaces are trimmed after 5 seconds (and immediately after
  `extreme` jobs) while keeping the CUDA context warm.

See the [format guide](format.md) for stream and directory archive details.
