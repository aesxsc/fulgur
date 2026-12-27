# Built-in benchmark

| What do you want to measure? | Command |
| --- | --- |
| Extensive shareable benchmark across 6 representative workloads (~1–2 min, all platforms) | `fulgur bench --full --save fulgur-bench.json` |
| Compare two saved reports side-by-side (cross-machine or historical) | `fulgur bench --compare-reports base.json target.json` |
| Quick in-memory codec check on generated inputs | `fulgur bench --duration 2` |
| Fresh CLI processes on your files, including startup and I/O (POSIX) | `fulgur bench --quick --compare zstd,lz4 -l high ./data/` |

All modes compare every restored byte with the input. For the [file comparison](#compare-local-tools-and-datasets-on-posix),
install the `zstd` and `lz4` commands on a trusted PATH. Both `--full` and the
standard in-memory benchmark work on Linux, macOS, and Windows with no external
tool dependencies.

## Extensive shareable benchmark (`--full`)

```sh
fulgur bench --full
fulgur bench --full --save fulgur-bench.json
fulgur bench --compare-reports before.json after.json
fulgur bench --full --json > fulgur-bench.json
fulgur bench --full --backend cpu
```

`fulgur bench --full` is designed to be run on any machine (Linux x86-64/ARM64,
macOS Apple Silicon/Intel, or Windows x64) and shared directly in issues or
performance notes. It targets **1–2 minutes** (default 90 s adaptive budget;
pass `--duration N` to adjust) and runs **CPU-only** on CPU systems or **both
CPU and CUDA** sequentially on NVIDIA GPU systems.

Every `--full` report captures:

- **Plain-English summary ("At a Glance"), bottom line & preset guide** — Opens
  with clearly labeled projected time and archive-size estimates derived from
  measured 96 MiB in-memory checked-stream rates (excluding disk I/O), a
  data-driven bottom-line takeaway for your hardware, and quantified preset
  tradeoffs (exact speedup and archive-size delta on your machine), followed by
  detailed technical tables.
- **Optional installed-tool comparison (POSIX)** — By default on POSIX,
  `--full` auto-detects installed `zstd`, `lz4`, and `gzip` and runs a
  byte-verified CLI round trip on the same 24 MiB mixed slice (`6 × 4 MiB`)
  against Fulgur's CLI (using an isolated temporary warm GPU session on Linux
  CUDA, stopped automatically on exit). Pass `--compare zstd,lz4,xz,gzip` to
  pick specific tools or `--no-compare` to skip peer comparisons.
- **Privacy-safe hardware & build telemetry** — Fulgur version, UTC timestamp,
  compiler, OS & kernel version, CPU model/cores/threads/affinity/L3 cache
  topology/SIMD ISA, RAM, peak RSS, and (on CUDA systems) GPU model, compute
  capability, SM count, L2 cache, bus width, VRAM, formatted CUDA driver
  version, CUDA runtime, VRAM drop, and init time.
  No hostnames, usernames, or file paths are recorded.
- **Corpus v2 (6 representative deterministic archetypes, 16 MiB + 317 B each = 96 MiB):**
  - `prose` (seed `464c4731`) — technical English prose with Zipfian vocabulary, headings, and long-range recurring passages
  - `logs` (seed `abbacafe`) — structured JSON/HTTP observability events
  - `tabular` (seed `7ab01a52`) — wide CSV numeric sensor telemetry with drifting floats and monotonic counters
  - `source` (seed `50c0de77`) — C/C++-style indented source code and repeated symbols
  - `binary` (seed `c001d00d`) — mixed 4 KiB pages with counters, BF16-like clustered-exponent floats, lookup tables, and mutated snapshots
  - `random` (seed `97531bdf`) — full-width incompressible bytes exercising verbatim bypass
- **All four presets and execution boundaries (identical inputs across backends)** —
  CPU `lz`/`fast`/`high` (`buffer` + `checked`) and `extreme` (`24 MiB` slice
  for both CPU and CUDA so cross-backend speedups and ratios stay strictly
  apples-to-apples); on CUDA systems, CUDA `lz`/`fast`/`high`/`extreme`
  (`buffer` + `checked` with both portable CPU restore and CUDA SDK restore),
  resident VRAM (`device` wall + CUDA event rates), and **batched VRAM**
  (`FG_LZ` with `0 B` temp workspace at `16 KiB`, `64 KiB`, and `256 KiB`
  chunks, verifying GPU restore plus portable CPU spot-checks).
- **Reliable statistics & startup diagnostics** — Median whole-pass rates,
  min/max pass times, relative MAD% (from 3 passes onward), per-workload
  breakdown across all 6 archetypes, **1-thread vs. auto-thread CPU scaling**
  (`high` on 16 MiB `prose`), **in-process encoder startup probes** (`1 MiB`
  and `8 MiB` `logs`), and (on POSIX) **true cold-process CLI startup probes**
  spawning a fresh `fulgur` process.
- **`--save FILE` & `--compare-reports BASE TARGET` (alias `--diff`)** —
  `--save` writes the versioned UTF-8 JSON report (schema 2 for `--full`) while
  still printing the terminal summary. `--compare-reports` compares any two
  saved JSON reports side-by-side (cross-machine or historical) with percentage
  and multiplier deltas, and also supports `--json`.

## Generated in-memory benchmark

```sh
fulgur bench --duration 2
fulgur bench --backend cpu -l high --duration 10
fulgur bench --backend cuda --device 0 --json > gpu.json
fulgur bench --extended -v
```

`-b` and `--benchmark` are aliases. No files, network or toolkit required.
Use `fulgur -- bench` to compress a file called `bench`. `--color` accepts
`auto`, `always` or `never` for report styling.

The standard run targets 22 seconds across all available paths. CPU and
CUDA run sequentially. Auto skips absent CUDA hardware. A requested CUDA
backend or device must be available. Run `fulgur -V -v` to check
which encoders were compiled in. CUDA encoding for Extreme requires
`FULGUR_BWT=ON`. Selecting Extreme alone defaults to 90
seconds. The extended run targets 180 seconds and includes all four presets
unless you select one with `--level`.
Use `--duration` for a shared target in whole seconds (1–600). Noninterruptible
codec calls and calibration may overrun a short target. Ctrl-C stops at
a callback or operation boundary.

## Reading the table

Rates are decimal MB/s of original data. Each row sums bytes and elapsed
time over complete passes. Ratio is original bytes divided by archive bytes.
Stored is the inverse expressed as a percentage. N counts measured passes.
MAD is median absolute deviation of whole-pass times as a percentage of
the median, reported from three passes onward. Treat low counts as
preliminary. CUDA speedup divides encoding rates for the same preset and
host path. The Decode column always measures portable CPU restoration.
With the CUDA device API enabled, LZ, Fast and High can also report
a separate GPU decode rate. Extreme uses the CPU for restoration.

- **buffer** measures synchronous memory calls including CUDA transfers.
- **checked** uses pipelined checked streams and bounded memory callbacks.
  Restoration uses `fg_decompress_stream_pipelined`.
  The time includes callback copies and checksum processing in each direction.
- **device** uses two CUDA queues. Wall time includes submission and stream
  completion, excluding input upload and verification downloads. The CUDA
  API supports LZ, Fast and High. Buffer and device archives use the
  ordinary framing without the stream checksum. The GPU decoder reads the
  same resident archive and writes into the cleared upload buffer. Its timer
  includes submission and stream completion. Both decoders must reproduce
  the full input independently, including on warm-up.

For buffer and checked rows, the CUDA SDK times host-to-host restoration
of the same archive, including transfers and, for checked streams,
callbacks and checksum validation. The reported rate includes every call.
The GPU count shows how many calls used the GPU for at least part of the
restore. The SDK may handle an entire input on the CPU. Both the portable
decoder and the CUDA SDK must independently reconstruct every byte.

Each row times encoder creation separately. The first pass warms the encoder
and estimates the time for further passes, including verification. First
encode is the events input on a fresh encoder. CUDA discovery and context
initialization precede the rows. Every archive, including calibration, must
decode to the exact input length and bytes. Comparisons run outside both
timers. A failed operation aborts the report. Use `-v` for all first-use
times, per-input rates and first measured archive lengths.

Peak RSS covers the process. Device buffers count only explicit input,
archive, length and decode result allocations. Free VRAM drop samples device-wide usage
after rows relative to initialization, including other applications.
Neither is the encoder's peak allocation.

## Corpus v1

Three equal inputs contain 24 MiB plus 317 bytes each (32 MiB plus 317
extended). Each crosses several 8 MiB batches with a partial tail. The
[generator](../cli/bench_corpus.h) uses unsigned 32-bit xorshift with
left 13, right 17 and left 5 shifts, in order. Words emit low bytes first.

| Input | Seed | Structure |
| --- | --- | --- |
| events | abbacafe | Variable-length JSON lines with recurring fields, routes and changing IDs |
| pages | c001d00d | 4 KiB pages mixing counters, skewed literals, random words and edited copies from 8 KiB or 1 MiB back |
| random | 97531bdf | Full-width pseudorandom words to exercise incompressible storage |

Compare like profiles, versions and execution boundaries. These generated
inputs are a local diagnostic. See [real-world measurements](performance.md)
for application workloads and comparisons with other codecs.

## JSON schema 1

`--json` writes one object. `build`, `system` and `cuda` describe capabilities
and hardware. Missing counts are null. CUDA versions use the runtime API's
integer encoding. `workloads` gives the order, seeds, lengths and FNV-1a
64-bit fingerprints. Each row has one `warmup` and an array of `samples`.
Each pass is an array in workload order with stored bytes, encode and
decode seconds, verification and optional CUDA event seconds. Row byte
totals exclude warm-up. Device rows add `device_decoder_create_s`,
`device_decode_mb_s` and, from three passes, `device_decode_mad_pct`.
Their samples include `device_decode_s` (wall time) and
`device_decode_event_s` (CUDA events). The original `decode_s` remains
CPU time and `cuda_event_s` remains the encoder event interval.
CUDA buffer and checked rows add `cuda_sdk_decoder_create_s`,
`cuda_sdk_decode_mb_s`, `cuda_sdk_gpu_calls` and `cuda_sdk_decode_mad_pct`
(from three passes). Their samples add `cuda_sdk_decode_s` (wall time)
and `cuda_sdk_decode_backend`. `CUDA` indicates GPU participation and
`CPU` indicates an entirely portable restore. The number of measured
calls is `count` multiplied by the number of workloads.
`skipped` lists omissions. `elapsed_s` includes
generation, discovery, setup, measurement, verification and encoder teardown
up to report formatting. Exit status 2 means invalid options, 1 a runtime error.

## Compare local tools and datasets on POSIX

```sh
fulgur bench --quick --compare zstd,lz4 -l high ./data/
fulgur bench --compare zstd,lz4
fulgur bench --level high --backend cpu archive.tar ./logs/
fulgur bench --quick --compare all --json ./dataset/ > results.json
fulgur bench --runs 5 --level extreme --compare zstd -- -sample.bin
```

A path or any of `--compare`, `--quick`, `--runs`, `--cold` or `--warm`
selects the subprocess benchmark. Omit `--duration` in this mode.
Without paths it writes corpus v1 to a private temporary directory and reports
each workload as well as the total. With paths it sorts regular files, recurses
into directories and warns about skipped symlinks, special files and unreadable
entries. Each occurrence counts, including overlapping roots. Keep the inputs
unchanged and save reports outside the dataset. The dataset must contain at
least one byte. Windows builds support the in-memory benchmark only.

Fulgur runs LZ, Fast and High with automatic backend selection and
normal stream checksums. Use `--level` to select one preset or `--extended`
to add Extreme. `--backend` and `--device` select the encoder.
Fulgur always restores with `-d -c --backend cpu`. Peer names are
case-insensitive. The benchmark looks in PATH and prints versions and flags.
Use a trusted PATH. Zstandard runs at `-3 -T0` and adds `-19 -T0` when
Extreme is included. LZ4 uses `-1` with its installed threading default.
XZ uses `-6 -T0`. Peers restore with `-d -c`. A missing peer is skipped
with a warning. If all requested peers are missing the command exits 1.

| Option | Effect on CLI trials |
| --- | --- |
| `--quick` | One pass for a first check. |
| `--runs N` | Fix the number of passes from 1 to 100. |
| `--cold` | Pass `--no-gpu-session` to each Fulgur encoder. Any CUDA setup happens in that process. Filesystem caches are unchanged. |
| `--warm` | Request session reuse and run `fulgur gpu warm` before timing on Linux CUDA builds. Requires `auto` or `cuda`. |

Choose at most one of `--cold` and `--warm`. With neither, normal session
policy applies. If warming fails, `auto` can continue without prewarming.
An explicit CUDA backend or device makes that failure fatal. Check the
reported timing boundary before labeling a result warm.

Every file gets a fresh process for each direction, with regular files
connected to stdin and stdout. Wall time covers fork through process exit,
including startup, file opens and buffered I/O. There is no untimed file pass, cache
flush or forced disk sync. Tiny files often measure startup. Allow space in
`TMPDIR` (normally `/tmp`) for one compressed file and its restore, plus
the generated corpus when applicable. The parent retains file metadata and
checks every restore in bounded chunks outside both timers. It removes both
outputs after each trial. A failed process or byte mismatch aborts the report
with a diagnostic and exit 1.

Each row uses the median of whole-pass encode and restore seconds separately.
Rates divide input bytes by those times and by one million. Size is the first
verified pass's total compressed bytes. Peak RSS is the largest child
`wait4` reading in MiB per direction across all files and passes. It excludes
GPU memory. By default, all rows run three passes unless any first pass takes over five
seconds of combined encode and restore time, in which case all use one.
Either pass-count option overrides this adaptive default.

CLI JSON includes `boundary`, `dataset` (first path or corpus label, all
supplied paths, file count and total bytes), `tools`, `skipped_tools`,
aggregate `results` and generated `workloads` with their own results.
Each result includes both sets of flags, compressed bytes, stored percentage,
ratio, wall seconds, rates, peak RSS, measured runs and verification status.
