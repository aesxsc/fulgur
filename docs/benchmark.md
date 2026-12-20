# Built-in benchmark

```sh
fulgur bench
fulgur bench --backend cpu -l high --duration 10
fulgur bench --backend cuda --device 0 --json > gpu.json
fulgur bench --extended -v
```

`-b` and `--benchmark` are aliases. No files, network or toolkit required.
Use `fulgur -- bench` to compress a file called `bench`. `--color` accepts
`auto`, `always` or `never` for report styling.

The standard run targets 22 seconds across all available paths. CPU and
CUDA run sequentially. Auto skips absent CUDA hardware. A requested CUDA
backend or device must be available. Run `fulgur bench --help` to check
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
With the CUDA device API enabled, Fast, Balanced and High can also report
a separate GPU decode rate. Extreme uses the CPU for restoration.

## Sample report

On a terminal, the in-memory benchmark prints aligned system, preset, round-trip
and footer lines:

```text
fulgur bench · 0.1.0 · corpus v1 standard · 3 × 24.0 MiB
cpu  AMD Ryzen 9 5900XT · 16 cores / 32 threads · 62.7 GiB (51.2 free)
gpu  RTX 4070 Ti SUPER · 16.0 GiB · sm_89 · driver 13050 · init 91.4 ms

preset    path       encode    restore   stored   ratio   n   spread      cuda×
fast      buffer    2,941 MB/s 12,052    78.9%    1.27×   9   1.1 / 0.7%
          device    13.2 GB/s  22.7 GB/s  ...      ...     5   ...
balanced  buffer    ...
high      buffer       878      2,547    31.3%    3.20×   5   0.9 / 1.4%   2.36×
          checked      ...
extreme   buffer        63        217    23.8%    4.21×   3   low count

✓ 36 round trips verified · 22.4 s · peak RSS 812 MiB · device buffers 288 MiB
```

`--color=auto|always|never` controls styling on the terminal; auto follows
the same rules as the CLI (`NO_COLOR`, `TERM=dumb`, and terminal detection).
`-q`, `--json` and redirected output stay plain, and `--json` schema is
unchanged.

When `--compare` is used, the footer turns the table into margins:

```text
smallest         fulgur extreme   23.8%   (xz -6 +3.1 pts)
fastest encode   lz4 -1           2,021 MB/s
fastest restore  fulgur high      2,547 MB/s   (1.88× zstd -3)
```

- **buffer** measures synchronous memory calls including CUDA transfers.
- **checked** uses pipelined checked streams and bounded memory callbacks.
  Restoration uses `fg_decompress_stream_pipelined`.
  The time includes callback copies and checksum processing in each direction.
- **device** uses two CUDA queues. Wall time includes submission and stream
  completion, excluding input upload and verification downloads. The CUDA
  API supports Fast, Balanced and High. Buffer and device archives use the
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
fulgur bench --compare zstd,lz4,xz ./dataset/
fulgur bench --compare zstd,lz4
fulgur bench --level high --backend cpu archive.tar ./logs/
fulgur bench --quick --compare all --json ./dataset/ > results.json
fulgur bench --runs 5 --level extreme --compare zstd -- -sample.bin
```

A path, `--compare`, `--quick` or `--runs` selects a separate CLI benchmark.
Without paths it writes corpus v1 to a private temporary directory and reports
each workload as well as the total. With paths it sorts regular files, recurses
into directories and warns about skipped symlinks, special files and unreadable
entries. Each occurrence counts, including overlapping roots. Keep the inputs
unchanged and save reports outside the dataset. The dataset must contain at
least one byte. Windows builds support the in-memory benchmark only.

Fulgur runs Fast, Balanced and High with automatic backend selection and
normal stream checksums. Use `--level` to select one preset or `--extended`
to add Extreme. `--backend` and `--device` select the encoder.
Fulgur always restores with `-d -c --backend cpu`. Peer names are
case-insensitive. The benchmark looks in PATH and prints versions and flags.
Use a trusted PATH. Zstandard runs at `-3 -T0` and adds `-19 -T0` when
Extreme is included. LZ4 uses `-1` with its installed threading default.
XZ uses `-6 -T0`. Peers restore with `-d -c`. A missing peer is skipped
with a warning. If all requested peers are missing the command exits 1.

Every file gets a fresh process for each direction, with regular files
connected to stdin and stdout. Wall time covers fork through process exit,
including startup, file opens and buffered I/O. There is no warm-up, cache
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
GPU memory. All rows run three passes unless any first pass takes over five
seconds of combined encode and restore time, in which case all use one.
Use `--quick` for one pass or `--runs N` for 1–100. The SDK time budget
`--duration` applies only to the in-memory benchmark.

CLI JSON includes `boundary`, `dataset` (first path or corpus label, all
supplied paths, file count and total bytes), `tools`, `skipped_tools`,
aggregate `results` and generated `workloads` with their own results.
Each result includes both sets of flags, compressed bytes, stored percentage,
ratio, wall seconds, rates, peak RSS, measured runs and verification status.
