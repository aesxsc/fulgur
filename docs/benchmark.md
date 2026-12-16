# Built-in benchmark

```sh
fulgur bench
fulgur bench --backend cpu -l high --duration 10
fulgur bench --backend cuda --device 0 --json > gpu.json
fulgur bench --extended -v
```

`-b` and `--benchmark` are aliases. No files, network or toolkit required.
Use `fulgur -- bench` to compress a file called `bench`.

The standard run targets 22 seconds across all available paths. CPU and
CUDA run sequentially. Auto skips absent CUDA hardware. A requested CUDA
backend or device must be available. Run `fulgur bench --help` to check
which encoders were compiled in. CUDA Max Ratio requires `FULGUR_BWT=ON`.
The extended run targets 180 seconds
and includes Max Ratio. Selecting Max Ratio alone defaults to 90 seconds.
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
CUDA rows also report a separate SDK decode rate when the CUDA device API
is built. Max Ratio archives use portable decoding.

- **buffer** measures synchronous memory calls including CUDA transfers.
- **checked** uses pipelined checked streams and bounded memory callbacks.
  Restoration uses `fg_decompress_stream_pipelined` (serial in beta.2).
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
