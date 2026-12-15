# Replaying beta comparisons

## Linux beta.3

Use Python 3.11+ with `psutil`, the CUDA standalone executable, a supported
GPU, Zstandard 1.6.0 and LZ4 1.11.1 on PATH. Allow at least 2 GB free on
`/dev/shm` and space for the 4.60 GB holdout and downloaded originals.
Use `--check-only` to test the tools, CUDA encoding and scratch space
without downloading anything. The full replay fetches missing inputs,
checks their hashes and runs three rounds. Run it on an idle machine.
Each output must restore byte for byte. If host activity invalidates
a run, the command exits with status 75 and leaves the requested output
absent. See `out/benchmark-conditions/` for diagnostics.

```sh
python3 bench/public/replay-beta3.py ./fulgur-linux-x86_64-cuda results.json
python3 bench/report.py results.json
```

For an offline breakdown use `python3 bench/report.py bench/public/beta3-cli.json`.
Run `python3 bench/public/draw-size.py` to regenerate the figures from the
published results. The [manifest](real-general-v2-holdout-manifest.json)
lists the sources, licenses and transformations. Some inputs also appear
in the earlier holdout. Keep the editions separate.

## Earlier comparisons

Use binaries built from the same source as the tested packages. Install
Python 3.11 or later and its `psutil` module for resource diagnostics. Keep
competitor binaries outside Git. Record their versions and supply their exact
paths so the harness can record executable hashes. The examples use native Linux shell commands and paths set by the caller.
[Acquire and verify both datasets](GENERAL-V1.md#acquire-and-verify).

- `FULGUR` and `CPU_FULGUR` are the installed CUDA and CPU-only CLIs.
- `DATA` contains the acquired `real-general-v1-dev` subdirectory.
- `ZSTD`, `LZ4`, `ZIP7` and `GNU_TIME` point to the competitor tools and GNU Time.
- `BUILD` is a native CUDA benchmark build, `SDK_PROBES` contains installed-SDK
  consumer probes, and `SCRATCH` is an existing writable working volume.

## Cold CLI and workloads

Rotate CPU and CUDA Fulgur in separate invocations with the same competitor
settings. Keep their reports separate because both use the same preset labels.
The commands use the process-cold, cache-warm boundary. The default `fast` preset favors throughput. Select
`balanced` or `high` for stronger compression. Use the installed CUDA binary
with `--fulgur-backend auto` to exercise normal backend selection.

```sh
benchmark_file() {
  output=$1
  shift
  python3 bench/exclusive.py --conditions "${output%.json}.conditions.json" -- \
    python3 bench/run.py "$output" --suite fulgur --data-root "$DATA" \
      --corpus real-general-v1-dev --scratch-root "$SCRATCH" \
      --fulgur "$FULGUR" --fulgur-decoder "$CPU_FULGUR" \
      --zstd "$ZSTD" --lz4 "$LZ4" --with-zstd3 \
      --cpu-configuration lz4-1-auto "$@"
}
benchmark_file out/beta-auto.json --fulgur-backend auto --preset fast --preset high \
  --memory-output --pipe-diagnostics --gnu-time "$GNU_TIME"

for edge in small-block small-file; do
  benchmark_file "out/beta-$edge.json" --fulgur-backend auto --preset fast \
    --workload "$edge" --memory-output --pipe-diagnostics --gnu-time "$GNU_TIME"
done

python3 bench/report.py out/beta-auto.json
python3 bench/report.py out/beta-auto.json --workload mixed-entropy
python3 bench/report.py out/beta-auto.json --workload incompressible
python3 bench/report.py out/beta-auto.json --workload large-stream
```

Reproduce the holdout after the settings are fixed. Keep the report separate
from development because it refers to a different manifest.

```sh
python3 bench/exclusive.py --conditions out/beta-holdout.conditions.json -- \
  python3 bench/run.py out/beta-holdout.json --suite fulgur --data-root "$DATA" \
    --corpus real-general-v1-holdout --scratch-root "$SCRATCH" \
    --fulgur "$FULGUR" --fulgur-decoder "$CPU_FULGUR" \
    --zstd "$ZSTD" --with-zstd3 --fulgur-backend auto --preset high \
    --memory-output --pipe-diagnostics --gnu-time "$GNU_TIME"
```

The published LZMA2 comparison uses named archives and restored files.

```sh
benchmark_file out/beta-lzma2.json --fulgur-backend auto --preset fast \
  --workload small-file --seven-zip "$ZIP7" \
  --cpu-configuration lzma2-on --cpu-configuration lzma2-32
```

7-Zip creates a named archive. `--stream-verify` is available for routine 7-Zip
runs with bounded decoder stdout at a distinct boundary. The report prints
per-category outcomes and equal-category summaries alongside byte-weighted
totals. Keep derived small-file and small-block timings separate.

Run named-archive batch measurements on the same working volume. Each process
handles all files and all restored files are verified. Use verified copies and
scratch on the same RAM-backed volume for the published batch boundary.

```sh
python3 bench/exclusive.py --conditions out/beta-batch.conditions.json -- \
  python3 bench/batch_compare.py "$FULGUR" out/beta-batch.json \
    --corpus real-general-v1-dev --data-root "$DATA" --scratch-root "$SCRATCH" \
    --decoder "$CPU_FULGUR" --zstd "$ZSTD" --restore-file
```

## CUDA host, device and bounded streaming

Use the pinned nvCOMP 6.1.0.15 CUDA 13 SDK. Configure the native CUDA benchmark
build with `FULGUR_CUDA=ON`, `FULGUR_BENCHMARK=ON` and `FULGUR_NVCOMP_ROOT`
pointing at the SDK. Build `fg_bench` and `fg_device_bench`. Build the streaming
probes from `bench/streaming_sdk` with the same SDK path and
`CMAKE_PREFIX_PATH` pointing at the installed Fulgur CUDA SDK. Take the
resource lease for each build. The nvCOMP controls use native checksummed
buffers. [nvCOMP C++ manager documentation](https://docs.nvidia.com/cuda/nvcomp/cpp_api.html)

```sh
python3 bench/exclusive.py --conditions out/beta-warm-host.conditions.json -- \
  python3 bench/gpu_compare.py "$BUILD/fg_bench" out/beta-warm-host.json \
    --corpus real-general-v1-dev --data-root "$DATA" \
    --codec fulgur-high --codec nvcomp-lz4 --codec nvcomp-gdeflate-1 \
    --codec nvcomp-zstd-256k --case yellow_tripdata_2025-01.parquet

for order in 0 1 2; do
  python3 bench/exclusive.py --conditions "out/beta-resident-$order.conditions.json" -- \
    python3 bench/gpu_resident_compare.py "$BUILD/fg_device_bench" "$BUILD/fg_bench" \
      "$DATA/real-general-v1-dev" "out/beta-resident-$order.json" \
      --scratch-root "$SCRATCH" --order-offset "$order"
done

for codec in lz4 gdeflate zstd; do
  python3 bench/streaming_sdk/replay.py "$SDK_PROBES/fg_streaming_probe" \
    "$SDK_PROBES/nvcomp_streaming_probe" "$CPU_FULGUR" "$DATA/real-general-v1-dev" \
    "out/beta-stream-$codec.json" --scratch-root "$SCRATCH" --nvcomp "$codec" \
    --file alpine-extended-3.22.2-x86_64.iso --file mawi-f-20080103-1400.pcap
done
```

The warm-host harness includes copies and full host archives. Remove
`--case` for the complete development suite. Run `--memory-sample` separately.
The resident comparison starts with ready device input and ends with a
synchronized archive. It uses the historical seven development files or their
first 128 MiB, checking archive integrity and exact reconstruction every time.
Fulgur's resident probe verifies using the CPU decoder. Compare GPU decode
only where both sides expose and time that boundary. Iterations 1–4 are warm
in both buffer harnesses. Keep first-use measurements separately. The published resident beta run uses
order offset 0.

The SDK stream replay uses bounded buffers, one RAM-backed scratch archive,
and two successive calls on the same encoder. Fulgur enables the whole-stream
checksum. The reference wraps complete checksummed nvCOMP buffers in frames. It checks the full restored stream
between calls. Record time to first payload, full archive time, and a
separate memory diagnostic. The decode field includes a fresh decoder process
and bounded pipe verification. Use `--reverse` on an independent repeat.
Retest flagged inputs and retain the conditions reports.

## Reused CPU buffers

Point `CPU_LIBRARY` and `ZSTD_LIBRARY` at the built shared software libraries.
The probe uses the same representative full files for every codec. It
verifies the complete restored buffer and records the first iteration with
four warm iterations.

```sh
python3 bench/exclusive.py --conditions out/beta-cpu-sdk.conditions.json -- \
  python3 bench/zstd_buffer.py --dll "$ZSTD_LIBRARY" --fulgur "$CPU_LIBRARY" \
    --preset high --workers 0 --workers 32 --corpus real-general-v1-dev \
    --data-root "$DATA/real-general-v1-dev" --case censusdp1tract.sqlite \
    --case freedoom2-0.13.0.wad --case mawi-f-20080103-1400.pcap \
    --case alpine-extended-3.22.2-x86_64.iso >out/beta-cpu-sdk.csv
```
