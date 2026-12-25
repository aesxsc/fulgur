# Initial benchmark protocol

The development manifest is pinned before the first measurements. Use its original per-file input bytes and categories. Each category gets one vote for a broad win. The overall result is byte-weighted. Synthetic files have distinct categories so their timings and failures remain visible. The development set is for iteration and cannot establish broad validation success.

## Exclusive benchmark access

The Python file, batch, buffer, stress, and corpus acquisition harnesses share a machine-wide lease across worktrees. For a standalone benchmark, use `python3 bench/exclusive.py --conditions out/run-conditions.json -- COMMAND` on Linux and `py -3 bench/exclusive.py --conditions out/run-conditions.json -- COMMAND` on Windows. Use `--resource` for compilation, profiling, intensive correctness checks, or other heavy jobs. A single lease runs one heavy job at a time. Linux uses a kernel file lock, and Windows uses the shared `Global\Fulgur.Benchmark` mutex and a Job Object to reap remaining children.

The monitor uses Python's `psutil` and available NVIDIA telemetry. It waits for quiet, then samples host activity outside the codec's timing boundary. The CPU and disk estimates subtract benchmark-process activity. Linux includes waited-for descendants in available counters, and physical block traffic can differ from attributed I/O due to caching and writeback. Two consecutive samples at or above 10% external CPU use or 64 MiB/s of estimated external disk I/O flag the run. On Windows, the WDDM GPU Engine counters provide an external-use flag at 15 percentage points. On Linux, 15% whole-device NVIDIA utilization delays admission while the sampled device is busy. NVIDIA thermal throttling flags runs on both platforms when telemetry supports it. Conditions are written to the specified file or to `out/benchmark-conditions`. Exit status 75 identifies timings that need retesting. Retain the raw results and diagnostics when retesting.

Sample host CPU and benchmark CPU counters together before GPU sensor queries. Windows condition sidecars record the measurement interval and the Job Object's CPU time, including exited codec processes.

## Real-world corpus tiers

The existing manifests and their historical benchmark criteria stay frozen.
Start new work on the fixed screen in [edition 2](GENERAL-V2.md), then
expand to `real-general-v2-dev`. Reserve `real-general-v2-holdout` for fixed
configurations. Keep [edition 1](GENERAL-V1.md) available for direct replays.
Do not pool editions as independent samples.

Use the historical compact `real-dev` tier for compact replays. The extended
tier combines distinct source and installation archives with genuine
observations and model weights. `real-holdout` and `real-holdout-media` are
independent supplements reserved for fixed-preset evaluation.
`real-specialized` adds Q4 model weights, OpenAlex JSON Lines, and a real PBR
normal map as a separate development tier.
The `real-sustained` recipe identifies a 21.6 GB NIST RF observation file
for a separate above-VRAM workload. Acquire and freeze it before measuring.
The acquisition and file benchmarks accept `--data-root` when a larger
drive is appropriate.
`bench/run.py --scratch-root PATH` selects the drive for compressed and
restored outputs independently of the corpus. Use the same storage paths
for all comparable trials. On the dual-boot development host, the shared
checkout uses ntfs3 and `~/fulgur-bench` provides Btrfs scratch with
transparent compression disabled. Use the latter for native storage
measurements and performance-sensitive scratch. Keep pipe and RAM-backed
figures distinct from named-file measurements. `--stop-after N` writes the existing partial
checkpoint and releases the lease after N newly verified trials. Resume
with the same measurement settings and a separate conditions filename for
each invocation. Retest a flagged invocation before aggregating its times.
For an input that should skip the harness's pre-timing read,
pass `--no-prewarm`. This checks the frozen digest while comparing the
decoded bytes outside the timed interval. Timing starts with the existing
filesystem cache. Use this setting and the same storage layout for both
codecs in a comparison.

Run `py -3 bench/real_corpus.py TIER` to fetch or verify a frozen tier.
The manifest records each source, transformation, attribution, size, and
SHA-256. Keep complete downloaded files unless the recorded recipe unpacked
the original bytes or selected an original archive member. New competitive
aggregates exclude synthetic inputs and duplicate inputs. Use
`bench/run.py --corpus TIER` with the existing reference suites and report
both total processed bytes divided by total time and per-category results.
Use one copy per member for new concatenated-stream measurements.

## Low-write development runs

Use `bench/gpu_device_replay.py --whole --compare-page-locked-input` under
the lease to alternate pageable and CUDA page-locked source buffers in one
build. Allocation, the initial file read, and the initial device upload take
place before the timed SDK calls. The host result includes the SDK's transfers
on every encode. The resident result starts with the same bytes on-device and
serves as a control. Both paths compare complete archives and verify CPU
reconstruction on every iteration. Run the opposite order with `--reverse`.

Use `bench/stream_compare.py --memory-output` for routine comparisons at
the file-to-pipe encode boundary. The harness caches the concatenated input
by SHA-256 under `data/.stream-cache`, verifies the cache before reuse and
retains one compressed archive at a time in Python memory. Each decoder
writes to a binary pipe and the verifier compares every byte with the
original, including the end of the stream. Repeated trials write only
the small result and conditions files once the input is cached. The default
archive cap is 1 GiB and the run requires 4 GiB of available physical
memory beyond the cap before starting. The encoder capture aborts if
available memory drops below that reserve. Keep the standard physical
route for workloads whose archive exceeds the cap.

The default development stream and queue comparisons keep named archive
outputs and stream reconstruction. Queue comparisons also accept
`--memory-output`. Batch comparisons retain separate archive files
and verify each through a pipe. `--restore-file` in these three
harnesses selects their historical decoded-file boundary. Fixed BWT
experiment tools use file outputs. `bench/run.py --stream-verify`
avoids decoded writes in supported development suites while keeping
file-to-file encode timing. For cold-process per-file development,
`bench/run.py --memory-output` uses the same RAM cap and streamed verification
with Fulgur and explicitly selected Zstandard or LZ4 configurations.
It reuses the original corpus members and reports archive SHA-256, file-to-pipe
encode and pipe-to-pipe decode. Report pipe decode measurements with their
verification cost. Keep the original `bench/run.py` settings on
physical storage for official comparisons and sustained storage results.

`bench/stream_compare.py --scratch-root PATH` can place its input cache
and named outputs on an existing RAM volume. Record the backing medium
and use the same locations for every competitor. The report's
`scratch_file_bytes_written` counts logical scratch payload bytes. It
excludes result JSON, filesystem metadata and writeback from other
processes. The lease's conditions report samples system-wide disk write
deltas, available physical RAM and pagefile usage. Disk deltas include
unrelated processes and can miss writeback after the run. Pagefile usage
is an occupancy reading rather than a count of paging writes.

## File-to-file suite

Three fresh process runs per case, in rotated order with competitors run serially. Pre-read the inputs before the suite. Wall time includes process startup, warmed system file cache I/O, output writes through process close, and codec initialization. Writes are not explicitly flushed to disk. Use medians per file and keep all trials. Verify the entire restored file byte for byte after each timed decode. Include all container bytes. Speed is total uncompressed bytes divided by the sum of per-file median times. Report spread and repeat trials if the outcome is close or variable. A strict speed win requires the slowest complete repetition to beat the fastest competitor repetition for the scope being claimed.

- Zstandard 1.6.0 official x64 release. Use `-q -3 --check --single-thread`, `-q -3 --check -T1`, `-q -3 --check -T0`, and `-q -3 --check -T32`. T0 defaults to detected physical cores. T1 permits I/O overlap. Use default level/file-size window, automatic job size and overlap. Archive one frame per input with content size and checksum. Use `-q -d` to decode. Preserve full-CPU T0 and T32 results, compare against the faster aggregate at its actual compressed size, and report both.
- LZ4 uses the multithreaded CLI with `-q -z -1|-9 -T0 --content-size` and the default frame content checksum. Record both presets separately. Use `-q -d` to decode. Pin the executable with `--lz4 PATH`. [LZ4 CLI options](https://github.com/lz4/lz4/blob/dev/programs/README.md)
- 7-Zip 26.06 official x64 standalone console release. Use `a -t7z -mx=5 -m0=LZMA2 -mmt=1|on|32 -mtm=off -mtc=off -mta=off -bb0 -y`. Single input per archive, default solid mode, stored input name, LZMA2 dictionary and independent block settings automatic. Record actual method/dictionary from `l -slt`. Default archive checksums are included. Use `x -so -bb0` to decode. Compare both automatic and explicit full-CPU variants, using the faster aggregate at its actual output size. Disabling file timestamps reduces metadata drift.
- Fulgur uses versioned records with their integrity checks and complete framing. Invoke `-q -l fast|balanced -o output input` and `-q -d -o restored output`. Its framing stores bytes and no file metadata. Comparison with 7-Zip therefore includes the difference in single-file container semantics. Size parity threshold is 0.5%, reported separately from strict victory.

Record executable SHA-256, clock, driver, operating-system and toolchain versions, power policy, storage layout, and ambient workloads. Working set, exact allocation sizes, temperatures and clocks are logged when available. The file suite is process-cold and cache-warm. It does not measure cold storage or separate CUDA startup.

Use the native distribution build for package startup results. Record linkage and optional features for each executable, including any nondefault reference builds. For Linux use the release linkage described in `release/linux.sh`. Report a system-libarchive build under its own label when evaluating that deployment. Keep startup inside elapsed time for every codec.

### Statistical significance and permanent regression gates

Report throughput comparisons with trial spread (min–max range or half-spread) alongside medians. Do not claim a throughput win or regression when the relative difference is below `2.0%` or when the compared min–max trial ranges overlap; describe those outcomes as parity or within measurement noise. Reserve "faster" or "slower" for strictly separated distributions (slowest repetition of the faster build beating the fastest repetition of the slower build) that also clear the `2.0%` noise floor. Exact compressed-size differences are deterministic and reported without a noise floor, while keeping the `0.5%` size-parity reporting threshold for cross-codec summaries.

Permanent regression suites (`bench/regression_check.py`) enforce only sustainable non-regression thresholds (`min_ratio <= 1.0`, so comparing any healthy build against itself passes), paired interleaved rounds that alternate build order to cancel thermal and cache drift, exact compressed-size non-regression, and structural invariants (such as warm automatic parity with warm forced CUDA). Keep milestone-specific improvement targets in a separate opt-in JSON specification (`--targets-json`) rather than embedding one-off speedup targets in the permanent harness.

`batch_compare.py` measures a separate CLI workload. Each timed process handles all development inputs and writes one archive per input. It checks the manifest hashes before the suite, rotates Fulgur high, Zstandard 3 `-T0` and `-T32` across three repetitions, and verifies every restored file. The reported throughput divides total input bytes by the time of each complete process. Batch results amortize initialization and are reported separately from fresh process per file results. The [beta replay commands](BETA-REPLAY.md) describe the available controls and measurement boundaries.

The batch harness uses the unpacked Zstandard release on Windows and
`zstd` on PATH on Linux. Use `--zstd PATH` to pin a comparison binary.
Pass `--data-root` for the directory containing the corpus and
`--scratch-root` for the working inputs and outputs. Scratch defaults to
the data root. The harness hardlinks inputs into scratch when possible
and copies them before timing if linking fails. Record the scratch
medium and use the same location for every codec and repeat.

The `bwt-hybrid` suite rotates the experimental GPU hybrid with the two full-CPU LZMA2 configurations. Supply the GPU file encoder and the separately built CPU decoder using `--bwt-encoder` and `--bwt-decoder`. The suite records both executable hashes and verifies each decoded file. The same cache-warm, process-cold boundary and complete archive sizes apply. Run `report.py` with the combined result file to see category and per-file outcomes.

## Warm and device measurement

Measure first call, then steady-state on reusable contexts. Measure host-to-host from input buffer through fully formed output. Include all required copies, checksums, and synchronization. For device-only compression include all encode stages and device output construction. Use CUDA events for kernel-only breakdowns. Report boundary and record ratio with every measurement. Keep nvCOMP results separate until identical host/device semantics and framing costs have been accounted for.

The native CUDA harness records iteration 0 as first use, iterations 1–4 as steady state, and iteration 5 as a separate event-timed diagnostic. It reads each complete input before timing. Each timed encode and decode is verified. The Fulgur device time sums the encode and compaction events after upload and before size/result readback, across 8 MiB batches. The nvCOMP baseline processes one file per call, using 64 KiB internal chunks, native framing and `ComputeAndVerify`. nvCOMP requires CUDA for the decode timed here. These differences are reflected in the report. Working-set numbers are native harness process high-water marks and include earlier tests in that process. The Fulgur device allocation metric counts its explicit buffers, excluding runtime and driver allocations.

Run `py -3 bench/warm_report.py <csv> ...` to check development trial counts and summarize total archive bytes and complete warm-host rates. Use `--compare <reference.csv>` to list per-file size increases. For an unchanged hybrid format, `stream_compare.py --bwt-decoder <decoder>` uses the same independent CPU executable for both GPU builds and requires identical archive hashes after exact reconstruction.

`gpu_compare.py` runs the native harness in one fresh process per file, codec
and repetition. It rotates codec order and checks each source manifest hash.
The default matrix includes Fulgur fast, balanced, high and max-ratio, plus
nvCOMP 6.1.0 CUDA 13 LZ4, Zstd, GDeflate modes 1, 2, 4 and 5, and Snappy.
Build `fg_bench` with `FULGUR_BENCHMARK=ON`,
`FULGUR_NVCOMP_ROOT` pointing to the unpacked SDK, and the optional
FBW build flags for max-ratio. On Windows, put the SDK's `bin` on PATH.
On Linux, CMake records the SDK library location in the development build.
Use `--data-root` when the verified corpora are stored on a separate volume.

The opt-in `nvcomp-zstd-128k` and `nvcomp-zstd-256k` cases use larger
internal chunks. `nvcomp-ans` and `nvcomp-bitcomp` use 64 KiB chunks with
byte input and native checksums. Repeat
each named `--case` with `--repeats 1` under three independent timed
leases, rotating the selected codec list with `--order-offset`. Use a
separate `--memory-sample` run on each suite's largest input. The
framebuffer reading is an idle-adjusted sample and may miss transients.

```powershell
$env:CUDA_DEVICE_MAX_CONNECTIONS = '2'
py -3 bench/exclusive.py --conditions out/gpu-extended-conditions.json -- py -3 bench/gpu_compare.py build/experiments/gpu-comparisons-v12/fg_bench.exe out/gpu-extended.json --corpus real-extended --memory-sample
```

```sh
CUDA_DEVICE_MAX_CONNECTIONS=2 python3 bench/exclusive.py --conditions out/gpu-extended-conditions.json -- \
    python3 bench/gpu_compare.py "$HOME/.cache/fulgur/build/experiments/gpu-comparisons-v12/fg_bench" \
    out/gpu-extended.json --corpus real-extended --data-root "$HOME/fulgur-bench/data" --memory-sample
```

Use iterations 1–4 for the warm comparison. Preserve first-operation
timings separately. Both implementations accept the full uncompressed
host buffer and return a complete checksummed host archive. Decode starts
with the archived host bytes and returns the complete host output. nvCOMP
uses its native frame and GPU decoder. Fulgur defaults to its portable CPU
decoder. Use `--sdk-decode` with a `FULGUR_CUDA_DEVICE_API=ON` build to
measure the production host-buffer SDK on the same boundary. That mode
records the observed backend for each restore, since the SDK can choose
CPU for a workload. Keep the two Fulgur modes distinct. The harness checks
the decoded size and compares every returned byte outside the timer. Keep
time to first archive separate from warm calls. `first_archive_ms` starts
with the input already in host memory, before codec setup, and ends when
the complete archive reaches host memory. It includes buffer allocation
and initialization. Use ordinary timing processes for this metric, since
the separate device-memory diagnostic initializes CUDA before codec setup.
Group summaries sum per-file median setup and first-call times and give
the maximum process working set and tracked allocations. A null tracked
allocation means the metric was unavailable. For queued Fulgur encodes,
the tracked buffers and phase timings from the separate instrumented
iteration cover the primary encoder queue and exclude SDK decoder
allocations. In portable mode use a separate `--memory-sample` run
to estimate the total device footprint, including peer queues and codec
workspace. Samples are taken at operation boundaries and can miss
transient allocations. Host working set includes the full input, archive,
and reconstruction buffers in this harness.

Keep individual archive lengths for any variable-size codec. Require the
candidate's worst observed aggregate size to be no larger than the
competitor's best, and its slowest complete encode repeat to beat the
competitor's fastest, for a strict measured compression Pareto win.
For a contaminated suite, use `--case MEMBER` to retest a manifest entry
under its own timed lease. Keep the full-suite report and its flags.
Pass the selected reports to `py -3 bench/gpu_merge.py OUTPUT.json REPORT.json ...`.
Keep each report beside its `-conditions.json` sidecar. The merge checks that
every member has clean conditions and identical run settings, and aggregates
bytes and times across the complete manifest before computing throughput.
It sums each file's fastest and slowest repeats independently to bound
throughput because separately timed files have no shared repeat order.
If a three-repetition case is repeatedly flagged, use separate timed leases
with `--case MEMBER --repeats 1` and increment `--order-offset` for each clean
slice. `gpu_merge.py --split-repeats` requires three clean repetitions per
member and accepts clean three-repetition reports too.
If a codec group is still flagged, run `--case MEMBER --codec NAME --repeats 1`
under independent leases and alternate the order of codec retests.
Select the full comparison set with repeated `gpu_merge.py --codec NAME`
arguments. This requires three clean repeats for every file and codec pair.
Report decode throughput and memory as separate dimensions. The
per-process peak working set includes input, output bounds, verification
buffers and library overhead. `--memory-sample` runs a separate diagnostic
on the largest file and reports the largest observed framebuffer increase
after encode or decode on the idle device. It excludes the CUDA context
baseline and may miss freed transient allocations.

For the matched CPU buffer comparison, use
`py -3 bench/zstd_buffer.py --corpus real-dev --dll build/deps/zstd-mt/lib/zstd.dll`
with the multithreaded DLL built below. The four steady-state repetitions for
each worker count use one reusable context per input. Summarize with
`bench/warm_report.py --manifest bench/real-dev-manifest.json --codec zstd3-32`.

On WDDM, run `bench/windows_gpu_peak.ps1` under the resource lease, separately from throughput tests. It samples dedicated GPU memory attributed to the encoding process and checks reconstruction with an independent decoder. Use a development stream long enough for several samples. The largest sample is a lower bound for the process peak. On a 712,308,604-byte development stream formed by concatenating the manifest in order four times, fixed FBW v53 sampled 4,701,298,688 bytes of dedicated usage across seven valid readings. [Diagnostic](results/bwt-v53-wddm-peak.json)

Use an x64 Release build of Zstandard 1.6.0 source (commit `916e8e70b33317d469a41ee837e47317807815c8`) with MSVC and `-DZSTD_MULTITHREAD_SUPPORT=ON -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_STATIC=OFF` for the warm DLL baseline. The DLL bundled with the official Windows CLI lacks the worker parameter. The tested DLL SHA-256 is `5927e9e7245eb2d5b8e6a0c73982da6a9b66e87e18649e0d853ec370900e3ba1`. Use `bench/zstd_buffer.py --dll build-zstd/lib/Release/zstd.dll` to run it. Level 3 and checksums are enabled. Request 0, 1, 16 and 32 workers with default job/window settings. Treat iterations 1–4 as steady state.

For official validation, freeze a separate manifest and category vote definitions before running any comparisons. Every file must reconstruct exactly. Keep non-winning categories and individual files in reports. Use the same fixed preset across the full manifest.

## Block-sorting development comparison

The optional `block-sort` suite runs libbsc 3.4.1 with 25 MB default blocks, automatic threads, default checksums and adaptive QLFC. Encode with `e input output -m0 -e2`, with separate `-G` and `-p` variants. Decode all archives with `d input output` without CUDA acceleration. The CUDA-enabled case uses GPU block sorting when applicable and CPU entropy coding. This suite uses the same cold CLI timing and exact comparison procedure as the CPU suite.

Use `--bsc-configuration` once per configuration to rotate, for example
`bsc-st5-e0-cuda` and `bsc-st8-e0-cuda`. Orders 5, 6 and 8 use
`-mN -G -p` and either `-e0` for fast QLFC or `-e2` for adaptive QLFC.
The transform can use CUDA and QLFC runs on the CPU. Verify GPU execution
separately because libbsc can fall back to CPU Sort Transform at orders
5 and 6. The default BWT comparisons retain their original settings.

The first holdout is the exact input list in `validation.py`. It combines a Wikipedia dump, Linux source tar, NOAA observations, BERT weights, held-out Silesia files, open video and fixed synthetic controls. Each named category receives one vote. Overall totals are byte-weighted. The large public text, source and structured files provide separate real-world categories, with smaller categories retained in the report. The synthetic stream exceeding VRAM is a separate stress test and is excluded from the comparison totals. No holdout files were used to choose or tune these presets.

The 1.6.0 library reports level 3's `windowLog=21` for all development files and every holdout file except the 49-byte file (`windowLog=10`). Its default strategy is `dfast` and it uses no external dictionary. For that 2 MiB window, the [1.6.0 multithreaded source](https://github.com/meta/zstd/blob/v1.6.0/lib/compress/zstdmt_compress.c) sets the automatic target job size to 8 MiB. Source length can limit the number of jobs that actually run.

Holdout file comparisons use the two established full-CPU configurations per competitor (Zstandard T0 and T32, LZMA2 automatic and 32 requested threads) and all three fixed Fulgur presets, with three repetitions each. The development run records the other threading modes. A per-trial checkpoint permits a stopped run to resume with the same executable hashes, manifest, configurations and repeat count.

For the default parallel LZMA2 backend, chunk size is four times dictionary size, clamped to the limits in the [7-Zip 26.06 encoder](https://github.com/ip7z/7zip/blob/26.06/C/Lzma2Enc.c). A 32 MiB dictionary therefore defaults to 128 MiB chunks. Level 5 uses roughly two worker threads per chunk, with available file chunks constraining actual concurrency. Build separate tuned sweeps with `--cpu-configuration lzma2-chunk32m` and `lzma2-chunk64m`, keeping the 32 MiB dictionary request and 32-thread request. The sweep does not replace the primary defaults.

The secondary development suite uses Zstandard levels 1, 6, 9, 15 and 19 at T0; multithreaded LZ4 1.10.0 at levels 1 and 9 (HC), with T0, default independent blocks, frame checksum, and content size; the 7-Zip Deflate ZIP backend at level 5 with automatic threading; and optional libdeflate 1.27 gzip level 6 (single thread and streamed to the output file). These are file and archive results. Obtain the optimized gzip executable with `py -3 bench/exclusive.py --resource -- pwsh -NoProfile -File bench/prepare.ps1 -Secondary`.

For a native Windows resource run, pass `--windows-peak-ram` to `bench/run.py`. The process peak working set is collected after the wall clock stops, from the original compressor and decoder process handles. It covers the corresponding process and its threads and includes resident shared pages. Device memory is a separate metric. The flag is included in the checkpoint identity so resource collection stays consistent across resumed trials.

Acquire with `py -3 bench/validation.py`. Retain existing downloaded data to reproduce the NOAA snapshot if upstream revises it. The Big Buck Bunny clip is by Blender Foundation, licensed CC BY 3.0, distributed through the [Wikimedia Commons media page](https://commons.wikimedia.org/wiki/File:Big_Buck_Bunny_medium.ogv). See the manifest for other data sources. The repository does not redistribute the inputs.

## Independent validation supplement

Acquire with `py -3 bench/validation_supplement.py` using Python with Pillow and SoundFile. The script materializes public text, source, firmware, logs, scientific data, model weights, game projects, and paired raw and compressed image and audio files. Each materialized file gets one preassigned category. Commit the content manifest before any codec evaluates it. Preserve the original validation separately and report the supplement's byte-weighted aggregate and all category results using the same strict comparisons. Supplement results cannot replace a failed original validation. The paired image and audio representations each count once in their own categories. See the supplement manifest for sources and byte-generation steps.
