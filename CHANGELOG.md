# Changelog

## 0.1.0-rc.4

### Linux GPU sessions

- Warm `auto` now passes regular file descriptors directly to the GPU worker.
  The CLI retains checksum handling, staged output, `--verify`, `--rm`,
  interruption handling and CPU fallback.
- Warm GPU routing starts at 256 KiB for High and Balanced and 1 MiB for Fast.
  Pipes and directory archives use pinned shared memory and `eventfd` wakeups
  in place of polling.
- `fulgur gpu stop` now waits for CUDA context teardown before returning.

### Codec and compatibility

- High's CUDA decoder shortens chains of dependent copies during each pass.
  The encoder parallelizes suffix comparisons and reuses pricing tables in
  shared memory. Fast skips redundant match searches.
- The wire format is unchanged. Both the library and the
  [standalone rescue decoder](rescue/README.md) read the
  [25 pinned fixtures](tests/fixtures/README.md) covering FULG 1–19 and FBW 51–56.

### CLI integrity and metadata

- Single regular-file compression and decompression (including `-r` batches)
  now preserve source permissions (masked to `0777`, stripping setuid, setgid,
  and sticky bits) and timestamps (`futimens` on POSIX, `SetFileTime` on
  Windows) while keeping staging files private at `0600` until publication.
- `--rm` now rejects symbolic links, verifies destination inode identity before
  removing decompressed sources as well as compressed sources, and preserves
  permissions and timestamps across compress/restore round trips.
- Archive-disabled builds (`-DFULGUR_ARCHIVE=OFF`) report actionable errors for
  archive options and pass their full CTest suite across CPU and CUDA builds.

### Distribution and validation

- Consolidated Linux x86-64 release assets to 15 files backed by a single
  aggregate `SHA256SUMS` manifest (standalone CUDA and static CPU executables,
  portable CUDA runtime and CPU/CUDA SDK tarballs, DEB and RPM packages, source
  tarball, consolidated notices, and the static glibc LGPL relink kit), plus
  four validated Arch AUR recipes (`fulgur`, `fulgur-bin`, `fulgur-cuda`,
  `fulgur-cuda-bin`). Independent builds reproduced every release file byte for
  byte.
- Added verified BWT and archival benchmarks (`bench/bwt_compare.py`) comparing
  Extreme against `bsc`, `bzip3`, `xz -6`, and `zstd -19` across 5.46 GB, and
  verified all peer outputs in the 6-command CLI workflow. The
  [performance guide](docs/performance.md) separates cold and warm CLI runs,
  host-buffer transfers, and device-resident work.

## 0.1.0-rc.3

Architectural refinement, transparent GPU session lifecycle, SDK resource reuse,
CLI ergonomics, and regression recovery for Fulgur 0.1.0.

- **Unified transparent GPU session (`--backend auto`, Linux CUDA):**
  Eliminates the manual daemonless vs resident split. Small cold inputs stay
  on CPU without spawning a session or initializing CUDA; large cold inputs
  start on CPU while a per-user GPU session warms asynchronously and hand off
  mid-stream via a worker-owned reusable 3-slot `memfd` shared-memory pipeline
  with 2 concurrent CUDA lanes; subsequent invocations transparently reuse the
  warm GPU context across files, pipes, `-a` archives, `-r` batches, and
  `--sfx` with live TTY progress, foreground FGIC checksums, automatic idle
  workspace trimming, and idle exit. Adds `fulgur gpu status|stop|warm`,
  `--no-gpu-session`, and `FULGUR_GPU_SESSION=0|1` (retaining `fulgur daemon`
  and `--daemon`/`--no-daemon` aliases).
- **SDK & Python resource reuse:** Adds `fg_encoder_trim()` (including FBW
  scratch release) and reusable portable `fg_decoder` (`fg_decoder_create`,
  `fg_decoder_decompress`, `fg_decoder_decompress_batch`,
  `fg_decoder_decompress_stream`, `fg_decoder_trim`, `fg_decoder_destroy`)
  backed by a persistent `BatchPool`. Fixes `fg_cuda_decoder_trim()` to trim
  both High and legacy decoders, adds C-backed Python `Decoder` + `trim()` +
  fork-safe bounded one-shot encoder caching + `fulgur.clear_cache()`, and
  unifies `< 256 KiB` AUTO routing in `compress_batch`.
- **Kernel & decode performance:** Fuses v19 `SUB-rep0` probing into pass-1
  reparse (deleting the standalone `probe_sub_groups_v19` kernel; VRAM-resident
  High encode reaches 5.00 GB/s at identical 52.85% density and warm-host SDK
  High reaches 4.54 / 9.73 GB/s). Switches `EdgeCodec<true>` to single-bit
  bit-23 flags, keeps non-SUB v19 host batches on `EdgeCodec<false>`, promotes
  warm-host CUDA decode pinning after 1 call or 16 MiB, vectorizes CPU `v16`
  `SUB-rep0` literal decoding with SSE2 + branchless context LUT, raises
  `stream_decode_workers` 8→16, enables pipelined CPU decode on unknown-size
  pipes (+62% to +72% faster pipe CPU restore), and reuses per-worker
  `MatchIndex` in CPU `v10`.
- **CLI ergonomics:** Adds `--jsonl` streaming newline-delimited JSON,
  `--progress auto|always|never`, `-V -v` and `-V --json` capability inspection
  without touching CUDA, enriched JSON `"error"` reasons on failures, true
  wall-clock batch summary throughput, friendly no-arg TTY quick usage,
  `--info` payload clarity, 1 MiB heap-backed tar I/O blocks, and
  `fulgur bench -q/--cold/--warm` (plus `cuda_v19` in bench JSON). Updates
  bash/zsh/fish completions and `man fulgur`.
- **Lasting regression detection:** Adds `bench/regression_check.py` verifying
  VRAM-resident High, `enwik9` cold/warm/opt-out/CPU-restore, mixed-6
  cold→warm sequences, and idle trim/exit lifecycle against a preserved
  baseline.

## 0.1.0-rc.2

Definitive Linux x86-64 public release candidate for Fulgur 0.1.0.

- **Daemonless adaptive CPU→GPU hybrid engine (default `--backend auto`):**
  Single-process CLI compression starts immediately on the CPU without waiting
  for CUDA driver initialization, launches CUDA asynchronously only when
  hardware-aware cost modeling predicts a win, and transitions mid-stream into
  wire-compatible `FULG v19`/`v17`/`v7` records using a native CPU `v19`
  encoder and zero-copy handoff into the unified overlapped GPU pipeline.
- **NVRM `cuInit` contention cap & scheduling refinement:** Caps CPU
  compression to 4 threads solely while async CUDA context initialization is
  in flight (preventing the +105–230 ms driver-mutex contention cliff on
  16–32-thread hosts), restores full 2×16 pipelined CPU concurrency on
  known-size CPU-only files, and preserves full GPU `v17` density on large
  Balanced files (`>= 192 MiB`).
- **Folder compression (`-a` & `-r`):** Directory archives stream directly
  through the hybrid path without 8 MiB probing stalls, and recursive `-r`
  runs initialize CUDA at most once per invocation while routing small files
  (`< 128 KiB` average per batch) on multi-core CPU `v10`.
- **Optional per-user Linux resident worker (`fulgur daemon`) & reliability:**
  Explicit opt-in warm CUDA worker (`fulgur daemon start|stop|status`,
  `--daemon`, `--no-daemon`) with idle workspace trimming, auto-exit, peer
  credential verification, transactional `Outcome::Indeterminate` staged-output
  recovery on worker crash/kill, and signal-safe `HybridSession` teardown.
- **Architecture & verification:** Unified GPU streaming (removing the
  duplicated hybrid GPU loop), enforced immutable per-stream `StreamPlan`
  contracts, and verified across CUDA/CPU-shared CTests, Clang ASan+UBSan+LSan,
  TSan, `compute-sanitizer` (`memcheck`/`synccheck`), 50,000 libFuzzer runs,
  and all 25 pinned compatibility fixtures.

## 0.1.0-rc.1

Public release candidate for Fulgur 0.1.0.

- **GPU High (`FULG v19`, default preset):** Zero-VRAM stratified pilot
  conditional entropy reparse and chain-safe `SUB-rep0` literal prediction,
  plus improved GPU `Fast` lazy-12 matching.
- **CPU High (`FULG v10`):** Expanded 64K hash index and 1 MiB seeded lookback
  across 2 MiB parallel decode chains (zero wire changes).
- **Extreme Archival (`FBW v56`):** Up to 1 GiB dictionary-filtered GPU block
  sorting with member-trained reverse-lex case-folded word tables (filter 77)
  and bounded VRAM OOM retries, short 16-byte striped predictions (filter 76),
  single-pass sampled reversible filtering (parallel 8 MiB LZP, x86 BCJ, ARM64
  branch, SWAR BF16/FP16/FP32 bit-plane transpose, PCM16 multi-channel delta,
  periodic delta), SSE2-accelerated joint rank/run coding, and bounded-RSS
  64 MiB CPU sorting.
- CLI presentation overhaul: terminal progress bars with throughput and ETA,
  aligned completion summaries, aligned `--info` on terminals, member/verified
  footer for `--list`, and error diagnostics with did-you-mean suggestions.
  `fulgur bench` now accepts `--color auto|always|never` and shares the same
  terminal detection and styling rules.
- `max-ratio` is retired on the CLI and bench. It remains a hidden alias for
  `extreme` with a one-line stderr note (suppressed by `-q` and `--json`).
  The C ABI `FG_MAX_RATIO` and Python `level="max-ratio"` keep their deprecated
  FBW v53 semantics, and archives written by the preset decode forever.
- Python emits a `DeprecationWarning` for `level="max-ratio"`.
- Updated light/dark performance charts, `enwik9` frontier chart, frozen
  18-file 2026 production workload manifest, and 25 permanent SHA-256-pinned
  compatibility fixtures.

## 0.1.0-beta.9

Linux x86-64 beta candidate. The archive format and C API are unchanged.

- High uses local matches to estimate literal prices on CUDA.
- Max-ratio and Extreme pack match positions into a smaller GPU workspace.
- The CPU reader schedules independent blocks as workers become available.
- Interrupted writes and out-of-order worker failures have new regression tests.

- Compress files, pipes and directory archives with the CLI. The default
  High preset selects a backend automatically. All archives restore on a CPU.
- Verify new archives against the source with `--verify`. The CLI keeps the
  source by default and verifies before removing it with `--rm`.
- Inspect archives with `--info`, list directory entries with `--list`
  and check integrity without extracting with `--test`.
- Compare codecs on your own files with `fulgur bench --compare zstd,lz4,xz`.
- Integrate the C library, Python extension or CUDA device-buffer API.
- Recover files with the standalone C++20 reader and inspect the format
  using the wire specification and compatibility fixtures.

See the [release notes](release/notes/v0.1.0-rc.4.md) for package choices
and platform requirements.
