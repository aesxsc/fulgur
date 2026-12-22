# Changelog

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

See the [release notes](release/notes/v0.1.0-rc.2.md) for package choices
and platform requirements.
