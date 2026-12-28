# Changelog

## 0.1.0

Definitive first public release of Fulgur.

### Data-driven preset architecture (`lz`, `fast`, `high`, `extreme`)

- Consolidated the public preset ABI around four distinct Pareto frontiers:
  `FG_LZ = 1` (`lz`, raw GPU/CPU `FULG v7`), `FG_FAST = 2` (`fast`, promoted
  `FULG v17` GPU / 2-way CPU), `FG_HIGH = 3` (`high`, default `FULG v19` GPU /
  `v10` CPU), reserved slot `4`, and `FG_EXTREME = 5` (`extreme`, `FBW v56`).
  Retired pre-release `balanced` and `max-ratio` with actionable migration
  hints while preserving permanent decoding of all historical `FULG v1–v19` and
  `FBW v51–v56` archives (verified across all 25 pinned fixtures).
- Renamed `FG_CUDA_BATCH_FAST_ONLY` → `FG_CUDA_BATCH_LZ_ONLY` (`lz_only` in
  Python) and `FG_FEATURE_CUDA_MAX_RATIO` → `FG_FEATURE_CUDA_EXTREME`
  (`BuildFeatures.cuda_extreme` in Python).

### GPU LZ, Fast, and High performance (zero wire changes)

- Added a 64-way parallel speculative `FULG v7` GPU device scanner, pinned
  `DeviceScanPlan` pre-launch wave pipelining, vectorized 16B funnel-shift
  verbatim copying with fused Adler-32 on pure-verbatim batches, vectorized
  literal expansion, and `AlignedSrc` compile-time specialization on `FG_LZ` —
  reaching **12.14 / 37.03 GB/s** on resident VRAM **LZ** (**2.36×** `nvCOMP
  LZ4` encode, **+65%** decode vs `0.1.0-rc.4`), **8.27 / 19.56 GB/s** on VRAM
  **Fast** (`56.56%`), and **5.17 / 20.16 GB/s** on VRAM **High** (`52.85%`).
- On the 18-file production suite (10.37 GB), warm CLI **Fast** hits
  **4.03 GB/s** at **37.58%** (**2.01× faster** and **1.57 GB smaller** than
  `lz4 -1`; **2.73× faster** and **324 MB smaller** than `zstd -3`).
- Extended `bench/regression_check.py` across all four presets, batched
  64/256 KiB VRAM kernels, cold/warm/pipe/CPU CLI, Extreme, mixed-6, GPU
  session idle lifecycle, and multi-core checked-streaming scaling invariants.

### CPU streaming scalability, CUDA-archive CPU decode, and built-in benchmark

- **Eliminated checked-streaming negative scaling and per-call allocation churn:**
  Replaced per-call large `mmap`/`munmap` allocations and 16-thread spawn storms
  in `decompress_stream_parallel` with a buffered 120 KiB `XXH3-128` stream
  reader (with zero-copy direct large-payload reads), right-sized growable
  decode slots backed by a bounded decoder-owned / pure-memory 64 MiB slot cache
  (`--memlimit` and `fg_decoder_trim` aware), a single shared backlog-gated
  worker pool (`soft_cap = 8`, single-CCD capped for plain `v7` LZ), reusable
  `fg_encoder` streaming buffers (`stream_next_in`/`out` and overlapped `High`
  peer), and fixed-capacity `noexcept` `v10` worker scratch caches. On 16C/32T
  Zen 3, checked CPU restore jumped **2.4×–3.1×** (`LZ` 1,830 → 4,982 MB/s,
  `Fast` 1,226 → 3,775 MB/s, `High` 1,190 → 2,914 MB/s), checked CPU encode
  exceeded the pre-optimization baseline (`LZ` 2,028–2,165, `Fast` 1,527–1,634,
  `High` 978–1,054 MB/s), and regular-file `stdin` redirection (`fulgur -c < f`)
  now uses the warm GPU session directly (**+31%** on `data/real-dev/`).
- **2.5×–2.7× faster portable CPU restore of CUDA archives (`v16`–`v19`):**
  Packed 12-stream rANS decode tables into single 32-bit entries, specialized
  templated LZ/sub replay with 64-bit branchless bit reads and wild 16B
  SSE2/NEON copies, and parallelized all 16 intra-batch rANS entropy groups
  overlapped with sequential LZ replay (16 MiB CUDA High CPU restore 1,213 →
  3,324 MB/s; CUDA Fast 1,465 → 3,659 MB/s; zero wire changes).
- **256 KiB batched CUDA multi-warp scaling & Extreme incompressible fast-path:**
  Added multi-warp batched `FG_LZ` kernels (`8` warps encode / `16` warps decode
  above 64 KiB, lifting 256 KiB batched VRAM on the 64 MiB mixed corpus from
  12.64 / 22.79 GB/s to **21.56 / 62.35 GB/s** with 0 B temp VRAM), plus a
  conservative 4-quarter incompressible fast-path and multi-core `FG_HIGH`
  member parallelization in Extreme (incompressible speed 4 → 1,919 MB/s CPU,
  19 → 1,753 MB/s CUDA; 24 MiB CPU Extreme +78% at bit-identical density).
- **Redesigned `fulgur bench --full` and `--compare-reports`:** Added a
  plain-English **At a Glance** summary with clearly labeled projected time/size
  equivalents, a data-driven **Bottom line**, quantified preset tradeoffs, and
  optional auto-detected installed-tool CLI comparisons (`zstd`, `lz4`, `gzip`;
  customizable via `--compare`, skippable via `--no-compare`) using an isolated
  warm GPU session on Linux CUDA and `posix_spawn` for accurate cold-process CLI
  startup probes (`7.7 ms` on 5900XT), plus L3 topology and CUDA version
  diagnostics, JSON schema 2 (`--save`), and zero-dependency
  cross-machine/historical report comparison (`--compare-reports` / `--diff`).

### Extreme (`FBW v56`) archival density, CPU speedups, and GPU inverse BWT (zero wire changes)

- Replaced order-0 filter heuristics in `src/extreme.h` with parallel exact
  SA-IS BWT + production `Joint` scoring across stratified windows, added
  explicit forward byte-plane gather (`2..32`) in `src/filters55.h`, and
  enabled `short_striped` for short-record tabular files (zero wire change,
  100% compatible with existing decoders). Reaches **45.43 MB (21.44%)** on
  the 12-file **Silesia corpus** (smallest total ahead of `bzip3 -b 64`,
  `bsc -b64 -e2`, `xz -9e`, `7z -mx=9`, and `zstd --ultra -22`),
  **438.0 MB (8.03%)** on the **5.46 GB archival suite** (including
  `ghcn-2020.csv` at **67.6 MB / 5.07%**), and **1,421.8 MB (73.04%)** on the
  **1.95 GB supplementary archival suite** (smallest measured total, within
  0.5% size parity of `bzip3 -b 64` at 1.54× faster encode and 2.59× faster
  CPU restore).
- Added bijective GF(2) linear context-index permutations (`JointPerm` in
  `src/joint.h`, packing hot rank/run nodes `0..3` into one 64-byte cache line
  while preserving every adaptive collision bit-for-bit), pointer-based
  branchless `RangeReader` + SSE2 `reverse_runs`, flat 65,536-slot word
  hashing, 2 MiB `MADV_HUGEPAGE` link buffers, packed 32-bit `< 16 MiB` CPU
  inverse-BWT links, dynamic `TileQueue` scheduling in CPU Extreme, and
  parallelized `restore_words()` / `bwt_forward_links()` / LZP / Adler-32
  restoration — reaching **337 MB/s** CPU restore across the 5.46 GB archival
  suite (`enwik9` **4.81 s** in `v010-bwt-compare.json`).
- Added a pure standalone CUDA inverse-BWT decoder (`src/fbw_unbwt.cuh`,
  SM 75+, cycle-bounded 16,384-segment survey with exact host single-cycle
  completeness proof, verifying every `FBW` checkpoint and respecting
  `fg_get_vram_limit()`), integrated into `fg_cuda_decompress_host`,
  `fg_cuda_decompress_stream`, warm GPU sessions, and CLI `--backend auto` for
  `>= 32 MiB` `FBW` archives — lifting 5.46 GB Extreme restore to **362 MB/s**
  (`enwik9` **4.54 s**, `HDFS.log` **2.72 s**, `ghcn-2020.csv` **3.14 s**).
- Fixed `likely_incompressible` in `src/extreme.h` so `> 512 MiB`
  incompressible GPU members split cleanly under the decoder's `plain_limit`.

### Batched CUDA Device API, C ABI diagnostics, and Python streaming

- Added GPU-native pointer-array batched APIs `fg_cuda_compress_batch()` and
  `fg_cuda_decompress_batch()` (`fg_cuda_batch_options`,
  `FG_CUDA_BATCH_LZ_ONLY`) with zero temporary workspace VRAM and zero host
  synchronization on non-NULL streams for `FG_LZ`. At 16 KiB, **LZ** reaches
  **18.93 / 42.95 GB/s** (**2.51×** `nvCOMP LZ4` encode); at 64 KiB,
  **17.76 / 49.84 GB/s** (**2.77× / 1.34×** `nvCOMP LZ4`); at 256 KiB,
  **13.97 / 27.03 GB/s** (**5.27× / 2.42×** `nvCOMP LZ4`).
- Added structured thread-local diagnostics (`fg_error_info`,
  `fg_get_last_error()`, `fg_clear_last_error()`), resource-control C APIs
  (`fg_set_thread_limit()`, `fg_set_decode_memory_limit()`,
  `fg_set_vram_limit()`), and [`docs/compatibility.md`](docs/compatibility.md).
- Upgraded Python bindings with `fulgur.open()` (binary and text streaming),
  `compress_stream()`/`decompress_stream()`, `CudaEncoder.compress_batch_into()`/
  `CudaDecoder.decompress_batch_into()`, `FulgurError.detail`, resource
  controls, full `.pyi` stubs, and `release/python-wheels.sh`.

### Release engineering, universal distribution, and cross-platform support

- **Universal Linux x86-64 distribution & hardware-aware auto-routing:**
  Consolidated standard Linux x86-64 distribution onto one universal CLI
  (`fulgur-linux-x86_64`, `Fulgur-0.1.0-linux-x86_64.tar.gz`,
  `fulgur_0.1.0-1_amd64.deb`, `fulgur-0.1.0-1.x86_64.rpm`, and AUR
  `fulgur-bin`) with zero NVIDIA driver dependencies, while keeping
  `fulgur-linux-x86_64-static` for Alpine/musl and CUDA-free environments
  (15 total release files including `install.sh`, per-artifact CycloneDX 1.5
  SBOM, and aggregate `SHA256SUMS`; 3 AUR packages). Replaced hardcoded GPU
  throughput assumptions in `--backend auto` with SM-count and memory-bandwidth
  estimation, separating GPU readiness from profitability so entry-level GPUs
  never slow down faster CPUs.
- Added CLI `-T`/`--threads` (with Linux cgroup v2/v1 + affinity detection and
  strict env parsing), `--memlimit`, `--vram-limit`, `--sync`, CI/Kubernetes/SLURM
  auto-session suppression, and hardened `--rm` error retention across metadata,
  `fsync`, and `close` failures (verified with 12 `LD_PRELOAD` fault cases).
- **Native Windows x64 parity (CLI, CUDA GPU sessions, SDK, Python, packaging):**
  Added native Windows per-user transparent GPU sessions (SDDL-protected Named
  Pipes with `PIPE_REJECT_REMOTE_CLIENTS` + `EqualSid`, `DuplicateHandle` file
  transfer, unnamed SHM streaming, clean cancel/idle lifecycle), native Win32
  `fulgur bench` file/peer/cold-probe/`--full` comparisons (`CreateProcessW` +
  `GetProcessMemoryInfo`), Windows L3 topology & `GetProcessAffinityMask`
  detection, `WT_SESSION` truecolor + `CP_UTF8` console output guard,
  `longPathAware` manifest, 128 KiB stdio decode buffering, read-only `-f`
  replacement, `FlushFileBuffers` + `expected_id` reparse-safe metadata
  hardening, MSVC + MinGW `fulgur-rescue` exclusive-create portability,
  persistent CUDA streaming pinned upload slab + 8 MiB GPU decode staging
  (+2.0×–3.8× CUDA checked streaming), deterministic `/pathmap:` MSVC SDK
  builds, static CUDA SDK ZIP packaging (`release/windows.ps1 -Sdk`), NSIS
  pre-install/uninstall GPU session stop hooks, and validated Windows CPU +
  CUDA+BWT Python wheels.
- Added native Blackwell `sm_100` + `sm_120` SASS coverage, native **ARM64
  NEON SIMD** (`adler32`, `FBW` joint mixer, `v16` rANS refill & delta
  literals; 12/12 AArch64 CTest pass), **macOS** portability (`ArchiveLocale`
  UTF-8 fallback, `@loader_path`, `release/macos.sh`, Homebrew formula),
  **Alpine/musl** portability & 128 KiB thread-stack safety (12/12 musl CTest
  pass), deterministic CycloneDX 1.5 SBOM generation (`release/sbom.py`), and
  hardened release staging verification (`ops/verify_release_stage.sh`).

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

See the [release notes](release/notes/v0.1.0.md) for package choices
and platform requirements.
