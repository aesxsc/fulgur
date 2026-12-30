# Changelog

## 0.1.0

Initial public release of Fulgur.

### Core codec and wire format

- Established the permanent `0.1.0` archive format baseline (`FULG v7, v10, v17,
  v19, v49`; `FBW v56`; `FGIC v3` whole-stream XXH3-128 integrity wrapper;
  `FGAR v1` compressed POSIX tar/PAX directory archives).
- Four presets spanning speed to archival density: `lz` (`FG_LZ = 1`), `fast`
  (`FG_FAST = 2`), `high` (`FG_HIGH = 3`, default), and `extreme`
  (`FG_EXTREME = 4`).
- GPU-native CUDA encoders and decoders covering Turing through Blackwell
  (`sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_100`, `sm_120`, plus `compute_75`
  PTX), with portable multi-core x86-64 and ARM64 NEON CPU decoding for every
  archive.
- Archival `extreme` (`FBW v56`) with GPU BWT on blocks up to 1 GiB of original
  data (≤640 MiB transformed), exact stratified filter selection (word tables,
  striped LZP, byte-plane gathers, phase-invariant lag-`d` deltas,
  x86-64/ARM64/8-tap differential LMS PCM filters `78–79`), cache-aligned joint
  context mixing, 1 MiB contextual nested `v49` LZ fallback, multi-core CPU
  restore, and cycle-safe GPU inverse BWT on large archives.
- Standalone 3-file C++20 rescue decoder (`rescue/fulgur_rescue.cpp`) verified
  against 21 SHA-256-pinned compatibility fixtures covering every active format.

### CLI and workflow

- File, pipe, `tar -I fulgur`, checksummed directory archive (`-a`), recursive
  batch (`-r`), and self-extracting archive (`--sfx`) workflows with safe
  staging, single-file permission/timestamp preservation, `--verify`, `--rm`,
  `--sync`, `--json`, `--jsonl`, and `--progress`.
- Hardware-aware `--backend auto` routing with transparent per-user GPU
  sessions on Linux and Windows (auto-trimmed after 5 s, auto-exited after 60 s
  idle, auto-suppressed in CI, Kubernetes, and SLURM).
- Resource controls (`-T`/`--threads` honoring cgroup quotas and affinity,
  `--memlimit`, `--vram-limit`) and built-in cross-platform benchmarking
  (`fulgur bench`, `--full`, `--compare`, `--save`, `--compare-reports`).

### C, CUDA, and Python SDKs

- Stable C11 host and streaming API (`include/fulgur.h`) with single-buffer,
  batched, and flags-based streaming (`FG_STREAM_PIPELINED`,
  `FG_STREAM_CHECKED`), reusable `fg_decoder`, allocation-free `fg_inspect`,
  resource controls, and thread-local `fg_get_last_error()`.
- CUDA Device and Batched SDK (`include/fulgur_cuda.h`) supporting whole-buffer
  and zero-workspace pointer-array batched VRAM compression/decompression on
  caller-owned `cudaStream_t` queues.
- Typed Python bindings (`bindings/python/`) with `fulgur.open()` binary/text
  streaming, NumPy buffer support, and zero-copy CuPy/PyTorch CUDA tensors.

### Distribution and platforms

- Universal Linux x86-64 CLI distribution (`install.sh`, portable tarball,
  zero-dependency musl static CPU fallback, `.deb`, `.rpm`, Arch `fulgur-bin`
  `PKGBUILD`), consolidated CPU/CUDA Linux SDK tarball (`Fulgur::fulgur` and
  `Fulgur::cuda`), universal Windows x64 ZIP and consolidated SDK ZIP (with
  Scoop and WinGet manifest generators), signed APT/DNF repository generator,
  deterministic source tarball, CycloneDX 1.5 SBOM, and single aggregate
  `SHA256SUMS`.
- Validated across Linux x86-64 (Ubuntu, Fedora, Arch), Linux ARM64 NEON,
  Alpine/musl source builds (worker stacks `< 32 KiB`), macOS source/Homebrew
  builds, and native Windows 11 x64.
