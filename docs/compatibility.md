# Archive Compatibility & API/ABI Stability Policy

Fulgur's permanent archive compatibility commitment begins with its first
public release, **`0.1.0`**. An archive written by `0.1.0` or any subsequent
release will remain readable by all newer releases and by the standalone rescue
decoder, independent of GPU architecture, CUDA driver, or operating system.

---

## 1. Archive format compatibility

Fulgur defines four public framing families (see [docs/format.md](format.md)
for byte-level layouts):

| Format | Magic | Active versions in `0.1.0` | Compatibility guarantee |
| --- | --- | --- | --- |
| **FULG** | `FULG` + version `u32` | `v7` (CPU LZ/Fast, CUDA LZ), `v10` (CPU High), `v17` (CUDA Fast), `v19` (CUDA High), `v49` (nested CUDA Extreme LZ) | Backward-decoded permanently by all newer CPU and rescue decoders; direct CUDA device APIs (`fg_cuda_decompress`, `fg_cuda_decompress_batch`) accelerate `v7`, `v17`, and `v19` (returning `FG_UNSUPPORTED` on `v10`/`v49`); high-level CUDA host/stream APIs (`fg_cuda_decompress_host`, `fg_cuda_decompress_stream`) fall back to CPU automatically. |
| **FBW** | `FBW8` (`v56`, tile log 21, block log 30) | `v56` (CPU and CUDA Extreme) | Backward-decoded permanently by all newer CPU and rescue decoders; high-level CUDA host/stream APIs accelerate large (`>= 8 MiB`) inverse BWT members on CUDA with automatic CPU fallback. |
| **FGIC** | `FGIC` + version `u32` (`3`) | `v3` (whole-stream XXH3-128) | Accepted transparently by the CLI, rescue decoder, host/stream C APIs (`fg_decompress*`, `fg_cuda_decompress_host`, `fg_cuda_decompress_stream`), and Python APIs. Direct device-buffer APIs operate on bare `FULG` frames and return `FG_UNSUPPORTED` on `FGIC`. |
| **FGAR** | `FGAR` + version `u32` (`1`) | `v1` (compressed POSIX tar/PAX) | Backward-decoded and inspectable by all newer releases. |

### Guarantees

- **Permanent backward decoding from `0.1.0` onward:** Every release and its
  accompanying `fulgur-rescue` snapshot decode all active formats written by
  `0.1.0` and earlier public releases.
- **No silent wire breaks:** Any incompatible transform or layout change
  increments the format version field while preserving decoders for all prior
  released versions.
- **Hardware independence:** Archives written on CUDA (`sm_75` through
  `sm_120`) decode bit-for-bit on x86-64, ARM64, and Apple Silicon CPUs without
  a GPU, and vice versa.
- **3-file rescue longevity:** [rescue/fulgur_rescue.cpp](../rescue/fulgur_rescue.cpp),
  `rescue/decoder.h`, and `rescue/xxhash.h` compile with any standard C++20
  compiler (`g++`, `clang++`, `cl`) with zero external dependencies and decode
  every `FULG`, `FBW`, `FGIC`, and `FGAR` stream produced by that release and
  earlier public releases.
- **Strict validation:** Truncated streams, trailing bytes, invalid flags, and
  record or `FGIC` checksum mismatches fail with `FG_BAD_DATA`; unrecognized
  format versions fail with `FG_UNSUPPORTED`. Whole-stream `FGIC`
  checksumming (enabled by default in the CLI) detects dropped or reordered
  records, whereas bare unwrapped streams verify only per-record checksums.

---

## 2. C API and ABI stability

Fulgur's library contract is the C ABI in [include/fulgur.h](../include/fulgur.h)
and [include/fulgur_cuda.h](../include/fulgur_cuda.h).

### Versioning (`MAJOR.MINOR.PATCH`)

- **Patch releases (`0.1.x`, `1.y.z`):** Bug fixes, security fixes, and
  performance improvements only. Strictly source- and binary-compatible.
- **Minor releases (`0.x.0`, `1.x.0`):** Backward-compatible additions only —
  new functions, enum values, feature flags (`fg_build_features()`), or fields
  appended to `struct_size`-versioned structs.
- **Major releases (`1.0.0`, `2.0.0`):** Only major versions may remove
  deprecated symbols or bump shared-library `SONAME` (`libfulgur.so.0` →
  `libfulgur.so.1` for source builds with `-DBUILD_SHARED_LIBS=ON`; prebuilt
  Linux SDKs ship static `-fPIC` archives).

### ABI rules

- **Opaque handles:** `fg_encoder`, `fg_decoder`, `fg_cuda_encoder`, and
  `fg_cuda_decoder` are opaque pointers.
- **Contiguous `fg_preset` enum:** `FG_LZ = 1`, `FG_FAST = 2`, `FG_HIGH = 3`,
  `FG_EXTREME = 4`, with `#define FG_DEFAULT FG_HIGH`.
- **Consolidated entry points:** `fg_encoder_create(encoder, preset, backend, device)`
  selects backend and device explicitly; `fg_compress_stream`,
  `fg_decompress_stream`, and `fg_decoder_decompress_stream` accept `uint32_t flags`
  (`FG_STREAM_PIPELINED`, `FG_STREAM_CHECKED`).
- **Versioned structs:** `fg_frame_info`, `fg_error_info`, and
  `fg_cuda_batch_options` carry a leading `uint32_t struct_size` initialized to
  `sizeof(...)`.
- **Explicit symbol visibility:** Shared libraries export only the exact `fg_*`
  symbols listed in [cmake/fulgur.map](../cmake/fulgur.map). C++ types and
  exceptions never cross the C ABI boundary.

---

## 3. CLI, Python, and CUDA driver compatibility

- **CLI flags and exit codes:** Exit codes (`0` OK, `1` runtime/I/O/data error,
  `2` usage error, `130`/`143` signals) and core flags are stable. JSON/JSONL
  outputs may add keys in future releases; parsers should ignore unknown keys.
- **Python bindings (`fulgur`):** Follow PEP 440 versioning matching the core
  release, ship inline `.pyi` stubs (`py.typed`), and preserve backward-compatible
  defaults across `compress`, `decompress`, `Encoder`, `Decoder`, `open`, and
  CUDA classes.
- **CUDA architectures and drivers:** Official CUDA binaries embed native SASS
  for `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_100`, and `sm_120`, plus PTX
  (`compute_75`) for forward compatibility. Systems without a compatible NVIDIA
  GPU or driver fall back cleanly to CPU.
