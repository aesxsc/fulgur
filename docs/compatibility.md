# Archive Compatibility & API/ABI Stability Policy

Fulgur treats stored data as permanent. An archive written by any release of Fulgur must remain readable by newer releases and by the standalone rescue decoder, without relying on a specific GPU architecture, CUDA driver, or third-party runtime.

---

## 1. Archive format compatibility

Fulgur defines four public framing families (see [docs/format.md](format.md) for byte-level layouts):

| Format | Magic | Scope | Compatibility guarantee |
| --- | --- | --- | --- |
| **FULG** | `FULG` + version `u32` | LZ (`v7`), Fast/High (`v10`, `v12`, `v16`–`v19`, `v64`) | Backward-decoded by all newer CPU and rescue decoders; direct CUDA device APIs (`fg_cuda_decompress`, `fg_cuda_decompress_batch`) accelerate `v7`, `v16`–`v19`, and `v64` (returning `FG_UNSUPPORTED` on `v10`/`v12`); high-level CUDA host/stream APIs (`fg_cuda_decompress_host`, `fg_cuda_decompress_stream`) fall back to CPU automatically. |
| **FBW** | `FBW` + version + log2 tile/block | Archival BWT (`v51`–`v56`, Extreme) | Backward-decoded by all newer CPU and rescue decoders; high-level CUDA host/stream APIs (`fg_cuda_decompress_host`, `fg_cuda_decompress_stream`) accelerate large (`>= 8 MiB`) inverse BWT members on CUDA with automatic CPU fallback. |
| **FGIC** | `FGIC` envelope | Optional whole-stream XXH3-128 integrity wrapper | Accepted transparently by the CLI, rescue decoder, host/stream C APIs (`fg_decompress*`, `fg_cuda_decompress_host`, `fg_cuda_decompress_stream`), and Python high-level APIs. Direct device-buffer APIs (`fg_cuda_decompress`, `fg_cuda_decompress_batch`) operate on raw `FULG` streams and return `FG_UNSUPPORTED` on `FGIC`. |
| **FGAR** | `FGAR` | Multi-file archive envelope (`fulgur -a`) | Backward-decoded and inspectable by all newer releases. |

### Guarantees
- **Backward decoding across `0.x` and `1.x`:** Newer `fulgur` binaries and `libfulgur` libraries decode every format version shipped in `0.1.0` and earlier releases (within the interface scopes above).
- **No silent wire breaks:** Introducing a new compression transform or codec version increments the format version field and preserves decoders for all prior released versions. Existing presets remain readable by older decoders whenever changes stay within an existing wire format (for example, encoder search improvements or existing filter flags).
- **Hardware independence:** Archives encoded on CUDA (`sm_75` through Blackwell `sm_100`/`sm_120`) are bit-for-bit decodable on portable x86-64, ARM64, and Apple Silicon CPUs without a GPU, and vice versa.
- **3-file rescue longevity:** [rescue/fulgur_rescue.cpp](../rescue/fulgur_rescue.cpp) + `rescue/decoder.h` + `rescue/xxhash.h` compiles with any standard C++20 compiler (`g++`, `clang++`, `cl`) with zero external dependencies and decodes every `FULG`, `FBW`, and `FGIC` stream ever produced by Fulgur.
- **Strict verification on corruption:** Truncated streams, bit flips, trailing garbage, invalid flags, and checksum mismatches fail deterministically with `FG_BAD_DATA` (never silent partial success).

---

## 2. C API and ABI stability

Fulgur's primary library contract is the C ABI declared in [include/fulgur.h](../include/fulgur.h) and (when built with CUDA Device SDK) [include/fulgur_cuda.h](../include/fulgur_cuda.h).

### Versioning (`MAJOR.MINOR.PATCH`)
- **Patch releases (`0.1.x`, `1.y.z`):** Bug fixes, security fixes, and performance improvements only. Strictly source- and binary-compatible; no exported symbols removed, no struct layouts altered.
- **Minor releases (`0.x.0`, `1.x.0`):** Backward-compatible additions only — new functions, new enum values, new feature flags (`fg_build_features()`), or new fields appended to `struct_size`-versioned structs. Existing compiled binaries continue to link and run against newer `libfulgur.so.0` / `libfulgur.so.1` without recompilation.
- **Major releases (`1.0.0`, `2.0.0`):** Only major versions may remove deprecated symbols or increment the shared-library `SONAME` (`libfulgur.so.0` -> `libfulgur.so.1`).
- **Pre-1.0 (`0.1.x`):** The core `0.1.0` C API (`fg_encoder_*`, `fg_decoder_*`, `fg_compress*`, `fg_decompress*`, `fg_inspect*`, `fg_last_error`, `fg_get_last_error`, `fg_set_*_limit`, `fg_cuda_*`) is treated as stable; any future breaking change before `1.0.0` would bump the minor `SONAME` and be announced in `CHANGELOG.md`.

### ABI extension rules
- **Opaque handles:** `fg_encoder`, `fg_decoder`, `fg_cuda_encoder`, and `fg_cuda_decoder` are opaque pointers; callers never depend on internal struct sizes.
- **Versioned structs:** Public input/output structs (`fg_frame_info`, `fg_error_info`, `fg_cuda_batch_options`) carry a leading `uint32_t struct_size` field initialized by the caller to `sizeof(...)`. Future minor releases may only append fields at the end, and functions validate `struct_size` before reading or writing.
- **Symbol visibility:** Shared libraries export only `fg_*` symbols listed in [cmake/fulgur.map](../cmake/fulgur.map). C++ internal namespaces, STL types, and exceptions never cross the C ABI boundary.
- **Reserved enum slots:** Enum value `4` (former pre-release `FG_MAX_RATIO`) is permanently reserved; `FG_LZ = 1`, `FG_FAST = 2`, `FG_HIGH = 3`, `FG_DEFAULT = FG_HIGH`, and `FG_EXTREME = 5` form the public `0.1.0` preset ABI. Historical FBW v53 and FULG v7/v10/v12/v16–v19/v64 archives decode permanently.

---

## 3. CLI, Python, and CUDA driver compatibility

- **CLI flags and exit codes:** Exit codes (`0` OK, `1` runtime/I/O/data error, `2` usage/argument error, `130`/`141` signals) and standard flags (`-c`, `-d`, `-t`, `-f`, `-k`, `--rm`, `-l`, `-T`, `--memlimit`, `--vram-limit`, `--sync`, `--json`, `--jsonl`) are stable. Machine-readable `--json` / `--jsonl` outputs may add fields over time; parsers should ignore unknown keys.
- **Python bindings (`fulgur`):** Follow PEP 440 versioning matching the core release, ship inline type stubs (`__init__.pyi`), and preserve backward-compatible defaults on `compress`, `decompress`, `Encoder`, `Decoder`, `open`, and CUDA classes.
- **CUDA architectures and drivers:** Official CUDA binaries embed native SASS for `sm_75`, `sm_80`, `sm_89`, `sm_90`, `sm_100`, and `sm_120`, plus forward-compatible PTX (`compute_75`) for additional NVIDIA architectures via JIT compilation. Minimum required driver version matches the CUDA toolkit shipped in the release (documented in [docs/install.md](install.md)). Systems without a compatible NVIDIA GPU or driver automatically fall back to the portable CPU backend.
