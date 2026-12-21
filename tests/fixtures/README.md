# Frozen decoder examples

Keep these bytes unchanged across releases. Add new vectors for extensions.
The manifest pins the original and compressed SHA-256, decoded byte count,
inner magic/version, FGIC and FGAR status and generation flags. All frames
support streaming. The test creates negative cases in memory. Run
`python3 tests/rescue_compat.py PATH_TO_FULGUR c++` from the source root.

## Generation notes

The CLI samples used the manifest's encoder release with explicit CPU or
CUDA backend, including CUDA BWT support. Supply the flags as recorded with
binary stdin/stdout. Inputs are synthetic. In Python notation they are

- `empty`, `one`, `tiny` use `b""`, `b"x"`, `b"Hello, world!"` respectively.
- `unchecked` uses `b"unchecked\n" * 999`. The multi-batch `streaming` input
  uses `b"abcdefghijklmnop" * 540000`.
- Preset comparisons concatenate
  `f"line {i:04d} item {i%29} count {i%11}\n".encode()` for `i in range(2500)`.
- For `cpu-high-sppe`, enumerate `hashlib.shake_256(b"columns").digest(262144)`
  as `i,v`. Emit `v if i%8 == 7 else (i%8)*32 + (v&3)` per byte.
  For `cuda-wppe` use the first 65536 source bytes and emit
  `((i//6)*3, (i//6)*7+(v&3), v, 66, (v>>5)+4, (v>>5)+5)[i%6] % 256`.
- `tar-archive` uses two regular files named one and two, each containing
  its ASCII name and LF, mode 0644 and Unix mtime 946684800. The raw hash
  covers the entire tar including padding. Tar writers may vary.
- `cuda-high-v19` uses 65,536 bytes structured in 48-byte records (36-byte
  repeating header `(k*13+7)&255` followed by 12 slowly incrementing counter
  bytes `(rec*(k+1)+k*29)&255`) encoded with CUDA `high` (`FULG v19`).
- `cuda-extreme-v55` and `cuda-extreme-v56` use the preset-comparison lines
  input encoded with CUDA `extreme` (`FBW v55` and `FBW v56`).

Hand-built examples have generation notes in the flags field. The v12 and
v64 two-record shared groups follow `append_v12_shared_group` in
`tests/roundtrip.cpp` with model masks 0x71 and 0x74. Both produce 128
lowercase a bytes. The v16 vector uses the unwrapped CUDA Balanced payload
with version 16. FBW 51 repeats the raw prefix `ab` 50 times. The shared
SPPE example uses columns 1,2,1,0 with constant residuals 1 and 2, bypass
residual 3 and a zero prefix, yielding 64 rows of (i,2i,i,3i).
