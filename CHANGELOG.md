# Changelog

## 0.1.0-beta.4

- Added zero-dependency CPython bindings under `bindings/python/` (Python 3.9+,
  built via `scikit-build-core` and CMake) supporting zero-copy host buffers
  (`memoryview`, `bytearray`, NumPy), GIL release, reusable encoders, and
  zero-copy CUDA device arrays via `__cuda_array_interface__` (CuPy/PyTorch).
- Added Bash, Zsh, and Fish shell completions (`completions/`), installed by
  default with Linux runtime packages and verified against `--help`.
- Added relocatable `fulgur-cuda.pc` pkg-config metadata for Linux CUDA SDKs.
- CLI compression now defaults to `high`. Use `-l fast` for the previous default.
  With at least 16 available threads, `auto` now tries CUDA for regular-file
  jobs above 256 MiB at `high` or `balanced` and above 1,024 MiB at `fast`.
  Cutoffs on smaller hosts are unchanged.
- CLI compression now adds a whole-stream XXH3-128 checksum by default.
  Use `--no-stream-checksum` for compatibility with older readers.
- `--info` checks framing and whole-stream checksums with bounded memory
  for files, redirected input and pipes. It also reports the inner format
  and version of FGAR archives.
- Verbose decompression now reports restored bytes and throughput. JSON
  reports include `stored_pct` for compressed size as a percentage of decoded size.
- Use `-V` for version, `--output` for the destination, and attached values
  such as `-oFILE` and `-qclhigh`. Both file commands and `bench` accept
  `--name=value` and suggest named presets for numeric compression flags.
- In CUDA builds, `-v` explains why automatic compression selected CPU or CUDA.
- `fulgur -dc` restores multiple files to stdout in argument order. Short
  flags can be grouped in file and stream commands.
- `--output-dir-flat DIR` writes individual batch outputs into an existing
  directory.
- Standard-input compression and decompression also default to stdout when
  invoked with a single `-` input.
- The Linux CPU SDK links from C with ordinary pkg-config flags, including
  when the installed library is static.
- The C SDK can compress a host buffer directly into a checksummed archive
  with `fg_compress_checked` and `fg_compress_checked_bound`.
- `--rm` syncs each replacement before removing the source. If syncing
  fails, the CLI keeps the source and reports the error.
- The C SDK reports the loaded library's release version and compiled CUDA
  capabilities without creating a context or loading a driver.
- The CLI reads redirected standard input without a file argument. In CUDA
  builds, redirected regular files follow the same encoding backend cutoffs
  as named files.
- Recursive CLI operations report directory traversal errors before
  processing any files in the batch.
- CLI summaries emit valid UTF-8 JSON for Linux filenames containing
  arbitrary bytes.
- CMake can discover the installed shared SDK from a project with no enabled
  compiler languages.
- CUDA host encoding preserves the application's current CUDA context,
  including during synchronous stream callbacks.
- CUDA Balanced writes FULG v17 (parallel periodic entropy and reversible
  x86 branch addresses); CUDA High now writes FULG v18 with match length 3
  admission, a 3-byte dense cover, literal-count and match-length
  conditional sequence models, and an align4 model for long-distance low
  bits. Upgrade readers before using these presets. Both CPU and CUDA builds
  read beta.3 files, but beta.3 cannot read v17 or v18. Use CUDA Fast for v7
  output when sharing files with beta.3 users.
- CUDA Fast avoids downloading verbatim blocks when compressing large host
  buffers. It writes the same v7 archive bytes.
- CUDA High uses one local match dictionary instead of two, saving 8 KiB of
  GPU shared memory per block and improving warm host encoding across the
  development suite. The v18 archive layout is unchanged.
- CUDA restoration of v16–v18 checked streams reuses the decoder's pinned
  input buffers, removing a host copy and reducing peak process memory.
- `fulgur bench` measures host-buffer and checked-stream restoration through
  the CUDA SDK alongside portable CPU and resident GPU decoding. It reports
  GPU participation and verifies each restore independently.

## 0.1.0-beta.3

- CUDA builds now include GPU restoration by default. Use
  `fulgur -d -v --backend cuda file.fg` to request it and see which backend ran.
- CUDA encoders can write v16. Use a beta.3 or newer reader for these files,
  including on machines without a GPU.
- Inspect files with `--info`, request JSON summaries with `--json`, and
  process a directory as individual files with `--recursive`.
- The C SDK adds `fg_inspect` and CUDA device-to-device decompression.
  CMake consumers can request the `CUDA` and `CUDADevice` components.

## 0.1.0-beta.2

First Linux beta. This release provides a CPU-only runtime, a CUDA
runtime and a C SDK for each. Archives produced by either runtime
restore on the CPU.

Run `fulgur bench` for verified buffer, checked stream and GPU device measurements.
Use `--json` to retain individual samples.

### Packages and C interface

- Provide CPU and CUDA runtime packages for Linux x86-64. Windows x64
  packages have a separate release schedule.
- Provide versioned SDK packages with C headers and CMake configuration. The Linux SDK includes a static library. The Windows CPU SDK includes a DLL and MSVC import library.
- Include the CUDA device-buffer header in the Linux CUDA SDK and document its required toolkit linkage.
- Limit Linux shared-library exports to the supported C interface and the optional CUDA device API.
- Include the installation, command-line, build and format guides in runtime packages, and `man fulgur` on Linux.
- Include a per-user Linux installer with upgrade and removal commands, plus a complete CMake SDK quick start.

### File, stream and archive behavior

- Compress files, directories and streams with software or CUDA. Restore archives from either encoder on the CPU.
- High defaults to v10 on CPU and v12 on CUDA. The software decoder reads both. Fast and Balanced keep their existing format.
- Verify files, streams and directory archives with `fulgur --test`.
- Add optional whole-stream checksums with `--stream-checksum` and `fg_compress_stream_checked`. Decoders verify checked streams automatically and continue to read earlier archives.
- Add common workflows to CLI help, including stdin, dash-prefixed paths and extraction. Reject repeated stdin operands before reading input. Explain how to decompress or verify a regular compressed file if it is passed to a directory archive command.
- Explain how to use the CPU backend or switch builds when a CUDA option is passed to the CPU-only CLI.
- Restore from a named pipe with a single writer. Report closed output pipes and allow interruption when a pipe is full.
- Preserve read-only regular files during directory extraction on POSIX filesystems and identify symbolic links and special files by member name when archive creation fails.
- Reject archive destinations inside the source tree before staging, including symbolic links selected with `--force`.
- Restore directory timestamps even when a tar archive lists the directory after its contents.
- Abort compression if Fulgur detects a named source file changing during the read. Preserve any existing named output.

### Reliability and performance

- Report the affected path when file and directory operations fail. Preserve existing destinations when decoding or extraction fails.
- Recheck the destination before a forced overwrite to protect files opened for input and files named in the same batch.
- Create named output files with owner-only permissions on POSIX filesystems that support permission bits, including during staging and forced replacement.
- Publish verified output without overwrite on Linux FAT volumes. Retry temporary-file name collisions and clean up staged output on failure.
- Abort directory extraction if closing a restored file reports an I/O error. The diagnostic names the affected member.
- Honor Ctrl+C and SIGTERM when a POSIX output pipe is full during compression or restoration.
- Report allocation failures and reject a streaming read callback that reports more bytes than its capacity.
- Reduce memory use for empty and small software compression jobs, empty archive verification and restoration of stored Max Ratio members.
- Reuse pinned staging slots with two CUDA workspaces for sustained High compression. Keep the ordinary streaming API's read-ahead behavior.
- Accelerate full restart groups in the portable FBW decoder while preserving archive validation.
- Speed up Fast software compression while producing identical archives.
  The software decoder also handles independent High buffer ranges in parallel
  and decodes contextual symbols with fewer lookups.
- Keep named High jobs up to 4 MiB on the CPU in automatic mode. Larger jobs
  can benefit from CUDA compression and its faster entropy encoder.
