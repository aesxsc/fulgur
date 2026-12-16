# Changelog

## Unreleased

- CUDA Balanced and High now write FULG v17, with parallel entropy coding
  for periodic data and a reversible transform for x86 branch addresses.
  Upgrade readers before using these presets. Both CPU and CUDA builds
  read beta.3 files, but beta.3 cannot read v17. Use CUDA Fast for v7
  output when sharing files with beta.3 users.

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
