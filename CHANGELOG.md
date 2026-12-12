# Changelog

## 0.1.0-beta.1 (unreleased)

### Install and integrate

- Provide CPU and CUDA runtime packages for Linux x86-64 and Windows x64.
- Provide a separate Linux SDK package with the static library, C headers and CMake configuration.
- Limit Linux shared-library exports to the supported C interface and the optional CUDA device API.
- Include the command-line, build and format guides in runtime packages, and `man fulgur` on Linux.
- Document per-user Linux installation, download verification on Linux and Windows, and a complete CMake quick start.

### Compress and restore

- Compress files, directories and streams with software or CUDA. Restore archives from either encoder on the CPU.
- Verify files, streams and directory archives with `fulgur --test`.
- Add optional whole-stream checksums with `--stream-checksum` and `fg_compress_stream_checked`. Decoders verify checked streams automatically and continue to read earlier archives.
- Add common workflows to CLI help. Explain how to decompress or verify a regular compressed file if it is passed to a directory archive command.
- Explain how to use the CPU backend or switch builds when a CUDA option is passed to the CPU-only CLI.
- Restore from a named pipe with a single writer. Report closed output pipes and allow interruption when a pipe is full.
- Preserve read-only regular files during directory extraction on POSIX filesystems and identify symbolic links and special files by member name when archive creation fails.
- Restore directory timestamps even when a tar archive lists the directory after its contents.
- Abort compression if Fulgur detects a named source file changing during the read. Preserve any existing named output.

### Reliability and resource use

- Report the affected path when file and directory operations fail. Preserve existing destinations when decoding or extraction fails and protect other inputs in a forced batch and input files redirected to standard input.
- Publish verified output without overwrite on Linux FAT volumes. Retry temporary-file name collisions and clean up staged output on failure.
- Abort directory extraction if closing a restored file reports an I/O error. The diagnostic names the affected member.
- Report allocation failures and reject a streaming read callback that reports more bytes than its capacity.
- Reduce memory use for empty and small software compression jobs, empty archive verification and restoration of stored Max Ratio members.
- Speed up Fast software compression while producing identical archives.
