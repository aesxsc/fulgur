# Changelog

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

See the [release notes](release/notes/v0.1.0-beta.9.md) for package choices
and platform requirements.
