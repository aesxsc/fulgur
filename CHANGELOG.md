# Changelog

## 0.1.0-beta.1 (unreleased)

- Improve first-use documentation for installation, streaming, archives, backend selection and CMake SDK integration.
- Make CLI help show common file, archive and extraction workflows.
- Verify ordinary compressed files and streams with `fulgur --test`, alongside directory archives.
- Ship a Linux manual page for command usage and exit status.
- Report destination errors with the affected path and preserve existing files when decoding fails.
- Protect the source file when it is redirected to standard input, even with `--force`.
- Report the affected path when a stream read, stream write or archive extraction fails. Interrupted restores report cancellation.
- Allow interrupting archive listings blocked on a pipe and report listing write failures separately from invalid archives.
- Restore streams from named pipes with a single writer.
- Support staged, no-overwrite output on Linux FAT volumes.
- Retry temporary-file name collisions during staged writes.
- Clean up temporary outputs when a command fails with an unexpected exception, and report allocation failures without aborting.
- Include command-line, build and format guides in the runtime package.
- Provide separate Linux SDK packages with the static library, headers and CMake integration.
- Reject invalid streaming callbacks that report more bytes than the supplied destination capacity.
- Reduce memory use when compressing empty and small streams on the CPU.
- Reduce memory use when restoring stored members from Max Ratio streams.
- Validate empty streams without allocating decode buffers.
- Speed up Fast software compression while producing identical archives.
- Provide software compression, an optional CUDA compression backend and portable CPU decoding.
- Support file streams and atomic directory archives on Linux and Windows.
- Include CMake packages, Linux archives and Windows CPU and CUDA packages.
