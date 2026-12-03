# Initial benchmark protocol

The development manifest is pinned before the first measurements. Use its original per-file input bytes and categories. Each category gets one vote for a broad win. The overall result is byte-weighted. Synthetic files have distinct categories so their timings and failures remain visible. The development set is for iteration and cannot establish broad validation success.

## File-to-file suite

Three fresh process runs per case, in rotated order with competitors run serially. Pre-read the inputs before the suite. Wall time includes process startup, warmed system file cache I/O, output writes through process close, and codec initialization. Writes are not explicitly flushed to disk. Use medians per file and keep all trials. Verify the entire restored file byte for byte after each timed decode. Include all container bytes. Speed is total uncompressed bytes divided by the sum of per-file median times. Report spread and repeat trials if the outcome is close or variable. A strict speed win requires the slowest complete repetition to beat the fastest competitor repetition for the scope being claimed.

- Zstandard 1.6.0 official x64 release. Use `-q -3 --check --single-thread`, `-q -3 --check -T1`, `-q -3 --check -T0`, and `-q -3 --check -T32`. T0 defaults to detected physical cores. T1 permits I/O overlap. Use default level/file-size window, automatic job size and overlap. Archive one frame per input with content size and checksum. Use `-q -d` to decode. Preserve full-CPU T0 and T32 results, compare against the faster aggregate at its actual compressed size, and report both.
- 7-Zip 26.06 official x64 standalone console release. Use `a -t7z -mx=5 -m0=LZMA2 -mmt=1|on|32 -mtm=off -mtc=off -mta=off -bb0 -y`. Single input per archive, default solid mode, stored input name, LZMA2 dictionary and independent block settings automatic. Record actual method/dictionary from `l -slt`. Default archive checksums are included. Use `x -so -bb0` to decode. Compare both automatic and explicit full-CPU variants, using the faster aggregate at its actual output size. Disabling file timestamps reduces metadata drift.
- Fulgur uses versioned records with their integrity checks and complete framing. Invoke `-q -l fast|balanced -o output input` and `-q -d -o restored output`. Its experimental framing stores bytes and no file metadata. Comparison with 7-Zip therefore includes the difference in single-file container semantics. Size parity threshold is 0.5%, reported separately from strict victory.

Record executable SHA-256, clock, driver, Windows and toolchain versions, power scheme, and ambient workloads. Working set, exact allocation sizes, temperatures and clocks are logged when available. The file suite is process-cold and cache-warm. It does not measure cold storage or separate CUDA startup.

## Warm and device measurement

Measure first call, then steady-state on reusable contexts. Measure host-to-host from input buffer through fully formed output. Include all required copies, checksums, and synchronization. For device-only compression include all encode stages and device output construction. Use CUDA events for kernel-only breakdowns. Report boundary and record ratio with every measurement. Keep nvCOMP results separate until identical host/device semantics and framing costs have been accounted for.

For official validation, freeze a separate manifest and category vote definitions before running any comparisons. Every file must reconstruct exactly. Keep non-winning categories and individual files in reports. Use the same fixed preset across the full manifest.
