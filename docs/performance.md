# Performance and limits

## Windows file-to-file results

The previous FBW v53 production encoder was measured on a Ryzen 9 5900XT and
GeForce RTX 4070 Ti SUPER. The 12-file frozen suite combined text, source,
numerical and model data, executables and media, plus generated diagnostic
inputs. Each file was encoded three times and independently reconstructed.
Timing started before process launch and included startup and both input and
output file I/O. Throughput is the total input size divided by the sum of
per-file median times, in decimal MB/s.

| Encoder | Complete output bytes | Encode MB/s | Decode MB/s |
| --- | ---: | ---: | ---: |
| Fulgur FBW v53 CUDA | 973,845,304 | 126.2 | 85.0 |
| 7-Zip 26.06, LZMA2 level 5, 32 threads | 1,043,528,589 | 31.1 | 528.4 |

Fulgur encoded more slowly on already-compressed, repetitive and small files
and on zero-filled input. The compressed executable was 8.95% larger.
7-Zip decoded substantially faster. These are measurements of the original validated FBW v53
implementation, before the beta packaging and software backend work.

On the same frozen validation scope, FULG v7 produced 1,244,763,231 bytes
at 586.7 MB/s. Zstandard 1.6.0 level 3 with automatic threading produced
1,270,398,932 bytes at 2,574.3 MB/s. Fulgur's Zstandard throughput target
remains open. Kernel times and device-only throughput are measured separately
from file-to-file timings.

## Reproduce the beta comparison

The [12-file manifest](../bench/public/corpus.json) covers text, source
code, database pages, structured data, a server log, weather observations,
executables, a mesh and an already compressed file. It pins the SHA-256
of every input. This small development suite is separate from the historical
file-to-file holdout above.

```text
python bench/public/run.py --data corpus --fetch --fetch-only
python bench/public/run.py --data corpus --fulgur fulgur --zstd zstd --backend cuda --runs 3
python bench/public/run.py --data corpus --fulgur fulgur --zstd zstd --backend auto --preset fast --runs 3
```

On Windows, `py -3` also works. Use executable paths if the programs are
outside PATH. Use `--backend cpu` for a software-only run. A changed upstream
download is rejected, so use the exact manifest bytes for comparisons.

Run on an idle machine. The script alternates codec order, starts each
measurement before process launch and times encoding from a named input
to a memory pipe. Decoding uses memory pipes for input and output. The
timings include startup and pipe transfers. All streams are counted in
full, and every decoded byte is checked before a run counts. Output
contains each trial and category. The aggregate divides total input bytes
by the sum of per-file median times.

The Linux runtime package replays used 37,516,550 verified input bytes on
cache-warm Btrfs with filesystem compression disabled. Each configuration
checked 72 reconstructions, including the Zstandard reference. The measured
Fast package chose software for all 12 inputs under its 32 MiB cutoff.
Both High configurations from the earlier package used CUDA and produced
the same output sizes on every input. The smallest input was 141,933 bytes,
above the 64 KiB automatic software cutoff for High.

| Configuration | Fulgur bytes | Zstandard bytes | Encode MB/s, Fulgur / Zstandard | Decode MB/s, Fulgur / Zstandard |
| --- | ---: | ---: | ---: | ---: |
| Fast, auto (32 MiB cutoff) | 23,291,194 | 19,730,208 | 345.84 / 307.89 | 620.59 / 639.73 |
| Fast, auto (earlier 1 MiB cutoff) | 25,601,260 | 19,730,208 | 23.26 / 291.24 | 620.80 / 628.07 |
| High, auto | 19,660,151 | 19,730,208 | 16.59 / 294.31 | 434.90 / 590.30 |
| High, CUDA | 19,660,151 | 19,730,208 | 17.30 / 300.33 | 443.13 / 625.79 |

With the 32 MiB cutoff, Fast encoded faster in aggregate and in six of nine
categories. It lost encode speed on already-compressed inputs, databases
and meshes, decoded more slowly in aggregate and used 18.05% more bytes,
with a size loss in every category. With the earlier cutoff, it used
29.76% more bytes and encoded faster only on structured data. High used
0.36% fewer bytes in aggregate, lost on size for already-compressed inputs
and executables, and encoded more slowly in all nine categories.
[32 MiB Fast auto trials](../bench/public/linux-beta-fast32-auto.json) ·
[Earlier Fast auto trials](../bench/public/linux-beta-fast-auto.json) ·
[High auto trials](../bench/public/linux-beta-high-auto.json) ·
[High CUDA trials](../bench/public/linux-beta-high-cuda.json)

### Earlier beta builds

On Arch Linux and Windows 11 with a Ryzen 9 5900XT and GeForce RTX 4070 Ti
SUPER, all 72 reconstructions per system matched the source bytes across
three runs of each codec.

| System | Encoder | Complete output bytes | Encode MB/s | Decode MB/s |
| --- | --- | ---: | ---: | ---: |
| Arch Linux | Fulgur beta, CUDA high | 19,537,749 | 16.77 | 438.86 |
| Arch Linux | Zstandard 1.6.0, level 3, automatic threading | 19,730,208 | 298.22 | 623.49 |
| Windows 11 | Fulgur beta, CUDA high | 19,537,749 | 20.31 | 183.50 |
| Windows 11 | Zstandard 1.6.0, level 3, automatic threading | 19,730,208 | 210.09 | 300.13 |

Fulgur used 0.98% fewer bytes in aggregate. Zstandard encoded faster in
all nine categories and produced a smaller archive for the Apache log,
where Fulgur used 3.16% more bytes. Raw trials include category totals,
versions and commands. The Linux run used cache-warm inputs on Btrfs with
filesystem compression disabled. [Linux trials](../bench/public/linux.json) ·
[Windows trials](../bench/public/windows.json)

## Run a comparable test

Use representative files and record their exact byte counts and SHA-256
digests. Use the same input, disk and filesystem-cache conditions for both
encoders. Repeat in alternating order on an otherwise idle machine. Time the
complete processes, check every exit code and compare restored bytes with
the input. Count all bytes in the resulting files.

```text
fulgur -q --backend cuda -l max-ratio -o input.fg input.bin
fulgur -q -d -o restored.bin input.fg
7z a -t7z -mx=5 -m0=LZMA2 -mmt=32 -mtm=off -mtc=off -mta=off -bb0 input.7z input.bin
zstd -q -3 --check -T0 -o input.zst input.bin
```

Use new outputs per run. Time and verify the corresponding decode commands
separately. Report results by category as well as in aggregate. Record when
archive features differ, for example when 7-Zip stores filenames and a raw
Fulgur stream does not. Directional differences in repeated runs are more
informative than the fastest single measurement.
