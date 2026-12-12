# General-purpose corpus, edition 1

The edition adds 5,556,189,791 bytes (5.56 GB) in 24 inputs. Development has
3,544,209,877 bytes in 15 categories. The independent holdout has
2,011,979,914 bytes in eight categories. Select codecs, settings and changes
on development. Run holdout only with fixed configurations when evaluating a
candidate for integration. Keep both edition manifests fixed. Create a new
edition for future source or selection changes.

| Category | Development | Holdout |
|---|---|---|
| Database | Census 2010 tract population and housing SQLite | |
| Disk image | Alpine Extended ISO | Ubuntu minimal QCOW2 |
| Executables | | Blender ELF and PowerShell PE files |
| Debug symbols | Debian LLVM 19 DWARF package contents | |
| Office | Digital Corpora Office binary documents | World Bank historical WDI XLSX |
| PDF | Digital Corpora documents | IRS SOI Publication 1304 |
| Web | Digital Corpora HTML and XML | |
| Small files | Digital Corpora mixed documents, images, text and markup | PowerShell runtime support files |
| Camera RAW | Canon EOS 5D Mark IV CR2 | |
| Game assets | Freedoom WAD | SuperTuxKart distribution tree |
| Geospatial | Geofabrik Luxembourg OpenStreetMap PBF | |
| Analytics | NYC Taxi yellow trip Parquet | |
| Font | Noto Serif CJK OpenType | |
| Genomic | Ensembl Plants TAIR10 reference assembly | |
| Packet capture | MAWI 15-minute Samplepoint-F traffic | |
| SDR | Dwingeloo pulsar observation | V16 NB-IoT RF beacon capture |
| 3D mesh | | Stanford dragon reconstruction |

## Corpus audit and selection

Before this edition, the compact and extended real-world development tiers
covered code, installation archives, scientific observations, media, a small
example database and weights. The independent real-world tiers added media,
text and distribution archives. The sustained tier adds a 21.6 GB NIST RF
recording for above-VRAM validation. The original development and validation
manifests also contain longstanding benchmark and synthetic controls. Those
files and all official criteria are preserved. GGUF and neural weights have
no vote in this edition. Keep them in their previously frozen tiers for
specialized and historical comparisons.

Squishy Corpus offers a broad set across file sizes. Squash Corpus emphasizes
established collections such as Canterbury and Silesia, which would repeat
families already used in Fulgur's historical sets. This edition independently
sources formats where the historical manifests have sparse coverage.
[Squishy Corpus](https://github.com/JackDanger/squishy-corpus) ·
[Squash benchmark](https://quixdb.github.io/squash-benchmark/)

Digital Corpora's Govdocs1 contributes actual office, PDF and web documents.
A fixed archive, mutually exclusive extension and size selections, and
deterministic TAR packaging make its collections reproducible. The MAWI
archive contributes a complete anonymized backbone trace. The Geofabrik
extract and the Freedoom release preserve their published payload formats.
[Digital Corpora Govdocs1](https://digitalcorpora.org/corpora/file-corpora/files/) ·
[MAWI Traffic Archive](https://mawi.wide.ad.jp/mawi/) ·
[Geofabrik](https://download.geofabrik.de/europe/luxembourg.html) ·
[Freedoom](https://github.com/freedoom/freedoom/releases/tag/v0.13.0)

Entire collections and closely related upstream releases are assigned by
source family. For example, all Govdocs1 selections are in development and
both PowerShell selections are in holdout. SDR recordings come from different
instruments and observations. The holdout adds independent applications,
physical inputs and releases. Acquisition rejects cross-split family, URL
and source digest overlap, and exact final hashes from all prior tiers. The
two operating system images may carry some common third-party dependencies.
Upstream terms vary, and the corpus tooling distributes only metadata.

## Acquire and verify

```sh
python3 bench/real_corpus.py real-general-v1-dev --data-root "$data_root"
python3 bench/real_corpus.py real-general-v1-holdout --data-root "$data_root"
```

The source records and frozen manifests identify the version, URL, upstream
terms, selection or unpacking recipe, raw source size and SHA-256, and output
size and SHA-256. Downloads and products stay outside Git. The raw objects
are cached in `$data_root/.real-sources` under their URL hashes and verified
before transformation. Acquisition checks existing products against the
frozen manifest and never overwrites that manifest. Keep raw cache objects
for offline reconstruction if an upstream endpoint expires.

The TAR collection recipe filters members by the inclusive size bounds,
extensions and optional root selection, sorts by original ZIP member name,
and writes just the basename and unchanged file bytes in USTAR with fixed
metadata. The Debian recipe expands only `data.tar.xz`. Other expansions
unwrap the specified compression or preserve an exact member.

## Measure

Reserve one machine-wide lease and retain the conditions sidecar. These
development commands use a single bounded RAM-backed archive and exact
comparison through pipes. Supply a separately built software CLI to validate
Fulgur's archives. Use consistent drive and cache settings when
making named-file measurements under the original protocol.

```sh
python3 bench/exclusive.py --conditions out/general-v1-dev.conditions.json -- \
  python3 bench/run.py out/general-v1-dev.json --suite fulgur --with-zstd3 \
  --fulgur "$fulgur_cuda" --fulgur-decoder "$fulgur_cpu" --fulgur-backend auto \
  --preset high --corpus real-general-v1-dev --data-root "$data_root" \
  --memory-output --memory-limit-mib 1536 --pipe-diagnostics
python3 bench/report.py out/general-v1-dev.json
```

Keep ordinary throughput measurements separate from Nsight profiling.
Use `bench/cuda_allocation_peak.py REPORT DIAGNOSTICS --fulgur PATH
--data-root PATH` and pass the resulting diagnostics to `bench/report.py
--device-memory DIAGNOSTICS`. Nsight measures live CUDA device allocations in
the profiled encoder, excluding driver contexts and other processes. A dash
marks absent measurements, including the separately built CPU decoder.

The report gives stored/input bytes, encode and decode MB/s, first-output
latency, and peak per-process host and measured device memory by category.
Byte-weighted totals use sums of sizes and per-file median times. The
equal-category summary averages each category's stored/input fraction and
takes the geometric mean of category rates. First-output latency includes
process launch and input handling as well as codec work, so read it as a
CLI speed-to-first-output metric. On Linux, pipe diagnostics use GNU Time's
per-child peak RSS and include the launcher in the timing. Supply `--gnu-time`
if GNU Time is outside PATH. Windows uses the child's peak working set.
The decoder includes bounded pipe
verification and archive feeding. Report these measurements with their
boundaries and retain named physical file-to-file runs for official claims.

Use `bench/run.py --workload NAME` for focused replays. Whole-file selections
use only frozen tags. For a new candidate, run focused checks on development
before the complete panel. Avoid repeating the full panel merely to obtain a
tagged slice. Use `bench/report.py REPORT --workload NAME` to report an
existing whole-file selection without running the codecs again.

| Workload | Fixed input policy |
|---|---|
| `small-block` | Two independent CLI encodes of real 4 KiB and 64 KiB blocks, at the quarter and three-quarter offsets respectively. Stratify results by source category and block size. |
| `small-file` | Up to 32 original files no larger than 16 KiB from each tagged collection, selected by evenly spaced ranks in size order with names as ties. Encode each separately. |
| `large-stream` | Original database, ISO, capture and distribution members tagged for large streaming. |
| `mixed-entropy` | Original disk images, archives and game assets with both compressible and precompressed regions. |
| `incompressible` | Real compressed RAW and PBF in development, PDF and XLSX in holdout. Report observed reduction rather than assuming none. |

Small-block CLI invokes a fresh process on each block and includes archive
framing. Warm in-process SDK measurements use a separate boundary.
