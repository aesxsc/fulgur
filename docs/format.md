# The `.fg` format

Permanent wire specification beginning with Fulgur `0.1.0`. See
[`docs/compatibility.md`](compatibility.md) for the long-term decoding
commitment.

## Independent recovery

Save the [rescue directory](../rescue/) alongside your archives. With only
those three files and a C++20 compiler:

```sh
c++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue
./fulgur-rescue --info input.fg
./fulgur-rescue --test input.fg
./fulgur-rescue input.fg recovered
```

Check the exit status before trusting recovered bytes. For `FGAR` directory
archives, inspect the recovered tar stream before unpacking.
[Frozen fixtures and SHA-256 digests](../tests/fixtures/) test every active
representation independently of any encoder.

## Active format matrix

| ID | Magic | Producer or role | Coding | Portable reader |
| --- | --- | --- | --- | --- |
| `7` | `FULG` | CPU LZ/Fast, CUDA LZ | LZ with control slots and recent distances | Yes |
| `10` | `FULG` | CPU High | Context groups, SPPE, v7 records | Yes |
| `17` | `FULG` | CUDA Fast | Warp-parallel super-blocks, interleaved direct rANS, WPPE, BCJ | Yes |
| `19` | `FULG` | CUDA High | Extends v17 with ml3, conditional sequence entropy, and `SUB-rep0` | Yes |
| `49` | `FULG` | Nested inside `FBW v56` | Adaptive range-coded LZ with 64 MiB history | Yes |
| `56` | `FBW8` | CPU/CUDA Extreme | BWT, reversible prefilters, member dictionaries, Joint coding | Yes |
| `3` | `FGIC` | Optional integrity envelope | Whole-stream XXH3-128 checksum | Yes |
| `1` | `FGAR` | Directory archive | Compressed POSIX tar/PAX | Strip 8 bytes before library decode |

All offsets are zero-based in bytes. Fields are packed without implicit
alignment. `u8`/`u16`/`u32`/`u64` denote unsigned little-endian integers unless
explicitly stated as big-endian. Magic strings are ASCII without NUL. Validate
all lengths against remaining input **before** advancing or allocating, and
reject unrecognized versions or flag bits. A decoder consumes exactly one frame
through EOF; concatenated frames are invalid.

| Layer | Offset 0 | Offset 4 | Body | End |
| --- | --- | --- | --- | --- |
| Optional outer | `FGAR` | `u32 1` | At 8: checked or bare stream | No extra bytes |
| Optional checked | `FGIC` | `u32 3` | At 8: bare stream | 16-byte XXH3-128 digest |
| Bare LZ | `FULG` | `u32 version` | At 8: records | 12 zero bytes |
| Bare block sort | `FBW8` | `u8 0x15`, `u8 0x1e` | At 6: members | 4 zero bytes |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/archive-flow-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="../assets/archive-flow-light.svg">
  <img alt="FGAR followed by FGIC, a FULG or FBW stream with its terminator, and the FGIC checksum" src="../assets/archive-flow-light.svg" width="100%">
</picture>

EOF immediately follows the outermost terminator (or the 16-byte `FGIC`
digest). Neither the `FGAR` prefix nor the digest itself is hashed.

## Directory archive envelope (`FGAR v1`)

`FGAR` version 1 begins with `46 47 41 52 01 00 00 00`, followed by one `FULG`
or `FBW` stream (optionally wrapped in `FGIC`). The decoded payload is a
standard POSIX tar/PAX stream. The library decoder starts at byte 8.

The CLI writes portable relative UTF-8 paths (forbidding control characters,
`\ : * ? " < > |`, trailing spaces/dots, and reserved Windows device names),
storing regular files and directories by default, optional safe relative
intra-archive symlinks (`--symlinks`), or dereferenced targets (`-L`).
Extraction stages into a new sibling directory, rejects absolute/traversing
paths, unsafe symlinks, hard links, special files, and sparse members, and
publishes only after both streams verify.

## Checked stream envelope (`FGIC v3`)

`FGIC` version 3 begins with `46 47 49 43 03 00 00 00`, followed by one bare
`FULG` or `FBW` stream (including its terminator), and ends with a 16-byte
canonical XXH3-128 digest (default seed and secret) over the 8-byte `FGIC`
header and all inner stream bytes. Store the high 64 bits followed by the low
64 bits, both **big-endian**. EOF must follow immediately. Nested `FGIC`
envelopes are invalid.

The CLI writes `FGIC` by default (`--stream-checksum`; `--no-stream-checksum`
omits it). In the C API, use `fg_compress_checked()` or pass
`FG_STREAM_CHECKED` to `fg_compress_stream()`. The CLI, rescue decoder, and
host-buffer and streaming decoders recognize and verify `FGIC` automatically;
direct CUDA device-buffer decoders (`fg_cuda_decompress`,
`fg_cuda_decompress_batch`) operate on bare `FULG` frames and return
`FG_UNSUPPORTED` on `FGIC`. `fg_inspect()`, `fg_inspect_stream()`, and
`fulgur --info` validate framing and any `FGIC` digest through EOF without
decoding payloads.

## `FULG` stream framing

| Record offset | Width | Meaning |
| --- | --- | --- |
| 0 | `u32` | Reconstructed byte count `R` |
| 4 | `u32` | Stored payload length `P` combined with version-specific flag bits |
| 8 | `u32` | Adler-32 over the `R` reconstructed bytes |
| 12 | `P` bytes | Payload, followed immediately by the next record header |

Mask off only the flags defined for the active stream version to obtain `P`;
unknown high bits remain in `P` and fail bounds validation. A terminator has
all three `u32` words equal to zero (bare empty `FULG` is 20 bytes). Otherwise
`R > 0` and `P > 0`. Adler-32 starts with `A = 1, B = 0`; for each byte `x`,
`A = (A + x) mod 65521`, `B = (B + A) mod 65521`, stored as `(B << 16) | A`.

| Bit | Meaning | Active versions |
| --- | --- | --- |
| 31 | Byte rANS | `7, 10, 17, 19` |
| 30 | Linked history | `7, 10, 17, 19, 49` |
| 29 | Repeat distances (3-slot LRU) | `7, 10, 17, 19, 49` |
| 28 | Split entropy (requires bit 31 and bit 27) | `7, 10, 17, 19` |
| 27 | Control slots (requires bits 31 and 28) | `7, 10, 17, 19` |
| 26 | Adaptive short repeats (requires bit 25) | `49` |
| 25 | Adaptive range coding (requires bit 29, excludes bit 31) | `49` |
| 24 | Adaptive exact prediction (requires bit 26) | `49` |
| 23 | Interleaved direct rANS / WPPE | `17, 19` |
| 22 | Structured periodic entropy (`SPPE`) | `10, 17, 19` |
| 21 | Context group (`v10`) or super-block (`v17, v19`) | `10, 17, 19` |
| 20 | Install super-block tables (requires bit 21) | `17, 19` |

`SPPE` (bit 22) and direct rANS/WPPE (bit 23) are independent records carrying
no other flags with `P < R <= 262144`. Context groups (v10 bit 21) carry only
bit 21. Super-blocks (v17/v19 bit 21) allow only bits 20 and 30 alongside bit
21. History resets on every unlinked record except v10 context groups (which
implicitly continue history). A linked record requires prior history in the
current group.

### Base LZ and linked history rules

Unless a version-specific exception applies, `1 <= R <= 16384`, `P <= R`
(strict `P < R` for entropy or adaptive coding), and a linked group holds at
most **8 MiB** (`8,388,608` bytes; 64 MiB for `v49`).

- **Verbatim record (`P == R`, no entropy/adaptive bits):** Payload is `R` raw
  bytes. In `v10`, an unlinked verbatim record may be up to 256 KiB; in `v17`
  and `v19`, any verbatim record (linked or unlinked) may be up to 256 KiB.
- **Uncompressed LZ (`P < R`, no entropy/adaptive bits):** Sequence of commands
  using canonical unsigned base-128 integers (LSB 7 bits first, up to 4 bytes,
  rejecting overlong encodings). Each command reads a literal count, copies
  that many literal bytes, and (if output is not yet `R`) reads `match_len - 4`
  and a distance code. Backward copies advance byte-by-byte (allowing overlap)
  within the current group history plus already decoded bytes of the record.
- **Recent distances (bit 29):** Maintain a 3-entry recent-distance LRU list,
  reset to empty at each record. Codes `0, 1, 2` select the 1st, 2nd, or 3rd
  most recent distance (referencing an empty slot is invalid); codes `>= 3`
  represent explicit distance `code - 2`. Each match moves its distance to the
  front, keeping up to three distinct entries.

### Byte rANS primitive (10-bit and 12-bit)

A 10-bit byte rANS stream begins with a `u32` state in `[2^23, 2^31)`. The low
10 bits (`state & 1023`) select a symbol `s` in the cumulative frequency table
(total 1,024); update `state = freq[s] * (state >> 10) + slot - cum[s]`, then
renormalize by shifting left 8 and appending the next input byte while
`state < 2^23`. Streams must consume every byte and end at `state == 2^23`.
12-bit rANS uses 12 index bits and total 4,096.

## Version 7 (`FULG v7`)

Supports base verbatim/LZ records, 16-lane byte rANS records (bit 31 without
bit 28), and control-slot split entropy records (bits 31, 28, and 27 all set;
bit 28 without bit 27 is rejected).

- **Byte rANS without split (bit 31 only):** `u16` intermediate count `n`
  (`P < n <= R`), 256 varint frequencies summing to 1,024, sixteen `u16` stream
  sizes, and sixteen 10-bit rANS streams partitioning `n` bytes as
  `[floor(i*n/16), floor((i+1)*n/16))`. Decoded intermediate bytes follow the
  base LZ or verbatim rules.
- **Control-slot split entropy (bits 31, 28, 27):** `u16 total_symbols` (`< R`),
  `u16 literal_count`, and `u32 side_bits` (`<= 7 * R`). Control symbol count
  must be at least 3 and congruent to `0` or `1 (mod 3)`. Four sparse
  frequency tables follow (literals: 32-byte bitmap; literal-count, match-length
  minus 4, and distance-code slots: 8-byte bitmaps for symbols `0..63`, each
  totaling 1,024 unless empty), followed by sixteen `u16` stream lengths and
  sixteen 10-bit rANS streams. Symbol positions `0..literal_count-1` use model
  0; control position `p` uses model `1 + (total_symbols - 1 - p) % 3` and is
  consumed in reverse symbol order.
- **Control slot arithmetic:** Slots `0..15` denote themselves. Slot `s >= 16`
  sets `m = 4 + (s - 16) / 2` and value `((2 + (s % 2)) << (m - 1)) + extra`,
  reading `m - 1` side-stream bits low-bit-first in field order from the byte
  region after the rANS streams. Unused trailing side bits must be zero and all
  declared bits must be consumed.

## Version 10 (`FULG v10`, CPU High)

Version 10 accepts `v7` records, large independent verbatim records (up to
256 KiB), `SPPE` records (bit 22), and **contextual entropy groups** (bit 21,
all other flags clear):

- Covers `1..8` members of `1..16384` bytes each (`P <= 131168`, `R` is the sum
  of member lengths, Adler-32 covers concatenated output). Implicitly continues
  the current 8 MiB group history.
- Payload begins with varint `member_count`, `member_count` `u16` raw lengths,
  three control tables (8-byte bitmaps, total 1,024 when non-empty), and 16
  pairs of high/low nibble literal tables (2-byte bitmaps, total 256 when
  non-empty).
- Each member stores varint `side_bits` (`<= 7 * member_len`), four
  varint-length-prefixed 10-bit rANS lanes (lanes 0–1 alternate control slots;
  lanes 2–3 alternate literal bytes as high nibble then low nibble using
  previous byte's high nibble as context, or 0 at member start), and the
  v7-format side-bit stream. Recent distances reset per member; all lanes end
  at `2^23` with zero padding bits.

## Structured periodic entropy (`SPPE`, bit 22)

Allowed in `FULG` versions `10, 17, 19`. Independent record (`P < R <= 262144`,
no other flags). Pack map fields from low bits upward with zero high padding:

| Order | Encoding | Meaning |
| --- | --- | --- |
| 0 | `u8` bits 0–1 | Transform: `0` none, `1` delta, `2` XOR (`3` invalid) |
| 0 | bits 2–4 | Model count `M - 1` (`M = 1..7`) |
| 0 | bits 5–6 | `log2(G)` stream count (`G ∈ {1, 2, 4, 8}`) |
| 0 | bit 7 | Bypass present |
| 1 | `u8` | Period `D - 1` (`D = 1..256`) |
| 2 | `ceil(D * width / 8)` bytes | Column map (`width = 0` for `M=1` no bypass, `1` for `M=1` with bypass, `2` for `M=2..3`, `4` for `M=4..7`; ID 0 = bypass, `1..M` = model ID; all declared IDs must appear) |
| Next | `M` models | Tag `0`: one `u8` constant symbol; Tag `1`: 128 nibble-packed code lengths (`0..11`, Kraft sum 2,048, at least 2 symbols). Other tags are rejected. |
| Next | `G` `u32` byte lengths | Omitted if no Huffman-coded columns |
| Next | Raw section | `F` prefix bytes (`D` for delta/XOR, `0` for none), `N = floor((R-F)/D)` rows of bypass bytes, and `R - F - N*D` tail bytes |
| Last | `G` canonical bitstreams | MSB-first codes in LSB-first byte streams across row slices `[floor(gN/G), floor((g+1)N/G))`; exact consumption and zero high padding |

After reassembling rows, undo delta (`+ mod 256`) or XOR against the byte `D`
positions earlier across all non-prefix row bytes (including bypass); leave the
tail untouched.

## Interleaved direct rANS and `WPPE` (bit 23, `v17` and `v19`)

Independent record (`P < R <= 262144`, no other flags).

### Interleaved direct rANS (`byte0 & 0x80 == 0`)

Requires `byte0 & 0x20` (interleaved mode) set and `byte0 & 0x40 == 0`. Bits
`0..2` select the transform (`0..2` identity with `1, 2, 4` models; `3, 4, 6`
delta with strides `2, 4, 1` and `2, 4, 1` models; `5` XOR stride 4 with `4`
models; `7` RGB delta-3 + green correlation with `3` models). Bits `3..4` give
`k` (`G = 2^k` warp groups). Require `R >= model_count`.

Read each 12-bit rANS model: tag `0` (`u8` constant), tag `1` (256 varint
frequencies), or tag `2` (32-byte bitmap + positive varint frequencies),
totaling 4,096. Read `G` `u16` refill word counts, then `G` groups each
containing 32 `u32` initial states (`>= 65536`) and the declared `u16` refill
words. Partition complete 32-symbol stripes across groups via the floor formula
(assigning any partial trailing stripe to the last group). Within each stripe,
advance active lanes `0..31` in order, refilling one `u16` word whenever
`state < 65536`; all lanes must consume all words and end at `65536`.

### Warp-parallel periodic rANS (`WPPE`, `byte0 & 0x80 != 0`)

- `byte0`: bits `0..1` transform (`0` raw, `1` delta-P, `2` XOR-P), bits `2..3`
  model count minus one (`1..4`), bits `4..5` `log2(G)` (`G ∈ {1,2,4,8}`), bit
  `6` `has_bypass`.
- `byte1`: `period - 1` (`P ∈ [2, 64]`).
- Column map follows `SPPE` packing (omitted when 1 model without bypass;
  2 bits/column zero-based IDs without bypass; `SPPE` widths and IDs with
  bypass; all declared models and bypass must appear).
- Followed by `models` 12-bit rANS tables, `G` `u16` group word counts,
  verbatim `prefix`/`bypass`/`tail`, and `G` 32-lane 16-bit interleaved rANS
  streams over coded columns in row order. For transforms `1` and `2`, the
  inverse prefix scan runs exclusively across coded columns, leaving bypass
  bytes untouched.

## Super-blocks (`FULG v17` and `v19`)

Bit 21 selects a super-block (`R <= 262144`); bit 20 precedes it with a table
installation spanning `1..32` records (subsequent records in the span must be
linked and cannot reinstall).

- **Table installation:** Each table is 12-bit rANS (sum 4,096), serialized as
  either a dense byte-aligned symbol bitmap + positive varints or sparse
  `u8 count-1` + ascending `(u8 symbol, varint freq)` pairs.
  - `v17`: 3-byte header (`u8 span`, `u8 present_mask`, `u8 bitmap_mask`),
    7 alphabets (`256, 256, 256, 256, 40, 40, 176`). Installed `P <= R + 2723`;
    non-installed `P <= R + 144`.
  - `v19`: 5-byte header (`u8 span`, `u16 present_mask`, `u16 bitmap_mask`),
    16 alphabets (`256×8, 40×3, 176×4, 16`). Installed `P <= R + 6142`;
    non-installed `P <= R + 144`.
  - Every super-block has `P >= 16`.

| Offset | Type | Meaning |
| --- | --- | --- |
| 0 | `u32` | Total literal count `L` |
| 4 | `u32` | Total sequence count `S` |
| 8 | `u32` | Total extra bytes `E` |
| 12 | `u8` | Tile count `T = ceil(R / 16384)` (`1..16`) |
| 13 | `u8` | Literal group count (`0, 1, 2, 4`) |
| 14 | `u8` | Control group count (`0` iff `S == 0`, else `1, 2, 4`) |
| 15 | `u8` | Super-block flags (`0x01` BCJ in `v17`/`v19`; `0x02` ml3, `0x04` conditional seq, `0x08` `SUB-rep0`, `0x10` `lit8` in `v19` only) |
| 16 | `T × 8` B | Per tile: `u16 seqs`, `u16 lits`, `u32 extra_offset` |
| Next | Literal plane | `L` raw bytes if 0 groups, else `G` `u32` word counts + 32-lane 16-bit rANS groups |
| Next | Control plane | When `S > 0`, `G` `u32` word counts + 32-lane 16-bit rANS groups |
| Last | `E` bytes | Tile extra-bit streams |

Partition `L` literals or `S` sequences into `G` contiguous groups, then each
group into 32 contiguous lanes via the floor formula; decode one item per
active lane per round. Literal lanes start in context 2 under the 4-class
context (`raw_lit_ctx`: `0` for `0..32`, `1` for `33..96` and `123..127`,
`2` for lowercase vowels `a,e,i,o,u` and `128..191`, `3` for lowercase
consonants and `192..255`), in context 4 under `v19` flag `0x10`
(`raw_lit_ctx8`: `0` for `0..32`, `1` for digits `0..9`, `2` for ASCII
punctuation, `3` for `A..Z`, `4` for lowercase vowels, `5` for lowercase
consonants, `6` for `128..191`, `7` for `192..255`), or in context 2 with
residual magnitude buckets `0 / 1..8 / 9..32 / 33..128` under `SUB-rep0`.
Distance slots `0..18` equal the v7 recent-distance code; slots `19..170` set
`k = slot - 19`, `n = 1 + floor(k / 8)`, and `code = 3 + ((8 + k % 8) << n) + extra`.

- **Flag `0x01` (4 KiB-parallel exact x86-64 BCJ, `v17`/`v19`):** Applies exact
  XZ/7-Zip `prev_mask` `E8`/`E9` BCJ independently per 4 KiB chunk with
  `base_offset = history_offset + chunk_offset`. Within a linked batch, either
  all super-blocks carry `0x01` or none do. Adler-32 verifies unfiltered bytes.
- **Flag `0x02` (`v19`):** Minimum match length is 3 instead of 4 (max 5,461
  sequences per 16 KiB tile, 87,381 per 256 KiB super-block).
- **Flag `0x04` (`v19`):** Conditional sequence entropy using models `8` (lit
  count), `9..10` (match length conditioned on `lit_count != 0`), `11..14`
  (distance conditioned on `min(ml_slot, 3)`), and `15` (`align4` low 4 extra
  bits decoded in a 4th round for distance slots `>= 43`).
- **Flag `0x08` (`v19`):** `SUB-rep0` literal prediction. Reset the
  recent-distance list per tile; copy literals verbatim until the first match,
  then add the byte at the current most recent match distance modulo 256 to
  each literal residual (including trailing literals).
- **Flag `0x10` (`v19`):** Adaptive 8-class literal context (`lit8`; requires
  `0x04`, mutually exclusive with `0x08`), activating literal models `0..7`
  indexed by `raw_lit_ctx8`.

## Nested adaptive records (`FULG v49`, inside `FBW v56`)

Used exclusively as a nested LZ fallback inside `FBW v56` members (up to 64 MiB
linked history, `R <= 1048576` with bit 29 set). Bit 25 selects single-stream
binary range coding (start `range = 0xffffffff`, read a leading zero byte and a
big-endian `u32` code `< range`, split at `(range >> 12) * p`, renormalize by
shifting 8 bits when `range < 2^24`, end with `code == 0` and exact EOF).
Bit 26 enables contextual match/repeat coding (minimum match length 3 for
normal matches and 2 for recent repeats): `is_rep` conditioned on
`((pos & 3) << 1) | (literals != 0)`, `rep_idx` conditioned on `pos & 3`,
literal-count / match-length / repeat-length slots conditioned on `pos & 3`,
explicit distance slots conditioned on `min(match_len - 3, 3)`, and a 4-bit
reverse `align` tree for distance tails of 4 or more bits. Bit 24 enables exact
rep0 literal prediction (initial probability `3840`; all other probabilities
initialize at `2048` and track a 4-bit visit count in bits `12..15` selecting a
`3/4/5` right-shift update schedule via `0x5555555555444333`). Control slots
`0..61` and literal trees read MSB-first.

## `FBW` version 56 (`FBW8`, CPU/CUDA Extreme)

Header is six bytes: `46 42 57 38 15 1e` (`FBW` followed by version byte
`0x38` = decimal `56` = ASCII `'8'`, 2 MiB tile log `0x15`, and 1 GiB block
log `0x1e`). Each member begins with a 20-byte header (`u32 R`,
`u32 orig_adler32`, `u32 filter`, `u32 N`, `u32 selector`). A zero `R` word
alone terminates the stream and must be followed immediately by EOF.

- Only dictionary members (filter `77`) may exceed 512 MiB of original data
  (up to 1 GiB raw with `N <= 640 MiB`). All other members satisfy
  `R <= 512 MiB` and `N == R` (except length-changing LZP filters `43` and
  `76`, where `10 <= N < R`).
- Complete members fit within `N + 24` bytes. Selectors operate on `N`
  transformed bytes before inverse filtering:
  - `0xfffffffd`: `u32 adler32` + `N` verbatim bytes.
  - `0xffffffff`: `u32 nested_len` (`<= N`) + nested `FULG v7` or `v49` frame
    decoding to exactly `N` bytes.
  - `0xfffffffe`: `u32 period`, `u32 packed_len`, `u32 adler32`, and raw prefix
    (if `packed_len == period`) or nested `FULG v7`/`v49` prefix
    (`1 <= packed_len <= period <= min(65536, floor(N / 2))`), repeated to `N`.
  - Otherwise: primary BWT row index (`0` when `N < 16`, else `1..N`), followed
    by sampled checkpoint row indexes (`stride` starts at 256 KiB and doubles
    until `ceil(N / stride) <= 255`; `floor((N - 1) / stride)` checkpoints in
    `1..N`), followed by consecutive 2 MiB tiles. Each tile stores
    `u32 packed_len` (`1..tile_len`), `u32 adler32 ^ primary`, and either
    verbatim bytes (`packed_len == tile_len`) or a Joint range-coded tile.

### Joint tile decoding (`FBW v56`)

One range decoder per tile (same leading-zero and exact-end rules as `v49`).
Read `live - 1` (`1 <= live <= tile_len`) and `live` distinct 8-bit symbols
with fixed `p = 2048`. While `live > 1`, decode a retirement bit (initial
`p = 4095`; retire subtracts `p >> 8`, retain adds `(4095 - p + 255) >> 8`), a
positive reinsertion rank in `1..live-1` (if retained), and a positive run
length bounded by remaining space minus `live - retire`. Fill the final suffix
with the last remaining symbol. Positive integers test `>1`, `>2`, `>4`,
`3 vs 4`, then unary `floor(log2(v - 3))` and MSB-first lower bits, skipping
bound-forced decisions. Six adaptive probability estimates feed an integer
log-odds mixer and two interpolated maps; exact constants and updates are
shared in [`src/joint.h`](../src/joint.h) and frozen in `rescue/decoder.h`.

### Inverse BWT and active reversible filters

For `N >= 16`, assign each byte at position `i` its 1-based stable sorted rank
`r` and set `link[r] = i + (i >= primary)`. Starting at `primary`, emit `N`
bytes while following `link`, verifying nonzero rows, exact agreement at every
sampled checkpoint boundary, and final row `0`.

Then undo the active `FBW v56` filter (`N` bytes -> `R` bytes) and check
`orig_adler32`:

- `0`: Identity copy.
- `2..32`: Stride-`D` byte-plane deinterleaving (`D <= R`; fill positions
  `c, c + D, ...` for columns `c = 0..D-1`).
- `33`: Member-relative inverse x86-64 BCJ (see below).
- `36`: ARM64 `B`/`BL` filter (`word & 0x7c000000 == 0x14000000`: subtract
  zero-based word index from low 26 bits mod `2^26`).
- `37, 38`: 2-byte and 4-byte word bit-plane deinterleaving (groups of 8 words,
  verbatim tail).
- `39..42`: 1, 2, 4, or 8-channel PCM16 delta restore (256 KiB chunk resets).
- `43, 76`: Order-5 hashed LZP (8 MiB chunks, explicit escape byte, 17-bit hash
  of 5 preceding bytes via `h = 257*h + b`, `(h * 2654435761) >> 15`; match
  lengths `32..65535` for filter `43` and `16..65535` for filter `76`).
- `44..75`: Byte delta at distance `ID - 43` modulo 256 (`R > distance`).
- `77`: Member dictionary (`6 <= N < R`, `N <= 640 MiB`, `R <= 32 * (N - 5)`):
  read `u16 count` (`1..19760`), then `count` entries (`u8 len` in `2..32` +
  literal bytes). Decode remaining bytes as codes: `0..127` literal; `128..175`
  entry `C - 128`; `176..252` + byte `B` entry `48 + 256*(C - 176) + B`;
  `253` title-case next code (first byte must be `a..z`); `254` uppercase next
  code; `255` + byte `B` (`128..255`) literal `B`.
- `78, 79`: 1- and 2-channel 16-bit little-endian 8-tap differential LMS +
  zigzag + byte-plane split (`131,072`-sample chunk resets, clamped signed
  prediction `prev + (acc >> 10)`, `±12` sign-LMS weight updates clamped to
  `[-4096, 4096]`, trailing odd byte copied verbatim).

### Inverse x86-64 BCJ

Reset `mask = 0`, `previous = -5` per 4 KiB chunk. Scan `i` while 5 bytes fit;
for each `0xE8`/`0xE9` byte, set `d = i - previous`, `previous = i`,
`mask = (d > 3) ? 0 : ((mask << (d - 1)) & 7)`,
`k = (0x33332210 >> (4 * mask)) & 3`. Reject if `(mask && (!((0x17 >> mask) & 1) || b[i+4-k] ∈ {0x00, 0xFF}))` or `b[i+4] ∉ {0x00, 0xFF}` (on rejection,
`mask = (2 * mask + 1) & 7`, advance 1). Otherwise subtract
`chunk_base + i + 5` from little-endian `u32` at `i + 1` (re-applying XOR mask
`(1 << (32 - 8*k)) - 1` when `mask != 0` and byte `3 - k` is `0x00`/`0xFF`),
store the low 3 bytes plus sign-extension byte (`0xFF` if bit 24 set, else
`0x00`), and advance 5 bytes.
