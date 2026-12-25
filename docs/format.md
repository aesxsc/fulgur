# The .fg format

## Independent Recovery

Save the [rescue directory](../rescue/) with your archives. With only that
directory and a C++20 compiler, run the following inside it.

```sh
c++ -std=c++20 -O2 -pthread fulgur_rescue.cpp -o fulgur-rescue
./fulgur-rescue --info input.fg
./fulgur-rescue --test input.fg
./fulgur-rescue input.fg recovered
```

Check exit status before trusting any bytes. Compare with a trusted digest
if available. For FGAR, inspect the recovered tar before unpacking it.
[Permanent examples and SHA-256 values](../tests/fixtures/) allow testing
a new reader without access to an encoder. The [CLI guide](usage.md)
describes the full utility.

## Supported Versions Matrix

| ID | Magic | Producer or role | Coding | Portable reader |
| --- | --- | --- | --- | --- |
| 1 | FULG | Legacy | Stored or LZ | Yes |
| 2 | FULG | Legacy | Adds byte rANS | Yes |
| 3 | FULG | Legacy | Linked history | Yes |
| 4 | FULG | Legacy | Split models and repeat distance | Yes |
| 5 | FULG | Legacy | 8 MiB history | Yes |
| 6 | FULG | Legacy | Three recent distances | Yes |
| 7 | FULG | CPU Fast/Balanced, CUDA Fast | LZ, optional control slots | Yes |
| 10 | FULG | CPU High | Context groups, SPPE, direct rANS | Yes |
| 12, 64 | FULG | Earlier CUDA High | Shared striped rANS | Yes |
| 16 | FULG | Earlier CUDA | Super-block rANS | Yes |
| 17 | FULG | CUDA Balanced | Adds WPPE and BCJ | Yes |
| 18 | FULG | Earlier CUDA High | Adds short matches and conditional controls | Yes |
| 19 | FULG | CUDA High | Adds optional SUB-rep0 literal prediction | Yes |
| 35, 36, 49, 50 | FULG | Adaptive variants, including nested 49 | LZ and range coding | Yes |
| 51 | FBW3 | Legacy | Block sort and learned mixing | Yes |
| 53 | FBW5 | CPU/CUDA Max Ratio | Block sort and fixed mixing | Yes |
| 54 | FBW6 | Legacy Extreme | Filtered block sort and adaptive mixing | Yes |
| 55 | FBW7 | Legacy Extreme | Joint reverse rank and run coding | Yes |
| 56 | FBW8 | CPU/CUDA Extreme | Member dictionaries and short striped predictions | Yes |
| 3 | FGIC | Optional integrity envelope | XXH3-128 | Yes |
| 1 | FGAR | Directory archive | Compressed POSIX tar/PAX | Strip 8 bytes before library decode |

All offsets are zero-based in bytes. Fields are packed without implicit
alignment. `u8/u16/u32` denote unsigned little-endian integers of the indicated
bit widths. Magic strings are ASCII without NUL. Check lengths against the
remaining input **before** advancing or allocating. Reject unsupported versions.
There is no separate FG or FGS magic. File, buffer and pipe writers share
the same framing. A decoder consumes exactly one frame through EOF.
Concatenated frames are invalid. One frame can contain many data records.

| Layer | Offset 0 | Offset 4 | Body | End |
| --- | --- | --- | --- | --- |
| Optional outer | FGAR | u32 1 | At 8, checked or bare stream | No extra bytes |
| Optional checked | FGIC | u32 3 | At 8, bare stream | 16-byte digest |
| Bare LZ | FULG | u32 version | At 8, records | 12 zero bytes |
| Bare block sort | FBW + u8 version | u8 tile log, u8 block log (see below) | At 6, members | 4 zero bytes |

![FGAR followed by FGIC, a FULG or FBW stream with its terminator, and the FGIC checksum](../assets/archive-flow.svg)

EOF after an inner terminator means the end of that layer. For checked
frames the digest follows immediately. At digest offsets 0 and 8 store
the high and low halves respectively as **big-endian** u64 values.
Neither the FGAR prefix nor the digest itself is hashed.

## Directory archive envelope

`FGAR` version 1 starts with eight bytes `46 47 41 52 01 00 00 00`. The
remaining bytes are exactly one FULG or FBW stream, optionally wrapped in
FGIC. The decoded contents are a standard tar/PAX archive. The archive-capable
CLI validates both layers. The library stream decoder begins at byte eight.
A tar reader can consume the decoded bytes directly.

The writer emits regular files and directories with portable relative UTF-8
paths by default (forbidding control characters, `\ : * ? " < > |`, trailing
spaces or dots, and reserved Windows device names so archives extract cleanly
on both POSIX and Windows), and can optionally store safe relative intra-archive
symbolic links (`--symlinks`) or dereference links (`-L`/`--dereference`) on
archive creation.
Extraction stages entries in a new sibling directory and publishes that
directory after both streams verify. It rejects absolute or traversing paths,
unsafe or root-escaping symbolic links, hard-link and special-file entries,
sparse members, and existing output directories. Even safe symbolic links are
rejected on extraction unless `--symlinks` is explicitly requested. Modification times and portable permission bits travel with
tar metadata. Restricted PAX headers can round modification times to whole
seconds, and the destination filesystem can have coarser precision. The
writer omits ownership, ACLs, extended attributes and special mode bits.
The extractor grants the owner full directory access for staging and cleanup.

The tar layer checks member headers and structure. A legacy unwrapped
stream can remain valid after removal or reordering of intact records.

## Checked stream envelope

FGIC begins with eight bytes `46 47 49 43 03 00 00 00`. These are followed
by exactly one ordinary FULG or FBW stream, including its terminator. The
last 16 bytes are the canonical XXH3-128 checksum, using the default seed
and secret, over the eight-byte FGIC header and all bytes of the inner
stream. The footer stores the high 64 bits followed by the low 64 bits,
both big-endian. EOF must follow the footer. Nested envelopes and
unrecognized header versions are invalid.

The CLI writes this envelope by default (`--stream-checksum`).
`--no-stream-checksum` writes FULG or FBW directly, retaining the outer
FGAR header for directory archives. The C API keeps its existing defaults.
The library's `fg_compress_stream_checked` produces the same bytes when using
the same encoder and streaming mode. Both buffer and streaming decoders
recognize the envelope automatically. Streamed output is verified when
the decoder returns success.

`fg_inspect`, `fg_inspect_stream` and CLI `--info` validate framing and
any FGIC digest through EOF without decoding payloads. A bare FGAR header
or nested FGAR is invalid. Inspection reports both versions for an archive.
The CLI includes all wrappers in compressed bytes and uses the decoded
tar size for `stored_pct`. FBW inspection leaves the decoded size unknown.

## FULG stream

| Record offset | Width | Meaning |
| --- | --- | --- |
| 0 | u32 | Reconstructed count R |
| 4 | u32 | Stored length with version-specific flags |
| 8 | u32 | Adler-32 over R original bytes |
| 12 | P bytes | Payload, followed immediately by the next header |

Remove only the flags defined for this version to obtain P. Unknown bits
remain part of the length and will exceed the applicable bound. A terminator
requires all three words zero. Otherwise R and P are positive. Bare empty
FULG takes 20 bytes. Adler starts with A=1, B=0. For each byte x update
A=(A+x) mod 65521 then B=(B+A) mod 65521. Store (B<<16)|A.

| Bit | Meaning | Versions |
| --- | --- | --- |
| 31 | Byte rANS | All from 2 |
| 30 | Linked | All from 3 |
| 29 | Repeat distances | All from 4 |
| 28 | Split, requires 31 | All from 4 |
| 27 | Slots, requires 28 | All from 7 |
| 26, 24 | Short repeats, exact prediction | 49, 50 |
| 25 | Adaptive, requires 29 and excludes 31 | 35, 36, 49, 50 |
| 23, 22 | Direct rANS, SPPE respectively | 10, 12, 16–19, 64 |
| 21 | Context group | 10 |
| 21, 20 | Shared rANS, install tables (requires 21) | 12, 16–19, 64 |

Direct and SPPE are mutually exclusive, carry no other flags, and require
P < R ≤ 262144. Shared rANS permits only installation and linking alongside
bit 21. Context groups carry only bit 21. History resets on every unlinked
record except a context group. Check each linked or implicit continuation
against the remaining group capacity. A linked record needs prior history.
Use the specific size exceptions below before applying the ordinary rules.

The following base rules apply to ordinary records in every version.
R is 1..16384 unless a size exception applies. Require P ≤ R and strict
inequality for entropy or adaptive coding. For ordinary LZ without entropy,
use the following procedure. If payload size equals the uncompressed size, its payload is verbatim. A smaller nonzero payload is a sequence of LZ commands. Every command begins with the literal count, followed by exactly that many literal bytes. If that fills the record output, the payload must end. Otherwise a match-length field and a backward-distance field follow, in that order. The match length is the field value plus four. Distance is measured from the current output position within the record and must be positive and within already produced bytes. Copies advance one byte at a time in ascending index order, allowing the source and destination to overlap. A match may fill the record, in which case the payload must end. Records have no external dictionary.

Command numbers are canonical unsigned base-128 integers, least-significant seven bits first, with continuation in the high bit. Literal counts, match lengths and distances in versions 1 and 2 are bounded by the record size. Reject overlong encodings and more than four bytes per number.

Record checksums cover reconstructed bytes. Omission or reordering of intact records is outside this checksum's coverage. Record scratch and linked history are bounded separately. No file path, timestamp, directory structure, or ACL is stored.

## Version 2 entropy records

Bit 31 of the payload count marks a byte rANS payload. Bits 0–30 hold the stored payload size. If bit 31 is clear, the record follows the version 1 rules. The marker is invalid on the terminating record.

The payload holds an unsigned 16-bit intermediate byte count, 256 variable-length frequencies in symbol order, sixteen unsigned 16-bit stream sizes, and sixteen streams in ascending index order. Frequencies sum to 1,024. The intermediate count must exceed the stored payload size and be at most the record's raw size. Intermediate bytes follow the original literal/LZ rules, including the verbatim convention when the intermediate count equals the raw count.

Each rANS stream covers intermediate offsets `floor(i*n/16)` through `floor((i+1)*n/16)-1`. It begins with an unsigned 32-bit decoder state in the range `[2^23, 2^31)`. The low ten bits select a symbol in the cumulative frequency table. The next state is `frequency*(state >> 10) + slot - symbol_start`. Append renormalization bytes to the low end while the state is below `2^23`. The decoder must consume the entire stream and end at `2^23`.

## Version 3 linked history

Bit 30 of the payload count marks a linked record. Bits 0–29 hold the stored payload size, and bit 31 retains its entropy meaning. An unlinked record begins a new group. Linked records carry forward the history from the current group, even when their data is stored verbatim. A group begins with an unlinked data record and contains at most 1,048,576 reconstructed bytes. A linked first record or linked terminating record is invalid. Backward distance cannot exceed the preceding bytes in the group plus the bytes already produced in the record. Distance uses up to three base-128 bytes. A streaming decoder retains one group and needs no earlier data.

## Version 4 split entropy

Bit 28 marks a split LZ stream inside a version 2-style entropy record. Bit 31 must also be set. After the intermediate count, a 16-bit literal count replaces the implied arrangement of the intermediate bytes. The intermediate bytes contain all literals in order, then all integer field bytes in reverse order. Consume the literal region forward and the integer region backward. Both regions must be exhausted when the record ends.

Two sparse frequency tables follow the literal count. The first describes literals, the second integer bytes. Each starts with a 32-byte bitmap in symbol order, with the bit for symbol `s` at `1 << (s % 8)` in byte `s / 8`. Nonzero varint frequencies follow in symbol order. A table totals 1,024 except that an empty literal region has a zero table. The original sixteen stream sizes and states follow. Use the appropriate table for each intermediate output position within the same sixteen rANS states. The intermediate count must be strictly smaller than the raw record size.

Bit 29 enables repeat-distance coding, leaving bits 0–27 for stored length. A zero distance repeats the previous match distance from the same record. The first match needs a positive distance. A record can use both split entropy and repeat-distance coding.

## Version 5 wide history experiment

A linked group can reconstruct up to 8,388,608 bytes. A valid distance is bounded by the available reconstructed history and may use four canonical base-128 bytes. Versions 3 and 4 retain their 1,048,576-byte group limit. Stored record lengths and entropy tables are unchanged.

## Version 6 recent distances

When bit 29 is set, codes 0, 1 and 2 select the three most recently used distinct distances in order. Codes of 3 or greater represent an explicit distance equal to the code minus two. All three entries start empty at each record. Referencing an empty entry is invalid. Each match moves its distance to the front and discards the oldest distance if the list already holds three distinct entries.

## Version 7 control slots

Bit 27 enables control slots and requires both entropy and split markers. The payload starts with 16-bit counts for total rANS symbols and literal bytes, followed by a 32-bit count of side-stream bits. The total symbol count is below R and can be less than or equal to P. The side-bit count is at most seven times the record capacity. The control region contains at least three symbols, with count congruent to zero or one modulo three.

Four sparse tables follow for literals, literal counts, match lengths minus four, and distance codes. The literal table has a 32-byte bitmap. Each control table has an eight-byte bitmap and permits symbols 0 through 63. Frequencies and the sixteen rANS streams follow the version 4 rules. The slot model at decoded symbol position `p` in the control region is `1 + (total_symbols - 1 - p) % 3`, where model zero describes literals. Consume control slots in reverse symbol order.

Slots 0 through 15 directly represent their own value. A larger slot represents a value whose highest set bit is at zero-based position `m = 4 + (slot - 16) / 2`. Its leading two bits represent `2 + (slot % 2)`, followed by `m - 1` side-stream bits. The side stream follows the rANS streams and is read in field order, lowest bit first within each byte. Its final unused bits are zero. The decoder consumes exactly the declared number of side-stream bits and applies all original field and history bounds.

## Version 10 contextual entropy groups

Both decoder APIs read v10. The default software High writer emits it
in bounded batches. Version 10 shares the ordinary v7 records
and the independent direct rANS, structured entropy and large verbatim
records described below for v12.

Bit 21 of the stored length marks a contextual group record in v10.
All other record flags must be clear. Its payload covers one to eight
members of 1 to 16,384 bytes each. The stored payload is at most 131,168
bytes. The outer raw length is the sum of the members' lengths and the
Adler-32 covers their concatenated output. Group records implicitly
continue the current history. A non-group unlinked record resets it.
The available history including the current record cannot exceed 8 MiB.

The payload starts with a base-128 member count and a 16-bit raw length
for each member. Three control tables follow for literal count, match
length minus four and recent-distance code. Each uses an eight-byte
symbol bitmap. Next come 16 pairs of high- and low-nibble literal tables
with two-byte bitmaps, ordered by context. Nonzero frequencies follow
each bitmap in ascending symbol order. A populated control table totals
1,024 and a populated literal table totals 256. An unused table has a
zero bitmap.

Each member begins with its side-bit count, at most seven times its raw length. Four rANS lanes follow in
order, each prefixed by its byte length. The first two alternate control
symbols in field order. The next two alternate literal bytes, reading a
high nibble and then its low nibble from the same lane. The high model
uses the high nibble of the previous reconstructed byte within the
member, or zero at the start. The low model uses the current high nibble.
The side stream follows the four lanes and uses the v7 slot representation
and field ordering. Recent distances reset at each member. All declared
bits and bytes must be consumed, unused padding bits must be zero and all
lanes must end at `2^23`. Counts, frequencies and lane lengths are unsigned
base-128 integers of up to four bytes.

## Structured periodic entropy (SPPE)

Bit 22 selects the following independent payload. Pack consecutive fields
within a map byte from its low bits upward and zero unused high bits.

| Offset or order | Encoding | Value |
| --- | --- | --- |
| 0 | u8 bits 0–1 | Transform 0 none, 1 delta, 2 XOR, 3 invalid |
| 0 | bits 2–4 | Model count M minus one, M=1..7 |
| 0 | bits 5–6 | log2 of stream count G, G=1,2,4,8 |
| 0 | bit 7 | Bypass present |
| 1 | u8 | Period D minus one, D=1..256 |
| 2 | ceil(D × width / 8) bytes | Column map |
| Next | M descriptions | Models in ID order |
| Next | G u32 byte lengths | Omit if no Huffman-coded columns |
| Next | Raw section | Prefix, bypass residuals, tail |
| Last | G byte streams | Concatenated in index order |

Map width is zero for one model without bypass (implicit ID 1), one for
one model with bypass, two for 2–3 models, four for 4–7. ID zero means
bypass. IDs 1..M can repeat and all must appear. Reject larger IDs or
a bypass flag inconsistent with the map.

Each model starts with a u8 tag. Nibble pairs put the earlier length in the
low half and zero any unused high half.

| Tag | Following fields |
| --- | --- |
| 0 | One u8 constant symbol, consuming no bits |
| 1 | 128 bytes of lengths for symbols 0..255, zero for absent |
| 2 | 32-byte presence bitmap as in v4, then lengths for set symbols in order |
| 3 | u8 count minus one (2..64 symbols), strictly increasing u8 symbols, then their lengths |

Reject other tags. Nonconstant models need at least two present symbols,
lengths L in 1..11 and exact Kraft sum `sum(1 << (11-L)) = 2048`.
Assign canonical codes in increasing (length, symbol) order, starting at
zero, incrementing and left-shifting by the length increase for the next code.
Read codes most significant bit first from a stream traversed low bit first
within each byte. Require exact byte consumption and zero high padding.

Prefix length F is D for delta/XOR and zero otherwise. There must be at
least one full row after it. Let N=floor((R-F)/D). The raw section stores
F original bytes, N rows of bypass bytes in column order and the remaining
R-F-N×D original tail bytes. Stream g supplies nonconstant coded columns
in row-major order for rows [floor(gN/G),floor((g+1)N/G)). Empty ranges
consume zero bytes. If all columns are constant or bypass, G must be one
and no bitstreams follow. Reassemble complete rows from all three sources.
For every transformed row byte including bypass, add modulo 256 or XOR
the reconstructed byte D positions earlier. Leave the tail untouched.

## Direct rANS

Bit 23 starts with one mode byte. Bits 0–2 select the transform, bits 3–4
give k, bit 5 selects interleaving, bit 6 is zero, and bit 7 is reserved
for WPPE below. Transform IDs 0..7 use 1,2,4,2,4,4,1,3 models respectively.
Require R at least the model count. Lookup by byte position modulo model
count. IDs 0..2 are identity. IDs 3,4,6 undo delta with strides 2,4,1.
ID 5 undoes XOR with stride 4. Start each scan at the stride. ID 7 requires
interleaved v16–19 and is described below.

For each model in order, read u8 tag 0 and one constant byte, tag 1 and
256 unsigned varint frequencies, or tag 2 and a 32-byte v4 bitmap followed
by positive varint frequencies for set symbols. Require total 4096 per
model. Use the v2 rANS update with 12 index bits and the corresponding
frequency scale. Always consume every byte and verify every final state.

- Ordinary mode requires k=0 or 1. Read 16 or 32 u16 byte lengths respectively,
  then that many byte rANS lanes with v2 state bounds. Divide complete
  model cycles by the v2 floor formula among lanes and append any partial
  cycle to the last lane.
- Interleaved mode reads 2^k u16 word counts then that many groups. Each
  contains 32 u32 initial states followed by the specified count of u16
  refill words. Divide full 32-symbol stripes by the floor formula among
  groups, giving the final partial stripe to the last group. Within each
  stripe process active lanes in ascending order starting at lane zero.
  Use lower bound 65536, appending one u16 low word when below it after a
  symbol update. Initial states are at least 65536 and all end at 65536.

## Version 12 shared records

Both decoder APIs accept version 12 streams with striped shared rANS
records, direct rANS, structured entropy and legacy records.

Bit 21 marks a striped shared rANS record, and bit 20 marks a table
installation on such a record. A three-byte installation header gives the
group span (1–32 records), a seven-bit present-model mask and the subset
encoded as 32-byte symbol bitmaps. For set symbols, read positive frequencies in ascending order. Other present tables store a
u8 symbol count minus one followed by ascending (u8 symbol, frequency) pairs.
Require a nonzero present mask, no unknown bits and a dense mask contained
in the present mask. Read tables in model order and require every referenced
model to be present.
Frequencies are canonical base-128 integers and sum to 4,096 per model.
The four literal models use the preceding literal or matched byte within
the record, shifted right by six bits. At output offset zero, use model zero.
The remaining three models describe literal counts, match lengths minus
four and recent-distance codes.

Shared R is 5..16384. After any tables, the striped body is at least 22
bytes and strictly smaller than R. An installation permits P up to R+5386.
Three u16 lengths for stripes 0..2 precede the four rANS byte streams.
The last length is the remaining body size after the first three streams.
Lengths include the initial u32 states. Symbols use stripes in
round-robin order, including each byte of a base-128 field. Each stripe
uses a 12-bit frequency index, starts in the interval `[2^23, 2^31)` and
ends at `2^23` with no bytes left. A group begins with a table installation
and includes exactly the declared number of records. Subsequent records
in the group are linked. The decoder rejects a new table installation or
stream terminator before the group ends.

Bits 23 and 22 mark direct rANS and structured entropy respectively.
Both record types are independent and can represent up to 256 KiB.
Verbatim independent records can also represent up to 256 KiB. All
records retain the ordinary Adler-32 check and the stream terminator.

## Version 16 warp-parallel super-block records

Versions 16–19 use bit 21 for super-blocks. R ≤ 262144. An installation
(bit 20) precedes the super-block header. Use the v12 table scheme with
a nonzero present mask, bitmap mask contained in it, no unknown bits,
and bitmap sizes rounded up to whole bytes for each alphabet. Sparse
entries interleave each u8 symbol with its positive varint frequency.
Versions 16–17 have a three-byte installation header and alphabets
256,256,256,256,40,40,176. Versions 18 and 19 always use the five-byte
installation and alphabets below. Readers accept spans 1..32 including
the installation record. Writers typically group two super-blocks.
Subsequent records in the span must be linked and cannot reinstall.
Installed record P ≤ R + 2723 (3966 in v18–19). Without installation,
P < R in v16 and P ≤ R + 144 in v17–19. Every shared P is at least 16.

| Super-block offset | Type | Meaning |
| --- | --- | --- |
| 0 | u32 | Total literal count L |
| 4 | u32 | Total sequence count S |
| 8 | u32 | Total extra bytes E |
| 12 | u8 | T = ceil(R/16384), 1..16 |
| 13 | u8 | Literal group count, 0, 1, 2 or 4 |
| 14 | u8 | Control group count, 0 iff S=0, otherwise 1, 2 or 4 |
| 15 | u8 | Flags, zero in v16, only defined bits in later versions |
| 16 | T × 8 bytes | Per tile u16 sequences, u16 literals, u32 extra byte offset |
| Next | Literal plane | L raw bytes for zero groups, otherwise coded groups |
| Next | Control plane | Coded groups when S is positive |
| Last | E bytes | Tile side streams |

Tile counts must sum to L and S. Tiles contain 16384 output bytes except
possibly the last. Literal count plus sequence count times minimum match
length must fit each tile. Extra offsets start at zero, never decrease,
and end implicitly at E. No alignment gap precedes either plane.

Each coded plane starts with one u32 refill word count per group, then
the groups in order with the same 32 states and u16 refill rule as direct
interleaving. Divide L literals or S sequences into contiguous groups by
the v2 floor formula, **then** divide each group into 32 contiguous lanes
by that formula. Process one item per active lane per round, skipping
exhausted lanes. Literal context starts at model 2 per lane and changes
to the last decoded literal in that lane shifted right by six, except
when v19 SUB-rep0 selects residual contexts. Control
rounds decode all active literal-count slots (model 4), then all match
slots (5), then all distance slots (6), in ascending lane order within
each field. In v18–19 apply conditional models when bit 2 is set. Only present models
may be referenced.

Reassemble both planes in logical order, then expand tiles sequentially.
Reset the v6 recent list per tile. Consume side bits low first in field
order. Literal and match slots 0..37 use the v7 formula. Add the minimum
match length to the match value. Distance slots below 19 equal the v6
code. For slots 19..170 put k=slot−19 and n=1+floor(k/8). The code is
`3 + ((8 + k%8) << n) + extra` with n extra bits. Reject larger slots.
Copy the sequence literals then its match using available linked history
and preceding tile output. Append remaining literals to fill the tile
exactly. Require exact consumption with zero high padding per tile.

An ordinary stored record can be linked up to 256 KiB in these versions.
Direct transform 7 first undoes delta-3 then adds the middle byte to the
first and third modulo 256 in each complete RGB triple.

## Version 17 WPPE and 4 KiB-parallel x86 BCJ records

CUDA `balanced` writes version 17. CUDA `high` writes version 19, which
retains these features and the version 18 extensions below.

Version 17 extends version 16 with two GPU-native features:

- **Warp-Parallel Periodic rANS (`WPPE`):** Inside a `direct_rans`
  record (bit 23), setting bit 7 (`0x80`) of payload byte 0 selects WPPE. Byte 0
  encodes transform (`bits 0–1`: `0` raw, `1` `delta-P`, `2` `xor-P`), model count
  minus one (`bits 2–3`, `1..4` models), warp group log (`bits 4–5`, `G ∈ {1,2,4,8}`
  groups of 32 lanes), and `has_bypass` (`bit 6`). Byte 1 stores `period - 1`
  (`P ∈ [2, 64]`). Use SPPE row geometry and map packing. Without
  bypass, omit the map for one model, otherwise use two bits per column
  with zero-based model IDs. With bypass, use SPPE widths and IDs.
  Require every model and the declared bypass to occur.
  Next read `models` direct 12-bit rANS
  tables, `G` 16-bit group word counts, verbatim `prefix` / raw `bypass` / `tail`
  bytes, and `G` warp-interleaved 32-lane 16-bit rANS streams over the coded
  columns in row order with direct stripe partitioning. When `tr ∈ {1, 2}`, the inverse prefix scan runs exclusively across
  coded columns, leaving verbatim bypass bytes untouched.
- **Auto-gated 4 KiB-parallel exact XZ x86-64 BCJ:** Bit 0 (`0x01`) of reserved
  byte 15 in the version 16 super-block header marks an exact 7-Zip/XZ `prev_mask`
  x86 `E8`/`E9` BCJ-filtered super-block. Each 4 KiB chunk (`64` chunks per
  256 KiB super-block) applies the bijection independently with
  `base_offset = history_offset + chunk_offset`, unifying call targets across
  the full 8 MiB linked window while enabling massively parallel GPU forward and
  inverse execution. Within any linked history batch, either all super-blocks
  carry bit 0 or none do. Mixed linked batches are rejected with `FG_BAD_DATA`.
  Record Adler-32 checksums always verify the original unfiltered bytes.

## Version 18 and 19 match length 3, conditional sequence entropy, and SUB-rep0

The portable reader accepts both versions.
Version 18 keeps the version 16 super-block layout and version 17 flags plus
two extension bits in reserved super-block header byte 15, and version 19 adds
bit 3 (`0x08`) for rep0 literal prediction (`SUB-rep0`):

- **Bit 1 (`0x02`) selects a minimum match length of 3** instead of 4. Tile
  sequence counts and literal bounds are validated against the same minimum.
  A 16 KiB tile holds at most 5,461 sequences and a 256 KiB super-block at
  most 87,381.
- **Bit 2 (`0x04`) selects conditional sequence entropy.** For all v18–v19 installations the five bytes are group span, 16-bit
  present-model mask, and 16-bit dense-bitmap mask. Twelve models are
  available: four literal models (alpha 256), literal-count model 4 (alpha
  40), match-length models 5–6 conditioned on whether the literal count slot
  is nonzero (alpha 40), distance models 7–10 conditioned on
  `min(match_length_slot, 3)` (alpha 176), and model 11 for the low four bits
  of a distance extra-bit value (alpha 16). Tables use the version 12
  serialization; dense symbol bitmaps are 32 bytes for literals, 5 bytes for
  models 4–6, 22 bytes for models 7–10, and 2 bytes for model 11.
- **Bit 3 (`0x08`, version 19 only) selects `SUB-rep0` literal prediction.**
  Reset the recent-distance list at each tile. Copy literals verbatim
  until the first match. Thereafter, for each literal (including trailing
  literals), add the byte at the most recent match distance to the stored
  residual modulo 256. Use the distance in effect **before** resolving
  the next match. After each match, move its resolved distance to the
  front, including for repeat codes. The predictor may read linked history.
  Each literal lane starts with context 2. For the previous stored byte
  `s`, map `min(s, 256 - s)` to contexts 0, 1, 2 or 3 for magnitudes
  0, 1–8, 9–32 or 33–128 respectively. Version 18 rejects bit 3.

With bit 2 clear, use model IDs 4, 5 and 6 for controls as in v16,
retaining the v18–19 installation alphabets and independent minimum-match flag. When bit 2 is
set, each sequence stores literal-count, match-length and distance slots in the
first three bytes of its decoded control word. If the distance slot is 43 or greater,
the low four bits of its extra-bit value are removed from the extra-bit stream
and decoded as align4 in a fourth round for just those lanes and placed in the fourth control byte. During expansion, decoding reconstructs
`(distance_ex << 4) | align4`. All other rANS lane, stripe, checksum and
history rules match version 16/17. Each v18 or v19 installation record permits
3,966 bytes of overhead including its five-byte installation header.

## Version 64 CUDA High records

Version 64 uses the version 12 layout. In shared rANS records, the first
literal of **each** nonempty literal run uses model 2, including at offset
zero. Subsequent literals use the previous byte shifted right by six.
This lets readers decode literals before resolving earlier matches.
Group spans still range from 1 to 32. Both decoder APIs support this rule.

## Adaptive FULG records in versions 35, 36, 49, and 50

The decoder also accepts experimental adaptive LZ records with up to 64 MiB of linked history. With the repeated-distance flag, versions 35 and 49 allow up to 128 KiB of raw data per record and versions 36 and 50 up to 256 KiB. Other records keep the 16 KiB bound. Bit 25 of the stored length selects the adaptive range coder. Versions 49 and 50 can use bit 26 to encode recent-distance codes before the length and allow two-byte recent matches. When that flag is set, bit 24 enables the one-byte rep0 literal prediction.

The adaptive payload uses one range stream per record. Start range at
0xffffffff and read a zero byte then a big-endian u32 code less than range.
For probability p of zero, split at (range >> 12) × p. If code is smaller,
emit zero and set range to split. Otherwise emit one and subtract split
from both code and range. While range < 2^24, shift both left eight and
append the next input byte to code. End with code zero and no bytes left.
Train p by adding (4096−p)>>5 for zero or subtracting p>>5 for one.
Initialize probabilities at 2048 except exact prediction at 3840.

Read counts and codes as six-bit MSB-first binary trees keyed by field
kind and preceding bit prefix. Reject slots above 61. Use v7 slot arithmetic,
reading side bits MSB first via separate probabilities keyed by kind,
highest-set-bit position and bit index. Kinds are literal count, ordinary
length, distance code and short repeat length. Commands follow v6 except
for the order and minimum changes above. Bit 26 requires 25, bit 24 requires 26.

Literal trees read eight bits MSB first. Context uses the previous output
byte's top three bits (zero at group start) and group position modulo 8.
With a recent distance, predict the byte that far back. While its prefix
matches, use a separate tree indexed by previous top three bits, expected
bit and current prefix. Switch to plain after a mismatch. With bit 24,
for literal index i ≥ 1 within a run and a predictor, first decode an
exact-match bit keyed by min(i−1,3) and position modulo 4. One copies
the prediction. On zero, force the last bit to differ if still matching.

## FBW versions 51, 53, 54, 55 and 56

The buffer and stream decoders accept the six-byte hexadecimal headers
`46 42 57 33 12 1a` for version 51, `46 42 57 35 12 1a` for version 53
(`max-ratio`), and `46 42 57 36 12 1a` for version 54 (`extreme`). All three
use 256 KiB entropy tiles. Version 55 uses 2 MiB tiles and starts with
`46 42 57 37 15 1c` for a 256 MiB limit. The earlier v55 header ending
in `1a` and all previous versions limit blocks to 64 MiB. Version 56
starts with `46 42 57 38 15 1e`. Only dictionary members may exceed
512 MiB of original data. They may cover up to 1 GiB with at most
640 MiB of transformed bytes. The 2 MiB tiles and checkpoint rule
are unchanged from v55. Other tile or block logs
are unsupported. Each block starts with a 32-bit raw size and member selector
(or, for versions 54 through 56, raw size, whole-member original Adler-32, reversible filter
ID, transformed length, and member selector). A zero raw size ends the stream
and must be followed immediately by EOF.

| Member offset | v51 / v53 | v54 / v55 / v56 |
| --- | --- | --- |
| 0 | u32 original size R | u32 original size R |
| 4 | u32 selector | u32 original Adler-32 |
| 8 | Body begins | u32 filter |
| 12 | — | u32 transformed size N |
| 16 | — | u32 selector |
| 20 | — | Body begins |

For the zero terminator read **only** the size word. Otherwise validate
R ≤ 2 raised to the final header byte. In v51/53 set N=R. In v54 require N=R except for filter
1, which requires R ≥ 77 and 8 ≤ N < R. Version 55 adds the two length-changing
filters 35 and 43. Version 56 also permits filters 76 and 77. All selectors, tile and checkpoint
calculations, period bounds and inner checksums below operate on **N**
bytes before inverse filtering. All body integers are u32. A nested frame
of decoded size n must consume its entire declared length and return
exactly n bytes. For selector 0xffffffff the length must be positive and
at most n + max(34,20+12×ceil(n/8192)). In versions 55 and 56 the complete member
must fit in N+24 bytes, so the nested length is at most N.

Selector `0xfffffffd` stores an Adler-32 word followed by verbatim raw bytes. Selector `0xffffffff` stores a 32-bit nested FULG payload length followed by that payload. Selector `0xfffffffe` stores a period, packed prefix length, Adler-32 of the expanded block, and either a raw prefix when both lengths match or a nested FULG prefix. Require 1 ≤ packed prefix length ≤ period ≤ min(65536,floor(N/2)). Repeat the decoded prefix to fill N, truncating the last copy as needed. Nested payloads must be FULG, not recursively nested FBW frames.

In an unchecked stream intact FBW blocks can be removed or reordered while retaining valid checksums
and a valid stream ending.

Other selectors are a primary BWT row index. Blocks shorter than 16 bytes use selector zero and omit the inverse transform; larger blocks require an index from 1 through N. Sampled inverse checkpoints follow the primary index. The checkpoint stride starts at 256 KiB and doubles until `ceil(N / stride) <= 255`; `floor((N - 1) / stride)` additional indexes are stored. All checkpoint indexes must be in 1..N. Divide N bytes into consecutive 262144-byte tiles (2097152 for v55 and v56) with a possibly shorter last tile. Each tile then has a positive packed length at most its tile size, Adler-32 of its BWT output bytes XORed with the primary index, and its payload. A packed length equal to the tile's raw length selects verbatim bytes; otherwise the payload uses reverse-MTF range coding. Version 51 uses learned linear weights in the exponent model. Version 53 uses fixed weights of one half for the byte-local estimate and one quarter each for the magnitude and trend estimates. All three estimates continue adapting. Mantissa coding is unchanged. All lengths, checkpoint indexes, tile outputs, nested output sizes, checksums, and final stream boundaries are validated.

Version 54 (`extreme`) extends version 53 with rank-conditioned adaptive
exponent/run modeling and an optional per-member reversible prefilter: `0`
(identity), `1` (1 MiB chunked LZP with 15-bit context hash, lengths 72–4096),
`2..32` (byte-plane stride transposition), or `33` (4 KiB-parallel x86-64 BCJ).
Nested FULG members in versions 54 through 56 are restricted to versions 7 and 49.

Both encoders write version 53 for `max-ratio` and version 56 for `extreme`.
Software members currently consume up to 1 MiB each (`max-ratio`) or 64 MiB each (`extreme`). The optional CUDA encoder (`FULGUR_BWT=ON`) uses
up to 64 MiB for max-ratio and 64, 128, 256, 512 or 1024 MiB for extreme.
The encoder samples free VRAM at creation and can retry an allocation
failure with smaller members down to 64 MiB. FBW decoding is portable, multi-threaded on CPU, and uses
the same `fg_decompress` and `fg_decompress_stream` APIs as FULG.

### Decoding a compressed tile in versions 51, 53 and 54

A tile resets its models. Read a u32 rank-stream byte length followed by
that stream and a run stream occupying the remainder. Each has at least
five bytes. Use the adaptive section's range decoder with independent
states, including the leading zero and exact end check. The models below
replace its probability rules. Train(p,b,s) adds (4096−p)>>s for bit zero
and subtracts p>>s for one. All divisions below round down unless stated.

Read live−1 and then exactly live distinct symbols from the rank stream, each as eight MSB-first bits with fixed
p=2048. Require live ≤ tile length. Preserve list order. While live > 1,
take head x and decode a retire bit from the rank stream (initial p=4064,
train with shift 6). Retirement sets rank to zero. Otherwise decode a
positive rank at most live−1. Reserve live−retire output bytes for later.
Decode a positive run length at most the remaining space after that
reservation from the run stream. Emit x that many times. Remove the head
and either retire it or insert it at zero-based index rank. The last live
symbol fills the remaining nonempty suffix.

Both positive fields use truncated gamma coding. Start exponent e=0.
While 2^(e+1) ≤ limit, read an exponent bit. Stop on zero, increment e on
one. Start value at 2^e. For bit positions e−1 down to 0, read the bit
only when setting it would stay within limit, otherwise assume zero without
training. All tables start at 2048 unless specified. Rank and run have
separate models. Magnitude history h[x] starts at zero and becomes min(e,3)
after the exponent. Clamp exponent bit probabilities to [32,4064].

- **51 and 53.** For exponent bit e, use probabilities A[x,e], B[h[x],e],
  C[t,e] with t the previous field magnitude bucket (initial zero). Train
  with shifts 4,5,5 respectively. In 53 mix as (2A+B+C+2)/4. Mantissa bit
  j uses (U[x,k]+V[x>>5,j]+1)/2, training both with shift 5. Start k=0
  and set k=1+bit after every position including implicit zeros.
- **51 mixer.** Instead of the fixed mix, keep weights per (x>>5,e),
  initialized to (21845,21845,21846). Put d=(A,B,C)−2048 componentwise,
  m=2048+round(dot(w,d)/65536). Use clamped m for the bit. For observed
  bit b, error=4096×(1−b)−clamp(m,0,4096). Add
  round((4d[i]−sum(d))×error/32768) to each weight, clipping to
  [−32768,131072]. Round here means floor(value+0.5).
- **54.** Replace t with a four-bit register initialized to zero. For a
  run with rank > 1 add 16 to the context index for C. After the exponent
  update t=(4t+min(e,3)) mod 16. Compute p=(2A+B+C)/4, i=p>>8, f=p mod 256.
  Select calibration row M by min(e,3)+4×(h[x]≠0), using the current bit
  index e and old history. Each row starts M[j]=256j for j=0..16. Let
  q=((256−f)M[i]+fM[i+1])/256. Use clamped (p+3q)/4. Train M[i+(f≥128)]
  with shift 6 and A,B,C with shifts 4,6,4. For mantissas start path=1.
  Read from table [min(final exponent,15), path if path<16 else 0],
  train with shift 6, then set path=2×path+bit including implicit zeros.

### Decoding a compressed tile in versions 55 and 56

Use one range decoder per tile, with the same leading zero, exact byte
consumption and final code zero as before. Decode the distinct front list
as in v53. For each run while more than one symbol remains, decode a
retirement bit. Its zero probability starts at 4095. On retirement subtract
p >> 8, otherwise add (4095 − p + 255) >> 8. A retained symbol has a
positive reinsertion rank bounded by live−1. Decode the positive length
after the rank, reserving live−retire future bytes. Reinsert or remove
the front symbol as in v53. Fill the remainder with the final symbol.

For a positive integer test >1, >2 and >4 in order, stopping at the
first false result. Distinguish 3 and 4 with one bit. Above 4, encode
floor(log2(value−3)) starting at one with continuation bits, then the
lower bits of value−3 most significant first. Skip decisions forced by
the bound. Each field has its own decision nodes. Six adaptive estimates
feed an integer log-odds mixer and two interpolated probability maps.
The exact node numbers, context functions, tables, rounding and updates
are shared in [joint.h](../src/joint.h) and frozen in the rescue reader.

### Inverse block sort and filters

Concatenate the decoded tiles. For N ≥ 16, number sorted rows 1..N
and reserve row 0 for the virtual sentinel. Assign each transformed byte
at zero-based position i its one-based stable sorted rank r (ties in
input order). Set link[r]=i+(i≥primary). Starting at primary, emit the
sorted byte at the current row then follow its link, exactly N times.
Require nonzero rows before each emission, agreement with each sampled
row at its stride boundary and final row zero.

Undo the v54, v55 or v56 filter before checking the original checksum.

- 0 copies bytes. For D=2..32 require D ≤ R. Consume input in order,
  filling output positions c,c+D,c+2D,... below R for columns c=0..D−1.
- 1 uses independent 1 MiB output chunks. Clear 32768 saved positions to
  zero per chunk. A byte other than 242 is literal. After 242 read u16
  length, zero meaning literal 242. Otherwise require 72..4096 fitting
  the chunk and a nonzero saved position. At chunk position i ≥ 4, form
  big-endian u32 c from the preceding four output bytes. The slot is
  (c XOR (c>>15) XOR (c>>3)) AND 32767. Copy forward from the position
  saved before this token, permitting overlap. Update the slot to i before
  **each** emitted byte with i ≥ 4, including inside matches. Consume N exactly.
- 33 uses the following inverse BCJ procedure with member-relative offsets.
  FULG uses the same procedure with linked-history offsets and keeps
  filtered bytes in match history until the chain is complete.

Versions 55 and 56 also allow the following IDs. Consume all N bytes and emit
exactly R bytes. Except for 35 and 43 these filters preserve length.

- 35 requires 10 ≤ N < R. Read the escape byte, then follow filter 1
  with 2 MiB chunks, lengths 32..65535 and five preceding bytes. Hash
  them in order with h=257h+byte starting at zero. Use the high 17 bits
  of h×2654435761, with all arithmetic modulo 2³².
- 36 reads aligned little-endian words. For B and BL instructions
  (word AND 0x7c000000 equals 0x14000000) subtract the zero-based word
  position from the low 26 bits modulo 2²⁶. Leave trailing bytes alone.
- 37 and 38 deinterleave bit planes of 2- and 4-byte words respectively.
  For each bit in little-endian order, read one byte per group of eight
  words, low bit first. Copy any tail shorter than eight words verbatim.
  BF16 and FP16 use the same bit permutation.
- 39..42 restore 1, 2, 4 or 8 interleaved PCM16 channels. Combine the
  first floor(N/2) low bytes with the following high bytes, then sum
  differences modulo 65536 per channel, resetting to zero every 256 KiB
  of output. Copy an odd final byte verbatim.
- 43 uses the same predictor as 35 with 8 MiB chunks.
- 44..75 add the decoded byte at distance ID−43 modulo 256. Use zero
  before the start of the member. Require R greater than the distance.

Version 56 alone adds filter 76. It follows filter 43 exactly, including
10 ≤ N < R, the explicit escape byte, 8 MiB resets and order-five hash.
Accept nonzero lengths in 16..65535 instead of 32..65535. A match cannot
cross a reset boundary or the end of the output.

### Member dictionary (version 56, filter 77)

Require 6 ≤ N < R, N ≤ 640 MiB and R ≤ 32 × (N − 5). Read a u16 count
in 1..19760. Each entry consists of a u8 length in 2..32 followed by
that many literal bytes. Index entries from zero in wire order.
The remaining bytes are codes. Read the first byte C of each code.

| C | Operation |
| --- | --- |
| 0..127 | Emit C |
| 128..175 | Expand entry C − 128 |
| 176..252 | Read byte B and expand entry 48 + 256 × (C − 176) + B |
| 253 | Title-case modifier: read the next dictionary code (128..252), require its first byte to be in `a..z`, and emit it with the first byte uppercased |
| 254 | Upper-case modifier: read the next dictionary code (128..252) and emit it with every ASCII `a..z` byte uppercased |
| 255 | Read byte B in 128..255 and emit B |

Reject truncated entries or codes, modifiers not followed by a dictionary code,
invalid title-case targets, out-of-range indices and output overruns. Copy each
referenced entry without interpreting its contents as further codes. Consume
all N bytes and produce exactly R. No dictionary state survives a member boundary.

The encoder samples up to 256 KiB from each of 64 word-aligned regions, counts
case-folded ASCII letter runs (leaving spaces separate so the block sort
preserves word boundaries), and ranks repeated tokens by estimated byte
savings. It assigns the 48 highest-scoring words one-byte codes, up to 19,712
further words (length ≥ 3) two-byte codes, and sorts each width in reverse
lexicographical order so words sharing suffixes cluster in the block sort.
The complete table goes through the block sort with the codes.
Selection and training are encoder choices. A reader needs only the
member bytes.

### Inverse x86 BCJ

Reset mask=0 and previous=−5 per 4096-byte chunk. Scan i from zero while
five bytes fit. Skip non-E8/E9 bytes. For a candidate let d=i−previous,
then previous=i. Set mask=0 if d>3, otherwise (mask<<(d−1)) AND 7.
Let k=(0x33332210>>(4×mask)) AND 3. Reject this candidate if mask is
nonzero and either bit mask of 0x17 is clear or byte i+4−k is 00 or FF.
Also reject if byte i+4 is neither 00 nor FF. On rejection set
mask=(2×mask+1) AND 7 and advance one.

Otherwise load little-endian u32 src at i+1. Compute dst=src−(chunk base+i+5)
modulo 2^32. If mask is nonzero and byte 3−k of dst (low byte numbered
zero) equals 00 or FF, replace src with dst XOR (2^(32−8k)−1) and repeat
the subtraction and check. Store the low three bytes of dst little-endian
followed by FF if bit 24 is set, else 00. Advance five bytes.
