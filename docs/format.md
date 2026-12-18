# The .fg format

The CLI uses `.fg` for a compressed byte stream and `.tar.fg` for a
directory archive. A directory archive wraps a compressed tar stream.
An optional integrity envelope covers an entire compressed stream.
For commands and restore behavior, see the [CLI guide](usage.md).

| Marker | What follows |
| --- | --- |
| `FGAR` | Directory archive containing a compressed tar stream |
| `FGIC` | A compressed stream with a whole-stream checksum |
| `FULG` | A block stream with versioned records |
| `FBW3`, `FBW5`, or `FBW6` | A block-sort stream (`max-ratio` / `extreme`). See [FBW framing](#fbw-versions-51-53-and-54) for the full markers. |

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

All fixed-width fields are unsigned and little-endian. The stream starts with four magic bytes `46 55 4c 47` followed by a 32-bit version number. The Balanced preset writes version 7. The decoder also accepts versions 1–6.

Every following record starts with three 32-bit fields in order: uncompressed byte count, payload byte count, Adler-32 of the reconstructed bytes. An all-zero record ends the stream. EOF must immediately follow that record. Any other zero-sized record is invalid. An empty stream is 20 bytes.

A data record represents 1 to 16,384 bytes. If payload size equals the uncompressed size, its payload is verbatim. A smaller nonzero payload is a sequence of LZ commands. Every command begins with the literal count, followed by exactly that many literal bytes. If that fills the record output, the payload must end. Otherwise a match-length field and a backward-distance field follow, in that order. The match length is the field value plus four. Distance is measured from the current output position within the record and must be positive and within already produced bytes. Copies advance one byte at a time in ascending index order, allowing the source and destination to overlap. A match may fill the record, in which case the payload must end. Records have no external dictionary.

Command numbers are canonical unsigned base-128 integers, least-significant seven bits first, with continuation in the high bit. Literal counts, match lengths and distances in versions 1 and 2 are bounded by the record size. Adler-32 uses its standard modulus 65,521 and starts with A=1, B=0. The checksum word is B shifted left 16 bits OR A.

The checksum checks reconstructed record bytes. Omission or reordering of intact records is outside this checksum's coverage. Decoder resource use is bounded by the maximum record size. No file path, timestamp, directory structure, or ACL is stored.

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

Bit 27 enables control slots and requires both entropy and split markers. The payload starts with 16-bit counts for total rANS symbols and literal bytes, followed by a 32-bit count of side-stream bits. The total symbol count is below the raw record size. The control region contains at least three symbols, with count congruent to zero or one modulo three.

Four sparse tables follow for literals, literal counts, match lengths minus four, and distance codes. The literal table has a 32-byte bitmap. Each control table has an eight-byte bitmap and permits symbols 0 through 63. Frequencies and the sixteen rANS streams follow the version 4 rules. The slot model at decoded symbol position `p` in the control region is `1 + (total_symbols - 1 - p) % 3`, where model zero describes literals. Consume control slots in reverse symbol order.

Slots 0 through 15 directly represent their own value. A larger slot represents a value whose highest set bit is at zero-based position `m = 4 + (slot - 16) / 2`. Its leading two bits represent `2 + (slot % 2)`, followed by `m - 1` side-stream bits. The side stream follows the rANS streams and is read in field order, lowest bit first within each byte. Its final unused bits are zero. The decoder consumes exactly the declared number of side-stream bits and applies all original field and history bounds.

## Version 10 contextual entropy groups

Both decoder APIs read v10. The default software High writer emits it
for an input of at most 8 MiB. Version 10 shares the ordinary v7 records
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

Each member begins with its side-bit count. Four rANS lanes follow in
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

## Version 12 CUDA High records

Both decoder APIs accept version 12 streams with striped shared rANS
records, direct rANS, structured entropy and legacy records.

Bit 21 marks a striped shared rANS record, and bit 20 marks a table
installation on such a record. A three-byte installation header gives the
group span (1–32 records), the set of seven present models and the subset
encoded as 32-byte symbol bitmaps. Other present tables store a symbol
count minus one followed by ascending symbols and their frequencies.
Frequencies are canonical base-128 integers and sum to 4,096 per model.
The four literal models use the preceding literal or matched byte within
the record, shifted right by six bits. At output offset zero, use model zero.
The remaining three models describe literal counts, match lengths minus
four and recent-distance codes.

Three unsigned 16-bit lengths precede the four rANS byte streams, each
of which starts with its state. Symbols use stripes in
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

The CPU and CUDA buffer and stream decoders accept version 16 streams.

Version 16 groups LZ super-blocks of up to 256 KiB (`16 × 16 KiB` tiles) with
shared 12-bit rANS frequency tables spanning up to 2 super-blocks (512 KiB).
Each compressed super-block starts with a 16-byte header (`num_lits`, `num_seqs`,
`extra_bytes`, `tile_count`, `lit_groups`, `ctrl_groups`, and reserved byte 0),
a per-tile directory (`seq_count`, `lit_count`, and byte-aligned `extra_offset`
starting at 0), warp-interleaved 16-bit rANS literal and control planes (4 literal
contexts `prev >> 6` where the first literal of each run uses model 2 for
match-independent decode, plus 2-bucket literal-length and match-length slots and
8-bucket distance slots), and byte-aligned packed extra bits.

Version 16 also shares independent verbatim (up to 256 KiB, optionally linked
across super-blocks), structured entropy, and parallel direct rANS records,
including reversible 3-channel RGB-delta transform (`tr == 7`: `(R-G, G, B-G)`
followed by horizontal delta-3 across 3 models and warp-interleaved streams).
All records retain Adler-32 checksums and the 12-byte all-zero terminator.

## Version 17 WPPE and 4 KiB-parallel x86 BCJ records

The CPU and CUDA buffer and stream decoders accept version 17 streams.
CUDA `balanced` writes version 17 by default and CUDA `high` writes version 18
with the additional extension below. Older readers return `FG_UNSUPPORTED`.

Version 17 extends version 16 with two GPU-native features:

- **128-lane Warp-Parallel Periodic rANS (`WPPE`):** Inside a `direct_rans`
  record (bit 23), setting bit 7 (`0x80`) of payload byte 0 selects WPPE. Byte 0
  encodes transform (`bits 0–1`: `0` raw, `1` `delta-P`, `2` `xor-P`), model count
  minus one (`bits 2–3`, `1..4` models), warp group log (`bits 4–5`, `G ∈ {1,2,4,8}`
  groups of 32 lanes), and `has_bypass` (`bit 6`). Byte 1 stores `period - 1`
  (`P ∈ [2, 64]`). A power-of-2 bitpacked column map assigns each column to a
  model (`1..models`) or verbatim bypass (`0`), followed by `models` 12-bit rANS
  tables, `G` 16-bit group word counts, verbatim `prefix` / raw `bypass` / `tail`
  bytes, and `G` warp-interleaved 32-lane 16-bit rANS streams over the coded
  columns. When `tr ∈ {1, 2}`, the inverse prefix scan runs exclusively across
  coded columns, leaving verbatim bypass bytes untouched.
- **Auto-gated 4 KiB-parallel exact XZ x86-64 BCJ:** Bit 0 (`0x01`) of reserved
  byte 15 in the version 16 super-block header marks an exact 7-Zip/XZ `prev_mask`
  x86 `E8`/`E9` BCJ-filtered super-block. Each 4 KiB chunk (`64` chunks per
  256 KiB super-block) applies the bijection independently with
  `base_offset = history_offset + chunk_offset`, unifying call targets across
  the full 8 MiB linked window while enabling massively parallel GPU forward and
  inverse execution. Within any linked history batch, either all super-blocks
  carry bit 0 (allowing raw-literal BCJ super-blocks up to `raw + 144` bytes when
  incompressible) or none do; mixed linked batches are rejected with `FG_BAD_DATA`.
  Record Adler-32 checksums always verify the original unfiltered bytes.

## Version 18 match length 3 and conditional sequence entropy

The CPU and CUDA buffer and stream decoders accept version 18 streams. CUDA
`high` writes version 18 by default; Fast and Balanced keep versions 7 and 17.
Version 18 keeps the version 16 super-block layout and version 17 flags plus
two extension bits in reserved super-block header byte 15:

- **Bit 1 (`0x02`) selects a minimum match length of 3** instead of 4. Tile
  sequence counts and literal bounds are validated against the same minimum.
  A 16 KiB tile holds at most 5,461 sequences and a 256 KiB super-block at
  most 87,381.
- **Bit 2 (`0x04`) selects conditional sequence entropy.** The group table
  installation header grows from three to five bytes: group span, 16-bit
  present-model mask, and 16-bit dense-bitmap mask. Twelve models are
  available: four literal models (alpha 256), literal-count model 4 (alpha
  40), match-length models 5–6 conditioned on whether the literal count slot
  is nonzero (alpha 40), distance models 7–10 conditioned on
  `min(match_length_slot, 3)` (alpha 176), and model 11 for the low four bits
  of a distance extra-bit value (alpha 16). Tables use the version 12
  serialization; dense symbol bitmaps are 32 bytes for literals, 5 bytes for
  models 4–6, 22 bytes for models 7–10, and 2 bytes for model 11.

When bit 2 is clear inside a version 18 stream, super-blocks use the version
16 three control models with the version 18 minimum-match flag. When bit 2 is
set, each sequence stores literal-count, match-length and distance slots in the
first three bytes of its control word. If the distance slot is 43 or greater,
the low four bits of its extra-bit value are removed from the extra-bit stream
and stored as align4 in the fourth control byte; decoding reconstructs
`(distance_ex << 4) | align4`. All other rANS lane, stripe, checksum and
history rules match version 16/17. The 12-model group table occupies at most
3,966 bytes including its five-byte header.

## Version 64 CUDA High records

Version 64 uses the version 12 layout. In shared rANS records, the first
literal of **each** nonempty literal run uses model 2, including at offset
zero. Subsequent literals use the previous byte shifted right by six.
This lets readers decode literals before resolving earlier matches.
Group spans still range from 1 to 32. Both decoder APIs support this rule.

CUDA High buffer compression selects version 64 for inputs from 1 MiB
up to but excluding 16 MiB when at least one shared table is installed.
Streaming and device encoders continue to write version 12. Older readers
without version 64 support return `FG_UNSUPPORTED`.

## Adaptive FULG records in versions 35, 36, 49, and 50

The decoder also accepts experimental adaptive LZ records with up to 64 MiB of linked history. With the repeated-distance flag, versions 35 and 49 allow up to 128 KiB of raw data per record and versions 36 and 50 up to 256 KiB. Other records keep the 16 KiB bound. Bit 25 of the stored length selects the adaptive range coder. Versions 49 and 50 can use bit 26 to encode recent-distance codes before the length and allow two-byte recent matches. When that flag is set, bit 24 enables the one-byte rep0 literal prediction. The encoder still writes FULG version 7 by default.

## FBW versions 51, 53, and 54

The buffer and stream decoders accept the six-byte hexadecimal headers
`46 42 57 33 12 1a` for version 51, `46 42 57 35 12 1a` for version 53
(`max-ratio`), and `46 42 57 36 12 1a` for version 54 (`extreme`). All three
use 256 KiB entropy tiles and at most 64 MiB per block. Other tile or block logs
are unsupported. Each block starts with a 32-bit raw size and member selector
(or, for version 54, raw size, whole-member original Adler-32, reversible filter
ID, transformed length, and member selector). A zero raw size ends the stream
and must be followed immediately by EOF.

Selector `0xfffffffd` stores an Adler-32 word followed by verbatim raw bytes. Selector `0xffffffff` stores a 32-bit nested FULG payload length followed by that payload. Selector `0xfffffffe` stores a period, packed prefix length, Adler-32 of the expanded block, and either a raw prefix when both lengths match or a nested FULG prefix. Periods are nonzero, at most 65,536 bytes, and at most half the block. Nested payloads must be FULG, not recursively nested FBW frames.

Intact FBW blocks can be removed or reordered while retaining valid checksums
and a valid stream ending.

Other selectors are a primary BWT row index. Blocks shorter than 16 bytes use selector zero and omit the inverse transform; larger blocks require an index from 1 through the raw size. Sampled inverse checkpoints follow the primary index. The checkpoint stride starts at 256 KiB and doubles until `ceil(raw / stride) <= 255`; `floor((raw - 1) / stride)` additional indexes are stored. Each tile then has a packed length, Adler-32 of its transformed bytes XORed with the primary index, and its payload. A packed length equal to the tile's raw length selects verbatim bytes; otherwise the payload uses reverse-MTF range coding. Version 51 uses learned linear weights in the exponent model. Version 53 uses fixed weights of one half for the byte-local estimate and one quarter each for the magnitude and trend estimates. All three estimates continue adapting. Mantissa coding is unchanged. All lengths, checkpoint indexes, tile outputs, nested output sizes, checksums, and final stream boundaries are validated.

Version 54 (`extreme`) extends version 53 with rank-conditioned adaptive
exponent/run modeling and an optional per-member reversible prefilter: `0`
(identity), `1` (1 MiB chunked LZP with 15-bit context hash, lengths 72–4096),
`2..32` (byte-plane stride transposition), or `33` (4 KiB-parallel x86-64 BCJ).
Nested FULG members in version 54 are restricted to versions 7 and 49.

Both encoders write version 53 for `max-ratio` and version 54 for `extreme`.
Software members currently consume up to 1 MiB each (`max-ratio`) or bounded
software members (`extreme`). The optional CUDA encoder (`FULGUR_BWT=ON`) uses
up to 64 MiB members. FBW decoding is portable, multi-threaded on CPU, and uses
the same `fg_decompress` and `fg_decompress_stream` APIs as FULG.
