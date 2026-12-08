# Fulgur formats

## Directory archive envelope

`FGAR` version 1 starts with eight bytes `46 47 41 52 01 00 00 00`. The
remaining bytes are exactly one FULG or FBW stream whose uncompressed contents
are a standard tar/PAX archive. The archive-capable CLI validates both layers.
The library's ordinary stream decoder begins at byte eight. A tar reader can
consume the decoded bytes directly.

The writer emits only regular files and directories with relative UTF-8
paths. Extraction stages entries in a new sibling directory and publishes
that directory after both streams verify. It rejects absolute or traversing
paths, link and special-file entries, sparse members, and existing output
directories. File modification times and portable permission bits travel
with tar metadata. Ownership and privilege-changing permissions are omitted.

## FULG stream

All fixed-width fields are unsigned and little-endian. The stream starts with four magic bytes `46 55 4c 47` followed by a 32-bit version number. The current encoder writes version 7. The decoder also accepts versions 1–6.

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

## Adaptive FULG records in versions 35, 36, 49, and 50

The decoder also accepts experimental adaptive LZ records with up to 64 MiB of linked history. With the repeated-distance flag, versions 35 and 49 allow up to 128 KiB of raw data per record and versions 36 and 50 up to 256 KiB. Other records keep the 16 KiB bound. Bit 25 of the stored length selects the adaptive range coder. Versions 49 and 50 can use bit 26 to encode recent-distance codes before the length and allow two-byte recent matches. When that flag is set, bit 24 enables the one-byte rep0 literal prediction. The encoder still writes FULG version 7 by default.

## FBW versions 51 and 53

The buffer and stream decoders accept the six-byte hexadecimal headers `46 42 57 33 12 1a` for version 51 and `46 42 57 35 12 1a` for version 53. Both use 256 KiB entropy tiles and at most 64 MiB per block. Other tile or block logs are unsupported. Each block starts with a 32-bit raw size and member selector. A zero raw size ends the stream and must be followed immediately by EOF.

Selector `0xfffffffd` stores an Adler-32 word followed by verbatim raw bytes. Selector `0xffffffff` stores a 32-bit nested FULG payload length followed by that payload. Selector `0xfffffffe` stores a period, packed prefix length, Adler-32 of the expanded block, and either a raw prefix when both lengths match or a nested FULG prefix. Periods are nonzero, at most 65,536 bytes, and at most half the block. Nested payloads must be FULG, not recursively nested FBW frames.

Other selectors are a primary BWT row index. Blocks shorter than 16 bytes use selector zero and omit the inverse transform; larger blocks require an index from 1 through the raw size. Sampled inverse checkpoints follow the primary index. The checkpoint stride starts at 256 KiB and doubles until `ceil(raw / stride) <= 255`; `floor((raw - 1) / stride)` additional indexes are stored. Each tile then has a packed length, Adler-32 of its transformed bytes XORed with the primary index, and its payload. A packed length equal to the tile's raw length selects verbatim bytes; otherwise the payload uses reverse-MTF range coding. Version 51 uses learned linear weights in the exponent model. Version 53 uses fixed weights of one half for the byte-local estimate and one quarter each for the magnitude and trend estimates. All three estimates continue adapting. Mantissa coding is unchanged. All lengths, checkpoint indexes, tile outputs, nested output sizes, checksums, and final stream boundaries are validated.

Both encoders write version 53 for `max-ratio`. Software members currently consume up to 1 MiB each. The optional CUDA encoder can use larger members. FBW decoding is CPU-only and uses the same `fg_decompress` and `fg_decompress_stream` APIs as FULG.
