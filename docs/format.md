# Fulgur format, experimental versions 1–3

All fixed-width fields are unsigned and little-endian. The stream starts with four magic bytes `46 55 4c 47` followed by a 32-bit version number. The current encoder writes version 3. The decoder also accepts versions 1 and 2.

Every following record starts with three 32-bit fields in order: uncompressed byte count, payload byte count, Adler-32 of the reconstructed bytes. An all-zero record ends the stream. EOF must immediately follow that record. Any other zero-sized record is invalid. An empty stream is 20 bytes.

A data record represents 1 to 16,384 bytes. If payload size equals the uncompressed size, its payload is verbatim. A smaller nonzero payload is a sequence of LZ commands. Every command begins with the literal count, followed by exactly that many literal bytes. If that fills the record output, the payload must end. Otherwise a match-length field and a backward-distance field follow, in that order. The match length is the field value plus four. Distance is measured from the current output position within the record and must be positive and within already produced bytes. Copies advance one byte at a time in ascending index order, allowing the source and destination to overlap. A match may fill the record, in which case the payload must end. Records have no external dictionary.

Command numbers are canonical unsigned base-128 integers, least-significant seven bits first, with continuation in the high bit. Literal counts, match lengths and distances in versions 1 and 2 are bounded by the record size. Adler-32 uses its standard modulus 65,521 and starts with A=1, B=0. The checksum word is B shifted left 16 bits OR A.

The checksum checks reconstructed record bytes. Omission or reordering of intact records is outside this checksum's coverage. Decoder resource use is bounded by the maximum record size. No file path, timestamp, directory structure, or ACL is stored.

## Version 2 entropy records

Bit 31 of the payload count marks a byte rANS payload. Bits 0–30 hold the stored payload size. If bit 31 is clear, the record follows the version 1 rules. The marker is invalid on the terminating record.

The payload holds an unsigned 16-bit intermediate byte count, 256 variable-length frequencies in symbol order, sixteen unsigned 16-bit stream sizes, and sixteen streams in ascending index order. Frequencies sum to 1,024. The intermediate count must exceed the stored payload size and be at most the record's raw size. Intermediate bytes follow the original literal/LZ rules, including the verbatim convention when the intermediate count equals the raw count.

Each rANS stream covers intermediate offsets `floor(i*n/16)` through `floor((i+1)*n/16)-1`. It begins with an unsigned 32-bit decoder state in the range `[2^23, 2^31)`. The low ten bits select a symbol in the cumulative frequency table. The next state is `frequency*(state >> 10) + slot - symbol_start`. Append renormalization bytes to the low end while the state is below `2^23`. The decoder must consume the entire stream and end at `2^23`.

## Version 3 linked history

Bit 30 of the payload count marks a linked record. Bits 0–29 hold the stored payload size, and bit 31 retains its entropy meaning. An unlinked record begins a new group. Linked records carry forward the history from the current group, even when their data is stored verbatim. A group begins with an unlinked data record and contains at most 262,144 reconstructed bytes. A linked first record or linked terminating record is invalid. Backward distance cannot exceed the preceding bytes in the group plus the bytes already produced in the record. Distance uses up to three base-128 bytes. A streaming decoder retains one group and needs no earlier data.
