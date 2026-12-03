# Fulgur format, experimental version 1

All 32-bit fields are unsigned and little-endian. The stream starts with eight bytes `46 55 4c 47 01 00 00 00` in hexadecimal. Bytes 4–7 identify version 1.

Every following record starts with three 32-bit fields in order: uncompressed byte count, payload byte count, Adler-32 of the reconstructed bytes. An all-zero record ends the stream. EOF must immediately follow that record. Any other zero-sized record is invalid. An empty stream is 20 bytes.

A data record represents 1 to 16,384 bytes. If payload size equals the uncompressed size, its payload is verbatim. A smaller nonzero payload is a sequence of LZ commands. Every command begins with the literal count, followed by exactly that many literal bytes. If that fills the record output, the payload must end. Otherwise a match-length field and a backward-distance field follow, in that order. The match length is the field value plus four. Distance is measured from the current output position within the record and must be positive and within already produced bytes. Copies advance one byte at a time in ascending index order, allowing the source and destination to overlap. A match may fill the record, in which case the payload must end. Records have no external dictionary.

Command numbers are canonical unsigned base-128 integers, least-significant seven bits first, with continuation in the high bit. At most two bytes are needed and values above 16,384 are invalid. Adler-32 uses its standard modulus 65,521 and starts with A=1, B=0. The checksum word is B shifted left 16 bits OR A.

The checksum checks reconstructed record bytes. Version 1 has no stream-level checksum or record-order authentication, so omission or reordering of intact records is outside this checksum's coverage. Decoder resource use is bounded by the maximum record size. No file path, timestamp, directory structure, or ACL is stored.
