#pragma once
#include "internal.h"

namespace fg::fbw::lz {
// Nested adaptive LZ encoder behind the FBW LZ and periodic members. It writes
// FULG version 49 streams.
struct LzEncoder;

fg_status create(LzEncoder **encoder, int device);
void destroy(LzEncoder *encoder);

// Frames a FULG version 49 stream with independent 64 MiB groups.
// A failed call leaves *written at zero. dst needs fg_compress_bound(size) bytes.
fg_status compress(LzEncoder *encoder, const byte *src, size_t size, byte *dst,
                   size_t capacity, size_t *written);
}
