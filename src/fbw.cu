#include "internal.h"

#define BWT_TILE_LOG 18
#define BWT_BLOCK_LOG 26
#define BWT_HYBRID_SELECT 1
#define BWT_OVERLAP_LZ 1
#include "fbw_encoder.h"
#include "extreme.h"

namespace fg::fbw {
fg_status create_encoder(Encoder **encoder, int device) {
    *encoder = nullptr;
    auto *context = new (std::nothrow) Encoder;
    if (!context) return FG_NO_MEMORY;
    const auto result = context->init_status(device);
    if (result != FG_OK) {
        delete context;
        return result;
    }
    *encoder = context;
    return FG_OK;
}

void destroy_encoder(Encoder *encoder) {
    delete encoder;
}

fg_status encode_member(Encoder *encoder, bool extreme, const byte *src, unsigned size, byte *dst,
                        size_t capacity, unsigned *written) {
    encoder->extreme = extreme;
    if (extreme) {
        *written = 0;
        if (!size) return FG_OK;
        return fg::extreme::member(src, size, dst, capacity, *written,
            [encoder](const byte *p, unsigned n, byte *out, size_t room, unsigned &count) {
                return encoder->compress_member(p, n, out, room, &count);
            });
    }
    return encoder->compress_member(src, size, dst, capacity, written);
}
}
