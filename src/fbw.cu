#include "internal.h"

#define BWT_TILE_LOG 18
#define BWT_BLOCK_LOG 30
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

fg_status trim_encoder(Encoder *encoder) {
    return encoder ? encoder->trim() : FG_OK;
}

void destroy_encoder(Encoder *encoder) {
    delete encoder;
}

fg_status encode_member(Encoder *encoder, bool extreme, const byte *src, unsigned size, byte *dst,
                        size_t capacity, unsigned *written) {
    encoder->extreme = extreme;
    if (!extreme) return encoder->compress_member(src, size, dst, capacity, written);

    *written = 0;
    const auto encode = [encoder](const byte *p, unsigned n, byte *out, size_t room, unsigned &count) {
        return encoder->compress_member(p, n, out, room, &count);
    };
    // The free-memory sample at creation can become stale. Each failed
    // transform is still private. Retry the same input at a smaller limit
    // and publish a byte count only after the entire chunk succeeds.
    unsigned limit = block_size, total = 0;
    while (size) {
        const unsigned n = std::min(size, limit);
        unsigned used = 0;
        const auto status = fg::extreme::member(src, n, dst + total, capacity - total, used, encode);
        if ((status == FG_NO_MEMORY || status == FG_UNSUPPORTED) && n > fbw_block_size) {
            do limit /= 2; while (limit >= n);
            continue;
        }
        if (status != FG_OK) return status;
        total += used;
        src += n;
        size -= n;
    }
    *written = total;
    return FG_OK;
}
}
