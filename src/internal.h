#pragma once
#include "fulgur.h"

namespace fg {
using byte = uint8_t;
constexpr unsigned min_tile = 8192;
constexpr unsigned max_tile = 16384;
constexpr unsigned batch = 8 << 20;
constexpr unsigned record = 12;
constexpr byte magic[] = {'F', 'U', 'L', 'G', 1, 0, 0, 0};
constexpr byte end[record] = {};
constexpr unsigned tile_size(fg_preset preset) {
    return preset == FG_FAST ? min_tile : max_tile;
}

#ifdef FG_CUDA
fg_status gpu_create(fg_encoder **encoder, fg_preset preset, int device);
void gpu_destroy(fg_encoder *encoder);
fg_status gpu_compress(fg_encoder *encoder, const byte *src, unsigned size,
                       byte *dst, size_t capacity, unsigned *written);
#endif
}
