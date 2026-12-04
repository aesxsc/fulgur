#pragma once
#include "fulgur.h"

namespace fg {
using byte = uint8_t;
constexpr unsigned min_tile = 8192;
constexpr unsigned max_tile = 16384;
constexpr unsigned batch = 8 << 20;
constexpr unsigned record = 12;
constexpr unsigned group_size = 1 << 20;
constexpr byte magic[] = {'F', 'U', 'L', 'G', 4, 0, 0, 0};
constexpr byte end[record] = {};
constexpr unsigned entropy_flag = 1u << 31;
constexpr unsigned linked_flag = 1u << 30;
constexpr unsigned repeat_flag = 1u << 29;
constexpr unsigned split_flag = 1u << 28;
constexpr unsigned ans_lanes = 16;
constexpr unsigned ans_bits = 10;
constexpr unsigned ans_scale = 1u << ans_bits;
constexpr unsigned ans_lower = 1u << 23;
constexpr unsigned tile_size(fg_preset preset) {
    return preset == FG_FAST ? min_tile : max_tile;
}

#ifdef FG_CUDA
fg_status gpu_create(fg_encoder **encoder, fg_preset preset, int device);
void gpu_destroy(fg_encoder *encoder);
fg_status gpu_compress(fg_encoder *encoder, const byte *src, unsigned size,
                       byte *dst, size_t capacity, unsigned *written);
#ifdef FG_BENCHMARK
struct gpu_metrics {
    double encode_ms = 0, compact_ms = 0;
    size_t device_bytes = 0, pinned_bytes = 0;
};
fg_status gpu_measure(fg_encoder *encoder, gpu_metrics *metrics);
#endif
#endif
}
