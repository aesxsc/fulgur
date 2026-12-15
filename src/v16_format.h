#pragma once
#include "internal.h"

namespace fg::v16 {

#ifdef __CUDACC__
#define FG_HD __host__ __device__ __forceinline__
#else
#define FG_HD inline
#endif

// Wire-format constants (frozen for FULG v16; v17 extends v16 with WPPE and optional 64K BCJ).
constexpr unsigned version = 16u;
constexpr unsigned version_v17 = 17u;
constexpr byte magic_v16[] = {'F', 'U', 'L', 'G', version, 0, 0, 0};
constexpr byte magic_v17[] = {'F', 'U', 'L', 'G', version_v17, 0, 0, 0};

FG_HD bool is_v16_like(unsigned v) { return v == version || v == version_v17; }
FG_HD bool is_v17(unsigned v) { return v == version_v17; }

// FULG v17 extension flags:
constexpr unsigned sb_flag_bcj_x86 = 1u;     // bit 0 of v16 SB header reserved byte p[15]
constexpr unsigned wppe_flag = 1u << 7;      // bit 7 of direct_rans mode byte
constexpr unsigned wppe_max_period = 64u;
constexpr unsigned wppe_max_models = 4u;

constexpr unsigned wire_tile_bytes = 16384u;
constexpr unsigned sb_tiles = 16u;
constexpr unsigned sb_bytes = sb_tiles * wire_tile_bytes;   // 262,144 bytes
constexpr unsigned group_sbs = 2u;                          // encoder default: 2 SBs per shared table group
constexpr unsigned max_sbs_per_batch = 32u;                 // 8 MiB / 256 KiB
constexpr unsigned max_groups_per_batch = max_sbs_per_batch;

static_assert(wire_tile_bytes == fg::max_tile, "v16 wire tile size must match implementation");
static_assert(sb_tiles == fg::superblock_tiles && sb_bytes == fg::superblock_size,
              "v16 wire superblock size must match implementation");
static_assert(max_sbs_per_batch == fg::batch / sb_bytes, "v16 wire batch SB count must match");

constexpr unsigned num_lit_models = 4u;
constexpr unsigned model_ll = 4u;
constexpr unsigned model_ml = 5u;
constexpr unsigned model_dist = 6u;
constexpr unsigned num_models = 7u;

constexpr unsigned alpha_lit = 256u;
constexpr unsigned alpha_ll = 40u;
constexpr unsigned alpha_ml = 40u;
constexpr unsigned alpha_dist = 176u; // 0..2 rep, 3..18 direct (1..16), 19..170 = 8 buckets/oct up to 8 MiB

constexpr unsigned max_seqs_per_tile = wire_tile_bytes / 4u; // 4096
constexpr unsigned max_seqs_per_sb = sb_bytes / 4u;          // 65536
constexpr unsigned max_groups_per_stream = 4u;            // 1, 2, or 4 warps per stream
constexpr unsigned sb_header_bytes = 16u;
constexpr unsigned tile_dir_bytes = 8u;
constexpr unsigned max_table_bytes = 3u + num_lit_models * (32u + 2u * 256u) +
                                     2u * (5u + 2u * 40u) + (22u + 2u * 176u);

FG_HD unsigned model_alphabet(unsigned m) {
    if (m < num_lit_models) return alpha_lit;
    if (m == model_dist) return alpha_dist;
    return alpha_ll;
}

FG_HD unsigned floor_log2(unsigned x) {
#ifdef __CUDA_ARCH__
    return 31u - unsigned(__clz(x));
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanReverse(&idx, x);
    return unsigned(idx);
#else
    return 31u - unsigned(__builtin_clz(x));
#endif
}

// 2-bucket-per-octave slot encoding for LL (0..16384) and ML-4 (0..16380).
// Max slot for 16384: m=14 -> 16 + 2*10 + 0 = 36 (< 40).
FG_HD void encode_ll_ml(unsigned x, unsigned &slot, unsigned &tail, unsigned &nbits) {
    if (x < 16u) {
        slot = x;
        tail = 0u;
        nbits = 0u;
        return;
    }
    const unsigned m = floor_log2(x);
    nbits = m - 1u;
    slot = 16u + 2u * (m - 4u) + ((x >> nbits) & 1u);
    tail = x & ((1u << nbits) - 1u);
}

FG_HD bool decode_ll_ml(unsigned slot, unsigned &base, unsigned &nbits) {
    if (slot < 16u) {
        base = slot;
        nbits = 0u;
        return true;
    }
    if (slot >= 38u) return false;
    const unsigned k = slot - 16u;
    nbits = 3u + (k >> 1);
    base = (2u + (k & 1u)) << nbits;
    return true;
}

// 8-bucket-per-octave slot encoding for recent_distances code:
//   code 0, 1, 2 -> rep0, rep1, rep2 (0 extra bits)
//   code 3..18   -> explicit distance 1..16 (x = code-3 in 0..15, 0 extra bits)
//   code >= 19   -> x = code-3 >= 16: m = floor_log2(x) in 4..22, nbits = m-3 in 1..19,
//                   slot = 19 + 8*(m-4) + ((x >> nbits) & 7) in 19..170 (< 176).
FG_HD void encode_dist(unsigned code, unsigned &slot, unsigned &tail, unsigned &nbits) {
    if (code < 19u) {
        slot = code;
        tail = 0u;
        nbits = 0u;
        return;
    }
    const unsigned x = code - 3u;
    const unsigned m = floor_log2(x);
    nbits = m - 3u;
    slot = 19u + 8u * (m - 4u) + ((x >> nbits) & 7u);
    tail = x & ((1u << nbits) - 1u);
}

FG_HD bool decode_dist(unsigned slot, unsigned &base_code, unsigned &nbits) {
    if (slot < 19u) {
        base_code = slot;
        nbits = 0u;
        return true;
    }
    if (slot >= 171u) return false;
    const unsigned k = slot - 19u;
    nbits = 1u + (k >> 3);
    const unsigned x_base = (8u + (k & 7u)) << nbits;
    base_code = x_base + 3u;
    return true;
}

FG_HD unsigned select_lit_groups(unsigned num_lits) {
    if (num_lits < 256u) return 0u; // verbatim literal bypass
    if (num_lits < 16384u) return 1u;
    if (num_lits < 49152u) return 2u;
    return 4u;
}

FG_HD unsigned select_ctrl_groups(unsigned num_seqs) {
    if (num_seqs == 0u) return 0u;
    if (num_seqs < 6144u) return 1u;
    if (num_seqs < 18432u) return 2u;
    return 4u;
}

#undef FG_HD
} // namespace fg::v16
