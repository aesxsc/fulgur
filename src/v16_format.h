#pragma once
#include "internal.h"

namespace fg::v16 {

#ifdef __CUDACC__
#define FG_HD __host__ __device__ __forceinline__
#else
#define FG_HD inline
#endif

// Wire-format constants (frozen for FULG v16; v17 adds WPPE + 4K BCJ;
// v18 adds ML=3 and conditional sequence entropy models: 2 ML, 4 Dist, 1 Align4;
// v19 adds optional rep0-predicted literal residuals).
constexpr unsigned version = 16u;
constexpr unsigned version_v17 = 17u;
constexpr unsigned version_v18 = 18u;
constexpr unsigned version_v19 = 19u;
constexpr byte magic_v16[] = {'F', 'U', 'L', 'G', version, 0, 0, 0};
constexpr byte magic_v17[] = {'F', 'U', 'L', 'G', version_v17, 0, 0, 0};
constexpr byte magic_v18[] = {'F', 'U', 'L', 'G', version_v18, 0, 0, 0};
constexpr byte magic_v19[] = {'F', 'U', 'L', 'G', version_v19, 0, 0, 0};

FG_HD bool is_v19(unsigned v) { return v == version_v19; }
FG_HD bool is_v18(unsigned v) { return v == version_v18 || is_v19(v); }
FG_HD bool is_v17_like(unsigned v) { return v == version_v17 || is_v18(v); }
FG_HD bool is_v17(unsigned v) { return is_v17_like(v); }
FG_HD bool is_v16_like(unsigned v) { return v == version || is_v17_like(v); }

// FULG v17/v18/v19 extension flags (in SB header reserved byte p[15]):
constexpr unsigned sb_flag_bcj_x86 = 1u << 0; // 4 KiB-parallel exact XZ x86 BCJ
constexpr unsigned sb_flag_ml3     = 1u << 1; // v18: min_match = 3 instead of 4
constexpr unsigned sb_flag_v18_seq = 1u << 2; // v18: 12-model conditional sequence entropy
constexpr unsigned sb_flag_sub_rep0 = 1u << 3; // v19: rep0-predicted literal residuals
constexpr unsigned bcj_chunk_bytes = 4096u;   // 4 KiB independent chunks (64 per 256 KiB SB)
constexpr unsigned wppe_flag = 1u << 7;       // bit 7 of direct_rans mode byte
constexpr unsigned wppe_max_period = 64u;
constexpr unsigned wppe_max_models = 4u;

FG_HD unsigned sub_ctx(unsigned prev) {
    const unsigned mag = prev < 256u - prev ? prev : 256u - prev;
    return unsigned(mag != 0u) + unsigned(mag > 8u) + unsigned(mag > 32u);
}

FG_HD unsigned lit_ctx(unsigned prev, bool sub) {
    return sub ? sub_ctx(prev) : prev >> 6;
}

// Exact 7-Zip/XZ prev_mask x86 E8/E9 BCJ bijection (bit-identical on CPU and GPU).
FG_HD void bcj_x86_chunk(byte *buf, unsigned len, unsigned base_offset, bool encode) {
    if (len < 5u) return;
    auto has_zero_byte = [](uint32_t v) -> bool {
        return ((v - 0x01010101u) & ~v & 0x80808080u) != 0u;
    };
    unsigned prev_mask = 0u;
    int prev_pos = -5;
    const unsigned limit = len - 4u;
    unsigned i = 0u;
    while (i < limit) {
        if ((i & 3u) == 0u && i + 8u <= len) {
            const uint32_t w = uint32_t(buf[i]) | (uint32_t(buf[i + 1u]) << 8) |
                               (uint32_t(buf[i + 2u]) << 16) | (uint32_t(buf[i + 3u]) << 24);
            if (!has_zero_byte(w ^ 0xe8e8e8e8u) && !has_zero_byte(w ^ 0xe9e9e9e9u)) {
                i += 4u;
                continue;
            }
        }
        const byte b = buf[i];
        if (b != 0xe8u && b != 0xe9u) {
            ++i;
            continue;
        }
        const int dist = int(i) - prev_pos;
        if (dist > 3) {
            prev_mask = 0u;
        } else {
            prev_mask = (prev_mask << unsigned(dist - 1)) & 7u;
            if (prev_mask != 0u) {
                const bool allowed = ((0x17u >> prev_mask) & 1u) != 0u;
                const unsigned mbit = (0x33332210u >> (prev_mask * 4u)) & 3u;
                const byte chk = buf[i + 4u - mbit];
                if (!allowed || chk == 0x00u || chk == 0xffu) {
                    prev_pos = int(i);
                    prev_mask = ((prev_mask << 1) | 1u) & 7u;
                    ++i;
                    continue;
                }
            }
        }
        prev_pos = int(i);
        const byte b4 = buf[i + 4u];
        if (b4 == 0x00u || b4 == 0xffu) {
            uint32_t src = uint32_t(buf[i + 1u]) | (uint32_t(buf[i + 2u]) << 8) |
                           (uint32_t(buf[i + 3u]) << 16) | (uint32_t(b4) << 24);
            uint32_t dest = 0u;
            for (;;) {
                dest = encode ? (src + base_offset + i + 5u) : (src - (base_offset + i + 5u));
                if (prev_mask == 0u) break;
                const unsigned mbit = (0x33332210u >> (prev_mask * 4u)) & 3u;
                const unsigned index = mbit * 8u;
                const byte b_chk = byte(dest >> (24u - index));
                if (b_chk != 0x00u && b_chk != 0xffu) break;
                src = dest ^ ((1u << (32u - index)) - 1u);
            }
            buf[i + 1u] = byte(dest);
            buf[i + 2u] = byte(dest >> 8);
            buf[i + 3u] = byte(dest >> 16);
            buf[i + 4u] = ((dest >> 24) & 1u) ? 0xffu : 0x00u;
            i += 5u;
        } else {
            prev_mask = ((prev_mask << 1) | 1u) & 7u;
            ++i;
        }
    }
}

FG_HD void bcj_x86_range(byte *buf, unsigned len, unsigned base_offset, bool encode) {
    for (unsigned off = 0u; off < len; off += bcj_chunk_bytes) {
        const unsigned chunk = (len - off < bcj_chunk_bytes) ? (len - off) : bcj_chunk_bytes;
        bcj_x86_chunk(buf + off, chunk, base_offset + off, encode);
    }
}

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

// FULG v18 12-model layout:
//   0..3 : lit[0..3]       (alpha = 256)
//   4    : ll              (alpha = 40)
//   5..6 : ml_ll0, ml_llp  (alpha = 40, conditioned on ll_slot != 0)
//   7..10: dist_ml[0..3]   (alpha = 176, conditioned on min(ml_slot, 3))
//   11   : align4          (alpha = 16, low 4 bits of dist_tail when dist_slot >= 43)
constexpr unsigned v18_model_ml0 = 5u;
constexpr unsigned v18_model_dist0 = 7u;
constexpr unsigned v18_model_align = 11u;
constexpr unsigned v18_num_models = 12u;
constexpr unsigned v18_group_header_bytes = 5u; // span(1) + present(2) + bitmap(2)
constexpr unsigned v18_align_slot_min = 43u;    // dist_slot >= 43 iff dist_nbits >= 4

constexpr unsigned alpha_lit = 256u;
constexpr unsigned alpha_ll = 40u;
constexpr unsigned alpha_ml = 40u;
constexpr unsigned alpha_dist = 176u; // 0..2 rep, 3..18 direct (1..16), 19..170 = 8 buckets/oct up to 8 MiB
constexpr unsigned alpha_align = 16u;

constexpr unsigned max_seqs_per_tile = wire_tile_bytes / 4u;       // 4096 (v16/v17)
constexpr unsigned v18_max_seqs_per_tile = wire_tile_bytes / 3u;   // 5461 (v18 ML=3)
constexpr unsigned max_seqs_per_sb = sb_bytes / 4u;                // 65536
constexpr unsigned v18_max_seqs_per_sb = sb_bytes / 3u;            // 87381
constexpr unsigned max_groups_per_stream = 4u;            // 1, 2, or 4 warps per stream
constexpr unsigned sb_header_bytes = 16u;
constexpr unsigned tile_dir_bytes = 8u;
constexpr unsigned max_table_bytes = 3u + num_lit_models * (32u + 2u * 256u) +
                                     2u * (5u + 2u * 40u) + (22u + 2u * 176u);
constexpr unsigned v18_max_table_bytes = v18_group_header_bytes +
                                         num_lit_models * (32u + 2u * 256u) +
                                         3u * (5u + 2u * 40u) +
                                         4u * (22u + 2u * 176u) + (2u + 2u * 16u);

FG_HD unsigned model_alphabet(unsigned m) {
    if (m < num_lit_models) return alpha_lit;
    if (m == model_dist) return alpha_dist;
    return alpha_ll;
}

FG_HD unsigned v18_model_alphabet(unsigned m) {
    if (m < num_lit_models) return alpha_lit;
    if (m < v18_model_dist0) return alpha_ll;
    if (m < v18_model_align) return alpha_dist;
    return alpha_align;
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

} // namespace fg::v16

namespace fg::high_decode {

// Batch-local copy edges: v19 stores a 23-bit reference (8 MiB = 2^23),
// bit 23 as the single-bit terminal flag, and bits 24..31 as an additive
// residual (modulo 256). Adding (e & delta_mask) wraps within bits 24..31
// without disturbing bit 23 or the 23-bit reference.
template<bool Affine>
struct EdgeCodec {
    static constexpr uint32_t literal_bit = 0x80000000u;
    static constexpr uint32_t affine_terminal_bit = 0x00800000u;
    static constexpr uint32_t ref_mask = 0x007fffffu;
    static constexpr uint32_t terminal_ref = affine_terminal_bit;
    static constexpr uint32_t delta_mask = 0xff000000u;

    FG_HD static uint32_t literal(unsigned v) {
        if constexpr (Affine) return affine_terminal_bit | (uint32_t(v) << 24);
        else return literal_bit | v;
    }
    FG_HD static uint32_t ref(unsigned src, unsigned delta = 0u) {
        if constexpr (Affine) return src | (uint32_t(delta) << 24);
        else return src;
    }
    FG_HD static unsigned value(uint32_t e) {
        if constexpr (Affine) return e >> 24;
        else return e & 255u;
    }
    FG_HD static bool terminal(uint32_t e) {
        if constexpr (Affine) return (e & affine_terminal_bit) != 0u;
        else return (e & literal_bit) != 0u;
    }
    FG_HD static unsigned reference(uint32_t e) {
        if constexpr (Affine) return e & ref_mask;
        else return e;
    }
    FG_HD static uint32_t compose(uint32_t e, uint32_t next) {
        if constexpr (Affine) return next + (e & delta_mask);
        else return next;
    }
    FG_HD static bool all4_terminal(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
        return terminal(v0 & v1 & v2 & v3);
    }
};

} // namespace fg::high_decode

#undef FG_HD
