#pragma once
#include "internal.h"
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace fg::v16 {

#ifdef __CUDACC__
#define FG_HD __host__ __device__ __forceinline__
#else
#define FG_HD inline
#endif

// Wire-format constants for warp-parallel superblock FULG streams:
//   v17 (CUDA/Hybrid Fast): 7-model superblocks, WPPE, 4 KiB BCJ, interleaved direct rANS
//   v19 (CUDA/Hybrid High): 12-model conditional sequence entropy, ML=3, optional SUB-rep0
constexpr unsigned version_v17 = 17u;
constexpr unsigned version_v19 = 19u;
constexpr byte magic_v17[] = {'F', 'U', 'L', 'G', version_v17, 0, 0, 0};
constexpr byte magic_v19[] = {'F', 'U', 'L', 'G', version_v19, 0, 0, 0};

FG_HD bool is_v19(unsigned v) { return v == version_v19; }
FG_HD bool is_superblock(unsigned v) { return v == version_v17 || v == version_v19; }

// FULG v17/v19 extension flags (in SB header reserved byte p[15]):
constexpr unsigned sb_flag_bcj_x86 = 1u << 0; // 4 KiB-parallel exact XZ x86 BCJ
constexpr unsigned sb_flag_ml3     = 1u << 1; // v19: min_match = 3 instead of 4
constexpr unsigned sb_flag_v18_seq = 1u << 2; // v19: conditional sequence entropy
constexpr unsigned sb_flag_sub_rep0 = 1u << 3; // v19: rep0-predicted literal residuals
constexpr unsigned sb_flag_lit8    = 1u << 4; // v19: adaptive 8-class literal context
constexpr unsigned bcj_chunk_bytes = 4096u;   // 4 KiB independent chunks (64 per 256 KiB SB)
constexpr unsigned wppe_flag = 1u << 7;       // bit 7 of direct_rans mode byte
constexpr unsigned wppe_max_period = 64u;
constexpr unsigned wppe_max_models = 4u;

FG_HD unsigned sub_ctx(unsigned prev) {
    const unsigned mag = prev < 256u - prev ? prev : 256u - prev;
    return unsigned(mag != 0u) + unsigned(mag > 8u) + unsigned(mag > 32u);
}

// Smart 4-class literal context (fully populates all 4 models on ASCII text/code/logs
// while retaining 4-quadrant separation on binary):
//   0: ctrl & whitespace (0..32)
//   1: digits, punct, uppercase (33..96, 123..127)
//   2: lowercase vowels (a,e,i,o,u) & mid-high binary (128..191)
//   3: lowercase consonants & top binary (192..255)
FG_HD constexpr unsigned raw_lit_ctx(unsigned prev) {
    if (prev <= 32u) return 0u;
    if (prev >= 128u) return 2u + unsigned(prev >= 192u);
    if (prev <= 96u || prev >= 123u) return 1u;
    return 3u - ((0x00104111u >> (prev - 97u)) & 1u);
}

// Smart 8-class literal context for High (16-model FULG v19), exact refinement of raw_lit_ctx:
//   0: ctrl & whitespace (0..32)                        -> merges to lit4=0
//   1: digits ('0'..'9')                                -> merges to lit4=1
//   2: punctuation (33..47, 58..64, 91..96, 123..127)   -> merges to lit4=1
//   3: uppercase ('A'..'Z')                             -> merges to lit4=1
//   4: lowercase vowels (a,e,i,o,u)                     -> merges to lit4=2
//   5: lowercase consonants (b..z)                      -> merges to lit4=3
//   6: mid-high binary & UTF-8 continuation (128..191)  -> merges to lit4=2
//   7: top binary & UTF-8 leading (192..255)            -> merges to lit4=3
FG_HD constexpr unsigned raw_lit_ctx8(unsigned prev) {
    if (prev <= 32u) return 0u;
    if (prev >= 128u) return 6u + unsigned(prev >= 192u);
    if (prev >= 97u && prev <= 122u) return 5u - ((0x00104111u >> (prev - 97u)) & 1u);
    if (prev >= 65u && prev <= 90u) return 3u;
    if (prev >= 48u && prev <= 57u) return 1u;
    return 2u;
}

FG_HD constexpr unsigned lit8_to_lit4(unsigned c8) {
    return c8 == 0u ? 0u : (c8 <= 3u ? 1u : (2u + (c8 & 1u)));
}

FG_HD unsigned lit_ctx(unsigned prev, bool sub) {
    return sub ? sub_ctx(prev) : raw_lit_ctx(prev);
}

FG_HD unsigned lit_ctx_v18(unsigned prev, bool sub, bool use_lit8) {
    return sub ? sub_ctx(prev) : (use_lit8 ? raw_lit_ctx8(prev) : raw_lit_ctx(prev));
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

static_assert(wire_tile_bytes == fg::max_tile, "v16 wire tile size must match implementation");
static_assert(sb_tiles == fg::superblock_tiles && sb_bytes == fg::superblock_size,
              "v16 wire superblock size must match implementation");
static_assert(max_sbs_per_batch == fg::batch / sb_bytes, "v16 wire batch SB count must match");

constexpr unsigned num_lit_models = 4u;
constexpr unsigned model_ll = 4u;
constexpr unsigned model_ml = 5u;
constexpr unsigned model_dist = 6u;
constexpr unsigned num_models = 7u;

// FULG v19 16-model High layout (fits in existing 16-bit present/bitmap header):
//   0..7  : lit[0..7]       (alpha = 256)
//   8     : ll              (alpha = 40)
//   9..10 : ml_ll0, ml_llp  (alpha = 40, conditioned on ll_slot != 0)
//   11..14: dist_ml[0..3]   (alpha = 176, conditioned on min(ml_slot, 3))
//   15    : align4          (alpha = 16, low 4 bits of dist_tail when dist_slot >= 43)
constexpr unsigned v18_num_lit_models = 8u;
constexpr unsigned v18_model_ll = 8u;
constexpr unsigned v18_model_ml0 = 9u;
constexpr unsigned v18_model_dist0 = 11u;
constexpr unsigned v18_model_align = 15u;
constexpr unsigned v18_num_models = 16u;
constexpr unsigned v18_group_header_bytes = 5u; // span(1) + present(2) + bitmap(2)
constexpr unsigned v18_align_slot_min = 43u;    // dist_slot >= 43 iff dist_nbits >= 4

constexpr unsigned alpha_lit = 256u;
constexpr unsigned alpha_ll = 40u;
constexpr unsigned alpha_ml = 40u;
constexpr unsigned alpha_dist = 176u; // 0..2 rep, 3..18 direct (1..16), 19..170 = 8 buckets/oct up to 8 MiB
constexpr unsigned alpha_align = 16u;

constexpr unsigned max_seqs_per_tile = wire_tile_bytes / 4u;       // 4096 (v16/v17)
constexpr unsigned v18_max_seqs_per_tile = wire_tile_bytes / 3u;   // 5461 (v18 ML=3)
constexpr unsigned max_groups_per_stream = 4u;            // 1, 2, or 4 warps per stream
constexpr unsigned sb_header_bytes = 16u;
constexpr unsigned tile_dir_bytes = 8u;
constexpr unsigned max_table_bytes = 3u + num_lit_models * (32u + 2u * 256u) +
                                     2u * (5u + 2u * 40u) + (22u + 2u * 176u);
constexpr unsigned v18_max_table_bytes = v18_group_header_bytes +
                                         v18_num_lit_models * (32u + 2u * 256u) +
                                         3u * (5u + 2u * 40u) +
                                         4u * (22u + 2u * 176u) + (2u + 2u * 16u);

FG_HD unsigned model_alphabet(unsigned m) {
    if (m < num_lit_models) return alpha_lit;
    if (m == model_dist) return alpha_dist;
    return alpha_ll;
}

FG_HD unsigned v18_model_alphabet(unsigned m) {
    if (m < v18_num_lit_models) return alpha_lit;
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
    FG_HD static bool all4_terminal(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
        return terminal(v0 & v1 & v2 & v3);
    }
};

} // namespace fg::high_decode

#undef FG_HD
