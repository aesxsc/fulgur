#pragma once
#include "v16_format.h"
#include "adler32.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <new>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace fg::v16 {

inline void copy_sub_literals(byte *dst, const byte *src, unsigned n, unsigned rep0) {
    if (!rep0) { std::memcpy(dst, src, n); return; }
    const byte *pred = dst - rep0;
    unsigned i = 0u;
#if defined(__x86_64__) || defined(_M_X64)
    if (rep0 >= 16u) {
        for (; i + 16u <= n; i += 16u) {
            const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pred + i));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm_add_epi8(s, p));
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (rep0 >= 16u) {
        for (; i + 16u <= n; i += 16u) {
            const uint8x16_t s = vld1q_u8(src + i);
            const uint8x16_t p = vld1q_u8(pred + i);
            vst1q_u8(dst + i, vaddq_u8(s, p));
        }
    }
#endif
    for (; i < n; ++i) dst[i] = byte(src[i] + pred[i]);
}

inline constexpr uint8_t sub_ctx_lut[256] = {
    0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
};

struct BatchRecord {
    const byte *src;
    unsigned packed;
    unsigned raw;
    unsigned checksum;
    unsigned history;
    size_t out_off;
    bool shared_tables;
};

struct ParsedSb {
    unsigned num_lits = 0u;
    unsigned num_seqs = 0u;
    unsigned extra_bytes = 0u;
    unsigned tile_count = 0u;
    unsigned lit_groups = 0u;
    unsigned ctrl_groups = 0u;
    unsigned min_ml = 4u;
    bool has_bcj = false;
    bool has_v18_seq = false;
    bool sub = false;
    uint16_t t_seqs[sb_tiles]{};
    uint16_t t_lits[sb_tiles]{};
    uint32_t t_extra_off[sb_tiles + 1u]{};
    const byte *planes_ptr = nullptr;
    const byte *planes_end = nullptr;
};

class CpuGroup {
    // Single packed 32-bit lookup per rANS slot:
    //   bits 0..7   : symbol (0..255)
    //   bits 8..19  : freq - 1 (0..4095)
    //   bits 20..31 : slot - start[sym] (0..4095)
    // Eliminates 2 dependent loads + subtraction per symbol.
    struct Tables {
        uint32_t entry[v18_num_models][fg::ans12_scale];
    };
    std::unique_ptr<Tables> tables_;
    std::unique_ptr<byte[]> lit_scratch_;
    size_t lit_cap_ = 0u;
    std::unique_ptr<uint32_t[]> seq_scratch_;
    size_t seq_cap_ = 0u;
    unsigned remaining_ = 0u;
    unsigned present_ = 0u;
    bool installed_v18_ = false;

    static unsigned rd16(const byte *p) { return unsigned(p[0]) | (unsigned(p[1]) << 8); }
    static unsigned rd32(const byte *p) {
        return unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
    }

#if defined(__x86_64__) || defined(_M_X64)
    static unsigned refill_mask16(const uint32_t *st) {
        static_assert(fg::ans16_lower == (1u << 16));
        auto low = [](const uint32_t *p) {
            const __m128i states = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
            return _mm_cmpeq_epi32(_mm_srli_epi32(states, 16), _mm_setzero_si128());
        };
        const __m128i first = _mm_packs_epi32(low(st), low(st + 4));
        const __m128i last = _mm_packs_epi32(low(st + 8), low(st + 12));
        return unsigned(_mm_movemask_epi8(_mm_packs_epi16(first, last)));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    static unsigned refill_mask16(const uint32_t *st) {
        static_assert(fg::ans16_lower == (1u << 16));
        static constexpr uint8_t bit_weights[16] = {
            1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
        };
        const uint32x4_t limit = vdupq_n_u32(fg::ans16_lower);
        const uint16x8_t m0 = vcombine_u16(
            vmovn_u32(vcltq_u32(vld1q_u32(st), limit)),
            vmovn_u32(vcltq_u32(vld1q_u32(st + 4), limit)));
        const uint16x8_t m1 = vcombine_u16(
            vmovn_u32(vcltq_u32(vld1q_u32(st + 8), limit)),
            vmovn_u32(vcltq_u32(vld1q_u32(st + 12), limit)));
        const uint8x16_t bits = vandq_u8(vcombine_u8(vmovn_u16(m0), vmovn_u16(m1)),
                                         vld1q_u8(bit_weights));
        return unsigned(vaddv_u8(vget_low_u8(bits))) |
               (unsigned(vaddv_u8(vget_high_u8(bits))) << 8);
    }
#endif

    static void refill(uint32_t *st, const byte *&q) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64)
        unsigned mask = refill_mask16(st) | (refill_mask16(st + 16) << 16);
        while (mask) {
#if defined(_MSC_VER)
            unsigned long lane;
            _BitScanForward(&lane, mask);
#else
            const unsigned lane = unsigned(__builtin_ctz(mask));
#endif
            st[lane] = (st[lane] << 16) | rd16(q);
            q += 2;
            mask &= mask - 1;
        }
#else
        for (unsigned l = 0; l < 32; ++l) {
            const unsigned need = st[l] < fg::ans16_lower;
            st[l] = (st[l] << (16u * need)) | (rd16(q) & (0u - need));
            q += 2u * need;
        }
#endif
    }

    static bool read_model_table(const byte *&p, const byte *end, bool dense, unsigned alpha,
                                 uint32_t *entry_out) {
        const unsigned bmp_bytes = (alpha + 7u) / 8u;
        const byte *bitmap = nullptr;
        unsigned count = alpha;
        if (dense) {
            if (size_t(end - p) < bmp_bytes) return false;
            bitmap = p;
            p += bmp_bytes;
            if ((alpha & 7u) && (bitmap[bmp_bytes - 1u] >> (alpha & 7u))) return false;
        } else {
            if (p == end) return false;
            count = unsigned(*p++) + 1u;
            if (count > alpha) return false;
        }
        unsigned total = 0u, prev = 0u;
        for (unsigned i = 0u; i < count; ++i) {
            if (dense && !(bitmap[i >> 3] & (1u << (i & 7u)))) continue;
            if (p == end) return false;
            const unsigned s = dense ? i : unsigned(*p++);
            if (s >= alpha || (!dense && i && s <= prev) || p == end) return false;
            prev = s;
            unsigned f = *p++;
            if (f >= 128u) {
                if (p == end || !*p || *p > 32u) return false;
                f = (f & 127u) + 128u * unsigned(*p++);
            }
            if (!f || f > fg::ans12_scale - total) return false;
            const uint32_t base = s | ((f - 1u) << 8);
            for (unsigned k = 0u; k < f; ++k) entry_out[total + k] = base | (k << 20);
            total += f;
        }
        return total == fg::ans12_scale;
    }

    fg_status install(const byte *&p, const byte *end, bool is_v18) {
        const unsigned hdr_bytes = is_v18 ? v18_group_header_bytes : fg::shared_rans_group_header;
        if (size_t(end - p) < hdr_bytes) return FG_BAD_DATA;
        const unsigned span = p[0];
        const unsigned present = is_v18 ? rd16(p + 1) : unsigned(p[1]);
        const unsigned bitmap = is_v18 ? rd16(p + 3) : unsigned(p[2]);
        p += hdr_bytes;
        const unsigned nmodels = is_v18 ? v18_num_models : num_models;
        const unsigned allowed = (1u << nmodels) - 1u;
        if (!span || span > fg::shared_rans_group_records || !present ||
            (present & ~allowed) || (bitmap & ~present))
            return FG_BAD_DATA;
        if (!tables_) {
            tables_.reset(new (std::nothrow) Tables);
            if (!tables_) return FG_NO_MEMORY;
        }
        for (unsigned m = 0u; m < nmodels; ++m) {
            const unsigned bit = 1u << m;
            const unsigned alpha = is_v18 ? v18_model_alphabet(m) : model_alphabet(m);
            if ((present & bit) && !read_model_table(p, end, (bitmap & bit) != 0u,
                                                     alpha, tables_->entry[m]))
                return FG_BAD_DATA;
        }
        remaining_ = span;
        present_ = present;
        installed_v18_ = is_v18;
        return FG_OK;
    }

    fg_status parse_sb(const byte *p, const byte *end, unsigned raw,
                       bool is_v17, bool is_v18, bool supports_sub, ParsedSb &sb) const {
        if (!tables_ || size_t(end - p) < sb_header_bytes) return FG_BAD_DATA;
        sb.num_lits = rd32(p);
        sb.num_seqs = rd32(p + 4);
        sb.extra_bytes = rd32(p + 8);
        sb.tile_count = p[12];
        sb.lit_groups = p[13];
        sb.ctrl_groups = p[14];
        const unsigned reserved = p[15];
        p += sb_header_bytes;

        const unsigned allowed_flags = (is_v18
            ? (sb_flag_bcj_x86 | sb_flag_ml3 | sb_flag_v18_seq)
            : (is_v17 ? sb_flag_bcj_x86 : 0u)) | (supports_sub ? sb_flag_sub_rep0 : 0u);
        sb.has_bcj = (reserved & sb_flag_bcj_x86) != 0u;
        const bool has_ml3 = (reserved & sb_flag_ml3) != 0u;
        sb.has_v18_seq = (reserved & sb_flag_v18_seq) != 0u;
        sb.sub = (reserved & sb_flag_sub_rep0) != 0u;
        sb.min_ml = has_ml3 ? 3u : 4u;

        const unsigned expected_tiles = (raw + fg::max_tile - 1u) / fg::max_tile;
        if ((reserved & ~allowed_flags) != 0u || (sb.has_v18_seq && !installed_v18_) ||
            sb.tile_count != expected_tiles || sb.tile_count == 0u ||
            sb.tile_count > sb_tiles ||
            sb.num_lits > raw || sb.num_seqs > raw / sb.min_ml ||
            (sb.lit_groups != 0u && sb.lit_groups != 1u && sb.lit_groups != 2u && sb.lit_groups != 4u) ||
            (sb.ctrl_groups != 0u && sb.ctrl_groups != 1u && sb.ctrl_groups != 2u && sb.ctrl_groups != 4u) ||
            (sb.num_seqs == 0u) != (sb.ctrl_groups == 0u))
            return FG_BAD_DATA;

        if (size_t(end - p) < size_t(sb.tile_count) * tile_dir_bytes) return FG_BAD_DATA;
        unsigned sum_seqs = 0u, sum_lits = 0u, prev_extra = 0u;
        for (unsigned t = 0u; t < sb.tile_count; ++t) {
            const unsigned tile_raw = std::min(wire_tile_bytes, raw - t * wire_tile_bytes);
            sb.t_seqs[t] = uint16_t(rd16(p));
            sb.t_lits[t] = uint16_t(rd16(p + 2));
            sb.t_extra_off[t] = rd32(p + 4);
            p += tile_dir_bytes;
            if ((t == 0u && sb.t_extra_off[t] != 0u) ||
                sb.t_extra_off[t] < prev_extra || sb.t_extra_off[t] > sb.extra_bytes ||
                sb.t_seqs[t] > tile_raw / sb.min_ml ||
                sb.t_lits[t] > tile_raw - sb.min_ml * unsigned(sb.t_seqs[t]))
                return FG_BAD_DATA;
            prev_extra = sb.t_extra_off[t];
            sum_seqs += sb.t_seqs[t];
            sum_lits += sb.t_lits[t];
        }
        sb.t_extra_off[sb.tile_count] = sb.extra_bytes;
        if (sum_seqs != sb.num_seqs || sum_lits != sb.num_lits) return FG_BAD_DATA;
        sb.planes_ptr = p;
        sb.planes_end = end;
        return FG_OK;
    }

    fg_status decode_planes(const ParsedSb &sb, byte *lit_dst, uint32_t *seq_dst,
                            const byte *&lits_ptr, const byte *&extra_base) const {
        const byte *p = sb.planes_ptr;
        const byte *const end = sb.planes_end;
        const unsigned num_lits = sb.num_lits;
        const unsigned num_seqs = sb.num_seqs;
        const unsigned lit_groups = sb.lit_groups;
        const unsigned ctrl_groups = sb.ctrl_groups;
        const bool sub = sb.sub;
        const bool has_v18_seq = sb.has_v18_seq;

        // Literal plane.
        if (lit_groups == 0u) {
            if (size_t(end - p) < num_lits) return FG_BAD_DATA;
            lits_ptr = p;
            p += num_lits;
        } else {
            if (size_t(end - p) < size_t(lit_groups) * 4u) return FG_BAD_DATA;
            unsigned g_words[max_groups_per_stream];
            for (unsigned g = 0u; g < lit_groups; ++g) {
                g_words[g] = rd32(p);
                p += 4;
            }
            byte *const lout = lit_dst;
            const bool all_lit_models = (present_ & 0xfu) == 0xfu;
            for (unsigned g = 0u; g < lit_groups; ++g) {
                const size_t remaining = size_t(end - p);
                if (remaining < 128u || g_words[g] > (remaining - 128u) / 2u) return FG_BAD_DATA;
                const size_t g_bytes = 128u + size_t(g_words[g]) * 2u;
                uint32_t st[32];
                for (unsigned l = 0u; l < 32u; ++l) {
                    st[l] = rd32(p + 4u * l);
                    if (st[l] < fg::ans16_lower) return FG_BAD_DATA;
                }
                const byte *q = p + 128u;
                const byte *const g_end = p + g_bytes;
                p = g_end;

                const unsigned g0 = (g * num_lits) / lit_groups;
                const unsigned g1 = ((g + 1u) * num_lits) / lit_groups;
                const unsigned gn = g1 - g0;
                const unsigned min_len = gn >> 5;
                const unsigned max_len = (gn + 31u) >> 5;
                unsigned lane_off[32], lane_len[32];
                uint8_t ctx[32];
                for (unsigned l = 0u; l < 32u; ++l) {
                    const unsigned i0 = g0 + (l * gn) / 32u;
                    const unsigned i1 = g0 + ((l + 1u) * gn) / 32u;
                    lane_off[l] = i0;
                    lane_len[l] = i1 - i0;
                    ctx[l] = 2u;
                }
                for (unsigned step = 0u; step < min_len; ++step) {
                    if (all_lit_models && size_t(g_end - q) >= 64u) {
                        if (!sub) {
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const uint32_t e = tables_->entry[ctx[l]][st[l] & 4095u];
                                const unsigned s = e & 255u;
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                lout[lane_off[l] + step] = byte(s);
                                ctx[l] = uint8_t(s >> 6);
                            }
                        } else {
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const uint32_t e = tables_->entry[ctx[l]][st[l] & 4095u];
                                const unsigned s = e & 255u;
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                lout[lane_off[l] + step] = byte(s);
                                ctx[l] = sub_ctx_lut[s];
                            }
                        }
                        refill(st, q);
                    } else {
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const unsigned m = ctx[l];
                            if (!(present_ & (1u << m))) return FG_BAD_DATA;
                            const uint32_t e = tables_->entry[m][st[l] & 4095u];
                            const unsigned s = e & 255u;
                            st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                            if (st[l] < fg::ans16_lower) {
                                if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                st[l] = (st[l] << 16) | rd16(q);
                                q += 2;
                            }
                            lout[lane_off[l] + step] = byte(s);
                            ctx[l] = uint8_t(lit_ctx(s, sub));
                        }
                    }
                }
                if (min_len < max_len) {
                    for (unsigned l = 0u; l < 32u; ++l) {
                        if (min_len >= lane_len[l]) continue;
                        const unsigned m = ctx[l];
                        if (!(present_ & (1u << m))) return FG_BAD_DATA;
                        const uint32_t e = tables_->entry[m][st[l] & 4095u];
                        const unsigned s = e & 255u;
                        st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                        if (st[l] < fg::ans16_lower) {
                            if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                            st[l] = (st[l] << 16) | rd16(q);
                            q += 2;
                        }
                        lout[lane_off[l] + min_len] = byte(s);
                        ctx[l] = uint8_t(lit_ctx(s, sub));
                    }
                }
                if (q != g_end) return FG_BAD_DATA;
                for (unsigned l = 0u; l < 32u; ++l)
                    if (st[l] != fg::ans16_lower) return FG_BAD_DATA;
            }
            lits_ptr = lout;
        }

        // Control plane.
        if (ctrl_groups > 0u) {
            if (!has_v18_seq) {
                if ((present_ & ((1u << model_ll) | (1u << model_ml) | (1u << model_dist))) !=
                    ((1u << model_ll) | (1u << model_ml) | (1u << model_dist)))
                    return FG_BAD_DATA;
            } else {
                if (!(present_ & (1u << model_ll))) return FG_BAD_DATA;
            }
            if (size_t(end - p) < size_t(ctrl_groups) * 4u) return FG_BAD_DATA;
            unsigned g_words[max_groups_per_stream];
            for (unsigned g = 0u; g < ctrl_groups; ++g) {
                g_words[g] = rd32(p);
                p += 4;
            }
            uint32_t *const sout = seq_dst;
            const uint32_t *const tab_ll = tables_->entry[model_ll];
            const uint32_t *const tab_ml = tables_->entry[model_ml];
            const uint32_t *const tab_ds = tables_->entry[model_dist];
            const bool all_v18_ctrl = has_v18_seq && ((present_ & 0xff0u) == 0xff0u);

            for (unsigned g = 0u; g < ctrl_groups; ++g) {
                const size_t remaining = size_t(end - p);
                if (remaining < 128u || g_words[g] > (remaining - 128u) / 2u) return FG_BAD_DATA;
                const size_t g_bytes = 128u + size_t(g_words[g]) * 2u;
                uint32_t st[32];
                for (unsigned l = 0u; l < 32u; ++l) {
                    st[l] = rd32(p + 4u * l);
                    if (st[l] < fg::ans16_lower) return FG_BAD_DATA;
                }
                const byte *q = p + 128u;
                const byte *const g_end = p + g_bytes;
                p = g_end;

                const unsigned g0 = (g * num_seqs) / ctrl_groups;
                const unsigned g1 = ((g + 1u) * num_seqs) / ctrl_groups;
                const unsigned gn = g1 - g0;
                const unsigned min_len = gn >> 5;
                const unsigned max_len = (gn + 31u) >> 5;
                unsigned lane_off[32], lane_len[32];
                for (unsigned l = 0u; l < 32u; ++l) {
                    const unsigned i0 = g0 + (l * gn) / 32u;
                    const unsigned i1 = g0 + ((l + 1u) * gn) / 32u;
                    lane_off[l] = i0;
                    lane_len[l] = i1 - i0;
                }
                if (has_v18_seq) {
                    const uint32_t *const tab_al = tables_->entry[v18_model_align];
                    for (unsigned step = 0u; step < max_len; ++step) {
                        uint8_t ll_arr[32], ml_arr[32], ds_arr[32];
                        const bool full = step < min_len;
                        if (full && all_v18_ctrl && size_t(g_end - q) >= 256u) {
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const uint32_t e = tab_ll[st[l] & 4095u];
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                ll_arr[l] = uint8_t(e);
                            }
                            refill(st, q);
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const unsigned m = v18_model_ml0 + (ll_arr[l] != 0u ? 1u : 0u);
                                const uint32_t e = tables_->entry[m][st[l] & 4095u];
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                ml_arr[l] = uint8_t(e);
                            }
                            refill(st, q);
                            bool any_al = false;
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const unsigned m = v18_model_dist0 + (ml_arr[l] < 3u ? unsigned(ml_arr[l]) : 3u);
                                const uint32_t e = tables_->entry[m][st[l] & 4095u];
                                const unsigned s = e & 255u;
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                ds_arr[l] = uint8_t(s);
                                if (s >= v18_align_slot_min) any_al = true;
                            }
                            refill(st, q);
                            if (any_al) {
                                for (unsigned l = 0u; l < 32u; ++l) {
                                    unsigned al = 0u;
                                    if (ds_arr[l] >= v18_align_slot_min) {
                                        const uint32_t e = tab_al[st[l] & 4095u];
                                        al = e & 255u;
                                        st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                    }
                                    sout[lane_off[l] + step] = uint32_t(ll_arr[l]) | (uint32_t(ml_arr[l]) << 8) |
                                                               (uint32_t(ds_arr[l]) << 16) | (al << 24);
                                }
                                refill(st, q);
                            } else {
                                for (unsigned l = 0u; l < 32u; ++l) {
                                    sout[lane_off[l] + step] = uint32_t(ll_arr[l]) | (uint32_t(ml_arr[l]) << 8) |
                                                               (uint32_t(ds_arr[l]) << 16);
                                }
                            }
                        } else {
                            for (unsigned l = 0u; l < 32u; ++l) {
                                if (!full && step >= lane_len[l]) continue;
                                const uint32_t e = tab_ll[st[l] & 4095u];
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                if (st[l] < fg::ans16_lower) {
                                    if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                    st[l] = (st[l] << 16) | rd16(q); q += 2;
                                }
                                ll_arr[l] = uint8_t(e);
                            }
                            for (unsigned l = 0u; l < 32u; ++l) {
                                if (!full && step >= lane_len[l]) continue;
                                const unsigned m = v18_model_ml0 + (ll_arr[l] != 0u ? 1u : 0u);
                                if (!(present_ & (1u << m))) return FG_BAD_DATA;
                                const uint32_t e = tables_->entry[m][st[l] & 4095u];
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                if (st[l] < fg::ans16_lower) {
                                    if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                    st[l] = (st[l] << 16) | rd16(q); q += 2;
                                }
                                ml_arr[l] = uint8_t(e);
                            }
                            for (unsigned l = 0u; l < 32u; ++l) {
                                if (!full && step >= lane_len[l]) continue;
                                const unsigned m = v18_model_dist0 + (ml_arr[l] < 3u ? unsigned(ml_arr[l]) : 3u);
                                if (!(present_ & (1u << m))) return FG_BAD_DATA;
                                const uint32_t e = tables_->entry[m][st[l] & 4095u];
                                st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                if (st[l] < fg::ans16_lower) {
                                    if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                    st[l] = (st[l] << 16) | rd16(q); q += 2;
                                }
                                ds_arr[l] = uint8_t(e);
                            }
                            for (unsigned l = 0u; l < 32u; ++l) {
                                if (!full && step >= lane_len[l]) continue;
                                unsigned al = 0u;
                                if (ds_arr[l] >= v18_align_slot_min) {
                                    if (!(present_ & (1u << v18_model_align))) return FG_BAD_DATA;
                                    const uint32_t e = tab_al[st[l] & 4095u];
                                    al = e & 255u;
                                    st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                                    if (st[l] < fg::ans16_lower) {
                                        if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                        st[l] = (st[l] << 16) | rd16(q); q += 2;
                                    }
                                }
                                sout[lane_off[l] + step] = uint32_t(ll_arr[l]) | (uint32_t(ml_arr[l]) << 8) |
                                                           (uint32_t(ds_arr[l]) << 16) | (al << 24);
                            }
                        }
                    }
                    if (q != g_end) return FG_BAD_DATA;
                    for (unsigned l = 0u; l < 32u; ++l)
                        if (st[l] != fg::ans16_lower) return FG_BAD_DATA;
                    continue;
                }
                for (unsigned step = 0u; step < min_len; ++step) {
                    uint8_t ll_arr[32], ml_arr[32];
                    if (size_t(g_end - q) >= 192u) {
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const uint32_t e = tab_ll[st[l] & 4095u];
                            st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                            ll_arr[l] = uint8_t(e);
                        }
                        refill(st, q);
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const uint32_t e = tab_ml[st[l] & 4095u];
                            st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                            ml_arr[l] = uint8_t(e);
                        }
                        refill(st, q);
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const uint32_t e = tab_ds[st[l] & 4095u];
                            st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                            sout[lane_off[l] + step] = uint32_t(ll_arr[l]) |
                                                       (uint32_t(ml_arr[l]) << 8) |
                                                       ((e & 255u) << 16);
                        }
                        refill(st, q);
                    } else {
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const uint32_t e = tab_ll[st[l] & 4095u];
                            st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                            if (st[l] < fg::ans16_lower) {
                                if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                st[l] = (st[l] << 16) | rd16(q); q += 2;
                            }
                            ll_arr[l] = uint8_t(e);
                        }
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const uint32_t e = tab_ml[st[l] & 4095u];
                            st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                            if (st[l] < fg::ans16_lower) {
                                if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                st[l] = (st[l] << 16) | rd16(q); q += 2;
                            }
                            ml_arr[l] = uint8_t(e);
                        }
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const uint32_t e = tab_ds[st[l] & 4095u];
                            st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                            if (st[l] < fg::ans16_lower) {
                                if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                st[l] = (st[l] << 16) | rd16(q); q += 2;
                            }
                            sout[lane_off[l] + step] = uint32_t(ll_arr[l]) |
                                                       (uint32_t(ml_arr[l]) << 8) |
                                                       ((e & 255u) << 16);
                        }
                    }
                }
                if (min_len < max_len) {
                    uint8_t ll_arr[32], ml_arr[32];
                    for (unsigned l = 0u; l < 32u; ++l) {
                        if (min_len >= lane_len[l]) continue;
                        const uint32_t e = tab_ll[st[l] & 4095u];
                        st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                        if (st[l] < fg::ans16_lower) {
                            if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                            st[l] = (st[l] << 16) | rd16(q); q += 2;
                        }
                        ll_arr[l] = uint8_t(e);
                    }
                    for (unsigned l = 0u; l < 32u; ++l) {
                        if (min_len >= lane_len[l]) continue;
                        const uint32_t e = tab_ml[st[l] & 4095u];
                        st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                        if (st[l] < fg::ans16_lower) {
                            if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                            st[l] = (st[l] << 16) | rd16(q); q += 2;
                        }
                        ml_arr[l] = uint8_t(e);
                    }
                    for (unsigned l = 0u; l < 32u; ++l) {
                        if (min_len >= lane_len[l]) continue;
                        const uint32_t e = tab_ds[st[l] & 4095u];
                        st[l] = (((e >> 8) & 4095u) + 1u) * (st[l] >> 12) + (e >> 20);
                        if (st[l] < fg::ans16_lower) {
                            if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                            st[l] = (st[l] << 16) | rd16(q); q += 2;
                        }
                        sout[lane_off[l] + min_len] = uint32_t(ll_arr[l]) |
                                                      (uint32_t(ml_arr[l]) << 8) |
                                                      ((e & 255u) << 16);
                    }
                }
                if (q != g_end) return FG_BAD_DATA;
                for (unsigned l = 0u; l < 32u; ++l)
                    if (st[l] != fg::ans16_lower) return FG_BAD_DATA;
            }
        }

        if (size_t(end - p) != sb.extra_bytes) return FG_BAD_DATA;
        extra_base = p;
        return FG_OK;
    }

    static uint64_t rd64(const byte *p) {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
#else
        return uint64_t(rd32(p)) | (uint64_t(rd32(p + 4)) << 32);
#endif
    }

    struct SlotEntry {
        uint32_t base;
        uint8_t nbits;
        uint8_t valid;
    };

    static const std::array<SlotEntry, 256> &ll_ml_table() {
        static const auto tbl = [] {
            std::array<SlotEntry, 256> a{};
            for (unsigned s = 0u; s < 256u; ++s) {
                unsigned b = 0u, nb = 0u;
                if (decode_ll_ml(s, b, nb)) a[s] = {b, uint8_t(nb), 1u};
            }
            return a;
        }();
        return tbl;
    }

    static const std::array<SlotEntry, 256> &dist_table() {
        static const auto tbl = [] {
            std::array<SlotEntry, 256> a{};
            for (unsigned s = 0u; s < 256u; ++s) {
                unsigned b = 0u, nb = 0u;
                if (decode_dist(s, b, nb)) a[s] = {b, uint8_t(nb), 1u};
            }
            return a;
        }();
        return tbl;
    }

    template<bool Sub, bool V18>
    static fg_status replay_sb_impl(const ParsedSb &sb, const byte *lits_ptr, const uint32_t *seq_ptr,
                                    const byte *extra_base, byte *dst, unsigned raw,
                                    unsigned history, unsigned checksum) {
        const auto &ll_ml = ll_ml_table();
        const auto &dist_lut = dist_table();
        const unsigned min_ml = sb.min_ml;
        unsigned seq_cursor = 0u;
        unsigned lit_cursor = 0u;
        unsigned out_base = 0u;
        for (unsigned t = 0u; t < sb.tile_count; ++t) {
            const unsigned tile_raw = std::min(fg::max_tile, raw - out_base);
            const unsigned ns = sb.t_seqs[t];
            const unsigned nl = sb.t_lits[t];
            const byte *ep = extra_base + sb.t_extra_off[t];
            const byte *const eend = extra_base + sb.t_extra_off[t + 1u];
            unsigned bit_off = 0u;
            const unsigned history_out = history + out_base;

            fg::recent_distances recent;
            unsigned pos = 0u, lit_used = 0u;
            const byte *const tlits = lits_ptr + lit_cursor;
            byte *const tout = dst + out_base;

            for (unsigned s = 0u; s < ns; ++s) {
                const uint32_t packed_seq = seq_ptr[seq_cursor + s];
                const unsigned ll_slot = packed_seq & 255u;
                const unsigned ml_slot = (packed_seq >> 8) & 255u;
                const unsigned ds_slot = (packed_seq >> 16) & 255u;
                const SlotEntry le = ll_ml[ll_slot];
                const SlotEntry me = ll_ml[ml_slot];
                const SlotEntry de = dist_lut[ds_slot];
                if (!(le.valid & me.valid & de.valid)) return FG_BAD_DATA;

                const bool use_al = V18 && ds_slot >= v18_align_slot_min;
                const unsigned ll_nb = le.nbits;
                const unsigned ml_nb = me.nbits;
                const unsigned ds_read_nb = use_al ? (de.nbits - 4u) : de.nbits;
                const unsigned len_nb = ll_nb + ml_nb;
                const unsigned total_nb = len_nb + ds_read_nb;

                uint64_t bits = 0ull;
                if (size_t(eend - ep) >= 8u) {
                    bits = rd64(ep) >> bit_off;
                    const unsigned nb = bit_off + total_nb;
                    ep += nb >> 3;
                    bit_off = nb & 7u;
                } else {
                    const unsigned need_bytes = (bit_off + total_nb + 7u) >> 3;
                    if (need_bytes > size_t(eend - ep)) return FG_BAD_DATA;
                    for (unsigned b = 0u; b < need_bytes; ++b)
                        bits |= uint64_t(ep[b]) << (b * 8u);
                    bits >>= bit_off;
                    const unsigned nb = bit_off + total_nb;
                    ep += nb >> 3;
                    bit_off = nb & 7u;
                }

                const unsigned ll_ex = unsigned(bits) & ((1u << ll_nb) - 1u);
                const unsigned ml_ex = unsigned(bits >> ll_nb) & ((1u << ml_nb) - 1u);
                unsigned ds_ex = unsigned(bits >> len_nb) & ((1u << ds_read_nb) - 1u);
                if constexpr (V18) {
                    if (use_al) ds_ex = (ds_ex << 4) | ((packed_seq >> 24) & 15u);
                }
                const unsigned ll = le.base + ll_ex;
                const unsigned ml = me.base + ml_ex + min_ml;
                const unsigned code = de.base + ds_ex;
                if (ll > nl - lit_used || ll > tile_raw - pos || ml > tile_raw - pos - ll)
                    return FG_BAD_DATA;
                if (ll) {
                    if constexpr (Sub) {
                        const unsigned rep0 = recent.first;
                        if (ll <= 16u && rep0 >= 16u && tile_raw - pos >= 16u && nl - lit_used >= 16u) {
#if defined(__x86_64__) || defined(_M_X64)
                            const __m128i sv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tlits + lit_used));
                            const __m128i pv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tout + pos - rep0));
                            _mm_storeu_si128(reinterpret_cast<__m128i *>(tout + pos), _mm_add_epi8(sv, pv));
#elif defined(__aarch64__) || defined(_M_ARM64)
                            const uint8x16_t sv = vld1q_u8(tlits + lit_used);
                            const uint8x16_t pv = vld1q_u8(tout + pos - rep0);
                            vst1q_u8(tout + pos, vaddq_u8(sv, pv));
#else
                            copy_sub_literals(tout + pos, tlits + lit_used, ll, rep0);
#endif
                        } else {
                            copy_sub_literals(tout + pos, tlits + lit_used, ll, rep0);
                        }
                    } else {
                        if (ll <= 16u && tile_raw - pos >= 16u && nl - lit_used >= 16u)
                            std::memcpy(tout + pos, tlits + lit_used, 16u);
                        else
                            std::memcpy(tout + pos, tlits + lit_used, ll);
                    }
                    pos += ll;
                    lit_used += ll;
                }
                const unsigned dist = recent.resolve(code);
                const unsigned avail_hist = history_out + pos;
                if (!dist || dist > avail_hist) return FG_BAD_DATA;
                recent.use(dist);
                byte *const m_dst = tout + pos;
                const byte *const m_src = m_dst - dist;
                if (dist >= 16u && ml <= 16u && tile_raw - pos >= 16u) {
                    std::memcpy(m_dst, m_src, 16u);
                } else if (dist >= ml) {
                    std::memcpy(m_dst, m_src, ml);
                } else if (dist == 1u) {
                    std::memset(m_dst, m_src[0], ml);
                } else if (dist >= 16u) {
                    unsigned j = 0u;
                    for (; j + 16u <= ml; j += 16u)
                        std::memcpy(m_dst + j, m_src + j, 16u);
                    if (j < ml) std::memcpy(m_dst + j, m_src + j, ml - j);
                } else if (dist >= 8u) {
                    unsigned j = 0u;
                    for (; j + 8u <= ml; j += 8u)
                        std::memcpy(m_dst + j, m_src + j, 8u);
                    if (j < ml) std::memcpy(m_dst + j, m_src + j, ml - j);
                } else {
                    for (unsigned j = 0u; j < ml; ++j) m_dst[j] = m_src[j];
                }
                pos += ml;
            }
            const unsigned tail_lits = tile_raw - pos;
            if (tail_lits != nl - lit_used) return FG_BAD_DATA;
            if (tail_lits) {
                if constexpr (Sub) copy_sub_literals(tout + pos, tlits + lit_used, tail_lits, recent.first);
                else std::memcpy(tout + pos, tlits + lit_used, tail_lits);
            }
            if (bit_off == 0u) {
                if (ep != eend) return FG_BAD_DATA;
            } else {
                if (ep + 1 != eend || (*ep >> bit_off) != 0u) return FG_BAD_DATA;
            }

            seq_cursor += ns;
            lit_cursor += nl;
            out_base += tile_raw;
        }
        if (sb.has_bcj) return FG_OK;
        return adler32(dst, raw) == checksum ? FG_OK : FG_BAD_DATA;
    }

    static fg_status replay_sb(const ParsedSb &sb, const byte *lits_ptr, const uint32_t *seq_ptr,
                               const byte *extra_base, byte *dst, unsigned raw,
                               unsigned history, unsigned checksum) {
        if (sb.sub) {
            return sb.has_v18_seq
                ? replay_sb_impl<true, true>(sb, lits_ptr, seq_ptr, extra_base, dst, raw, history, checksum)
                : replay_sb_impl<true, false>(sb, lits_ptr, seq_ptr, extra_base, dst, raw, history, checksum);
        }
        return sb.has_v18_seq
            ? replay_sb_impl<false, true>(sb, lits_ptr, seq_ptr, extra_base, dst, raw, history, checksum)
            : replay_sb_impl<false, false>(sb, lits_ptr, seq_ptr, extra_base, dst, raw, history, checksum);
    }

public:
    bool valid(unsigned raw, bool linked, bool shared_rans, bool shared_tables) const {
        if (remaining_ != 0u) return raw != 0u && linked && !shared_tables;
        return !shared_rans || shared_tables;
    }

    void finish_record() {
        if (remaining_) --remaining_;
    }

    bool complete() const { return remaining_ == 0u; }

    fg_status decode(const byte *src, unsigned packed, byte *dst, unsigned raw,
                     unsigned history, unsigned checksum, bool install_tables,
                     bool is_v17 = false, bool *out_bcj = nullptr, bool is_v18 = false,
                     bool supports_sub = false) {
        if (out_bcj) *out_bcj = false;
        const byte *p = src;
        const byte *const end = src + packed;
        if (install_tables) {
            const auto st = install(p, end, is_v18);
            if (st != FG_OK) return st;
        }
        ParsedSb sb;
        auto st = parse_sb(p, end, raw, is_v17, is_v18, supports_sub, sb);
        if (st != FG_OK) return st;
        if (out_bcj) *out_bcj = sb.has_bcj;

        if (sb.lit_groups > 0u) {
            const size_t need = sb.num_lits ? size_t(sb.num_lits) : 1u;
            if (lit_cap_ < need) {
                lit_scratch_.reset(new (std::nothrow) byte[need]);
                if (!lit_scratch_) { lit_cap_ = 0u; return FG_NO_MEMORY; }
                lit_cap_ = need;
            }
        }
        if (sb.ctrl_groups > 0u) {
            if (seq_cap_ < sb.num_seqs) {
                seq_scratch_.reset(new (std::nothrow) uint32_t[sb.num_seqs]);
                if (!seq_scratch_) { seq_cap_ = 0u; return FG_NO_MEMORY; }
                seq_cap_ = sb.num_seqs;
            }
        }
        const byte *lits_ptr = nullptr;
        const byte *extra_base = nullptr;
        st = decode_planes(sb, lit_scratch_.get(), seq_scratch_.get(), lits_ptr, extra_base);
        if (st != FG_OK) return st;
        return replay_sb(sb, lits_ptr, seq_scratch_.get(), extra_base, dst, raw, history, checksum);
    }

    // Parallel entropy + overlapped sequential LZ replay across a contiguous
    // run of v16-v19 shared_rans records (up to max_sbs_per_batch = 32).
    // Each shared-table group's rANS plane decode is 100% independent; workers
    // decode groups concurrently in ascending order while the caller replays LZ
    // sequentially as each super-block finishes entropy decoding.
    static fg_status decode_batch_parallel(const BatchRecord *recs, unsigned count, byte *out_base,
                                           bool is_v17, bool is_v18, bool supports_sub,
                                           unsigned sub_workers, std::atomic<size_t> *ready,
                                           int &batch_bcj, size_t *written_out) {
        if (count == 0u || count > max_sbs_per_batch || !recs[0].shared_tables)
            return FG_BAD_DATA;

        struct GroupSpan { unsigned first, end; };
        GroupSpan groups[max_sbs_per_batch];
        unsigned ng = 0u;
        for (unsigned i = 0u; i < count; ++i) {
            if (recs[i].shared_tables) {
                if (ng > 0u) groups[ng - 1u].end = i;
                groups[ng++] = {i, count};
            }
        }
        if (ng == 0u) return FG_BAD_DATA;

        struct DecodedSb {
            ParsedSb sb;
            std::unique_ptr<byte[]> lit_buf;
            std::unique_ptr<uint32_t[]> seq_buf;
            const byte *lits_ptr = nullptr;
            const byte *extra_base = nullptr;
            fg_status status = FG_OK;
        };
        std::unique_ptr<DecodedSb[]> decoded(new (std::nothrow) DecodedSb[count]);
        if (!decoded) return FG_NO_MEMORY;
        std::array<std::atomic<uint8_t>, max_sbs_per_batch> sb_ready{};
        for (unsigned i = 0u; i < count; ++i) sb_ready[i].store(0u, std::memory_order_relaxed);

        const auto decode_group = [&](unsigned g, CpuGroup &local) {
            const unsigned first = groups[g].first;
            const unsigned end_idx = groups[g].end;
            const unsigned expected_span = end_idx - first;
            fg_status group_err = FG_OK;

            const byte *p0 = recs[first].src;
            const byte *const e0 = p0 + recs[first].packed;
            group_err = local.install(p0, e0, is_v18);
            if (group_err == FG_OK && local.remaining_ != expected_span)
                group_err = FG_BAD_DATA;

            for (unsigned i = first; i < end_idx; ++i) {
                auto &slot = decoded[i];
                if (group_err != FG_OK) {
                    slot.status = group_err;
                } else {
                    const byte *p = (i == first) ? p0 : recs[i].src;
                    const byte *const e = recs[i].src + recs[i].packed;
                    auto st = local.parse_sb(p, e, recs[i].raw, is_v17, is_v18, supports_sub, slot.sb);
                    if (st == FG_OK && slot.sb.lit_groups > 0u) {
                        slot.lit_buf.reset(new (std::nothrow) byte[slot.sb.num_lits ? slot.sb.num_lits : 1u]);
                        if (!slot.lit_buf) st = FG_NO_MEMORY;
                    }
                    if (st == FG_OK && slot.sb.ctrl_groups > 0u) {
                        slot.seq_buf.reset(new (std::nothrow) uint32_t[slot.sb.num_seqs]);
                        if (!slot.seq_buf) st = FG_NO_MEMORY;
                    }
                    if (st == FG_OK) {
                        st = local.decode_planes(slot.sb, slot.lit_buf.get(), slot.seq_buf.get(),
                                                 slot.lits_ptr, slot.extra_base);
                    }
                    slot.status = st;
                    local.finish_record();
                }
                sb_ready[i].store(1u, std::memory_order_release);
            }
        };

        std::atomic<unsigned> next_group{0u};
        const unsigned helpers = std::min(sub_workers > 1u ? sub_workers - 1u : 0u,
                                          ng > 1u ? ng - 1u : 0u);
        std::array<std::thread, 15> threads;
        unsigned started = 0u;
        const auto worker_fn = [&]() {
            CpuGroup local;
            for (;;) {
                const unsigned g = next_group.fetch_add(1u, std::memory_order_relaxed);
                if (g >= ng) return;
                decode_group(g, local);
            }
        };
        struct JoinGuard {
            std::thread *t;
            unsigned &n;
            ~JoinGuard() {
                for (unsigned i = 0u; i < n; ++i)
                    if (t[i].joinable()) t[i].join();
            }
        } guard{threads.data(), started};
        try {
            for (; started < helpers; ++started) threads[started] = std::thread(worker_fn);
        } catch (...) {
            // Remaining work is completed by already-started helpers and caller.
        }

        // Overlap sequential LZ replay on the caller thread with parallel
        // entropy decoding on workers. Help decode when waiting on the next SB.
        CpuGroup caller_local;
        bool has_bcj_batch = false;
        fg_status final_status = FG_OK;
        for (unsigned i = 0u; i < count; ++i) {
            while (!sb_ready[i].load(std::memory_order_acquire)) {
                const unsigned g = next_group.fetch_add(1u, std::memory_order_relaxed);
                if (g < ng) decode_group(g, caller_local);
                else std::this_thread::yield();
            }
            auto &slot = decoded[i];
            if (slot.status != FG_OK) {
                final_status = slot.status;
                break;
            }
            if (is_v17) {
                const int flag = slot.sb.has_bcj ? 1 : 0;
                if (batch_bcj == -1) batch_bcj = flag;
                else if (batch_bcj != flag) {
                    final_status = FG_BAD_DATA;
                    break;
                }
                if (slot.sb.has_bcj) has_bcj_batch = true;
            }
            final_status = replay_sb(slot.sb, slot.lits_ptr, slot.seq_buf.get(),
                                     slot.extra_base, out_base + recs[i].out_off,
                                     recs[i].raw, recs[i].history, recs[i].checksum);
            slot.lit_buf.reset();
            slot.seq_buf.reset();
            if (final_status != FG_OK) break;
            const size_t end_off = recs[i].out_off + recs[i].raw;
            if (written_out) *written_out = end_off;
            if (ready && batch_bcj != 1 && (end_off >> 20) != (recs[i].out_off >> 20))
                ready->store(end_off, std::memory_order_release);
        }

        // Wait for any in-flight workers before freeing decoded[] or returning.
        for (unsigned i = 0u; i < started; ++i)
            if (threads[i].joinable()) threads[i].join();
        started = 0u;
        if (final_status != FG_OK) return final_status;

        if (has_bcj_batch) {
            // Inverse x86 BCJ + Adler-32 are completely independent per SB.
            std::atomic<unsigned> next_bcj{0u};
            std::atomic<uint8_t> bcj_bad{0u};
            const auto run_bcj = [&]() {
                for (;;) {
                    const unsigned i = next_bcj.fetch_add(1u, std::memory_order_relaxed);
                    if (i >= count) return;
                    byte *dst = out_base + recs[i].out_off;
                    bcj_x86_range(dst, recs[i].raw, recs[i].history, false);
                    if (adler32(dst, recs[i].raw) != recs[i].checksum)
                        bcj_bad.store(1u, std::memory_order_relaxed);
                }
            };
            const unsigned bcj_helpers = std::min(sub_workers > 1u ? sub_workers - 1u : 0u,
                                                  count > 1u ? count - 1u : 0u);
            try {
                for (; started < bcj_helpers; ++started) threads[started] = std::thread(run_bcj);
            } catch (...) {}
            run_bcj();
            for (unsigned i = 0u; i < started; ++i)
                if (threads[i].joinable()) threads[i].join();
            started = 0u;
            if (bcj_bad.load(std::memory_order_relaxed)) return FG_BAD_DATA;
            if (ready) ready->store(recs[count - 1u].out_off + recs[count - 1u].raw,
                                    std::memory_order_release);
        }
        return FG_OK;
    }
};

} // namespace fg::v16
