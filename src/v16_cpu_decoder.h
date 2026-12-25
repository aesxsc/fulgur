#pragma once
#include "v16_format.h"
#include "adler32.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <new>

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

class CpuGroup {
    struct Tables {
        uint8_t sym[v18_num_models][fg::ans12_scale];
        uint16_t freq[v18_num_models][256];
        uint16_t start[v18_num_models][256];
    };
    std::unique_ptr<Tables> tables_;
    unsigned remaining_ = 0;
    unsigned present_ = 0;
    bool installed_v18_ = false;

    static unsigned rd16(const byte *p) { return unsigned(p[0]) | (unsigned(p[1]) << 8); }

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

    // Lanes are independent within one symbol round. Refill in wire order
    // before the next round. Callers reserve a word per lane for each round.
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

    static unsigned rd32(const byte *p) {
        return unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
    }

    static bool read_model_table(const byte *&p, const byte *end, bool dense, unsigned alpha,
                                 uint8_t *sym_lut, uint16_t *freq_out, uint16_t *start_out) {
        std::memset(freq_out, 0, 256 * sizeof(uint16_t));
        std::memset(start_out, 0, 256 * sizeof(uint16_t));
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
            freq_out[s] = uint16_t(f);
            start_out[s] = uint16_t(total);
            std::memset(sym_lut + total, int(s), f);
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
                                                     alpha, tables_->sym[m],
                                                     tables_->freq[m], tables_->start[m]))
                return FG_BAD_DATA;
        }
        remaining_ = span;
        present_ = present;
        installed_v18_ = is_v18;
        return FG_OK;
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
        if (!tables_ || size_t(end - p) < sb_header_bytes) return FG_BAD_DATA;

        const unsigned num_lits = rd32(p);
        const unsigned num_seqs = rd32(p + 4);
        const unsigned extra_bytes = rd32(p + 8);
        const unsigned tile_count = p[12];
        const unsigned lit_groups = p[13];
        const unsigned ctrl_groups = p[14];
        const unsigned reserved = p[15];
        p += sb_header_bytes;

        const unsigned allowed_flags = (is_v18
            ? (sb_flag_bcj_x86 | sb_flag_ml3 | sb_flag_v18_seq)
            : (is_v17 ? sb_flag_bcj_x86 : 0u)) | (supports_sub ? sb_flag_sub_rep0 : 0u);
        const bool has_bcj = (reserved & sb_flag_bcj_x86) != 0u;
        const bool has_ml3 = (reserved & sb_flag_ml3) != 0u;
        const bool has_v18_seq = (reserved & sb_flag_v18_seq) != 0u;
        const bool sub = (reserved & sb_flag_sub_rep0) != 0u;
        const unsigned min_ml = has_ml3 ? 3u : 4u;
        if (out_bcj) *out_bcj = has_bcj;
        const unsigned expected_tiles = (raw + fg::max_tile - 1u) / fg::max_tile;
        if ((reserved & ~allowed_flags) != 0u || (has_v18_seq && !installed_v18_) ||
            tile_count != expected_tiles || tile_count == 0u ||
            tile_count > sb_tiles ||
            num_lits > raw || num_seqs > raw / min_ml ||
            (lit_groups != 0u && lit_groups != 1u && lit_groups != 2u && lit_groups != 4u) ||
            (ctrl_groups != 0u && ctrl_groups != 1u && ctrl_groups != 2u && ctrl_groups != 4u) ||
            (num_seqs == 0u) != (ctrl_groups == 0u))
            return FG_BAD_DATA;

        if (size_t(end - p) < size_t(tile_count) * tile_dir_bytes) return FG_BAD_DATA;
        uint16_t t_seqs[sb_tiles], t_lits[sb_tiles];
        uint32_t t_extra_off[sb_tiles + 1u];
        unsigned sum_seqs = 0u, sum_lits = 0u, prev_extra = 0u;
        for (unsigned t = 0u; t < tile_count; ++t) {
            const unsigned tile_raw = std::min(wire_tile_bytes, raw - t * wire_tile_bytes);
            t_seqs[t] = uint16_t(rd16(p));
            t_lits[t] = uint16_t(rd16(p + 2));
            t_extra_off[t] = rd32(p + 4);
            p += tile_dir_bytes;
            if ((t == 0u && t_extra_off[t] != 0u) ||
                t_extra_off[t] < prev_extra || t_extra_off[t] > extra_bytes ||
                t_seqs[t] > tile_raw / min_ml || t_lits[t] > tile_raw - min_ml * unsigned(t_seqs[t]))
                return FG_BAD_DATA;
            prev_extra = t_extra_off[t];
            sum_seqs += t_seqs[t];
            sum_lits += t_lits[t];
        }
        t_extra_off[tile_count] = extra_bytes;
        if (sum_seqs != num_seqs || sum_lits != num_lits) return FG_BAD_DATA;

        // Decode literal plane.
        std::unique_ptr<byte[]> lit_storage;
        const byte *lits_ptr = nullptr;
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
            lit_storage.reset(new (std::nothrow) byte[num_lits ? num_lits : 1u]);
            if (!lit_storage) return FG_NO_MEMORY;
            byte *lout = lit_storage.get();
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
                const bool all_lit_models = (present_ & 0xfu) == 0xfu;
                for (unsigned step = 0u; step < min_len; ++step) {
                    if (all_lit_models && size_t(g_end - q) >= 64u) {
                        if (!sub) {
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const unsigned m = ctx[l];
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = tables_->sym[m][slot];
                                st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) +
                                        (slot - unsigned(tables_->start[m][s]));
                                lout[lane_off[l] + step] = byte(s);
                                ctx[l] = uint8_t(s >> 6);
                            }
                        } else {
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const unsigned m = ctx[l];
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = tables_->sym[m][slot];
                                st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) +
                                        (slot - unsigned(tables_->start[m][s]));
                                lout[lane_off[l] + step] = byte(s);
                                ctx[l] = sub_ctx_lut[s];
                            }
                        }
                        refill(st, q);
                    } else {
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const unsigned m = ctx[l];
                            if (!(present_ & (1u << m))) return FG_BAD_DATA;
                            const unsigned slot = st[l] & 4095u;
                            const unsigned s = tables_->sym[m][slot];
                            st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) +
                                    (slot - unsigned(tables_->start[m][s]));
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
                        const unsigned slot = st[l] & 4095u;
                        const unsigned s = tables_->sym[m][slot];
                        st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) +
                                (slot - unsigned(tables_->start[m][s]));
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
            lits_ptr = lit_storage.get();
        }

        // Decode control plane: packed uint32_t (ll_slot | (ml_slot << 8) | (dist_slot << 16) | (align4 << 24)).
        std::unique_ptr<uint32_t[]> seq_storage;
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
            seq_storage.reset(new (std::nothrow) uint32_t[num_seqs]);
            if (!seq_storage) return FG_NO_MEMORY;
            uint32_t *sout = seq_storage.get();
            const uint8_t *sym_ll = tables_->sym[model_ll];
            const uint16_t *fr_ll = tables_->freq[model_ll], *st_ll = tables_->start[model_ll];
            const uint8_t *sym_ml = tables_->sym[model_ml];
            const uint16_t *fr_ml = tables_->freq[model_ml], *st_ml = tables_->start[model_ml];
            const uint8_t *sym_ds = tables_->sym[model_dist];
            const uint16_t *fr_ds = tables_->freq[model_dist], *st_ds = tables_->start[model_dist];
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
                    const uint8_t *sym_al = tables_->sym[v18_model_align];
                    const uint16_t *fr_al = tables_->freq[v18_model_align], *st_al = tables_->start[v18_model_align];
                    for (unsigned step = 0u; step < max_len; ++step) {
                        uint8_t ll_arr[32], ml_arr[32], ds_arr[32];
                        const bool full = step < min_len;
                        if (full && all_v18_ctrl && size_t(g_end - q) >= 256u) {
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = sym_ll[slot];
                                st[l] = unsigned(fr_ll[s]) * (st[l] >> 12) + (slot - unsigned(st_ll[s]));
                                ll_arr[l] = uint8_t(s);
                            }
                            refill(st, q);
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const unsigned m = v18_model_ml0 + (ll_arr[l] != 0u ? 1u : 0u);
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = tables_->sym[m][slot];
                                st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) + (slot - unsigned(tables_->start[m][s]));
                                ml_arr[l] = uint8_t(s);
                            }
                            refill(st, q);
                            bool any_al = false;
                            for (unsigned l = 0u; l < 32u; ++l) {
                                const unsigned m = v18_model_dist0 + (ml_arr[l] < 3u ? unsigned(ml_arr[l]) : 3u);
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = tables_->sym[m][slot];
                                st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) + (slot - unsigned(tables_->start[m][s]));
                                ds_arr[l] = uint8_t(s);
                                if (s >= v18_align_slot_min) any_al = true;
                            }
                            refill(st, q);
                            if (any_al) {
                                for (unsigned l = 0u; l < 32u; ++l) {
                                    unsigned al = 0u;
                                    if (ds_arr[l] >= v18_align_slot_min) {
                                        const unsigned slot = st[l] & 4095u;
                                        al = sym_al[slot];
                                        st[l] = unsigned(fr_al[al]) * (st[l] >> 12) + (slot - unsigned(st_al[al]));
                                    }
                                    sout[lane_off[l] + step] = uint32_t(ll_arr[l]) | (uint32_t(ml_arr[l]) << 8) |
                                                               (uint32_t(ds_arr[l]) << 16) | (al << 24);
                                }
                                // Non-aligned lanes were already normalized by the
                                // distance refill. The fourth round still has 64 bytes reserved.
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
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = sym_ll[slot];
                                st[l] = unsigned(fr_ll[s]) * (st[l] >> 12) + (slot - unsigned(st_ll[s]));
                                if (st[l] < fg::ans16_lower) {
                                    if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                    st[l] = (st[l] << 16) | rd16(q); q += 2;
                                }
                                ll_arr[l] = uint8_t(s);
                            }
                            for (unsigned l = 0u; l < 32u; ++l) {
                                if (!full && step >= lane_len[l]) continue;
                                const unsigned m = v18_model_ml0 + (ll_arr[l] != 0u ? 1u : 0u);
                                if (!(present_ & (1u << m))) return FG_BAD_DATA;
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = tables_->sym[m][slot];
                                st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) + (slot - unsigned(tables_->start[m][s]));
                                if (st[l] < fg::ans16_lower) {
                                    if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                    st[l] = (st[l] << 16) | rd16(q); q += 2;
                                }
                                ml_arr[l] = uint8_t(s);
                            }
                            for (unsigned l = 0u; l < 32u; ++l) {
                                if (!full && step >= lane_len[l]) continue;
                                const unsigned m = v18_model_dist0 + (ml_arr[l] < 3u ? unsigned(ml_arr[l]) : 3u);
                                if (!(present_ & (1u << m))) return FG_BAD_DATA;
                                const unsigned slot = st[l] & 4095u;
                                const unsigned s = tables_->sym[m][slot];
                                st[l] = unsigned(tables_->freq[m][s]) * (st[l] >> 12) + (slot - unsigned(tables_->start[m][s]));
                                if (st[l] < fg::ans16_lower) {
                                    if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                    st[l] = (st[l] << 16) | rd16(q); q += 2;
                                }
                                ds_arr[l] = uint8_t(s);
                            }
                            for (unsigned l = 0u; l < 32u; ++l) {
                                if (!full && step >= lane_len[l]) continue;
                                unsigned al = 0u;
                                if (ds_arr[l] >= v18_align_slot_min) {
                                    if (!(present_ & (1u << v18_model_align))) return FG_BAD_DATA;
                                    const unsigned slot = st[l] & 4095u;
                                    al = sym_al[slot];
                                    st[l] = unsigned(fr_al[al]) * (st[l] >> 12) + (slot - unsigned(st_al[al]));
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
                            const unsigned slot = st[l] & 4095u;
                            const unsigned s = sym_ll[slot];
                            st[l] = unsigned(fr_ll[s]) * (st[l] >> 12) + (slot - unsigned(st_ll[s]));
                            ll_arr[l] = uint8_t(s);
                        }
                        refill(st, q);
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const unsigned slot = st[l] & 4095u;
                            const unsigned s = sym_ml[slot];
                            st[l] = unsigned(fr_ml[s]) * (st[l] >> 12) + (slot - unsigned(st_ml[s]));
                            ml_arr[l] = uint8_t(s);
                        }
                        refill(st, q);
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const unsigned slot = st[l] & 4095u;
                            const unsigned s = sym_ds[slot];
                            st[l] = unsigned(fr_ds[s]) * (st[l] >> 12) + (slot - unsigned(st_ds[s]));
                            sout[lane_off[l] + step] = uint32_t(ll_arr[l]) |
                                                       (uint32_t(ml_arr[l]) << 8) |
                                                       (uint32_t(s) << 16);
                        }
                        refill(st, q);
                    } else {
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const unsigned slot = st[l] & 4095u;
                            const unsigned s = sym_ll[slot];
                            st[l] = unsigned(fr_ll[s]) * (st[l] >> 12) + (slot - unsigned(st_ll[s]));
                            if (st[l] < fg::ans16_lower) {
                                if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                st[l] = (st[l] << 16) | rd16(q);
                                q += 2;
                            }
                            ll_arr[l] = uint8_t(s);
                        }
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const unsigned slot = st[l] & 4095u;
                            const unsigned s = sym_ml[slot];
                            st[l] = unsigned(fr_ml[s]) * (st[l] >> 12) + (slot - unsigned(st_ml[s]));
                            if (st[l] < fg::ans16_lower) {
                                if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                st[l] = (st[l] << 16) | rd16(q);
                                q += 2;
                            }
                            ml_arr[l] = uint8_t(s);
                        }
                        for (unsigned l = 0u; l < 32u; ++l) {
                            const unsigned slot = st[l] & 4095u;
                            const unsigned s = sym_ds[slot];
                            st[l] = unsigned(fr_ds[s]) * (st[l] >> 12) + (slot - unsigned(st_ds[s]));
                            if (st[l] < fg::ans16_lower) {
                                if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                                st[l] = (st[l] << 16) | rd16(q);
                                q += 2;
                            }
                            sout[lane_off[l] + step] = uint32_t(ll_arr[l]) |
                                                       (uint32_t(ml_arr[l]) << 8) |
                                                       (uint32_t(s) << 16);
                        }
                    }
                }
                if (min_len < max_len) {
                    uint8_t ll_arr[32], ml_arr[32];
                    for (unsigned l = 0u; l < 32u; ++l) {
                        if (min_len >= lane_len[l]) continue;
                        const unsigned slot = st[l] & 4095u;
                        const unsigned s = sym_ll[slot];
                        st[l] = unsigned(fr_ll[s]) * (st[l] >> 12) + (slot - unsigned(st_ll[s]));
                        if (st[l] < fg::ans16_lower) {
                            if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                            st[l] = (st[l] << 16) | rd16(q);
                            q += 2;
                        }
                        ll_arr[l] = uint8_t(s);
                    }
                    for (unsigned l = 0u; l < 32u; ++l) {
                        if (min_len >= lane_len[l]) continue;
                        const unsigned slot = st[l] & 4095u;
                        const unsigned s = sym_ml[slot];
                        st[l] = unsigned(fr_ml[s]) * (st[l] >> 12) + (slot - unsigned(st_ml[s]));
                        if (st[l] < fg::ans16_lower) {
                            if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                            st[l] = (st[l] << 16) | rd16(q);
                            q += 2;
                        }
                        ml_arr[l] = uint8_t(s);
                    }
                    for (unsigned l = 0u; l < 32u; ++l) {
                        if (min_len >= lane_len[l]) continue;
                        const unsigned slot = st[l] & 4095u;
                        const unsigned s = sym_ds[slot];
                        st[l] = unsigned(fr_ds[s]) * (st[l] >> 12) + (slot - unsigned(st_ds[s]));
                        if (st[l] < fg::ans16_lower) {
                            if (size_t(g_end - q) < 2u) return FG_BAD_DATA;
                            st[l] = (st[l] << 16) | rd16(q);
                            q += 2;
                        }
                        sout[lane_off[l] + min_len] = uint32_t(ll_arr[l]) |
                                                      (uint32_t(ml_arr[l]) << 8) |
                                                      (uint32_t(s) << 16);
                    }
                }
                if (q != g_end) return FG_BAD_DATA;
                for (unsigned l = 0u; l < 32u; ++l)
                    if (st[l] != fg::ans16_lower) return FG_BAD_DATA;
            }
        }

        // Exact extra-bits section check.
        if (size_t(end - p) != extra_bytes) return FG_BAD_DATA;
        const byte *const extra_base = p;

        // Expand each tile in order.
        unsigned seq_cursor = 0u;
        unsigned lit_cursor = 0u;
        unsigned out_base = 0u;
        for (unsigned t = 0u; t < tile_count; ++t) {
            const unsigned tile_raw = std::min(fg::max_tile, raw - out_base);
            const unsigned ns = t_seqs[t];
            const unsigned nl = t_lits[t];
            const byte *ep = extra_base + t_extra_off[t];
            const byte *const eend = extra_base + t_extra_off[t + 1u];
            uint64_t bitbuf = 0ull;
            unsigned bits_avail = 0u;
            const unsigned history_out = history + out_base;

            fg::recent_distances recent;
            unsigned pos = 0u, lit_used = 0u;
            const byte *const tlits = lits_ptr + lit_cursor;
            byte *const tout = dst + out_base;

            for (unsigned s = 0u; s < ns; ++s) {
                const uint32_t packed_seq = seq_storage[seq_cursor + s];
                unsigned ll_base, ll_nb, ml_base, ml_nb, ds_base, ds_nb;
                if (!decode_ll_ml(packed_seq & 255u, ll_base, ll_nb) ||
                    !decode_ll_ml((packed_seq >> 8) & 255u, ml_base, ml_nb) ||
                    !decode_dist((packed_seq >> 16) & 255u, ds_base, ds_nb))
                    return FG_BAD_DATA;
                const bool use_al = has_v18_seq && ((packed_seq >> 16) & 255u) >= v18_align_slot_min;
                const unsigned ds_read_nb = use_al ? (ds_nb - 4u) : ds_nb;
                // Validated slots need at most 13 + 13 + 19 bits. Refill in
                // little-endian words when they fit, then handle a short tail.
                const unsigned len_nb = ll_nb + ml_nb;
                const unsigned total_nb = len_nb + ds_read_nb;
                while (bits_avail < total_nb) {
                    if (bits_avail <= 32u && size_t(eend - ep) >= 4u) {
                        bitbuf |= uint64_t(rd32(ep)) << bits_avail;
                        ep += 4;
                        bits_avail += 32u;
                    } else {
                        if (ep == eend) return FG_BAD_DATA;
                        bitbuf |= uint64_t(*ep++) << bits_avail;
                        bits_avail += 8u;
                    }
                }
                const unsigned ll_ex = unsigned(bitbuf) & ((1u << ll_nb) - 1u);
                const unsigned ml_ex = unsigned(bitbuf >> ll_nb) & ((1u << ml_nb) - 1u);
                unsigned ds_ex = unsigned(bitbuf >> len_nb) & ((1u << ds_read_nb) - 1u);
                bitbuf >>= total_nb;
                bits_avail -= total_nb;
                if (use_al) ds_ex = (ds_ex << 4) | ((packed_seq >> 24) & 15u);
                const unsigned ll = ll_base + ll_ex;
                const unsigned ml = ml_base + ml_ex + min_ml;
                const unsigned code = ds_base + ds_ex;
                if (ll > nl - lit_used || ll > tile_raw - pos || ml > tile_raw - pos - ll)
                    return FG_BAD_DATA;
                if (ll) {
                    if (sub) copy_sub_literals(tout + pos, tlits + lit_used, ll, recent.first);
                    else std::memcpy(tout + pos, tlits + lit_used, ll);
                    pos += ll;
                    lit_used += ll;
                }
                const unsigned dist = recent.resolve(code);
                const unsigned avail_hist = history_out + pos;
                if (!dist || dist > avail_hist) return FG_BAD_DATA;
                recent.use(dist);
                byte *const m_dst = tout + pos;
                const byte *const m_src = m_dst - dist;
                if (dist >= ml) {
                    std::memcpy(m_dst, m_src, ml);
                } else if (dist == 1u) {
                    std::memset(m_dst, m_src[0], ml);
                } else if (dist >= 8u) {
                    // Each individual copy is disjoint. Later chunks may read
                    // bytes produced by earlier chunks of this same match.
                    unsigned j = 0u;
                    for (; j + 8u <= ml; j += 8u)
                        std::memcpy(m_dst + j, m_src + j, 8u);
                    if (j < ml) std::memcpy(m_dst + j, m_src + j, ml - j);
                } else {
                    for (unsigned j = 0u; j < ml; ++j) m_dst[j] = m_src[j];
                }
                pos += ml;
            }
            // Tail literals fill remainder of tile.
            const unsigned tail_lits = tile_raw - pos;
            if (tail_lits != nl - lit_used) return FG_BAD_DATA;
            if (tail_lits) {
                if (sub) copy_sub_literals(tout + pos, tlits + lit_used, tail_lits, recent.first);
                else std::memcpy(tout + pos, tlits + lit_used, tail_lits);
            }
            // Verify exact consumption of tile's extra-bit bytes and zero padding bits.
            if (ep != eend || bits_avail >= 8u || bitbuf != 0ull) return FG_BAD_DATA;

            seq_cursor += ns;
            lit_cursor += nl;
            out_base += tile_raw;
        }

        if (has_bcj) return FG_OK; // caller applies inverse BCJ and verifies original Adler-32
        return adler32(dst, raw) == checksum ? FG_OK : FG_BAD_DATA;
    }
};

} // namespace fg::v16
