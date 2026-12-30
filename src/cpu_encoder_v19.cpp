#include "cpu_encoder.h"
#include "adler32.h"
#include "parallelism.h"
#include "v16_format.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace fg {
namespace {

using namespace v16;

constexpr unsigned hash_bits = 15u;
constexpr unsigned hash_slots = 1u << hash_bits;
constexpr unsigned seed_history = 1u << 19u;
constexpr unsigned seed_near = 1u << 16u;
constexpr unsigned chain_sbs = 8u; // 8 * 256 KiB = 2 MiB independent decode chain
constexpr unsigned chain_bytes = chain_sbs * sb_bytes;

inline uint32_t load32(const byte *p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t load64(const byte *p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void put16(byte *p, unsigned v) {
    p[0] = byte(v);
    p[1] = byte(v >> 8);
}

inline void put32(byte *p, unsigned v) {
    p[0] = byte(v);
    p[1] = byte(v >> 8);
    p[2] = byte(v >> 16);
    p[3] = byte(v >> 24);
}

struct MatchIndex {
    static constexpr unsigned position_mask = (1u << 24u) - 1u;
    struct Bucket {
        unsigned entries[4];
    };
    Bucket buckets[hash_slots]{};

    void clear() { std::memset(buckets, 0, sizeof(buckets)); }

    static uint32_t key4(uint32_t word) { return word * 2654435761u; }
    static unsigned tag(uint32_t k) { return (k << hash_bits) & ~position_mask; }
    static unsigned position(unsigned entry, unsigned t) { return (entry ^ t) - 1u; }

    const Bucket &find(uint32_t k) const { return buckets[k >> (32u - hash_bits)]; }

    Bucket add(uint32_t k, unsigned pos) {
        auto &b = buckets[k >> (32u - hash_bits)];
        const auto prev = b;
        b = {{(pos + 1u) | tag(k), prev.entries[0], prev.entries[1], prev.entries[2]}};
        return prev;
    }
};

unsigned match_length(const byte *a, const byte *b, unsigned limit) {
    unsigned len = 3u;
#if defined(_M_X64) || defined(__x86_64__) || \
    ((defined(__aarch64__) || defined(_M_ARM64)) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    while (limit - len >= 8u) {
        const uint64_t diff = load64(a + len) ^ load64(b + len);
        if (diff) {
#ifdef _MSC_VER
            unsigned long bit;
            _BitScanForward64(&bit, diff);
            return len + unsigned(bit / 8u);
#else
            return len + unsigned(__builtin_ctzll(diff)) / 8u;
#endif
        }
        len += 8u;
    }
#else
    while (limit - len >= 8u && load64(a + len) == load64(b + len)) len += 8u;
#endif
    while (len < limit && a[len] == b[len]) ++len;
    return len;
}

inline unsigned dist_cost_bits(unsigned code) {
    if (code < 3u) return 4u;
    if (code < 19u) return 8u;
    const unsigned x = code - 3u;
    const unsigned m = floor_log2(x);
    return 7u + m;
}

inline unsigned ll_cost_bits(unsigned x) {
    if (x < 16u) return 4u;
    return 4u + floor_log2(x);
}

inline unsigned ml_cost_bits(unsigned x) {
    if (x < 16u) return 4u;
    return 4u + floor_log2(x);
}

struct BitWriter {
    byte *base;
    size_t capacity;
    size_t pos = 0;
    uint64_t buf = 0;
    unsigned bits = 0;

    bool write(uint64_t val, unsigned nbits) {
        if (!nbits) return true;
        buf |= (val & ((1ull << nbits) - 1ull)) << bits;
        bits += nbits;
        while (bits >= 8u) {
            if (pos >= capacity) return false;
            base[pos++] = byte(buf);
            buf >>= 8;
            bits -= 8u;
        }
        return true;
    }

    bool flush() {
        if (bits) {
            if (pos >= capacity) return false;
            base[pos++] = byte(buf);
            buf = 0;
            bits = 0;
        }
        return true;
    }
};

struct RansCode {
    uint16_t freq = 0;
    uint16_t start = 0;
    uint32_t recip = 0;
};

struct GroupTables {
    RansCode codes[v18_num_models][256]{};
    byte header[v18_max_table_bytes]{};
    unsigned header_bytes = 0;
    bool use_lit8 = false;
};

void build_group_tables(unsigned hist[v18_num_models][256], GroupTables &G) {
    auto lit_cost = [](const unsigned h[256]) -> double {
        unsigned tot = 0u, u = 0u;
        for (unsigned s = 0u; s < 256u; ++s) {
            tot += h[s];
            u += (h[s] != 0u);
        }
        if (!tot) return 0.0;
        double bits = 0.0;
        const double lg = std::log2(double(tot));
        for (unsigned s = 0u; s < 256u; ++s) {
            if (h[s]) bits += double(h[s]) * (lg - std::log2(double(h[s])));
        }
        const unsigned hdr = (32u <= 1u + u ? 32u : 1u + u);
        return bits + double(hdr) * 8.0 + double(u) * 11.2;
    };
    unsigned h4[4][256]{};
    for (unsigned s = 0u; s < 256u; ++s) {
        h4[0][s] = hist[0][s];
        h4[1][s] = hist[1][s] + hist[2][s] + hist[3][s];
        h4[2][s] = hist[4][s] + hist[6][s];
        h4[3][s] = hist[5][s] + hist[7][s];
    }
    double c8 = 0.0, c4 = 0.0;
    for (unsigned m = 0u; m < 8u; ++m) c8 += lit_cost(hist[m]);
    for (unsigned m = 0u; m < 4u; ++m) c4 += lit_cost(h4[m]);
    G.use_lit8 = (c8 + 64.0 < c4);
    if (!G.use_lit8) {
        for (unsigned m = 0u; m < 4u; ++m) std::memcpy(hist[m], h4[m], sizeof(h4[m]));
        for (unsigned m = 4u; m < 8u; ++m) std::memset(hist[m], 0, sizeof(hist[m]));
    }

    unsigned present = 0u, bitmaps = 0u;
    byte model_buf[v18_num_models][544];
    unsigned model_len[v18_num_models]{};

    for (unsigned m = 0u; m < v18_num_models; ++m) {
        const unsigned alpha = v18_model_alphabet(m);
        unsigned total = 0u, used = 0u, peak = 0u, dominant = 0u;
        for (unsigned s = 0u; s < alpha; ++s) {
            const unsigned h = hist[m][s];
            if (!h) continue;
            total += h;
            ++used;
            if (h > peak) {
                peak = h;
                dominant = s;
            }
        }
        if (!total) continue;
        unsigned sum = 0u;
        uint16_t freqs[256]{};
        for (unsigned s = 0u; s < alpha; ++s) {
            const unsigned h = hist[m][s];
            if (!h) continue;
            const unsigned f = 1u + unsigned((uint64_t(h) * (4096u - used)) / total);
            freqs[s] = uint16_t(f);
            sum += f;
        }
        freqs[dominant] = uint16_t(freqs[dominant] + (4096u - sum));

        unsigned start = 0u;
        for (unsigned s = 0u; s < alpha; ++s) {
            const unsigned f = freqs[s];
            if (!f) continue;
            G.codes[m][s].freq = uint16_t(f);
            G.codes[m][s].start = uint16_t(start);
            G.codes[m][s].recip = f > 1u ? uint32_t((1ull << 32) / f) : 0xffffffffu;
            start += f;
        }

        const unsigned bmp_bytes = (alpha + 7u) / 8u;
        const bool dense = bmp_bytes <= 1u + used;
        byte *dst = model_buf[m];
        unsigned pos = 0u;
        if (dense) {
            std::memset(dst, 0, bmp_bytes);
            for (unsigned s = 0u; s < alpha; ++s) {
                if (freqs[s]) dst[s >> 3] |= byte(1u << (s & 7u));
            }
            pos = bmp_bytes;
            for (unsigned s = 0u; s < alpha; ++s) {
                const unsigned f = freqs[s];
                if (!f) continue;
                if (f < 128u) {
                    dst[pos++] = byte(f);
                } else {
                    dst[pos++] = byte((f & 127u) | 128u);
                    dst[pos++] = byte(f >> 7);
                }
            }
            bitmaps |= (1u << m);
        } else {
            dst[pos++] = byte(used - 1u);
            for (unsigned s = 0u; s < alpha; ++s) {
                const unsigned f = freqs[s];
                if (!f) continue;
                dst[pos++] = byte(s);
                if (f < 128u) {
                    dst[pos++] = byte(f);
                } else {
                    dst[pos++] = byte((f & 127u) | 128u);
                    dst[pos++] = byte(f >> 7);
                }
            }
        }
        present |= (1u << m);
        model_len[m] = pos;
    }

    G.header[0] = 0u; // span filled when serializing superblocks
    put16(G.header + 1, present);
    put16(G.header + 3, bitmaps);
    unsigned off = v18_group_header_bytes;
    for (unsigned m = 0u; m < v18_num_models; ++m) {
        if (!model_len[m]) continue;
        std::memcpy(G.header + off, model_buf[m], model_len[m]);
        off += model_len[m];
    }
    G.header_bytes = off;
}

inline bool rans16_step_32(uint32_t states[32], const RansCode codes[32],
                           const bool active[32], uint16_t *&out_w,
                           const uint16_t *floor_w) {
    // Renormalize in reverse lane order so wire order matches ascending lane refill.
    unsigned cnt = 0u;
    for (unsigned l = 0u; l < 32u; ++l) {
        if (active[l] && (states[l] >> 20) >= codes[l].freq) ++cnt;
    }
    if (cnt) {
        if (out_w - floor_w < ptrdiff_t(cnt)) return false;
        for (int l = 31; l >= 0; --l) {
            if (active[l] && (states[l] >> 20) >= codes[l].freq) {
                *--out_w = uint16_t(states[l] & 0xffffu);
                states[l] >>= 16;
            }
        }
    }
    for (unsigned l = 0u; l < 32u; ++l) {
        if (!active[l]) continue;
        const unsigned f = codes[l].freq;
        unsigned q = unsigned((uint64_t(states[l]) * uint64_t(codes[l].recip)) >> 32);
        unsigned r = states[l] - q * f;
        if (r >= f) {
            ++q;
            r -= f;
        }
        states[l] = (q << 12) + r + codes[l].start;
    }
    return true;
}

struct SBData {
    unsigned raw = 0;
    unsigned adler = 0;
    unsigned tile_count = 0;
    unsigned num_lits = 0;
    unsigned num_seqs = 0;
    unsigned extra_bytes = 0;
    unsigned lit_groups = 0;
    unsigned ctrl_groups = 0;
    uint16_t t_seqs[sb_tiles]{};
    uint16_t t_lits[sb_tiles]{};
    uint32_t t_extra_off[sb_tiles]{};
    std::vector<byte> lits;
    std::vector<uint32_t> seqs;
    std::vector<byte> extra;
    std::vector<byte> lit_streams[max_groups_per_stream];
    unsigned lit_words[max_groups_per_stream]{};
    std::vector<byte> ctrl_streams[max_groups_per_stream];
    unsigned ctrl_words[max_groups_per_stream]{};
    unsigned payload_bytes = 0;
    bool use_v19 = false;
};

void parse_superblock(const byte *chain_base, unsigned sb_off, unsigned sb_raw,
                      MatchIndex &index, SBData &sb, unsigned hist[v18_num_models][256]) {
    sb.raw = sb_raw;
    sb.adler = adler32(chain_base + sb_off, sb_raw);
    sb.tile_count = (sb_raw + wire_tile_bytes - 1u) / wire_tile_bytes;
    sb.lits.clear();
    sb.seqs.clear();
    if (sb.extra.size() < sb_raw + 64u) sb.extra.resize(sb_raw + 64u);
    BitWriter bw{sb.extra.data(), sb.extra.size()};

    const unsigned chain_limit = sb_off + sb_raw;

    for (unsigned t = 0u; t < sb.tile_count; ++t) {
        const unsigned tile_start = sb_off + t * wire_tile_bytes;
        const unsigned tile_raw = std::min(wire_tile_bytes, sb_raw - t * wire_tile_bytes);
        const unsigned tile_end = tile_start + tile_raw;
        const size_t lits_before = sb.lits.size();
        const size_t seqs_before = sb.seqs.size();
        sb.t_extra_off[t] = uint32_t(bw.pos);

        recent_distances recent;
        unsigned cursor = tile_start;
        unsigned anchor = tile_start;

        while (cursor + 4u <= tile_end) {
            const uint32_t word = load32(chain_base + cursor);
            const uint32_t key = MatchIndex::key4(word);
            const unsigned t_tag = MatchIndex::tag(key);
            const auto prev = index.add(key, cursor);

            unsigned best_dist = 0u, best_len = 0u;
            int best_gain = 0;

            const auto consider = [&](unsigned cand) {
                const unsigned dist = cursor - cand;
                if (!dist || dist > cursor) return;
                if (chain_base[cand] != chain_base[cursor] ||
                    chain_base[cand + 1u] != chain_base[cursor + 1u] ||
                    chain_base[cand + 2u] != chain_base[cursor + 2u])
                    return;
                const unsigned len = match_length(chain_base + cursor, chain_base + cand,
                                                  tile_end - cursor);
                if (len == 3u && dist > 8192u && dist != recent.first &&
                    dist != recent.second && dist != recent.third)
                    return;
                const unsigned code = recent.code(dist);
                const unsigned cost = ll_cost_bits(cursor - anchor) +
                                      ml_cost_bits(len - 3u) + dist_cost_bits(code);
                const int gain = int(len * 7u) - int(cost);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_dist = dist;
                    best_len = len;
                }
            };

            // Check repeat distances first (great for ML=3 and cheap codes).
            for (unsigned d : {recent.first, recent.second, recent.third}) {
                if (d && d <= cursor && best_len < 128u) consider(cursor - d);
            }
            for (unsigned entry : prev.entries) {
                const unsigned cand = MatchIndex::position(entry, t_tag);
                if (cand >= cursor) continue;
                if (load32(chain_base + cand) != word) continue;
                consider(cand);
                if (best_len >= 128u) break;
            }

            if (!best_dist) {
                const unsigned step = std::min(6u, 1u + (cursor - anchor) / 384u);
                cursor += step;
                continue;
            }

            // 1-step lazy match check for short matches.
            if (best_len <= 12u && cursor + 5u <= tile_end) {
                const unsigned next = cursor + 1u;
                const uint32_t next_word = load32(chain_base + next);
                const uint32_t next_key = MatchIndex::key4(next_word);
                const unsigned next_tag = MatchIndex::tag(next_key);
                const auto &nb = index.find(next_key);
                bool defer = false;
                auto check_next = [&](unsigned cand) {
                    const unsigned dist = next - cand;
                    if (!dist || dist > next) return false;
                    if (load32(chain_base + cand) != next_word) return false;
                    const unsigned len = match_length(chain_base + next, chain_base + cand,
                                                      tile_end - next);
                    const unsigned code = recent.code(dist);
                    const unsigned cost = ll_cost_bits(next - anchor) +
                                          ml_cost_bits(len - 3u) + dist_cost_bits(code) + 4u;
                    return int(len * 7u) - int(cost) > best_gain;
                };
                for (unsigned d : {recent.first, recent.second, recent.third}) {
                    if (d && d <= next && check_next(next - d)) { defer = true; break; }
                }
                if (!defer) {
                    for (unsigned entry : nb.entries) {
                        const unsigned cand = MatchIndex::position(entry, next_tag);
                        if (cand < next && check_next(cand)) { defer = true; break; }
                    }
                }
                if (defer) {
                    cursor = next;
                    continue;
                }
            }

            // Backward extend match over preceding unmatched literals.
            while (cursor > anchor && cursor > best_dist &&
                   chain_base[cursor - 1u] == chain_base[cursor - best_dist - 1u]) {
                --cursor;
                ++best_len;
            }

            const unsigned ll = cursor - anchor;
            if (ll) sb.lits.insert(sb.lits.end(), chain_base + anchor, chain_base + cursor);

            unsigned ll_s, ll_t, ll_b, ml_s, ml_t, ml_b, ds_s, ds_t, ds_b, al_s = 0u;
            encode_ll_ml(ll, ll_s, ll_t, ll_b);
            encode_ll_ml(best_len - 3u, ml_s, ml_t, ml_b);
            encode_dist(recent.code(best_dist), ds_s, ds_t, ds_b);
            if (ds_s >= v18_align_slot_min) {
                al_s = ds_t & 15u;
                ds_t >>= 4;
                ds_b -= 4u;
            }
            sb.seqs.push_back(ll_s | (ml_s << 8) | (ds_s << 16) | (al_s << 24));
            bw.write(ll_t, ll_b);
            bw.write(ml_t, ml_b);
            bw.write(ds_t, ds_b);

            ++hist[v18_model_ll][ll_s];
            ++hist[v18_model_ml0 + (ll_s != 0u ? 1u : 0u)][ml_s];
            ++hist[v18_model_dist0 + std::min(ml_s, 3u)][ds_s];
            if (ds_s >= v18_align_slot_min) ++hist[v18_model_align][al_s];

            recent.use(best_dist);
            const unsigned match_end = cursor + best_len;
            if (best_len < 16u) {
                const unsigned first_ins = std::min(cursor + 2u, match_end > 3u ? match_end - 3u : cursor);
                if (first_ins + 4u <= chain_limit)
                    index.add(MatchIndex::key4(load32(chain_base + first_ins)), first_ins);
            }
            if (match_end >= 2u && match_end + 2u <= chain_limit)
                index.add(MatchIndex::key4(load32(chain_base + match_end - 2u)), match_end - 2u);

            cursor = match_end;
            anchor = match_end;
        }

        if (anchor < tile_end) {
            sb.lits.insert(sb.lits.end(), chain_base + anchor, chain_base + tile_end);
        }
        bw.flush();
        sb.t_seqs[t] = uint16_t(sb.seqs.size() - seqs_before);
        sb.t_lits[t] = uint16_t(sb.lits.size() - lits_before);
    }

    sb.num_lits = unsigned(sb.lits.size());
    sb.num_seqs = unsigned(sb.seqs.size());
    sb.extra_bytes = unsigned(bw.pos);
    sb.lit_groups = select_lit_groups(sb.num_lits);
    sb.ctrl_groups = select_ctrl_groups(sb.num_seqs);

    // Accumulate literal histograms matching exact per-lane context reset (ctx = 2 at lane start).
    if (sb.lit_groups > 0u) {
        for (unsigned g = 0u; g < sb.lit_groups; ++g) {
            const unsigned g0 = (g * sb.num_lits) / sb.lit_groups;
            const unsigned g1 = ((g + 1u) * sb.num_lits) / sb.lit_groups;
            const unsigned gn = g1 - g0;
            for (unsigned l = 0u; l < 32u; ++l) {
                const unsigned i0 = g0 + (l * gn) / 32u;
                const unsigned i1 = g0 + ((l + 1u) * gn) / 32u;
                unsigned ctx = 4u;
                for (unsigned i = i0; i < i1; ++i) {
                    const byte sym = sb.lits[i];
                    ++hist[ctx][sym];
                    ctx = raw_lit_ctx8(sym);
                }
            }
        }
    }
}

bool encode_sb_streams(SBData &sb, const GroupTables &G, std::vector<uint16_t> &stage) {
    unsigned payload = sb_header_bytes + sb.tile_count * tile_dir_bytes + sb.extra_bytes;

    // 1. Literal streams
    if (sb.lit_groups == 0u) {
        payload += sb.num_lits;
    } else {
        payload += 4u * sb.lit_groups;
        const unsigned cap_bytes = sb.raw / sb.lit_groups + 4096u;
        const size_t want_stage = cap_bytes / 2u + 64u;
        if (stage.size() < want_stage) stage.resize(want_stage);
        for (unsigned g = 0u; g < sb.lit_groups; ++g) {
            const unsigned g0 = (g * sb.num_lits) / sb.lit_groups;
            const unsigned g1 = ((g + 1u) * sb.num_lits) / sb.lit_groups;
            const unsigned gn = g1 - g0;
            const unsigned common = gn / 32u;
            unsigned i0[32], lane_len[32];
            for (unsigned l = 0u; l < 32u; ++l) {
                i0[l] = g0 + (l * gn) / 32u;
                const unsigned i1 = g0 + ((l + 1u) * gn) / 32u;
                lane_len[l] = i1 - i0[l];
            }
            uint32_t states[32];
            for (unsigned l = 0u; l < 32u; ++l) states[l] = fg::ans16_lower;
            const uint16_t *floor_w = stage.data();
            uint16_t *end_w = stage.data() + stage.size();
            uint16_t *out_w = end_w;

            RansCode c[32];
            bool act[32];
            const bool use_lit8 = G.use_lit8;
            const unsigned init_ctx = use_lit8 ? 4u : 2u;
            if (gn & 31u) {
                for (unsigned l = 0u; l < 32u; ++l) {
                    act[l] = lane_len[l] > common;
                    if (act[l]) {
                        const unsigned sym = sb.lits[i0[l] + common];
                        const unsigned ctx = common
                            ? (use_lit8 ? raw_lit_ctx8(sb.lits[i0[l] + common - 1u])
                                        : raw_lit_ctx(sb.lits[i0[l] + common - 1u]))
                            : init_ctx;
                        c[l] = G.codes[ctx][sym];
                    }
                }
                if (!rans16_step_32(states, c, act, out_w, floor_w)) return false;
            }
            for (unsigned l = 0u; l < 32u; ++l) act[l] = true;
            for (unsigned step = common; step > 1u; --step) {
                for (unsigned l = 0u; l < 32u; ++l) {
                    const unsigned sym = sb.lits[i0[l] + step - 1u];
                    const unsigned ctx = use_lit8 ? raw_lit_ctx8(sb.lits[i0[l] + step - 2u])
                                                  : raw_lit_ctx(sb.lits[i0[l] + step - 2u]);
                    c[l] = G.codes[ctx][sym];
                }
                if (!rans16_step_32(states, c, act, out_w, floor_w)) return false;
            }
            if (common) {
                for (unsigned l = 0u; l < 32u; ++l) {
                    c[l] = G.codes[init_ctx][sb.lits[i0[l]]];
                }
                if (!rans16_step_32(states, c, act, out_w, floor_w)) return false;
            }
            const unsigned words = unsigned(end_w - out_w);
            sb.lit_words[g] = words;
            sb.lit_streams[g].resize(128u + 2u * words);
            for (unsigned l = 0u; l < 32u; ++l) put32(sb.lit_streams[g].data() + 4u * l, states[l]);
            for (unsigned w = 0u; w < words; ++w) put16(sb.lit_streams[g].data() + 128u + 2u * w, out_w[w]);
            payload += 128u + 2u * words;
        }
    }

    // 2. Control streams
    if (sb.ctrl_groups > 0u) {
        payload += 4u * sb.ctrl_groups;
        const unsigned cap_bytes = sb.raw / sb.ctrl_groups + 4096u;
        const size_t want_stage = cap_bytes / 2u + 64u;
        if (stage.size() < want_stage) stage.resize(want_stage);
        for (unsigned g = 0u; g < sb.ctrl_groups; ++g) {
            const unsigned g0 = (g * sb.num_seqs) / sb.ctrl_groups;
            const unsigned g1 = ((g + 1u) * sb.num_seqs) / sb.ctrl_groups;
            const unsigned gn = g1 - g0;
            const unsigned max_len = (gn + 31u) / 32u;
            unsigned i0[32], lane_len[32];
            for (unsigned l = 0u; l < 32u; ++l) {
                i0[l] = g0 + (l * gn) / 32u;
                const unsigned i1 = g0 + ((l + 1u) * gn) / 32u;
                lane_len[l] = i1 - i0[l];
            }
            uint32_t states[32];
            for (unsigned l = 0u; l < 32u; ++l) states[l] = fg::ans16_lower;
            const uint16_t *floor_w = stage.data();
            uint16_t *end_w = stage.data() + stage.size();
            uint16_t *out_w = end_w;

            RansCode c_al[32], c_ds[32], c_ml[32], c_ll[32];
            bool act[32], act_al[32];
            for (int step = int(max_len) - 1; step >= 0; --step) {
                bool any_al = false;
                for (unsigned l = 0u; l < 32u; ++l) {
                    act[l] = unsigned(step) < lane_len[l];
                    act_al[l] = false;
                    if (act[l]) {
                        const uint32_t seq = sb.seqs[i0[l] + unsigned(step)];
                        const unsigned ll_s = seq & 255u;
                        const unsigned ml_s = (seq >> 8) & 255u;
                        const unsigned ds_s = (seq >> 16) & 255u;
                        const unsigned al_s = (seq >> 24) & 15u;
                        c_ll[l] = G.codes[v18_model_ll][ll_s];
                        c_ml[l] = G.codes[v18_model_ml0 + (ll_s != 0u ? 1u : 0u)][ml_s];
                        c_ds[l] = G.codes[v18_model_dist0 + std::min(ml_s, 3u)][ds_s];
                        if (ds_s >= v18_align_slot_min) {
                            act_al[l] = true;
                            any_al = true;
                            c_al[l] = G.codes[v18_model_align][al_s];
                        }
                    }
                }
                if (any_al && !rans16_step_32(states, c_al, act_al, out_w, floor_w)) return false;
                if (!rans16_step_32(states, c_ds, act, out_w, floor_w)) return false;
                if (!rans16_step_32(states, c_ml, act, out_w, floor_w)) return false;
                if (!rans16_step_32(states, c_ll, act, out_w, floor_w)) return false;
            }
            const unsigned words = unsigned(end_w - out_w);
            sb.ctrl_words[g] = words;
            sb.ctrl_streams[g].resize(128u + 2u * words);
            for (unsigned l = 0u; l < 32u; ++l) put32(sb.ctrl_streams[g].data() + 4u * l, states[l]);
            for (unsigned w = 0u; w < words; ++w) put16(sb.ctrl_streams[g].data() + 128u + 2u * w, out_w[w]);
            payload += 128u + 2u * words;
        }
    }

    sb.payload_bytes = payload;
    return true;
}

void write_superblock_record(byte *&out, const byte *raw_src, const SBData &sb,
                             const GroupTables &G, bool linked, bool install_tables,
                             unsigned span) {
    const unsigned link_bit = linked ? fg::linked_flag : 0u;
    if (!sb.use_v19) {
        put32(out, sb.raw);
        put32(out + 4, sb.raw | link_bit);
        put32(out + 8, sb.adler);
        std::memcpy(out + fg::record, raw_src, sb.raw);
        out += fg::record + sb.raw;
        return;
    }
    const unsigned tbl_bytes = install_tables ? G.header_bytes : 0u;
    const unsigned total_payload = tbl_bytes + sb.payload_bytes;
    const unsigned flags = fg::shared_rans_flag | link_bit |
                           (install_tables ? fg::shared_rans_install_flag : 0u);
    put32(out, sb.raw);
    put32(out + 4, total_payload | flags);
    put32(out + 8, sb.adler);
    byte *cur = out + fg::record;
    if (install_tables) {
        std::memcpy(cur, G.header, G.header_bytes);
        cur[0] = byte(span);
        cur += G.header_bytes;
    }
    put32(cur, sb.num_lits);
    put32(cur + 4, sb.num_seqs);
    put32(cur + 8, sb.extra_bytes);
    cur[12] = byte(sb.tile_count);
    cur[13] = byte(sb.lit_groups);
    cur[14] = byte(sb.ctrl_groups);
    cur[15] = byte(sb_flag_ml3 | sb_flag_v18_seq | (G.use_lit8 ? sb_flag_lit8 : 0u));
    cur += sb_header_bytes;
    for (unsigned t = 0u; t < sb.tile_count; ++t) {
        put16(cur, sb.t_seqs[t]);
        put16(cur + 2, sb.t_lits[t]);
        put32(cur + 4, sb.t_extra_off[t]);
        cur += tile_dir_bytes;
    }
    if (sb.lit_groups == 0u) {
        if (sb.num_lits) {
            std::memcpy(cur, sb.lits.data(), sb.num_lits);
            cur += sb.num_lits;
        }
    } else {
        for (unsigned g = 0u; g < sb.lit_groups; ++g) {
            put32(cur, sb.lit_words[g]);
            cur += 4;
        }
        for (unsigned g = 0u; g < sb.lit_groups; ++g) {
            std::memcpy(cur, sb.lit_streams[g].data(), sb.lit_streams[g].size());
            cur += sb.lit_streams[g].size();
        }
    }
    if (sb.ctrl_groups > 0u) {
        for (unsigned g = 0u; g < sb.ctrl_groups; ++g) {
            put32(cur, sb.ctrl_words[g]);
            cur += 4;
        }
        for (unsigned g = 0u; g < sb.ctrl_groups; ++g) {
            std::memcpy(cur, sb.ctrl_streams[g].data(), sb.ctrl_streams[g].size());
            cur += sb.ctrl_streams[g].size();
        }
    }
    if (sb.extra_bytes) {
        std::memcpy(cur, sb.extra.data(), sb.extra_bytes);
        cur += sb.extra_bytes;
    }
    out = cur;
}

struct GroupJob {
    unsigned chain_start = 0; // byte offset in src of the 2 MiB chain
    unsigned group_off = 0;   // byte offset within chain (0, 512K, 1M, 1.5M)
    unsigned group_raw = 0;   // bytes in this 1-2 SB group
    bool first_in_chain = false;
    std::vector<byte> encoded;
    fg_status status = FG_OK;
};

struct V19Scratch {
    MatchIndex index;
    SBData sbs[group_sbs];
    GroupTables tables;
    std::vector<uint16_t> stage;
};

void encode_group(const byte *src, GroupJob &job, V19Scratch &scratch) noexcept try {
    const byte *chain_base = src + job.chain_start;
    scratch.index.clear();
    // Seed history from preceding bytes within the same 2 MiB decode chain.
    const unsigned far_start = job.group_off - std::min(job.group_off, seed_history);
    const unsigned near_start = job.group_off - std::min(job.group_off, seed_near);
    for (unsigned pos = far_start; pos + 4u <= near_start; pos += 8u)
        scratch.index.add(MatchIndex::key4(load32(chain_base + pos)), pos);
    for (unsigned pos = near_start; pos + 4u <= job.group_off; pos += 4u)
        scratch.index.add(MatchIndex::key4(load32(chain_base + pos)), pos);

    const unsigned parts = (job.group_raw + sb_bytes - 1u) / sb_bytes;
    auto &sbs = scratch.sbs;
    unsigned hist[v18_num_models][256]{};
    for (unsigned p = 0u; p < parts; ++p) {
        sbs[p].use_v19 = false;
        const unsigned sb_off = job.group_off + p * sb_bytes;
        const unsigned sb_raw = std::min(sb_bytes, job.group_raw - p * sb_bytes);
        parse_superblock(chain_base, sb_off, sb_raw, scratch.index, sbs[p], hist);
    }

    GroupTables &G = scratch.tables;
    build_group_tables(hist, G);

    bool ok[group_sbs]{};
    for (unsigned p = 0u; p < parts; ++p) {
        ok[p] = encode_sb_streams(sbs[p], G, scratch.stage);
    }

    // Decide compression vs verbatim per superblock while respecting CpuGroup::valid() span rules.
    const bool has_tables = G.header_bytes > v18_group_header_bytes;
    bool install[group_sbs]{};
    unsigned span[group_sbs]{};
    if (has_tables && parts == 2u) {
        const bool s0_fits = ok[0] && (G.header_bytes + sbs[0].payload_bytes <= sbs[0].raw + v18_max_table_bytes);
        const bool c0 = ok[0] && (G.header_bytes + sbs[0].payload_bytes < sbs[0].raw);
        const bool c1 = ok[1] && (sbs[1].payload_bytes < sbs[1].raw);
        const bool both_worth = s0_fits && c1 &&
            (G.header_bytes + sbs[0].payload_bytes + sbs[1].payload_bytes < sbs[0].raw + sbs[1].raw);
        if (both_worth) {
            sbs[0].use_v19 = true;
            sbs[1].use_v19 = true;
            install[0] = true;
            span[0] = 2u;
        } else if (c0) {
            sbs[0].use_v19 = true;
            install[0] = true;
            span[0] = 1u;
        } else if (ok[1] && (G.header_bytes + sbs[1].payload_bytes < sbs[1].raw)) {
            sbs[1].use_v19 = true;
            install[1] = true;
            span[1] = 1u;
        }
    } else if (has_tables && parts == 1u) {
        if (ok[0] && (G.header_bytes + sbs[0].payload_bytes < sbs[0].raw)) {
            sbs[0].use_v19 = true;
            install[0] = true;
            span[0] = 1u;
        }
    }

    size_t total_out = 0;
    for (unsigned p = 0u; p < parts; ++p) {
        total_out += fg::record + (sbs[p].use_v19
                                       ? (install[p] ? G.header_bytes : 0u) + sbs[p].payload_bytes
                                       : sbs[p].raw);
    }
    job.encoded.resize(total_out);
    byte *out = job.encoded.data();
    for (unsigned p = 0u; p < parts; ++p) {
        const bool linked = !(job.first_in_chain && p == 0u);
        write_superblock_record(out, chain_base + job.group_off + p * sb_bytes,
                                sbs[p], G, linked, install[p], span[p]);
    }
    job.status = FG_OK;
} catch (const std::bad_alloc &) {
    job.status = FG_NO_MEMORY;
}

} // namespace

struct CpuV19Encoder {
    unsigned max_workers = 1u;
    std::vector<std::unique_ptr<V19Scratch>> scratches;
    std::vector<GroupJob> jobs;
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    const byte *active_src = nullptr;
    unsigned active_jobs = 0u;
    unsigned active_bg_limit = 0u;
    std::atomic<unsigned> next_job{0u};
    unsigned epoch = 0u;
    unsigned busy_workers = 0u;
    bool stopping = false;

    explicit CpuV19Encoder(unsigned max_threads) {
        const unsigned avail = max_threads ? std::min(max_threads, fg::available_threads())
                                           : fg::available_threads();
        max_workers = std::min<unsigned>(16u, std::max<unsigned>(1u, avail));
    }

    ~CpuV19Encoder() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
            ++epoch;
        }
        cv_work.notify_all();
        for (auto &t : threads) {
            if (t.joinable()) t.join();
        }
    }

    bool ensure_workers(unsigned want) noexcept try {
        want = std::min(want, max_workers);
        while (scratches.size() < want) {
            std::unique_ptr<V19Scratch> s(new (std::nothrow) V19Scratch);
            if (!s) return !scratches.empty();
            scratches.push_back(std::move(s));
        }
        const unsigned start_epoch = epoch;
        while (threads.size() + 1u < scratches.size()) {
            const unsigned wid = unsigned(threads.size() + 1u);
            try {
                threads.emplace_back([this, wid, start_epoch]() { worker_loop(wid, start_epoch); });
            } catch (...) {
                break;
            }
        }
        return !scratches.empty();
    } catch (...) {
        return !scratches.empty();
    }

    void worker_loop(unsigned wid, unsigned seen_epoch) {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                cv_work.wait(lock, [&]() {
                    return stopping || (epoch != seen_epoch && wid <= active_bg_limit);
                });
                if (stopping) return;
                seen_epoch = epoch;
            }
            auto &scratch = *scratches[wid];
            const byte *src = active_src;
            const unsigned n = active_jobs;
            for (;;) {
                const unsigned idx = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n) break;
                encode_group(src, jobs[idx], scratch);
            }
            {
                std::lock_guard<std::mutex> lock(mu);
                if (--busy_workers == 0u) cv_done.notify_one();
            }
        }
    }

    fg_status compress(const byte *src, unsigned size, byte *dst, size_t capacity,
                       unsigned *written, unsigned active_threads = 0) noexcept try {
        *written = 0;
        if (!size) return FG_OK;
        if (size > batch) return FG_INVALID_ARGUMENT;

        const unsigned limit = active_threads ? std::min(active_threads, max_workers) : max_workers;

        fg_status struct_status = FG_OK;
        if (cpu_try_structured_compress(src, size, dst, capacity, written, struct_status, limit)) {
            return struct_status;
        }

        const unsigned group_bytes = group_sbs * sb_bytes; // 512 KiB
        const unsigned count = (size + group_bytes - 1u) / group_bytes;
        if (jobs.size() < count) jobs.resize(count);
        unsigned idx = 0u;
        for (unsigned chain = 0u; chain < size; chain += chain_bytes) {
            const unsigned chain_len = std::min(chain_bytes, size - chain);
            for (unsigned off = 0u; off < chain_len; off += group_bytes) {
                auto &j = jobs[idx++];
                j.chain_start = chain;
                j.group_off = off;
                j.group_raw = std::min(group_bytes, chain_len - off);
                j.first_in_chain = (off == 0u);
                j.status = FG_OK;
            }
        }

        const unsigned want_workers = std::min(count, limit);
        if (!ensure_workers(want_workers)) return FG_NO_MEMORY;
        const unsigned bg_threads = std::min<unsigned>(
            unsigned(threads.size()), want_workers > 0u ? want_workers - 1u : 0u);
        if (count <= 1u || bg_threads == 0u) {
            for (unsigned i = 0u; i < count; ++i) encode_group(src, jobs[i], *scratches[0]);
        } else {
            {
                std::lock_guard<std::mutex> lock(mu);
                active_src = src;
                active_jobs = count;
                active_bg_limit = bg_threads;
                next_job.store(0u, std::memory_order_relaxed);
                busy_workers = bg_threads;
                ++epoch;
            }
            cv_work.notify_all();
            for (;;) {
                const unsigned j = next_job.fetch_add(1u, std::memory_order_relaxed);
                if (j >= count) break;
                encode_group(src, jobs[j], *scratches[0]);
            }
            std::unique_lock<std::mutex> lock(mu);
            cv_done.wait(lock, [&]() { return busy_workers == 0u; });
        }

        size_t total = 0;
        for (unsigned i = 0u; i < count; ++i) {
            if (jobs[i].status != FG_OK) return jobs[i].status;
            total += jobs[i].encoded.size();
        }
        if (total > capacity) return FG_NO_SPACE;
        byte *out = dst;
        for (unsigned i = 0u; i < count; ++i) {
            std::memcpy(out, jobs[i].encoded.data(), jobs[i].encoded.size());
            out += jobs[i].encoded.size();
        }
        *written = unsigned(total);
        return FG_OK;
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
};

fg_status cpu_v19_create(CpuV19Encoder **encoder, unsigned max_threads) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    *encoder = new (std::nothrow) CpuV19Encoder(max_threads);
    return *encoder ? FG_OK : FG_NO_MEMORY;
}

void cpu_v19_destroy(CpuV19Encoder *encoder) {
    delete encoder;
}

fg_status cpu_v19_compress(CpuV19Encoder *encoder, const byte *src, unsigned size, byte *dst,
                           size_t capacity, unsigned *written, unsigned active_threads) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    return encoder->compress(src, size, dst, capacity, written, active_threads);
}

} // namespace fg
