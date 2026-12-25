#pragma once
#include "bwt_range.h"
#include <algorithm>
#include <atomic>
#include <array>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#include <cstring>
#include <memory>

namespace bwt {
constexpr unsigned joint_tile = 1u << 21;

struct Odds {
    // Approximate log2(p / (1-p)) in units of 1/128 bit. Use a
    // piecewise-linear logarithm and invert the same table by midpoint.
    short stretch[4096]{};
    std::uint16_t squash[3073]{};
    static constexpr int log2q(unsigned x) {
        int k = 0;
        while ((2u << k) <= x) ++k;
        return (k - 1) * 128 + int((x * 128) >> k);
    }
    constexpr Odds() {
        for (unsigned i = 1; i < 4096; ++i) stretch[i] = short(log2q(i) - log2q(4096 - i));
        unsigned i = 1;
        for (int j = -1536; j <= 1536; ++j) {
            while (i < 4095 && stretch[i] + stretch[i + 1] < 2 * j) ++i;
            squash[j + 1536] = std::uint16_t(i);
        }
    }
};
inline const Odds odds;

// One model per active worker. All contexts are formed before modifying
// the front of the list, so the decoder sees the same neighbor and age.
struct Joint {
    // Bias negative products before shifting to retain truncation toward zero.
    static int scale(int x, unsigned bits) {
        return (x + (x < 0 ? (1 << bits) - 1 : 0)) >> bits;
    }
    struct alignas(16) Mixer {
        short weights[8] = {512, 768, 768, 512, 512, 1024};
#if defined(__x86_64__) || defined(_M_X64)
        using Input = __m128i;
#elif defined(__aarch64__) || defined(_M_ARM64)
        using Input = int16x8_t;
#else
        using Input = const short *;
#endif
        unsigned predict(Input x) const {
#if defined(__x86_64__) || defined(_M_X64)
            const auto w = _mm_load_si128(reinterpret_cast<const __m128i *>(weights));
            auto dot = _mm_madd_epi16(w, x);
            dot = _mm_add_epi32(dot, _mm_srli_si128(dot, 8));
            const int sum = _mm_cvtsi128_si32(_mm_add_epi32(dot, _mm_srli_si128(dot, 4)));
#elif defined(__aarch64__) || defined(_M_ARM64)
            const int16x8_t w = vld1q_s16(weights);
            const int32x4_t prod = vmlal_s16(vmull_s16(vget_low_s16(w), vget_low_s16(x)),
                                             vget_high_s16(w), vget_high_s16(x));
            const int sum = vaddvq_s32(prod);
#else
            int sum = 0;
            for (unsigned i = 0; i < 6; ++i) sum += weights[i] * x[i];
#endif
            return odds.squash[1536 + std::clamp(scale(sum, 12), -1536, 1536)];
        }
        void learn(Input x, int error) {
#if defined(__x86_64__) || defined(_M_X64)
            const auto e = _mm_set1_epi16(short(error));
            const auto hi = _mm_mulhi_epi16(x, e);
            const auto lo = _mm_mullo_epi16(x, e);
            // A negative product with a nonzero remainder rounds up toward zero.
            const auto correction = _mm_andnot_si128(_mm_cmpeq_epi16(lo, _mm_setzero_si128()),
                                                      _mm_srai_epi16(hi, 15));
            auto *w = reinterpret_cast<__m128i *>(weights);
            auto next = _mm_add_epi16(_mm_load_si128(w), _mm_sub_epi16(hi, correction));
            next = _mm_max_epi16(next, _mm_set1_epi16(-8192));
            _mm_store_si128(w, _mm_min_epi16(next, _mm_set1_epi16(8192)));
#elif defined(__aarch64__) || defined(_M_ARM64)
            const int16x4_t e4 = vdup_n_s16(short(error));
            const int32x4_t p_lo = vmull_s16(vget_low_s16(x), e4);
            const int32x4_t p_hi = vmull_s16(vget_high_s16(x), e4);
            // Bias negative products by +65535 before >> 16 for exact truncation toward zero.
            const int32x4_t b_lo = vreinterpretq_s32_u32(
                vshrq_n_u32(vreinterpretq_u32_s32(vshrq_n_s32(p_lo, 31)), 16));
            const int32x4_t b_hi = vreinterpretq_s32_u32(
                vshrq_n_u32(vreinterpretq_u32_s32(vshrq_n_s32(p_hi, 31)), 16));
            const int16x8_t delta = vcombine_s16(vshrn_n_s32(vaddq_s32(p_lo, b_lo), 16),
                                                 vshrn_n_s32(vaddq_s32(p_hi, b_hi), 16));
            int16x8_t next = vaddq_s16(vld1q_s16(weights), delta);
            next = vmaxq_s16(next, vdupq_n_s16(-8192));
            vst1q_s16(weights, vminq_s16(next, vdupq_n_s16(8192)));
#else
            for (unsigned i = 0; i < 6; ++i)
                weights[i] = short(std::clamp(weights[i] + scale(x[i] * error, 16), -8192, 8192));
#endif
        }
    };
    Mixer mixers[64];
    using Prob = std::uint16_t;
    Prob base[512], local[8192], recurrence[16384], pattern[16384], neighbor[32768], joint[65536];
    Prob first[256][33], second[512][33];
    struct History {
        unsigned rank, run, time;
    };
    History history[256]{};
    unsigned recent = 0, event = 0;
    Prob retire = 4095;

    void reset() {
        std::fill_n(mixers, 64, Mixer{});
        std::fill_n(history, 256, History{});
        recent = event = 0;
        retire = 4095;
        for (auto &row : first) initialize(row);
        for (auto &row : second) initialize(row);
        std::fill_n(base, 512, 2048);
        std::fill_n(local, 8192, 2048);
        std::fill_n(recurrence, 16384, 2048);
        std::fill_n(pattern, 16384, 2048);
        std::fill_n(neighbor, 32768, 2048);
        std::fill_n(joint, 65536, 2048);
    }
    static void initialize(Prob *row) {
        for (unsigned i = 0; i <= 32; ++i) row[i] = std::clamp(i * 128, 1u, 4095u);
    }
    static unsigned map(Prob *row, unsigned p) {
        unsigned i = p >> 7, f = p & 127;
        return (row[i] * (128 - f) + row[i + 1] * f + 64) >> 7;
    }
    static unsigned cls(unsigned x) {
        static constexpr auto classes = [] {
            std::array<unsigned char, 256> table{};
            for (unsigned i = 2; i < 256; ++i) table[i] = table[i >> 1] + 1;
            return table;
        }();
        return classes[std::min(x, 255u)];
    }
    static void update(Prob &p, unsigned digit, unsigned shift) {
        // Round a negative adjustment toward zero, just like train().
        const int target = digit ? (1 << shift) - 1 : 4096;
        p = Prob(p + ((target - int(p)) >> shift));
    }
    static unsigned mix(unsigned a, unsigned b, unsigned c) {
        unsigned x = a * 0x9e3779b1u ^ b * 0x85ebca6bu ^ c * 0xc2b2ae35u;
        return x ^ (x >> 16);
    }
    template <class Coder>
    unsigned integer(Coder &coder, unsigned value, unsigned limit, unsigned symbol, unsigned next, bool run,
                     unsigned rank) {
        auto &h = history[symbol];
        const unsigned age = cls(event - h.time), field = run ? 256 : 0;
        const unsigned cross = run ? cls(rank) + unsigned(rank != 0) : h.run & 7;
        auto *local_row = local + symbol * 32 + 16 * run;
        const unsigned previous = (run ? h.run : h.rank) & 511;
        auto *weights = mixers + 32 * run + std::min(cross, 3u);
        // Folding x ^ (x >> 16) distributes over XOR. Cache the four
        // node-independent parts for the entire integer.
        const unsigned rec = mix(0, previous, cross);
        const unsigned pat = mix(0, recent & 63, cross);
        const unsigned nbr = mix(0, next, symbol);
        const unsigned pair = mix(0, symbol, cross * 8 + age);
        const unsigned context = (recent >> 3) & 7;
        const unsigned prior_run = h.run & 7;
        const auto bit = [this, &coder, field, local_row, rec, pat, nbr, pair, weights,
                          run, context, age, prior_run](unsigned node, unsigned digit) {
            const unsigned id = field + node;
            auto &a = base[id], &b = local_row[std::min(node, 15u)];
            const unsigned key = mix(id, 0, 0);
            auto &c = recurrence[(key ^ rec) & 16383];
            auto &d = pattern[(key ^ pat) & 16383];
            auto &e = neighbor[(key ^ nbr) & 32767];
            auto &f = joint[(key ^ pair) & 65535];
#if defined(__x86_64__) || defined(_M_X64)
            const auto input = _mm_setr_epi16(odds.stretch[a], odds.stretch[b], odds.stretch[c],
                                              odds.stretch[d], odds.stretch[e], odds.stretch[f], 0, 0);
#elif defined(__aarch64__) || defined(_M_ARM64)
            const short tmp[8] = {odds.stretch[a], odds.stretch[b], odds.stretch[c],
                                  odds.stretch[d], odds.stretch[e], odds.stretch[f], 0, 0};
            const int16x8_t input = vld1q_s16(tmp);
#else
            const short input[] = {odds.stretch[a], odds.stretch[b], odds.stretch[c],
                                   odds.stretch[d], odds.stretch[e], odds.stretch[f]};
#endif
            auto &mixer = weights[4 * std::min(node, 7u)];
            unsigned p = mixer.predict(input);
            auto *m = first[128 * run + 8 * std::min(node, 15u) + context];
            unsigned p1 = (3 * p + map(m, p) + 2) >> 2;
            auto *n = second[256 * run + 64 * std::min(node, 3u) + 8 * age + prior_run];
            unsigned p2 = (3 * p1 + map(n, p1) + 2) >> 2;
            unsigned v = transfer(coder, digit, p2);
            mixer.learn(input, (v ? 0 : 4096) - int(p));
            update(a, v, 6);
            update(b, v, 4);
            update(c, v, 5);
            update(d, v, 5);
            update(e, v, 5);
            update(f, v, 5);
            update(m[(p + 64) >> 7], v, 6);
            update(n[(p1 + 64) >> 7], v, 7);
            return v;
        };
        if (limit == 1 || !bit(0, value > 1)) return 1;
        if (limit == 2 || !bit(1, value > 2)) return 2;
        if (limit <= 4 || !bit(2, value > 4)) return 3 + (limit > 3 && bit(3, value == 4));
        // Encode floor(log2(value-3)) then a bounded suffix.
        unsigned x = value - 3, cap = limit - 3, k = 1;
        while ((2u << k) <= cap && bit(3 + k, x >= (2u << k))) ++k;
        unsigned result = 1u << k;
        while (k) {
            --k;
            unsigned mask = 1u << k;
            if ((result | mask) <= cap && bit(32 + k * 8 + ((result >> (k + 1)) & 7), !!(x & mask)))
                result |= mask;
        }
        return result + 3;
    }

    template <class Coder>
    bool events(Coder &coder, Byte *list, unsigned live, unsigned raw, const Byte *input, const Byte *ranks,
                Byte *output) {
        unsigned at = 0;
        while (live > 1) {
            unsigned s = list[0], r = 0, length = 0;
            if constexpr (std::is_same_v<Coder, RangeWriter>) {
                if (coder.used >= coder.capacity) return false;
                r = ranks[at];
                do ++length;
                while (at + length < raw && input[at + length] == s);
            } else if (!coder.valid)
                return false;
            unsigned gone = transfer(coder, !r, retire);
            if (gone)
                retire -= retire >> 8;
            else
                retire += (4095 - retire + 255) >> 8;
            if (!gone) r = integer(coder, r, live - 1, s, list[1], false, 0);
            live -= gone;
            if (raw - at <= live) return false;
            length = integer(coder, length, raw - at - live, s, list[1], true, r);
            if (output) {
                if (length == 1) output[at] = Byte(s);
                else std::memset(output + at, s, length);
            }
            at += length;
            auto &h = history[s];
            h.rank = h.rank * 8 + cls(r);
            h.run = h.run * 8 + cls(length);
            h.time = ++event;
            recent = recent * 64 + (h.rank & 7) * 8 + (h.run & 7);
            unsigned pos = gone ? live : r;
#if defined(__x86_64__) || defined(_M_X64)
            unsigned i = 0;
            for (; i + 16 <= pos; i += 16) {
                const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(list + i + 1));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(list + i), bytes);
            }
            for (; i < pos; ++i) list[i] = list[i + 1];
#elif defined(__aarch64__) || defined(_M_ARM64)
            unsigned i = 0;
            for (; i + 16 <= pos; i += 16)
                vst1q_u8(list + i, vld1q_u8(list + i + 1));
            for (; i < pos; ++i) list[i] = list[i + 1];
#else
            std::memmove(list, list + 1, pos);
#endif
            list[pos] = Byte(s);
        }
        if (output) std::memset(output + at, list[0], raw - at);
        return true;
    }
};

inline bool decode_joint(const Byte *src, unsigned size, Byte *out, unsigned raw,
                         std::atomic<bool> &exhausted, std::unique_ptr<Joint> &model) {
    RangeReader reader{src, size};
    if (!reader.begin()) return false;
    unsigned live = fixed(reader, 0, 8) + 1;
    if (live > raw) return false;
    Byte list[256];
    bool seen[256]{};
    for (unsigned i = 0; i < live; ++i) {
        list[i] = Byte(fixed(reader, 0, 8));
        if (seen[list[i]]) return false;
        seen[list[i]] = true;
    }
    if (!model) model.reset(new (std::nothrow) Joint);
    if (!model) {
        exhausted = true;
        return false;
    }
    model->reset();
    return model->events(reader, list, live, raw, nullptr, nullptr, out) && reader.finished();
}

inline unsigned encode_joint(const Byte *input, unsigned raw, Byte *out, Byte *ranks, Joint &model) {
    Byte list[256];
    unsigned live = reverse_runs(input, raw, ranks, list);
    RangeWriter writer{out, raw};
    fixed(writer, live - 1, 8);
    for (unsigned i = 0; i < live; ++i) fixed(writer, list[i], 8);
    model.reset();
    if (!model.events(writer, list, live, raw, input, ranks, nullptr)) return raw;
    return std::min(raw, writer.finish());
}
} // namespace bwt
