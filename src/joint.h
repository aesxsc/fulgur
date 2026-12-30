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

// Bijective GF(2) linear permutations M_k (k in {14, 15, 16}) over (F_2^k, XOR).
// Because M_k(a ^ b) == M_k(a) ^ M_k(b) and M_k is invertible, indexing
// table[M_k(node_key) ^ M_k(ctx)] preserves every adaptive collision bit-for-bit
// while mapping hot nodes 0..3 (both rank and run) into the SAME 64-byte cache line
// (low 5 bits, 32 x uint16_t). Columns 0..7 are identity << 5, so M_k(v) is
// simply ((v & 255) << 5) ^ hi[v >> 8] with zero final mask.
template <unsigned Bits>
struct JointPerm {
    static constexpr unsigned hi_count = 1u << (Bits - 8u);
    std::array<std::uint16_t, hi_count> hi{};
    std::array<std::uint16_t, 512> node{};

    constexpr JointPerm(const std::uint16_t (&hi_cols)[Bits - 8u]) {
        for (unsigned h = 0; h < hi_count; ++h) {
            unsigned acc = 0;
            for (unsigned b = 0; b < Bits - 8u; ++b)
                if ((h >> b) & 1u) acc ^= hi_cols[b];
            hi[h] = std::uint16_t(acc);
        }
        constexpr unsigned mask = (1u << Bits) - 1u;
        for (unsigned i = 0; i < 512u; ++i) {
            const unsigned x = i * 0x9e3779b1u;
            const unsigned k = (x ^ (x >> 16)) & mask;
            node[i] = std::uint16_t(((k & 255u) << 5) ^ hi[k >> 8]);
        }
    }
    inline unsigned map(unsigned v) const noexcept {
        constexpr unsigned hi_mask = hi_count - 1u;
        return ((v & 255u) << 5) ^ hi[(v >> 8) & hi_mask];
    }
};
inline constexpr std::uint16_t joint_hi_cols14[6] = {
    0x180eu, 0x2000u, 0x10dau, 0x2950u, 0x0669u, 0x3815u
};
inline constexpr std::uint16_t joint_hi_cols15[7] = {
    0x180eu, 0x2000u, 0x4000u, 0x2950u, 0x56b3u, 0x3815u, 0x50dau
};
inline constexpr std::uint16_t joint_hi_cols16[8] = {
    0x180eu, 0x2000u, 0x4000u, 0x8000u, 0x56b3u, 0x9145u, 0x50dau, 0xa950u
};
inline constexpr JointPerm<14> joint_perm14{joint_hi_cols14};
inline constexpr JointPerm<15> joint_perm15{joint_hi_cols15};
inline constexpr JointPerm<16> joint_perm16{joint_hi_cols16};
static_assert((joint_perm14.node[0] >> 5) == (joint_perm14.node[1] >> 5) &&
              (joint_perm14.node[0] >> 5) == (joint_perm14.node[2] >> 5) &&
              (joint_perm14.node[0] >> 5) == (joint_perm14.node[3] >> 5));
static_assert((joint_perm14.node[256] >> 5) == (joint_perm14.node[257] >> 5) &&
              (joint_perm14.node[256] >> 5) == (joint_perm14.node[258] >> 5) &&
              (joint_perm14.node[256] >> 5) == (joint_perm14.node[259] >> 5));
static_assert((joint_perm15.node[0] >> 5) == (joint_perm15.node[3] >> 5) &&
              (joint_perm15.node[256] >> 5) == (joint_perm15.node[259] >> 5));
static_assert((joint_perm16.node[0] >> 5) == (joint_perm16.node[3] >> 5) &&
              (joint_perm16.node[256] >> 5) == (joint_perm16.node[259] >> 5));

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
    alignas(64) Prob base[512];
    alignas(64) Prob local[8192];
    alignas(64) Prob recurrence[16384];
    alignas(64) Prob pattern[16384];
    alignas(64) Prob neighbor[32768];
    alignas(64) Prob joint[65536];
    alignas(64) Prob first[256][33];
    alignas(64) Prob second[512][33];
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
    static constexpr unsigned mix(unsigned a, unsigned b, unsigned c) {
        unsigned x = a * 0x9e3779b1u ^ b * 0x85ebca6bu ^ c * 0xc2b2ae35u;
        return x ^ (x >> 16);
    }

    template <bool Run, unsigned FixedNode, class Coder>
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((always_inline)) inline
#elif defined(_MSC_VER) && !defined(__CUDACC__)
    __forceinline
#else
    inline
#endif
    unsigned code_bit_fixed(Coder &coder, unsigned digit,
                            Prob *local_row, unsigned rec_p, unsigned pat_p,
                            unsigned nbr_p, unsigned pair_p, Mixer *weights,
                            unsigned first_ctx_base, unsigned second_ctx_base) {
        constexpr unsigned field = Run ? 256u : 0u;
        constexpr unsigned id = field + FixedNode;
        constexpr unsigned local_idx = FixedNode < 15u ? FixedNode : 15u;
        constexpr unsigned mix_off = 4u * (FixedNode < 7u ? FixedNode : 7u);
        constexpr unsigned f_off = 8u * (FixedNode < 15u ? FixedNode : 15u);
        constexpr unsigned s_off = 64u * (FixedNode < 3u ? FixedNode : 3u);
        auto &a = base[id];
        auto &b = local_row[local_idx];
        auto &c = recurrence[joint_perm14.node[id] ^ rec_p];
        auto &d = pattern[joint_perm14.node[id] ^ pat_p];
        auto &e = neighbor[joint_perm15.node[id] ^ nbr_p];
        auto &f = joint[joint_perm16.node[id] ^ pair_p];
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
        auto &mixer = weights[mix_off];
        const unsigned p = mixer.predict(input);
        auto *m = first[first_ctx_base + f_off];
        const unsigned p1 = (3u * p + map(m, p) + 2u) >> 2;
        auto *n = second[second_ctx_base + s_off];
        const unsigned p2 = (3u * p1 + map(n, p1) + 2u) >> 2;
        const unsigned v = transfer(coder, digit, p2);
        mixer.learn(input, (v ? 0 : 4096) - int(p));
        update(a, v, 6);
        update(b, v, 4);
        update(c, v, 5);
        update(d, v, 5);
        update(e, v, 5);
        update(f, v, 5);
        update(m[(p + 64u) >> 7], v, 6);
        update(n[(p1 + 64u) >> 7], v, 7);
        return v;
    }

    template <bool Run, class Coder>
#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((always_inline)) inline
#elif defined(_MSC_VER) && !defined(__CUDACC__)
    __forceinline
#else
    inline
#endif
    unsigned code_bit_impl(Coder &coder, unsigned node, unsigned digit,
                           Prob *local_row, unsigned rec_p, unsigned pat_p,
                           unsigned nbr_p, unsigned pair_p, Mixer *weights,
                           unsigned first_ctx_base, unsigned second_ctx_base) {
        constexpr unsigned field = Run ? 256u : 0u;
        const unsigned id = field + node;
        auto &a = base[id];
        auto &b = local_row[node < 15u ? node : 15u];
        auto &c = recurrence[joint_perm14.node[id] ^ rec_p];
        auto &d = pattern[joint_perm14.node[id] ^ pat_p];
        auto &e = neighbor[joint_perm15.node[id] ^ nbr_p];
        auto &f = joint[joint_perm16.node[id] ^ pair_p];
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
        auto &mixer = weights[4u * (node < 7u ? node : 7u)];
        const unsigned p = mixer.predict(input);
        auto *m = first[first_ctx_base + 8u * (node < 15u ? node : 15u)];
        const unsigned p1 = (3u * p + map(m, p) + 2u) >> 2;
        auto *n = second[second_ctx_base + 64u * (node < 3u ? node : 3u)];
        const unsigned p2 = (3u * p1 + map(n, p1) + 2u) >> 2;
        const unsigned v = transfer(coder, digit, p2);
        mixer.learn(input, (v ? 0 : 4096) - int(p));
        update(a, v, 6);
        update(b, v, 4);
        update(c, v, 5);
        update(d, v, 5);
        update(e, v, 5);
        update(f, v, 5);
        update(m[(p + 64u) >> 7], v, 6);
        update(n[(p1 + 64u) >> 7], v, 7);
        return v;
    }

    template <bool Run, class Coder>
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    unsigned code_bit_slow(Coder &coder, unsigned node, unsigned digit,
                           Prob *local_row, unsigned rec_p, unsigned pat_p,
                           unsigned nbr_p, unsigned pair_p, Mixer *weights,
                           unsigned first_ctx_base, unsigned second_ctx_base) {
        return code_bit_impl<Run>(coder, node, digit, local_row, rec_p, pat_p, nbr_p, pair_p,
                                  weights, first_ctx_base, second_ctx_base);
    }

    static inline void prefetch_ro(const void *p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(p, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T1);
#else
        (void)p;
#endif
    }

    static inline void prefetch_rw(const void *p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(p, 1, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0);
#else
        (void)p;
#endif
    }

    template <bool Run, class Coder>
    unsigned integer(Coder &coder, unsigned value, unsigned limit, unsigned symbol, unsigned next,
                     unsigned rank, unsigned age, unsigned nbr_p) {
        auto &h = history[symbol];
        const unsigned cross = Run ? cls(rank) + unsigned(rank != 0) : h.run & 7u;
        auto *local_row = local + symbol * 32u + (Run ? 16u : 0u);
        const unsigned previous = (Run ? h.run : h.rank) & 511u;
        auto *weights = mixers + (Run ? 32u : 0u) + std::min(cross, 3u);
        // Apply bijective GF(2) cache-line permutation once per integer.
        const unsigned rec_p = joint_perm14.map(mix(0, previous, cross));
        const unsigned pat_p = joint_perm14.map(mix(0, recent & 63u, cross));
        const unsigned pair_p = joint_perm16.map(mix(0, symbol, cross * 8u + age));
        const unsigned first_ctx_base = (Run ? 128u : 0u) + ((recent >> 3) & 7u);
        const unsigned second_ctx_base = (Run ? 256u : 0u) + 8u * age + (h.run & 7u);
        const auto bit_slow = [&](unsigned node, unsigned digit) {
            return code_bit_slow<Run>(coder, node, digit, local_row, rec_p, pat_p, nbr_p, pair_p,
                                      weights, first_ctx_base, second_ctx_base);
        };
        if (limit == 1 || !code_bit_fixed<Run, 0u>(coder, value > 1, local_row, rec_p, pat_p, nbr_p,
                                                   pair_p, weights, first_ctx_base, second_ctx_base))
            return 1;
        if (limit == 2 || !code_bit_fixed<Run, 1u>(coder, value > 2, local_row, rec_p, pat_p, nbr_p,
                                                   pair_p, weights, first_ctx_base, second_ctx_base))
            return 2;
        if (limit <= 4 || !code_bit_fixed<Run, 2u>(coder, value > 4, local_row, rec_p, pat_p, nbr_p,
                                                   pair_p, weights, first_ctx_base, second_ctx_base))
            return 3 + (limit > 3 && code_bit_fixed<Run, 3u>(coder, value == 4, local_row, rec_p, pat_p,
                                                             nbr_p, pair_p, weights, first_ctx_base,
                                                             second_ctx_base));
        // Encode floor(log2(value-3)) then a bounded suffix.
        unsigned x = value - 3, cap = limit - 3, k = 1;
        while ((2u << k) <= cap && bit_slow(3 + k, x >= (2u << k))) ++k;
        unsigned result = 1u << k;
        while (k) {
            --k;
            unsigned mask = 1u << k;
            if ((result | mask) <= cap && bit_slow(32 + k * 8 + ((result >> (k + 1)) & 7), !!(x & mask)))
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
            const unsigned nxt = list[1];
            const auto &hs = history[s];
            const unsigned age = cls(event - hs.time);
            const unsigned nbr_p = joint_perm15.map(mix(0, nxt, s));
            // Prefetch this symbol's run-mode neighbor & local lines while decoding rank.
            prefetch_rw(&neighbor[joint_perm15.node[256u] ^ nbr_p]);
            prefetch_rw(&local[s * 32u + 16u]);
            if constexpr (std::is_same_v<Coder, RangeWriter>) {
                if (coder.used >= coder.capacity) return false;
                r = ranks[at];
                length = 1;
                if (at + 1 < raw && input[at + 1] == s) {
                    ++length;
                    while (at + length < raw && input[at + length] == s) ++length;
                }
            } else if (!coder.valid)
                return false;
            unsigned gone = transfer(coder, !r, retire);
            if (gone)
                retire -= retire >> 8;
            else
                retire += (4095 - retire + 255) >> 8;
            if (!gone) r = integer<false>(coder, r, live - 1, s, nxt, 0, age, nbr_p);
            live -= gone;
            if (raw - at <= live) return false;
            // Now we already know the next event's (next_s, next_next)! Prefetch its
            // rank-mode probability cache lines before running integer<true>.
            if (live > 1) {
                const unsigned pos_next = gone ? live : r;
                const unsigned next_s = nxt;
                const unsigned next_next = (pos_next == 1u) ? s : list[2];
                const auto &hn = history[next_s];
                const unsigned n_age = cls((event + 1u) - hn.time);
                const unsigned n_cross = hn.run & 7u;
                const unsigned n_rec = joint_perm14.map(mix(0, hn.rank & 511u, n_cross));
                const unsigned n_nbr = joint_perm15.map(mix(0, next_next, next_s));
                const unsigned n_pair = joint_perm16.map(mix(0, next_s, n_cross * 8u + n_age));
                prefetch_rw(&recurrence[joint_perm14.node[0u] ^ n_rec]);
                prefetch_rw(&neighbor[joint_perm15.node[0u] ^ n_nbr]);
                prefetch_rw(&joint[joint_perm16.node[0u] ^ n_pair]);
                prefetch_rw(&local[next_s * 32u]);
            }
            length = integer<true>(coder, length, raw - at - live, s, nxt, r, age, nbr_p);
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
            if (pos == 1u) {
                list[0] = list[1];
                list[1] = Byte(s);
            } else if (pos == 2u) {
                list[0] = list[1];
                list[1] = list[2];
                list[2] = Byte(s);
            } else {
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
