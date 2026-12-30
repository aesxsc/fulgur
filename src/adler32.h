#pragma once
#include "internal.h"
#include <algorithm>
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDACC__)
#include <immintrin.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace fg {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
__attribute__((target("avx2")))
inline unsigned adler32_hsum256(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return unsigned(_mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4))));
}

__attribute__((target("avx2")))
inline unsigned adler32_avx2(const byte *src, size_t size) {
    unsigned a = 1, b = 0;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1);
    while (size) {
        unsigned count = unsigned(std::min<size_t>(size, 5552));
        size -= count;
        if (count >= 64) {
            __m256i sums = zero, prefixes = zero, weighted = zero;
            const unsigned vector_bytes = count & ~31u;
            for (unsigned offset = 0; offset < vector_bytes; offset += 32) {
                const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + offset));
                prefixes = _mm256_add_epi32(prefixes, sums);
                sums = _mm256_add_epi32(sums, _mm256_sad_epu8(bytes, zero));
                const __m256i prod = _mm256_maddubs_epi16(bytes, weights);
                weighted = _mm256_add_epi32(weighted, _mm256_madd_epi16(prod, ones));
            }
            b += vector_bytes * a + 32u * adler32_hsum256(prefixes) + adler32_hsum256(weighted);
            a += adler32_hsum256(sums);
            src += vector_bytes;
            count -= vector_bytes;
        }
        for (; count >= 4; count -= 4, src += 4) {
            b += 4 * a + 4 * src[0] + 3 * src[1] + 2 * src[2] + src[3];
            a += src[0] + src[1] + src[2] + src[3];
        }
        while (count--) {
            a += *src++;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    return b << 16 | a;
}
#endif

inline unsigned adler32(const byte *src, size_t size) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    static const bool has_avx2 = [] { return __builtin_cpu_supports("avx2") != 0; }();
    if (size >= 128 && has_avx2) return adler32_avx2(src, size);
#endif
    unsigned a = 1, b = 0;
    while (size) {
        unsigned count = unsigned(std::min<size_t>(size, 5552));
        size -= count;
#if defined(__x86_64__) || defined(_M_X64)
        if (count >= 64) {
            const auto zero = _mm_setzero_si128();
            const auto low_weights = _mm_setr_epi16(16, 15, 14, 13, 12, 11, 10, 9);
            const auto high_weights = _mm_setr_epi16(8, 7, 6, 5, 4, 3, 2, 1);
            auto sums = zero, prefixes = zero, weighted = zero;
            const unsigned vector_bytes = count & ~15u;
            for (unsigned offset = 0; offset < vector_bytes; offset += 16) {
                const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + offset));
                prefixes = _mm_add_epi32(prefixes, sums);
                sums = _mm_add_epi32(sums, _mm_sad_epu8(bytes, zero));
                const auto low = _mm_madd_epi16(_mm_unpacklo_epi8(bytes, zero), low_weights);
                const auto high = _mm_madd_epi16(_mm_unpackhi_epi8(bytes, zero), high_weights);
                weighted = _mm_add_epi32(weighted, _mm_add_epi32(low, high));
            }
            const auto sum_lanes = [](__m128i values) {
                values = _mm_add_epi32(values, _mm_srli_si128(values, 8));
                return unsigned(_mm_cvtsi128_si32(_mm_add_epi32(values, _mm_srli_si128(values, 4))));
            };
            // Each prior block sum contributes once for all sixteen bytes
            // in the next block. Add the weighted positions within blocks.
            b += vector_bytes * a + 16u * sum_lanes(prefixes) + sum_lanes(weighted);
            a += sum_lanes(sums);
            src += vector_bytes;
            count -= vector_bytes;
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (count >= 64) {
            static constexpr uint8_t low_w[8] = {16, 15, 14, 13, 12, 11, 10, 9};
            static constexpr uint8_t high_w[8] = {8, 7, 6, 5, 4, 3, 2, 1};
            const uint8x8_t low_weights = vld1_u8(low_w);
            const uint8x8_t high_weights = vld1_u8(high_w);
            uint32x4_t sums = vdupq_n_u32(0), prefixes = vdupq_n_u32(0), weighted = vdupq_n_u32(0);
            const unsigned vector_bytes = count & ~15u;
            for (unsigned offset = 0; offset < vector_bytes; offset += 16) {
                const uint8x16_t bytes = vld1q_u8(src + offset);
                prefixes = vaddq_u32(prefixes, sums);
                sums = vpadalq_u16(sums, vpaddlq_u8(bytes));
                const uint16x8_t low = vmull_u8(vget_low_u8(bytes), low_weights);
                const uint16x8_t high = vmull_u8(vget_high_u8(bytes), high_weights);
                weighted = vpadalq_u16(weighted, vaddq_u16(low, high));
            }
            b += vector_bytes * a + 16u * vaddvq_u32(prefixes) + vaddvq_u32(weighted);
            a += vaddvq_u32(sums);
            src += vector_bytes;
            count -= vector_bytes;
        }
#endif
        for (; count >= 4; count -= 4, src += 4) {
            b += 4 * a + 4 * src[0] + 3 * src[1] + 2 * src[2] + src[3];
            a += src[0] + src[1] + src[2] + src[3];
        }
        while (count--) {
            a += *src++;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    return b << 16 | a;
}

inline unsigned adler32_combine(unsigned adler1, unsigned adler2, size_t len2) {
    constexpr unsigned base = 65521u;
    const unsigned rem = unsigned(len2 % base);
    unsigned sum1 = adler1 & 0xffffu;
    unsigned sum2 = unsigned((static_cast<uint64_t>(rem) * sum1) % base);
    sum1 += (adler2 & 0xffffu) + base - 1u;
    sum2 += ((adler1 >> 16) & 0xffffu) + ((adler2 >> 16) & 0xffffu) + base - rem;
    if (sum1 >= base) sum1 -= base;
    if (sum1 >= base) sum1 -= base;
    if (sum2 >= (base << 1)) sum2 -= (base << 1);
    if (sum2 >= base) sum2 -= base;
    return sum1 | (sum2 << 16);
}
}
