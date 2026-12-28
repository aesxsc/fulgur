#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#include <emmintrin.h>
#endif
#if defined(_MSC_VER) && !defined(__CUDACC__)
#include <intrin.h>
#endif

namespace bwt {
using Byte = std::uint8_t;

#ifdef __CUDACC__
#define BWT_BOTH __host__ __device__
#define BWT_INLINE __forceinline__
#define BWT_UNLIKELY(x) (x)
#else
#define BWT_BOTH
#if defined(__GNUC__) || defined(__clang__)
#define BWT_INLINE __attribute__((always_inline)) inline
#define BWT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#elif defined(_MSC_VER)
#define BWT_INLINE __forceinline
#define BWT_UNLIKELY(x) (x)
#else
#define BWT_INLINE inline
#define BWT_UNLIKELY(x) (x)
#endif
#endif

#ifndef BWT_TILE_LOG
#define BWT_TILE_LOG 16
#endif
constexpr unsigned tile_log = BWT_TILE_LOG;
static_assert(tile_log >= 16 && tile_log <= 18);
constexpr unsigned tile_size = 1u << tile_log;
constexpr unsigned total_probability = 4096;
#ifndef BWT_MIX_SHIFT
#define BWT_MIX_SHIFT 15
#endif
constexpr unsigned mix_shift = BWT_MIX_SHIFT;
static_assert(mix_shift >= 13 && mix_shift <= 17);

struct RangeWriter {
    Byte *output;
    unsigned capacity;
    unsigned used = 0, range = 0xffffffffu, pending = 1;
    std::uint64_t low = 0;
    Byte cache = 0;

    BWT_BOTH void shift() {
        const unsigned word = unsigned(low), carry = unsigned(low >> 32);
        if (word < 0xff000000u || carry) {
            unsigned value = cache;
            do {
                if (used < capacity) output[used] = Byte(value + carry);
                ++used;
                value = 255;
            } while (--pending);
            cache = Byte(word >> 24);
        }
        ++pending;
        low = word << 8;
    }
    BWT_BOTH BWT_INLINE void bit(unsigned digit, unsigned probability) {
        const unsigned split = (range >> 12) * probability;
        low += digit ? split : 0u;
        range = digit ? (range - split) : split;
        if (BWT_UNLIKELY(range < (1u << 24))) {
            range <<= 8;
            shift();
        }
    }
    BWT_BOTH unsigned finish() {
        for (unsigned i = 0; i < 5; ++i) shift();
        return used;
    }
};

struct RangeReader {
    const Byte *ptr;
    const Byte *end;
    unsigned range = 0xffffffffu, code = 0;
    bool valid = true;

    BWT_BOTH RangeReader(const Byte *input, unsigned size) : ptr(input), end(input + size) {}

    bool begin() {
        if (end - ptr < 5 || ptr[0] != 0) return false;
        for (unsigned i = 0; i < 5; ++i) code = (code << 8) | *ptr++;
        return code < range;
    }
    BWT_BOTH BWT_INLINE unsigned bit(unsigned probability) {
        if (BWT_UNLIKELY(!valid)) return 0;
        const unsigned split = (range >> 12) * probability;
        const unsigned digit = code >= split;
        code -= digit ? split : 0u;
        range = digit ? (range - split) : split;
        if (BWT_UNLIKELY(range < (1u << 24))) {
            if (BWT_UNLIKELY(ptr == end)) {
                valid = false;
                return 0;
            }
            code = (code << 8) | *ptr++;
            range <<= 8;
        }
        return digit;
    }
    bool finished() const { return valid && ptr == end && code == 0; }
};

template <typename Coder>
BWT_BOTH BWT_INLINE unsigned transfer(Coder &coder, unsigned digit, unsigned probability) {
    if constexpr (std::is_same_v<Coder, RangeWriter>) {
        coder.bit(digit, probability);
        return digit;
    } else {
        return coder.bit(probability);
    }
}

BWT_BOTH inline void train(std::uint16_t &p, unsigned digit, unsigned shift) {
    if (digit) p -= p >> shift;
    else p += (total_probability - p) >> shift;
}

template <typename Coder>
BWT_BOTH unsigned fixed(Coder &coder, unsigned value, unsigned bits) {
    unsigned result = 0;
    while (bits) {
        const unsigned digit = transfer(coder, (value >> --bits) & 1, total_probability / 2);
        result = (result << 1) | digit;
    }
    return result;
}

// Reverse MTF records how far the head should move back after each run.
// A zero code retires a byte on its last occurrence.
BWT_BOTH static inline unsigned reverse_runs(const Byte *input, unsigned size, Byte *ranks,
                                              Byte *list) {
    unsigned live = 0;
    for (unsigned end = size; end;) {
        const Byte byte = input[--end];
        while (end && input[end - 1] == byte) --end;
        // Adjacent runs have distinct bytes, so rank 0 only occurs on the first symbol.
        if (live > 1 && list[1] == byte) {
            ranks[end] = 1;
            list[1] = list[0];
            list[0] = byte;
            continue;
        }
        if (live > 2 && list[2] == byte) {
            ranks[end] = 2;
            list[2] = list[1];
            list[1] = list[0];
            list[0] = byte;
            continue;
        }
        if (live > 3 && list[3] == byte) {
            ranks[end] = 3;
            list[3] = list[2];
            list[2] = list[1];
            list[1] = list[0];
            list[0] = byte;
            continue;
        }
        unsigned rank = live >= 4 ? 4u : 0u;
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
        const __m128i needle = _mm_set1_epi8(static_cast<char>(byte));
        while (rank + 16u <= live) {
            const int mask = _mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(list + rank)), needle));
            if (mask) {
#ifdef _MSC_VER
                unsigned long bit;
                _BitScanForward(&bit, static_cast<unsigned long>(mask));
                rank += unsigned(bit);
#else
                rank += unsigned(__builtin_ctz(unsigned(mask)));
#endif
                goto found_rank;
            }
            rank += 16u;
        }
#endif
        while (rank < live && list[rank] != byte) ++rank;
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
    found_rank:
#endif
        ranks[end] = rank == live ? 0 : Byte(rank);
        if (rank == live) ++live;
#ifndef __CUDACC__
        if (rank) std::memmove(list + 1, list, rank);
#else
        for (unsigned i = rank; i; --i) list[i] = list[i - 1];
#endif
        list[0] = byte;
    }
    return live;
}

#undef BWT_BOTH
#undef BWT_INLINE
#undef BWT_UNLIKELY
}
