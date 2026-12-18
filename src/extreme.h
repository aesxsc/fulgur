#pragma once

#include "adler32.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace fg::extreme {
// FBW54 member: original length, Adler32, filter, transformed length,
// then the FBW record starting at its primary index or special tag.
// Filter 0 is identity, 1 is LZP, 2..32 are byte-plane strides.
constexpr unsigned chunk = 1 << 20, escape = 242, minimum = 72, maximum = 4096;
constexpr unsigned overhead = 24;
using Bytes = std::vector<byte>;

inline bool valid(unsigned n, unsigned filter, unsigned size) {
    return filter == 1 ? size && size < n :
           size == n && (!filter || (filter <= 32 && filter <= n));
}

inline unsigned bucket(const byte *p) {
    unsigned c = unsigned(p[-4]) << 24 | unsigned(p[-3]) << 16 | unsigned(p[-2]) << 8 | p[-1];
    return (c ^ (c >> 15) ^ (c >> 3)) & 32767;
}

// The predictor includes positions inside matches. Chunk boundaries are
// implicit in the reconstructed length. A zero length escapes a literal.
inline bool predict(const byte *src, unsigned n, Bytes &out) {
    std::vector<unsigned> table(32768);
    for (unsigned base = 0; base < n; base += chunk) {
        std::fill(table.begin(), table.end(), 0);
        const unsigned size = std::min(chunk, n - base);
        const auto *p = src + base;
        for (unsigned i = 0; i < size;) {
            if (out.size() >= n) return false;
            unsigned length = 0;
            if (i >= 4) {
                auto &slot = table[bucket(p + i)];
                const unsigned j = slot;
                slot = i;
                if (j && size - i >= minimum && !std::memcmp(p + i, p + j, minimum)) {
                    length = minimum;
                    while (length < std::min(maximum, size - i) && p[i + length] == p[j + length])
                        ++length;
                }
            }
            out.push_back(length ? byte(escape) : p[i]);
            if (length || p[i] == escape) {
                out.push_back(byte(length));
                out.push_back(byte(length >> 8));
            }
            if (!length) ++i;
            else {
                const unsigned end = i + length;
                while (++i < end) table[bucket(p + i)] = i;
            }
        }
    }
    return out.size() < n;
}

inline bool restore(const byte *src, unsigned size, byte *dst, unsigned n, unsigned filter) {
    if (filter != 1) {
        for (unsigned lane = 0; lane < filter; ++lane)
            for (unsigned i = lane; i < n; i += filter) dst[i] = *src++;
        return true;
    }
    const byte *end = src + size;
    std::vector<unsigned> table(32768);
    for (unsigned base = 0; base < n; base += chunk) {
        std::fill(table.begin(), table.end(), 0);
        const unsigned count = std::min(chunk, n - base);
        auto *p = dst + base;
        for (unsigned i = 0; i < count;) {
            if (src == end) return false;
            const byte value = *src++;
            unsigned length = 0;
            if (value == escape) {
                if (end - src < 2) return false;
                length = src[0] | unsigned(src[1]) << 8;
                src += 2;
            }
            if (length && (i < 4 || length < minimum || length > maximum || length > count - i))
                return false;
            unsigned j = 0;
            if (i >= 4) j = table[bucket(p + i)];
            if (length && !j) return false;
            const unsigned stop = i + (length ? length : 1);
            do {
                if (i >= 4) table[bucket(p + i)] = i;
                p[i++] = length ? p[j++] : value;
            } while (i < stop);
        }
    }
    return src == end;
}

// Estimate record width by the excess of same-column matches over
// adjacent matches. A trial must still win on actual framed bytes.
inline unsigned stride(const byte *p, unsigned n) {
    unsigned best = 0, score = 0;
    const unsigned step = 1 + n / 16384;
    for (unsigned d = 1; d <= 32; ++d) {
        unsigned hits = 0;
        for (unsigned i = 32; i < n; i += step) hits += p[i] == p[i - d];
        if (d == 1) score = hits + n / step / 32;
        else if (hits > score) {
            score = hits;
            best = d;
        }
    }
    return best;
}

template<class Encode>
fg_status member(const byte *src, unsigned n, byte *dst, size_t capacity, unsigned &written,
                 Encode encode) {
    try {
        Bytes best(n + 12);
        unsigned used = 0, filter = 0, size = n;
        auto status = encode(src, n, best.data(), best.size(), used);
        if (status != FG_OK) return status;
        if (n >= 4096 && used > 128) {
            Bytes data, trial;
            const auto consider = [&](unsigned id) {
                trial.resize(data.size() + 12);
                unsigned count = 0;
                const auto result = encode(data.data(), unsigned(data.size()), trial.data(),
                                           trial.size(), count);
                if (result == FG_OK && count < used) {
                    best.swap(trial);
                    used = count;
                    filter = id;
                    size = unsigned(data.size());
                }
                return result;
            };
            data.reserve(n);
            if (predict(src, n, data) && data.size() < n - n / 64) {
                status = consider(1);
                if (status != FG_OK) return status;
            }
            if (const auto width = stride(src, n)) {
                data.clear();
                for (unsigned lane = 0; lane < width; ++lane)
                    for (unsigned i = lane; i < n; i += width) data.push_back(src[i]);
                status = consider(width);
                if (status != FG_OK) return status;
            }
        }
        if (used + 12 > capacity) return FG_NO_SPACE;
        const unsigned words[] = {n, adler32(src, n), filter, size};
        for (auto word : words)
            for (unsigned shift = 0; shift < 32; shift += 8) *dst++ = byte(word >> shift);
        std::memcpy(dst, best.data() + 4, used - 4);
        written = used + 12;
        return FG_OK;
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
}
}
