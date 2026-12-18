#pragma once

#include "adler32.h"
#include "v16_format.h"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <vector>

namespace fg::extreme {
// FBW54 member: original length, Adler32, filter, transformed length,
// then the FBW record starting at its primary index or special tag.
// Filter 0 is identity, 1 is LZP, 2..32 are byte-plane strides,
// and 33 is the independent 4 KiB x86 branch transform from FULG17.
constexpr unsigned bcj = 33;
constexpr unsigned chunk = 1 << 20, escape = 242, minimum = 72, maximum = 4096;
constexpr unsigned overhead = 24;
using Bytes = std::vector<byte>;

inline bool valid(unsigned n, unsigned filter, unsigned size) {
    return filter == 1 ? n >= minimum + 5 && size >= 8 && size < n :
           size == n && (!filter || filter == bcj || (filter <= 32 && filter <= n));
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
    if (filter == bcj) {
        std::memcpy(dst, src, n);
        v16::bcj_x86_range(dst, n, 0, false);
        return true;
    }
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

struct Layout {
    unsigned filter = 0;
    bool confident = false;
};

// Estimate the entropy reduction from conditioning the next byte on
// column number. Penalize wider records for fitting sparse samples.
inline Layout layout(const byte *p, unsigned n) {
    const unsigned count = std::min(n, 16384u);
    p += (n - count) / 2;
    unsigned calls = 0;
    for (unsigned i = 0; i + 4 < count; ++i)
        calls += (p[i] & 254) == 232 && (p[i + 4] == 0 || p[i + 4] == 255);
    if (calls > count / 512) return {bcj, false};

    unsigned best = 0;
    double base = 0.0, best_gain = 0.0;
    for (unsigned d : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 32u}) {
        if (d > n) break;
        unsigned hist[32][256]{};
        for (unsigned i = 0; i < count; ++i) ++hist[i % d][p[i]];
        double gain = count * std::log2(double(d));
        for (unsigned j = 0; j < d; ++j)
            for (auto freq : hist[j])
                if (freq) gain += freq * std::log2(double(freq)) - 1.0;
        if (d == 1u) {
            base = gain;
            best_gain = gain + count * 0.25;
        } else if (gain > best_gain) {
            best_gain = gain;
            best = d;
        }
    }
    return {best, best != 0u && best_gain > base + count * 0.75};
}

template<class Encode>
fg_status member(const byte *src, unsigned n, byte *dst, size_t capacity, unsigned &written,
                 Encode encode) {
    try {
        Bytes best, data, trial;
        unsigned used = 0, filter = 0, size = n;
        const auto commit = [&](unsigned id, Bytes &buf, unsigned count) {
            best.swap(buf);
            used = count;
            filter = id;
            size = id ? unsigned(data.size()) : n;
        };
        const auto run_raw = [&]() -> fg_status {
            trial.resize(n + 12);
            unsigned count = 0;
            const auto status = encode(src, n, trial.data(), trial.size(), count);
            if (status == FG_OK && (!used || count < used)) commit(0, trial, count);
            return status;
        };
        const auto run_filtered = [&](unsigned id) -> fg_status {
            trial.resize(data.size() + 12);
            unsigned count = 0;
            const auto status = encode(data.data(), unsigned(data.size()), trial.data(),
                                       trial.size(), count);
            if (status == FG_OK && (!used || count < used)) commit(id, trial, count);
            return status;
        };

        if (n >= 4096) {
            const auto chosen = layout(src, n);
            if (chosen.filter == bcj) {
                data.assign(src, src + n);
                v16::bcj_x86_range(data.data(), n, 0, true);
                auto status = run_raw();
                if (status != FG_OK) return status;
                if (used > 128) {
                    status = run_filtered(bcj);
                    if (status != FG_OK) return status;
                }
            } else if (chosen.filter) {
                data.resize(n);
                byte *out = data.data();
                const unsigned stride = chosen.filter;
                for (unsigned lane = 0; lane < stride; ++lane)
                    for (unsigned i = lane; i < n; i += stride) *out++ = src[i];
                auto status = run_filtered(stride);
                if (status != FG_OK) return status;
                if (!chosen.confident && used > 128) {
                    status = run_raw();
                    if (status != FG_OK) return status;
                }
            } else {
                data.reserve(n);
                const bool lzp_ok = predict(src, n, data) && data.size() < n - n / 16;
                if (lzp_ok && data.size() < n - n / 5) {
                    auto status = run_filtered(1);
                    if (status != FG_OK) return status;
                } else {
                    auto status = run_raw();
                    if (status != FG_OK) return status;
                    if (lzp_ok && used > 128) {
                        status = run_filtered(1);
                        if (status != FG_OK) return status;
                    }
                }
            }
        } else {
            const auto status = run_raw();
            if (status != FG_OK) return status;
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
