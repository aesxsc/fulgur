#pragma once
#include "internal.h"
#include "bwt_inverse.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace fg::extreme {
using Bytes = std::vector<byte>;
constexpr unsigned lzp55 = 35, arm = 36, planes16 = 37, planes32 = 38, pcm = 39, striped = 43, delta = 44;
constexpr unsigned region = 2 << 20, stripe = 8 << 20, slots = 1 << 17;

inline unsigned context5(const byte *p) {
    unsigned h = p[-5];
    for (int i = -4; i < 0; ++i) h = h * 257 + p[i];
    return (h * 2654435761u) >> 15;
}

// All bit positions are independent, including the sign and exponent.
// BF16 and FP16 therefore use exactly the same permutation.
inline void permute(const byte *src, byte *dst, unsigned n, unsigned kind, bool inverse) {
    if (kind >= delta) {
        const unsigned step = kind - delta + 1;
        for (unsigned i = 0; i < n; ++i) {
            const byte prev = i < step ? 0 : (inverse ? dst : src)[i - step];
            dst[i] = byte(src[i] + (inverse ? prev : -prev));
        }
    } else if (kind == arm) {
        for (unsigned i = 0; i + 4 <= n; i += 4) {
            unsigned w = 0;
            for (unsigned j = 0; j < 4; ++j) w |= unsigned(src[i + j]) << (8 * j);
            if ((w & 0x7c000000u) == 0x14000000u)
                w = (w & 0xfc000000u) | ((w + (inverse ? 0u - i / 4 : i / 4)) & 0x03ffffffu);
            for (unsigned j = 0; j < 4; ++j) dst[i + j] = byte(w >> (8 * j));
        }
        std::memcpy(dst + n / 4 * 4, src + n / 4 * 4, n % 4);
    } else if (kind >= pcm) {
        unsigned channels = 1u << (kind - pcm);
        unsigned prev[8]{};
        for (unsigned i = 0; i < n / 2; ++i) {
            auto &last = prev[i % channels];
            if (i % (1 << 17) < channels) last = 0;
            if (inverse) {
                last += src[i] + 256u * src[n / 2 + i];
                dst[2 * i] = byte(last);
                dst[2 * i + 1] = byte(last >> 8);
            } else {
                unsigned v = src[2 * i] + 256u * src[2 * i + 1], d = v - last;
                last = v;
                dst[i] = byte(d);
                dst[n / 2 + i] = byte(d >> 8);
            }
        }
        if (n & 1) dst[n - 1] = src[n - 1];
    } else {
        unsigned width = kind == planes16 ? 2 : 4;
        unsigned groups = n / (8 * width);
        for (unsigned lane = 0; lane < width; ++lane)
            for (unsigned i = 0; i < groups; ++i) {
                byte v[8]{};
                for (unsigned j = 0; j < 8; ++j) {
                    unsigned a = (i * 8 + j) * width + lane, b = (lane * 8 + j) * groups + i;
                    unsigned x = src[inverse ? b : a];
                    for (unsigned k = 0; k < 8; ++k) v[k] |= ((x >> k) & 1) << j;
                }
                for (unsigned j = 0; j < 8; ++j)
                    dst[inverse ? (i * 8 + j) * width + lane : (lane * 8 + j) * groups + i] = v[j];
            }
        unsigned tail = groups * 8 * width;
        std::memcpy(dst + tail, src + tail, n - tail);
    }
}

// Encoder helpers
inline bool predict55(const byte *src, unsigned n, byte esc, Bytes &data) {
    const auto pack = [&](const byte *p, unsigned size, Bytes &out) {
        out.reserve(size);
        std::vector<unsigned> table(slots);
        for (unsigned i = 0; i < size;) {
            unsigned len = 0;
            if (i >= 5) {
                unsigned j = table[context5(p + i)];
                if (j && size - i >= 32 && !std::memcmp(p + i, p + j, 32)) {
                    len = 32;
                    while (len < std::min(65535u, size - i) && p[i + len] == p[j + len]) ++len;
                }
            }
            out.push_back(len ? esc : p[i]);
            if (len || p[i] == esc) {
                out.push_back(byte(len));
                out.push_back(byte(len >> 8));
            }
            unsigned stop = i + (len ? len : 1);
            do {
                if (i >= 5) table[context5(p + i)] = i;
            } while (++i < stop);
        }
    };
    const unsigned window = std::min(32768u, n / 5);
    Bytes probe;
    // A repetitive island must not force the whole member through LZP.
    // Require at least seven percent savings independently in every stratum.
    for (unsigned k = 0; k < 5; ++k) {
        probe.clear();
        pack(src + (n - window) * (2 * k + 1) / 10, window, probe);
        if (probe.size() * 100 > 93 * window) return false;
    }
    unsigned count = 1 + (n - 1) / stripe;
    std::vector<Bytes> parts(count);
    if (!bwt::parallel_ranges<32>(count, available_threads(), [&](unsigned first, unsigned last) {
            try {
                for (unsigned i = first; i < last; ++i)
                    pack(src + i * stripe, std::min(n - i * stripe, stripe), parts[i]);
                return true;
            } catch (const std::bad_alloc &) {
                return false;
            }
        }))
        throw std::bad_alloc();
    size_t total = 1;
    for (const auto &part : parts) total += part.size();
    if (total >= n) return false;
    data.reserve(total);
    data.assign(1, esc);
    for (auto &part : parts) data.insert(data.end(), part.begin(), part.end());
    return data.size() < n;
}
}
