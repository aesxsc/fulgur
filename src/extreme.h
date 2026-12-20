#pragma once

#include "adler32.h"
#include "bwt_inverse.h"
#include "parallelism.h"
#include "v16_format.h"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <vector>
#include <memory>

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
inline bool predict_range(const byte *src, unsigned n, Bytes &out, unsigned limit) {
    std::vector<unsigned> table(32768);
    for (unsigned base = 0; base < n; base += chunk) {
        std::fill(table.begin(), table.end(), 0);
        const unsigned size = std::min(chunk, n - base);
        const auto *p = src + base;
        for (unsigned i = 0; i < size;) {
            if (out.size() >= limit) return false;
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
    return out.size() < limit;
}

inline bool predict(const byte *src, unsigned n, Bytes &out) {
    if (n < 4 * chunk) return predict_range(src, n, out, n - n / 16);
    const unsigned count = (n + chunk - 1) / chunk;
    std::vector<Bytes> parts(count);
    const auto work = [&](unsigned first, unsigned last) {
        try {
            for (unsigned i = first; i < last; ++i) {
                const unsigned start = i * chunk;
                const unsigned size = std::min(chunk, n - start);
                parts[i].reserve(size);
                if (!predict_range(src + start, size, parts[i], 3 * size)) return false;
            }
        } catch (const std::bad_alloc &) {
            return false;
        }
        return true;
    };
    if (!bwt::parallel_ranges(count, available_threads(), work)) {
        out.clear();
        return predict_range(src, n, out, n - n / 16);
    }
    size_t size = 0;
    for (const auto &part : parts) size += part.size();
    if (size >= n - n / 16) return false;
    out.reserve(out.size() + size);
    for (const auto &part : parts) out.insert(out.end(), part.begin(), part.end());
    return true;
}

inline bool restore_predictions(const byte *src, unsigned size, byte *dst, unsigned n, unsigned *table) {
    const byte *end = src + size;
    for (unsigned base = 0; base < n; base += chunk) {
        std::fill_n(table, 32768, 0u);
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

// Predictor state resets every MiB. Locate those implicit boundaries without
// reconstructing any bytes. Skip literal runs, including a final all-literal
// tail, and consume the two length bytes only after a complete escape.
inline bool restore_chunks(const byte *src, unsigned size, byte *dst, unsigned n) {
    constexpr unsigned limit = 16;
    const unsigned chunks = 1 + (n - 1) / chunk;
    const unsigned workers = n < 4 * chunk ? 1u :
        std::clamp(available_threads(), 1u, std::min(chunks, limit));
    // Allocate on the calling thread so allocation failures retain FG_NO_MEMORY.
    std::unique_ptr<unsigned[]> tables(new unsigned[32768 * workers]);
    if (workers == 1) return restore_predictions(src, size, dst, n, tables.get());
    std::array<unsigned, limit + 1> offsets{};
    unsigned cursor = 0;
    const auto boundary = [=](unsigned i) { return std::min(n, (i * chunks / workers) * chunk); };
    for (unsigned c = 0; c + 1 < workers; ++c) {
        unsigned left = boundary(c + 1) - boundary(c);
        while (left) {
            const unsigned span = std::min(size - cursor, left);
            if (!span) return false;
            const byte *start = src + cursor;
            const auto *hit = static_cast<const byte *>(std::memchr(start, escape, span));
            if (!hit) {
                cursor += span;
                left -= span;
                continue;
            }
            left -= unsigned(hit - start);
            cursor += unsigned(hit - start);
            if (size - cursor < 3) return false;
            const unsigned length = hit[1] | unsigned(hit[2]) << 8;
            if (length > left) return false;
            left -= length ? length : 1;
            cursor += 3;
        }
        offsets[c + 1] = cursor;
    }
    offsets[workers] = size;
    return bwt::parallel_ranges<limit>(workers, workers, [&](unsigned first, unsigned last) {
        return restore_predictions(src + offsets[first], offsets[last] - offsets[first],
                                   dst + boundary(first), boundary(last) - boundary(first),
                                   tables.get() + 32768 * first);
    });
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
    return restore_chunks(src, size, dst, n);
}

// Estimate the entropy reduction from conditioning the next byte on
// column number. Penalize wider records for fitting sparse samples.
inline unsigned layout(const byte *p, unsigned n) {
    const unsigned count = std::min(n, 16384u);
    p += (n - count) / 2;
    unsigned calls = 0;
    for (unsigned i = 0; i + 4 < count; ++i)
        calls += (p[i] & 254) == 232 && (p[i + 4] == 0 || p[i + 4] == 255);
    if (calls > count / 512) return bcj;

    unsigned best = 0;
    double best_gain = 0.0;
    for (unsigned d : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 32u}) {
        if (d > n) break;
        unsigned hist[32][256]{};
        for (unsigned i = 0; i < count; ++i) ++hist[i % d][p[i]];
        double gain = count * std::log2(double(d));
        for (unsigned j = 0; j < d; ++j)
            for (auto freq : hist[j])
                if (freq) gain += freq * std::log2(double(freq)) - 1.0;
        if (d == 1u) {
            best_gain = gain + count * 0.25;
        } else if (gain > best_gain) {
            best_gain = gain;
            best = d;
        }
    }
    return best;
}

// Compare short-context prediction in source order and in byte
// planes. A periodic marginal distribution is weak evidence for
// transposition if it breaks predictable strings. Sample five
// windows independently to avoid attributing file-wide changes to
// a stride. All uncertain cases retain the full comparison.
inline bool prefer_original(const byte *src, unsigned n, unsigned stride) {
    constexpr unsigned window = 65536;
    if (n < 5 * window) return false;
    const auto hits = [](const byte *p, unsigned d) {
        byte next[65536]{};
        unsigned correct = 0;
        for (unsigned i = 4 * d; i < window; ++i) {
            const unsigned h = p[i - 4 * d] * 251u + p[i - 3 * d] * 65521u +
                               p[i - 2 * d] * 113u + p[i - d];
            auto &predicted = next[h & 65535];
            correct += predicted == p[i];
            predicted = p[i];
        }
        return correct;
    };
    unsigned wins = 0;
    for (unsigned k = 0; k < 5; ++k) {
        const auto *p = src + (n - window) * (2 * k + 1) / 10;
        wins += hits(p, 1) > hits(p, stride) + window / 16;
    }
    return wins >= 4;
}

template<class Encode>
fg_status member(const byte *src, unsigned n, byte *dst, size_t capacity, unsigned &written,
                 Encode encode) {
    try {
        Bytes best, data;
        unsigned used = 0, filter = 0, size = n;
        const auto run = [&](unsigned id) -> fg_status {
            const unsigned length = id ? unsigned(data.size()) : n;
            const unsigned bound = length + 12;
            // The first trial can write into the caller's buffer. Its length
            // word becomes the transformed length in the outer header.
            // A second trial must preserve the first until we know the winner.
            const bool direct = !used && capacity >= bound + 12;
            Bytes trial;
            if (!direct) trial.resize(bound);
            unsigned count = 0;
            const auto status = encode(id ? data.data() : src, length,
                                       direct ? dst + 12 : trial.data(), bound, count);
            if (status == FG_OK && (!used || count < used)) {
                best.swap(trial);
                used = count;
                filter = id;
                size = length;
            }
            return status;
        };

        if (n >= 4096) {
            const auto chosen = layout(src, n);
            if (chosen == bcj) {
                data.assign(src, src + n);
                v16::bcj_x86_range(data.data(), n, 0, true);
                auto status = run(0);
                if (status != FG_OK) return status;
                if (used > 128) {
                    status = run(bcj);
                    if (status != FG_OK) return status;
                }
            } else if (chosen && prefer_original(src, n, chosen)) {
                const auto status = run(0);
                if (status != FG_OK) return status;
            } else if (chosen) {
                data.resize(n);
                byte *out = data.data();
                const unsigned stride = chosen;
                for (unsigned lane = 0; lane < stride; ++lane)
                    for (unsigned i = lane; i < n; i += stride) *out++ = src[i];
                auto status = run(stride);
                if (status != FG_OK) return status;
                // Column entropy ignores runs and repeated strings crossing lanes.
                // Verify the saving against the original member even for strong
                // samples. A single page may not represent the entire member.
                if (used > 128) {
                    status = run(0);
                    if (status != FG_OK) return status;
                }
            } else {
                if (n < 4 * chunk) data.reserve(n);
                const bool lzp_ok = predict(src, n, data);
                if (lzp_ok && data.size() < n - n / 5) {
                    auto status = run(1);
                    if (status != FG_OK) return status;
                } else {
                    auto status = run(0);
                    if (status != FG_OK) return status;
                    if (lzp_ok && used > 128) {
                        status = run(1);
                        if (status != FG_OK) return status;
                    }
                }
            }
        } else {
            const auto status = run(0);
            if (status != FG_OK) return status;
        }
        if (used + 12 > capacity) return FG_NO_SPACE;
        const unsigned words[] = {n, adler32(src, n), filter, size};
        for (auto word : words)
            for (unsigned shift = 0; shift < 32; shift += 8) *dst++ = byte(word >> shift);
        if (!best.empty()) std::memcpy(dst, best.data() + 4, used - 4);
        written = used + 12;
        return FG_OK;
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
}
}
