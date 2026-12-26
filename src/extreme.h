#pragma once

#include "adler32.h"
#include "filters55.h"
#include "bwt_inverse.h"
#include "parallelism.h"
#include "v16_format.h"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <vector>
#include <memory>

namespace fg::extreme {
// FBW54 through FBW56 member: original length, Adler32, filter, transformed length,
// then the FBW record starting at its primary index or special tag.
// Filter 0 is identity, 1 is LZP, 2..32 are byte-plane strides,
// and 33 is the independent 4 KiB x86 branch transform from FULG17.
constexpr unsigned bcj = 33;
constexpr unsigned chunk = 1 << 20, escape = 242, minimum = 72, maximum = 4096;
constexpr unsigned overhead = 24;

inline bool valid(unsigned n, unsigned filter, unsigned size, unsigned version) {
    if (version == 56 && filter == word_table)
        return size >= 6 && size < n && size <= transform_limit && n <= 32ull * (size - 5);
    if (n > plain_limit) return false;
    if (version == 56 && filter == short_striped) return size >= 10 && size < n;
    if (version >= 55) {
        if (filter >= delta && filter < delta + 32) return size == n && n > filter - delta + 1;
        if (filter == lzp55 || filter == striped) return size >= 10 && size < n;
        if (filter >= arm && filter < pcm + 4) return size == n;
    }
    return filter == 1 ? n >= minimum + 5 && size >= 8 && size < n :
           size == n && (!filter || filter == bcj || (filter <= 32 && filter <= n));
}

inline unsigned bucket(const byte *p) {
    unsigned c = unsigned(p[-4]) << 24 | unsigned(p[-3]) << 16 | unsigned(p[-2]) << 8 | p[-1];
    return (c ^ (c >> 15) ^ (c >> 3)) & 32767;
}

// Both predictors include positions inside matches. The LZP55 escape
// is explicit, while v54 always uses 242. A zero length quotes a literal.
template<bool Modern, unsigned Region = region>
inline bool restore_predictions(const byte *src, unsigned size, byte *dst, unsigned n, unsigned *table,
                                unsigned marker, unsigned min_length) {
    constexpr unsigned chunk_size = Modern ? Region : chunk;
    constexpr unsigned order = Modern ? 5 : 4;
    const auto index = [](const byte *p) { return Modern ? context5(p) : bucket(p); };
    const byte *end = src + size;
    for (unsigned base = 0; base < n; base += chunk_size) {
        std::fill_n(table, Modern ? slots : 32768, 0u);
        const unsigned count = std::min(chunk_size, n - base);
        auto *p = dst + base;
        for (unsigned i = 0; i < count;) {
            if (src == end) return false;
            const byte value = *src++;
            unsigned length = 0;
            if (value == marker) {
                if (end - src < 2) return false;
                length = src[0] | unsigned(src[1]) << 8;
                src += 2;
            }
            if (length && (i < order || length < min_length ||
                           length > (Modern ? 65535u : maximum) || length > count - i))
                return false;
            unsigned j = 0;
            if (i >= order) j = table[index(p + i)];
            if (length && !j) return false;
            const unsigned stop = i + (length ? length : 1);
            do {
                if (i >= order) table[index(p + i)] = i;
                p[i++] = length ? p[j++] : value;
            } while (i < stop);
        }
    }
    return src == end;
}

// Predictor state resets at chunk boundaries. Locate those implicit boundaries without
// reconstructing any bytes. Skip literal runs, including a final all-literal
// tail, and consume the two length bytes only after a complete escape.
template<bool Modern, unsigned Region = region>
inline bool restore_chunks(const byte *src, unsigned size, byte *dst, unsigned n,
                           unsigned min_length = Modern ? 32u : minimum) {
    constexpr unsigned limit = 32, chunk_size = Modern ? Region : chunk;
    constexpr unsigned entries = Modern ? slots : 32768;
    unsigned marker = escape;
    if (Modern) {
        if (!size) return false;
        marker = *src++;
        --size;
    }
    const unsigned chunks = 1 + (n - 1) / chunk_size;
    const unsigned workers = n < 4 * chunk_size ? 1u :
        std::clamp(available_threads(), 1u, std::min(chunks, limit));
    // Allocate on the calling thread so allocation failures retain FG_NO_MEMORY.
    std::unique_ptr<unsigned[]> tables(new unsigned[entries * workers]);
    if (workers == 1) return restore_predictions<Modern, Region>(src, size, dst, n, tables.get(), marker, min_length);
    std::array<unsigned, limit + 1> offsets{};
    unsigned cursor = 0;
    const auto boundary = [=](unsigned i) { return std::min(n, (i * chunks / workers) * chunk_size); };
    for (unsigned c = 0; c + 1 < workers; ++c) {
        unsigned left = boundary(c + 1) - boundary(c);
        while (left) {
            const unsigned span = std::min(size - cursor, left);
            if (!span) return false;
            const byte *start = src + cursor;
            const auto *hit = static_cast<const byte *>(std::memchr(start, marker, span));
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
        return restore_predictions<Modern, Region>(src + offsets[first], offsets[last] - offsets[first],
                                   dst + boundary(first), boundary(last) - boundary(first),
                                   tables.get() + entries * first, marker, min_length);
    });
}

inline bool restore(const byte *src, unsigned size, byte *dst, unsigned n, unsigned filter) {
    if (filter == word_table) return restore_words(src, size, dst, n);
    if (filter == short_striped) return restore_chunks<true, stripe>(src, size, dst, n, 16);
    if (filter == striped) return restore_chunks<true, stripe>(src, size, dst, n);
    if (filter == lzp55) return restore_chunks<true>(src, size, dst, n);
    if (filter >= arm) {
        permute(src, dst, n, filter, true);
        return true;
    }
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
    return restore_chunks<false>(src, size, dst, n);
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
    std::vector<unsigned> hist_storage(32u * 256u, 0u);
    for (unsigned d : {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 32u}) {
        if (d > n) break;
        std::fill_n(hist_storage.data(), size_t(d) * 256u, 0u);
        for (unsigned i = 0; i < count; ++i) ++hist_storage[(i % d) * 256u + p[i]];
        double gain = count * std::log2(double(d));
        for (unsigned j = 0; j < d; ++j)
            for (unsigned s = 0; s < 256u; ++s)
                if (const unsigned freq = hist_storage[j * 256u + s])
                    gain += freq * std::log2(double(freq)) - 1.0;
        if (d == 1u) {
            best_gain = gain + count * 0.25;
        } else if (gain > best_gain) {
            best_gain = gain;
            best = d;
        }
    }
    return best;
}

// Conservative stratified pre-screen for provably high-entropy incompressible
// blocks. Checks 4 quarters x 16 windows x 64 bytes (4,096 B total, ~4 us)
// for 4-byte repeats, distinct byte count, per-quarter byte uniformity, and
// order-1 / stride-4 delta uniformity. Never triggers on text, structured
// telemetry, binaries, audio, or partially compressible mixed blocks.
inline bool likely_incompressible(const byte *src, unsigned n) {
    if (n < 8192u) return false;
    uint32_t tags[1024]{};
    unsigned total_hist[256]{};
    unsigned d1_hist[256]{};
    unsigned d4_hist[256]{};
    unsigned hits = 0u;
    constexpr unsigned quarters = 4u;
    constexpr unsigned wins_per_q = 16u;
    constexpr unsigned win_bytes = 64u;
    constexpr unsigned total_wins = quarters * wins_per_q;
    const unsigned span = n - win_bytes;
    for (unsigned q = 0u; q < quarters; ++q) {
        unsigned q_hist[256]{};
        for (unsigned w = 0u; w < wins_per_q; ++w) {
            const unsigned idx = q * wins_per_q + w;
            const unsigned off = unsigned((uint64_t(span) * (2u * idx + 1u)) / (2u * total_wins));
            const byte *p = src + off;
            for (unsigned i = 0u; i < win_bytes; ++i) {
                const byte v = p[i];
                ++q_hist[v];
                ++total_hist[v];
                if (i >= 1u) ++d1_hist[byte(v - p[i - 1u])];
                if (i >= 4u) ++d4_hist[byte(v - p[i - 4u])];
                if (i + 4u <= win_bytes) {
                    const uint32_t word = uint32_t(p[i]) | (uint32_t(p[i + 1u]) << 8) |
                                          (uint32_t(p[i + 2u]) << 16) | (uint32_t(p[i + 3u]) << 24);
                    const unsigned h = (word * 2654435761u) >> 22;
                    if (tags[h] == word && word != 0u) ++hits;
                    tags[h] = word;
                }
            }
        }
        if (hits > 2u) return false;
        // Uniform N=1024 has E[sum(f^2)] = 5116, sigma ~ 90. Cap at 5700 (+6.5 sigma).
        unsigned q_sum2 = 0u;
        for (unsigned f : q_hist) q_sum2 += f * f;
        if (q_sum2 >= 5700u) return false;
    }
    unsigned distinct = 0u, tot_sum2 = 0u, d1_sum2 = 0u, d4_sum2 = 0u;
    for (unsigned i = 0u; i < 256u; ++i) {
        distinct += total_hist[i] != 0u;
        tot_sum2 += total_hist[i] * total_hist[i];
        d1_sum2 += d1_hist[i] * d1_hist[i];
        d4_sum2 += d4_hist[i] * d4_hist[i];
    }
    return distinct >= 252u && tot_sum2 < 75000u && d1_sum2 < 74000u && d4_sum2 < 68000u;
}

// Sample equal windows from five strata. Keep the offsets word aligned
// so a record crossing a window boundary cannot rotate the byte lanes.
inline unsigned select_filter(const byte *src, unsigned n, Bytes &data) {
    if (n < 4096 || likely_incompressible(src, n)) return 0;
    const unsigned width = std::min(8192u, n / 5) & ~31u;
    Bytes sample(width * 5);
    for (unsigned k = 0; k < 5; ++k)
        std::memcpy(sample.data() + k * width, src + (uint64_t(n - width) * (2 * k + 1) / 10 & ~31u), width);
    unsigned hist[256]{}, printable = 0, branches[4]{};
    const unsigned count = unsigned(sample.size());
    for (unsigned i = 0; i < count; ++i) {
        const byte v = sample[i];
        ++hist[v];
        printable += (v >= 32 && v < 127) || v == 10 || v == 9 || v == 13;
        branches[i % 4] += i && (v & 0x7c) == 0x14 && (sample[i - 1] == 0 || sample[i - 1] == 255);
    }
    const byte marker = byte(std::min_element(hist, hist + 256) - hist);
    if (printable > count * 3 / 4) {
        const unsigned prediction = predict_stripes(src, n, marker, data);
        if (prediction) return prediction;
        if (n >= (16u << 20) && encode_words(src, n, data)) return word_table;
        return n <= plain_limit ? 0u : split_member;
    }
    if (n > plain_limit) return split_member;
    const unsigned step = layout(sample.data(), count);
    if (step == bcj) return bcj;
    if (branches[3] > count / 256 &&
        branches[3] > 2 * std::max({branches[0], branches[1], branches[2]})) return arm;

    // Only change binary layout on a substantial reduction in sampled
    // byte entropy. This protects existing matches in structured records.
    const auto cost = [](const Bytes &bytes) {
        unsigned freq[256]{};
        for (byte v : bytes) ++freq[v];
        double bits = 0;
        for (unsigned f : freq)
            if (f) bits += f * std::log2(double(bytes.size()) / f);
        return bits;
    };
    double best = cost(sample) - count * 0.5;
    unsigned chosen = 0;
    Bytes scratch(count);
    const auto score = [&](unsigned id) {
        permute(sample.data(), scratch.data(), count, id, false);
        const double bits = cost(scratch);
        if (bits < best) {
            best = bits;
            chosen = id;
        }
    };
    for (unsigned d : {1u, 2u, 4u, 8u, 16u, 32u}) score(delta + d - 1);
    if (step && step % 2 == 0) {
        score(planes16);
        if (step >= 4) score(planes32);
        for (unsigned id = pcm; id < pcm + 4; ++id) score(id);
    }
    // Keep unstructured binary blocks small enough for independent
    // nested LZ restores to overlap. Wider sorting helps text and
    // structured filters, but offers little on near-verbatim streams.
    if (!chosen && n > plain_limit / 2) return split_member;
    return chosen;
}

template<class Encode>
fg_status member(const byte *src, unsigned n, byte *dst, size_t capacity, unsigned &written,
                 Encode encode) {
    try {
        Bytes data;
        const unsigned filter = select_filter(src, n, data);
        if (filter == split_member) return FG_UNSUPPORTED;
        if (filter == bcj) {
            data.assign(src, src + n);
            v16::bcj_x86_range(data.data(), n, 0, true);
        } else if (filter && data.empty()) {
            data.resize(n);
            permute(src, data.data(), n, filter, false);
        }
        if (capacity < overhead) return FG_NO_SPACE;
        const unsigned size = filter ? unsigned(data.size()) : n;
        unsigned used = 0;
        const auto status = encode(filter ? data.data() : src, size, dst + 12, capacity - 12, used);
        if (status != FG_OK) return status;
        const unsigned words[] = {n, adler32(src, n), filter, size};
        for (auto word : words)
            for (unsigned shift = 0; shift < 32; shift += 8) *dst++ = byte(word >> shift);
        written = used + 12;
        return FG_OK;
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
}
}
