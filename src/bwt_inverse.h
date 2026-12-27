#pragma once

#include "parallelism.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <system_error>
#include <thread>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace bwt {
struct ForwardSymbols {
    std::array<unsigned, 256> end;
    std::array<std::uint16_t, 8193> hints;
    unsigned shift;

    std::uint8_t at(unsigned row) const {
        const unsigned hint = hints[row >> shift];
        unsigned symbol = hint & 255u;
        // A hint that spans a symbol boundary needs the exact interval.
        if (hint >= 256u)
            while (row >= end[symbol]) ++symbol;
        return std::uint8_t(symbol);
    }

    void prepare(unsigned size) {
        shift = 0;
        while ((size >> shift) >= hints.size()) ++shift;
        unsigned symbol = 0;
        for (unsigned i = 0; i <= (size >> shift); ++i) {
            const unsigned start = i << shift;
            const unsigned first = std::max(1u, start);
            const unsigned last = std::min(size, start + ((1u << shift) - 1u));
            while (first >= end[symbol]) ++symbol;
            hints[i] = std::uint16_t(symbol | (last >= end[symbol] ? 256u : 0u));
        }
    }
};

template<unsigned width, bool Packed = false>
inline bool inverse_group_full(std::uint8_t *original, unsigned stride, const unsigned *indexes,
                               const unsigned *link, const ForwardSymbols &symbols,
                               unsigned count, unsigned chunk) {
    unsigned row[width];
    std::uint8_t *target[width];
    for (unsigned lane = 0; lane < width; ++lane) {
        const unsigned part = chunk + lane;
        row[lane] = indexes[part];
        target[lane] = original + size_t(part) * stride;
    }
    for (unsigned i = 0; i < stride; ++i) {
        for (unsigned lane = 0; lane < width; ++lane) {
            const unsigned at = row[lane];
            if (!at) return false;
            if constexpr (Packed) {
                const unsigned entry = link[at];
                target[lane][i] = std::uint8_t(entry >> 24);
                row[lane] = entry & 0x00ffffffu;
            } else {
                target[lane][i] = symbols.at(at);
                row[lane] = link[at];
            }
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(link + row[lane], 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
            _mm_prefetch(reinterpret_cast<const char *>(link + row[lane]), _MM_HINT_T2);
#endif
        }
    }
    for (unsigned lane = 0; lane < width; ++lane) {
        const unsigned next = chunk + lane + 1;
        if (row[lane] != (next == count ? 0u : indexes[next])) return false;
    }
    return true;
}

template<unsigned width, bool Packed = false>
inline bool inverse_groups(std::uint8_t *original, unsigned size, const unsigned *indexes,
                           unsigned stride, const unsigned *link, const ForwardSymbols &symbols,
                           unsigned count, unsigned first, unsigned last) {
    for (unsigned chunk = first; chunk < last; chunk += width) {
        const unsigned lanes = std::min(width, last - chunk);
        const bool all_full = (size_t(chunk + lanes) * stride <= size);
        if (all_full) {
            if (lanes == 8) {
                if (!inverse_group_full<8, Packed>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 7) {
                if (!inverse_group_full<7, Packed>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 6) {
                if (!inverse_group_full<6, Packed>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 5) {
                if (!inverse_group_full<5, Packed>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 4) {
                if (!inverse_group_full<4, Packed>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
        }
        unsigned row[width]{}, out[width]{}, end[width]{};
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const unsigned part = chunk + lane;
            row[lane] = indexes[part];
            out[lane] = part * stride;
            end[lane] = std::min(size, out[lane] + stride);
        }
        for (unsigned i = 0; i < stride; ++i) {
            for (unsigned lane = 0; lane < lanes; ++lane) {
                if (out[lane] == end[lane]) continue;
                const unsigned at = row[lane];
                if (!at) return false;
                if constexpr (Packed) {
                    const unsigned entry = link[at];
                    original[out[lane]++] = std::uint8_t(entry >> 24);
                    row[lane] = entry & 0x00ffffffu;
                } else {
                    original[out[lane]++] = symbols.at(at);
                    row[lane] = link[at];
                }
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(link + row[lane], 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
                _mm_prefetch(reinterpret_cast<const char *>(link + row[lane]), _MM_HINT_T2);
#endif
            }
        }
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const unsigned next = chunk + lane + 1;
            if (row[lane] != (next == count ? 0u : indexes[next])) return false;
        }
    }
    return true;
}

// Entropy work varies widely between neighboring BWT symbol ranges.
// Give each worker the next unclaimed tile. Each tile has a private output
// range, and joining the workers publishes the results in archive order.
struct TileQueue {
    std::atomic<unsigned> next{0};
    unsigned take() { return next.fetch_add(1, std::memory_order_relaxed); }
};

template <unsigned max_workers = 8, typename Function>
bool parallel_ranges(unsigned groups, unsigned requested, Function work) {
    // A zero request still takes the serial path; never divide by workers == 0 in walk.
    const unsigned workers = std::max(1u, std::min({max_workers, groups, requested}));
    const auto walk = [&](unsigned worker) {
        return work(worker * groups / workers, (worker + 1) * groups / workers);
    };
    if (workers <= 1) return work(0, groups);

    std::array<bool, max_workers> valid{};
    fg::parallel_for_workers<max_workers>(workers, [&](unsigned worker) {
        valid[worker] = walk(worker);
    });
    return std::all_of(valid.begin(), valid.begin() + workers, [](bool good) { return good; });
}

inline void bwt_forward_links(const std::uint8_t *transformed, unsigned size, unsigned primary,
                              unsigned *link, ForwardSymbols &symbols, bool packed = false) {
    constexpr unsigned max_chunks = 32;
    const unsigned chunks = size < (8u << 20) ? 1u :
                            std::clamp(fg::available_threads(), 1u, max_chunks);
    struct alignas(64) Histogram { unsigned next[256]{}; };
    std::unique_ptr<Histogram[]> rows(new Histogram[chunks]);
    const unsigned chunk_size = size / chunks;
    parallel_ranges<max_chunks>(chunks, chunks, [&](unsigned first, unsigned last) {
        for (unsigned chunk = first; chunk < last; ++chunk) {
            const unsigned end = chunk + 1 == chunks ? size : (chunk + 1) * chunk_size;
            auto &h = rows[chunk].next;
            for (unsigned i = chunk * chunk_size; i < end; ++i)
                ++h[transformed[i]];
        }
        return true;
    });
    // Consecutive ranges contribute ordered occurrences to the same symbol
    // interval. Invert the mapping to visit the original in forward order.
    unsigned offset = 1;
    for (unsigned symbol = 0; symbol < 256; ++symbol) {
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
            auto &row = rows[chunk];
            const unsigned count = row.next[symbol];
            row.next[symbol] = offset;
            offset += count;
        }
        symbols.end[symbol] = offset;
    }
    if (!packed) symbols.prepare(size);
    link[0] = primary;
    parallel_ranges<max_chunks>(chunks, chunks, [&](unsigned first, unsigned last) {
        constexpr unsigned buf_cap = 16;
        std::unique_ptr<unsigned[][buf_cap]> buf(new (std::nothrow) unsigned[256][buf_cap]);
        std::uint8_t fill[256]{};
        for (unsigned chunk = first; chunk < last; ++chunk) {
            const unsigned start = chunk * chunk_size;
            const unsigned end = chunk + 1 == chunks ? size : (chunk + 1) * chunk_size;
            auto &next = rows[chunk].next;
            if (!buf) {
                for (unsigned i = start; i < end; ++i) {
                    const unsigned sym = transformed[i];
                    const unsigned val = (i + (i >= primary)) | (packed ? (sym << 24) : 0u);
                    link[next[sym]++] = val;
                }
                continue;
            }
            for (unsigned i = start; i < end; ++i) {
                const unsigned sym = transformed[i];
                const unsigned val = (i + (i >= primary)) | (packed ? (sym << 24) : 0u);
                unsigned n = fill[sym];
                buf[sym][n++] = val;
                if (n == buf_cap) {
                    unsigned *dst = link + next[sym];
                    for (unsigned k = 0; k < buf_cap; ++k) dst[k] = buf[sym][k];
                    next[sym] += buf_cap;
                    n = 0;
                }
                fill[sym] = std::uint8_t(n);
            }
            for (unsigned sym = 0; sym < 256; ++sym) {
                const unsigned n = fill[sym];
                if (n) {
                    unsigned *dst = link + next[sym];
                    for (unsigned k = 0; k < n; ++k) dst[k] = buf[sym][k];
                    next[sym] += n;
                    fill[sym] = 0;
                }
            }
        }
        return true;
    });
}

inline bool inverse_bwt_sampled(const std::uint8_t *transformed, std::uint8_t *original,
                                unsigned size, const unsigned *indexes, unsigned stride,
                                unsigned *link) {
    if (!size || !stride) return false;
    const unsigned count = 1 + (size - 1) / stride;
    for (unsigned i = 0; i < count; ++i)
        if (indexes[i] == 0 || indexes[i] > size) return false;
    const bool packed = size < (1u << 24);
    ForwardSymbols symbols;
    bwt_forward_links(transformed, size, indexes[0], link, symbols, packed);
    // Distribute checkpoints evenly across all active workers so intermediate
    // counts (e.g. 128..255 checkpoints on 32 threads) saturate every core
    // instead of idling cores behind coarse 8-lane groups.
    const unsigned workers = std::clamp(fg::available_threads(), 1u, 32u);
    const unsigned requested = size < (8u << 20)
        ? std::min(workers, 1 + (size - 1) / (4 << 20))
        : std::min(workers, count);
    return parallel_ranges<32>(count, requested, [&](unsigned first, unsigned end) {
        return packed
            ? inverse_groups<8, true>(original, size, indexes, stride, link, symbols, count, first, end)
            : inverse_groups<8, false>(original, size, indexes, stride, link, symbols, count, first, end);
    });
}
}
