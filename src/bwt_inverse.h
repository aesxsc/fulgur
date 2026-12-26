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

namespace bwt {
inline void bwt_links(const std::uint8_t *transformed, unsigned size, unsigned primary,
                      unsigned *link) {
    std::array<unsigned, 256> next{};
    for (unsigned i = 0; i < size; ++i) ++next[transformed[i]];
    unsigned offset = 1; // Row zero begins with the virtual sentinel.
    for (auto &count : next) {
        const unsigned start = offset;
        offset += count;
        count = start;
    }
    link[primary] = 0;
    for (unsigned i = 0; i < size; ++i)
        link[i + (i >= primary)] = next[transformed[i]]++;
}

inline bool inverse_bwt(const std::uint8_t *transformed, std::uint8_t *original, unsigned size,
                        unsigned primary, unsigned *link) {
    if (primary == 0 || primary > size) return false;
    bwt_links(transformed, size, primary, link);
    unsigned row = 0;
    for (unsigned i = size; i > 0;) {
        if (row == primary) return false;
        original[--i] = transformed[row - (row > primary)];
        row = link[row];
    }
    return row == primary;
}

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

template<unsigned width>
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
            target[lane][i] = symbols.at(at);
            row[lane] = link[at];
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(link + row[lane], 0, 1);
#endif
        }
    }
    for (unsigned lane = 0; lane < width; ++lane) {
        const unsigned next = chunk + lane + 1;
        if (row[lane] != (next == count ? 0u : indexes[next])) return false;
    }
    return true;
}

template<unsigned width>
inline bool inverse_groups(std::uint8_t *original, unsigned size, const unsigned *indexes,
                           unsigned stride, const unsigned *link, const ForwardSymbols &symbols,
                           unsigned count, unsigned first, unsigned last) {
    for (unsigned chunk = first; chunk < last; chunk += width) {
        const unsigned lanes = std::min(width, last - chunk);
        const bool all_full = (size_t(chunk + lanes) * stride <= size);
        if (all_full) {
            if (lanes == 8) {
                if (!inverse_group_full<8>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 7) {
                if (!inverse_group_full<7>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 6) {
                if (!inverse_group_full<6>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 5) {
                if (!inverse_group_full<5>(original, stride, indexes, link, symbols, count, chunk)) return false;
                continue;
            }
            if (lanes == 4) {
                if (!inverse_group_full<4>(original, stride, indexes, link, symbols, count, chunk)) return false;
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
                original[out[lane]++] = symbols.at(at);
                row[lane] = link[at];
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(link + row[lane], 0, 1);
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

    std::array<std::thread, max_workers - 1> threads;
    std::array<bool, max_workers> valid{};
    unsigned launched = 1;
    try {
        for (; launched < workers; ++launched) {
            const unsigned worker = launched;
            threads[worker - 1] = std::thread([&, worker] { valid[worker] = walk(worker); });
        }
    } catch (const std::bad_alloc &) {
        // A worker launch can fail after other workers have started.
    } catch (const std::system_error &) {
        // Unstarted ranges run on the calling thread below.
    }
    valid[0] = walk(0);
    for (unsigned i = launched; i < workers; ++i) valid[i] = walk(i);
    for (unsigned i = 1; i < launched; ++i) threads[i - 1].join();
    return std::all_of(valid.begin(), valid.begin() + workers, [](bool good) { return good; });
}

inline void bwt_forward_links(const std::uint8_t *transformed, unsigned size, unsigned primary,
                              unsigned *link, ForwardSymbols &symbols) {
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
    symbols.prepare(size);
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
                for (unsigned i = start; i < end; ++i)
                    link[next[transformed[i]]++] = i + (i >= primary);
                continue;
            }
            for (unsigned i = start; i < end; ++i) {
                const unsigned sym = transformed[i];
                const unsigned val = i + (i >= primary);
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
    ForwardSymbols symbols;
    bwt_forward_links(transformed, size, indexes[0], link, symbols);
    // Distribute checkpoints evenly across all active workers so intermediate
    // counts (e.g. 128..255 checkpoints on 32 threads) saturate every core
    // instead of idling cores behind coarse 8-lane groups.
    const unsigned workers = std::clamp(fg::available_threads(), 1u, 32u);
    const unsigned requested = size < (8u << 20)
        ? std::min(workers, 1 + (size - 1) / (4 << 20))
        : std::min(workers, count);
    return parallel_ranges<32>(count, requested, [&](unsigned first, unsigned end) {
        return inverse_groups<8>(original, size, indexes, stride, link, symbols, count, first, end);
    });
}
}
