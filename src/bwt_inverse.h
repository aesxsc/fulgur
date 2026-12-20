#pragma once

#include "parallelism.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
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
inline bool inverse_groups(std::uint8_t *original, unsigned size, const unsigned *indexes,
                           unsigned stride, const unsigned *link, const ForwardSymbols &symbols,
                           unsigned count, unsigned first, unsigned last) {
    for (unsigned chunk = first; chunk < last; chunk += width) {
        unsigned row[width]{}, out[width]{}, end[width]{};
        const unsigned lanes = std::min(width, count - chunk);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const unsigned part = chunk + lane;
            row[lane] = indexes[part];
            out[lane] = part * stride;
            end[lane] = std::min(size, out[lane] + stride);
        }
        if (lanes == width && end[width - 1] - out[width - 1] == stride) {
            std::array<std::uint8_t *, width> target;
            for (unsigned lane = 0; lane < width; ++lane)
                target[lane] = original + out[lane];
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
        } else {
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
    constexpr unsigned max_chunks = 8;
    const unsigned chunks = size < (8u << 20) ? 1u :
                            std::clamp(fg::available_threads(), 1u, max_chunks);
    struct alignas(64) Histogram { unsigned next[256]{}; };
    std::array<Histogram, max_chunks> rows;
    const unsigned chunk_size = size / chunks;
    parallel_ranges(chunks, chunks, [&](unsigned first, unsigned last) {
        for (unsigned chunk = first; chunk < last; ++chunk) {
            const unsigned end = chunk + 1 == chunks ? size : (chunk + 1) * chunk_size;
            for (unsigned i = chunk * chunk_size; i < end; ++i)
                ++rows[chunk].next[transformed[i]];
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
    parallel_ranges(chunks, chunks, [&](unsigned first, unsigned last) {
        for (unsigned chunk = first; chunk < last; ++chunk) {
            const unsigned end = chunk + 1 == chunks ? size : (chunk + 1) * chunk_size;
            auto &next = rows[chunk].next;
            for (unsigned i = chunk * chunk_size; i < end; ++i)
                link[next[transformed[i]]++] = i + (i >= primary);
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
    // Use four concurrent walks per thread when eight would leave
    // cores idle on intermediate-sized members. Keep eight on full blocks.
    const unsigned workers = std::clamp(fg::available_threads(), 1u, 32u);
    const bool narrow = size >= (8u << 20) && count <= 4 * workers;
    const unsigned width = narrow ? 4 : 8;
    const unsigned groups = (count + width - 1) / width;
    const unsigned requested = size < (8u << 20)
        ? std::min(workers, 1 + (size - 1) / (4 << 20)) : workers;
    return parallel_ranges<32>(groups, requested, [&](unsigned first, unsigned end) {
        const auto walk = narrow ? inverse_groups<4> : inverse_groups<8>;
        return walk(original, size, indexes, stride, link, symbols, count, first * width, end * width);
    });
}
}
