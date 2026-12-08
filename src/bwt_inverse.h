#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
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

constexpr unsigned inverse_width = 8;

inline bool inverse_groups(const std::uint8_t *transformed, std::uint8_t *original,
                            unsigned size, const unsigned *indexes, unsigned stride,
                            const unsigned *link, unsigned count, unsigned first, unsigned last) {
    constexpr unsigned width = inverse_width;
    const unsigned primary = indexes[0];
    for (unsigned chunk = first; chunk < last; chunk += width) {
        unsigned row[width]{}, out[width]{};
        const unsigned lanes = std::min(width, count - chunk);
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const unsigned next = chunk + lane + 1;
            row[lane] = next == count ? 0 : indexes[next];
            out[lane] = std::min(size, next * stride);
        }
        for (unsigned i = 0; i < stride; ++i) {
            for (unsigned lane = 0; lane < lanes; ++lane) {
                if (out[lane] == (chunk + lane) * stride) continue;
                const unsigned at = row[lane];
                if (at == primary) return false;
                original[--out[lane]] = transformed[at - (at > primary)];
                row[lane] = link[at];
            }
        }
        for (unsigned lane = 0; lane < lanes; ++lane)
            if (row[lane] != indexes[chunk + lane]) return false;
    }
    return true;
}

template <typename Function>
bool parallel_ranges(unsigned groups, unsigned requested, Function work) {
    constexpr unsigned max_workers = 8;
    const unsigned workers = std::min({max_workers, groups, requested});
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
    } catch (const std::system_error &) {
        // The caller handles any groups that could not get a worker.
    }
    valid[0] = walk(0);
    for (unsigned i = launched; i < workers; ++i) valid[i] = walk(i);
    for (unsigned i = 1; i < launched; ++i) threads[i - 1].join();
    return std::all_of(valid.begin(), valid.begin() + workers, [](bool good) { return good; });
}

inline void bwt_links_parallel(const std::uint8_t *transformed, unsigned size, unsigned primary,
                               unsigned *link) {
    if (size < (8u << 20)) {
        bwt_links(transformed, size, primary, link);
        return;
    }
    constexpr unsigned chunks = 8;
    struct alignas(64) Histogram { unsigned next[256]{}; };
    std::array<Histogram, chunks> rows;
    const unsigned chunk_size = size / chunks;
    parallel_ranges(chunks, chunks, [&](unsigned first, unsigned last) {
        for (unsigned chunk = first; chunk < last; ++chunk) {
            const unsigned end = chunk + 1 == chunks ? size : (chunk + 1) * chunk_size;
            for (unsigned i = chunk * chunk_size; i < end; ++i)
                ++rows[chunk].next[transformed[i]];
        }
        return true;
    });
    // Consecutive ranges contribute occurrences in the same order as the
    // serial link builder. Row zero still represents the virtual sentinel.
    unsigned offset = 1;
    for (unsigned symbol = 0; symbol < 256; ++symbol) {
        for (auto &row : rows) {
            const unsigned count = row.next[symbol];
            row.next[symbol] = offset;
            offset += count;
        }
    }
    link[primary] = 0;
    parallel_ranges(chunks, chunks, [&](unsigned first, unsigned last) {
        for (unsigned chunk = first; chunk < last; ++chunk) {
            const unsigned end = chunk + 1 == chunks ? size : (chunk + 1) * chunk_size;
            auto &next = rows[chunk].next;
            for (unsigned i = chunk * chunk_size; i < end; ++i)
                link[i + (i >= primary)] = next[transformed[i]]++;
        }
        return true;
    });
}

inline bool inverse_bwt_sampled(const std::uint8_t *transformed, std::uint8_t *original,
                                unsigned size, const unsigned *indexes, unsigned stride,
                                unsigned *link) {
    if (!size || !stride) return false;
    const unsigned count = 1 + (size - 1) / stride, primary = indexes[0];
    for (unsigned i = 0; i < count; ++i)
        if (indexes[i] == 0 || indexes[i] > size) return false;
    bwt_links_parallel(transformed, size, primary, link);
    const unsigned groups = (count + inverse_width - 1) / inverse_width;
    return parallel_ranges(groups, 1 + (size - 1) / (4 << 20), [&](unsigned first, unsigned end) {
        return inverse_groups(transformed, original, size, indexes, stride, link, count,
                              first * inverse_width, end * inverse_width);
    });
}
}
