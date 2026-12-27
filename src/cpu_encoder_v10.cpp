#include "cpu_encoder.h"
#include "parallelism.h"
#include "cpu_entropy.h"
#include "cpu_group.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace fg {
namespace {
using namespace cpu_entropy;

struct GroupSplit : SplitLz {
    byte contexts[max_tile];
};

constexpr unsigned hash_bits = 16;
constexpr unsigned hash_slots = 1u << hash_bits;
constexpr unsigned seed_history = 1u << 20u;
constexpr unsigned seed_near = 1u << 18u;
constexpr unsigned history = group_size;

struct MatchIndex {
    static constexpr unsigned position_mask = (1u << 24u) - 1u;
    static_assert(group_size <= position_mask);

    // Keep four recent probes in one 16-byte bucket. Newest first so
    // equal-price matches prefer the shorter distance.
    struct Bucket {
        unsigned entries[4];
    };
    Bucket buckets[hash_slots]{};

    static uint32_t key(uint32_t word) { return word * 2654435761u; }
    static unsigned tag(uint32_t key) { return (key << hash_bits) & ~position_mask; }
    // XOR removes a matching tag. A mismatched tag leaves the candidate
    // beyond the batch; an empty slot underflows or fails the same bound.
    static unsigned position(unsigned entry, unsigned tag) { return (entry ^ tag) - 1u; }

    const Bucket &find(uint32_t key) const { return buckets[key >> (32u - hash_bits)]; }

    Bucket add(uint32_t key, unsigned position) {
        auto &bucket = buckets[key >> (32u - hash_bits)];
        const auto previous = bucket;
        bucket = {{(position + 1u) | tag(key), previous.entries[0],
                   previous.entries[1], previous.entries[2]}};
        return previous;
    }
};

unsigned match_length(const byte *a, const byte *b, unsigned limit) {
    unsigned length = 4;
#if defined(_M_X64) || defined(__x86_64__) || \
    ((defined(__aarch64__) || defined(_M_ARM64)) && (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    while (limit - length >= 8) {
        const uint64_t difference = load<uint64_t>(a + length) ^ load<uint64_t>(b + length);
        if (difference) {
#ifdef _MSC_VER
            unsigned long bit;
            _BitScanForward64(&bit, difference);
            return length + unsigned(bit / 8u);
#else
            return length + unsigned(__builtin_ctzll(difference)) / 8u;
#endif
        }
        length += 8;
    }
#else
    while (limit - length >= 8 && load<uint64_t>(a + length) == load<uint64_t>(b + length))
        length += 8;
#endif
    while (length < limit && a[length] == b[length]) ++length;
    return length;
}

unsigned encode_lz(const byte *input, unsigned start, unsigned raw, unsigned size,
                   MatchIndex &index, byte *scratch, const ParsePrices &prices) {
    const unsigned literal_bits = prices.literal;
    // Lazy matching runs only after a match of at most 16 bytes. The
    // threshold numerator stays below 4096 and the divisor is in [48, 128],
    // so rounding the Q24 reciprocal up gives the exact unsigned quotient.
    const unsigned reciprocal = (1u << 24u) / literal_bits + 1u;
    const unsigned end = start + raw;
    unsigned cursor = start, anchor = start;
    recent_distances recent;
    byte *out = scratch;
    while (cursor + 4u <= end) {
        const uint32_t word = load<uint32_t>(input + cursor);
        const uint32_t key = MatchIndex::key(word);
        const unsigned tag = MatchIndex::tag(key);
        const auto previous = index.add(key, cursor);
        unsigned chosen_distance = 0, chosen_length = 0, gain = 0;
        const auto consider = [&](unsigned candidate) {
            if (load<uint32_t>(input + candidate) != word) return;
            const unsigned distance = cursor - candidate;
            const unsigned length = match_length(input + cursor, input + candidate, end - cursor);
            const unsigned cost = prices.literal_run(cursor - anchor) +
                                  prices.control(1, length - 4u) +
                                  prices.control(2, recent.code(distance));
            if (length * literal_bits <= cost + gain) return;
            gain = length * literal_bits - cost;
            chosen_distance = distance;
            chosen_length = length;
        };
        for (unsigned entry : previous.entries) {
            const unsigned candidate = MatchIndex::position(entry, tag);
            if (candidate >= cursor) continue;
            consider(candidate);
            if (chosen_length >= 128u) break;
        }
        for (unsigned distance : {recent.first, recent.second, recent.third})
            if (distance && chosen_length < 128u) consider(cursor - distance);
        if (!chosen_distance) {
            // Reduce match probes where the current literal run has stayed long.
            const unsigned step = std::min(6u, 1u + (cursor - anchor) / 384u);
            cursor += step;
            continue;
        }
        if (chosen_length <= 24u && cursor + 5u <= end) {
            const unsigned next = cursor + 1u;
            const uint32_t next_word = load<uint32_t>(input + next);
            const auto next_key = MatchIndex::key(next_word);
            const auto &bucket = index.find(next_key);
            bool defer = false;
            // Gain already discounts the skipped literal. Retain half a
            // literal of margin against an uncertain one-byte lookahead.
            const unsigned next_cost = literal_bits / 2u + prices.literal_run(next - anchor);
            const unsigned minimum = gain + next_cost + (prices.observed ? 0u : 4u * ParsePrices::units);
            const auto check_lazy = [&](unsigned candidate) {
                const unsigned distance = next - candidate;
                if (distance > history) return false;
                const unsigned distance_cost = prices.control(2, recent.code(distance));
                const unsigned last = (minimum + distance_cost) * reciprocal >> 24u;
                if (last < end - next && input[next + last] == input[candidate + last] &&
                    load<uint32_t>(input + candidate) == next_word) {
                    const unsigned length = match_length(input + next, input + candidate, end - next);
                    if (length * literal_bits >
                        next_cost + distance_cost + prices.control(1, length - 4u) + gain)
                        return true;
                }
                return false;
            };
            for (unsigned entry : bucket.entries) {
                const unsigned candidate = MatchIndex::position(entry, MatchIndex::tag(next_key));
                if (candidate >= next) continue;
                if (check_lazy(candidate)) {
                    defer = true;
                    break;
                }
            }
            if (!defer) {
                for (unsigned distance : {recent.first, recent.second, recent.third}) {
                    if (distance && distance <= next && check_lazy(next - distance)) {
                        defer = true;
                        break;
                    }
                }
            }
            if (defer) {
                cursor = next;
                continue;
            }
        }
        const unsigned next = cursor + chosen_length;
        // Keep an anchor near the start of the new match as well as two
        // anchors at its end, using the same three index writes.
        const unsigned first = std::min(cursor + 2u, next - 3u);
        while (cursor > anchor && cursor > chosen_distance &&
               input[cursor - 1u] == input[cursor - chosen_distance - 1u]) {
            --cursor;
            ++chosen_length;
        }
        const unsigned literals = cursor - anchor;
        const unsigned command = varsize(literals) + literals +
            varsize(chosen_length - 4u) + varsize(chosen_distance);
        if (command >= raw - unsigned(out - scratch)) return raw;
        putvar(out, literals);
        std::memcpy(out, input + anchor, literals);
        out += literals;
        putvar(out, chosen_length - 4u);
        putvar(out, chosen_distance);
        recent.use(chosen_distance);
        cursor = next;
        anchor = next;
        for (unsigned pos : {first, next - 2u, next - 1u})
            if (pos + 4u <= size) index.add(MatchIndex::key(load<uint32_t>(input + pos)), pos);
    }
    if (anchor != end) {
        const unsigned literals = end - anchor;
        if (varsize(literals) + literals >= raw - unsigned(out - scratch)) return raw;
        putvar(out, literals);
        std::memcpy(out, input + anchor, literals);
        out += literals;
    }
    return unsigned(out - scratch);
}

unsigned verified_period(const byte *input, unsigned size) {
    for (unsigned period : {1u, 2u, 4u, 8u, 16u}) {
        if (size >= 2u * period && std::memcmp(input, input + period, size - period) == 0)
            return period;
    }
    return 0;
}

constexpr unsigned column_streams = 4;
constexpr unsigned max_column_period = 8;
using ByteHistogram = std::array<unsigned, 256>;

struct ColumnConfig {
    unsigned period = 0;
    unsigned transform = 0;
    explicit operator bool() const { return period != 0u; }
};

double entropy_bits(const ByteHistogram &histogram, unsigned total) {
    if (!total) return 0.0;
    double bits = total * std::log2(double(total));
    for (unsigned count : histogram)
        if (count) bits -= count * std::log2(double(count));
    return bits;
}

inline byte transform_byte(const byte *input, unsigned pos, unsigned P, unsigned tr) {
    const byte v = input[pos];
    if (tr == 0u) return v;
    if (tr == 1u) return byte(v - input[pos - P]);
    return byte(v ^ input[pos - P]);
}

struct ColumnBook {
    std::array<byte, 256> lengths{};
    std::array<unsigned, 256> codes{};
    unsigned symbols = 0;
    byte constant = 0;

    explicit ColumnBook(const ByteHistogram &histogram) {
        std::array<unsigned, 256> leaves;
        for (unsigned s = 0; s < histogram.size(); ++s)
            if (histogram[s]) leaves[symbols++] = s;
        if (symbols == 1u) {
            constant = byte(leaves[0]);
            return;
        }
        std::sort(leaves.begin(), leaves.begin() + symbols, [&](unsigned a, unsigned b) {
            return histogram[a] == histogram[b] ? a < b : histogram[a] < histogram[b];
        });

        // The two queues hold sorted leaves and ascending internal-node weights.
        // Round rare counts up if the unrestricted tree exceeds the wire limit.
        unsigned longest;
        for (unsigned scale = 1u;; scale *= 2u) {
            std::array<unsigned, 511> weights, parent;
            for (unsigned i = 0; i < symbols; ++i) {
                const unsigned s = leaves[i];
                weights[s] = (histogram[s] + scale - 1u) / scale;
            }
            unsigned leaf = 0, node = 256;
            const auto take = [&](unsigned written) {
                if (leaf < symbols && (node == written || weights[leaves[leaf]] <= weights[node]))
                    return leaves[leaf++];
                return node++;
            };
            for (unsigned written = 256; written < 255u + symbols; ++written) {
                const unsigned left = take(written);
                const unsigned right = take(written);
                weights[written] = weights[left] + weights[right];
                parent[left] = parent[right] = written;
            }
            const unsigned root = 254u + symbols;
            longest = 0;
            for (unsigned i = 0; i < symbols; ++i) {
                const unsigned s = leaves[i];
                unsigned length = 0;
                for (unsigned current = s; current != root; current = parent[current]) ++length;
                lengths[s] = byte(length);
                longest = std::max(longest, length);
            }
            if (longest <= sppe_max_code_bits) break;
        }

        unsigned counts[sppe_max_code_bits + 1u]{};
        for (byte length : lengths)
            if (length) ++counts[length];
        unsigned canonical[sppe_max_code_bits + 1u]{};
        for (unsigned length = 1; length <= sppe_max_code_bits; ++length)
            canonical[length] = (canonical[length - 1] + counts[length - 1]) << 1u;
        for (unsigned s = 0; s < lengths.size(); ++s)
            if (const unsigned length = lengths[s])
                codes[s] = reverse_code_bits(canonical[length]++, length);
    }

    unsigned table_bytes() const { return symbols == 1u ? 2u : 129u; }

    byte *write(byte *out) const {
        if (symbols == 1u) {
            *out++ = 0u;
            *out++ = constant;
        } else {
            *out++ = 1u;
            for (unsigned s = 0; s < lengths.size(); s += 2u)
                *out++ = byte(lengths[s] | (lengths[s + 1u] << 4u));
        }
        return out;
    }
};

struct ColumnWork {
    std::array<std::array<ByteHistogram, max_column_period>, column_streams> col_samples{};
    std::array<ByteHistogram, max_column_period> col_hist{};
    ByteHistogram cluster_hist[max_column_period]{};
};

class ColumnWorkCache {
    static constexpr size_t max_cached = 16u;
    std::mutex mu_;
    std::array<std::unique_ptr<ColumnWork>, max_cached> free_{};
    size_t count_ = 0;
public:
    std::unique_ptr<ColumnWork> acquire() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (count_ > 0) return std::move(free_[--count_]);
        }
        return std::unique_ptr<ColumnWork>(new (std::nothrow) ColumnWork);
    }
    void release(std::unique_ptr<ColumnWork> p) noexcept {
        if (!p) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (count_ < max_cached) free_[count_++] = std::move(p);
    }
    void trim() noexcept {
        std::array<std::unique_ptr<ColumnWork>, max_cached> drop{};
        size_t n = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            n = count_;
            for (size_t i = 0; i < n; ++i) drop[i] = std::move(free_[i]);
            count_ = 0;
        }
    }
};

ColumnWorkCache &col_work_cache() {
    static ColumnWorkCache cache;
    return cache;
}

unsigned encode_column_record(const byte *input, unsigned size, byte *output, unsigned limit,
                              ColumnConfig cfg) {
    const unsigned P = cfg.period;
    const unsigned tr = cfg.transform;
    const unsigned prefix = tr ? P : 0u;
    if (P < 2u || P > max_column_period || size < prefix + P * column_streams) return size;
    const unsigned rows = (size - prefix) / P;
    const unsigned tail = (size - prefix) - rows * P;

    // Collect per-stream, per-column histograms of the transformed bytes.
    auto work = col_work_cache().acquire();
    if (!work) return size;
    struct ColWorkGuard {
        std::unique_ptr<ColumnWork> &p;
        ~ColWorkGuard() { col_work_cache().release(std::move(p)); }
    } work_guard{work};
    std::memset(work->col_samples.data(), 0, sizeof(work->col_samples));
    std::memset(work->col_hist.data(), 0, sizeof(work->col_hist));
    std::memset(work->cluster_hist, 0, sizeof(work->cluster_hist));
    auto &col_samples = work->col_samples;
    auto &col_hist = work->col_hist;
    auto &cluster_hist = work->cluster_hist;
    const auto accum_hist = [&](auto get_byte) {
        for (unsigned stream = 0; stream < column_streams; ++stream) {
            const unsigned first = rows * stream / column_streams;
            const unsigned last = rows * (stream + 1u) / column_streams;
            for (unsigned row = first; row < last; ++row) {
                const unsigned base = prefix + row * P;
                for (unsigned c = 0; c < P; ++c)
                    ++col_samples[stream][c][get_byte(base + c)];
            }
            for (unsigned c = 0; c < P; ++c)
                for (unsigned s = 0; s < 256u; ++s)
                    col_hist[c][s] += col_samples[stream][c][s];
        }
    };
    if (tr == 0u) accum_hist([&](unsigned pos) { return input[pos]; });
    else if (tr == 1u) accum_hist([&](unsigned pos) { return byte(input[pos] - input[pos - P]); });
    else accum_hist([&](unsigned pos) { return byte(input[pos] ^ input[pos - P]); });

    // Mark nearly uniform noisy columns as verbatim bypass (model 0).
    byte pos_map[max_column_period]{};
    unsigned col_cluster[max_column_period]{};
    double cluster_h[max_column_period]{};
    unsigned cluster_cols[max_column_period]{};
    unsigned num_models = 0u, bypass_cols = 0u;
    for (unsigned c = 0; c < P; ++c) {
        const double h = entropy_bits(col_hist[c], rows);
        if (h > 7.80 * rows) {
            pos_map[c] = 0u;
            col_cluster[c] = max_column_period;
            ++bypass_cols;
        } else {
            col_cluster[c] = num_models;
            cluster_hist[num_models] = col_hist[c];
            cluster_h[num_models] = h;
            cluster_cols[num_models] = 1u;
            ++num_models;
        }
    }
    if (num_models == 0u) return size;

    // SPPE encodes at most sppe_max_models (7) distinct models; when all 8
    // columns of a stride-8 block are kept, merge the pair with the smallest
    // entropy penalty so columns share a model cleanly without overflowing.
    while (num_models > sppe_max_models) {
        unsigned best_a = 0u, best_b = 1u;
        double best_cost = std::numeric_limits<double>::infinity();
        ByteHistogram merged{};
        for (unsigned a = 0; a < num_models; ++a) {
            for (unsigned b = a + 1u; b < num_models; ++b) {
                for (unsigned s = 0; s < 256u; ++s)
                    merged[s] = cluster_hist[a][s] + cluster_hist[b][s];
                const double mh = entropy_bits(merged, (cluster_cols[a] + cluster_cols[b]) * rows);
                const double cost = mh - cluster_h[a] - cluster_h[b];
                if (cost < best_cost) {
                    best_cost = cost;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        for (unsigned s = 0; s < 256u; ++s) cluster_hist[best_a][s] += cluster_hist[best_b][s];
        cluster_cols[best_a] += cluster_cols[best_b];
        cluster_h[best_a] = entropy_bits(cluster_hist[best_a], cluster_cols[best_a] * rows);
        const unsigned last = num_models - 1u;
        for (unsigned c = 0; c < P; ++c) {
            if (col_cluster[c] == best_b) col_cluster[c] = best_a;
            else if (col_cluster[c] == last) col_cluster[c] = best_b;
        }
        if (best_b != last) {
            cluster_hist[best_b] = cluster_hist[last];
            cluster_cols[best_b] = cluster_cols[last];
            cluster_h[best_b] = cluster_h[last];
        }
        --num_models;
    }

    std::array<ByteHistogram, sppe_max_models> model_hist{};
    std::array<std::array<ByteHistogram, sppe_max_models>, column_streams> model_samples{};
    for (unsigned c = 0; c < P; ++c) {
        if (col_cluster[c] >= num_models) continue;
        const unsigned m = col_cluster[c];
        pos_map[c] = byte(m + 1u);
        for (unsigned s = 0; s < 256u; ++s) model_hist[m][s] += col_hist[c][s];
        for (unsigned stream = 0; stream < column_streams; ++stream)
            for (unsigned s = 0; s < 256u; ++s)
                model_samples[stream][m][s] += col_samples[stream][c][s];
    }

    std::vector<ColumnBook> books;
    books.reserve(num_models);
    bool coded = false;
    unsigned table_total = 0u;
    for (unsigned m = 0; m < num_models; ++m) {
        books.emplace_back(model_hist[m]);
        table_total += books.back().table_bytes();
        coded |= books.back().symbols > 1u;
    }

    const bool has_bypass = bypass_cols > 0u;
    unsigned map_bytes = 0u;
    if (num_models == 1u && !has_bypass) map_bytes = 0u;
    else if (num_models == 1u) map_bytes = (P + 7u) >> 3u;
    else if (num_models <= 3u) map_bytes = (P + 3u) >> 2u;
    else map_bytes = (P + 1u) >> 1u;

    const unsigned body_raw_bytes = rows * bypass_cols;
    unsigned packed = 2u + map_bytes + table_total + prefix + body_raw_bytes + tail;
    unsigned stream_bytes[column_streams]{};
    if (coded) {
        packed += 4u * column_streams;
        for (unsigned stream = 0; stream < column_streams; ++stream) {
            unsigned bits = 0u;
            for (unsigned m = 0; m < num_models; ++m) {
                if (books[m].symbols <= 1u) continue;
                for (unsigned s = 0; s < 256u; ++s)
                    bits += model_samples[stream][m][s] * books[m].lengths[s];
            }
            stream_bytes[stream] = (bits + 7u) / 8u;
            packed += stream_bytes[stream];
        }
    }
    if (packed >= size || packed > limit) return size;

    byte *out = output;
    *out++ = byte(tr | ((num_models - 1u) << 2u) | (coded ? (2u << 5u) : 0u) |
                  (has_bypass ? 0x80u : 0u));
    *out++ = byte(P - 1u);
    if (map_bytes) {
        std::memset(out, 0, map_bytes);
        if (num_models == 1u) {
            for (unsigned j = 0; j < P; ++j)
                out[j >> 3u] |= byte((pos_map[j] & 1u) << (j & 7u));
        } else if (num_models <= 3u) {
            for (unsigned j = 0; j < P; ++j)
                out[j >> 2u] |= byte((pos_map[j] & 3u) << ((j & 3u) * 2u));
        } else {
            for (unsigned j = 0; j < P; ++j)
                out[j >> 1u] |= byte((pos_map[j] & 15u) << ((j & 1u) * 4u));
        }
        out += map_bytes;
    }
    for (const auto &book : books) out = book.write(out);
    if (coded) {
        for (unsigned bytes : stream_bytes) {
            put32(out, bytes);
            out += 4u;
        }
    }
    if (prefix) {
        std::memcpy(out, input, prefix);
        out += prefix;
    }
    if (has_bypass) {
        for (unsigned row = 0; row < rows; ++row) {
            const unsigned base = prefix + row * P;
            for (unsigned c = 0; c < P; ++c)
                if (pos_map[c] == 0u) *out++ = transform_byte(input, base + c, P, tr);
        }
    }
    if (tail) {
        std::memcpy(out, input + prefix + rows * P, tail);
        out += tail;
    }
    if (!coded) return packed;

    const auto emit_streams = [&](auto get_byte) {
        for (unsigned stream = 0; stream < column_streams; ++stream) {
            const unsigned first = rows * stream / column_streams;
            const unsigned last = rows * (stream + 1u) / column_streams;
            uint64_t accumulator = 0;
            unsigned pending = 0;
            for (unsigned row = first; row < last; ++row) {
                const unsigned base = prefix + row * P;
                for (unsigned c = 0; c < P; ++c) {
                    const unsigned cid = pos_map[c];
                    if (cid == 0u) continue;
                    const auto &book = books[cid - 1u];
                    if (book.symbols <= 1u) continue;
                    const unsigned value = get_byte(base + c);
                    accumulator |= uint64_t(book.codes[value]) << pending;
                    pending += book.lengths[value];
                    if (pending >= 32u) {
                        put32(out, unsigned(accumulator));
                        out += 4u;
                        accumulator >>= 32u;
                        pending -= 32u;
                    }
                }
            }
            for (unsigned bits = 0; bits < pending; bits += 8u) *out++ = byte(accumulator >> bits);
        }
    };
    if (tr == 0u) emit_streams([&](unsigned pos) { return input[pos]; });
    else if (tr == 1u) emit_streams([&](unsigned pos) { return byte(input[pos] - input[pos - P]); });
    else emit_streams([&](unsigned pos) { return byte(input[pos] ^ input[pos - P]); });
    return packed;
}

fg_status encode_column_records(const byte *input, unsigned begin, unsigned end,
                                byte *output, size_t capacity, size_t &written,
                                ColumnConfig cfg) {
    size_t offset = 0;
    for (unsigned start = begin; start < end;) {
        const unsigned raw = std::min(largest_record, end - start);
        if (capacity - offset < record) return FG_NO_SPACE;
        byte *header = output + offset;
        const unsigned limit = unsigned(std::min<size_t>(raw, capacity - offset - record));
        const unsigned packed = encode_column_record(input + start, raw, header + record, limit, cfg);
        if (packed > limit) return FG_NO_SPACE;
        if (packed == raw) std::memcpy(header + record, input + start, raw);
        put32(header, raw);
        put32(header + 4u, packed == raw ? packed : packed | structured_entropy_flag);
        put32(header + 8u, adler32(input + start, raw));
        offset += record + packed;
        start += raw;
    }
    written = offset;
    return FG_OK;
}

struct LiteralBound {
    unsigned high[16][16]{};
    unsigned low[16][16]{};

    void count(const byte *literals, const byte *body, unsigned start, unsigned size) {
        for (unsigned i = 0; i < size; ++i) {
            const unsigned value = literals[i];
            const unsigned nibble = value >> 4u;
            const unsigned prev = (start + i) ? body[start + i - 1u] >> 4u : 0u;
            ++high[prev][nibble];
            ++low[nibble][value & 15u];
        }
    }
};

// Combine two Adler-32 values without another pass over the member bytes.
unsigned combine_adler(unsigned left, unsigned right, unsigned size) {
    constexpr uint64_t base = 65521;
    const uint64_t rem = size % base;
    uint64_t sum1 = left & 0xffffu;
    uint64_t sum2 = rem * sum1 % base;
    sum1 += (right & 0xffffu) + base - 1u;
    sum2 += ((left >> 16) & 0xffffu) + ((right >> 16) & 0xffffu) + base - rem;
    if (sum1 >= base) sum1 -= base;
    if (sum1 >= base) sum1 -= base;
    if (sum2 >= (base << 1)) sum2 -= base << 1;
    if (sum2 >= base) sum2 -= base;
    return unsigned(sum1 | (sum2 << 16));
}

struct GroupTile {
    unsigned raw, literals, count, side_bits;
    unsigned symbols_at, contexts_at, side_at;
};

// Accumulates one contiguous run of records that have an LZ split and
// serializes the pooled contextual/shared-control group. The caller falls
// back to the already-written per-record bytes when this loses.
struct GroupPool {
    unsigned control[3][64]{};
    LiteralBound model;
    std::vector<GroupTile> tiles;
    std::vector<byte> symbols, contexts, side, wire;
    unsigned next_start = 0, raw_total = 0, checksum = 1;

    bool add(const LiteralBound &tile, const GroupSplit &split, unsigned start, unsigned raw,
             unsigned record_checksum) {
        if (tiles.size() >= group_codec::max_members) return false;
        if (!tiles.empty() && start != next_start) return false;
        // partition_lz writes LL, ML, distance backwards, optionally
        // followed by a final literal run.
        unsigned end = split.count;
        while (end - split.literals >= 3u) {
            ++control[0][split.symbols[--end]];
            ++control[1][split.symbols[--end]];
            ++control[2][split.symbols[--end]];
        }
        if (end != split.literals) ++control[0][split.symbols[--end]];
        for (unsigned i = 0; i < 16; ++i) {
            for (unsigned j = 0; j < 16; ++j) {
                model.high[i][j] += tile.high[i][j];
                model.low[i][j] += tile.low[i][j];
            }
        }
        tiles.push_back({raw, split.literals, split.count, split.bits,
                         unsigned(symbols.size()), unsigned(contexts.size()), unsigned(side.size())});
        symbols.insert(symbols.end(), split.symbols, split.symbols + split.count);
        contexts.insert(contexts.end(), split.contexts, split.contexts + split.literals);
        side.insert(side.end(), split.side, split.side + ((split.bits + 7u) >> 3u));
        next_start = start + raw;
        raw_total += raw;
        checksum = combine_adler(checksum, record_checksum, raw);
        return true;
    }

    size_t serialize(size_t baseline) {
        if (tiles.empty()) return 0;
        wire.clear();
        group_codec::put(wire, unsigned(tiles.size()));
        for (const auto &tile : tiles) {
            wire.push_back(byte(tile.raw));
            wire.push_back(byte(tile.raw >> 8u));
        }
        group_codec::Group group;
        uint64_t price = 0;
        for (unsigned i = 0; i < 3; ++i) price += group.control[i].serialize(wire, control[i]);
        for (unsigned i = 0; i < 16; ++i) {
            price += group.high[i].serialize(wire, model.high[i]);
            price += group.low[i].serialize(wire, model.low[i]);
        }
        // A final lane state holds less than eight bits of growth above its
        // initial state. Allow one byte per lane before charging emitted bytes.
        const size_t priced_bytes = size_t(price / (log_scale * 8u));
        const size_t lanes = 4u * tiles.size();
        // Each lane has a four-byte state and at least one length byte.
        size_t minimum = record + wire.size() + side.size() + 4u * lanes +
                         std::max(lanes, priced_bytes);
        for (const auto &tile : tiles) minimum += varsize(tile.side_bits);
#ifdef NDEBUG
        if (minimum >= baseline) return 0;
#else
        // Exercise even rejected groups against the real emitter in debug tests.
        (void)baseline;
#endif
        for (const auto &tile : tiles) {
            const group_codec::TileView view{
                tile.literals, tile.count, tile.side_bits,
                symbols.data() + tile.symbols_at,
                tile.literals ? contexts.data() + tile.contexts_at : nullptr,
                tile.side_bits ? side.data() + tile.side_at : nullptr};
            if (!group.emit(wire, view)) {
                wire.clear();
                return 0;
            }
        }
        assert(minimum <= record + wire.size());
        return wire.size();
    }

    void reset() {
        std::memset(control, 0, sizeof(control));
        model = LiteralBound{};
        tiles.clear();
        symbols.clear();
        contexts.clear();
        side.clear();
        next_start = raw_total = 0;
        checksum = 1;
    }
};

bool partition_lz(const byte *input, unsigned packed, unsigned raw, GroupSplit &split,
                  const byte *body, LiteralBound &bound) {
    // Each field uses a single slot and at most seven side bits per original
    // varint byte, even when an explicit recent-distance code adds two.
    const byte *const input_end = input + packed;
    byte *const control_end = split.symbols + packed;
    byte *control = control_end, *literal = split.symbols;
    ControlBits sides{split.side};
    recent_distances recent;
    unsigned produced = 0;
    while (produced < raw) {
        const unsigned count = read_var(input, input_end);
        if (count > raw - produced || count > unsigned(input_end - input)) return false;
        *--control = byte(sides.slot(count));
        bound.count(input, body, produced, count);
        auto *context = split.contexts + (literal - split.symbols);
        for (unsigned i = 0; i < count; ++i)
            context[i] = produced + i ? body[produced + i - 1u] >> 4u : 0u;
        std::memcpy(literal, input, count);
        literal += count;
        input += count;
        produced += count;
        if (produced == raw) break;
        const unsigned length = read_var(input, input_end);
        const unsigned distance = read_var(input, input_end);
        if (raw - produced < 4u || length > raw - produced - 4u ||
            distance == 0u || distance > group_size) return false;
        *--control = byte(sides.slot(length));
        *--control = byte(sides.slot(recent.code(distance)));
        recent.use(distance);
        produced += length + 4u;
    }
    if (input != input_end || control_end - control < 3) return false;
    sides.finish();
    split.literals = unsigned(literal - split.symbols);
    split.count = split.literals + unsigned(control_end - control);
    split.bits = sides.bits;
    std::memmove(literal, control, size_t(control_end - control));
    return true;
}

struct RecordWork {
    byte scratch[max_tile], entropy[max_tile], split_entropy[max_tile];
    GroupSplit split;
    ParsePrices prices;
    GroupPool pooled;
};

struct V10WorkerScratch {
    MatchIndex index;
    RecordWork rwork;
};

class V10ScratchCache {
    static constexpr size_t max_cached = 32u;
    std::mutex mu_;
    std::array<std::unique_ptr<V10WorkerScratch>, max_cached> free_{};
    size_t count_ = 0;

public:
    std::unique_ptr<V10WorkerScratch> acquire() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (count_ > 0) return std::move(free_[--count_]);
        }
        return std::unique_ptr<V10WorkerScratch>(new (std::nothrow) V10WorkerScratch);
    }

    void release(std::unique_ptr<V10WorkerScratch> p) noexcept {
        if (!p) return;
        p->rwork.pooled.reset();
        std::lock_guard<std::mutex> lock(mu_);
        if (count_ < max_cached) free_[count_++] = std::move(p);
    }

    void trim() noexcept {
        std::array<std::unique_ptr<V10WorkerScratch>, max_cached> drop{};
        size_t n = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            n = count_;
            for (size_t i = 0; i < n; ++i) drop[i] = std::move(free_[i]);
            count_ = 0;
        }
    }
};

V10ScratchCache &v10_scratch_cache() {
    static V10ScratchCache cache;
    return cache;
}

fg_status encode_records(const byte *input, unsigned begin, unsigned size, unsigned period,
                         byte *output, size_t capacity, size_t &written, bool reset_history,
                         V10WorkerScratch *reusable = nullptr) {
    std::unique_ptr<V10WorkerScratch> owned_scratch;
    struct ScratchGuard {
        std::unique_ptr<V10WorkerScratch> &p;
        ~ScratchGuard() { v10_scratch_cache().release(std::move(p)); }
    } scratch_guard{owned_scratch};
    V10WorkerScratch *ws = reusable;
    if (!ws) {
        owned_scratch = v10_scratch_cache().acquire();
        if (!owned_scratch) return FG_NO_MEMORY;
        ws = owned_scratch.get();
    }
    MatchIndex *positions = nullptr;
    if (!period && size >= 4) {
        positions = &ws->index;
        std::memset(positions->buckets, 0, sizeof(positions->buckets));
        // Seed the local index densely in the near window and sparsely up to 2 MiB back.
        const unsigned far_start = begin - std::min(begin, seed_history);
        const unsigned near_start = begin - std::min(begin, seed_near);
        for (unsigned pos = far_start; pos + 4u <= near_start; pos += 8u)
            positions->add(MatchIndex::key(load<uint32_t>(input + pos)), pos);
        for (unsigned pos = near_start; pos + 4u <= begin; pos += 4u)
            positions->add(MatchIndex::key(load<uint32_t>(input + pos)), pos);
    }

    RecordWork *rwork = &ws->rwork;
    rwork->prices = ParsePrices{};
    rwork->pooled.reset();
    byte *scratch = rwork->scratch, *entropy = rwork->entropy, *split_entropy = rwork->split_entropy;
    GroupSplit &split = rwork->split;
    ParsePrices &prices = rwork->prices;
    GroupPool &pooled = rwork->pooled;
    size_t offset = 0, group_start = 0;

    // The baseline records are already written. A winning group replaces that
    // span in place; a losing group leaves the per-record bytes untouched.
    const auto flush_group = [&]() {
        if (!pooled.tiles.empty()) {
            const size_t baseline = offset - group_start;
            const size_t bytes = pooled.serialize(baseline);
            if (bytes && record + bytes < baseline) {
                put32(output + group_start, pooled.raw_total);
                put32(output + group_start + 4, unsigned(bytes) | group_codec::flag);
                put32(output + group_start + 8, pooled.checksum);
                std::memcpy(output + group_start + record, pooled.wire.data(), bytes);
                offset = group_start + record + bytes;
            }
        }
        pooled.reset();
    };

    for (unsigned start = begin; start < size;) {
        const unsigned raw = std::min(period ? largest_record : max_tile, size - start);
        unsigned flags = !period && start ? linked_flag : 0;
        const byte *body = input + start;
        const byte *payload = body;
        unsigned packed = raw;
        LiteralBound bound;
        bool measure = false;
        if (period) {
            const unsigned tail = raw % period;
            const unsigned length = 4u + period + tail;
            if (raw >= 2u * period && length < raw) {
                // Constant zero stride-delta, one model, no coded streams.
                scratch[0] = 1;
                scratch[1] = byte(period - 1u);
                scratch[2] = scratch[3] = 0;
                std::memcpy(scratch + 4, body, period);
                std::memcpy(scratch + 4 + period, body + raw - tail, tail);
                packed = length;
                flags = structured_entropy_flag;
                payload = scratch;
            }
        } else if (positions) {
            packed = encode_lz(input, start, raw, size, *positions, scratch, prices);
            if (packed < raw) payload = scratch;
            unsigned slotted = packed;
            if (packed < raw && packed > min_split_header &&
                partition_lz(scratch, packed, raw, split, body, bound)) {
                measure = true;
                slotted = encode_rans<true, true>(split.symbols, split.count, split_entropy, packed,
                                            &split, &prices);
            }
            // The split result tightens the existing entropy bound so the byte
            // model can skip losing streams. Keep byte rANS on an equal-size tie.
            const unsigned byte_limit = slotted < packed ? slotted + 1u : packed;
            const unsigned coded = encode_rans<false>(payload, packed, entropy, byte_limit);
            if (coded < byte_limit) {
                packed = coded;
                flags |= entropy_flag;
                payload = entropy;
            } else if (slotted < packed) {
                packed = slotted;
                flags |= entropy_flag | split_flag | slot_flag | repeat_flag;
                payload = split_entropy;
            }
        }

        const unsigned checksum = adler32(body, raw);
        // The contextual group marker keeps implicit decoder history. Leave
        // the first record of later batches in its ordinary, unlinked form.
        const bool grouped = !period && measure && (start || !reset_history);
        if (!pooled.tiles.empty() && (!grouped || start != pooled.next_start))
            flush_group();

        const size_t record_start = offset;
        const size_t record_size = record + packed;
        if (record_size > capacity - offset) return FG_NO_SPACE;
        put32(output + offset, raw);
        put32(output + offset + 4, packed | flags);
        put32(output + offset + 8, checksum);
        std::memcpy(output + offset + record, payload, packed);
        offset += record_size;

        if (grouped) {
            if (pooled.tiles.empty()) group_start = record_start;
            if (!pooled.add(bound, split, start, raw, checksum)) {
                // The record keeps its baseline bytes; discard only the
                // candidate group (its members are still intact).
                pooled.reset();
            } else if (pooled.tiles.size() == group_codec::max_members) {
                flush_group();
            }
        }
        start += raw;
    }
    flush_group();
    written = offset;
    return FG_OK;
}

ColumnConfig prefer_column_models(const byte *input, unsigned size) {
    if (size < (256u << 10u)) return {};
    constexpr unsigned windows = 8, window = 1024;
    ByteHistogram merged{};
    unsigned wstarts[windows];
    for (unsigned i = 0; i < windows; ++i) {
        const unsigned raw_begin = (size - window - 32u) * i / (windows - 1u) + 16u;
        wstarts[i] = raw_begin & ~15u;
        for (unsigned j = 0; j < window; ++j) ++merged[input[wstarts[i] + j]];
    }
    constexpr unsigned samples = windows * window;
    const double merged_bits = entropy_bits(merged, samples);

    ColumnConfig best{};
    double best_bits = merged_bits;
    for (unsigned P : {2u, 3u, 4u, 6u, 8u}) {
        std::array<ByteHistogram, max_column_period> h_raw{}, h_del{}, h_xor{};
        unsigned col_rows[max_column_period]{};
        for (unsigned i = 0; i < windows; ++i) {
            const unsigned base = (wstarts[i] / P) * P;
            const unsigned w_rows = window / P;
            for (unsigned r = 0; r < w_rows; ++r) {
                const unsigned pos = base + r * P;
                for (unsigned c = 0; c < P; ++c) {
                    const byte v = input[pos + c];
                    const byte prev = input[pos + c - P];
                    ++h_raw[c][v];
                    ++h_del[c][byte(v - prev)];
                    ++h_xor[c][byte(v ^ prev)];
                }
            }
            for (unsigned c = 0; c < P; ++c) col_rows[c] += w_rows;
        }
        const unsigned total_sampled = col_rows[0] * P;
        const auto score = [&](const std::array<ByteHistogram, max_column_period> &h) {
            double bits = 0.0;
            for (unsigned c = 0; c < P; ++c) {
                unsigned distinct = 0u;
                for (unsigned v : h[c]) distinct += (v != 0u);
                // Bias-corrected entropy; treat nearly-uniform noisy columns as 8 bits/byte (bypass).
                const double mm = distinct > 1u ? 0.7213475 * double(distinct - 1u) : 0.0;
                double col_b = entropy_bits(h[c], col_rows[c]) + mm;
                if (distinct > 180u || col_b > 7.65 * col_rows[c]) col_b = 8.0 * col_rows[c];
                bits += col_b;
            }
            return bits * (double(samples) / double(total_sampled)) + double(P) * 64.0;
        };
        const double scores[3] = {
            score(h_raw),
            score(h_del) + 0.08 * samples,
            score(h_xor) + 0.08 * samples,
        };
        // Reject harmonic multiples of an already-winning smaller period unless they
        // deliver a substantial real entropy drop.
        const double harmonic_margin = (best && (P % best.period == 0u)) ? 0.15 * samples : 0.0;
        for (unsigned tr = 0; tr < 3u; ++tr) {
            if (scores[tr] + harmonic_margin < best_bits) {
                best_bits = scores[tr];
                best = {P, tr};
            }
        }
    }
    if (!best || !(best_bits <= 6.8 * samples && best_bits + 0.50 * samples < merged_bits))
        return {};

    // Verify that structured column coding actually beats LZ+rANS on real 16 KiB tiles.
    // Periodic inputs (e.g. period 18, 32, 64, 100, 256, 1000) reduce column entropy
    // without benefiting over LZ matches.
    constexpr unsigned slice = max_tile;
    constexpr size_t cap = slice + record;
    std::unique_ptr<byte[]> col_buf(new (std::nothrow) byte[cap]);
    std::unique_ptr<byte[]> lz_buf(new (std::nothrow) byte[cap]);
    if (!col_buf || !lz_buf) return {};
    const unsigned offsets[3] = {
        (((size - slice) / 6u) / best.period) * best.period,
        (((size - slice) / 2u) / best.period) * best.period,
        (((size - slice) * 5u / 6u) / best.period) * best.period,
    };
    const unsigned count = size >= (512u << 10u) ? 3u : 1u;
    const auto measure_cfg = [&](ColumnConfig cfg, size_t &total) {
        total = 0;
        for (unsigned k = 0; k < count; ++k) {
            size_t w = 0;
            if (encode_column_records(input, offsets[k], offsets[k] + slice, col_buf.get(), cap, w, cfg) != FG_OK)
                return false;
            total += w;
        }
        return true;
    };
    size_t col_total = 0, lz_total = 0;
    if (!measure_cfg(best, col_total)) return {};
    if (best.transform != 0u) {
        size_t raw_total = 0;
        const ColumnConfig raw_cfg{best.period, 0u};
        if (measure_cfg(raw_cfg, raw_total) && raw_total <= col_total + col_total / 100u) {
            best = raw_cfg;
            col_total = raw_total;
        }
    }
    for (unsigned k = 0; k < count; ++k) {
        size_t lz_written = 0;
        if (encode_records(input + offsets[k], 0u, slice, 0u, lz_buf.get(), cap, lz_written, true) != FG_OK)
            return {};
        lz_total += lz_written;
    }
    return col_total + col_total / 32u < lz_total ? best : ColumnConfig{};
}

struct Chunk {
    unsigned start, size;
    size_t offset, capacity, written;
    fg_status status;
};

constexpr unsigned max_partitions = 16u;
constexpr unsigned min_partition = 128u << 10u;

fg_status encode_parallel(const byte *input, unsigned size, byte *output, unsigned partitions,
                          size_t &written, bool reset_history, ColumnConfig columns,
                          unsigned max_threads = 0) {
    const unsigned tiles = (size + max_tile - 1u) / max_tile;
    // Keep partition boundaries independent of available threads so the
    // same input emits identical bytes across machines.
    const unsigned avail = std::max(1u, fg::available_threads());
    const unsigned budget = max_threads ? std::min(max_threads, avail) : avail;
    const unsigned workers = std::min(partitions, budget);
    std::array<Chunk, max_partitions> chunks{};
    std::array<std::thread, max_partitions - 1u> threads;
    for (unsigned i = 0; i < partitions; ++i) {
        const unsigned first = tiles * i / partitions;
        const unsigned last = tiles * (i + 1u) / partitions;
        auto &chunk = chunks[i];
        chunk.start = first * max_tile;
        chunk.size = std::min(last * max_tile, size) - chunk.start;
        chunk.offset = chunk.start + first * record;
        chunk.capacity = chunk.size + (last - first) * record;
    }
    const auto encode = [&](unsigned worker) {
        std::unique_ptr<V10WorkerScratch> worker_scratch;
        struct WorkerScratchGuard {
            std::unique_ptr<V10WorkerScratch> &p;
            ~WorkerScratchGuard() { v10_scratch_cache().release(std::move(p)); }
        } ws_guard{worker_scratch};
        if (!columns) {
            worker_scratch = v10_scratch_cache().acquire();
            if (!worker_scratch) {
                chunks[worker].status = FG_NO_MEMORY;
                return;
            }
        }
        for (unsigned i = worker; i < partitions; i += workers) {
            auto &chunk = chunks[i];
            try {
                if (columns) {
                    chunk.status = encode_column_records(input, chunk.start, chunk.start + chunk.size,
                                                         output + chunk.offset, chunk.capacity,
                                                         chunk.written, columns);
                } else {
                    // Group four partitions (2 MiB) so later ones share prior history
                    // while keeping four independent parallel decode chains per 8 MiB batch.
                    const unsigned base = chunks[i & ~3u].start;
                    const unsigned begin = chunk.start - base;
                    chunk.status = encode_records(input + base, begin, begin + chunk.size, 0u,
                                                  output + chunk.offset, chunk.capacity, chunk.written,
                                                  reset_history || base != 0u, worker_scratch.get());
                }
            } catch (const std::bad_alloc &) {
                chunk.status = FG_NO_MEMORY;
            }
            if (chunk.status != FG_OK) return;
        }
    };
    unsigned started = 0;
    try {
        for (; started + 1 < workers; ++started)
            threads[started] = std::thread(encode, started);
    } catch (const std::bad_alloc &) {
        // A worker launch can fail after other workers have started.
    } catch (const std::system_error &) {
        // Keep already running workers and finish the rest on the calling thread.
    }
    for (unsigned i = started; i < workers; ++i) encode(i);
    for (unsigned i = 0; i < started; ++i) threads[i].join();

    size_t offset = 0;
    for (unsigned i = 0; i < partitions; ++i) {
        const auto &chunk = chunks[i];
        if (chunk.status != FG_OK) return chunk.status;
        std::memmove(output + offset, output + chunk.offset, chunk.written);
        offset += chunk.written;
    }
    written = offset;
    return FG_OK;
}
}

fg_status cpu_compress_v10(const byte *src, unsigned size, byte *dst, size_t capacity,
                           unsigned *written, bool reset_history, unsigned max_threads) {
    *written = 0;
    if (!size) return FG_OK;
    if (size > batch) return FG_INVALID_ARGUMENT;
    const unsigned period = verified_period(src, size);
    const unsigned partitions = std::min(max_partitions, size / min_partition);
    const ColumnConfig columns = period ? ColumnConfig{} : prefer_column_models(src, size);
    const size_t raw_records = size + ((size + max_tile - 1u) / max_tile) * record;
    size_t packed = 0;
    try {
        // Parallel partitions and grouping first write full baseline slices.
        // Stage them when the caller has room only for the compacted output.
        std::unique_ptr<byte[]> staging;
        if (!period && raw_records > capacity) staging.reset(new byte[raw_records]);
        auto *output = staging ? staging.get() : dst;
        const size_t available = staging ? raw_records : capacity;
        const auto status = !period && partitions > 1u
            ? encode_parallel(src, size, output, partitions, packed, reset_history, columns, max_threads)
            : encode_records(src, 0, size, period, output, available, packed, reset_history);
        if (status != FG_OK) return status;
        if (packed > capacity) return FG_NO_SPACE;
        if (staging) std::memcpy(dst, output, packed);
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
    *written = unsigned(packed);
    return FG_OK;
}

bool cpu_try_structured_compress(const byte *src, unsigned size, byte *dst, size_t capacity,
                                 unsigned *written, fg_status &status_out,
                                 unsigned max_threads) {
    *written = 0;
    status_out = FG_OK;
    if (!size || size > batch) return false;
    const unsigned period = verified_period(src, size);
    const ColumnConfig columns = period ? ColumnConfig{} : prefer_column_models(src, size);
    if (!period && !columns) return false;
    const unsigned partitions = std::min(max_partitions, size / min_partition);
    const size_t raw_records = size + ((size + max_tile - 1u) / max_tile) * record;
    size_t packed = 0;
    try {
        std::unique_ptr<byte[]> staging;
        if (!period && raw_records > capacity) staging.reset(new byte[raw_records]);
        auto *output = staging ? staging.get() : dst;
        const size_t available = staging ? raw_records : capacity;
        status_out = !period && partitions > 1u
            ? encode_parallel(src, size, output, partitions, packed, true, columns, max_threads)
            : encode_records(src, 0, size, period, output, available, packed, true);
        if (status_out != FG_OK) return true;
        if (packed > capacity) { status_out = FG_NO_SPACE; return true; }
        if (staging) std::memcpy(dst, output, packed);
    } catch (const std::bad_alloc &) {
        status_out = FG_NO_MEMORY;
        return true;
    }
    *written = unsigned(packed);
    return true;
}

void trim_v10_scratch_cache() noexcept {
    v10_scratch_cache().trim();
    col_work_cache().trim();
}
}
