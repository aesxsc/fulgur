#include "fbw_lz.h"
#include "adaptive.h"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cstring>
#include <new>


namespace fg::fbw::lz {
namespace {
constexpr unsigned max_tile = 1u << 18;
constexpr unsigned group_size = 64u << 20;
constexpr byte nested_magic[] = {'F', 'U', 'L', 'G', 49, 0, 0, 0};
}


struct PreparedMatches {
    unsigned local, remote;
};

struct LzEncoder {
    int device = 0;
    cudaStream_t stream = nullptr;
    byte *misc_arena = nullptr;
    byte *input = nullptr;
    byte *flags = nullptr;
    unsigned *lengths = nullptr, *offsets = nullptr, *tokens = nullptr;
    byte *arena[2]{};
    void *scan = nullptr, *sort = nullptr;
    size_t scan_size = 0, sort_size = 0;
    unsigned tiles = 0;

    void release_buffers() {
        cudaFree(misc_arena); misc_arena = nullptr;
        input = nullptr;
        flags = nullptr;
        lengths = nullptr;
        offsets = nullptr;
        tokens = nullptr;
        scan = nullptr;
        for (auto &data : arena) { cudaFree(data); data = nullptr; }
        cudaFree(sort); sort = nullptr;
        scan_size = sort_size = 0;
        tiles = 0;
    }
};

namespace {
constexpr unsigned group_tiles = group_size / max_tile;
constexpr unsigned parse_segment = 512, parse_warps = 4;
constexpr unsigned parse_blocks_per_tile = max_tile / (parse_segment * parse_warps);
__device__ unsigned load4(const byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

__device__ void put32(byte *p, unsigned x) {
    p[0] = byte(x); p[1] = byte(x >> 8); p[2] = byte(x >> 16); p[3] = byte(x >> 24);
}

__device__ unsigned varsize(unsigned val) {
    return val < 128 ? 1 : val < 16384 ? 2 : val < (1u << 21) ? 3 : 4;
}

__device__ void putvar(byte *&p, unsigned val) {
    while (val >= 128) {
        *p++ = byte(val | 128);
        val >>= 7;
    }
    *p++ = byte(val);
}

__device__ unsigned match(const byte *src, unsigned at, unsigned prev, unsigned size) {
    unsigned len = 0;
    while (len + 4 <= size - at) {
        const unsigned diff = load4(src + at + len) ^ load4(src + prev + len);
        if (diff) return len + (__ffs(diff) - 1) / 8;
        len += 4;
    }
    while (len < size - at && src[at + len] == src[prev + len]) ++len;
    return len;
}

using Prefix = unsigned long long;
constexpr unsigned key_bits = sizeof(Prefix) * 8;

// Store the position in the unsorted low bits. SortKeys is stable,
// so equal prefixes still occur in ascending source order.
constexpr unsigned position_bits = 26;
static_assert(group_size == 1u << position_bits);
__global__ void build_keys(const byte *input, unsigned size, Prefix *keys) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= size) return;
    const unsigned word = pos + 4 <= size ? load4(input + pos) : 0;
    const unsigned b4 = pos + 4 < size ? unsigned(input[pos + 4]) : 0u;
    const unsigned b5 = pos + 5 < size ? unsigned(input[pos + 5]) : 0u;
    const unsigned next = ((b4 * 179u) ^ (b5 * 37u)) >> 2 & 63u;
    keys[pos] = (Prefix(word) << 32) | (Prefix(next) << position_bits) | pos;
}

struct Match {
    unsigned length = 0, distance = 0, code = 0;
    __device__ int savings() const {
        if (length < 4) return 0;
        return int(length) - int(1 + varsize(length - 4) + varsize(code));
    }
};

constexpr unsigned quick_limit = 16;
constexpr unsigned distance_bits = 26;
constexpr unsigned priced_match_limit = 128;
static_assert(1u << (32 - distance_bits) > 32);
static_assert(group_size == (1u << distance_bits));

__device__ Match extend_key(const byte *input, unsigned current, unsigned previous, unsigned end) {
    const unsigned distance = current - previous;
    return {4 + match(input, current + 4, previous + 4, end), distance, distance};
}

__device__ Match verify_candidate(const byte *input, unsigned current, unsigned candidate,
                                  unsigned end, unsigned word) {
    if (!candidate || load4(input + candidate - 1) != word) return {};
    return extend_key(input, current, candidate - 1, end);
}

__device__ unsigned pack_match(Match m) {
    return (m.length << distance_bits) | m.distance;
}

// Rank candidate offsets by the same distance and length buckets as
// parse_stripes. Keep the nearest match independently for short runs.
__device__ int ranked_saving(Match m) {
    if (!m.length) return 0;
    return int(8 * m.length) - (5 + 31 - __clz(m.length - 3) + 31 - __clz(m.distance));
}

__global__ void sorted_matches(const byte *input, unsigned size, const Prefix *keys,
                               PreparedMatches *prepared) {
    const unsigned rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank >= size) return;
    const unsigned pos = unsigned(keys[rank]) & (group_size - 1);
    const unsigned end = min(size, (pos / max_tile + 1) * max_tile);
    if (pos + 4 > end) return;
    const Prefix key = keys[rank];
    const unsigned prefix = unsigned(key >> 32);
    const unsigned limit = min(end, pos + 63);
    constexpr unsigned gaps[] = {
        1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512
    };
    Match nearest, alternate;
    for (int step = -1; step <= 1; step += 2) {
        for (unsigned gap : gaps) {
            const unsigned peer = rank + step * int(gap);
            if (peer >= size) break;
            const Prefix peer_key = keys[peer];
            if (unsigned(peer_key >> 32) != prefix) break;
            const unsigned prev = unsigned(peer_key) & (group_size - 1);
            if (prev >= pos) continue;
            auto candidate = extend_key(input, pos, prev, limit);
            if (!nearest.distance || candidate.distance < nearest.distance) {
                const auto former = nearest;
                nearest = candidate;
                candidate = former;
            }
            if (ranked_saving(candidate) > ranked_saving(alternate)) alternate = candidate;
            if (nearest.distance == 1 && nearest.length == limit - pos) break;
        }
        if (nearest.distance == 1 && nearest.length == limit - pos) break;
    }
    prepared[pos] = {pack_match(nearest), pack_match(alternate)};
}

// A nearby suffix can expose an occurrence outside the sampled rank gaps.
// Four preceding bytes suffice to certify the shifted match. Read an
// immutable source table and write to the expired radix columns.
__global__ void relay_matches(const byte *input, unsigned size,
                              const PreparedMatches *source, PreparedMatches *result) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned end = min(size, (pos / max_tile + 1) * max_tile);
    if (pos + 4 > end) return;
    auto row = source[pos];
    const unsigned word = load4(input + pos);
    constexpr unsigned mask = group_size - 1;
    Match best{row.remote >> distance_bits, row.remote & mask, row.remote & mask};
    const unsigned shifts[4] = {1u, 2u, 4u, 8u};
    #pragma unroll
    for (unsigned si = 0u; si < 4u; ++si) {
        const unsigned sh = shifts[si];
        if (pos + sh + 4u > end) continue;
        const auto suffix = source[pos + sh];
        const unsigned peers[] = {suffix.local, suffix.remote};
        for (unsigned key : peers) {
            const unsigned dist = key & mask;
            if (!dist || dist > pos || dist == (row.local & mask) ||
                dist == (row.remote & mask)) continue;
            Match shifted{min(63u, sh + (key >> distance_bits)), dist, dist};
            if (ranked_saving(shifted) > ranked_saving(best) &&
                load4(input + pos - dist) == word &&
                (sh <= 4u || load4(input + pos + 4u - dist) == load4(input + pos + 4u)))
                best = shifted;
        }
    }
    if (best.distance != (row.remote & mask)) {
        if (!row.local) row.local = pack_match(best);
        else row.remote = pack_match(best);
    }
    result[pos] = row;
}

__device__ Match extend_prepared(const byte *input, unsigned current, unsigned end,
                                 unsigned candidate, const recent_distances &recent) {
    const unsigned distance = candidate & (group_size - 1);
    Match result{candidate >> distance_bits, distance, recent.code(distance)};
    if (result.length >= quick_limit && end - current > result.length) {
        const unsigned continuation = current + result.length;
        result.length += match(input, continuation, continuation - distance, end);
    }
    return result;
}

__device__ Match find_prepared(const byte *input, unsigned start, unsigned raw, unsigned at,
                               PreparedMatches prepared, const recent_distances &recent) {
    const unsigned current = start + at, end = start + raw;
    auto best = extend_prepared(input, current, end, prepared.local, recent);
    if (recent.first && best.distance != recent.first) {
        auto repeat = verify_candidate(input, current, current - recent.first + 1,
                                       end, load4(input + current));
        repeat.code = 0;
        if (repeat.savings() >= best.savings()) best = repeat;
    }
    if (prepared.remote && best.length < raw - at) {
        const auto remote = extend_prepared(input, current, end, prepared.remote, recent);
        if (remote.savings() > best.savings()) best = remote;
    }
    return best;
}

template<bool Linked>
__device__ void emit(const byte *input, unsigned start, unsigned raw, byte *scratch,
                     unsigned &record_bytes, const uint16_t *candidates,
                     const PreparedMatches *prepared) {
    const byte *src = input + start;
    byte *dst = scratch + start, *out = dst;
    unsigned anchor = 0, at = 0;
    [[maybe_unused]] recent_distances recent;
    record_bytes = raw + record;
    while (at + 4 <= raw) {
        Match best;
        if constexpr (Linked) {
            best = find_prepared(input, start, raw, at, prepared[start + at], recent);
            if (best.savings() > 0 && best.length <= 32 && at + 5 <= raw) {
                const auto next = find_prepared(input, start, raw, at + 1, prepared[start + at + 1],
                                                recent);
                const unsigned literals = at - anchor;
                const unsigned literal_cost = 1 + varsize(literals + 1) - varsize(literals);
                if (next.savings() > best.savings() + int(literal_cost)) {
                    ++at;
                    best = next;
                }
            }
        } else {
            const unsigned nearest = candidates[at];
            if (nearest) {
                const unsigned distance = at - nearest + 1;
                best = {match(src, at, nearest - 1, raw), distance, distance};
            }
        }
        if (best.savings() <= 0) {
            ++at;
            continue;
        }
        const unsigned len = best.length, distance = best.code;
        const unsigned literals = at - anchor;
        const unsigned cost = varsize(literals) + literals + varsize(len - 4) + varsize(distance);
        if (unsigned(out - dst) + cost >= raw) return;
        putvar(out, literals);
        while (anchor < at) *out++ = src[anchor++];
        putvar(out, len - 4);
        putvar(out, distance);
        if constexpr (Linked) recent.use(best.distance);
        at += len;
        anchor = at;
    }
    if (anchor != raw) {
        const unsigned literals = raw - anchor;
        if (unsigned(out - dst) + varsize(literals) + literals >= raw) return;
        putvar(out, literals);
        while (anchor < raw) *out++ = src[anchor++];
    }
    record_bytes = unsigned(out - dst) + record;
}

__device__ unsigned read_control(const byte *&in) {
    unsigned value = 0, shift = 0, symbol;
    do {
        symbol = *in++;
        value |= (symbol & 127u) << shift;
        shift += 7;
    } while (symbol & 128u);
    return value;
}

constexpr unsigned price_unit = 16;

__device__ Match stripe_candidate(const byte *input, unsigned pos, unsigned end, unsigned packed) {
    const unsigned distance = packed & (group_size - 1);
    unsigned length = min(packed >> distance_bits, end - pos);
    if (length >= quick_limit && end - pos > length) {
        const unsigned continuation = pos + length;
        length += match(input, continuation, continuation - distance, min(end, pos + priced_match_limit));
    }
    return {length, distance, distance + 2};
}

__global__ void prepare_prices(const byte *input, unsigned size, byte *scratch, unsigned *records,
                               byte *flags, const PreparedMatches *prepared, unsigned *prices) {
    const unsigned tile = blockIdx.x, start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned lane = threadIdx.x;
    const byte *src = input + start;
    if (lane == 0) {
        records[tile] = raw + record;
        flags[tile] = 0;
    }
    if (raw < 4) return;
    __shared__ unsigned literal[256];
    __shared__ bool use_greedy;
    for (unsigned i = lane; i < 256; i += blockDim.x) literal[i] = 0;
    if (lane == 0) {
        use_greedy = false;
        for (unsigned at = 0; at < 2 && raw - at >= quick_limit; ++at) {
            const auto candidate = extend_prepared(input, start + at, start + raw,
                                                   prepared[start + at].local, {});
            if (candidate.length == raw - at) use_greedy = true;
        }
    }
    __syncthreads();
    if (use_greedy) {
        if (lane == 0) emit<true>(input, start, raw, scratch, records[tile], nullptr, prepared);
        return;
    }
    bool has_match = false;
    for (unsigned at = lane; at < (raw + 31) / 32 * 32; at += 32) {
        const unsigned valid = __ballot_sync(0xffffffff, at < raw);
        if (at < raw) {
            const unsigned symbol = src[at];
            const unsigned peers = __match_any_sync(valid, symbol);
            if (lane == unsigned(__ffs(peers) - 1)) atomicAdd(&literal[symbol], __popc(peers));
            if (at + 4 <= raw) has_match |= prepared[start + at].local != 0;
        }
    }
    if (!__syncthreads_or(has_match)) return;
    const float literal_total = float(raw + 256);
    for (unsigned i = lane; i < 256; i += blockDim.x)
        prices[tile * 256 + i] = __float2uint_rn(price_unit * __log2f(literal_total / float(literal[i] + 1)));
    if (lane == 0) records[tile] = 0;
}

__device__ unsigned literal_prefix(unsigned lane, unsigned literal) {
    unsigned prefix = literal;
    for (unsigned distance = 1; distance < 32; distance *= 2) {
        const unsigned left = __shfl_up_sync(0xffffffff, prefix, distance);
        if (lane >= distance) prefix += left;
    }
    return prefix - literal;
}

__device__ void literal_closure(unsigned lane, unsigned prefix, unsigned &cost, unsigned &choice) {
    unsigned best = cost + prefix;
    for (unsigned distance = 1; distance < 32; distance *= 2) {
        const unsigned right = __shfl_down_sync(0xffffffff, best, distance);
        if (lane + distance < 32 && right <= best) {
            best = right;
            choice = 0;
        }
    }
    cost = best - prefix;
}

__global__ void parse_stripes(const byte *input, unsigned size, const unsigned *records,
                              const PreparedMatches *prepared, const unsigned *prices,
                              byte *choices) {
    constexpr unsigned segment_size = parse_segment, warps = parse_warps;
    constexpr unsigned blocks_per_tile = parse_blocks_per_tile;
    constexpr unsigned infinity = 1u << 28;
    const unsigned tile = blockIdx.x / blocks_per_tile;
    if (records[tile] != 0) return;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned segment = (blockIdx.x % blocks_per_tile) * warps + warp;
    const unsigned start = tile * max_tile + segment * segment_size;
    const unsigned tile_end = min(size, (tile + 1) * max_tile);
    if (start >= tile_end) return;
    const unsigned n = min(segment_size, tile_end - start);
    __shared__ unsigned shared[warps][segment_size + 1];
    auto *costs = shared[warp];
    if (!lane) costs[n] = 0;
    __syncwarp();
    for (unsigned stripe = (n + 31) / 32; stripe > 0;) {
        const unsigned base = --stripe * 32;
        const unsigned at = base + lane, pos = start + at;
        const unsigned stop = min(n, base + 32);
        unsigned lengths[4]{}, distances[4]{}, edge_prices[4]{};
        const unsigned literal = at < n ? prices[tile * 256 + input[pos]] : 0;
        const unsigned prefix = literal_prefix(lane, literal);
        unsigned cost = at + 1 == stop ? literal + costs[stop] : infinity, choice = 0;
        if (at + 4 <= n) {
            const auto pair = prepared[pos];
            const unsigned packed[] = {pair.local, pair.remote};
            for (unsigned i = 0; i < 2; ++i) {
                const auto m = stripe_candidate(input, pos, start + n, packed[i]);
                lengths[2 * i] = m.length >= 4 ? m.length : 0;
                lengths[2 * i + 1] = m.length > quick_limit ? quick_limit : 0;
                distances[2 * i] = distances[2 * i + 1] = m.distance;
            }
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned len = lengths[i], dest = at + len;
                if (!len) continue;
                const unsigned price = price_unit * (5 + 31 - __clz(len - 3) + 31 - __clz(distances[i]));
                edge_prices[i] = price;
                if (dest >= stop && price + costs[dest] < cost) {
                    cost = price + costs[dest];
                    choice = i + 1;
                }
            }
        }
        literal_closure(lane, prefix, cost, choice);
        for (unsigned round = 0; round < 8; ++round) {
            unsigned next = cost, selected = choice;
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned len = lengths[i], dest = at + len;
                const unsigned tail = __shfl_sync(0xffffffff, cost, (lane + len) % 32);
                if (len && dest < stop && edge_prices[i] + tail < next) {
                    next = edge_prices[i] + tail;
                    selected = i + 1;
                }
            }
            if (!__any_sync(0xffffffff, next < cost)) break;
            cost = next;
            choice = selected;
            literal_closure(lane, prefix, cost, choice);
        }
        if (at < n) {
            costs[at] = cost;
            choices[pos] = byte(choice);
        }
        __syncwarp();
    }
}

__device__ int savings_with_repeat(const byte *input, unsigned pos, unsigned end, Match candidate) {
    const int savings = candidate.savings();
    if (candidate.length < 4 || candidate.length + 5 > end - pos) return savings;
    const unsigned next = pos + candidate.length + 1, previous = next - candidate.distance;
    if (load4(input + next) != load4(input + previous)) return savings;
    // A one-byte literal can bridge two matches at the same distance. The
    // second match uses repeat code zero after selecting the first one.
    const unsigned length = 4 + match(input, next + 4, previous + 4, min(end, next + 64));
    const Match repeat{length, candidate.distance, 0};
    return savings + max(0, repeat.savings() - 1);
}
// Extend a chosen match into pending literals when the same distance holds.
__device__ unsigned backward_extension(const byte *input, unsigned pos, unsigned distance,
                                       unsigned limit) {
    if (!distance || distance >= pos) return 0;
    const unsigned reach = min(limit, pos - distance);
    unsigned length = 0;
    while (length < reach &&
           input[pos - length - 1] == input[pos - length - distance - 1])
        ++length;
    return length;
}

__global__ void emit_priced(const byte *input, unsigned size, byte *scratch, unsigned *records,
                            byte *flags, const byte *choices, const PreparedMatches *prepared) {
    if (threadIdx.x != 0) return;
    const unsigned tile = blockIdx.x;
    const unsigned start = tile * max_tile;
    if (start >= size || records[tile] != 0) return;
    const unsigned raw = min(max_tile, size - start);
    constexpr unsigned step = parse_segment;
    const byte *src = input + start;
    byte *dst = scratch + start;
    const byte *decision = choices + start;
    byte *out = dst;
    unsigned anchor = 0, at = 0;
    recent_distances recent;
    __shared__ unsigned rep0_total[adaptive_rep0_exact_contexts];
    __shared__ unsigned rep0_hits[adaptive_rep0_exact_contexts];
    __shared__ unsigned rep0_lsb[adaptive_rep0_exact_contexts];
    for (unsigned c = 0; c < adaptive_rep0_exact_contexts; ++c)
        rep0_total[c] = rep0_hits[c] = rep0_lsb[c] = 0;
    bool prev_rep0_match = false;
    records[tile] = raw + record;
    while (at + 4 <= raw) {
        const unsigned choice = decision[at];
        unsigned distance = 0, length = 0;
        if (choice) {
            const auto &entry = prepared[start + at];
            const unsigned selector = choice - 1, index = selector / 2;
            const unsigned candidate = index == 0 ? entry.local : entry.remote;
            const unsigned segment_end = min(raw, (at / step + 1) * step);
            distance = candidate & (group_size - 1);
            length = selector & 1 ? quick_limit :
                stripe_candidate(input, start + at, start + segment_end, candidate).length;
        }
        if (length && (at + length) % step == 0 && at + length < raw) {
            const unsigned continuation = at + length;
            length += match(input, start + continuation, start + continuation - distance, start + raw);
        }
        const unsigned pos = start + at, end = start + raw;
        unsigned backward = 0;
        int best = 0;
        if (length) {
            backward = backward_extension(input, pos, distance, at - anchor);
            best = max(0, savings_with_repeat(input, pos - backward, end,
                                              {length + backward, distance,
                                               recent.code(distance)}));
        }
        unsigned rep0_diff = 1;
        if (recent.first) {
            const unsigned word = load4(input + pos);
            const unsigned repeats[] = {recent.first, recent.second, recent.third};
            for (unsigned code = 0; code < 3 && repeats[code]; ++code) {
                const unsigned prior = repeats[code];
                if (prior > pos) continue;
                const unsigned prior_word = load4(input + pos - prior);
                if (code == 0) rep0_diff = word ^ prior_word;
                if (prior == distance || prior_word != word) continue;
                const unsigned repeated = 4 + match(input, pos + 4, pos - prior + 4, end);
                const unsigned extend = backward_extension(input, pos, prior, at - anchor);
                const int estimate = savings_with_repeat(input, pos - extend, end,
                                                         {repeated + extend, prior, code});
                if (estimate > best) {
                    length = repeated;
                    distance = prior;
                    backward = extend;
                    best = estimate;
                }
            }
        }
        if (!length) {
            if (recent.first && recent.first <= pos) {
                const unsigned li = at - anchor;
                const bool match0 = (rep0_diff & 0xffu) == 0;
                const bool match1 = (rep0_diff & 0xffffu) == 0;
                if (li > 0) {
                    const unsigned ctx = adaptive_rep0_exact_context(li, pos);
                    if (match0 && !match1 && !prev_rep0_match) {
                        ++rep0_total[ctx];
                        ++rep0_hits[ctx];
                    } else if (!match0) {
                        ++rep0_total[ctx];
                        if ((rep0_diff & 0xffu) == 1u) ++rep0_lsb[ctx];
                    }
                }
                prev_rep0_match = match0;
            } else {
                prev_rep0_match = false;
            }
            ++at;
            continue;
        }
        if (backward) {
            at -= backward;
            length += backward;
        }
        const unsigned code = recent.code(distance);
        const unsigned literals = at - anchor;
        if (unsigned(out - dst) + varsize(literals) + literals + varsize(length - 4) + varsize(code) >= raw)
            return;
        putvar(out, literals);
        while (anchor < at) *out++ = src[anchor++];
        putvar(out, length - 4);
        putvar(out, code);
        recent.use(distance);
        prev_rep0_match = false;
        at += length;
        anchor = at;
    }
    if (anchor != raw) {
        const unsigned literals = raw - anchor;
        if (unsigned(out - dst) + varsize(literals) + literals >= raw) return;
        putvar(out, literals);
        while (anchor < raw) *out++ = src[anchor++];
    }
    float gain = 0.0f;
    for (unsigned c = 0; c < adaptive_rep0_exact_contexts; ++c) {
        const unsigned n = rep0_total[c];
        if (!n) continue;
        const unsigned h = rep0_hits[c];
        float entropy_bits;
        if (h == 0 || h == n) {
            entropy_bits = float(n) * 0.015f;
        } else {
            const float fn = float(n), fh = float(h), fm = float(n - h);
            entropy_bits = fh * (__log2f(fn) - __log2f(fh)) + fm * (__log2f(fn) - __log2f(fm));
        }
        gain += 4.8f * float(h) + 0.8f * float(rep0_lsb[c]) - entropy_bits - 2.0f;
    }
    if (gain > 64.0f) flags[tile] = 64;
    records[tile] = unsigned(out - dst) + record;
}

template <typename T>
__device__ T warp_sum(T value) {
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffff, value, stride);
    return value;
}

__device__ void put16(byte *p, unsigned x) {
    p[0] = byte(x);
    p[1] = byte(x >> 8);
}

struct SideWriter {
    byte *out;
    unsigned bits = 0, pending = 0, count = 0;

    __device__ unsigned slot(unsigned value) {
        if (value < 16) return value;
        const unsigned msb = 31 - __clz(value);
        const unsigned tail = msb - 1;
        pending |= (value & ((1u << tail) - 1)) << bits;
        bits += tail;
        count += tail;
        while (bits >= 8) {
            *out++ = byte(pending);
            pending >>= 8;
            bits -= 8;
        }
        return 16 + 2 * (msb - 4) + ((value >> tail) & 1);
    }
    __device__ void finish() {
        if (bits) *out = byte(pending);
    }
};

__device__ unsigned model_at(unsigned at, unsigned size, unsigned literals) {
    return at < literals ? 0 : 1 + (size - 1 - at) % 3;
}

__device__ unsigned model_base(unsigned model) {
    return model ? 256 + (model - 1) * 64 : 0;
}

template<bool Slots>
constexpr unsigned ans_lane_capacity = 2 * ((Slots ? max_tile : fg::max_tile) / ans_lanes) + 4;

template<bool Slots>
__global__ void entropy_encode(const byte *input, unsigned size, const byte *scratch,
                               unsigned *records, byte *encoded, byte *flags, byte *partitioned,
                               byte *side_buffer, byte *stream_buffer) {
    constexpr unsigned threads = 128;
    constexpr unsigned tile = Slots ? max_tile : fg::max_tile;
    constexpr unsigned lane_capacity = ans_lane_capacity<Slots>;
    const unsigned t = threadIdx.x;
    const unsigned base = blockIdx.x * tile;
    const unsigned raw = min(tile, size - base);
    const unsigned payload = records[blockIdx.x] - record;
    if (t == 0) {
        if constexpr (Slots) flags[blockIdx.x] = byte(flags[blockIdx.x] & 64u);
        else flags[blockIdx.x] = 0;
    }
    if (payload > 65535) return; // The rANS intermediate count uses sixteen bits.
    const bool split = Slots && raw != payload;
    if (payload <= (split ? 8 + 56 : 2 + 256) + ans_lanes * 6) return;
    const byte *src = (raw == payload ? input : scratch) + base;
    constexpr unsigned entries = Slots ? 256 + 3 * 64 : 256;
    __shared__ unsigned hist[4][256], start[entries], freq[entries], reciprocal[entries];
    extern __shared__ byte workspace[];
    auto *streams = reinterpret_cast<byte (*)[lane_capacity]>(
        Slots ? stream_buffer + blockIdx.x * ans_lanes * lane_capacity : workspace);
    __shared__ unsigned lengths[ans_lanes], offsets[ans_lanes];
    __shared__ unsigned total, header, nliterals, symbol_count, control_offset, side_bits;
    if (split) {
        auto *flat = partitioned + base;
        if (t == 0) {
            auto *literal = flat;
            auto *control = flat + payload;
            const auto *cursor = src;
            const auto *endp = cursor + payload;
            SideWriter sides{side_buffer + base};
            while (cursor < endp) {
                unsigned count = read_control(cursor);
                *--control = byte(sides.slot(count));
                while (count--) *literal++ = *cursor++;
                if (cursor == endp) break;
                *--control = byte(sides.slot(read_control(cursor)));
                *--control = byte(sides.slot(read_control(cursor)));
            }
            sides.finish();
            nliterals = unsigned(literal - flat);
            control_offset = unsigned(control - literal);
            symbol_count = nliterals + unsigned(flat + payload - control);
            side_bits = sides.count;
        }
        src = flat;
    }
    for (unsigned i = t; i < 256; i += threads)
        for (unsigned w = 0; w < 4; ++w) hist[w][i] = 0;
    __syncthreads();
    const unsigned lane = t & 31;
    const unsigned count = split ? symbol_count : payload;
    const unsigned models = split ? 4 : 1;
    const unsigned extra = split ? (side_bits + 7) / 8 : 0;
    for (unsigned at = t; at < ((count + 127) & ~127u); at += threads) {
        const bool valid = at < count;
        const unsigned mask = __ballot_sync(0xffffffff, valid);
        if (valid) {
            const unsigned model = split ? model_at(at, count, nliterals) : 0;
            const unsigned symbol = src[at + (model ? control_offset : 0)];
            const unsigned peers = __match_any_sync(mask, symbol | (model << 8));
            if (lane == unsigned(__ffs(peers) - 1))
                atomicAdd(&hist[split ? model : t / 32][symbol],
                          unsigned(__popc(peers)));
        }
    }
    __syncthreads();
    if (t == 0) {
        for (unsigned model = 0; model < models; ++model) {
            const unsigned alphabet = model ? 64 : 256, offset = model_base(model);
            unsigned length = 0;
            unsigned different = 0, dominant = 0, peak = 0;
            for (unsigned i = 0; i < alphabet; ++i) {
                unsigned frequency = hist[model][i];
                if (!split) frequency += hist[1][i] + hist[2][i] + hist[3][i];
                hist[model][i] = frequency;
                length += frequency;
                different += frequency != 0;
                if (frequency > peak) { peak = frequency; dominant = i; }
            }
            unsigned sum = 0;
            for (unsigned i = 0; i < alphabet; ++i) {
                const unsigned frequency = hist[model][i];
                freq[offset + i] = frequency ? 1 + frequency * (ans_scale - different) / length : 0;
                sum += freq[offset + i];
            }
            if (length) freq[offset + dominant] += ans_scale - sum;
            sum = 0;
            for (unsigned i = 0; i < alphabet; ++i) {
                start[offset + i] = sum;
                sum += freq[offset + i];
            }
        }
    }
    __syncthreads();
    const unsigned used_entries = split ? entries : 256;
    for (unsigned i = t; i < used_entries; i += threads)
        reciprocal[i] = freq[i] > 1 ? unsigned((1ull << 32) / freq[i]) : 0;
    __syncthreads();
    if (t < ans_lanes) {
        byte *const endp = streams[t] + lane_capacity;
        byte *out = endp;
        unsigned state = ans_lower;
        const unsigned first = t * count / ans_lanes;
        for (unsigned j = (t + 1) * count / ans_lanes; j > first;) {
            --j;
            const unsigned model = split ? model_at(j, count, nliterals) : 0;
            const unsigned index = model_base(model) + src[j + (model ? control_offset : 0)];
            const unsigned f = freq[index];
            const unsigned limit = ((ans_lower >> ans_bits) << 8) * f;
            while (state >= limit) {
                *--out = byte(state);
                state >>= 8;
            }
            // The floor reciprocal underestimates the quotient by at most one.
            unsigned q = f == 1 ? state : __umulhi(state, reciprocal[index]);
            unsigned remainder = state - q * f;
            if (remainder >= f) { ++q; remainder -= f; }
            state = (q << ans_bits) + remainder + start[index];
        }
        out -= 4;
        put32(out, state);
        lengths[t] = unsigned(endp - out);
    }
    __syncthreads();
    byte *dst = encoded + base;
    if (t == 0) {
        header = (split ? 8 + 56 : 2) + ans_lanes * 2;
        for (unsigned i = 0; i < used_entries; ++i)
            if (!split || freq[i]) header += varsize(freq[i]);
        total = header;
        for (unsigned i = 0; i < ans_lanes; ++i) {
            offsets[i] = total;
            total += lengths[i];
        }
        total += extra;
        if (total < payload) {
            put16(dst, count);
            byte *fields = dst + 2;
            if (split) {
                put16(fields, nliterals);
                put32(fields + 2, side_bits);
                fields += 6;
            }
            for (unsigned model = 0; model < models; ++model) {
                const unsigned alphabet = model ? 64 : 256, offset = model_base(model);
                byte *bitmap = fields;
                if (split) {
                    for (unsigned i = 0; i < alphabet / 8; ++i) *fields++ = 0;
                }
                for (unsigned i = 0; i < alphabet; ++i) {
                    const unsigned frequency = freq[offset + i];
                    if (split && frequency) bitmap[i / 8] |= byte(1u << (i % 8));
                    if (!split || frequency) putvar(fields, frequency);
                }
            }
            for (unsigned i = 0; i < ans_lanes; ++i) put16(fields + 2 * i, lengths[i]);
            records[blockIdx.x] = total + record;
            if constexpr (Slots)
                flags[blockIdx.x] = byte((flags[blockIdx.x] & 64u) | (split ? 7u : 1u));
            else
                flags[blockIdx.x] = 1;
        }
    }
    __syncthreads();
    if (total < payload) {
        const unsigned stream = t / (threads / ans_lanes);
        const unsigned stream_bytes = lengths[stream];
        for (unsigned i = t % (threads / ans_lanes); i < stream_bytes; i += threads / ans_lanes)
            dst[offsets[stream] + i] = streams[stream][lane_capacity - stream_bytes + i];
        if constexpr (Slots) {
            for (unsigned i = t; i < extra; i += threads)
                dst[total - extra + i] = side_buffer[base + i];
        }
    }
}

constexpr unsigned adaptive_cost_unit = 64;
constexpr unsigned short_repeat_len_cap = 4u * adaptive_cost_unit;
constexpr int short_repeat_margin = int(adaptive_cost_unit / 2);
constexpr unsigned skip_match_margin = 2u * adaptive_cost_unit;

__device__ unsigned adaptive_bit_cost(unsigned probability, unsigned bit) {
    const unsigned p = probability & (adaptive_prob_scale - 1u);
    const unsigned q = bit ? (adaptive_prob_scale - p) : p;
    return __float2uint_rn(float(adaptive_cost_unit) * (float(adaptive_prob_bits) - __log2f(float(q))));
}

__device__ unsigned adaptive_value_cost(const AdaptiveModel &model, unsigned kind,
                                        unsigned ctx, unsigned value) {
    const unsigned slot = adaptive_slot(value);
    unsigned cost = 0, node = 0;
    for (unsigned depth = 0; depth < 6; ++depth) {
        const unsigned bit = (slot >> (5 - depth)) & 1;
        cost += adaptive_bit_cost(model.slot(kind, ctx, node), bit);
        node = 2 * node + 1 + bit;
    }
    if (slot < 16) return cost;
    const unsigned msb = 4 + (slot - 16) / 2;
    const unsigned tail = msb - 1;
    if (kind == 2u && tail >= 4u) {
        for (unsigned bit = tail; bit-- > 4u;)
            cost += adaptive_bit_cost(model.control(kind, msb, bit), (value >> bit) & 1u);
        unsigned anode = 0u;
        for (unsigned b = 0u; b < 4u; ++b) {
            const unsigned bit = (value >> b) & 1u;
            cost += adaptive_bit_cost(model.align_prob(anode), bit);
            anode = 2u * anode + 1u + bit;
        }
        return cost;
    }
    for (unsigned bit = tail; bit--;) {
        cost += adaptive_bit_cost(model.control(kind, msb, bit), (value >> bit) & 1);
    }
    return cost;
}

__device__ unsigned adaptive_match_code_cost(const AdaptiveModel &model, unsigned pos4,
                                             bool has_lits, unsigned code, unsigned ml_ctx) {
    const unsigned rctx = (pos4 << 1) | unsigned(has_lits);
    if (code < 3u) {
        unsigned c = adaptive_bit_cost(model.is_rep_prob(rctx), 1u) +
                     adaptive_bit_cost(model.rep_idx_prob(pos4, 0u), unsigned(code > 0u));
        if (code > 0u) c += adaptive_bit_cost(model.rep_idx_prob(pos4, 1u), unsigned(code == 2u));
        return c;
    }
    return adaptive_bit_cost(model.is_rep_prob(rctx), 0u) +
           adaptive_value_cost(model, 2u, ml_ctx, code - 3u);
}

__device__ unsigned adaptive_literal_cost(const AdaptiveModel &model, const byte *group,
                                          unsigned position, unsigned distance,
                                          bool allow_exact, unsigned literal_index) {
    const unsigned value = group[position];
    const unsigned plain_context = adaptive_literal_plain_context(group, position);
    const unsigned match_context = adaptive_literal_match_context(group, position);
    const bool predicted = distance && distance <= position;
    const unsigned prediction = predicted ? group[position - distance] : 0;
    unsigned cost = 0;
    if (allow_exact && predicted) {
        const unsigned exact_context = adaptive_rep0_exact_context(literal_index, position);
        const unsigned exact = value == prediction;
        cost += adaptive_bit_cost(model.rep0_exact(exact_context), exact);
        if (exact) return cost;
    }
    bool matching = predicted;
    unsigned node = 0;
    for (unsigned depth = 0; depth < 8; ++depth) {
        const unsigned bit = (value >> (7 - depth)) & 1;
        if (matching) {
            const unsigned expected = (prediction >> (7 - depth)) & 1;
            if (allow_exact && depth == 7) break;
            cost += adaptive_bit_cost(model.literal_match(match_context, expected, node), bit);
            matching = bit == expected;
        } else {
            cost += adaptive_bit_cost(model.literal_plain(plain_context, node), bit);
        }
        node = 2 * node + 1 + bit;
    }
    return cost;
}

struct ShortRepeat {
    unsigned distance = 0, length = 0;
    int savings = 0;
};

__device__ ShortRepeat best_short_repeat(const AdaptiveModel &model, const byte *group,
                                         unsigned history, unsigned anchor, unsigned at,
                                         unsigned lit_end, const recent_distances &recent,
                                         bool has_next, unsigned next_dist, bool rep0_literal) {
    const unsigned pos = history + at;
    const unsigned rem = lit_end - at;
    const unsigned repeats[3] = {recent.first, recent.second, recent.third};
    unsigned match_lens[3] = {0, 0, 0};
    unsigned max_len = 0;
    const byte b0 = group[pos], b1 = group[pos + 1];
    for (unsigned code = 0; code < 3; ++code) {
        const unsigned d = repeats[code];
        if (!d || d > pos) continue;
        if (group[pos - d] != b0 || group[pos - d + 1] != b1) continue;
        unsigned len = 2;
        while (len < rem && group[pos + len] == group[pos - d + len]) ++len;
        match_lens[code] = len;
        if (len > max_len) max_len = len;
    }
    if (!max_len) return {};

    const unsigned lit_before = at - anchor;
    const unsigned a4 = (history + anchor) & 3u;
    const unsigned p4 = pos & 3u;
    const unsigned n4 = (history + lit_end) & 3u;
    const unsigned single_run_cost = adaptive_value_cost(model, 0, a4, lit_end - anchor);
    const unsigned before_run_cost = adaptive_value_cost(model, 0, a4, lit_before);
    const unsigned old_next_cost = has_next
        ? adaptive_match_code_cost(model, n4, lit_end > anchor, recent.code(next_dist), 0u) : 0u;

    unsigned cand_lit_cost[3] = {0, 0, 0};
    unsigned running_lit_cost = 0;
    for (unsigned k = 0; k < max_len; ++k) {
        const unsigned li = lit_before + k;
        running_lit_cost += adaptive_literal_cost(model, group, pos + k, recent.first,
                                                  rep0_literal && li > 0, li);
        for (unsigned code = 0; code < 3; ++code) {
            if (match_lens[code] == k + 1) cand_lit_cost[code] = running_lit_cost;
        }
    }

    ShortRepeat best{0, 0, short_repeat_margin};
    for (unsigned code = 0; code < 3; ++code) {
        const unsigned len = match_lens[code];
        if (!len) continue;
        const unsigned d = repeats[code];
        const unsigned lit_after = rem - len;
        const unsigned after_run_cost =
            (has_next || lit_after > 0)
                ? adaptive_value_cost(model, 0, (pos + len) & 3u, lit_after) : 0;
        const unsigned code_cost = adaptive_match_code_cost(model, p4, lit_before != 0u, code, 0u);
        unsigned len_cost = adaptive_value_cost(model, 3, p4, len - 2);
        if (len <= 3 && len_cost > short_repeat_len_cap) len_cost = short_repeat_len_cap;
        int side_delta = 0;
        if (code > 0) {
            recent_distances after_recent = recent;
            after_recent.use(d);
            if (has_next) {
                side_delta += int(adaptive_match_code_cost(model, n4, lit_after != 0u,
                                                           after_recent.code(next_dist), 0u)) -
                              int(old_next_cost);
            }
            const unsigned probe = min(lit_after, 4u);
            for (unsigned j = 0; j < probe; ++j) {
                const unsigned p = pos + len + j;
                const unsigned old_li = lit_before + len + j;
                const unsigned old_c = adaptive_literal_cost(model, group, p, recent.first,
                                                             rep0_literal && old_li > 0, old_li);
                const unsigned new_c = adaptive_literal_cost(model, group, p, d,
                                                             rep0_literal && j > 0, j);
                side_delta += int(new_c) - int(old_c);
            }
        }
        const int no_match_cost = int(single_run_cost + cand_lit_cost[code]);
        const int with_match_cost = int(before_run_cost + after_run_cost + code_cost + len_cost) + side_delta;
        const int savings = no_match_cost - with_match_cost;
        if (savings > best.savings) best = {d, len, savings};
    }
    return best.length ? best : ShortRepeat{};
}

__device__ bool should_skip_new_match(const AdaptiveModel &model, const byte *group,
                                      unsigned history, unsigned anchor, unsigned lit_end,
                                      unsigned next_len, unsigned emit_code,
                                      unsigned after_lits, bool has_after,
                                      const recent_distances &recent, bool rep0_literal) {
    const unsigned lit_before = lit_end - anchor;
    const unsigned a4 = (history + anchor) & 3u;
    const unsigned pos = history + lit_end;
    const unsigned p4 = pos & 3u;
    const unsigned before_run_cost = adaptive_value_cost(model, 0, a4, lit_before);
    const unsigned after_run_cost = has_after ? adaptive_value_cost(model, 0, (pos + next_len) & 3u, after_lits) : 0;
    const unsigned ml_ctx = min(next_len - 3u, 3u);
    const unsigned keep_cost = before_run_cost +
                               adaptive_match_code_cost(model, p4, lit_before != 0u, emit_code, ml_ctx) +
                               adaptive_value_cost(model, 1, p4, next_len - 3u) +
                               after_run_cost;
    unsigned bytes_cost = 0;
    for (unsigned k = 0; k < next_len; ++k) {
        const unsigned li = lit_before + k;
        bytes_cost += adaptive_literal_cost(model, group, pos + k, recent.first,
                                            rep0_literal && li > 0, li);
    }
    unsigned best_skip_cost =
        adaptive_value_cost(model, 0, a4, lit_before + next_len + after_lits) + bytes_cost;

    const unsigned repeats[3] = {recent.first, recent.second, recent.third};
    const byte b0 = group[pos], b1 = group[pos + 1];
    for (unsigned code = 0; code < 3; ++code) {
        const unsigned d = repeats[code];
        if (!d || d > pos) continue;
        if (group[pos - d] != b0 || group[pos - d + 1] != b1) continue;
        unsigned rlen = 2;
        while (rlen < next_len && group[pos + rlen] == group[pos - d + rlen]) ++rlen;
        const unsigned tail_lits = (next_len - rlen) + after_lits;
        const unsigned rep_after_cost =
            (has_after || tail_lits > 0) ? adaptive_value_cost(model, 0, (pos + rlen) & 3u, tail_lits) : 0;
        unsigned rep_len_cost = adaptive_value_cost(model, 3, p4, rlen - 2);
        if (rlen <= 3 && rep_len_cost > short_repeat_len_cap) rep_len_cost = short_repeat_len_cap;
        unsigned tail_bytes_cost = 0;
        for (unsigned k = rlen; k < next_len; ++k) {
            const unsigned j = k - rlen;
            tail_bytes_cost += adaptive_literal_cost(model, group, pos + k, d,
                                                     rep0_literal && j > 0, j);
        }
        const unsigned candidate = before_run_cost +
                                   adaptive_match_code_cost(model, p4, lit_before != 0u, code, 0u) +
                                   rep_len_cost + rep_after_cost + tail_bytes_cost;
        if (candidate < best_skip_cost) best_skip_cost = candidate;
    }
    return best_skip_cost + skip_match_margin < keep_cost;
}

__device__ void emit_adaptive_token(AdaptiveRangeEncoder &encoder, AdaptiveModel &model,
                                    const byte *group, unsigned history, unsigned anchor,
                                    unsigned at, unsigned match_dist, unsigned match_len,
                                    recent_distances &recent, bool rep0_literal) {
    const unsigned literals = at - anchor;
    adaptive_encode_value(encoder, model, 0, (history + anchor) & 3u, literals);
    for (unsigned i = 0; i < literals && !encoder.overflow; ++i) {
        adaptive_encode_literal(encoder, model, group, history + anchor + i, recent.first,
                                rep0_literal && i > 0, i);
    }
    if (encoder.overflow || !match_len) return;
    const unsigned pos4 = (history + at) & 3u;
    const unsigned code = recent.code(match_dist);
    const bool is_rep = code < 3;
    adaptive_encode_bit(encoder, model.is_rep_prob((pos4 << 1) | unsigned(literals != 0u)),
                        unsigned(is_rep));
    if (is_rep) {
        adaptive_encode_bit(encoder, model.rep_idx_prob(pos4, 0u), unsigned(code > 0u));
        if (code > 0u)
            adaptive_encode_bit(encoder, model.rep_idx_prob(pos4, 1u), unsigned(code == 2u));
        adaptive_encode_value(encoder, model, 3, pos4, match_len - 2u);
    } else {
        const unsigned ml_val = match_len - 3u;
        adaptive_encode_value(encoder, model, 1, pos4, ml_val);
        adaptive_encode_value(encoder, model, 2, min(ml_val, 3u), code - 3u);
    }
    recent.use(match_dist);
}

__device__ __forceinline__ unsigned hash3_adaptive(const byte *p) {
    const unsigned v = unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16);
    return (v * 2654435761u) >> 18; // 16384 buckets x 4-way = 256 KiB
}

__device__ __forceinline__ unsigned hash4_adaptive(const byte *p) {
    const unsigned v = load4(p);
    return (v * 2654435761u) >> 18; // 16384 buckets x 4-way = 256 KiB
}

__device__ __forceinline__ void insert_h34(unsigned *h3, unsigned *h4, const byte *group,
                                           unsigned pos, unsigned limit) {
    if (pos + 3u <= limit) {
        unsigned *b3 = h3 + (hash3_adaptive(group + pos) << 1);
        b3[1] = b3[0]; b3[0] = pos + 1u;
    }
    if (pos + 4u <= limit) {
        unsigned *b4 = h4 + (hash4_adaptive(group + pos) << 1);
        b4[1] = b4[0]; b4[0] = pos + 1u;
    }
}

__device__ ShortRepeat best_short_h3(const AdaptiveModel &model, const byte *group,
                                     unsigned history, unsigned anchor, unsigned at,
                                     unsigned lit_end, const recent_distances &recent,
                                     bool has_next, unsigned next_dist, bool rep0_literal,
                                     const unsigned *h3, const unsigned *h4) {
    if (at + 3u > lit_end) return {};
    const unsigned pos = history + at;
    const unsigned rem = lit_end - at;
    const byte b0 = group[pos], b1 = group[pos + 1u], b2 = group[pos + 2u];
    unsigned cand_d[4]{}, cand_l[4]{}, nc = 0u, max_len = 0u;
    auto try_prev = [&](unsigned prev1) {
        if (!prev1) return;
        const unsigned prev = prev1 - 1u;
        if (prev >= pos) return;
        const unsigned d = pos - prev;
        if (d == recent.first || d == recent.second || d == recent.third) return;
        for (unsigned j = 0u; j < nc; ++j) if (cand_d[j] == d) return;
        if (group[prev] != b0 || group[prev + 1u] != b1 || group[prev + 2u] != b2) return;
        unsigned len = 3u;
        while (len < rem && group[prev + len] == group[pos + len]) ++len;
        cand_d[nc] = d;
        cand_l[nc] = len;
        ++nc;
        if (len > max_len) max_len = len;
    };
    const unsigned *b3 = h3 + (hash3_adaptive(group + pos) << 1);
    try_prev(b3[0]);
    try_prev(b3[1]);
    if (at + 4u <= lit_end) {
        const unsigned *b4 = h4 + (hash4_adaptive(group + pos) << 1);
        try_prev(b4[0]);
        try_prev(b4[1]);
    }
    if (!nc) return {};
    const unsigned lit_before = at - anchor;
    const unsigned a4 = (history + anchor) & 3u;
    const unsigned p4 = pos & 3u;
    const unsigned n4 = (history + lit_end) & 3u;
    const unsigned single_run_cost = adaptive_value_cost(model, 0, a4, lit_end - anchor);
    const unsigned before_run_cost = adaptive_value_cost(model, 0, a4, lit_before);
    const unsigned old_next_cost = has_next
        ? adaptive_match_code_cost(model, n4, lit_end > anchor, recent.code(next_dist), 0u) : 0u;

    unsigned cand_lit_cost[4]{};
    unsigned running_lit_cost = 0u;
    for (unsigned k = 0u; k < max_len; ++k) {
        const unsigned li = lit_before + k;
        running_lit_cost += adaptive_literal_cost(model, group, pos + k, recent.first,
                                                  rep0_literal && li > 0u, li);
        for (unsigned j = 0u; j < nc; ++j)
            if (cand_l[j] == k + 1u) cand_lit_cost[j] = running_lit_cost;
    }

    ShortRepeat best{0, 0, short_repeat_margin};
    for (unsigned j = 0u; j < nc; ++j) {
        const unsigned d = cand_d[j], len = cand_l[j];
        const unsigned lit_after = rem - len;
        const unsigned after_run_cost =
            (has_next || lit_after > 0u)
                ? adaptive_value_cost(model, 0, (pos + len) & 3u, lit_after) : 0u;
        const unsigned ml_val = len - 3u;
        const unsigned code_cost =
            adaptive_match_code_cost(model, p4, lit_before != 0u, d + 2u, min(ml_val, 3u));
        const unsigned len_cost = adaptive_value_cost(model, 1, p4, ml_val);
        int side_delta = 0;
        if (has_next) {
            recent_distances after_recent = recent;
            after_recent.use(d);
            side_delta += int(adaptive_match_code_cost(model, n4, lit_after != 0u,
                                                       after_recent.code(next_dist), 0u)) -
                          int(old_next_cost);
        }
        const int savings = int(single_run_cost + cand_lit_cost[j]) -
                            (int(before_run_cost + after_run_cost + code_cost + len_cost) + side_delta);
        if (savings > best.savings) best = {d, len, savings};
    }
    return best.length ? best : ShortRepeat{};
}

// Prioritize expensive range-coding trials using the entropy candidate
// length as a proxy for work. Equal lengths retain input order.
__global__ void adaptive_order(const unsigned *records, unsigned *order, unsigned count) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    unsigned rank = 0;
    for (unsigned i = 0; i < count; ++i)
        rank += records[i] > records[t] || (records[i] == records[t] && i < t);
    order[rank] = t;
}

// Screen only raw tiles for which no other coding method has
// saved a byte. Within short windows, count pairs with identical
// literal context and symbol. Alternating distributions can look
// uniform over a full tile. The price plane is dead at this point.
__device__ bool noisy_literals(const byte *input, unsigned start, unsigned *bins) {
    constexpr unsigned cells = adaptive_literal_plain_contexts * 256;
    constexpr unsigned window = 2048;
    static_assert(2 * cells * sizeof(unsigned) <= max_tile && max_tile % window == 0);
    // For each position only one of eight alignment classes is
    // possible. Other positions in that class have 8 * 256 keys.
    constexpr unsigned expected = (max_tile / 2) * (window - 8) / cells;
    // Check the whole tile too. Avoiding repeats locally does not
    // preclude a predictable bit in every byte over longer spans.
    constexpr unsigned global_expected = (max_tile / 2 / cells) * (max_tile - 8);
    static_assert(max_tile % (2 * cells) == 0);
    unsigned *all = bins + cells;
    for (unsigned i = threadIdx.x; i < cells; i += blockDim.x) all[i] = 0;
    __shared__ unsigned collisions, total;
    if (!threadIdx.x) collisions = total = 0;
    unsigned sum = 0, cumulative = 0;
    for (unsigned base = 0; base < max_tile; base += window) {
        for (unsigned i = threadIdx.x; i < cells; i += blockDim.x) bins[i] = 0;
        __syncthreads();
        for (unsigned i = threadIdx.x; i < window; i += blockDim.x) {
            const unsigned at = start + base + i;
            const unsigned context = adaptive_literal_plain_context(input, at);
            const unsigned key = context * 256 + input[at];
            sum += atomicAdd(bins + key, 1);
            cumulative += atomicAdd(all + key, 1);
        }
        __syncthreads();
    }
    atomicAdd(&collisions, sum);
    atomicAdd(&total, cumulative);
    __syncthreads();
    return collisions > expected - expected / 16 && collisions < expected + expected / 16 &&
           total > global_expected - global_expected / 64 &&
           total < global_expected + global_expected / 64;
}

__global__ void adaptive_encode(const byte *input, unsigned size, const byte *scratch,
                                const unsigned *tokens, unsigned *records, byte *encoded,
                                byte *flags, const unsigned *order, unsigned *bins) {
    constexpr unsigned stride = max_tile;
    const unsigned tile = order[blockIdx.x], start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned payload = tokens[tile] - record;
    const unsigned best = records[tile] - record;
    if (best <= 5) return;
    if (raw == max_tile && payload == raw && best == raw &&
        noisy_literals(input, start, bins + start / sizeof(unsigned))) return;
    __shared__ AdaptiveModel model;
    for (unsigned i = threadIdx.x; i < AdaptiveModel::count; i += blockDim.x)
        model.probability[i] = AdaptiveModel::initial_probability(i);
    unsigned *const h3 = bins + start / sizeof(unsigned);
    unsigned *const h4 = h3 + 32768u;
    for (unsigned i = threadIdx.x; i < 65536u; i += blockDim.x) h3[i] = 0u;
    __syncthreads();
    if (threadIdx.x != 0) return;

    byte *const output = encoded + tile * stride;
    AdaptiveRangeEncoder encoder{output, output + (best - 1)};
    const unsigned history = start % group_size;
    const byte *group = input + start - history;
    const bool verbatim = payload == raw;
    if (verbatim) {
        adaptive_encode_value(encoder, model, 0, history & 3u, raw);
        for (unsigned out = 0; out < raw && !encoder.overflow; ++out)
            adaptive_encode_literal(encoder, model, group, history + out, 0);
        if (encoder.overflow) return;
        encoder.finish();
        const unsigned bytes = unsigned(encoder.next - output);
        if (!encoder.overflow && bytes + record < records[tile]) {
            records[tile] = bytes + record;
            flags[tile] = 8;
        }
        return;
    }

    // Seed local 3/4-byte hash tables with up to 32 KiB of preceding history.
    if (history >= 4u) {
        const unsigned seed_from = history > 32768u ? history - 32768u : 0u;
        for (unsigned p = seed_from; p + 3u <= history; p += 2u)
            insert_h34(h3, h4, group, p, history);
    }

    const bool use_rep0_literal = (flags[tile] & 64u) != 0;
    const byte *cursor = scratch + start, *const endp = cursor + payload;
    recent_distances scratch_recent, emit_recent;
    unsigned anchor = 0, at = 0, lit_end = 0;
    const unsigned tile_lim = history + raw;
    while (!encoder.overflow) {
        bool has_next = false;
        unsigned next_len = 0, next_dist = 0;
        if (cursor < endp) {
            const unsigned scratch_lits = read_control(cursor);
            cursor += scratch_lits;
            lit_end += scratch_lits;
            if (lit_end < raw) {
                has_next = true;
                next_len = read_control(cursor) + 4;
                const unsigned next_code = read_control(cursor);
                next_dist = scratch_recent.resolve(next_code);
                scratch_recent.use(next_dist);
            }
        }

        while (at + 2 <= lit_end && !encoder.overflow) {
            ShortRepeat found{};
            if (emit_recent.first) {
                found = best_short_repeat(model, group, history, anchor, at, lit_end,
                                          emit_recent, has_next, next_dist, use_rep0_literal);
            }
            const ShortRepeat h3m = best_short_h3(model, group, history, anchor, at, lit_end,
                                                  emit_recent, has_next, next_dist,
                                                  use_rep0_literal, h3, h4);
            if (h3m.length && h3m.savings > found.savings) found = h3m;
            if (found.length) {
                if (found.length <= 5 && at + 3 <= lit_end) {
                    insert_h34(h3, h4, group, history + at, tile_lim);
                    ShortRepeat lazy{};
                    if (emit_recent.first) {
                        lazy = best_short_repeat(model, group, history, anchor, at + 1, lit_end,
                                                 emit_recent, has_next, next_dist, use_rep0_literal);
                    }
                    const ShortRepeat h3l = best_short_h3(model, group, history, anchor, at + 1, lit_end,
                                                          emit_recent, has_next, next_dist,
                                                          use_rep0_literal, h3, h4);
                    if (h3l.length && h3l.savings > lazy.savings) lazy = h3l;
                    if (lazy.length && lazy.savings > found.savings) {
                        ++at;
                        continue;
                    }
                }
                emit_adaptive_token(encoder, model, group, history, anchor, at,
                                    found.distance, found.length, emit_recent, use_rep0_literal);
                const unsigned m_end = at + found.length;
                for (unsigned u = at; u < m_end; ++u)
                    insert_h34(h3, h4, group, history + u, tile_lim);
                at = m_end;
                anchor = at;
                continue;
            }
            insert_h34(h3, h4, group, history + at, tile_lim);
            ++at;
        }
        while (at < lit_end) {
            insert_h34(h3, h4, group, history + at, tile_lim);
            ++at;
        }
        if (encoder.overflow) return;
        if (!has_next) break;

        bool skip_match = false;
        const unsigned emit_code = emit_recent.code(next_dist);
        if (emit_code >= 3 && next_len <= 5 && emit_recent.first) {
            unsigned after_lits = 0;
            bool reused = false;
            if (lit_end + next_len < raw) {
                const byte *peek = cursor;
                after_lits = read_control(peek);
                peek += after_lits;
                if (lit_end + next_len + after_lits < raw) {
                    (void)read_control(peek);
                    const unsigned after_code = read_control(peek);
                    reused = scratch_recent.resolve(after_code) == next_dist;
                }
            }
            if (!reused) {
                skip_match = should_skip_new_match(model, group, history, anchor, lit_end,
                                                   next_len, emit_code, after_lits,
                                                   lit_end + next_len < raw,
                                                   emit_recent, use_rep0_literal);
            }
        }
        if (skip_match) {
            lit_end += next_len;
            continue;
        }

        emit_adaptive_token(encoder, model, group, history, anchor, lit_end,
                            next_dist, next_len, emit_recent, use_rep0_literal);
        if (encoder.overflow) return;
        const unsigned m_step = next_len > 16u ? 4u : 1u;
        for (unsigned u = lit_end; u < lit_end + next_len; u += m_step)
            insert_h34(h3, h4, group, history + u, tile_lim);
        lit_end += next_len;
        at = lit_end;
        anchor = lit_end;
        if (lit_end == raw) break;
    }
    if (anchor < raw && !encoder.overflow) {
        emit_adaptive_token(encoder, model, group, history, anchor, raw,
                            0, 0, emit_recent, use_rep0_literal);
    }
    if (encoder.overflow) return;
    encoder.finish();
    const unsigned bytes = unsigned(encoder.next - output);
    if (!encoder.overflow && cursor == endp && bytes + record < records[tile]) {
        records[tile] = bytes + record;
        flags[tile] = byte(8u | 16u | (use_rep0_literal ? 32u : 0u));
    }
}

__global__ void pack(const byte *input, unsigned size, unsigned tile_size,
                     const byte *scratch, const unsigned *records,
                     const unsigned *offsets, byte *packed,
                     const byte *encoded, const byte *adaptive, const byte *flags,
                     bool long_history) {
    const unsigned start = blockIdx.x * tile_size;
    const unsigned raw = min(tile_size, size - start);
    const unsigned payload = records[blockIdx.x] - record;
    const byte *src = input + start;
    byte *dst = packed + offsets[blockIdx.x];
    const unsigned mode = flags ? flags[blockIdx.x] : 0;
    const bool entropy = mode & 1, adapt = mode & 8;
    const bool short_rep = adapt && (mode & 16);
    const bool rep0_lit = short_rep && (mode & 32);
    const byte *body = adapt ? adaptive + start :
                       entropy ? encoded + start : payload == raw ? src : scratch + start;

    unsigned a = 0;
    unsigned long long b = 0;
    for (unsigned i = threadIdx.x; i < raw; i += blockDim.x) {
        const unsigned value = src[i];
        a += value;
        b += static_cast<unsigned long long>(value) * (raw - i);
    }
    a = warp_sum(a);
    const auto wide = warp_sum(b);
    __shared__ unsigned sums[4], weights[4];
    if (threadIdx.x % 32 == 0) {
        sums[threadIdx.x / 32] = a;
        weights[threadIdx.x / 32] = unsigned(wide % 65521);
    }
    for (unsigned i = threadIdx.x; i < payload; i += blockDim.x)
        dst[record + i] = body[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        a = 1;
        unsigned weight = raw;
        for (unsigned i = 0; i < 4; ++i) {
            a += sums[i];
            weight += weights[i];
        }
        put32(dst, raw);
        const bool linked = long_history && blockIdx.x % group_tiles != 0;
        put32(dst + 4, payload | (entropy ? entropy_flag : 0u) | (linked ? linked_flag : 0u) |
                        (long_history ? repeat_flag : 0u) | ((mode & 2) ? split_flag : 0u) |
                        ((mode & 4) ? slot_flag : 0u) | (adapt ? adaptive_flag : 0u) |
                        (short_rep ? short_repeat_flag : 0u) | (rep0_lit ? rep0_literal_flag : 0u));
        put32(dst + 8, ((weight % 65521) << 16) | (a % 65521));
    }
}

// Each arena holds either packed radix keys or two matches per position.
constexpr size_t row_bytes = sizeof(PreparedMatches);
static_assert(sizeof(Prefix) <= row_bytes);

cudaError_t reserve_sort(LzEncoder &enc, unsigned input) {
    cudaError_t err;
    for (auto &data : enc.arena) {
        if ((err = cudaMalloc(&data, input * row_bytes)) != cudaSuccess) return err;
    }
    cub::DoubleBuffer<Prefix> keys(reinterpret_cast<Prefix *>(enc.arena[0]),
                                   reinterpret_cast<Prefix *>(enc.arena[1]));
    err = cub::DeviceRadixSort::SortKeys(nullptr, enc.sort_size, keys, int(input),
                                          position_bits, key_bits, enc.stream);
    return err == cudaSuccess ? cudaMalloc(&enc.sort, enc.sort_size) : err;
}

cudaError_t find_sorted_matches(LzEncoder &enc, unsigned size, byte *&work,
                                PreparedMatches *&prepared) {
    constexpr unsigned threads = 256;
    const unsigned blocks = (size + threads - 1) / threads;
    cub::DoubleBuffer<Prefix> keys(reinterpret_cast<Prefix *>(enc.arena[0]),
                                   reinterpret_cast<Prefix *>(enc.arena[1]));
    build_keys<<<blocks, threads, 0, enc.stream>>>(enc.input, size, keys.Current());
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    size_t workspace = enc.sort_size;
    err = cub::DeviceRadixSort::SortKeys(enc.sort, workspace, keys, int(size), position_bits, key_bits, enc.stream);
    if (err != cudaSuccess) return err;
    work = reinterpret_cast<byte *>(keys.Current());
    prepared = reinterpret_cast<PreparedMatches *>(keys.Alternate());
    sorted_matches<<<blocks, threads, 0, enc.stream>>>(
        enc.input, size, keys.Current(), prepared);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    auto *relayed = reinterpret_cast<PreparedMatches *>(work);
    relay_matches<<<blocks, threads, 0, enc.stream>>>(enc.input, size, prepared, relayed);
    work = reinterpret_cast<byte *>(prepared);
    prepared = relayed;
    return cudaGetLastError();
}

cudaError_t reserve(LzEncoder &enc, unsigned count) {
    if (count <= enc.tiles) return cudaSuccess;
    enc.release_buffers();
    const unsigned input = count * max_tile;
    auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    cudaError_t err;
    if ((err = reserve_sort(enc, input)) != cudaSuccess ||
        (err = cub::DeviceScan::ExclusiveSum(nullptr, enc.scan_size, static_cast<unsigned *>(nullptr),
                                            static_cast<unsigned *>(nullptr), count + 1, enc.stream)) != cudaSuccess) {
        enc.release_buffers();
        return err;
    }
    const size_t off_in = 0;
    const size_t off_flags = align256(off_in + input);
    const size_t off_tokens = align256(off_flags + count);
    const size_t off_lengths = align256(off_tokens + size_t(count) * sizeof(unsigned));
    const size_t off_offsets = align256(off_lengths + size_t(count + 1) * sizeof(unsigned));
    const size_t off_scan = align256(off_offsets + size_t(count + 1) * sizeof(unsigned));
    const size_t total = off_scan + enc.scan_size;
    if ((err = cudaMalloc(&enc.misc_arena, total)) != cudaSuccess) {
        enc.release_buffers();
        return err;
    }
    enc.input = enc.misc_arena + off_in;
    enc.flags = enc.misc_arena + off_flags;
    enc.tokens = reinterpret_cast<unsigned *>(enc.misc_arena + off_tokens);
    enc.lengths = reinterpret_cast<unsigned *>(enc.misc_arena + off_lengths);
    enc.offsets = reinterpret_cast<unsigned *>(enc.misc_arena + off_offsets);
    enc.scan = enc.misc_arena + off_scan;
    enc.tiles = count;
    return cudaSuccess;
}

fg_status status(cudaError_t err) {
    if (err == cudaSuccess) return FG_OK;
    const fg_status res = err == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
    fg::set_last_error_detail(res, 0, int(err), "CUDA error %d (%s): %s", int(err),
                              cudaGetErrorName(err), cudaGetErrorString(err));
    return res;
}
}

static fg_status encode_batch(LzEncoder &enc, const byte *src, unsigned size,
                           byte *dst, size_t capacity, unsigned *written) {
    auto err = cudaSetDevice(enc.device);
    if (err != cudaSuccess) return status(err);
    const unsigned tile = max_tile, count = (size + tile - 1) / tile;
    err = reserve(enc, count);
    if (err != cudaSuccess) return status(err);
    const auto fail = [&enc](cudaError_t error) {
        cudaStreamSynchronize(enc.stream);
        return status(error);
    };
    err = cudaMemcpyAsync(enc.input, src, size, cudaMemcpyHostToDevice, enc.stream);
    if (err != cudaSuccess) return fail(err);
    byte *work;
    PreparedMatches *prepared;
    if ((err = find_sorted_matches(enc, size, work, prepared)) != cudaSuccess) return fail(err);
    // Stream ordering lets us reuse the original match table after relay.
    // Keep the relayed matches in the other arena until parsing finishes.
    constexpr size_t planes = 8;
    static_assert(row_bytes >= planes && record <= max_tile && 256 * sizeof(unsigned) <= max_tile);
    const size_t span = enc.tiles * max_tile;
    auto *scratch = work;
    auto *prices = reinterpret_cast<unsigned *>(work + span);
    auto *choices = work + 2 * span;
    auto *entropy = work + 3 * span;
    auto *split = work + 4 * span;
    auto *adaptive = work + 5 * span;
    auto *packed = work + 6 * span;  // Up to two planes with record headers.
    prepare_prices<<<count, 32, 0, enc.stream>>>(
        enc.input, size, scratch, enc.lengths, enc.flags, prepared,
        prices);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    parse_stripes<<<parse_blocks_per_tile * count, parse_warps * 32, 0, enc.stream>>>(
        enc.input, size, enc.lengths, prepared, prices, choices);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    emit_priced<<<count, 32, 0, enc.stream>>>(
        enc.input, size, scratch, enc.lengths, enc.flags,
        choices, prepared);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    if ((err = cudaMemcpyAsync(enc.tokens, enc.lengths, count * sizeof(unsigned),
                               cudaMemcpyDeviceToDevice, enc.stream)) != cudaSuccess)
        return fail(err);
    // emit_priced is the final reader of the match table.
    static_assert(ans_lanes * ans_lane_capacity<true> <= max_tile * 4 && row_bytes >= 8);
    auto *side = reinterpret_cast<byte *>(prepared);
    auto *streams = side + 4 * span;
    entropy_encode<true><<<count, 128, 0, enc.stream>>>(enc.input, size, scratch, enc.lengths,
                                                        entropy, enc.flags, split,
                                                        side, streams);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    adaptive_order<<<(count + 127) / 128, 128, 0, enc.stream>>>(
        enc.lengths, enc.offsets, count);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    adaptive_encode<<<count, 128, 0, enc.stream>>>(
        enc.input, size, scratch, enc.tokens, enc.lengths, adaptive, enc.flags, enc.offsets, prices);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    if ((err = cudaMemsetAsync(enc.lengths + count, 0, sizeof(unsigned), enc.stream)) != cudaSuccess ||
        (err = cub::DeviceScan::ExclusiveSum(enc.scan, enc.scan_size, enc.lengths,
                                            enc.offsets, count + 1, enc.stream)) != cudaSuccess)
        return fail(err);
    pack<<<count, 128, 0, enc.stream>>>(enc.input, size, tile, scratch,
                                       enc.lengths, enc.offsets, packed, entropy,
                                       adaptive, enc.flags, true);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    unsigned total = 0;
    if ((err = cudaMemcpyAsync(&total, enc.offsets + count, sizeof(unsigned),
                               cudaMemcpyDeviceToHost, enc.stream)) != cudaSuccess)
        return fail(err);
    if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
    if (total > capacity) return FG_NO_SPACE;
    if ((err = cudaMemcpyAsync(dst, packed, total, cudaMemcpyDeviceToHost,
                               enc.stream)) != cudaSuccess)
        return fail(err);
    if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
    *written = total;
    return FG_OK;
}

fg_status create(LzEncoder **encoder, int device) {
    *encoder = nullptr;
    auto result = cudaSetDevice(device);
    if (result != cudaSuccess) return status(result);
    auto *context = new (std::nothrow) LzEncoder;
    if (!context) return FG_NO_MEMORY;
    context->device = device;
    result = cudaStreamCreateWithFlags(&context->stream, cudaStreamNonBlocking);
    if (result != cudaSuccess) {
        delete context;
        return status(result);
    }
    *encoder = context;
    return FG_OK;
}

void destroy(LzEncoder *encoder) {
    if (!encoder) return;
    int previous;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(encoder->device) == cudaSuccess) {
        encoder->release_buffers();
        cudaStreamDestroy(encoder->stream);
        cudaSetDevice(previous);
    }
    delete encoder;
}

fg_status compress(LzEncoder *encoder, const byte *src, size_t size, byte *dst,
                   size_t capacity, size_t *written) {
    *written = 0;
    constexpr size_t overhead = sizeof(nested_magic) + record;
    if (!encoder || size > (512u << 20) || (!src && size) || (!dst && capacity))
        return FG_INVALID_ARGUMENT;
    if (capacity < overhead) return FG_NO_SPACE;
    unsigned packed = 0;
    // Each group starts its own history and fits the 26-bit match positions.
    for (size_t at = 0; at < size; at += group_size) {
        unsigned bytes = 0;
        const auto result = encode_batch(*encoder, src + at, std::min(group_size, unsigned(size - at)),
                                         dst + sizeof(nested_magic) + packed,
                                         capacity - overhead - packed, &bytes);
        if (result != FG_OK) return result;
        packed += bytes;
    }
    std::memcpy(dst, nested_magic, sizeof(nested_magic));
    std::memcpy(dst + sizeof(nested_magic) + packed, end, record);
    *written = overhead + packed;
    return FG_OK;
}
} // namespace fg::fbw::lz
