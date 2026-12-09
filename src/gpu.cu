#include "internal.h"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cstring>
#include <new>

using namespace fg;

#ifdef FG_BENCHMARK
enum TimingPoint { upload_begin, directory_begin, sort_begin, verify_begin, lz_begin, price_begin, emit_begin,
                   entropy_begin, compact_begin,
                   size_begin, size_end, download_begin, download_end, timing_points };
static cudaError_t mark(GpuEncoder &enc, TimingPoint point);
#endif

struct PreparedMatches {
    unsigned local, remote, long_key;
};

struct GpuEncoder {
    int device = 0;
    fg_preset preset = FG_FAST;
    cudaStream_t stream = nullptr;
    byte *input = nullptr, *scratch = nullptr, *packed = nullptr, *host = nullptr;
    byte *entropy = nullptr, *flags = nullptr, *split = nullptr;
    unsigned *lengths = nullptr, *offsets = nullptr;
    unsigned *keys[2]{}, *positions[2]{};
    PreparedMatches *prepared = nullptr;
    void *scan = nullptr, *sort = nullptr;
    size_t scan_size = 0, sort_size = 0;
    unsigned tiles = 0;
#ifdef FG_BWT
    fbw::Encoder *hybrid = nullptr;
#endif
#ifdef FG_BENCHMARK
    gpu_metrics *metrics = nullptr;
    cudaEvent_t marks[timing_points]{};
#endif

    void release_buffers() {
        cudaFree(input); input = nullptr;
        cudaFree(scratch); scratch = nullptr;
        cudaFree(packed); packed = nullptr;
        cudaFree(entropy); entropy = nullptr;
        cudaFree(flags); flags = nullptr;
        cudaFree(split); split = nullptr;
        cudaFree(lengths); lengths = nullptr;
        cudaFree(offsets); offsets = nullptr;
        for (auto &data : keys) { cudaFree(data); data = nullptr; }
        for (auto &data : positions) { cudaFree(data); data = nullptr; }
        cudaFree(prepared); prepared = nullptr;
        cudaFree(scan); scan = nullptr;
        cudaFree(sort); sort = nullptr;
        if (host) cudaFreeHost(host);
        host = nullptr;
        tiles = 0;
    }
};

namespace {
constexpr unsigned group_tiles = group_size / max_tile;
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
#ifdef FG_FRONTIER_PARSER
    const unsigned count = size - at;
    const unsigned misalignment = (at - prev) & 15u;
    if (count >= 32) {
        // Input and tile bases are 16-byte aligned. Alignment is relative to
        // each string's start so the scalar loop can finish any short tail.
        const unsigned initial = (0u - at) & 15u;
        while (len < initial && src[at + len] == src[prev + len]) ++len;
        if (len != initial) return len;
        if (!misalignment) {
            while (len + 16 <= count) {
                const auto current = *reinterpret_cast<const uint4 *>(src + at + len);
                const auto previous = *reinterpret_cast<const uint4 *>(src + prev + len);
                const unsigned x = current.x ^ previous.x, y = current.y ^ previous.y;
                const unsigned z = current.z ^ previous.z, w = current.w ^ previous.w;
                if (x | y | z | w) {
                    if (x) return len + (__ffs(x) - 1) / 8;
                    if (y) return len + 4 + (__ffs(y) - 1) / 8;
                    if (z) return len + 8 + (__ffs(z) - 1) / 8;
                    return len + 12 + (__ffs(w) - 1) / 8;
                }
                len += 16;
            }
        } else {
            const unsigned shift = ((prev + len) & 3u) * 8;
            while (len + 19 <= count) {
                const auto current = *reinterpret_cast<const uint4 *>(src + at + len);
                const auto *previous = reinterpret_cast<const unsigned *>(src + ((prev + len) & ~3u));
                const unsigned p0 = previous[0], p1 = previous[1], p2 = previous[2];
                const unsigned p3 = previous[3], p4 = previous[4];
                const unsigned x = current.x ^ __funnelshift_r(p0, p1, shift);
                const unsigned y = current.y ^ __funnelshift_r(p1, p2, shift);
                const unsigned z = current.z ^ __funnelshift_r(p2, p3, shift);
                const unsigned w = current.w ^ __funnelshift_r(p3, p4, shift);
                if (x | y | z | w) {
                    if (x) return len + (__ffs(x) - 1) / 8;
                    if (y) return len + 4 + (__ffs(y) - 1) / 8;
                    if (z) return len + 8 + (__ffs(z) - 1) / 8;
                    return len + 12 + (__ffs(w) - 1) / 8;
                }
                len += 16;
            }
        }
    }
#endif
    while (len + 4 <= size - at) {
        const unsigned diff = load4(src + at + len) ^ load4(src + prev + len);
        if (diff) return len + (__ffs(diff) - 1) / 8;
        len += 4;
    }
    while (len < size - at && src[at + len] == src[prev + len]) ++len;
    return len;
}

constexpr unsigned key_bits = 24;
constexpr unsigned key_mask = (1u << key_bits) - 1;

__global__ void build_keys(const byte *input, unsigned size, unsigned *keys, unsigned *positions) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= size) return;
    static_assert(batch == group_size);
    const unsigned word = pos + 4 <= size ? load4(input + pos) : 0;
    const unsigned digest = word * 2654435761u;
    // Use the original high bits for radix ordering and retain the full digest.
    keys[pos] = (digest >> (32 - key_bits)) | (digest << key_bits);
    positions[pos] = pos;
}

struct Match {
    unsigned length = 0, distance = 0, code = 0;
    __device__ int savings() const {
        if (length < 4) return 0;
        return int(length) - int(1 + varsize(length - 4) + varsize(code));
    }
};

constexpr unsigned quick_limit = 16;
constexpr unsigned distance_bits = 23;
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

constexpr unsigned verify_threads = 256;
constexpr unsigned verify_ranks = 512;
constexpr unsigned rank_halo = 128;
constexpr unsigned staged_ranks = verify_ranks + rank_halo;

#ifdef FG_FRONTIER_PARSER
#include "rank_verify.cuh"
#else
struct VerifyTile {
    unsigned keys[staged_ranks], positions[staged_ranks];
    unsigned bytes[3][staged_ranks];

    __device__ unsigned prefix(unsigned slot, unsigned previous, unsigned limit) const {
        for (unsigned word = 0; word < 3; ++word) {
            const unsigned difference = bytes[word][slot] ^ bytes[word][previous];
            if (difference)
                return min(limit, 4 + word * 4 + unsigned((__ffs(difference) - 1) / 8));
        }
        return min(limit, 16u);
    }
};

__device__ Match long_predecessor(const byte *input, unsigned pos, unsigned end, unsigned rank,
                                  unsigned slot, const VerifyTile &tile,
                                  Match nearest, Match alternate) {
    if (pos + 8 > end || !nearest.length ||
        (nearest.distance == 1 && nearest.length == min(quick_limit, end - pos))) return {};
    const unsigned key = tile.keys[slot];
    // The full short prefix group is position ordered. Look for an exact longer
    // prefix at nearby and spaced ranks without building another radix index.
    constexpr unsigned probes[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128};
    const unsigned limit = min(end, pos + 32);
    Match best;
    for (unsigned gap : probes) {
        if (gap > rank) break;
        const unsigned previous = slot - gap;
        const unsigned difference = tile.keys[previous] ^ key;
        if (difference & key_mask) break;
        if (difference) continue;
        const unsigned prev = tile.positions[previous], distance = pos - prev;
        if (distance == nearest.distance || distance == alternate.distance) continue;
        unsigned length = tile.prefix(slot, previous, limit - pos);
        if (length < 8) continue;
        // Lengths up to 32 all use one length byte. The candidate must
        // strictly beat the saved score, so a failed sentinel is decisive.
        const unsigned needed = unsigned(best.savings()) + 3 + varsize(distance);
        if (needed > limit - pos) break;
        if (length == 16 && pos + 16 < limit) {
            if (needed > 16 && load4(input + pos + needed - 4) != load4(input + prev + needed - 4))
                continue;
            length += match(input, pos + 16, prev + 16, limit);
        }
        const Match candidate{length, distance, distance};
        if (candidate.savings() > best.savings()) {
            best = candidate;
            if (best.length == limit - pos) break;
        }
    }
    return best;
}

__device__ void verify_rank(const byte *input, unsigned size, unsigned rank,
                            unsigned slot, const VerifyTile &tile, PreparedMatches *prepared) {
    const unsigned pos = tile.positions[slot];
    const unsigned end = min(size, (pos / max_tile + 1) * max_tile);
    if (pos + 4 > end) return;
    const unsigned key = tile.keys[slot];
    const unsigned limit = min(end, pos + quick_limit);
    Match nearest, alternate;
    constexpr unsigned probes = 8;
    for (unsigned d = 1; d <= probes && d <= rank; ++d) {
        const unsigned previous = slot - d;
        const unsigned difference = tile.keys[previous] ^ key;
        if (difference & key_mask) break;
        if (difference) continue;
        const unsigned distance = pos - tile.positions[previous];
        // SortPairs preserves the ascending position order within each key.
        const Match candidate{tile.prefix(slot, previous, limit - pos), distance, distance};
        if (candidate.length && !nearest.length) {
            nearest = candidate;
            if (nearest.distance == 1 && nearest.length == limit - pos) break;
        } else if (candidate.savings() > alternate.savings()) {
            alternate = candidate;
            // Older matches use at least as many distance bytes. None can
            // beat this alternate after reaching the verification limit.
            if (alternate.length == limit - pos) break;
        }
    }
    const auto long_key = long_predecessor(input, pos, end, rank, slot, tile, nearest, alternate);
    prepared[pos] = {pack_match(nearest), pack_match(alternate), pack_match(long_key)};
}

__global__ void sorted_matches(const byte *input, unsigned size, const unsigned *keys,
                               const unsigned *positions, PreparedMatches *prepared) {
    __shared__ VerifyTile tile;
    const unsigned base = blockIdx.x * verify_ranks;
    for (unsigned slot = threadIdx.x; slot < staged_ranks; slot += verify_threads) {
        if (base + slot < rank_halo) continue;
        const unsigned rank = base + slot - rank_halo;
        if (rank >= size) continue;
        const unsigned key = keys[rank];
        const unsigned pos = positions[rank];
        tile.keys[slot] = key;
        tile.positions[slot] = pos;
        const bool orphan = (!rank || ((keys[rank - 1] ^ key) & key_mask)) &&
                            (rank + 1 == size || ((keys[rank + 1] ^ key) & key_mask));
        if (orphan) continue;
        for (unsigned word = 0; word < 3; ++word) {
            const unsigned start = pos + 4 + word * 4;
            unsigned value = 0;
            if (start + 4 <= size) value = load4(input + start);
            else for (unsigned i = 0; i < 4 && start + i < size; ++i)
                value |= unsigned(input[start + i]) << (i * 8);
            tile.bytes[word][slot] = value;
        }
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < verify_ranks && base + i < size; i += verify_threads)
        verify_rank(input, size, base + i, i + rank_halo, tile, prepared);
}
#endif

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
    if (prepared.long_key && best.length < raw - at) {
        const auto distant = extend_prepared(input, current, end, prepared.long_key, recent);
        if (distant.savings() > best.savings()) best = distant;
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

template<unsigned Log, unsigned Tile>
__global__ void encode(const byte *input, unsigned size, byte *scratch, unsigned *records) {
    const unsigned tile = blockIdx.x, start = tile * Tile;
    constexpr unsigned slots = 1 << Log;
    __shared__ unsigned table[slots];
    __shared__ uint16_t candidates[Tile];
    for (unsigned i = threadIdx.x; i < slots; i += blockDim.x) table[i] = 0;
    __syncthreads();
    const byte *src = input + start;
    const unsigned raw = min(Tile, size - start);

    // Read the previous epoch before publishing this one's latest positions.
    // Warp peers supply same-epoch positions for identical 4-byte keys.
    const unsigned lane = threadIdx.x & 31;
    for (unsigned epoch = 0; epoch + 4 <= raw; epoch += blockDim.x) {
        const unsigned pos = epoch + threadIdx.x;
        const bool valid = pos + 4 <= raw;
        const unsigned mask = __ballot_sync(0xffffffff, valid);
        unsigned hash = 0, peers = 0;
        if (valid) {
            const unsigned word = load4(src + pos);
            hash = (word * 2654435761u) >> (32 - Log);
            peers = __match_any_sync(mask, word);
            const unsigned earlier = peers & ((1u << lane) - 1);
            const unsigned previous = earlier ? pos - lane + 32 - __clz(earlier) : table[hash];
            candidates[pos] = uint16_t(previous);
        }
        __syncthreads();
        if (valid && lane == 31u - __clz(peers))
            atomicMax(&table[hash], pos + 1);
        __syncthreads();
    }
    if (threadIdx.x == 0) emit<false>(input, start, raw, scratch, records[tile], candidates, nullptr);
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

#ifndef FG_FRONTIER_PARSER
__device__ Match price_candidate(const byte *input, unsigned pos, unsigned end, unsigned packed,
                                 const Match (&next)[3]) {
    const unsigned distance = packed & (group_size - 1);
    unsigned length = min(packed >> distance_bits, end - pos);
    if (length >= quick_limit && end - pos > length) {
        for (const auto &candidate : next) {
            if (candidate.distance == distance && candidate.length >= length - 1)
                return {candidate.length + 1, distance, distance + 2};
        }
        const unsigned continuation = pos + length;
        length += match(input, continuation, continuation - distance, min(end, pos + 256));
    }
    return {length, distance, distance + 2};
}

__device__ void price_edge(unsigned at, unsigned length, unsigned distance, unsigned stop,
                           const unsigned *next_price,
                           unsigned &cost, unsigned &chosen_length) {
    if (length < 4) return;
    const unsigned next = at + length;
    const unsigned token = price_unit * (5 + 31 - __clz(length - 3) + 31 - __clz(distance));
    const unsigned candidate = token + (next == stop ? 0 : next_price[next]);
    if (candidate < cost) {
        cost = candidate;
        chosen_length = length;
    }
}
#endif

__device__ __forceinline__ void copy_literals(byte *tokens, byte *flat, const byte *source,
                                              unsigned count, unsigned lane) {
    for (unsigned i = lane; i < count; i += 32) {
        const byte value = source[i];
        tokens[i] = value;
        flat[i] = value;
    }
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

// One record per tile. Zero symbols means that the emitter did not complete
// a partition and the entropy kernel should read the ordinary token stream.
struct SplitInfo {
    unsigned literal_count, control_offset, symbol_count, side_bits;
};

__device__ __forceinline__ unsigned warp_exclusive_sum(unsigned value, unsigned &total) {
    const unsigned lane = threadIdx.x & 31u;
    unsigned inc = value;
    for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, inc, delta);
        if (lane >= delta) inc += other;
    }
    total = __shfl_sync(0xffffffffu, inc, 31);
    const unsigned prev = __shfl_up_sync(0xffffffffu, inc, 1);
    return lane == 0u ? 0u : prev;
}

#ifdef FG_FRONTIER_PARSER
#include "wavefront_parse.cuh"
#else
__global__ void encode_priced(const byte *input, unsigned size, byte *scratch, unsigned *records,
                              const PreparedMatches *prepared, unsigned *prices,
                              unsigned *choices, byte *partitioned, byte *side_buffer,
                              SplitInfo *split_info) {
    const unsigned tile = blockIdx.x, start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned lane = threadIdx.x;
    const byte *src = input + start;
    auto *next_price = prices + start;
    auto *decision = choices + start;
    constexpr unsigned segments = 32;
    byte *dst = scratch + start;
    if (lane == 0) {
        records[tile] = raw + record;
        split_info[tile] = {};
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
        literal[i] = __float2uint_rn(price_unit * __log2f(literal_total / float(literal[i] + 1)));
    __syncthreads();
    constexpr unsigned step = max_tile / segments;
    static_assert(step <= 1u << (32 - distance_bits));
    const unsigned begin = min(raw, lane * step), stop = min(raw, begin + step);
    const unsigned first_tail = stop - min(3u, stop - begin);
    for (unsigned i = stop; i > first_tail;) {
        --i;
        next_price[i] = literal[src[i]] + (i + 1 == stop ? 0 : next_price[i + 1]);
        decision[i] = 0;
    }
    Match next[3]{};
    for (unsigned n = first_tail; n > begin;) {
        const unsigned at = --n, pos = start + at, end = start + stop;
        const auto pair = prepared[pos];
        const Match alternatives[] = {
            price_candidate(input, pos, end, pair.local, next),
            price_candidate(input, pos, end, pair.remote, next),
            price_candidate(input, pos, end, pair.long_key, next),
        };
        for (unsigned i = 0; i < 3; ++i) next[i] = alternatives[i];
        unsigned cost = literal[src[at]] + next_price[at + 1], chosen_length = 0, chosen_distance = 0;
        for (const auto &candidate : alternatives) {
            unsigned selection = 0;
            price_edge(at, candidate.length, candidate.distance, stop, next_price, cost, selection);
            if (candidate.length > quick_limit)
                price_edge(at, quick_limit, candidate.distance, stop, next_price, cost, selection);
            if (selection) {
                chosen_length = selection;
                chosen_distance = candidate.distance;
            }
        }
        next_price[at] = cost;
        decision[at] = chosen_length ? ((chosen_length - 1) << distance_bits) | chosen_distance : 0;
    }
    __syncthreads();
    recent_distances recent;
    unsigned anchor = 0, at = 0, out = 0, literal_out = 0;
    byte *const flat = partitioned + start;
    byte *control = flat + raw;
    SideWriter sides{side_buffer + start};
    unsigned window_base = 0, window_choices = 0, window_mask = 0;
    bool window_valid = false;
    while (at + 4 <= raw) {
        if (!window_valid || at - window_base >= 32) {
            window_base = at;
            const unsigned index = window_base + lane;
            window_choices = index + 4 <= raw ? decision[index] : 0;
            window_mask = __ballot_sync(0xffffffffu, window_choices != 0);
            window_valid = true;
            if (!window_mask) {
                at = min(window_base + 32, raw);
                window_valid = false;
                continue;
            }
        }
        const unsigned shift = at - window_base;
        const unsigned available = window_mask & (0xffffffffu << shift);
        if (!available) {
            at = min(window_base + 32, raw);
            window_valid = false;
            continue;
        }
        const int first = __ffs(available) - 1;
        const unsigned offset = window_base + unsigned(first);
        unsigned packed = __shfl_sync(0xffffffffu, window_choices, first);
        unsigned length = (packed >> distance_bits) + 1;
        const unsigned distance = packed & (group_size - 1), code = recent.code(distance);
        if ((offset + length) % step == 0 && offset + length < raw) {
            if (lane == 0)
                length += match(input, start + offset + length,
                                start + offset + length - distance, start + raw);
            length = __shfl_sync(0xffffffffu, length, 0);
        }
        const unsigned literals = offset - anchor;
        const unsigned literal_size = varsize(literals);
        const unsigned length_size = varsize(length - 4), code_size = varsize(code);
        const unsigned cost = literal_size + literals + length_size + code_size;
        if (out + cost >= raw) return;
        if (lane == 0) {
            byte *field = dst + out;
            putvar(field, literals);
        }
        copy_literals(dst + out + literal_size, flat + literal_out, src + anchor, literals, lane);
        literal_out += literals;
        if (lane == 0) {
            *--control = byte(sides.slot(literals));
            *--control = byte(sides.slot(length - 4));
            *--control = byte(sides.slot(code));
        }
        if (lane == 0) {
            byte *field = dst + out + literal_size + literals;
            putvar(field, length - 4);
            putvar(field, code);
        }
        out += cost;
        recent.use(distance);
        at = offset + length;
        anchor = at;
    }
    if (anchor != raw) {
        const unsigned literals = raw - anchor;
        const unsigned literal_size = varsize(literals);
        if (out + literal_size + literals >= raw) return;
        if (lane == 0) {
            byte *field = dst + out;
            putvar(field, literals);
        }
        copy_literals(dst + out + literal_size, flat + literal_out, src + anchor, literals, lane);
        literal_out += literals;
        if (lane == 0) *--control = byte(sides.slot(literals));
        out += literal_size + literals;
    }
    if (lane == 0) {
        sides.finish();
        const unsigned controls = unsigned(flat + raw - control);
        split_info[tile] = {literal_out, raw - controls - literal_out, literal_out + controls, sides.count};
        records[tile] = out + record;
    }
}
#endif

template <typename T>
__device__ T warp_sum(T value) {
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffff, value, stride);
    return value;
}

__device__ unsigned model_sum(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, value);
#else
    return __shfl_sync(0xffffffffu, warp_sum(value), 0);
#endif
}

__device__ void put16(byte *p, unsigned x) {
    p[0] = byte(x);
    p[1] = byte(x >> 8);
}

__device__ unsigned model_at(unsigned at, unsigned size, unsigned literals) {
    return at < literals ? 0 : 1 + (size - 1 - at) % 3;
}

__device__ unsigned model_base(unsigned model) {
    return model ? 256 + (model - 1) * 64 : 0;
}

template<bool Slots>
__global__ void entropy_encode(const byte *input, unsigned size, const byte *scratch,
                               unsigned *records, byte *encoded, byte *flags, byte *partitioned,
                               byte *side_buffer, const SplitInfo *split_info) {
    constexpr unsigned threads = 128;
    constexpr unsigned lane_capacity = 2 * (max_tile / ans_lanes) + 4;
    const unsigned t = threadIdx.x;
    const unsigned base = blockIdx.x * max_tile;
    const unsigned raw = min(max_tile, size - base);
    const unsigned payload = records[blockIdx.x] - record;
    if (t == 0) flags[blockIdx.x] = 0;
    const bool split = Slots && raw != payload;
    if (payload <= (split ? 8 + 56 : 2 + 256) + ans_lanes * 6) return;
    const byte *src = (raw == payload ? input : scratch) + base;
    constexpr unsigned entries = Slots ? 256 + 3 * 64 : 256;
    __shared__ unsigned hist[4][256], start[entries], freq[entries], reciprocal[entries];
    __shared__ byte streams[ans_lanes][lane_capacity];
    __shared__ unsigned lengths[ans_lanes], offsets[ans_lanes];
    __shared__ unsigned total, header, nliterals, symbol_count, control_offset, side_bits;
    if (split) {
        auto *flat = partitioned + base;
        if (t == 0) {
            const auto prepared = split_info[blockIdx.x];
            if (prepared.symbol_count) {
                nliterals = prepared.literal_count;
                control_offset = prepared.control_offset;
                symbol_count = prepared.symbol_count;
                side_bits = prepared.side_bits;
            } else {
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
    const unsigned model = t / 32;
    if (model < models) {
        const unsigned alphabet = model ? 64 : 256;
        const unsigned offset = model_base(model);
        unsigned length = 0, different = 0, peak = 0;
        for (unsigned i = lane; i < alphabet; i += 32) {
            unsigned count = hist[model][i];
            if (!split) count += hist[1][i] + hist[2][i] + hist[3][i];
            hist[model][i] = count;
            length += count;
            different += count != 0;
            // The first symbol wins frequency ties, as in the scalar model.
            peak = max(peak, count * 256u + (255u - i));
        }
        length = model_sum(length);
        different = model_sum(different);
#if __CUDA_ARCH__ >= 800
        peak = __reduce_max_sync(0xffffffffu, peak);
#else
        for (unsigned delta = 16; delta; delta /= 2)
            peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, delta));
#endif
        const unsigned dominant = 255u - (peak & 255u);
        unsigned subtotal = 0;
        for (unsigned i = lane; i < alphabet; i += 32) {
            const unsigned count = hist[model][i];
            const unsigned normalized = count ? 1 + count * (ans_scale - different) / length : 0;
            freq[offset + i] = normalized;
            subtotal += normalized;
        }
        const unsigned residual = length ? ans_scale - model_sum(subtotal) : 0;
        unsigned base = 0;
        for (unsigned i = lane; i < alphabet; i += 32) {
            const unsigned normalized = freq[offset + i] + (i == dominant ? residual : 0);
            freq[offset + i] = normalized;
            unsigned sum;
            start[offset + i] = base + warp_exclusive_sum(normalized, sum);
            base += sum;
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
            flags[blockIdx.x] = split ? 7 : 1;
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

__global__ void pack(const byte *input, unsigned size, unsigned tile_size,
                     const byte *scratch, const unsigned *records,
                     const unsigned *offsets, byte *packed,
                     const byte *encoded, const byte *flags, bool long_history) {
    const unsigned start = blockIdx.x * tile_size;
    const unsigned raw = min(tile_size, size - start);
    const unsigned payload = records[blockIdx.x] - record;
    const byte *src = input + start;
    byte *dst = packed + offsets[blockIdx.x];
    const unsigned mode = flags ? flags[blockIdx.x] : 0;
    const bool entropy = mode & 1;
    const byte *body = entropy ? encoded + start : payload == raw ? src : scratch + start;

    unsigned a = 0, b = 0;
    for (unsigned i = threadIdx.x; i < raw; i += blockDim.x) {
        const unsigned value = src[i];
        a += value;
        b += value * (raw - i);
    }
    a = warp_sum(a);
    // The weighted sum fits in each lane, but can exceed 32 bits per tile.
    const auto wide = warp_sum(static_cast<unsigned long long>(b));
    __shared__ unsigned sums[4], weights[4];
    if (threadIdx.x % 32 == 0) {
        sums[threadIdx.x / 32] = a;
        weights[threadIdx.x / 32] = unsigned(wide % 65521);
    }
    for (unsigned i = threadIdx.x; i < payload; i += blockDim.x)
        dst[record + i] = body[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        a = 1; b = raw;
        for (unsigned i = 0; i < 4; ++i) {
            a += sums[i];
            b += weights[i];
        }
        put32(dst, raw);
        const bool linked = long_history && blockIdx.x % group_tiles != 0;
        put32(dst + 4, payload | (entropy ? entropy_flag : 0u) | (linked ? linked_flag : 0u) |
                        (long_history ? repeat_flag : 0u) | ((mode & 2) ? split_flag : 0u) |
                        ((mode & 4) ? slot_flag : 0u));
        put32(dst + 8, ((b % 65521) << 16) | (a % 65521));
    }
}

cudaError_t reserve_sort(GpuEncoder &enc, unsigned input) {
    cudaError_t err;
    for (unsigned i = 0; i < 2; ++i) {
        if ((err = cudaMalloc(&enc.keys[i], input * sizeof(unsigned))) != cudaSuccess ||
            (err = cudaMalloc(&enc.positions[i], input * sizeof(unsigned))) != cudaSuccess)
            return err;
    }
    cub::DoubleBuffer<unsigned> keys(enc.keys[0], enc.keys[1]);
    cub::DoubleBuffer<unsigned> positions(enc.positions[0], enc.positions[1]);
    err = cub::DeviceRadixSort::SortPairs(nullptr, enc.sort_size, keys, positions, int(input),
                                          0, key_bits, enc.stream);
    return err == cudaSuccess ? cudaMalloc(&enc.sort, enc.sort_size) : err;
}

cudaError_t find_sorted_matches(GpuEncoder &enc, unsigned size) {
    constexpr unsigned threads = 256;
    const unsigned blocks = (size + threads - 1) / threads;
    build_keys<<<blocks, threads, 0, enc.stream>>>(enc.input, size, enc.keys[0], enc.positions[0]);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
#ifdef FG_BENCHMARK
    if ((err = mark(enc, sort_begin)) != cudaSuccess) return err;
#endif
    cub::DoubleBuffer<unsigned> keys(enc.keys[0], enc.keys[1]);
    cub::DoubleBuffer<unsigned> positions(enc.positions[0], enc.positions[1]);
    size_t workspace = enc.sort_size;
    err = cub::DeviceRadixSort::SortPairs(enc.sort, workspace, keys, positions, int(size), 0, key_bits, enc.stream);
    if (err != cudaSuccess) return err;
#ifdef FG_BENCHMARK
    if ((err = mark(enc, verify_begin)) != cudaSuccess) return err;
#endif
#ifdef FG_FRONTIER_PARSER
    err = cudaMemsetAsync(enc.prepared, 0, size_t(size) * sizeof(PreparedMatches), enc.stream);
    if (err != cudaSuccess) return err;
    sorted_matches_staged<<<(size + verify_ranks - 1) / verify_ranks, verify_threads, 0, enc.stream>>>(
        enc.input, size, keys.Current(), positions.Current(), enc.prepared);
#else
    sorted_matches<<<(size + verify_ranks - 1) / verify_ranks, verify_threads, 0, enc.stream>>>(
        enc.input, size, keys.Current(), positions.Current(), enc.prepared);
#endif
    return cudaGetLastError();
}

cudaError_t reserve(GpuEncoder &enc, unsigned count) {
    if (count <= enc.tiles) return cudaSuccess;
    enc.release_buffers();
    const unsigned input = count * tile_size(enc.preset);
    const unsigned output = input + count * record;
    cudaError_t err;
    if ((err = cudaMalloc(&enc.input, input)) != cudaSuccess ||
        (err = cudaMalloc(&enc.scratch, input)) != cudaSuccess ||
        (err = cudaMalloc(&enc.packed, output)) != cudaSuccess ||
        (enc.preset != FG_FAST &&
         ((err = cudaMalloc(&enc.entropy, input)) != cudaSuccess ||
          (err = cudaMalloc(&enc.flags, count)) != cudaSuccess)) ||
        (enc.preset == FG_HIGH &&
         ((err = reserve_sort(enc, input)) != cudaSuccess ||
          (err = cudaMalloc(&enc.prepared, input * sizeof(PreparedMatches))) != cudaSuccess ||
          (err = cudaMalloc(&enc.split, input)) != cudaSuccess)) ||
        (err = cudaMalloc(&enc.lengths, (count + 1) * sizeof(unsigned))) != cudaSuccess ||
        (err = cudaMalloc(&enc.offsets, (count + 1) * sizeof(unsigned))) != cudaSuccess ||
        (err = cub::DeviceScan::ExclusiveSum(nullptr, enc.scan_size, enc.lengths,
                                            enc.offsets, count + 1, enc.stream)) != cudaSuccess ||
        (err = cudaMalloc(&enc.scan, enc.scan_size)) != cudaSuccess ||
        (err = cudaMallocHost(&enc.host, output)) != cudaSuccess) {
        enc.release_buffers();
        return err;
    }
    enc.tiles = count;
    return cudaSuccess;
}

fg_status status(cudaError_t err) {
    return err == cudaSuccess ? FG_OK : err == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
}
}

fg_status fg::gpu_create(GpuEncoder **encoder, fg_preset preset, int device) {
#ifndef FG_BWT
    if (preset == FG_MAX_RATIO) return FG_UNSUPPORTED;
#endif
    if (device == -1) device = 0;
    cudaDeviceProp properties{};
    auto result = cudaGetDeviceProperties(&properties, device);
    if (result != cudaSuccess) return status(result);
    if (properties.major * 10 + properties.minor < 75) return FG_UNSUPPORTED;
    result = cudaSetDevice(device);
    if (result != cudaSuccess) return status(result);
    cudaFuncAttributes attributes{};
    result = cudaFuncGetAttributes(&attributes, pack);
    if (result != cudaSuccess) return status(result);
    auto *ctx = new (std::nothrow) GpuEncoder;
    if (!ctx) return FG_NO_MEMORY;
    ctx->device = device;
    ctx->preset = preset;
    result = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (result != cudaSuccess) {
        delete ctx;
        return status(result);
    }
#ifdef FG_BWT
    if (preset == FG_MAX_RATIO) {
        const auto created = fbw::create_encoder(&ctx->hybrid, device);
        if (created != FG_OK) {
            gpu_destroy(ctx);
            return created;
        }
    }
#endif
    *encoder = ctx;
    return FG_OK;
}

void fg::gpu_destroy(GpuEncoder *encoder) {
    if (!encoder) return;
    int previous = 0;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(encoder->device) == cudaSuccess) {
#ifdef FG_BWT
        fbw::destroy_encoder(encoder->hybrid);
#endif
        encoder->release_buffers();
#ifdef FG_BENCHMARK
        for (auto event : encoder->marks)
            if (event) cudaEventDestroy(event);
#endif
        cudaStreamDestroy(encoder->stream);
        cudaSetDevice(previous);
    }
    delete encoder;
}

fg_status fg::gpu_create_peer(GpuEncoder **peer, const GpuEncoder &encoder) {
    if (encoder.preset != FG_HIGH) return FG_UNSUPPORTED;
    auto result = gpu_create(peer, encoder.preset, encoder.device);
    if (result != FG_OK) return result;
    const auto err = reserve(**peer, batch / max_tile);
    if (err != cudaSuccess) {
        gpu_destroy(*peer);
        *peer = nullptr;
    }
    return status(err);
}

byte *fg::gpu_allocate_upload_slab(const GpuEncoder &encoder, size_t bytes) {
    if (encoder.preset != FG_HIGH) return nullptr;
    byte *buffer = nullptr;
    if (cudaHostAlloc(&buffer, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return buffer;
}

void fg::gpu_free_upload_slab(byte *buffer) {
    cudaFreeHost(buffer);
}

#ifdef FG_BENCHMARK
static cudaError_t mark(GpuEncoder &enc, TimingPoint point) {
    return enc.metrics ? cudaEventRecord(enc.marks[point], enc.stream) : cudaSuccess;
}

static cudaError_t accumulate(GpuEncoder &enc, TimingPoint first, TimingPoint last, double &sum) {
    float ms = 0;
    const auto result = cudaEventElapsedTime(&ms, enc.marks[first], enc.marks[last]);
    if (result == cudaSuccess) sum += ms;
    return result;
}

fg_status fg::gpu_measure_context(GpuEncoder *enc, gpu_metrics *metrics) {
    auto err = cudaSetDevice(enc->device);
    if (err != cudaSuccess) return status(err);
    if (metrics) {
        for (auto &event : enc->marks)
            if (!event && (err = cudaEventCreate(&event)) != cudaSuccess) return status(err);
    }
    enc->metrics = metrics;
    return FG_OK;
}
#endif

fg_status fg::gpu_compress(GpuEncoder *encoder, const byte *src, unsigned size,
                           byte *dst, size_t capacity, unsigned *written, const byte **borrowed) {
    auto &enc = *encoder;
    auto err = cudaSetDevice(enc.device);
    if (err != cudaSuccess) return status(err);
#ifdef FG_BWT
    if (enc.hybrid) return fbw::encode_member(enc.hybrid, src, size, dst, capacity, written);
#endif
    const unsigned tile = tile_size(enc.preset), count = (size + tile - 1) / tile;
    err = reserve(enc, count);
    if (err != cudaSuccess) return status(err);
    const auto fail = [&enc](cudaError_t error) {
        cudaStreamSynchronize(enc.stream);
        return status(error);
    };
#ifdef FG_BENCHMARK
    if ((err = mark(enc, upload_begin)) != cudaSuccess) return fail(err);
#endif
    err = cudaMemcpyAsync(enc.input, src, size, cudaMemcpyHostToDevice, enc.stream);
    if (err != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
    if ((err = mark(enc, directory_begin)) != cudaSuccess) return fail(err);
#endif
    if (enc.preset == FG_HIGH) {
        if ((err = find_sorted_matches(enc, size)) != cudaSuccess) return fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, lz_begin)) != cudaSuccess) return fail(err);
#endif
    if (enc.preset == FG_HIGH) {
#ifdef FG_FRONTIER_PARSER
        unsigned *const literal_prices = enc.keys[0];
        unsigned *const tile_seg_mask = literal_prices + count * 256u;
        unsigned *const tile_greedy = tile_seg_mask + count;
        unsigned *const choice_masks = tile_greedy + count;
        auto *const split_info = reinterpret_cast<SplitInfo *>(enc.positions[0]);
        auto *const side_buffer = reinterpret_cast<byte *>(enc.positions[1]);
        prep_tiles<<<count, 256, 0, enc.stream>>>(
            enc.input, size, enc.lengths, enc.prepared,
            literal_prices, tile_seg_mask, tile_greedy, split_info);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, price_begin)) != cudaSuccess) return fail(err);
#endif
        price_segments<<<count * 8u, 128, 0, enc.stream>>>(
            enc.input, size, enc.prepared, literal_prices,
            tile_seg_mask, tile_greedy, enc.keys[1], choice_masks);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, emit_begin)) != cudaSuccess) return fail(err);
#endif
        emit_tiles<<<count, 32, 0, enc.stream>>>(
            enc.input, size, enc.scratch, enc.lengths, enc.prepared,
            enc.keys[1], tile_seg_mask, tile_greedy, choice_masks, enc.split, side_buffer, split_info);
#else
        encode_priced<<<count, 32, 0, enc.stream>>>(
            enc.input, size, enc.scratch, enc.lengths, enc.prepared,
            enc.keys[0], enc.keys[1], enc.split,
            reinterpret_cast<byte *>(enc.positions[1]),
            reinterpret_cast<SplitInfo *>(enc.positions[0]));
#endif
    } else if (enc.preset == FG_FAST) {
        encode<10, min_tile><<<count, 128, 0, enc.stream>>>(
            enc.input, size, enc.scratch, enc.lengths);
    } else {
        encode<12, max_tile><<<count, 128, 0, enc.stream>>>(
            enc.input, size, enc.scratch, enc.lengths);
    }
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
    if ((err = mark(enc, entropy_begin)) != cudaSuccess) return fail(err);
#endif
    if (enc.preset == FG_HIGH) {
        entropy_encode<true><<<count, 128, 0, enc.stream>>>(enc.input, size, enc.scratch, enc.lengths,
                                                            enc.entropy, enc.flags, enc.split,
                                                            reinterpret_cast<byte *>(enc.positions[1]),
                                                            reinterpret_cast<const SplitInfo *>(enc.positions[0]));
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    } else if (enc.preset == FG_BALANCED) {
        entropy_encode<false><<<count, 128, 0, enc.stream>>>(enc.input, size, enc.scratch, enc.lengths,
                                                             enc.entropy, enc.flags, nullptr, nullptr, nullptr);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, compact_begin)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaMemsetAsync(enc.lengths + count, 0, sizeof(unsigned), enc.stream)) != cudaSuccess ||
        (err = cub::DeviceScan::ExclusiveSum(enc.scan, enc.scan_size, enc.lengths,
                                            enc.offsets, count + 1, enc.stream)) != cudaSuccess)
        return fail(err);
    pack<<<count, 128, 0, enc.stream>>>(enc.input, size, tile, enc.scratch,
                                       enc.lengths, enc.offsets, enc.packed, enc.entropy, enc.flags,
                                       enc.preset == FG_HIGH);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
    if ((err = mark(enc, size_begin)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaMemcpyAsync(enc.host, enc.offsets + count, sizeof(unsigned),
                               cudaMemcpyDeviceToHost, enc.stream)) != cudaSuccess)
        return fail(err);
#ifdef FG_BENCHMARK
    if ((err = mark(enc, size_end)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
    unsigned total;
    std::memcpy(&total, enc.host, sizeof(total));
    if (total > capacity) return FG_NO_SPACE;
#ifdef FG_BENCHMARK
    if ((err = mark(enc, download_begin)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaMemcpyAsync(enc.host, enc.packed, total, cudaMemcpyDeviceToHost,
                               enc.stream)) != cudaSuccess)
        return fail(err);
#ifdef FG_BENCHMARK
    if ((err = mark(enc, download_end)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
    if (enc.metrics) {
        auto &m = *enc.metrics;
        if ((err = accumulate(enc, directory_begin, compact_begin, m.encode_ms)) != cudaSuccess ||
            (err = accumulate(enc, compact_begin, size_begin, m.compact_ms)) != cudaSuccess ||
            (err = accumulate(enc, upload_begin, directory_begin, m.upload_ms)) != cudaSuccess ||
            (err = accumulate(enc, directory_begin, lz_begin, m.directory_ms)) != cudaSuccess ||
            (err = accumulate(enc, lz_begin, entropy_begin, m.lz_ms)) != cudaSuccess ||
            (err = accumulate(enc, entropy_begin, compact_begin, m.entropy_ms)) != cudaSuccess ||
            (err = accumulate(enc, size_begin, size_end, m.download_ms)) != cudaSuccess ||
            (err = accumulate(enc, download_begin, download_end, m.download_ms)) != cudaSuccess)
            return fail(err);
        if (enc.preset == FG_HIGH &&
            ((err = accumulate(enc, directory_begin, sort_begin, m.keys_ms)) != cudaSuccess ||
             (err = accumulate(enc, sort_begin, verify_begin, m.sort_ms)) != cudaSuccess ||
             (err = accumulate(enc, verify_begin, lz_begin, m.verify_ms)) != cudaSuccess))
            return fail(err);
#ifdef FG_FRONTIER_PARSER
        if (enc.preset == FG_HIGH &&
            ((err = accumulate(enc, lz_begin, price_begin, m.prep_ms)) != cudaSuccess ||
             (err = accumulate(enc, price_begin, emit_begin, m.price_ms)) != cudaSuccess ||
             (err = accumulate(enc, emit_begin, entropy_begin, m.emit_ms)) != cudaSuccess))
            return fail(err);
#endif
        const size_t records = enc.tiles * record;
        const size_t input = enc.tiles * tile;
        enc.metrics->pinned_bytes = input + records;
        enc.metrics->device_bytes = 3 * input + records + 8 * (enc.tiles + 1) + enc.scan_size;
        if (enc.entropy) enc.metrics->device_bytes += input + enc.tiles;
        if (enc.sort) enc.metrics->device_bytes += input * 4 * sizeof(unsigned) + enc.sort_size;
        if (enc.prepared) enc.metrics->device_bytes += input * sizeof(PreparedMatches);
        if (enc.split) enc.metrics->device_bytes += input;
    }
#endif
    // A stream writer can consume this staging buffer before the next encode.
    if (borrowed) *borrowed = enc.host;
    else std::memcpy(dst, enc.host, total);
    *written = total;
    return FG_OK;
}
