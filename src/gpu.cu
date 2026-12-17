#include "internal.h"
#include "v16_format.h"
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#ifdef FG_ADAPTIVE_ENTROPY
#include <cub/block/block_scan.cuh>
#include <cuda/atomic>
#endif
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <cstring>
#include <mutex>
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
    CUcontext context = nullptr;
    fg_preset preset = FG_FAST;
    cudaStream_t stream = nullptr;
    cudaEvent_t archive_ready = nullptr;
    bool device_only = false;
    byte *arena = nullptr;
    size_t arena_bytes = 0;
    byte *input = nullptr, *scratch = nullptr, *packed = nullptr, *host = nullptr;
    byte *entropy = nullptr, *flags = nullptr, *split = nullptr;
    uint16_t *local = nullptr;
    unsigned *lengths = nullptr, *offsets = nullptr, *bcj_adler = nullptr;
    unsigned *keys[2]{}, *positions[2]{};
#ifdef FG_CONTENT_ANCHORS
    uint2 *prepared = nullptr;
#else
    PreparedMatches *prepared = nullptr;
#endif
    void *sort = nullptr;
    size_t sort_size = 0;
    unsigned tiles = 0;
#ifdef FG_BWT
    fbw::Encoder *hybrid = nullptr;
#endif
#ifdef FG_BENCHMARK
    gpu_metrics metrics{};
    bool measuring = false;
    cudaEvent_t marks[timing_points]{};
#endif

    void release_buffers() {
        if (arena) cudaFree(arena);
        if (host) cudaFreeHost(host);
        arena = host = nullptr;
        arena_bytes = 0;
        input = scratch = packed = entropy = flags = split = nullptr;
        local = nullptr;
        lengths = offsets = nullptr;
        keys[0] = keys[1] = positions[0] = positions[1] = nullptr;
        prepared = nullptr;
        sort = nullptr;
        sort_size = 0;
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

#ifndef FG_CONTENT_ANCHORS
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
#endif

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

#ifndef FG_CONTENT_ANCHORS
__device__ unsigned pack_match(Match m) {
    return (m.length << distance_bits) | m.distance;
}
#endif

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

[[maybe_unused]] __device__ void emit(const byte *input, unsigned start, unsigned raw, byte *scratch,
                     unsigned &record_bytes,
                     const PreparedMatches *prepared) {
    const byte *src = input + start;
    byte *dst = scratch + start, *out = dst;
    unsigned anchor = 0, at = 0;
    recent_distances recent;
    record_bytes = raw + record;
    while (at + 4 <= raw) {
        Match best = find_prepared(input, start, raw, at, prepared[start + at], recent);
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
        recent.use(best.distance);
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

// Use one warp to find the first profitable match, preserving greedy order.
// Within a 16 KiB tile a distance costs one or two bytes. Four matching
// bytes therefore suffice for near offsets, five for all others.
__device__ void emit_warp(const byte *src, unsigned raw, byte *dst,
                          unsigned &bytes, const uint16_t *candidates) {
    const unsigned lane = threadIdx.x & 31u;
    constexpr unsigned mask = 0xffffffff;
    if (!lane) bytes = raw + record;
    unsigned at = 0, anchor = 0, used = 0;
    while (at + 4 <= raw) {
        const unsigned pos = at + lane;
        const unsigned prior = pos + 4 <= raw ? candidates[pos] : 0;
        unsigned distance = pos + 1 - prior;
        bool hit = prior && load4(src + pos) == load4(src + prior - 1);
        if (hit && distance >= 128)
            hit = pos + 4 < raw && src[pos + 4] == src[prior + 3];
        const unsigned hits = __ballot_sync(mask, hit);
        if (!hits) {
            at += 32;
            continue;
        }
        const unsigned first = __ffs(hits) - 1;
        at += first;
        distance = __shfl_sync(mask, distance, first);
        unsigned length = 0;
        if (!lane) length = 4 + match(src, at + 4, at + 4 - distance, raw);
        length = __shfl_sync(mask, length, 0);
        const unsigned literals = at - anchor;
        const unsigned body = used + varsize(literals);
        const unsigned end = body + literals + varsize(length - 4) + varsize(distance);
        if (end >= raw) return;
        if (!lane) {
            byte *out = dst + used;
            putvar(out, literals);
            out += literals;
            putvar(out, length - 4);
            putvar(out, distance);
        }
        for (unsigned i = lane; i < literals; i += 32) dst[body + i] = src[anchor + i];
        used = end;
        at += length;
        anchor = at;
    }
    if (anchor != raw) {
        const unsigned literals = raw - anchor;
        const unsigned body = used + varsize(literals);
        if (body + literals >= raw) return;
        if (!lane) {
            byte *out = dst + used;
            putvar(out, literals);
        }
        for (unsigned i = lane; i < literals; i += 32) dst[body + i] = src[anchor + i];
        used = body + literals;
    }
    if (!lane) bytes = used + record;
}

template<unsigned Log, unsigned Tile>
__device__ __forceinline__ void fast_lz_tile(const byte *src, unsigned raw, byte *dst, unsigned *records) {
    const unsigned tile = blockIdx.x;
    constexpr unsigned slots = 1u << Log;
    static_assert(Tile <= 16384u, "16-bit table assumes 16 KiB tile");
    static_assert((slots * sizeof(uint16_t)) % sizeof(uint4) == 0u);
    alignas(16) __shared__ uint16_t table[slots];

    const unsigned lane = threadIdx.x;
    if (!lane) records[tile] = raw + record;
    if (raw < 4u) return;

    auto *const t4 = reinterpret_cast<uint4 *>(table);
    constexpr unsigned vecs = (slots * sizeof(uint16_t)) / sizeof(uint4);
    for (unsigned i = lane; i < vecs; i += 32u) t4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();

    const unsigned limit = raw - (raw >> 6);
    constexpr unsigned mask = 0xffffffffu;
    unsigned at = 0u, anchor = 0u, used = 0u;

    while (at + 4u <= raw) {
        const unsigned pos = at + lane;
        const bool valid = pos + 4u <= raw;
        const unsigned vmask = __ballot_sync(mask, valid);

        const unsigned base4 = at & ~3u;
        const unsigned skew = at & 3u;
        unsigned rw = 0u;
        if (lane < 10u) {
            const unsigned off = base4 + (lane << 2);
            if (off + 4u <= raw) {
                rw = __ldg(reinterpret_cast<const unsigned *>(src) + (off >> 2));
            } else if (off < raw) {
                for (unsigned b = 0u; b < 4u && off + b < raw; ++b)
                    rw |= unsigned(__ldg(src + off + b)) << (b << 3);
            }
        }
        const unsigned rel = lane + skew;
        const unsigned widx = rel >> 2;
        const unsigned bsh = (rel & 3u) << 3;
        const unsigned r0 = __shfl_sync(mask, rw, int(widx));
        const unsigned r1 = __shfl_sync(mask, rw, int(widx + 1u));
        const unsigned word = bsh ? __funnelshift_r(r0, r1, bsh) : r0;

        unsigned hash = 0u, prior = 0u;
        bool hit = false;
        if (valid) {
            hash = (word * 2654435761u) >> (32u - Log);
            const unsigned peers = __match_any_sync(vmask, word);
            const unsigned earlier = peers & ((1u << lane) - 1u);
            if (earlier) {
                prior = at + (32u - unsigned(__clz(earlier)));
                hit = true;
            } else {
                prior = table[hash];
                if (prior) {
                    const unsigned dist = pos + 1u - prior;
                    hit = (load4(src + prior - 1u) == word);
                    if (hit && dist >= 128u)
                        hit = (pos + 4u < raw) && (__ldg(src + pos + 4u) == __ldg(src + prior + 3u));
                }
            }
        }

        const unsigned hits = __ballot_sync(mask, hit);
        __syncwarp();
        if (!hits) {
            if (valid) {
                const unsigned hpeers = __match_any_sync(vmask, hash);
                if (lane == 31u - unsigned(__clz(hpeers)))
                    table[hash] = uint16_t(pos + 1u);
            }
            __syncwarp();
            at += 32u;
            const unsigned lits = at - anchor;
            if (used + varsize(lits) + lits >= limit) return;
            continue;
        }

        // Reuse verified candidates until a match covers the rest of the window.
        // The dictionary is published once, after all candidates have read it.
        unsigned pending = hits;
        unsigned updates = 0u;
        unsigned next = at;
        while (pending) {
            const unsigned first = unsigned(__ffs(pending) - 1);
            const unsigned mpos = at + first;
            const unsigned distance = __shfl_sync(mask, pos + 1u - prior, int(first));
            const unsigned msrc = mpos - distance;
            const unsigned max_len = raw - mpos;
            unsigned length = 4u;
            while (length < max_len) {
                const unsigned off = length + lane;
                const bool in = off < max_len;
                const bool eq = in && (__ldg(src + mpos + off) == __ldg(src + msrc + off));
                const unsigned neq = __ballot_sync(mask, in && !eq);
                if (neq) {
                    length += unsigned(__ffs(neq) - 1);
                    break;
                }
                length = min(max_len, length + 32u);
            }

            const unsigned literals = mpos - anchor;
            const unsigned body = used + varsize(literals);
            const unsigned end_used = body + literals + varsize(length - 4u) + varsize(distance);
            if (end_used >= limit) return;
            if (!lane) {
                byte *out = dst + used;
                putvar(out, literals);
                out += literals;
                putvar(out, length - 4u);
                putvar(out, distance);
            }
            for (unsigned i = lane; i < literals; i += 32u) dst[body + i] = src[anchor + i];
            used = end_used;

            // Publish literal positions and match starts, in probe order.
            const unsigned through_start = mask >> (31u - first);
            updates |= through_start & (mask << (next - at));
            next = mpos + length;
            anchor = next;
            pending &= next - at < 32u ? mask << (next - at) : 0u;
        }

        const bool upd = (updates & (1u << lane)) != 0u;
        if (upd) {
            const unsigned hpeers = __match_any_sync(updates, hash);
            if (lane == 31u - unsigned(__clz(hpeers)))
                table[hash] = uint16_t(pos + 1u);
        }
        __syncwarp();
        // Probe from the last match end to catch candidates in the trailing suffix.
        at = next;
    }

    if (anchor != raw) {
        const unsigned literals = raw - anchor;
        const unsigned body = used + varsize(literals);
        if (body + literals >= limit) return;
        if (!lane) {
            byte *out = dst + used;
            putvar(out, literals);
        }
        for (unsigned i = lane; i < literals; i += 32u) dst[body + i] = src[anchor + i];
        used = body + literals;
    }
    if (!lane) records[tile] = used + record;
}

template<unsigned Log, unsigned Tile>
__global__ void fast_lz_warp(const byte *input, unsigned size, byte *scratch, unsigned *records) {
    const unsigned start = blockIdx.x * Tile;
    if (start < size)
        fast_lz_tile<Log, Tile>(input + start, min(Tile, size - start), scratch + start, records);
}

__global__ void fast_lz_warp_coalesced(const byte *input, const FastBatchTile *tiles,
                                       byte *scratch, unsigned *records) {
    const auto tile = tiles[blockIdx.x];
    fast_lz_tile<12, max_tile>(input + tile.src_off, tile.raw_len, scratch + tile.dst_off, records);
}

template<unsigned Log, unsigned Tile>
__global__ void find_local(const byte *input, unsigned size, uint16_t *output) {
    const unsigned tile = blockIdx.x, start = tile * Tile;
    constexpr unsigned slots = 1 << Log;
    __shared__ unsigned table[slots];
    auto *candidates = output + start;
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
    static_assert(Tile <= 16384, "Warp prefix test assumes at most two distance bytes");
}

template<unsigned Tile>
__global__ void emit_local(const byte *input, unsigned size, byte *scratch,
                           unsigned *records, const uint16_t *candidates) {
    const unsigned tile = blockIdx.x, start = tile * Tile;
    if (start < size)
        emit_warp(input + start, min(Tile, size - start), scratch + start, records[tile], candidates + start);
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
    unsigned i = lane;
    for (; i + 32u < count; i += 64u) {
        const byte v0 = source[i];
        const byte v1 = source[i + 32u];
        tokens[i] = v0;
        flat[i] = v0;
        tokens[i + 32u] = v1;
        flat[i + 32u] = v1;
    }
    if (i < count) {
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

#ifdef FG_FRONTIER_PARSER
#ifdef FG_CONTENT_ANCHORS
__device__ unsigned cover_warp_or(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_or_sync(0xffffffffu, value);
#else
#pragma unroll
    for (unsigned stride = 16; stride; stride >>= 1)
        value |= __shfl_xor_sync(0xffffffffu, value, stride);
    return value;
#endif
}
#endif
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
        if (lane == 0) emit(input, start, raw, scratch, records[tile], prepared);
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

__device__ unsigned model_max(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffu, value);
#else
#pragma unroll
    for (unsigned stride = 16; stride; stride >>= 1)
        value = max(value, __shfl_xor_sync(0xffffffffu, value, stride));
    return value;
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

constexpr unsigned ans_table_entries = 256 + 3 * 64;

struct AnsTile {
    uint2 codes[ans_table_entries];
    unsigned literals, control_offset, count, side_bits;
};

template<bool Packed>
__device__ __forceinline__ unsigned ans_frequency(unsigned entry) {
    return Packed ? entry & 0xffffu : entry;
}

template<bool Packed>
__device__ __forceinline__ unsigned ans_write_header(
    byte *dst, unsigned payload, bool split, unsigned count, unsigned literals, unsigned side_bits,
    const unsigned *frequencies, const unsigned *lengths, unsigned *offsets) {
    unsigned total = (split ? 8 + 56 : 2) + ans_lanes * 2;
    const unsigned entries = split ? ans_table_entries : 256;
    for (unsigned i = 0; i < entries; ++i) {
        const unsigned f = ans_frequency<Packed>(frequencies[i]);
        if (!split || f) total += varsize(f);
    }
    for (unsigned i = 0; i < ans_lanes; ++i) {
        offsets[i] = total;
        total += lengths[i];
    }
    if (split) total += (side_bits + 7) / 8;
    if (total >= payload) return total;

    put16(dst, count);
    byte *fields = dst + 2;
    if (split) {
        put16(fields, literals);
        put32(fields + 2, side_bits);
        fields += 6;
    }
    for (unsigned model = 0; model < (split ? 4u : 1u); ++model) {
        const unsigned alphabet = model ? 64 : 256, offset = model_base(model);
        byte *bitmap = fields;
        if (split)
            for (unsigned i = 0; i < alphabet / 8; ++i) *fields++ = 0;
        for (unsigned i = 0; i < alphabet; ++i) {
            const unsigned f = ans_frequency<Packed>(frequencies[offset + i]);
            if (split && f) bitmap[i / 8] |= byte(1u << (i % 8));
            if (!split || f) putvar(fields, f);
        }
    }
    for (unsigned i = 0; i < ans_lanes; ++i) put16(fields + 2 * i, lengths[i]);
    return total;
}

template<bool Slots, bool PrepareOnly = false, bool EarlyResident = false>
__global__ void entropy_encode(const byte *input, unsigned size, const byte *scratch,
                               unsigned *records, byte *encoded, byte *flags, byte *partitioned,
                               byte *side_buffer, const SplitInfo *split_info,
                               AnsTile *ans_tiles, const unsigned *reserved = nullptr) {
    constexpr unsigned threads = 128;
    const unsigned t = threadIdx.x;
    if (t == 0) flags[blockIdx.x] = 0;
    if constexpr (EarlyResident) {
        if (reserved[blockIdx.x]) return;
    }
    const unsigned base = blockIdx.x * max_tile;
    const unsigned raw = min(max_tile, size - base);
    const unsigned payload = records[blockIdx.x] - record;
    const bool split = Slots && raw != payload;
    if (payload <= (split ? 8 + 56 : 2 + 256) + ans_lanes * 6) return;
    const byte *src = (raw == payload ? input : scratch) + base;
    constexpr unsigned entries = Slots ? ans_table_entries : 256;
    __shared__ unsigned hist[4][256], start[entries], freq[entries];
    __shared__ unsigned nliterals, symbol_count, control_offset, side_bits;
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
        constexpr unsigned mask = 0xffffffffu;
        const unsigned alphabet = model ? 64 : 256;
        const unsigned offset = model_base(model);
        unsigned length = 0, different = 0, peak = 0;
        for (unsigned i = lane; i < alphabet; i += 32) {
            unsigned count = hist[model][i];
            if (!split) count += hist[1][i] + hist[2][i] + hist[3][i];
            hist[model][i] = count;
            length += count;
            different += count != 0;
            // Prefer the first symbol when two counts tie.
            peak = max(peak, (count << 8) | (255u - i));
        }
        length = model_sum(length);
        different = model_sum(different);
        const unsigned dominant = 255u - (model_max(peak) & 255u);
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
            unsigned inclusive = normalized;
            for (unsigned delta = 1; delta < 32; delta *= 2) {
                const unsigned previous = __shfl_up_sync(mask, inclusive, delta);
                if (lane >= delta) inclusive += previous;
            }
            start[offset + i] = base + inclusive - normalized;
            base += __shfl_sync(mask, inclusive, 31);
        }
    }
    __syncthreads();
    const unsigned used_entries = split ? entries : 256;
    if constexpr (PrepareOnly) {
        auto &tile = ans_tiles[blockIdx.x];
        if (t == 0) {
            tile.count = count;
            tile.literals = split ? nliterals : 0;
            tile.control_offset = split ? control_offset : 0;
            tile.side_bits = split ? side_bits : 0;
        }
        for (unsigned i = t; i < used_entries; i += threads) {
            const unsigned reciprocal = freq[i] > 1 ? unsigned((1ull << 32) / freq[i]) : 0;
            tile.codes[i] = make_uint2(freq[i] | (start[i] << 16), reciprocal);
        }
    } else {
        constexpr unsigned lane_capacity = 2 * (max_tile / ans_lanes) + 4;
        __shared__ unsigned reciprocal[entries], lengths[ans_lanes], offsets[ans_lanes];
        __shared__ byte streams[ans_lanes][lane_capacity];
        __shared__ unsigned total;
        for (unsigned i = t; i < used_entries; i += threads)
            reciprocal[i] = freq[i] > 1 ? unsigned((1ull << 32) / freq[i]) : 0;
        __syncthreads();
        if (t < ans_lanes) {
            byte *const endp = streams[t] + lane_capacity;
            byte *out = endp;
            unsigned state = ans_lower;
            const unsigned first = t * count / ans_lanes;
            const auto symbol_index = [&](unsigned j) {
                const unsigned model = split ? model_at(j, count, nliterals) : 0;
                return model_base(model) + src[j + (model ? control_offset : 0)];
            };
            const auto write_symbol = [&](unsigned f, unsigned inverse, unsigned start_value) {
                const unsigned limit = ((ans_lower >> ans_bits) << 8) * f;
                while (state >= limit) {
                    *--out = byte(state);
                    state >>= 8;
                }
                // The floor reciprocal underestimates the quotient by at most one.
                unsigned q = f == 1 ? state : __umulhi(state, inverse);
                unsigned remainder = state - q * f;
                if (remainder >= f) { ++q; remainder -= f; }
                state = (q << ans_bits) + remainder + start_value;
            };
            unsigned j = (t + 1) * count / ans_lanes;
            if constexpr (EarlyResident) {
                constexpr unsigned lookahead = 4;
                while (j - first >= lookahead) {
                    unsigned indices[lookahead];
                    #pragma unroll
                    for (unsigned i = 0; i < lookahead; ++i)
                        indices[i] = symbol_index(j - i - 1);
                    unsigned frequencies[lookahead], inverses[lookahead], starts[lookahead];
                    #pragma unroll
                    for (unsigned i = 0; i < lookahead; ++i) {
                        frequencies[i] = freq[indices[i]];
                        inverses[i] = reciprocal[indices[i]];
                        starts[i] = start[indices[i]];
                    }
                    #pragma unroll
                    for (unsigned i = 0; i < lookahead; ++i)
                        write_symbol(frequencies[i], inverses[i], starts[i]);
                    j -= lookahead;
                }
            }
            while (j > first) {
                const unsigned index = symbol_index(--j);
                write_symbol(freq[index], reciprocal[index], start[index]);
            }
            out -= 4;
            put32(out, state);
            lengths[t] = unsigned(endp - out);
        }
        __syncthreads();
        byte *dst = encoded + base;
        if (t == 0) {
            total = ans_write_header<false>(dst, payload, split, count, split ? nliterals : 0,
                                            split ? side_bits : 0, freq, lengths, offsets);
            if (total < payload) {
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
}


#ifdef FG_ADAPTIVE_ENTROPY
#include "adaptive_entropy.cuh"
#endif
#ifdef FG_RESIDENT_SHARED_RANS
#include "resident_shared_rans.cuh"
#ifdef FG_CONTENT_ANCHORS
#include "v16_encoder.cuh"
#endif
#endif

template<bool device_output>
__global__ void pack(const byte *input, unsigned size, unsigned tile_size,
                     const byte *scratch, const unsigned *records,
                     const unsigned *offsets, byte *packed,
                     const size_t *archive_cursor,
                     const byte *encoded, const byte *flags, bool long_history, bool compact_raw
#ifdef FG_RESIDENT_SHARED_RANS
                     , resident_rans::Workspace work
#endif
                     ) {
    const unsigned start = blockIdx.x * tile_size;
    const unsigned raw = min(tile_size, size - start);
    const unsigned payload = records[blockIdx.x] - record;
    const byte *src = input + start;
    if constexpr (device_output) {
        if (archive_cursor) packed += *archive_cursor;
    }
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
#ifdef FG_RESIDENT_SHARED_RANS
    if (mode & resident_rans::shared_mode) {
        const auto &group = work.groups[blockIdx.x / resident_rans::grouped_tiles];
        const unsigned metadata = (mode & resident_rans::install_mode) ? group.header_bytes : 0u;
        for (unsigned i = threadIdx.x; i < metadata; i += blockDim.x)
            dst[record + i] = group.header[i];
        const unsigned stripe = threadIdx.x / 32u;
        const unsigned lane = threadIdx.x % 32u;
        const auto &stripes = work.tiles[blockIdx.x].stripe_bytes;
        unsigned offset = resident_rans::stripe_header;
        for (unsigned j = 0; j < stripe; ++j) offset += stripes[j];
        const unsigned length = stripes[stripe];
        byte *const data = dst + record + metadata;
        if (stripe + 1u < resident_rans::stripes && lane == 0u) {
            data[2u * stripe] = byte(length);
            data[2u * stripe + 1u] = byte(length >> 8u);
        }
        const byte *const stream = work.streams + start * resident_rans::stripes +
                                   raw * (stripe + 1u) - length;
        for (unsigned i = lane; i < length; i += 32u) data[offset + i] = stream[i];
    } else
#endif
    if (!compact_raw || payload != raw) {
        for (unsigned i = threadIdx.x; i < payload; i += blockDim.x)
            dst[record + i] = body[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        a = 1; b = raw;
        for (unsigned i = 0; i < 4; ++i) {
            a += sums[i];
            b += weights[i];
        }
        put32(dst, raw);
        const bool linked = long_history && blockIdx.x % group_tiles != 0;
        unsigned coding_flags = (entropy ? entropy_flag : 0u) | (long_history ? repeat_flag : 0u) |
                                ((mode & 2) ? split_flag : 0u) | ((mode & 4) ? slot_flag : 0u);
#ifdef FG_RESIDENT_SHARED_RANS
        if (mode & resident_rans::shared_mode)
            coding_flags = shared_rans_flag | ((mode & resident_rans::install_mode) ? shared_rans_install_flag : 0u);
#endif
        put32(dst + 4, payload | (linked ? linked_flag : 0u) | coding_flags);
        put32(dst + 8, ((b % 65521) << 16) | (a % 65521));
    }
}

__device__ unsigned transfer_length(const unsigned *lengths, unsigned count, unsigned index,
                                    unsigned compact_raw_size) {
    if (index >= count) return 0u;
    const unsigned length = lengths[index];
    if (compact_raw_size &&
        length == record + min(max_tile, compact_raw_size - index * max_tile))
        return record;
    return length;
}

__global__ void scan_record_offsets(const unsigned *lengths, unsigned *offsets, unsigned count,
                                    unsigned compact_raw_size = 0u) {
    static_assert(batch / min_tile <= 1024u);
    const unsigned tid = threadIdx.x; // 256 threads, 4 elements per thread -> up to 1024 tiles
    const unsigned base = tid * 4u;
    const unsigned v0 = transfer_length(lengths, count, base + 0u, compact_raw_size);
    const unsigned v1 = transfer_length(lengths, count, base + 1u, compact_raw_size);
    const unsigned v2 = transfer_length(lengths, count, base + 2u, compact_raw_size);
    const unsigned v3 = transfer_length(lengths, count, base + 3u, compact_raw_size);
    const unsigned sum4 = v0 + v1 + v2 + v3;

    unsigned w = sum4;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    #pragma unroll
    for (unsigned d = 1u; d < 32u; d <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, w, d);
        if (lane >= d) w += other;
    }
    __shared__ unsigned warp_totals[8];
    if (lane == 31u) warp_totals[warp] = w;
    __syncthreads();

    if (warp == 0u) {
        unsigned wt = (lane < 8u) ? warp_totals[lane] : 0u;
        #pragma unroll
        for (unsigned d = 1u; d < 8u; d <<= 1) {
            const unsigned other = __shfl_up_sync(0xffffffffu, wt, d);
            if (lane >= d) wt += other;
        }
        if (lane < 8u) warp_totals[lane] = wt;
    }
    __syncthreads();

    const unsigned warp_base = warp ? warp_totals[warp - 1u] : 0u;
    const unsigned thread_base = warp_base + w - sum4;
    if (base + 0u < count) offsets[base + 0u] = thread_base;
    if (base + 1u < count) offsets[base + 1u] = thread_base + v0;
    if (base + 2u < count) offsets[base + 2u] = thread_base + v0 + v1;
    if (base + 3u < count) offsets[base + 3u] = thread_base + v0 + v1 + v2;
    if (tid == 0u) offsets[count] = warp_totals[7];
}

constexpr bool is_v16_preset(fg_preset preset) {
#if defined(FG_RESIDENT_SHARED_RANS) && defined(FG_CONTENT_ANCHORS)
    return preset == FG_HIGH || preset == FG_BALANCED;
#else
    return preset == FG_HIGH;
#endif
}

constexpr unsigned gpu_tile_size(fg_preset) {
    return max_tile;
}

cudaError_t sort_workspace_size(GpuEncoder &enc, unsigned input) {
#ifdef FG_CONTENT_ANCHORS
    const unsigned sort_items = enc.preset == FG_HIGH ? cover_count_dense(input)
                                                      : cover_count(input);
#else
    const unsigned sort_items = input;
#endif
    struct CacheEntry {
        int device = -1;
        unsigned items = 0;
        size_t bytes = 0;
    };
    static std::mutex cache_mutex;
    static CacheEntry cache;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (cache.device == enc.device && cache.items == sort_items && cache.bytes) {
            enc.sort_size = cache.bytes;
            return cudaSuccess;
        }
    }
    cub::DoubleBuffer<unsigned> keys(nullptr, nullptr);
    cub::DoubleBuffer<unsigned> positions(nullptr, nullptr);
    size_t bytes = 0;
    const auto err = cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, positions,
                                                     int(sort_items), 0, key_bits, enc.stream);
    if (err != cudaSuccess) return err;
    enc.sort_size = bytes;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cache = {enc.device, sort_items, bytes};
    }
    return cudaSuccess;
}

cudaError_t find_sorted_matches(GpuEncoder &enc, const byte *input, unsigned size) {
#ifdef FG_CONTENT_ANCHORS
    const bool dense = enc.preset == FG_HIGH;
    const unsigned num_keys = dense ? cover_count_dense(size) : cover_count(size);
    if (!num_keys) {
#ifdef FG_BENCHMARK
        const auto err = mark(enc, sort_begin);
        return err == cudaSuccess ? mark(enc, verify_begin) : err;
#else
        return cudaSuccess;
#endif
    }
    const unsigned pair_count = dense ? cover_count_dense(size) : num_keys;
    // Keep the selected offsets beyond both possible radix outputs through pricing.
    auto *offsets = reinterpret_cast<byte *>(enc.positions[1] + num_keys);
    constexpr unsigned threads = 256u;
    const unsigned blocks = (num_keys + threads - 1u) / threads;
    if (dense) {
        build_keys_cover<true><<<blocks, threads, 0, enc.stream>>>(input, size, num_keys,
                                                                   enc.keys[0], enc.positions[0], offsets);
    } else {
        build_keys_cover<false><<<blocks, threads, 0, enc.stream>>>(input, size, num_keys,
                                                                    enc.keys[0], enc.positions[0], offsets);
    }
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
#ifdef FG_BENCHMARK
    if ((err = mark(enc, sort_begin)) != cudaSuccess) return err;
#endif
    cub::DoubleBuffer<unsigned> keys(enc.keys[0], enc.keys[1]);
    cub::DoubleBuffer<unsigned> positions(enc.positions[0], enc.positions[1]);
    size_t workspace = enc.sort_size;
    err = cub::DeviceRadixSort::SortPairs(enc.sort, workspace, keys, positions, int(num_keys),
                                          0, key_bits, enc.stream);
    if (err != cudaSuccess) return err;
#ifdef FG_BENCHMARK
    if ((err = mark(enc, verify_begin)) != cudaSuccess) return err;
#endif
    err = cudaMemsetAsync(enc.prepared, 0, size_t(pair_count) * sizeof(uint2), enc.stream);
    if (err != cudaSuccess) return err;
    if (dense) {
        sorted_matches_staged_cover<true><<<(num_keys + verify_ranks - 1u) / verify_ranks, verify_threads,
                                            0, enc.stream>>>(
            input, size, num_keys, keys.Current(), positions.Current(), enc.prepared, offsets);
    } else {
        sorted_matches_staged_cover<false><<<(num_keys + verify_ranks - 1u) / verify_ranks, verify_threads,
                                             0, enc.stream>>>(
            input, size, num_keys, keys.Current(), positions.Current(), enc.prepared, offsets);
    }
    return cudaGetLastError();
#else
    constexpr unsigned threads = 256;
    const unsigned blocks = (size + threads - 1) / threads;
    build_keys<<<blocks, threads, 0, enc.stream>>>(input, size, enc.keys[0], enc.positions[0]);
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
        input, size, keys.Current(), positions.Current(), enc.prepared);
#else
    sorted_matches<<<(size + verify_ranks - 1) / verify_ranks, verify_threads, 0, enc.stream>>>(
        input, size, keys.Current(), positions.Current(), enc.prepared);
#endif
    return cudaGetLastError();
#endif
}

size_t layout_buffers(GpuEncoder &enc, unsigned count) {
    const unsigned input = count * gpu_tile_size(enc.preset);
    const unsigned output = input + count * record;
    size_t bytes = 0;
    const auto take = [&](size_t size) -> byte * {
        constexpr size_t alignment = 256;
        const size_t begin = (bytes + alignment - 1) & ~(alignment - 1);
        bytes = begin + size;
        return enc.arena ? enc.arena + begin : nullptr;
    };
    const bool ranked = is_v16_preset(enc.preset);
#if defined(FG_RESIDENT_SHARED_RANS) && defined(FG_CONTENT_ANCHORS)
    constexpr bool reuse_ranked = true;
#else
    constexpr bool reuse_ranked = false;
#endif
    if (!enc.device_only || ranked) enc.input = take(input);
    if (!ranked || !reuse_ranked) enc.scratch = take(input);
    if (!ranked) {
        // The stream finishes reading positions before entropy coding and packing.
        // Those two outputs must coexist, but can share the dead position storage.
        const unsigned entropy = enc.preset == FG_BALANCED ? input : 0u;
        const unsigned packed = enc.device_only ? 0u : output;
        const size_t local_bytes = enc.preset == FG_FAST ? 0u : size_t(input) * sizeof(uint16_t);
        auto *workspace = take(std::max(local_bytes, size_t(entropy) + packed));
        enc.local = reinterpret_cast<uint16_t *>(workspace);
        if (entropy) enc.entropy = workspace;
        if (packed && workspace) enc.packed = workspace + entropy;
    } else if (!reuse_ranked) {
        if (!enc.device_only) enc.packed = take(output);
        enc.entropy = take(input);
    }
    if (enc.preset != FG_FAST) enc.flags = take(count);
    if (ranked) {
#if defined(FG_RESIDENT_SHARED_RANS) && defined(FG_CONTENT_ANCHORS)
        const size_t full = size_t(input) * sizeof(unsigned);
        const bool dense = enc.preset == FG_HIGH;
        const size_t keys_count = size_t(dense ? cover_count_dense(input) : cover_count(input));
        const size_t pair_count = size_t(dense ? cover_count_dense(input) : cover_count(input));
        const size_t sorted = keys_count * sizeof(unsigned);
        const size_t prices = size_t(count) * WavefrontScratch::words_per_tile * sizeof(unsigned);
        const size_t route_keys = size_t(std::clamp(input >> 4, 1u << 13, 1u << 19)) * sizeof(unsigned);
        const unsigned num_sb = (count + superblock_tiles - 1u) / superblock_tiles;
        const size_t route_stats = ae::make_workspace(nullptr, count, num_sb).bytes;
        const size_t ranked_symbols = size_t(count) * sizeof(SplitInfo) + size_t(input) * sizeof(uint16_t);
        const size_t tile_streams = size_t(input) * 2u;
        const size_t high_sequences = dense ? v16_enc::Workspace::sequence_bytes<true>(count) : 0u;
        const size_t position_sequences = dense ? high_sequences
            : 2u * v16_enc::Workspace::sequence_bytes<false>(count);
        // High moves assembled sequences into keys[0] once tile emission
        // finishes reading pricing scratch. Balanced fits both in positions[0].
        enc.scratch = take(std::max({sorted, prices, route_keys, tile_streams, high_sequences,
                                     resident_rans::Workspace::metadata_bytes(count)}));
        enc.entropy = enc.scratch ? enc.scratch + input : nullptr;
        enc.keys[0] = reinterpret_cast<unsigned *>(enc.scratch);
        enc.positions[0] = reinterpret_cast<unsigned *>(
            take(std::max({sorted, route_stats, ranked_symbols, position_sequences})));
        // Pricing writes one decision per byte. Positions alternate between
        // radix output, the route's anchor list, and route-specific staging.
        enc.keys[1] = reinterpret_cast<unsigned *>(take(full));
        const size_t anchor_list = size_t(ae::route_anchor_capacity(input)) * sizeof(uint2);
        size_t stage = input;
#ifdef FG_STRUCTURED_ENTROPY
        stage = std::max(stage, sppe::stage_buffer_bytes(input));
#endif
        const size_t positions_and_offsets = sorted + pair_count;
        enc.positions[1] = reinterpret_cast<unsigned *>(
            take(std::max({positions_and_offsets, anchor_list, stage,
                           v16_enc::Workspace::meta_bytes(count)})));
        // Ranked batches use this range for radix sort, then predecessors
        // through pricing, then tile streams through histogram assembly.
        // The adaptive route uses it through hot-local entropy coding.
        // Packing starts after those consumers on the same stream.
        const size_t matches = pair_count * sizeof(uint2);
        auto *const rank_scratch = take(std::max({matches, enc.sort_size, tile_streams,
                                                  size_t(enc.device_only ? input : output)}));
        enc.prepared = reinterpret_cast<uint2 *>(rank_scratch);
        enc.sort = rank_scratch;
        enc.split = rank_scratch;
        if (!enc.device_only) enc.packed = rank_scratch;
#else
        for (unsigned i = 0; i < 2; ++i) {
            enc.keys[i] = reinterpret_cast<unsigned *>(take(size_t(input) * sizeof(unsigned)));
            enc.positions[i] = reinterpret_cast<unsigned *>(take(size_t(input) * sizeof(unsigned)));
        }
#ifdef FG_CONTENT_ANCHORS
        const size_t pair_count = size_t(enc.preset == FG_HIGH ? cover_count_dense(input) : cover_count(input));
        enc.prepared = reinterpret_cast<uint2 *>(take(pair_count * sizeof(uint2)));
#else
        enc.prepared = reinterpret_cast<PreparedMatches *>(take(size_t(input) * sizeof(PreparedMatches)));
#endif
        enc.split = take(input);
        enc.sort = take(enc.sort_size);
#endif
    }
    enc.lengths = reinterpret_cast<unsigned *>(take((count + 1u) * sizeof(unsigned)));
    enc.offsets = reinterpret_cast<unsigned *>(take((count + 1u) * sizeof(unsigned)));
    enc.bcj_adler = reinterpret_cast<unsigned *>(take(v16::max_sbs_per_batch * sizeof(unsigned)));
    return bytes;
}

cudaError_t reserve(GpuEncoder &enc, unsigned count, bool shared_staging = false) {
    const unsigned tiles = count < enc.tiles ? enc.tiles : count;
    const unsigned input = tiles * gpu_tile_size(enc.preset);
    unsigned pinned = 0;
    if (!enc.device_only && !shared_staging) pinned = input + tiles * record;
#ifdef FG_ADAPTIVE_ENTROPY
    else if (enc.device_only && is_v16_preset(enc.preset)) pinned = sizeof(unsigned);
#endif
    if (count <= enc.tiles)
        return pinned && !enc.host ? cudaMallocHost(&enc.host, pinned) : cudaSuccess;
    enc.release_buffers();
    cudaError_t err;
    if ((is_v16_preset(enc.preset) && (err = sort_workspace_size(enc, input)) != cudaSuccess) ||
        (pinned && (err = cudaMallocHost(&enc.host, pinned)) != cudaSuccess) ||
        (err = cudaMalloc(&enc.arena, layout_buffers(enc, count))) != cudaSuccess) {
        enc.release_buffers();
        return err;
    }
    enc.arena_bytes = layout_buffers(enc, count);
    enc.tiles = count;
    return cudaSuccess;
}

fg_status status(cudaError_t err) {
    return err == cudaSuccess ? FG_OK : err == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
}

struct CudaContexts {
    PFN_cuCtxGetCurrent_v4000 get;
    PFN_cuCtxSetCurrent_v4000 set;

    static void *entry(const char *name) {
        void *function = nullptr;
        cudaDriverEntryPointQueryResult query{};
#if CUDART_VERSION >= 12050
        const auto err = cudaGetDriverEntryPointByVersion(name, &function, 4000, cudaEnableDefault, &query);
#else
        const auto err = cudaGetDriverEntryPoint(name, &function, cudaEnableDefault, &query);
#endif
        return err == cudaSuccess && query == cudaDriverEntryPointSuccess ? function : nullptr;
    }
};

const CudaContexts &cuda_contexts() {
    // The runtime already loads the driver. Reuse it for context switching
    // so CUDA executables can still start on systems without a driver.
    static const CudaContexts contexts{
        reinterpret_cast<PFN_cuCtxGetCurrent_v4000>(CudaContexts::entry("cuCtxGetCurrent")),
        reinterpret_cast<PFN_cuCtxSetCurrent_v4000>(CudaContexts::entry("cuCtxSetCurrent"))
    };
    return contexts;
}

class CudaContextScope {
public:
    CudaContextScope() {
        if (api.get && api.set && api.get(&previous) == CUDA_SUCCESS) result = FG_OK;
    }

    explicit CudaContextScope(CUcontext context, int fallback_device = -1) : CudaContextScope() {
        if (result != FG_OK || context == previous) return;
        restore = true;
        if (api.set(context) != CUDA_SUCCESS) {
            // Destruction can retry through the runtime only for the same primary context.
            CUcontext primary = nullptr;
            if (fallback_device < 0 || select_primary(fallback_device, primary) != FG_OK ||
                primary != context)
                result = FG_GPU_ERROR;
        }
    }

    ~CudaContextScope() {
        if (restore) api.set(previous);
    }

    CudaContextScope(const CudaContextScope &) = delete;
    CudaContextScope &operator=(const CudaContextScope &) = delete;

    fg_status select_primary(int device, CUcontext &context) {
        if (result != FG_OK) return result;
        restore = true;
        const auto err = cudaSetDevice(device);
        if (err != cudaSuccess) return status(err);
        if (api.get(&context) != CUDA_SUCCESS || !context) return FG_GPU_ERROR;
        restore = context != previous;
        return FG_OK;
    }

    fg_status result = FG_GPU_ERROR;

private:
    const CudaContexts &api = cuda_contexts();
    CUcontext previous = nullptr;
    bool restore = false;
};
}

fg_status fg::gpu_create(GpuEncoder **encoder, fg_preset preset, int device) {
#ifndef FG_BWT
    if (preset == FG_MAX_RATIO) return FG_UNSUPPORTED;
#endif
    if (device == -1) device = 0;
    cudaDeviceProp properties{};
    auto result = cudaGetDeviceProperties(&properties, device);
    if (result != cudaSuccess) {
        // Consume the error from a bad ordinal before it can be reported as
        // a kernel launch failure by the next encoder on this thread.
        if (result == cudaErrorInvalidDevice) cudaGetLastError();
        return status(result);
    }
    if (properties.major * 10 + properties.minor < 75) return FG_UNSUPPORTED;
    CudaContextScope current;
    CUcontext context = nullptr;
    const auto selected = current.select_primary(device, context);
    if (selected != FG_OK) return selected;
    cudaFuncAttributes attributes{};
    result = cudaFuncGetAttributes(&attributes, pack<false>);
    if (result != cudaSuccess) return status(result);
    auto *ctx = new (std::nothrow) GpuEncoder;
    if (!ctx) return FG_NO_MEMORY;
    ctx->device = device;
    ctx->context = context;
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
    const CudaContextScope current(encoder->context, encoder->device);
    if (current.result == FG_OK) {
#ifdef FG_BWT
        fbw::destroy_encoder(encoder->hybrid);
#endif
        encoder->release_buffers();
#ifdef FG_BENCHMARK
        for (auto event : encoder->marks)
            if (event) cudaEventDestroy(event);
#endif
        if (encoder->archive_ready) cudaEventDestroy(encoder->archive_ready);
        cudaStreamDestroy(encoder->stream);
    } else {
        if (encoder->host) cudaFreeHost(encoder->host);
        cudaGetLastError();
    }
    delete encoder;
}

fg_status fg::gpu_create_lazy_peer(GpuEncoder **peer, const GpuEncoder &encoder) {
    return gpu_create(peer, encoder.preset, encoder.device);
}

fg_status fg::gpu_fast_batch(GpuEncoder &enc, const FastBatchTile *tiles, unsigned count,
                             const void *const *sources, const byte *&result) {
    const CudaContextScope current(enc.context);
    if (current.result != FG_OK) return current.result;
    static_assert(sizeof(FastBatchTile) <= record);
    auto err = reserve(enc, count);
    if (err != cudaSuccess) return status(err);

    // Input and scratch are adjacent in the Fast arena. Borrow the beginning
    // of scratch for descriptor overflow. Packed is a separate output region.
    const unsigned bytes = tiles[count - 1].src_off + tiles[count - 1].raw_len;
    const unsigned desc = (bytes + 3u) & ~3u;
    const unsigned lengths = count * sizeof(unsigned);
    for (unsigned i = 0; i < count; ++i)
        std::memcpy(enc.host + tiles[i].src_off, sources[i], tiles[i].raw_len);
    std::memcpy(enc.host + desc, tiles, count * sizeof(*tiles));
    err = cudaMemcpyAsync(enc.input, enc.host, desc + count * sizeof(*tiles),
                          cudaMemcpyHostToDevice, enc.stream);
    if (err != cudaSuccess) return status(err);
    fast_lz_warp_coalesced<<<count, 32, 0, enc.stream>>>(
        enc.input, reinterpret_cast<const FastBatchTile *>(enc.input + desc),
        enc.packed + lengths, reinterpret_cast<unsigned *>(enc.packed));
    err = cudaGetLastError();
    if (err == cudaSuccess)
        err = cudaMemcpyAsync(enc.host, enc.packed, lengths + bytes, cudaMemcpyDeviceToHost, enc.stream);
    const auto synced = cudaStreamSynchronize(enc.stream);
    result = enc.host;
    return status(err == cudaSuccess ? synced : err);
}

fg_status fg::gpu_create_peer(GpuEncoder **peer, const GpuEncoder &encoder, bool shared_staging) {
    if (!is_v16_preset(encoder.preset) && encoder.preset != FG_FAST && !shared_staging)
        return FG_UNSUPPORTED;
    auto result = gpu_create(peer, encoder.preset, encoder.device);
    if (result != FG_OK) {
        cudaGetLastError();
        return result;
    }
    const CudaContextScope current((*peer)->context);
    result = current.result;
    if (result == FG_OK)
        result = status(reserve(**peer, batch / gpu_tile_size(encoder.preset), shared_staging));
    if (result != FG_OK) {
        gpu_destroy(*peer);
        *peer = nullptr;
        cudaGetLastError();
    }
    return result;
}

#ifdef FG_RESIDENT_SHARED_RANS
GpuEncoder *fg::gpu_create_buffer_peer(GpuEncoder &encoder) {
    GpuEncoder *peer = nullptr;
    const CudaContextScope current(encoder.context);
    // Make the buffer required by the serial encoder available before the peer.
    if (current.result != FG_OK || reserve(encoder, batch / max_tile) != cudaSuccess ||
        gpu_create_peer(&peer, encoder) != FG_OK) {
        cudaGetLastError();
        return nullptr;
    }
    return peer;
}
#endif

byte *fg::gpu_allocate_upload_slab(const GpuEncoder &encoder, size_t bytes) {
    if (encoder.preset == FG_MAX_RATIO) return nullptr;
    const CudaContextScope current(encoder.context);
    if (current.result != FG_OK) return nullptr;
    byte *buffer = nullptr;
    if (cudaHostAlloc(&buffer, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return buffer;
}

void fg::gpu_free_upload_slab(const GpuEncoder &encoder, byte *buffer) {
    const CudaContextScope current(encoder.context);
    if (current.result == FG_OK) cudaFreeHost(buffer);
}

#ifdef FG_BENCHMARK
static cudaError_t mark(GpuEncoder &enc, TimingPoint point) {
    return enc.measuring ? cudaEventRecord(enc.marks[point], enc.stream) : cudaSuccess;
}

static cudaError_t accumulate(GpuEncoder &enc, TimingPoint first, TimingPoint last, double &sum) {
    float ms = 0;
    const auto result = cudaEventElapsedTime(&ms, enc.marks[first], enc.marks[last]);
    if (result == cudaSuccess) sum += ms;
    return result;
}

fg_status fg::gpu_measure_context(GpuEncoder *enc, gpu_metrics *result) {
    if (!result) {
        const CudaContextScope current(enc->context);
        if (current.result != FG_OK) return current.result;
        cudaError_t err;
        for (auto &event : enc->marks)
            if (!event && (err = cudaEventCreate(&event)) != cudaSuccess) return status(err);
        enc->metrics = {};
        enc->measuring = true;
        return FG_OK;
    }
    // Queue intervals can overlap. Their sum is never a host latency.
    enc->measuring = false;
    const auto &m = enc->metrics;
    result->encode_ms += m.encode_ms;
    result->compact_ms += m.compact_ms;
    result->upload_ms += m.upload_ms;
    result->directory_ms += m.directory_ms;
    result->lz_ms += m.lz_ms;
    result->entropy_ms += m.entropy_ms;
    result->download_ms += m.download_ms;
    result->keys_ms += m.keys_ms;
    result->sort_ms += m.sort_ms;
    result->verify_ms += m.verify_ms;
    result->prep_ms += m.prep_ms;
    result->price_ms += m.price_ms;
    result->emit_ms += m.emit_ms;
    result->batches += m.batches;
    result->queues += m.batches != 0;
    result->device_bytes += enc->arena_bytes;
    if (enc->host) result->pinned_bytes += size_t(enc->tiles) * (gpu_tile_size(enc->preset) + record);
    return FG_OK;
}
#endif

namespace {
constexpr unsigned encoding_version(fg_preset preset, bool replay = false) {
#if defined(FG_RESIDENT_SHARED_RANS) && defined(FG_CONTENT_ANCHORS)
    (void)replay;
    if (preset == FG_HIGH) return v16::version_v18;
    if (preset == FG_BALANCED) return v16::version_v17;
#elif defined(FG_RESIDENT_SHARED_RANS)
    if (preset == FG_HIGH) return replay ? run_version : striped_rans_version;
#else
    (void)preset;
    (void)replay;
#endif
    return magic[4];
}

template<bool device_output>
__global__ void advance_device_archive(byte *archive, size_t *written, const unsigned *offset,
                                       unsigned total, unsigned version, bool first, bool last) {
    static_assert(device_output);
    if (offset) total = *offset;
    const size_t end = (first ? sizeof(magic) : *written) + total;
    if (first) {
        put32(archive, unsigned('F') | (unsigned('U') << 8) | (unsigned('L') << 16) |
                       (unsigned('G') << 24));
        put32(archive + 4, version);
    }
    if (last) {
        for (unsigned i = 0; i < record; i += 4) put32(archive + end + i, 0);
    }
    *written = end + (last ? record : 0);
}

struct DeviceArchiveBatch {
    size_t *written;
    cudaEvent_t previous;
    bool first;
    bool last;
};

template<bool device_output>
static fg_status compress_batch(GpuEncoder *encoder, const byte *src, unsigned size,
                                byte *dst, size_t capacity, unsigned *written,
                                const byte **borrowed, const DeviceArchiveBatch *device = nullptr,
                                byte *shared_staging = nullptr, bool replay = false,
                                bool compact_raw = false) {
    auto &enc = *encoder;
    cudaError_t err;
#ifdef FG_BWT
    if (enc.hybrid) return fbw::encode_member(enc.hybrid, src, size, dst, capacity, written);
#endif
    if constexpr (device_output) {
        if (!size) {
            advance_device_archive<device_output><<<1, 1, 0, enc.stream>>>(
                dst, device->written, nullptr, 0, encoding_version(enc.preset, replay),
                device->first, device->last);
            return status(cudaGetLastError());
        }
    }
    const unsigned tile = gpu_tile_size(enc.preset), count = (size + tile - 1) / tile;
    const bool ranked = is_v16_preset(enc.preset);
    err = reserve(enc, count, shared_staging != nullptr);
    if (err != cudaSuccess) return status(err);
    // In-place stream staging receives output after the upload on this stream.
    byte *const host_output = shared_staging ? shared_staging : enc.host;
    const byte *const input = device_output ? src : enc.input;
    byte *const packed = device_output ? dst + (device->first ? sizeof(magic) : 0) : enc.packed;
    const size_t *const archive_cursor = device_output && !device->first ? device->written : nullptr;
    const auto wait_for_archive = [&enc, device] {
        if constexpr (device_output) {
            if (device->previous) return cudaStreamWaitEvent(enc.stream, device->previous, 0);
        }
        return cudaSuccess;
    };
    const auto fail = [&enc](cudaError_t error) {
        cudaStreamSynchronize(enc.stream);
        return status(error);
    };
#ifdef FG_BENCHMARK
    if ((err = mark(enc, upload_begin)) != cudaSuccess) return fail(err);
#endif
    if constexpr (!device_output) {
        err = cudaMemcpyAsync(enc.input, src, size, cudaMemcpyHostToDevice, enc.stream);
        if (err != cudaSuccess) return fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, directory_begin)) != cudaSuccess) return fail(err);
#endif
    bool used_fast_path = false;
    bool use_bcj = false;
    bool known_total = false;
    unsigned total = 0u;
    unsigned record_count = count;
#ifdef FG_ADAPTIVE_ENTROPY
    if (ranked && size >= 1024u) {
        const unsigned num_sb = (count + superblock_tiles - 1u) / superblock_tiles;
        unsigned anchor_log = 13u;
        const unsigned max_slots = enc.tiles * max_tile;
        while (anchor_log < 19u && (1u << (anchor_log + 1u)) <= max_slots &&
               (1u << (anchor_log + 1u)) <= (size >> 4))
            ++anchor_log;
        const unsigned anchor_slots = 1u << anchor_log;
        const unsigned anchor_cap = ae::route_anchor_capacity(max_slots);
        auto *const anchor_list = reinterpret_cast<uint2 *>(enc.positions[1]);
        const auto ws = ae::make_workspace(enc.positions[0], count, num_sb);
        if ((err = cudaMemsetAsync(enc.keys[0], 0xff, size_t(anchor_slots) * sizeof(unsigned),
                                   enc.stream)) != cudaSuccess ||
            (err = cudaMemsetAsync(enc.positions[0], 0, ws.zero_bytes, enc.stream)) != cudaSuccess)
            return fail(err);
        ae::probe_tiles_fast<<<count, 128, 0, enc.stream>>>(
            input, size, enc.keys[0], anchor_log, anchor_list, anchor_cap,
            ws.stats, ws.tile_m8, ws.tile_hot, ws.batch_hist, ws.sb_coinc, ws.sb_pairs);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        ae::decide_batch_route_early<<<1, 256, 0, enc.stream>>>(
            size, num_sb, ws.batch_hist, ws.sb_coinc, ws.sb_pairs, ws.stats);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        const unsigned anchor_blocks = count < 256u ? count : 256u;
        ae::probe_long_anchors_fast<<<anchor_blocks, 256, 0, enc.stream>>>(
            input, size, enc.keys[0], anchor_list, anchor_cap, ws.tile_hot, ws.stats);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        ae::decide_batch_route_final<device_output><<<1, 256, 0, enc.stream>>>(
            input, size, ws.stats, enc.lengths);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        if ((err = cudaMemcpyAsync(host_output, enc.lengths, sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, enc.stream)) != cudaSuccess ||
            (err = cudaStreamSynchronize(enc.stream)) != cudaSuccess)
            return fail(err);
        unsigned route_word = ae::route_ranked;
        std::memcpy(&route_word, host_output, sizeof(route_word));
        const unsigned route_mode = route_word & ae::route_mode_mask;
        const bool has_hot_tiles = (route_word & ae::route_has_hot_flag) != 0u;
        use_bcj = (route_mode == ae::route_ranked) && ((route_word & ae::route_bcj_flag) != 0u);
        if (route_mode == ae::route_verbatim) {
            used_fast_path = true;
            known_total = true;
            total = size + num_sb * record;
            if (total > capacity) return FG_NO_SPACE;
#ifdef FG_BENCHMARK
            if ((err = mark(enc, sort_begin)) != cudaSuccess ||
                (err = mark(enc, verify_begin)) != cudaSuccess ||
                (err = mark(enc, lz_begin)) != cudaSuccess ||
                (err = mark(enc, price_begin)) != cudaSuccess ||
                (err = mark(enc, emit_begin)) != cudaSuccess ||
                (err = mark(enc, entropy_begin)) != cudaSuccess ||
                (err = mark(enc, compact_begin)) != cudaSuccess)
                return fail(err);
#endif
            if ((err = wait_for_archive()) != cudaSuccess) return fail(err);
            ae::pack_verbatim_sb<device_output><<<num_sb, 256, 0, enc.stream>>>(
                input, size, packed, archive_cursor);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        } else if (route_mode == ae::route_fast) {
            used_fast_path = true;
#ifdef FG_BENCHMARK
            if ((err = mark(enc, sort_begin)) != cudaSuccess ||
                (err = mark(enc, verify_begin)) != cudaSuccess ||
                (err = mark(enc, lz_begin)) != cudaSuccess ||
                (err = mark(enc, price_begin)) != cudaSuccess ||
                (err = mark(enc, emit_begin)) != cudaSuccess ||
                (err = mark(enc, entropy_begin)) != cudaSuccess)
                return fail(err);
#endif
#ifdef FG_STRUCTURED_ENTROPY
            sppe::sppe_prep<<<num_sb, 256, 0, enc.stream>>>(
                input, size, count, ws.tile_m8, ws.tile_hot,
                ws.sb_info, ws.sppe_info, ws.sppe_flags,
                ws.rec_desc, enc.lengths, enc.entropy,
                ws.sb_freq, ws.sb_start, ws.sb_recip, ws.sppe_lut);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            sppe::wppe_encode_parallel<<<num_sb * ae::par_ctas_per_sb,
                                         ae::par_warps_per_cta * 32u, 0, enc.stream>>>(
                input, size, ws.sb_info, ws.sppe_info,
                ws.sb_freq, ws.sb_start, ws.sb_recip,
                reinterpret_cast<byte *>(enc.positions[1]),
                reinterpret_cast<byte *>(enc.keys[1]),
                ws.group_words, ws.group_states, ws.group_adler_a, ws.group_adler_b);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            sppe::wppe_finalize<<<num_sb, 32, 0, enc.stream>>>(
                size, count, ws.sb_info, ws.sppe_info,
                ws.group_words, ws.group_adler_a, ws.group_adler_b,
                ws.group_dst_off, ws.sb_adler, enc.entropy, ws.rec_desc, enc.lengths);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            ae::direct_rans_encode_parallel<<<num_sb * ae::par_ctas_per_sb,
                                              ae::par_warps_per_cta * 32u, 0, enc.stream>>>(
                input, size, ws.sb_info, ws.sb_freq, ws.sb_start, ws.sb_recip,
                reinterpret_cast<byte *>(enc.keys[1]), ws.group_words, ws.group_states,
                ws.group_adler_a, ws.group_adler_b, ws.sppe_flags);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            ae::direct_rans_finalize<<<num_sb, 32, 0, enc.stream>>>(
                size, count, ws.sb_info, ws.group_words, ws.group_adler_a, ws.group_adler_b,
                ws.group_dst_off, ws.sb_adler, enc.entropy, ws.rec_desc, enc.lengths,
                ws.sppe_flags);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#else
            ae::direct_rans_prep<<<num_sb, 256, 0, enc.stream>>>(
                input, size, count, ws.tile_m8, ws.tile_hot,
                ws.sb_info, ws.rec_desc, enc.lengths, enc.entropy,
                ws.sb_freq, ws.sb_start, ws.sb_recip);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_PARALLEL_DIRECT_RANS
            ae::direct_rans_encode_parallel<<<num_sb * ae::par_ctas_per_sb,
                                              ae::par_warps_per_cta * 32u, 0, enc.stream>>>(
                input, size, ws.sb_info, ws.sb_freq, ws.sb_start, ws.sb_recip,
                reinterpret_cast<byte *>(enc.keys[1]), ws.group_words, ws.group_states,
                ws.group_adler_a, ws.group_adler_b);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            ae::direct_rans_finalize<<<num_sb, 32, 0, enc.stream>>>(
                size, count, ws.sb_info, ws.group_words, ws.group_adler_a, ws.group_adler_b,
                ws.group_dst_off, ws.sb_adler, enc.entropy, ws.rec_desc, enc.lengths);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#else
            ae::direct_rans_encode<<<num_sb, 32, 0, enc.stream>>>(
                input, size, count, ws.sb_info, ws.sb_freq, ws.sb_start, ws.sb_recip,
                reinterpret_cast<byte *>(enc.keys[1]), enc.entropy, ws.rec_desc, enc.lengths);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#endif
#endif
            if (has_hot_tiles) {
                // The ranked predecessor arena is idle on this route.
                static_assert(((max_tile - 1u) / 3u) * sizeof(uint2) >=
                              max_tile * sizeof(uint16_t) + ae::hot_match_masks * sizeof(unsigned));
                auto *const candidates = reinterpret_cast<uint16_t *>(enc.prepared);
                if (device_output && (route_word & ae::route_dense_hot_flag)) {
                    auto *const hits = reinterpret_cast<unsigned *>(candidates + count * max_tile);
                    ae::find_hot_local_shard<<<count * ae::hot_match_shards, ae::hot_match_threads, 0, enc.stream>>>(
                        input, ws.rec_desc, candidates, hits);
                    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
                    constexpr unsigned emit_warps = 4u;
                    ae::emit_hot_local<<<(count + emit_warps - 1u) / emit_warps, emit_warps * 32u, 0, enc.stream>>>(
                        count, input, enc.scratch, enc.lengths, ws.rec_desc, candidates, hits);
                } else {
                    ae::encode_hot_local<<<count, ae::hot_match_threads, 0, enc.stream>>>(
                        input, size, enc.scratch, enc.lengths, ws.rec_desc, candidates);
                }
                if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);

                // The sparse directory reserves one uint2 per triple of valid starts.
                static_assert(tile_size(FG_HIGH) == max_tile);
                static_assert(((max_tile - 1u) / 3u) * sizeof(uint2) >= ae::hot_local_stream_bytes);
                // This route skips ranked matches. Reuse their arena after the local matcher.
                ae::entropy_hot_local<<<count, 128, 0, enc.stream>>>(
                    enc.scratch, enc.lengths, enc.entropy, ws.rec_desc,
                    reinterpret_cast<byte *>(enc.prepared));
                if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            }
#ifdef FG_BENCHMARK
            if ((err = mark(enc, compact_begin)) != cudaSuccess) return fail(err);
#endif
            scan_record_offsets<<<1, 256, 0, enc.stream>>>(enc.lengths, enc.offsets, count);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            if ((err = wait_for_archive()) != cudaSuccess) return fail(err);
#ifdef FG_PARALLEL_DIRECT_RANS
            ae::pack_fast_parallel<device_output><<<count, 128, 0, enc.stream>>>(
                input, size, count, enc.scratch, enc.entropy,
                reinterpret_cast<const byte *>(enc.keys[1]), ws.sb_info,
                ws.group_words, ws.group_dst_off, ws.group_states, ws.sb_adler,
                enc.lengths, enc.offsets, ws.rec_desc, packed, archive_cursor
#ifdef FG_STRUCTURED_ENTROPY
                , reinterpret_cast<const byte *>(enc.positions[1]), ws.sppe_info,
                ws.sppe_run_bits, ws.sppe_stream_dst_off
#endif
                );
#else
            ae::pack_fast<device_output><<<count, 128, 0, enc.stream>>>(
                input, enc.scratch, enc.entropy, enc.lengths, enc.offsets, ws.rec_desc, packed,
                archive_cursor);
#endif
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        }
    }
#endif
    if (!used_fast_path) {
    const byte *lz_input = input;
#if defined(FG_CONTENT_ANCHORS) && defined(FG_RESIDENT_SHARED_RANS)
    if (ranked && use_bcj) {
        const unsigned num_sb = (count + v16::sb_tiles - 1u) / v16::sb_tiles;
        v16_enc::prepare_bcj_input_kernel<<<num_sb, 128, 0, enc.stream>>>(
            input, enc.input, size, enc.bcj_adler);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        lz_input = enc.input;
    }
#endif
#ifdef FG_RESIDENT_SHARED_RANS
    resident_rans::Workspace shared{};
    if (ranked)
        shared = resident_rans::Workspace::from(enc.positions[0], enc.keys[0], enc.keys[1], count);
#endif
    if (ranked) {
        if ((err = find_sorted_matches(enc, lz_input, size)) != cudaSuccess) return fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, lz_begin)) != cudaSuccess) return fail(err);
#endif
    if (ranked) {
#if defined(FG_CONTENT_ANCHORS) && defined(FG_RESIDENT_SHARED_RANS)
        const auto wf = WavefrontScratch::from(enc.keys[0], count);
        auto *const split_info = reinterpret_cast<SplitInfo *>(enc.positions[0]);
        auto *const local_near = reinterpret_cast<uint16_t *>(split_info + count);
        const unsigned key_count = enc.preset == FG_HIGH ? cover_count_dense(size) : cover_count(size);
        const auto *offsets = reinterpret_cast<const byte *>(enc.positions[1] + key_count);
        if (enc.preset == FG_HIGH) {
            prep_tiles_cover<true><<<count, 256, 0, enc.stream>>>(
                lz_input, size, enc.lengths, enc.prepared, offsets,
                wf.literal_prices, wf.tile_seg_mask, wf.tile_greedy, split_info, local_near);
        } else {
            prep_tiles_cover<false><<<count, 256, 0, enc.stream>>>(
                lz_input, size, enc.lengths, enc.prepared, offsets,
                wf.literal_prices, wf.tile_seg_mask, wf.tile_greedy, split_info, local_near);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, price_begin)) != cudaSuccess) return fail(err);
#endif
        if (enc.preset == FG_HIGH) {
            price_segments_cover<true><<<count * 8u, 128, 0, enc.stream>>>(
                lz_input, size, enc.prepared, offsets, local_near, enc.keys[0], enc.keys[1]);
        } else {
            price_segments_cover<false><<<count * 8u, 128, 0, enc.stream>>>(
                lz_input, size, enc.prepared, offsets, local_near, enc.keys[0], enc.keys[1]);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, emit_begin)) != cudaSuccess) return fail(err);
#endif
        const bool is_v18 = (enc.preset == FG_HIGH);
        const auto v16_work = v16_enc::Workspace::from(
            reinterpret_cast<byte *>(enc.prepared), enc.keys[0], enc.keys[1],
            enc.positions[0], enc.positions[1], count, is_v18);
        if (is_v18) {
            v16_enc::emit_tiles_v16<true><<<count, 128, 0, enc.stream>>>(
                lz_input, size, enc.keys[1], enc.keys[0], v16_work);
        } else {
            v16_enc::emit_tiles_v16<false><<<count, 128, 0, enc.stream>>>(
                lz_input, size, enc.keys[1], enc.keys[0], v16_work);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, entropy_begin)) != cudaSuccess) return fail(err);
#endif
        const unsigned num_sb = (count + v16::sb_tiles - 1u) / v16::sb_tiles;
        const unsigned num_groups = (num_sb + v16::group_sbs - 1u) / v16::group_sbs;
        if (is_v18) {
            v16_enc::assemble_and_histogram<true><<<num_sb, 512, 0, enc.stream>>>(
                lz_input, size, count, v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::normalize_and_serialize_groups<true><<<num_groups, v16::v18_num_models * 32u, 0, enc.stream>>>(
                num_sb, v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::encode_lits_kernel<<<num_sb, 128, 0, enc.stream>>>(v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::encode_ctrls_kernel<true><<<num_sb, 128, 0, enc.stream>>>(v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::select_and_size_kernel<true><<<num_groups, 1, 0, enc.stream>>>(
                num_sb, v16_work, enc.lengths, use_bcj);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        } else {
            v16_enc::assemble_and_histogram<false><<<num_sb, 512, 0, enc.stream>>>(
                lz_input, size, count, v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::normalize_and_serialize_groups<false><<<num_groups, v16::num_models * 32u, 0, enc.stream>>>(
                num_sb, v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::encode_lits_kernel<<<num_sb, 128, 0, enc.stream>>>(v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::encode_ctrls_kernel<false><<<num_sb, 128, 0, enc.stream>>>(v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::select_and_size_kernel<false><<<num_groups, 1, 0, enc.stream>>>(
                num_sb, v16_work, enc.lengths, use_bcj);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        }
#ifdef FG_BENCHMARK
        if ((err = mark(enc, compact_begin)) != cudaSuccess) return fail(err);
#endif
        record_count = num_sb;
        scan_record_offsets<<<1, 256, 0, enc.stream>>>(enc.lengths, enc.offsets, num_sb);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        if ((err = wait_for_archive()) != cudaSuccess) return fail(err);
        if (is_v18) {
            v16_enc::pack_v16_kernel<device_output, true><<<num_sb, 512, 0, enc.stream>>>(
                lz_input, num_sb, v16_work, enc.offsets, packed, archive_cursor, use_bcj, enc.bcj_adler);
        } else {
            v16_enc::pack_v16_kernel<device_output, false><<<num_sb, 512, 0, enc.stream>>>(
                lz_input, num_sb, v16_work, enc.offsets, packed, archive_cursor, use_bcj, enc.bcj_adler);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#elif defined(FG_CONTENT_ANCHORS)
        const auto wf = WavefrontScratch::from(enc.keys[0], count);
        auto *const split_info = reinterpret_cast<SplitInfo *>(enc.positions[0]);
        auto *const local_near = reinterpret_cast<uint16_t *>(split_info + count);
        auto *const side_buffer = reinterpret_cast<byte *>(enc.positions[1]);
        const auto *offsets = reinterpret_cast<const byte *>(enc.positions[1] + cover_count(size));
        prep_tiles_cover<<<count, 256, 0, enc.stream>>>(
            input, size, enc.lengths, enc.prepared, offsets,
            wf.literal_prices, wf.tile_seg_mask, wf.tile_greedy, split_info, local_near);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, price_begin)) != cudaSuccess) return fail(err);
#endif
        price_segments_cover<<<count * 8u, 128, 0, enc.stream>>>(
            input, size, enc.prepared, offsets, local_near, enc.keys[0], enc.keys[1]);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, emit_begin)) != cudaSuccess) return fail(err);
#endif
        emit_tiles<<<count, 128, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths,
            enc.keys[1], enc.keys[0], enc.split, side_buffer, split_info);
#elif defined(FG_FRONTIER_PARSER)
        const auto wf = WavefrontScratch::from(enc.keys[0], count);
        auto *const split_info = reinterpret_cast<SplitInfo *>(enc.positions[0]);
        auto *const side_buffer = reinterpret_cast<byte *>(enc.positions[1]);
        prep_tiles<<<count, 256, 0, enc.stream>>>(
            input, size, enc.lengths, enc.prepared,
            wf.literal_prices, wf.tile_seg_mask, wf.tile_greedy, split_info);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, price_begin)) != cudaSuccess) return fail(err);
#endif
        price_segments<<<count * 8u, 128, 0, enc.stream>>>(
            input, size, enc.prepared, enc.keys[0], enc.keys[1]);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, emit_begin)) != cudaSuccess) return fail(err);
#endif
        emit_tiles<<<count, 128, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths, enc.prepared,
            enc.keys[1], enc.keys[0], enc.split, side_buffer, split_info);
#else
        encode_priced<<<count, 32, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths, enc.prepared,
            enc.keys[0], enc.keys[1], enc.split,
            reinterpret_cast<byte *>(enc.positions[1]),
            reinterpret_cast<SplitInfo *>(enc.positions[0]));
#endif
    } else if (enc.preset == FG_FAST) {
        fast_lz_warp<12, max_tile><<<count, 32, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths);
    } else {
        find_local<13, max_tile><<<count, 64, 0, enc.stream>>>(input, size, enc.local);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        emit_local<max_tile><<<count, 32, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths, enc.local);
    }
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#if defined(FG_CONTENT_ANCHORS) && defined(FG_RESIDENT_SHARED_RANS)
    if (!ranked) {
#endif
#ifdef FG_BENCHMARK
    if ((err = mark(enc, entropy_begin)) != cudaSuccess) return fail(err);
#endif
    if (enc.preset == FG_HIGH) {
        auto *const side_buffer = reinterpret_cast<byte *>(enc.positions[1]);
        auto *const split_info = reinterpret_cast<const SplitInfo *>(enc.positions[0]);
#ifdef FG_RESIDENT_SHARED_RANS
        const unsigned shared_groups = (count + resident_rans::grouped_tiles - 1) / resident_rans::grouped_tiles;
        resident_rans::histogram_partials<<<shared_groups * resident_rans::histogram_parts, 256, 0, enc.stream>>>(
            size, count, enc.lengths, shared);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        resident_rans::normalize<<<shared_groups, 32 * shared_rans_models, 0, enc.stream>>>(shared);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        constexpr unsigned lanes = 32, records_per_block = lanes / resident_rans::stripes;
        resident_rans::encode<<<(count + records_per_block - 1) / records_per_block, lanes, 0, enc.stream>>>(
            size, count, enc.lengths, shared);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        // Record offsets are still dead until scan_record_offsets.
        resident_rans::reserve<<<shared_groups, 32, 0, enc.stream>>>(count, shared, enc.lengths, enc.offsets);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#endif
#if   defined(FG_RESIDENT_SHARED_RANS)
        entropy_encode<true, false, true><<<count, 128, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths, enc.entropy, enc.flags, enc.split,
            side_buffer, split_info, nullptr, enc.offsets);
#else
        entropy_encode<true><<<count, 128, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths, enc.entropy, enc.flags, enc.split,
            side_buffer, split_info, nullptr);
#endif
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_RESIDENT_SHARED_RANS
        resident_rans::select<<<shared_groups, 32, 0, enc.stream>>>(count, shared, enc.lengths, enc.flags);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#endif
    } else if (enc.preset == FG_BALANCED) {
        entropy_encode<false><<<count, 128, 0, enc.stream>>>(input, size, enc.scratch, enc.lengths,
                                                             enc.entropy, enc.flags, nullptr, nullptr,
                                                             nullptr, nullptr);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, compact_begin)) != cudaSuccess) return fail(err);
#endif
    scan_record_offsets<<<1, 256, 0, enc.stream>>>(enc.lengths, enc.offsets, count,
                                                  compact_raw ? size : 0u);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    if ((err = wait_for_archive()) != cudaSuccess) return fail(err);
    pack<device_output><<<count, 128, 0, enc.stream>>>(input, size, tile, enc.scratch,
                                       enc.lengths, enc.offsets, packed, archive_cursor,
                                       enc.entropy, enc.flags,
                                       enc.preset == FG_HIGH, compact_raw
#ifdef FG_RESIDENT_SHARED_RANS
                                       , shared
#endif
                                       );
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#if defined(FG_CONTENT_ANCHORS) && defined(FG_RESIDENT_SHARED_RANS)
    }
#endif
    }
    if constexpr (device_output) {
        advance_device_archive<device_output><<<1, 1, 0, enc.stream>>>(dst, device->written,
            known_total ? nullptr : enc.offsets + record_count, total, encoding_version(enc.preset, replay),
            device->first, device->last);
        err = cudaGetLastError();
        return err == cudaSuccess ? FG_OK : fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, size_begin)) != cudaSuccess) return fail(err);
#endif
    if (!known_total) {
        if ((err = cudaMemcpyAsync(host_output, enc.offsets + record_count, sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, enc.stream)) != cudaSuccess)
            return fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, size_end)) != cudaSuccess) return fail(err);
#endif
    if (!known_total) {
        if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
        std::memcpy(&total, host_output, sizeof(total));
        if (total > capacity) return FG_NO_SPACE;
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, download_begin)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaMemcpyAsync(host_output, enc.packed, total, cudaMemcpyDeviceToHost,
                               enc.stream)) != cudaSuccess)
        return fail(err);
#ifdef FG_BENCHMARK
    if ((err = mark(enc, download_end)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
    if (enc.measuring) {
        auto &m = enc.metrics;
        if ((err = accumulate(enc, directory_begin, compact_begin, m.encode_ms)) != cudaSuccess ||
            (err = accumulate(enc, compact_begin, size_begin, m.compact_ms)) != cudaSuccess ||
            (err = accumulate(enc, upload_begin, directory_begin, m.upload_ms)) != cudaSuccess ||
            (err = accumulate(enc, directory_begin, lz_begin, m.directory_ms)) != cudaSuccess ||
            (err = accumulate(enc, lz_begin, entropy_begin, m.lz_ms)) != cudaSuccess ||
            (err = accumulate(enc, entropy_begin, compact_begin, m.entropy_ms)) != cudaSuccess ||
            (err = accumulate(enc, size_begin, size_end, m.download_ms)) != cudaSuccess ||
            (err = accumulate(enc, download_begin, download_end, m.download_ms)) != cudaSuccess)
            return fail(err);
        if (is_v16_preset(enc.preset) &&
            ((err = accumulate(enc, directory_begin, sort_begin, m.keys_ms)) != cudaSuccess ||
             (err = accumulate(enc, sort_begin, verify_begin, m.sort_ms)) != cudaSuccess ||
             (err = accumulate(enc, verify_begin, lz_begin, m.verify_ms)) != cudaSuccess))
            return fail(err);
#ifdef FG_FRONTIER_PARSER
        if (is_v16_preset(enc.preset) &&
            ((err = accumulate(enc, lz_begin, price_begin, m.prep_ms)) != cudaSuccess ||
             (err = accumulate(enc, price_begin, emit_begin, m.price_ms)) != cudaSuccess ||
             (err = accumulate(enc, emit_begin, entropy_begin, m.emit_ms)) != cudaSuccess))
            return fail(err);
#endif
        ++m.batches;
    }
#endif
    if (borrowed) {
        *borrowed = host_output;
    } else {
        std::memcpy(dst, host_output, total);
    }
    *written = total;
    return FG_OK;
}
} // namespace

fg_status fg::gpu_compress(GpuEncoder *encoder, const byte *src, unsigned size,
                           byte *dst, size_t capacity, unsigned *written,
                           const byte **borrowed, byte *shared_staging, bool replay,
                           bool compact_raw) {
    if (encoder->device_only) return FG_INVALID_ARGUMENT;
    const CudaContextScope current(encoder->context);
    if (current.result != FG_OK) return current.result;
    return compress_batch<false>(encoder, src, size, dst, capacity, written, borrowed,
                                 nullptr, shared_staging, replay, compact_raw);
}

#if defined(FG_BENCHMARK) || defined(FG_CUDA_DEVICE_API)
fg_status fg::gpu_create_device_encoder(GpuEncoder **encoder, fg_preset preset, int device) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    *encoder = nullptr;
    if (preset == FG_MAX_RATIO) return FG_UNSUPPORTED;
    if (preset != FG_FAST && preset != FG_BALANCED && preset != FG_HIGH) return FG_INVALID_ARGUMENT;
    auto result = gpu_create(encoder, preset, device);
    if (result != FG_OK) return result;
    auto &enc = **encoder;
    enc.device_only = true;
    const CudaContextScope current(enc.context);
    result = current.result;
    if (result == FG_OK)
        result = status(cudaEventCreateWithFlags(&enc.archive_ready, cudaEventDisableTiming));
    if (result != FG_OK) {
        gpu_destroy(*encoder);
        *encoder = nullptr;
    }
    return result;
}

fg_status fg::gpu_compress_device(GpuEncoder *const *queues, unsigned count,
                                  const byte *input, size_t size,
                                  byte *archive, size_t capacity, size_t *written,
                                  cudaStream_t caller_stream) {
    if (!queues || !count || !queues[0] || (!input && size) ||
        !archive || !written || (reinterpret_cast<uintptr_t>(input) & 15u) ||
        (reinterpret_cast<uintptr_t>(archive) & 3u) ||
        (reinterpret_cast<uintptr_t>(written) % alignof(size_t)))
        return FG_INVALID_ARGUMENT;
    const size_t bound = fg_compress_bound(size);
    if (!bound || capacity < bound) return FG_NO_SPACE;
    for (unsigned i = 0; i < count; ++i) {
        const auto *const enc = queues[i];
        if (!enc || !enc->device_only || enc->context != queues[0]->context ||
            enc->preset != queues[0]->preset ||
            std::find(queues, queues + i, enc) != queues + i)
            return FG_INVALID_ARGUMENT;
    }
    const CudaContextScope current(queues[0]->context);
    if (current.result != FG_OK) return current.result;
    const auto used = std::min<size_t>(count, size ? (size - 1) / batch + 1 : 1);
    const auto fail = [queues, used](fg_status error) {
        for (unsigned i = 0; i < used; ++i) gpu_synchronize(queues[i]);
        return error;
    };
    if (caller_stream) {
        // Queue all input waits before the archive records reuse this event.
        const auto ready = queues[0]->archive_ready;
        auto error = cudaEventRecord(ready, caller_stream);
        if (error != cudaSuccess) return status(error);
        for (unsigned i = 0; i < used; ++i) {
            error = cudaStreamWaitEvent(queues[i]->stream, ready, 0);
            if (error != cudaSuccess) return fail(status(error));
        }
    }
    size_t offset = 0;
    unsigned index = 0;
    cudaEvent_t previous = nullptr;
    do {
        const size_t remaining = size - offset;
        const unsigned bytes = remaining < batch ? static_cast<unsigned>(remaining) : batch;
        const DeviceArchiveBatch device{written, previous, offset == 0, remaining <= batch};
        auto &enc = *queues[index];
        const bool replay = enc.preset == FG_HIGH && size >= (1u << 20);
        const auto result = compress_batch<true>(&enc, input ? input + offset : nullptr, bytes,
            archive, capacity, nullptr, nullptr, &device, nullptr, replay);
        if (result != FG_OK) return fail(result);
        if (device.last && caller_stream) {
            auto error = cudaEventRecord(enc.archive_ready, enc.stream);
            if (error == cudaSuccess)
                error = cudaStreamWaitEvent(caller_stream, enc.archive_ready, 0);
            if (error != cudaSuccess) return fail(status(error));
        } else if (used > 1 && !device.last) {
            // The next queue waits only before packing. Its earlier kernels
            // can overlap this batch, and the wait captures this generation.
            const auto error = cudaEventRecord(enc.archive_ready, enc.stream);
            if (error != cudaSuccess) return fail(status(error));
            previous = enc.archive_ready;
        }
        offset += bytes;
        index = (index + 1 == used) ? 0 : index + 1;
    } while (offset < size);
    return FG_OK;
}

fg_status fg::gpu_synchronize(GpuEncoder *encoder) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    const CudaContextScope current(encoder->context);
    return current.result == FG_OK ? status(cudaStreamSynchronize(encoder->stream)) : current.result;
}
#endif

#ifdef FG_CUDA_DEVICE_API
struct fg_cuda_encoder {
    static constexpr unsigned max_queues = 8;
    GpuEncoder *queues[max_queues]{};
    unsigned count = 0;
};

fg_status fg_cuda_encoder_create(fg_cuda_encoder **encoder, fg_preset preset,
                                 int device, unsigned queues) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    *encoder = nullptr;
    if (!queues || queues > fg_cuda_encoder::max_queues || device < -1) return FG_INVALID_ARGUMENT;
    auto *const ctx = new (std::nothrow) fg_cuda_encoder;
    if (!ctx) return FG_NO_MEMORY;
    fg_status result = FG_OK;
    for (; ctx->count < queues; ++ctx->count) {
        result = gpu_create_device_encoder(&ctx->queues[ctx->count], preset, device);
        if (result != FG_OK) break;
    }
    if (result != FG_OK) {
        fg_cuda_encoder_destroy(ctx);
        return result;
    }
    *encoder = ctx;
    return FG_OK;
}

fg_status fg_cuda_encoder_trim(fg_cuda_encoder *encoder) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    const CudaContextScope current(encoder->queues[0]->context);
    if (current.result != FG_OK) return current.result;
    for (unsigned i = 0; i < encoder->count; ++i) {
        auto &queue = *encoder->queues[i];
        const auto err = cudaStreamSynchronize(queue.stream);
        if (err != cudaSuccess) return status(err);
        queue.release_buffers();
    }
    return FG_OK;
}

void fg_cuda_encoder_destroy(fg_cuda_encoder *encoder) {
    if (!encoder) return;
    for (unsigned i = 0; i < encoder->count; ++i) gpu_destroy(encoder->queues[i]);
    delete encoder;
}

fg_status fg_cuda_compress(fg_cuda_encoder *encoder, const void *src, size_t size,
                            void *dst, size_t capacity, size_t *written, cudaStream_t stream) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    CUcontext context = nullptr;
    if (cuda_contexts().get(&context) != CUDA_SUCCESS) return FG_GPU_ERROR;
    if (context != encoder->queues[0]->context) {
        if (context || stream) return FG_INVALID_ARGUMENT;
        int device;
        const auto err = cudaGetDevice(&device);
        if (err != cudaSuccess) return status(err);
        if (device != encoder->queues[0]->device) return FG_INVALID_ARGUMENT;
    }
    auto result = gpu_compress_device(encoder->queues, encoder->count, static_cast<const byte *>(src),
                                      size, static_cast<byte *>(dst), capacity, written, stream);
    if (result != FG_OK || stream) return result;
    const auto used = std::min<size_t>(encoder->count, size ? (size - 1) / batch + 1 : 1);
    for (unsigned i = 0; i < used; ++i) {
        const auto synced = gpu_synchronize(encoder->queues[i]);
        if (result == FG_OK) result = synced;
    }
    return result;
}
#endif
