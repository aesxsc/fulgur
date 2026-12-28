#include "internal.h"
#include "v16_format.h"
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include "v16_reparse.h"
#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#include <cub/block/block_scan.cuh>
#include <cuda/atomic>
#include <cub/device/device_radix_sort.cuh>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <type_traits>
#include <vector>

using namespace fg;

#ifdef FG_BENCHMARK
enum TimingPoint { upload_begin, directory_begin, sort_begin, verify_begin, lz_begin, price_begin, emit_begin,
                   entropy_begin, compact_begin,
                   size_begin, size_end, download_begin, download_end, timing_points };
static cudaError_t mark(GpuEncoder &enc, TimingPoint point);
#endif

struct GpuEncoder {
    unsigned extreme_limit = 64u << 20;
    unsigned sm_count = 0;
    unsigned bus_bits = 0;
    unsigned mem_clock_khz = 0;
    int device = 0;
    CUcontext context = nullptr;
    fg_preset preset = FG_HIGH;
    cudaStream_t stream = nullptr;
    cudaEvent_t archive_ready = nullptr;
    bool device_only = false;
    byte *arena = nullptr;
    size_t arena_bytes = 0;
    byte *input = nullptr, *scratch = nullptr, *packed = nullptr, *host = nullptr;
    unsigned *host_route = nullptr;
    size_t host_capacity = 0;
    bool host_pinned = false;
    bool host_registered = false;
    size_t completed_host_bytes = 0;
    byte *entropy = nullptr;
    unsigned *lengths = nullptr, *offsets = nullptr, *bcj_adler = nullptr;
    unsigned *keys[2]{}, *positions[2]{};
    uint2 *prepared = nullptr;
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

    void release_device_buffers() {
        if (arena) cudaFree(arena);
        arena = nullptr;
        arena_bytes = 0;
        input = scratch = packed = entropy = nullptr;
        lengths = offsets = bcj_adler = nullptr;
        keys[0] = keys[1] = positions[0] = positions[1] = nullptr;
        prepared = nullptr;
        sort = nullptr;
        sort_size = 0;
        tiles = 0;
    }

    void release_host_buffer() {
        if (!host) return;
        if (host_registered) {
            if (cudaHostUnregister(host) == cudaSuccess) fg::free_page_aligned(host);
            else cudaGetLastError();
        } else if (host_pinned) {
            cudaFreeHost(host);
        } else {
            fg::free_page_aligned(host);
        }
        host = nullptr;
        host_capacity = 0;
        host_pinned = false;
        host_registered = false;
    }

    void release_buffers() {
        release_device_buffers();
        release_host_buffer();
    }
};

namespace {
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
struct Match {
    unsigned length = 0, distance = 0;
};

constexpr unsigned quick_limit = 16;
constexpr unsigned distance_bits = 23;
static_assert(group_size == (1u << distance_bits));

constexpr unsigned verify_threads = 256;
constexpr unsigned verify_ranks = 512;
constexpr unsigned rank_halo = 128;
constexpr unsigned staged_ranks = verify_ranks + rank_halo;

#include "rank_verify.cuh"

template<unsigned Slots, unsigned Tile, bool AlignedSrc = true>
__device__ __forceinline__ unsigned fast_lz_tile_core(const byte *src, unsigned raw, byte *dst,
                                                      uint16_t *table) {
    static_assert(Tile <= 16384u, "16-bit table assumes 16 KiB tile");
    static_assert((Slots * sizeof(uint16_t)) % sizeof(uint4) == 0u);

    const unsigned lane = threadIdx.x & 31u;
    if (raw < 4u) return raw + record;

    auto *const t4 = reinterpret_cast<uint4 *>(table);
    constexpr unsigned vecs = (Slots * sizeof(uint16_t)) / sizeof(uint4);
    for (unsigned i = lane; i < vecs; i += 32u) t4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();

    const bool src_aligned4 = AlignedSrc || ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u);
    const unsigned limit = raw - (raw >> 6);
    constexpr unsigned mask = 0xffffffffu;
    // Lengths and distances in a match record are strictly below 16 KiB.
    const auto field_size = [](unsigned x) { return 1u + unsigned(x >= 128u); };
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
                if constexpr (AlignedSrc)
                    rw = __ldg(reinterpret_cast<const unsigned *>(src) + (off >> 2));
                else
                    rw = src_aligned4 ? __ldg(reinterpret_cast<const unsigned *>(src) + (off >> 2))
                                      : load4(src + off);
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
        const unsigned word = __funnelshift_r(r0, r1, bsh);

        unsigned hash = 0u, tag = 0u, prior = 0u;
        bool hit = false;
        if (valid) {
            const unsigned mix = word * 2654435761u;
            if constexpr ((Slots & (Slots - 1u)) == 0u) {
                constexpr unsigned shift = 32u - __builtin_ctz(Slots);
                hash = mix >> shift;
                tag = ((mix >> (shift - 2u)) & 3u) << 14;
            } else {
                hash = __umulhi(mix, Slots);
                tag = (mix & 3u) << 14;
            }
            const unsigned peers = __match_any_sync(vmask, word);
            const unsigned earlier = peers & ((1u << lane) - 1u);
            if (earlier) {
                prior = at + (32u - unsigned(__clz(earlier)));
                hit = true;
            } else {
                const unsigned entry = table[hash];
                prior = entry & 0x3fffu;
                if (prior && (entry & 0xc000u) == tag) {
                    const unsigned dist = pos + 1u - prior;
                    // Issue the fifth-byte check independently of the word comparison.
                    const bool fifth = dist < 128u || (pos + 4u < raw &&
                        __ldg(src + pos + 4u) == __ldg(src + prior + 3u));
                    hit = (load4(src + prior - 1u) == word) && fifth;
                }
            }
        }

        const unsigned hits = __ballot_sync(mask, hit);
        __syncwarp();
        // Reuse verified candidates until a match covers the rest of the window.
        // The dictionary is published once, after all candidates have read it.
        unsigned pending = hits;
        unsigned next = hits ? at : at + 32u;
        while (pending) {
            const auto extend = [&](unsigned mpos, unsigned distance) {
                const unsigned msrc = mpos - distance;
                const unsigned max_len = raw - mpos;
                unsigned length = 4u;
                // Check the first 32 bytes at 1 byte/lane (optimal for common short matches),
                // then switch to 128 bytes/iter (4 bytes/lane) for long matches.
                if (length < max_len) {
                    const unsigned off = length + lane;
                    const bool in = off < max_len;
                    const bool eq = in && (__ldg(src + mpos + off) == __ldg(src + msrc + off));
                    const unsigned neq = __ballot_sync(mask, in && !eq);
                    if (neq) return length + unsigned(__ffs(neq) - 1);
                    length = min(max_len, length + 32u);
                }
                while (length + 128u <= max_len) {
                    const unsigned off = length + (lane << 2);
                    const unsigned diff = load4(src + mpos + off) ^ load4(src + msrc + off);
                    const unsigned neq = __ballot_sync(mask, diff != 0u);
                    if (neq) {
                        const unsigned first_lane = unsigned(__ffs(neq) - 1);
                        const unsigned first_diff = __shfl_sync(mask, diff, int(first_lane));
                        return length + (first_lane << 2) + (unsigned(__ffs(first_diff) - 1) >> 3);
                    }
                    length += 128u;
                }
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
                return length;
            };
            const unsigned first = unsigned(__ffs(pending) - 1);
            unsigned mpos = at + first;
            unsigned distance = __shfl_sync(mask, pos + 1u - prior, int(first));
            unsigned length = extend(mpos, distance);
            // Compare net bytes saved, including any extra literal header byte.
            if (length <= 12u && ((pending >> first) & 2u)) {
                const unsigned alt = __shfl_sync(mask, pos + 1u - prior, int(first + 1u));
                if (alt != distance) {
                    const unsigned longer = extend(mpos + 1u, alt);
                    const unsigned lits = mpos - anchor;
                    const unsigned cost = field_size(lits) + 1u + field_size(distance);
                    const unsigned alt_cost = field_size(lits + 1u) + field_size(longer - 4u) + field_size(alt);
                    if (longer + cost > length + alt_cost) {
                        ++mpos;
                        distance = alt;
                        length = longer;
                    }
                }
            }
            // Cheap backward extension into uncommitted literals (up to 4 bytes).
            if (mpos > anchor && mpos > distance) {
                unsigned back = 0u;
                const unsigned max_back = min(4u, min(mpos - anchor, mpos - distance));
                while (back < max_back &&
                       __ldg(src + mpos - 1u - back) == __ldg(src + mpos - distance - 1u - back))
                    ++back;
                mpos -= back;
                length += back;
            }

            const unsigned literals = mpos - anchor;
            const unsigned body = used + field_size(literals);
            const unsigned end_used = body + literals + field_size(length - 4u) + field_size(distance);
            if (end_used >= limit) return raw + record;
            if (!lane) {
                byte *out = dst + used;
                putvar(out, literals);
                out += literals;
                putvar(out, length - 4u);
                putvar(out, distance);
            }
            unsigned i = lane;
            if constexpr (AlignedSrc) {
                if (literals >= 128u && ((anchor ^ body) & 3u) == 0u) {
                    const unsigned prefix = (0u - body) & 3u;
                    if (lane < prefix) dst[body + lane] = __ldg(src + anchor + lane);
                    const unsigned words = (literals - prefix) >> 2;
                    const auto *in4 = reinterpret_cast<const unsigned *>(src + anchor + prefix);
                    auto *out4 = reinterpret_cast<unsigned *>(dst + body + prefix);
                    for (unsigned w = lane; w < words; w += 32u) out4[w] = __ldg(in4 + w);
                    i += prefix + (words << 2);
                }
            } else {
                const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src + anchor);
                const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst + body);
                if (literals >= 128u && ((src_addr ^ dst_addr) & 3u) == 0u) {
                    const unsigned prefix = (0u - unsigned(dst_addr)) & 3u;
                    if (lane < prefix) dst[body + lane] = __ldg(src + anchor + lane);
                    const unsigned words = (literals - prefix) >> 2;
                    const auto *in4 = reinterpret_cast<const unsigned *>(src + anchor + prefix);
                    auto *out4 = reinterpret_cast<unsigned *>(dst + body + prefix);
                    for (unsigned w = lane; w < words; w += 32u) out4[w] = __ldg(in4 + w);
                    i += prefix + (words << 2);
                }
            }
            for (; i < literals; i += 32u) dst[body + i] = __ldg(src + anchor + i);
            used = end_used;

            next = mpos + length;
            anchor = next;
            pending &= next - at < 32u ? mask << (next - at) : 0u;
        }

        const unsigned consumed = next - at;
        const unsigned updates = vmask & (consumed >= 32u ? mask : ((1u << consumed) - 1u));
        if (updates & (1u << lane)) {
            const unsigned hpeers = __match_any_sync(updates, hash);
            const unsigned hi = 31u - unsigned(__clz(hpeers));
            if (lane == hi) table[hash] = uint16_t(tag | (pos + 1u));
        }
        __syncwarp();
        if (!hits) {
            const unsigned lits = next - anchor;
            if (used + varsize(lits) + lits >= limit) return raw + record;
        }
        // Probe from the last match end to catch candidates in the trailing suffix.
        at = next;
    }

    if (anchor != raw) {
        const unsigned literals = raw - anchor;
        const unsigned body = used + varsize(literals);
        if (body + literals >= limit) return raw + record;
        if (!lane) {
            byte *out = dst + used;
            putvar(out, literals);
        }
        for (unsigned i = lane; i < literals; i += 32u) dst[body + i] = src[anchor + i];
        used = body + literals;
    }
    return used + record;
}

template<unsigned Slots, unsigned Tile>
__device__ __forceinline__ void fast_lz_tile(const byte *src, unsigned raw, byte *dst, unsigned *records) {
    alignas(16) __shared__ uint16_t table[Slots];
    const unsigned rec = fast_lz_tile_core<Slots, Tile, true>(src, raw, dst, table);
    if ((threadIdx.x & 31u) == 0u) records[blockIdx.x] = rec;
}

__device__ __forceinline__ size_t device_compress_bound(size_t size) {
    const size_t tiles = size ? (size - 1u) / max_tile + 1u : 0u;
    const size_t overhead = sizeof(magic) + (tiles + 1u) * record;
    if (size > ~size_t(0) - overhead) return 0u;
    return size + overhead;
}

__device__ __forceinline__ unsigned warp_adler32(const byte *src, unsigned raw) {
    const unsigned lane = threadIdx.x & 31u;
    unsigned a = 0u;
    unsigned long long weighted = 0ull;
    if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
        const unsigned wn = raw >> 2;
        const auto *wp = reinterpret_cast<const unsigned *>(src);
        for (unsigned wi = lane; wi < wn; wi += 32u) {
            const unsigned word = __ldg(wp + wi);
            const unsigned w0 = raw - (wi << 2);
            const unsigned b0 = word & 255u;
            const unsigned b1 = (word >> 8) & 255u;
            const unsigned b2 = (word >> 16) & 255u;
            const unsigned b3 = word >> 24;
            a += b0 + b1 + b2 + b3;
            weighted += static_cast<unsigned long long>(b0) * w0 +
                        static_cast<unsigned long long>(b1) * (w0 - 1u) +
                        static_cast<unsigned long long>(b2) * (w0 - 2u) +
                        static_cast<unsigned long long>(b3) * (w0 - 3u);
        }
        const unsigned tail0 = wn << 2;
        for (unsigned i = tail0 + lane; i < raw; i += 32u) {
            const unsigned v = __ldg(src + i);
            a += v;
            weighted += static_cast<unsigned long long>(v) * (raw - i);
        }
    } else {
        for (unsigned i = lane; i < raw; i += 32u) {
            const unsigned v = __ldg(src + i);
            a += v;
            weighted += static_cast<unsigned long long>(v) * (raw - i);
        }
    }
    unsigned b = static_cast<unsigned>(weighted % 65521ull);
    #pragma unroll
    for (unsigned d = 16u; d; d >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, d);
        b += __shfl_down_sync(0xffffffffu, b, d);
    }
    return (((b + raw) % 65521u) << 16) | ((a + 1u) % 65521u);
}

__device__ __forceinline__ void write_fulg_v7_magic(byte *dst) {
    dst[0] = 'F'; dst[1] = 'U'; dst[2] = 'L'; dst[3] = 'G';
    dst[4] = 7;   dst[5] = 0;   dst[6] = 0;   dst[7] = 0;
}

__device__ __forceinline__ void write_fulg_eof(byte *dst) {
    for (unsigned i = 0u; i < record; ++i) dst[i] = 0;
}

// Single-warp-per-chunk GPU-native batched Fast compressor for chunks <= 16 KiB.
// Zero scratch VRAM, zero host synchronization, 12 CTAs/SM occupancy.
__global__ void fast_batch_compress_1warp_kernel(
    const void *const *d_srcs, const size_t *d_src_sizes,
    void *const *d_dsts, const size_t *d_dst_capacities,
    size_t *d_written, int32_t *d_statuses, size_t count) {
    const size_t idx = size_t(blockIdx.x) + size_t(blockIdx.y) * size_t(gridDim.x);
    if (idx >= count) return;
    const unsigned lane = threadIdx.x;
    const size_t raw_sz = d_src_sizes[idx];
    const size_t cap = d_dst_capacities[idx];
    const byte *src = static_cast<const byte *>(d_srcs[idx]);
    byte *dst = static_cast<byte *>(d_dsts[idx]);

    auto fail = [&](fg_status st) {
        if (!lane) {
            d_written[idx] = 0u;
            if (d_statuses) d_statuses[idx] = int32_t(st);
        }
    };
    if (raw_sz > max_tile) { fail(FG_INVALID_ARGUMENT); return; }
    if ((!src && raw_sz) || !dst) { fail(FG_INVALID_ARGUMENT); return; }
    const size_t bound = device_compress_bound(raw_sz);
    if (!bound || cap < bound) { fail(FG_NO_SPACE); return; }

    if (!lane) write_fulg_v7_magic(dst);
    if (raw_sz == 0u) {
        if (!lane) {
            write_fulg_eof(dst + 8u);
            d_written[idx] = 20u;
            if (d_statuses) d_statuses[idx] = int32_t(FG_OK);
        }
        return;
    }

    const unsigned raw = unsigned(raw_sz);
    alignas(16) __shared__ uint16_t table[2048];
    const unsigned rec = fast_lz_tile_core<2048, max_tile, false>(src, raw, dst + 20u, table);
    const unsigned flags = rec & repeat_flag;
    const unsigned payload = (rec & ~repeat_flag) - record;
    if (payload == raw) {
        for (unsigned i = lane; i < raw; i += 32u) dst[20u + i] = __ldg(src + i);
    }
    const unsigned adler = warp_adler32(src, raw);
    if (!lane) {
        put32(dst + 8u, raw);
        put32(dst + 12u, payload == raw ? raw : (payload | flags));
        put32(dst + 16u, adler);
        write_fulg_eof(dst + 20u + payload);
        d_written[idx] = size_t(20u) + payload + record;
        if (d_statuses) d_statuses[idx] = int32_t(FG_OK);
    }
}

// Multi-warp-per-chunk GPU-native batched Fast compressor for arbitrary chunk sizes
// (64 KiB -> 4 warps, >64 KiB -> 8 warps for 24 warps/SM occupancy and half the waves).
// Compresses Warps tiles/wave directly inside d_dsts[idx] and compacts in-place
// with direct non-overlapping copy (falling back to unioned SMEM only on overlap)
// and zero scratch VRAM.
template<unsigned Warps>
__global__ void fast_batch_compress_nwarp_kernel(
    const void *const *d_srcs, const size_t *d_src_sizes,
    void *const *d_dsts, const size_t *d_dst_capacities,
    size_t *d_written, int32_t *d_statuses, size_t count) {
    constexpr unsigned Threads = Warps * 32u;
    const size_t idx = size_t(blockIdx.x) + size_t(blockIdx.y) * size_t(gridDim.x);
    if (idx >= count) return;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    const size_t raw_sz = d_src_sizes[idx];
    const size_t cap = d_dst_capacities[idx];
    const byte *src = static_cast<const byte *>(d_srcs[idx]);
    byte *dst = static_cast<byte *>(d_dsts[idx]);

    auto fail = [&](fg_status st) {
        if (!tid) {
            d_written[idx] = 0u;
            if (d_statuses) d_statuses[idx] = int32_t(st);
        }
    };
    if ((!src && raw_sz) || !dst) { fail(FG_INVALID_ARGUMENT); return; }
    const size_t bound = device_compress_bound(raw_sz);
    if (!bound || cap < bound) { fail(FG_NO_SPACE); return; }

    if (!tid) write_fulg_v7_magic(dst);
    if (raw_sz == 0u) {
        if (!tid) {
            write_fulg_eof(dst + 8u);
            d_written[idx] = 20u;
            if (d_statuses) d_statuses[idx] = int32_t(FG_OK);
        }
        return;
    }

    union alignas(16) SharedWork {
        uint16_t tables[Warps][2048];
        byte stage[max_tile];
    };
    __shared__ SharedWork work;
    __shared__ unsigned s_rec[Warps], s_adler[Warps], s_raw[Warps];

    const size_t total_tiles = (raw_sz - 1u) / max_tile + 1u;
    size_t out_pos = 8u;
    for (size_t t0 = 0u; t0 < total_tiles; t0 += Warps) {
        const unsigned wave_n = unsigned(min(size_t(Warps), total_tiles - t0));
        const size_t wave_base = out_pos;
        if (warp < wave_n) {
            const size_t tile_idx = t0 + warp;
            const size_t src_off = tile_idx * max_tile;
            const unsigned raw_t = unsigned(min(size_t(max_tile), raw_sz - src_off));
            const byte *tsrc = src + src_off;
            byte *tdst = dst + wave_base + size_t(warp) * (max_tile + record) + record;
            const unsigned rec = fast_lz_tile_core<2048, max_tile, false>(tsrc, raw_t, tdst, work.tables[warp]);
            const unsigned adler = warp_adler32(tsrc, raw_t);
            if (!lane) {
                s_rec[warp] = rec;
                s_adler[warp] = adler;
                s_raw[warp] = raw_t;
            }
        }
        __syncthreads();

        for (unsigned w = 0u; w < wave_n; ++w) {
            const unsigned rec = s_rec[w];
            const unsigned flags = rec & repeat_flag;
            const unsigned payload = (rec & ~repeat_flag) - record;
            const unsigned raw_t = s_raw[w];
            const size_t src_off = (t0 + w) * max_tile;
            byte *dst_rec = dst + out_pos;
            byte *dst_body = dst_rec + record;

            if (payload == raw_t) {
                const byte *tsrc = src + src_off;
                for (unsigned i = tid; i < raw_t; i += Threads) dst_body[i] = __ldg(tsrc + i);
            } else if (w > 0u) {
                const byte *src_body = dst + wave_base + size_t(w) * (max_tile + record) + record;
                if (dst_body != src_body) {
                    if (dst_body + payload <= src_body) {
                        for (unsigned i = tid; i < payload; i += Threads) dst_body[i] = src_body[i];
                    } else {
                        for (unsigned i = tid; i < payload; i += Threads) work.stage[i] = src_body[i];
                        __syncthreads();
                        for (unsigned i = tid; i < payload; i += Threads) dst_body[i] = work.stage[i];
                    }
                }
            }
            if (!tid) {
                put32(dst_rec, raw_t);
                put32(dst_rec + 4u, payload == raw_t ? raw_t : (payload | flags));
                put32(dst_rec + 8u, s_adler[w]);
            }
            out_pos += size_t(record) + payload;
            __syncthreads();
        }
    }
    if (!tid) {
        write_fulg_eof(dst + out_pos);
        d_written[idx] = out_pos + record;
        if (d_statuses) d_statuses[idx] = int32_t(FG_OK);
    }
}

template<unsigned Slots, unsigned Tile>
__global__ void fast_lz_warp(const byte *input, unsigned size, byte *scratch, unsigned *records) {
    const unsigned start = blockIdx.x * Tile;
    if (start < size)
        fast_lz_tile<Slots, Tile>(input + start, min(Tile, size - start), scratch + start, records);
}

__global__ void fast_lz_warp_coalesced(const byte *input, const FastBatchTile *tiles,
                                       byte *scratch, unsigned *records) {
    const auto tile = tiles[blockIdx.x];
    fast_lz_tile<4096, max_tile>(input + tile.src_off, tile.raw_len, scratch + tile.dst_off, records);
}

constexpr unsigned price_unit = 16;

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
#include "wavefront_parse.cuh"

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

#include "adaptive_entropy.cuh"
constexpr size_t align256(size_t bytes) {
    return (bytes + 255u) & ~size_t(255u);
}

#include "v16_encoder.cuh"

template<bool device_output>
__global__ void pack(const byte *input, unsigned size, unsigned tile_size,
                     const byte *scratch, const unsigned *records,
                     const unsigned *offsets, byte *packed,
                     const size_t *archive_cursor,
                     bool compact_raw) {
    const unsigned start = blockIdx.x * tile_size;
    const unsigned raw = min(tile_size, size - start);
    const unsigned rec_word = records[blockIdx.x];
    const unsigned flags = rec_word & repeat_flag;
    const unsigned payload = (rec_word & ~repeat_flag) - record;
    const byte *src = input + start;
    if constexpr (device_output) {
        if (archive_cursor) packed += *archive_cursor;
    }
    byte *dst = packed + offsets[blockIdx.x];
    const byte *body = payload == raw ? src : scratch + start;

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
        put32(dst + 4, payload == raw ? raw : (payload | flags));
        put32(dst + 8, ((b % 65521) << 16) | (a % 65521));
    }
}

__device__ unsigned transfer_length(const unsigned *lengths, unsigned count, unsigned index,
                                    unsigned compact_raw_size) {
    if (index >= count) return 0u;
    const unsigned length = lengths[index] & ~repeat_flag;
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

constexpr bool is_ranked_preset(fg_preset preset) {
    return preset == FG_HIGH || preset == FG_FAST;
}

cudaError_t sort_workspace_size(GpuEncoder &enc, unsigned input) {
    const unsigned sort_items = enc.preset == FG_HIGH ? cover_count_dense(input)
                                                      : cover_count(input);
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

constexpr unsigned ranked_key_capacity(unsigned tiles, bool dense) {
    const unsigned capacity = tiles * max_tile;
    return dense ? cover_count_dense(capacity) : cover_count(capacity);
}

byte *ranked_anchor_offsets(const GpuEncoder &enc) {
    return reinterpret_cast<byte *>(enc.positions[1] +
                                    ranked_key_capacity(enc.tiles, enc.preset == FG_HIGH));
}

cudaError_t find_sorted_matches(GpuEncoder &enc, const byte *input, unsigned size) {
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
    // Keep the selected offsets beyond both possible radix outputs through pricing.
    auto *offsets = ranked_anchor_offsets(enc);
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
    err = cudaMemsetAsync(enc.prepared, 0, size_t(num_keys) * sizeof(uint2), enc.stream);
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
}

constexpr bool ranked_layout_fits() {
    for (unsigned cap = 1; cap <= batch / max_tile; ++cap) {
        const size_t prices = v16_enc::Workspace::pricing_bytes(cap);
        const size_t meta_off = v16_enc::Workspace::meta_offset(cap);
        // Pricing and metadata grow monotonically with the active tile count.
        // Bound the key span by its tile streams alone for either entropy path,
        // and use the smaller Fast directory to bound both offset starts.
        if (prices > meta_off || v16_enc::Workspace::sequence_bytes<true>(cap) > prices ||
            prices > size_t(cap) * max_tile * 2u +
                         size_t(ranked_key_capacity(cap, false)) * sizeof(unsigned))
            return false;
        const size_t dense_offsets_floor = align256(size_t(cap) * max_tile * 2u) +
                                           size_t(ranked_key_capacity(cap, true)) * sizeof(unsigned);
        if (prices != v16_reparse::pricing_bytes(cap) || v16_reparse::layout(cap).stats_offset != meta_off ||
            dense_offsets_floor != v16_reparse::ranked_anchor_offsets_bytes(cap) ||
            !v16_reparse::fits(cap, cap))
            return false;
    }
    return true;
}
static_assert(ranked_layout_fits());

size_t layout_buffers(GpuEncoder &enc, unsigned count) {
    const unsigned input = count * max_tile;
    const unsigned output = input + count * record;
    size_t bytes = 0;
    const auto take = [&](size_t size) -> byte * {
        const size_t begin = align256(bytes);
        bytes = begin + size;
        return enc.arena ? enc.arena + begin : nullptr;
    };
    const bool ranked = is_ranked_preset(enc.preset);
    if (!enc.device_only || ranked) enc.input = take(input);
    if (!ranked) {
        enc.scratch = take(input);
        if (!enc.device_only) enc.packed = take(output);
    } else {
        const size_t full = size_t(input) * sizeof(unsigned);
        const bool dense = enc.preset == FG_HIGH;
        const size_t keys_count = ranked_key_capacity(count, dense);
        const size_t sorted = keys_count * sizeof(unsigned);
        const size_t price_span = v16_enc::Workspace::meta_offset(count);
        const size_t route_keys = size_t(std::clamp(input >> 4, 1u << 13, 1u << 19)) * sizeof(unsigned);
        const unsigned num_sb = (count + superblock_tiles - 1u) / superblock_tiles;
        const size_t route_stats = ae::make_workspace(nullptr, count, num_sb).bytes;
        const size_t local_matches = size_t(input) * sizeof(uint16_t);
        const size_t tile_streams = size_t(input) * 2u;
        const size_t high_sequences = dense ? v16_enc::Workspace::sequence_bytes<true>(count) : 0u;
        const size_t position_sequences = dense ? high_sequences
            : 2u * v16_enc::Workspace::sequence_bytes<false>(count);
        const size_t key_span = align256(std::max({sorted, route_keys, tile_streams, high_sequences}));
        const size_t anchor_list = size_t(ae::route_anchor_capacity(input)) * sizeof(uint2);
        const size_t positions_and_offsets = sorted + keys_count;
        const size_t meta_bytes = v16_enc::Workspace::meta_bytes(count);
        const size_t pos1_span = align256(std::max({positions_and_offsets, anchor_list, size_t(input), meta_bytes}));
        // Pricing can extend through the dead radix positions up to the anchor
        // offsets. Tile emission keeps its metadata after the live pricing trace.
        auto *const combined = take(std::max(key_span + pos1_span, price_span + meta_bytes));
        enc.scratch = combined;
        enc.entropy = combined ? combined + input : nullptr;
        enc.keys[0] = reinterpret_cast<unsigned *>(combined);
        enc.positions[1] = combined ? reinterpret_cast<unsigned *>(combined + key_span) : nullptr;
        enc.positions[0] = reinterpret_cast<unsigned *>(
            take(std::max({sorted, route_stats, local_matches, position_sequences})));
        enc.keys[1] = reinterpret_cast<unsigned *>(take(full));
        // Ranked batches use this range for radix sort, then predecessors
        // through pricing, then tile streams through histogram assembly.
        // The adaptive route uses it through hot-local entropy coding.
        // Packing starts after those consumers on the same stream.
        const size_t matches = keys_count * sizeof(uint2);
        auto *const rank_scratch = take(std::max({matches, enc.sort_size, tile_streams,
                                                  size_t(enc.device_only ? input : output)}));
        enc.prepared = reinterpret_cast<uint2 *>(rank_scratch);
        enc.sort = rank_scratch;
        if (!enc.device_only) enc.packed = rank_scratch;
    }
    enc.lengths = reinterpret_cast<unsigned *>(take((count + 1u) * sizeof(unsigned)));
    enc.offsets = reinterpret_cast<unsigned *>(take((count + 1u) * sizeof(unsigned)));
    enc.bcj_adler = reinterpret_cast<unsigned *>(take(v16::max_sbs_per_batch * sizeof(unsigned)));
    return bytes;
}

constexpr size_t host_pin_promote_bytes = 32u << 20;

byte *alloc_pageable_host(size_t bytes) {
    return static_cast<byte *>(fg::alloc_page_aligned(bytes));
}

cudaError_t reserve_host(GpuEncoder &enc, size_t needed, bool want_pinned) {
    if (!needed) return cudaSuccess;
    if (enc.host && enc.host_capacity >= needed) {
        if (!want_pinned || enc.host_pinned || enc.host_registered) return cudaSuccess;
        if (cudaHostRegister(enc.host, enc.host_capacity, cudaHostRegisterDefault) == cudaSuccess) {
            enc.host_registered = true;
            return cudaSuccess;
        }
        cudaGetLastError();
#ifdef _WIN32
        byte *pinned = nullptr;
        if (cudaMallocHost(&pinned, enc.host_capacity) == cudaSuccess) {
            fg::free_page_aligned(enc.host);
            enc.host = pinned;
            enc.host_pinned = true;
            return cudaSuccess;
        }
        cudaGetLastError();
#endif
        return cudaSuccess;
    }
    enc.release_host_buffer();
    if (want_pinned) {
        if (byte *pages = alloc_pageable_host(needed)) {
            if (cudaHostRegister(pages, needed, cudaHostRegisterDefault) == cudaSuccess) {
                enc.host = pages;
                enc.host_capacity = needed;
                enc.host_registered = true;
                return cudaSuccess;
            }
            cudaGetLastError();
#ifdef _WIN32
            if (cudaMallocHost(&enc.host, needed) == cudaSuccess) {
                fg::free_page_aligned(pages);
                enc.host_capacity = needed;
                enc.host_pinned = true;
                return cudaSuccess;
            }
            cudaGetLastError();
#endif
            enc.host = pages;
            enc.host_capacity = needed;
            return cudaSuccess;
        }
    }
    byte *pages = alloc_pageable_host(needed);
    if (!pages) return cudaErrorMemoryAllocation;
    enc.host = pages;
    enc.host_capacity = needed;
    return cudaSuccess;
}

cudaError_t reserve(GpuEncoder &enc, unsigned count, bool shared_staging = false,
                    bool need_host = true) {
    const unsigned tiles = count < enc.tiles ? enc.tiles : count;
    const unsigned input = tiles * max_tile;
    const size_t host_bytes = (!enc.device_only && !shared_staging && need_host)
                                  ? size_t(input) + size_t(tiles) * record
                                  : 0u;
    const bool want_pinned = enc.completed_host_bytes >= host_pin_promote_bytes;
    if (count > enc.tiles) {
        enc.release_device_buffers();
        cudaError_t err;
        if ((is_ranked_preset(enc.preset) && (err = sort_workspace_size(enc, input)) != cudaSuccess) ||
            (err = cudaMalloc(&enc.arena, layout_buffers(enc, count))) != cudaSuccess) {
            enc.release_device_buffers();
            return err;
        }
        enc.arena_bytes = layout_buffers(enc, count);
        enc.tiles = count;
    }
    if (host_bytes) return reserve_host(enc, host_bytes, want_pinned);
    return cudaSuccess;
}

#ifndef FG_CUDA_ARCHS_STR
#define FG_CUDA_ARCHS_STR "unknown"
#endif

fg_status status(cudaError_t err) {
    if (err == cudaSuccess) return FG_OK;
    const fg_status res = err == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
    if (err == cudaErrorNoKernelImageForDevice) {
        int dev = -1, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            fg::set_last_error_detail(
                res, 0, int(err),
                "CUDA error %d (%s): no kernel image for sm_%d%d (binary built for: %s) — "
                "use the portable CUDA release or rebuild with -DCMAKE_CUDA_ARCHITECTURES=%d%d",
                int(err), cudaGetErrorName(err), major, minor, FG_CUDA_ARCHS_STR, major, minor);
            return res;
        }
        cudaGetLastError();
    } else if (err == cudaErrorMemoryAllocation) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            fg::set_last_error_detail(
                res, 0, int(err),
                "CUDA error %d (%s): out of GPU memory (%.0f MiB free / %.0f MiB total)",
                int(err), cudaGetErrorName(err),
                double(free_b) / (1024.0 * 1024.0), double(total_b) / (1024.0 * 1024.0));
            return res;
        }
        cudaGetLastError();
    }
    fg::set_last_error_detail(res, 0, int(err), "CUDA error %d (%s): %s", int(err),
                              cudaGetErrorName(err), cudaGetErrorString(err));
    return res;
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
        if (!api.get || !api.set) {
            fg::set_last_error_detail(FG_GPU_ERROR, 0, 0,
                                      "CUDA driver context entry points unavailable");
            return;
        }
        const CUresult rc = api.get(&previous);
        if (rc == CUDA_SUCCESS) result = FG_OK;
        else fg::set_last_error_detail(FG_GPU_ERROR, 0, int(rc),
                                       "cuCtxGetCurrent failed (CUresult %d)", int(rc));
    }

    explicit CudaContextScope(CUcontext context, int fallback_device = -1) : CudaContextScope() {
        if (result != FG_OK || context == previous) return;
        restore = true;
        const CUresult rc = api.set(context);
        if (rc != CUDA_SUCCESS) {
            // Destruction can retry through the runtime only for the same primary context.
            CUcontext primary = nullptr;
            if (fallback_device < 0 || select_primary(fallback_device, primary) != FG_OK ||
                primary != context) {
                fg::set_last_error_detail(FG_GPU_ERROR, 0, int(rc),
                                          "cuCtxSetCurrent failed (CUresult %d)", int(rc));
                result = FG_GPU_ERROR;
            }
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
        const CUresult rc = api.get(&context);
        if (rc != CUDA_SUCCESS || !context) {
            fg::set_last_error_detail(FG_GPU_ERROR, 0, int(rc),
                                      "cuCtxGetCurrent returned no primary context on device %d (CUresult %d)",
                                      device, int(rc));
            return FG_GPU_ERROR;
        }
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

namespace {
fg_status configure_preset_kernels(fg_preset preset) {
    cudaFuncAttributes attributes{};
    const auto prefer_smem = [](const void *kernel) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess)
            cudaGetLastError();
    };
    if (fg::is_fbw(preset)) return FG_OK;
    if (preset == FG_LZ) {
        const auto result = cudaFuncGetAttributes(&attributes, fast_lz_warp<4096, max_tile>);
        if (result != cudaSuccess) return status(result);
        prefer_smem(reinterpret_cast<const void *>(fast_lz_warp<4096, max_tile>));
        prefer_smem(reinterpret_cast<const void *>(fast_lz_warp_coalesced));
        return FG_OK;
    }
    if (preset == FG_FAST) {
        const auto result = cudaFuncGetAttributes(&attributes, price_segments_cover<false, false>);
        if (result != cudaSuccess) return status(result);
        prefer_smem(reinterpret_cast<const void *>(price_segments_cover<false, false>));
        prefer_smem(reinterpret_cast<const void *>(sorted_matches_staged_cover<false>));
        prefer_smem(reinterpret_cast<const void *>(v16_enc::encode_streams_kernel<false>));
        prefer_smem(reinterpret_cast<const void *>(v16_enc::assemble_and_histogram<false>));
        return FG_OK;
    }
    const auto result = cudaFuncGetAttributes(&attributes, price_segments_cover<true, false>);
    if (result != cudaSuccess) return status(result);
    prefer_smem(reinterpret_cast<const void *>(prep_tiles_cover<true>));
    prefer_smem(reinterpret_cast<const void *>(price_segments_cover<true, false>));
    prefer_smem(reinterpret_cast<const void *>(price_segments_cover<true, true>));
    prefer_smem(reinterpret_cast<const void *>(sorted_matches_staged_cover<true>));
    prefer_smem(reinterpret_cast<const void *>(v16_enc::encode_streams_kernel<true>));
    prefer_smem(reinterpret_cast<const void *>(v16_enc::assemble_and_histogram<true>));
    return FG_OK;
}
} // namespace

fg_status fg::gpu_create(GpuEncoder **encoder, fg_preset preset, int device) {
#ifndef FG_BWT
    if (fg::is_fbw(preset)) return FG_UNSUPPORTED;
#endif
    if (device == -1) device = 0;
    int device_count = 0;
    auto result = cudaGetDeviceCount(&device_count);
    if (result != cudaSuccess) return status(result);
    if (device < 0 || device >= device_count) {
        fg::set_last_error_detail(FG_GPU_ERROR, 0, 0,
                                  "CUDA device %d out of range (found %d device%s)",
                                  device, device_count, device_count == 1 ? "" : "s");
        return FG_GPU_ERROR;
    }
    int major = 0, minor = 0;
    result = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (result == cudaSuccess)
        result = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (result != cudaSuccess) {
        if (result == cudaErrorInvalidDevice) cudaGetLastError();
        return status(result);
    }
    if (major * 10 + minor < 75) {
        fg::set_last_error_detail(
            FG_UNSUPPORTED, 0, 0,
            "CUDA device %d compute capability %d.%d is below minimum 7.5 (Turing)",
            device, major, minor);
        return FG_UNSUPPORTED;
    }
    const uint64_t vram_cap = fg_get_vram_limit();
    if (vram_cap > 0u) {
        const uint64_t min_vram = fg::is_fbw(preset) ? (1536ULL << 20)
            : preset == FG_LZ ? (128ULL << 20)
            : preset == FG_FAST ? (480ULL << 20) : (540ULL << 20);
        if (vram_cap < min_vram) {
            fg::set_last_error_detail(
                FG_NO_MEMORY, 0, 0,
                "preset requires at least %llu MiB VRAM, exceeding VRAM limit of %llu MiB",
                static_cast<unsigned long long>(min_vram >> 20),
                static_cast<unsigned long long>(vram_cap >> 20));
            return FG_NO_MEMORY;
        }
    }
    CudaContextScope current;
    CUcontext context = nullptr;
    const auto selected = current.select_primary(device, context);
    if (selected != FG_OK) return selected;
    const auto configured = configure_preset_kernels(preset);
    if (configured != FG_OK) return configured;
    auto *ctx = new (std::nothrow) GpuEncoder;
    if (!ctx) return FG_NO_MEMORY;
    ctx->device = device;
    ctx->context = context;
    ctx->preset = preset;
    {
        int sm = 0, bus = 0, clk = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sm > 0)
            ctx->sm_count = static_cast<unsigned>(sm);
        else
            cudaGetLastError();
        if (cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, device) == cudaSuccess && bus > 0)
            ctx->bus_bits = static_cast<unsigned>(bus);
        else
            cudaGetLastError();
        if (cudaDeviceGetAttribute(&clk, cudaDevAttrMemoryClockRate, device) == cudaSuccess && clk > 0)
            ctx->mem_clock_khz = static_cast<unsigned>(clk);
        else
            cudaGetLastError();
    }
    result = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (result != cudaSuccess) {
        delete ctx;
        return status(result);
    }
#ifdef FG_BWT
    if (fg::is_fbw(preset)) {
        size_t free_bytes, total;
        result = cudaMemGetInfo(&free_bytes, &total);
        if (result != cudaSuccess) {
            gpu_destroy(ctx);
            return status(result);
        }
        if (vram_cap > 0u && vram_cap < free_bytes) free_bytes = static_cast<size_t>(vram_cap);
        // libcubwt uses about 20.5 bytes per input byte. Leave room
        // for the optional LZ trial and allocations by other clients.
        if (free_bytes >= (14ull << 30)) ctx->extreme_limit = 1u << 30;
        else if (free_bytes >= (12ull << 30)) ctx->extreme_limit = 512u << 20;
        else if (free_bytes >= (6ull << 30)) ctx->extreme_limit = 256u << 20;
        else if (free_bytes >= (3ull << 30)) ctx->extreme_limit = 128u << 20;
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

fg_status fg::gpu_trim(GpuEncoder *encoder) {
    if (!encoder) return FG_OK;
    const CudaContextScope current(encoder->context, encoder->device);
    if (current.result != FG_OK) {
        cudaGetLastError();
        return current.result;
    }
    fg_status result = FG_OK;
    const auto sync = cudaStreamSynchronize(encoder->stream);
    if (sync != cudaSuccess) result = status(sync);
#ifdef FG_BWT
    if (encoder->hybrid) {
        const auto fbw_status = fbw::trim_encoder(encoder->hybrid);
        if (result == FG_OK && fbw_status != FG_OK) result = fbw_status;
    }
#endif
    encoder->release_buffers();
    encoder->completed_host_bytes = 0;
    return result;
}

void fg::gpu_device_reset(int device) {
    if (device < 0) device = 0;
    if (cudaSetDevice(device) == cudaSuccess) {
        cudaDeviceReset();
    }
    cudaGetLastError();
}

void fg::gpu_destroy(GpuEncoder *encoder) {
    if (!encoder) return;
    const CudaContextScope current(encoder->context, encoder->device);
    if (current.result == FG_OK) {
#ifdef FG_BWT
        fbw::destroy_encoder(encoder->hybrid);
#endif
        encoder->release_buffers();
        if (encoder->host_route) {
            cudaFreeHost(encoder->host_route);
            encoder->host_route = nullptr;
        }
#ifdef FG_BENCHMARK
        for (auto event : encoder->marks)
            if (event) cudaEventDestroy(event);
#endif
        if (encoder->archive_ready) cudaEventDestroy(encoder->archive_ready);
        cudaStreamDestroy(encoder->stream);
    } else {
        if (encoder->host) {
            if (encoder->host_registered) {
                if (cudaHostUnregister(encoder->host) == cudaSuccess) fg::free_page_aligned(encoder->host);
            } else if (encoder->host_pinned) {
                cudaFreeHost(encoder->host);
            } else {
                fg::free_page_aligned(encoder->host);
            }
            encoder->host = nullptr;
        }
        if (encoder->host_route) {
            cudaFreeHost(encoder->host_route);
            encoder->host_route = nullptr;
        }
        cudaGetLastError();
    }
    delete encoder;
}

fg_status fg::gpu_create_lazy_peer(GpuEncoder **peer, const GpuEncoder &encoder) {
    *peer = nullptr;
    if (fg::is_fbw(encoder.preset)) return gpu_create(peer, encoder.preset, encoder.device);
    const CudaContextScope current(encoder.context, encoder.device);
    if (current.result != FG_OK) return current.result;
    auto *ctx = new (std::nothrow) GpuEncoder;
    if (!ctx) return FG_NO_MEMORY;
    ctx->device = encoder.device;
    ctx->context = encoder.context;
    ctx->preset = encoder.preset;
    const auto err = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        delete ctx;
        return status(err);
    }
    *peer = ctx;
    return FG_OK;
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
    if (err == cudaSuccess && synced == cudaSuccess) enc.completed_host_bytes += bytes;
    result = enc.host;
    return status(err == cudaSuccess ? synced : err);
}

fg_status fg::gpu_create_peer(GpuEncoder **peer, const GpuEncoder &encoder, bool shared_staging) {
    if (!is_ranked_preset(encoder.preset) && encoder.preset != FG_LZ && !shared_staging)
        return FG_UNSUPPORTED;
    auto result = gpu_create_lazy_peer(peer, encoder);
    if (result != FG_OK) {
        cudaGetLastError();
        return result;
    }
    const CudaContextScope current((*peer)->context);
    result = current.result;
    if (result == FG_OK)
        result = status(reserve(**peer, batch / max_tile, shared_staging));
    if (result != FG_OK) {
        gpu_destroy(*peer);
        *peer = nullptr;
        cudaGetLastError();
    }
    return result;
}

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

unsigned fg::gpu_extreme_limit(const GpuEncoder &encoder) { return encoder.extreme_limit; }

void fg::gpu_device_profile(const GpuEncoder &encoder, unsigned &sm_count,
                            unsigned &bus_bits, unsigned &mem_clock_khz) noexcept {
    sm_count = encoder.sm_count;
    bus_bits = encoder.bus_bits;
    mem_clock_khz = encoder.mem_clock_khz;
}

byte *fg::gpu_allocate_upload_slab(const GpuEncoder &encoder, size_t bytes, bool &registered) {
    registered = false;
    if (is_fbw(encoder.preset)) return nullptr;
    const CudaContextScope current(encoder.context);
    if (current.result != FG_OK) return nullptr;
    byte *buffer = nullptr;
    if (void *pages = fg::alloc_page_aligned(bytes)) {
        if (cudaHostRegister(pages, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            registered = true;
            return static_cast<byte *>(pages);
        }
        cudaGetLastError();
        fg::free_page_aligned(pages);
    }
    if (cudaHostAlloc(&buffer, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return buffer;
}

void fg::gpu_free_upload_slab(const GpuEncoder &encoder, byte *buffer, bool registered) {
    const CudaContextScope current(encoder.context);
    if (current.result != FG_OK) return;
    if (registered) {
        if (cudaHostUnregister(buffer) == cudaSuccess) fg::free_page_aligned(buffer);
    } else {
        cudaFreeHost(buffer);
    }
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
    if (enc->host && (enc->host_pinned || enc->host_registered))
        result->pinned_bytes += enc->host_capacity;
    return FG_OK;
}
#endif

namespace {
constexpr unsigned encoding_version(fg_preset preset) {
    if (preset == FG_HIGH) return v16::version_v19;
    if (preset == FG_FAST) return v16::version_v17;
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
static cudaError_t launch_ranked_probe(GpuEncoder &enc, const byte *input, unsigned size,
                                       unsigned count, byte *host_output,
                                       void *&route_dst, unsigned &route_word) {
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
    cudaError_t err;
    if ((err = cudaMemsetAsync(enc.keys[0], 0xff, size_t(anchor_slots) * sizeof(unsigned),
                               enc.stream)) != cudaSuccess ||
        (err = cudaMemsetAsync(enc.positions[0], 0, ws.zero_bytes, enc.stream)) != cudaSuccess)
        return err;
    ae::probe_tiles_fast<<<count, 128, 0, enc.stream>>>(
        input, size, enc.keys[0], anchor_log, anchor_list, anchor_cap,
        ws.stats, ws.tile_m8, ws.tile_hot, ws.batch_hist, ws.sb_coinc, ws.sb_pairs);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    ae::decide_batch_route_early<<<1, 256, 0, enc.stream>>>(
        size, num_sb, ws.batch_hist, ws.sb_coinc, ws.sb_pairs, ws.stats);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    const unsigned anchor_blocks = count < 256u ? count : 256u;
    ae::probe_long_anchors_fast<<<anchor_blocks, 256, 0, enc.stream>>>(
        input, size, enc.keys[0], anchor_list, anchor_cap, ws.tile_hot, ws.stats);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    ae::scan_batch_bcj<device_output><<<ae::bcj_scan_blocks, 32, 0, enc.stream>>>(
        input, size, ws.stats);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    ae::decide_batch_route_final<<<1, 256, 0, enc.stream>>>(size, ws.stats, enc.lengths);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    if (!host_output && !enc.host_route) {
        if (cudaHostAlloc(&enc.host_route, sizeof(unsigned), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            enc.host_route = nullptr;
        }
    }
    route_dst = host_output ? static_cast<void *>(host_output)
              : (enc.host_route ? static_cast<void *>(enc.host_route)
                                : static_cast<void *>(&route_word));
    return cudaMemcpyAsync(route_dst, enc.lengths, sizeof(unsigned),
                           cudaMemcpyDeviceToHost, enc.stream);
}

template<bool device_output>
static fg_status compress_batch(GpuEncoder *encoder, const byte *src, unsigned size,
                                byte *dst, size_t capacity, unsigned *written,
                                const byte **borrowed, const DeviceArchiveBatch *device = nullptr,
                                byte *shared_staging = nullptr,
                                bool compact_raw = false,
                                bool probe_launched = false) {
    auto &enc = *encoder;
    cudaError_t err;
#ifdef FG_BWT
    if (enc.hybrid) return fbw::encode_member(enc.hybrid, src, size, dst, capacity, written);
#endif
    if constexpr (device_output) {
        if (!size) {
            advance_device_archive<device_output><<<1, 1, 0, enc.stream>>>(
                dst, device->written, nullptr, 0, encoding_version(enc.preset),
                device->first, device->last);
            return status(cudaGetLastError());
        }
    }
    const unsigned tile = max_tile, count = (size + tile - 1) / tile;
    const bool ranked = is_ranked_preset(enc.preset);
    const bool direct_host_dst = !device_output && !borrowed && !shared_staging &&
                                 !(enc.host_pinned || enc.host_registered);
    if (!probe_launched) {
        err = reserve(enc, count, shared_staging != nullptr, !direct_host_dst);
        if (err != cudaSuccess) return status(err);
    }
    // In-place stream staging receives output after the upload on this stream.
    byte *const host_output = shared_staging ? shared_staging : (direct_host_dst ? nullptr : enc.host);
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
    if (!probe_launched) {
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
    }
    bool used_fast_path = false;
    bool use_bcj = false;
    bool known_total = false;
    unsigned total = 0u;
    unsigned record_count = count;
    if (ranked && size >= 1024u) {
        const unsigned num_sb = (count + superblock_tiles - 1u) / superblock_tiles;
        const auto ws = ae::make_workspace(enc.positions[0], count, num_sb);
        unsigned route_word = ae::route_ranked;
        void *route_dst = host_output ? static_cast<void *>(host_output)
                        : (enc.host_route ? static_cast<void *>(enc.host_route)
                                          : static_cast<void *>(&route_word));
        if (!probe_launched) {
            if ((err = launch_ranked_probe<device_output>(
                     enc, input, size, count, host_output, route_dst, route_word)) != cudaSuccess)
                return fail(err);
        }
        if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess)
            return fail(err);
        if (route_dst != static_cast<void *>(&route_word))
            std::memcpy(&route_word, route_dst, sizeof(route_word));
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
            sppe::sppe_prep<<<num_sb, 256, 0, enc.stream>>>(
                input, size, count, ws.tile_m8, ws.tile_hot,
                ws.sb_info, ws.sppe_info, ws.any_direct,
                ws.rec_desc, enc.lengths, enc.entropy,
                ws.sb_freq, ws.sb_start, ws.sb_recip);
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
                ws.group_adler_a, ws.group_adler_b, ws.any_direct);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            ae::direct_rans_finalize<<<num_sb, 32, 0, enc.stream>>>(
                size, count, ws.sb_info, ws.group_words, ws.group_adler_a, ws.group_adler_b,
                ws.group_dst_off, ws.sb_adler, enc.entropy, ws.rec_desc, enc.lengths,
                ws.any_direct);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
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
            ae::pack_fast_parallel<device_output><<<count, 128, 0, enc.stream>>>(
                input, size, count, enc.scratch, enc.entropy,
                reinterpret_cast<const byte *>(enc.keys[1]), ws.sb_info,
                ws.group_words, ws.group_dst_off, ws.group_states, ws.sb_adler,
                enc.lengths, enc.offsets, ws.rec_desc, packed, archive_cursor,
                reinterpret_cast<const byte *>(enc.positions[1]), ws.sppe_info);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        }
    }
    if (!used_fast_path && ranked) {
        const byte *lz_input = input;
        if (use_bcj) {
            const unsigned num_sb = (count + v16::sb_tiles - 1u) / v16::sb_tiles;
            v16_enc::prepare_bcj_input_kernel<<<num_sb, 128, 0, enc.stream>>>(
                input, enc.input, size, enc.bcj_adler);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            lz_input = enc.input;
        }
        if ((err = find_sorted_matches(enc, lz_input, size)) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, lz_begin)) != cudaSuccess) return fail(err);
#endif
        const bool is_high = enc.preset == FG_HIGH;
        const auto wf = WavefrontScratch::from(enc.keys[0], count);
        auto *const local_near = reinterpret_cast<uint16_t *>(enc.positions[0]);
        const auto *offsets = ranked_anchor_offsets(enc);
        if (is_high) {
            prep_tiles_cover<true><<<count, 256, 0, enc.stream>>>(
                lz_input, size, enc.prepared, offsets,
                wf.literal_prices, wf.tile_seg_mask, wf.tile_greedy, local_near);
        } else {
            prep_tiles_cover<false><<<count, 256, 0, enc.stream>>>(
                lz_input, size, enc.prepared, offsets,
                wf.literal_prices, wf.tile_seg_mask, wf.tile_greedy, local_near);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, price_begin)) != cudaSuccess) return fail(err);
#endif
        if (is_high) {
            constexpr unsigned pilot_stride = 8u;
            const unsigned pilots = v16_reparse::total_pilot_count(count, pilot_stride);
            price_segments_cover<true, false><<<pilots * 8u, 128, 0, enc.stream>>>(
                lz_input, size, enc.prepared, offsets, local_near, enc.keys[0], enc.keys[1],
                count, pilot_stride);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            const auto reparse = v16_reparse::layout(count);
            const unsigned groups = v16_reparse::group_count(count);
            auto *const arena = reinterpret_cast<byte *>(enc.keys[0]);
            auto *const stats = reinterpret_cast<v16_reparse::Pass1Stats *>(arena + reparse.stats_offset);
            auto *const sub_stats = reinterpret_cast<v16_reparse::PilotSubStats *>(arena + reparse.sub_stats_offset);
            auto *const prices = reinterpret_cast<v16_reparse::Pass2Prices *>(arena + reparse.prices_offset);
            v16_enc::collect_pass1_stats_v18<<<pilots, 512, 0, enc.stream>>>(
                lz_input, size, enc.keys[1], enc.keys[0], stats, sub_stats, count, pilot_stride);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::reduce_pass1_prices_v18<<<groups, 256, 0, enc.stream>>>(
                count, pilot_stride, enc.keys[0], stats, sub_stats, prices, enc.offsets);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            price_segments_cover<true, true><<<count * 8u, 128, 0, enc.stream>>>(
                lz_input, size, enc.prepared, offsets, local_near, enc.keys[0], enc.keys[1], count, 1u, prices);
        } else {
            price_segments_cover<false, false><<<count * 8u, 128, 0, enc.stream>>>(
                lz_input, size, enc.prepared, offsets, local_near, enc.keys[0], enc.keys[1], count);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, emit_begin)) != cudaSuccess) return fail(err);
#endif
        const auto v16_work = v16_enc::Workspace::from(
            reinterpret_cast<byte *>(enc.prepared), enc.keys[0], enc.keys[1],
            enc.positions[0], count, is_high);
        const unsigned num_sb = (count + v16::sb_tiles - 1u) / v16::sb_tiles;
        const unsigned num_groups = (num_sb + v16::group_sbs - 1u) / v16::group_sbs;
        if (is_high) {
            v16_enc::emit_tiles_v16<true><<<count, 128, 0, enc.stream>>>(
                lz_input, size, enc.keys[1], enc.keys[0], v16_work, enc.offsets);
        } else {
            v16_enc::emit_tiles_v16<false><<<count, 128, 0, enc.stream>>>(
                lz_input, size, enc.keys[1], enc.keys[0], v16_work, nullptr);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, entropy_begin)) != cudaSuccess) return fail(err);
#endif
        if (is_high) {
            v16_enc::assemble_and_histogram<true><<<num_sb, 512, 0, enc.stream>>>(
                lz_input, size, count, v16_work, enc.offsets);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::normalize_and_serialize_groups<true><<<num_groups, v16::v18_num_models * 32u, 0, enc.stream>>>(
                num_sb, v16_work);
            if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
            v16_enc::encode_streams_kernel<true><<<dim3(2, v16_enc::stream_blocks, num_sb),
                                                   32 * v16_enc::stream_warps, 0, enc.stream>>>(v16_work);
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
            v16_enc::encode_streams_kernel<false><<<dim3(2, v16_enc::stream_blocks, num_sb),
                                                   32 * v16_enc::stream_warps, 0, enc.stream>>>(v16_work);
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
        if (is_high) {
            v16_enc::pack_v16_kernel<device_output, true><<<num_sb, 512, 0, enc.stream>>>(
                lz_input, num_sb, v16_work, enc.offsets, packed, archive_cursor, use_bcj, enc.bcj_adler);
        } else {
            v16_enc::pack_v16_kernel<device_output, false><<<num_sb, 512, 0, enc.stream>>>(
                lz_input, num_sb, v16_work, enc.offsets, packed, archive_cursor, use_bcj, enc.bcj_adler);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    } else if (!ranked) {
#ifdef FG_BENCHMARK
        if ((err = mark(enc, lz_begin)) != cudaSuccess) return fail(err);
#endif

        fast_lz_warp<4096, max_tile><<<count, 32, 0, enc.stream>>>(
            input, size, enc.scratch, enc.lengths);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
        if ((err = mark(enc, entropy_begin)) != cudaSuccess) return fail(err);
        if ((err = mark(enc, compact_begin)) != cudaSuccess) return fail(err);
#endif
        scan_record_offsets<<<1, 256, 0, enc.stream>>>(enc.lengths, enc.offsets, count,
                                                      compact_raw ? size : 0u);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        if ((err = wait_for_archive()) != cudaSuccess) return fail(err);
        pack<device_output><<<count, 128, 0, enc.stream>>>(input, size, tile, enc.scratch,
                                                         enc.lengths, enc.offsets, packed, archive_cursor,
                                                         compact_raw);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    }
    if constexpr (device_output) {
        advance_device_archive<device_output><<<1, 1, 0, enc.stream>>>(dst, device->written,
            known_total ? nullptr : enc.offsets + record_count, total, encoding_version(enc.preset),
            device->first, device->last);
        err = cudaGetLastError();
        return err == cudaSuccess ? FG_OK : fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, size_begin)) != cudaSuccess) return fail(err);
#endif
    void *const size_dst = host_output ? static_cast<void *>(host_output)
                                       : static_cast<void *>(&total);
    if (!known_total) {
        if ((err = cudaMemcpyAsync(size_dst, enc.offsets + record_count, sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, enc.stream)) != cudaSuccess)
            return fail(err);
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, size_end)) != cudaSuccess) return fail(err);
#endif
    if (!known_total) {
        if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
        if (host_output) std::memcpy(&total, host_output, sizeof(total));
        if (total > capacity) return FG_NO_SPACE;
    }
#ifdef FG_BENCHMARK
    if ((err = mark(enc, download_begin)) != cudaSuccess) return fail(err);
#endif
    byte *const download_dst = host_output ? host_output : dst;
    if ((err = cudaMemcpyAsync(download_dst, enc.packed, total, cudaMemcpyDeviceToHost,
                               enc.stream)) != cudaSuccess)
        return fail(err);
#ifdef FG_BENCHMARK
    if ((err = mark(enc, download_end)) != cudaSuccess) return fail(err);
#endif
    if ((err = cudaStreamSynchronize(enc.stream)) != cudaSuccess) return fail(err);
    enc.completed_host_bytes += size;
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
        if (is_ranked_preset(enc.preset) &&
            ((err = accumulate(enc, directory_begin, sort_begin, m.keys_ms)) != cudaSuccess ||
             (err = accumulate(enc, sort_begin, verify_begin, m.sort_ms)) != cudaSuccess ||
             (err = accumulate(enc, verify_begin, lz_begin, m.verify_ms)) != cudaSuccess))
            return fail(err);
        if (is_ranked_preset(enc.preset) &&
            ((err = accumulate(enc, lz_begin, price_begin, m.prep_ms)) != cudaSuccess ||
             (err = accumulate(enc, price_begin, emit_begin, m.price_ms)) != cudaSuccess ||
             (err = accumulate(enc, emit_begin, entropy_begin, m.emit_ms)) != cudaSuccess))
            return fail(err);
        ++m.batches;
    }
#endif
    if (borrowed) {
        *borrowed = host_output;
    } else if (host_output && host_output != dst) {
        std::memcpy(dst, host_output, total);
    }
    *written = total;
    return FG_OK;
}
} // namespace

fg_status fg::gpu_compress(GpuEncoder *encoder, const byte *src, unsigned size,
                           byte *dst, size_t capacity, unsigned *written,
                           const byte **borrowed, byte *shared_staging,
                           bool compact_raw) {
    if (encoder->device_only) return FG_INVALID_ARGUMENT;
    const CudaContextScope current(encoder->context);
    if (current.result != FG_OK) return current.result;
    return compress_batch<false>(encoder, src, size, dst, capacity, written, borrowed,
                                 nullptr, shared_staging, compact_raw);
}

#if defined(FG_BENCHMARK) || defined(FG_CUDA_DEVICE_API)
fg_status fg::gpu_create_device_encoder(GpuEncoder **encoder, fg_preset preset, int device) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    *encoder = nullptr;
    if (fg::is_fbw(preset)) return FG_UNSUPPORTED;
    if (preset != FG_LZ && preset != FG_FAST && preset != FG_HIGH) return FG_INVALID_ARGUMENT;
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
    {
        // Queue all input waits before the archive records reuse this event.
        // Internal queue streams are cudaStreamNonBlocking, so order against
        // caller_stream even when it is the default stream (NULL).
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
    const bool overlap_probes = used > 1 && is_ranked_preset(queues[0]->preset) && size > batch;
    auto prelaunch_probe = [&](GpuEncoder &q, const byte *src_ptr, unsigned bytes) -> fg_status {
        const unsigned tiles = (bytes + max_tile - 1u) / max_tile;
        cudaError_t err = reserve(q, tiles, false, false);
        if (err != cudaSuccess) return status(err);
        if (!q.host_route) {
            if (cudaHostAlloc(&q.host_route, sizeof(unsigned), cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                q.host_route = nullptr;
                return FG_UNSUPPORTED;
            }
        }
#ifdef FG_BENCHMARK
        if ((err = mark(q, upload_begin)) != cudaSuccess ||
            (err = mark(q, directory_begin)) != cudaSuccess)
            return status(err);
#endif
        void *route_dst = nullptr;
        unsigned dummy = 0u;
        err = launch_ranked_probe<true>(q, src_ptr, bytes, tiles, nullptr, route_dst, dummy);
        return err == cudaSuccess ? FG_OK : status(err);
    };
    bool cur_probed = false;
    if (overlap_probes) {
        const unsigned first_bytes = size < batch ? static_cast<unsigned>(size) : batch;
        if (first_bytes >= 1024u) {
            const auto st = prelaunch_probe(*queues[0], input, first_bytes);
            if (st == FG_OK) cur_probed = true;
            else if (st != FG_UNSUPPORTED) return fail(st);
        }
    }
    do {
        const size_t remaining = size - offset;
        const unsigned bytes = remaining < batch ? static_cast<unsigned>(remaining) : batch;
        const unsigned next_index = (index + 1 == used) ? 0 : index + 1;
        bool next_probed = false;
        if (overlap_probes && remaining > batch) {
            const size_t next_off = offset + bytes;
            const size_t next_rem = size - next_off;
            const unsigned next_bytes = next_rem < batch ? static_cast<unsigned>(next_rem) : batch;
            if (next_bytes >= 1024u) {
                const auto st = prelaunch_probe(*queues[next_index], input + next_off, next_bytes);
                if (st == FG_OK) next_probed = true;
                else if (st != FG_UNSUPPORTED) return fail(st);
            }
        }
        const DeviceArchiveBatch device{written, previous, offset == 0, remaining <= batch};
        auto &enc = *queues[index];
        const auto result = compress_batch<true>(&enc, input ? input + offset : nullptr, bytes,
            archive, capacity, nullptr, nullptr, &device, nullptr, false, cur_probed);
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
        index = next_index;
        cur_probed = next_probed;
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
    fg::clear_last_error();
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
    fg::clear_last_error();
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
    fg::clear_last_error();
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

fg_status fg_cuda_compress_batch(fg_cuda_encoder *encoder,
                                 const void *const *d_srcs, const size_t *d_src_sizes,
                                 void *const *d_dsts, const size_t *d_dst_capacities,
                                 size_t *d_written, int32_t *d_statuses, size_t count,
                                 const fg_cuda_batch_options *options, cudaStream_t stream) {
    fg::clear_last_error();
    if (!encoder) return FG_INVALID_ARGUMENT;
    if (options && (options->struct_size < sizeof(fg_cuda_batch_options) || options->flags != 0u))
        return FG_INVALID_ARGUMENT;
    if (count == 0u) return FG_OK;
    constexpr size_t max_batch_count = 65535ull * 65535ull;
    if (count > max_batch_count || count > SIZE_MAX / sizeof(size_t))
        return FG_INVALID_ARGUMENT;
    if (!d_srcs || !d_src_sizes || !d_dsts || !d_dst_capacities || !d_written)
        return FG_INVALID_ARGUMENT;

    CUcontext context = nullptr;
    if (cuda_contexts().get(&context) != CUDA_SUCCESS) return FG_GPU_ERROR;
    if (context != encoder->queues[0]->context) {
        if (context || stream) return FG_INVALID_ARGUMENT;
        int device = -1;
        const auto err = cudaGetDevice(&device);
        if (err != cudaSuccess) return status(err);
        if (device != encoder->queues[0]->device) return FG_INVALID_ARGUMENT;
    }

    const CudaContextScope current(encoder->queues[0]->context);
    if (current.result != FG_OK) return current.result;

    const fg_preset preset = encoder->queues[0]->preset;
    const size_t max_chunk = options ? options->max_chunk_bytes : 0u;
    if (preset == FG_LZ) {
        const unsigned gx = count <= 65535u ? unsigned(count) : 65535u;
        const unsigned gy = unsigned((count - 1u) / gx + 1u);
        if (max_chunk > 0u && max_chunk <= max_tile) {
            fast_batch_compress_1warp_kernel<<<dim3(gx, gy), 32, 0, stream>>>(
                d_srcs, d_src_sizes, d_dsts, d_dst_capacities, d_written, d_statuses, count);
        } else if (max_chunk > 4u * max_tile || (max_chunk == 0u && count <= 512u)) {
            fast_batch_compress_nwarp_kernel<8><<<dim3(gx, gy), 256, 0, stream>>>(
                d_srcs, d_src_sizes, d_dsts, d_dst_capacities, d_written, d_statuses, count);
        } else {
            fast_batch_compress_nwarp_kernel<4><<<dim3(gx, gy), 128, 0, stream>>>(
                d_srcs, d_src_sizes, d_dsts, d_dst_capacities, d_written, d_statuses, count);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return status(err);
        if (!stream) {
            err = cudaStreamSynchronize(nullptr);
            if (err != cudaSuccess) return status(err);
        }
        return FG_OK;
    }

    // Fast / High batched device compression: read back lightweight chunk
    // descriptors (32 bytes/chunk, zero payload copy) and dispatch chunks across
    // the encoder's CUDA queues with per-chunk error isolation.
    std::vector<const void *> h_srcs;
    std::vector<size_t> h_src_sizes;
    std::vector<void *> h_dsts;
    std::vector<size_t> h_dst_caps;
    std::vector<int32_t> h_statuses;
    if (count > h_srcs.max_size() || count > h_src_sizes.max_size() ||
        count > h_dsts.max_size() || count > h_dst_caps.max_size() ||
        count > h_statuses.max_size())
        return FG_INVALID_ARGUMENT;
    try {
        h_srcs.resize(count);
        h_src_sizes.resize(count);
        h_dsts.resize(count);
        h_dst_caps.resize(count);
        h_statuses.assign(count, int32_t(FG_OK));
    } catch (const std::length_error &) {
        return FG_INVALID_ARGUMENT;
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
    cudaError_t err = cudaMemcpyAsync(h_srcs.data(), d_srcs, count * sizeof(void *),
                                      cudaMemcpyDeviceToHost, stream);
    bool queued_d2h = (err == cudaSuccess);
    if (err == cudaSuccess)
        err = cudaMemcpyAsync(h_src_sizes.data(), d_src_sizes, count * sizeof(size_t),
                              cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess)
        err = cudaMemcpyAsync(h_dsts.data(), d_dsts, count * sizeof(void *),
                              cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess)
        err = cudaMemcpyAsync(h_dst_caps.data(), d_dst_capacities, count * sizeof(size_t),
                              cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(stream);
        queued_d2h = false;
    }
    if (err != cudaSuccess) {
        if (queued_d2h) (void)cudaStreamSynchronize(stream);
        return status(err);
    }

    for (size_t i = 0u; i < count; ++i) {
        const size_t bound = fg_compress_bound(h_src_sizes[i]);
        if ((!h_srcs[i] && h_src_sizes[i]) || !h_dsts[i]) {
            h_statuses[i] = int32_t(FG_INVALID_ARGUMENT);
            if ((err = cudaMemsetAsync(d_written + i, 0, sizeof(size_t), stream)) != cudaSuccess)
                return status(err);
            continue;
        }
        if (!bound || h_dst_caps[i] < bound) {
            h_statuses[i] = int32_t(FG_NO_SPACE);
            if ((err = cudaMemsetAsync(d_written + i, 0, sizeof(size_t), stream)) != cudaSuccess)
                return status(err);
            continue;
        }
        auto *q = encoder->queues[i % encoder->count];
        const fg_status st = gpu_compress_device(&q, 1u, static_cast<const byte *>(h_srcs[i]),
                                                 h_src_sizes[i], static_cast<byte *>(h_dsts[i]),
                                                 h_dst_caps[i], d_written + i, stream);
        h_statuses[i] = int32_t(st);
        if (st != FG_OK) {
            if ((err = cudaMemsetAsync(d_written + i, 0, sizeof(size_t), stream)) != cudaSuccess)
                return status(err);
        }
    }
    if (d_statuses) {
        err = cudaMemcpyAsync(d_statuses, h_statuses.data(), count * sizeof(int32_t),
                              cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return status(err);
        // h_statuses is stack-local pageable memory: keep it alive until the
        // H2D transfer completes on stream before returning.
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return status(err);
    }
    if (!stream) {
        for (unsigned q = 0u; q < encoder->count; ++q) {
            const auto synced = gpu_synchronize(encoder->queues[q]);
            if (synced != FG_OK) return synced;
        }
        err = cudaStreamSynchronize(nullptr);
        if (err != cudaSuccess) return status(err);
    }
    return FG_OK;
}
#endif
