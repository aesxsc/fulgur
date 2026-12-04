#include "internal.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cstring>
#include <new>

using namespace fg;

struct fg_encoder {
    int device = 0;
    fg_preset preset = FG_FAST;
    cudaStream_t stream = nullptr;
    byte *input = nullptr, *scratch = nullptr, *packed = nullptr, *host = nullptr;
    byte *entropy = nullptr, *flags = nullptr, *split = nullptr;
    unsigned *lengths = nullptr, *offsets = nullptr, *directory = nullptr;
    void *scan = nullptr;
    size_t scan_size = 0;
    unsigned tiles = 0;
#ifdef FG_BENCHMARK
    gpu_metrics *metrics = nullptr;
    cudaEvent_t marks[3]{};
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
        cudaFree(directory); directory = nullptr;
        cudaFree(scan); scan = nullptr;
        if (host) cudaFreeHost(host);
        host = nullptr;
        tiles = 0;
    }
};

namespace {
constexpr unsigned directory_log = 13;
constexpr unsigned directory_slots = 1 << directory_log;
constexpr unsigned group_tiles = group_size / max_tile;
__device__ unsigned load4(const byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

__device__ void put32(byte *p, unsigned x) {
    p[0] = byte(x); p[1] = byte(x >> 8); p[2] = byte(x >> 16); p[3] = byte(x >> 24);
}

__device__ unsigned varsize(unsigned val) { return val < 128 ? 1 : val < 16384 ? 2 : 3; }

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

__global__ void publish_directory(const byte *input, unsigned size, unsigned *directory) {
    __shared__ unsigned latest[directory_slots];
    const unsigned base = blockIdx.x * max_tile;
    const unsigned count = min(max_tile, size - base);
    for (unsigned i = threadIdx.x; i < directory_slots; i += blockDim.x) latest[i] = 0;
    __syncthreads();
    for (unsigned epoch = 0; epoch + 4 <= count; epoch += blockDim.x) {
        const unsigned pos = epoch + threadIdx.x;
        const bool valid = pos + 4 <= count;
        const unsigned mask = __ballot_sync(0xffffffff, valid);
        if (valid) {
            const unsigned word = load4(input + base + pos);
            const unsigned key = (word * 2654435761u) >> (32 - directory_log);
            const unsigned peers = __match_any_sync(mask, key);
            if ((threadIdx.x & 31) == 31u - __clz(peers))
                atomicMax(&latest[key], base + pos + 1);
        }
    }
    __syncthreads();
    auto *dst = directory + blockIdx.x * directory_slots;
    for (unsigned i = threadIdx.x; i < directory_slots; i += blockDim.x) dst[i] = latest[i];
}

__global__ void prefix_directory(unsigned *directory, unsigned tiles) {
    const unsigned key = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned first = blockIdx.y * group_tiles;
    const unsigned last = min(tiles, first + group_tiles);
    unsigned previous = 0;
    for (unsigned tile = first; tile < last; ++tile) {
        unsigned &slot = directory[tile * directory_slots + key];
        const unsigned own = slot;
        slot = previous;
        if (own) previous = own;
    }
}

struct Match {
    unsigned length = 0, distance = 0;
    bool previous = false;
    __device__ unsigned code() const { return previous ? 0 : distance; }
    __device__ int savings() const {
        if (length < 4) return 0;
        return int(length) - int(1 + varsize(length - 4) + varsize(code()));
    }
};

template<bool Linked>
__device__ Match find_match(const byte *input, unsigned start, unsigned raw,
                            unsigned at, const uint16_t *candidates, const unsigned *directory,
                            unsigned last_distance) {
    const byte *src = input + start;
    Match best;
    const unsigned nearest = candidates[at];
    if (nearest) {
        const unsigned distance = at - nearest + 1;
        best = {match(src, at, nearest - 1, raw), distance, distance == last_distance};
    }
    if constexpr (Linked) {
        if (last_distance && !best.previous) {
            const Match repeated{match(input, start + at, start + at - last_distance, start + raw),
                                 last_distance, true};
            if (repeated.savings() >= best.savings()) best = repeated;
        }
        if (directory && best.length < raw - at) {
            const unsigned key = (load4(src + at) * 2654435761u) >> (32 - directory_log);
            const unsigned old = directory[key];
            if (old) {
                const unsigned distance = start + at - old + 1;
                const Match remote{match(input, start + at, old - 1, start + raw),
                                   distance, distance == last_distance};
                if (remote.savings() > best.savings()) best = remote;
            }
        }
    }
    return best;
}

template<unsigned Log, unsigned Tile, bool Linked = false>
__global__ void encode(const byte *input, unsigned size, byte *scratch, unsigned *records,
                       const unsigned *directory) {
    const unsigned tile = blockIdx.x;
    constexpr unsigned tile_size = Tile;
    const unsigned start = tile * tile_size;
    constexpr unsigned slots = 1 << Log;
    __shared__ unsigned table[slots];
    __shared__ uint16_t candidates[Tile];
    for (unsigned i = threadIdx.x; i < slots; i += blockDim.x) table[i] = 0;
    __syncthreads();
    const byte *src = input + start;
    const unsigned raw = min(tile_size, size - start);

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
        // A repeating key needs one atomic per warp, not one per position.
        if (valid && lane == 31u - __clz(peers))
            atomicMax(&table[hash], pos + 1);
        __syncthreads();
    }
    if (threadIdx.x != 0) return;
    byte *dst = scratch + start, *out = dst;
    unsigned anchor = 0, at = 0, last_distance = 0;
    records[tile] = raw + record;
    const unsigned *prior = nullptr;
    if constexpr (Linked) {
        if (tile % group_tiles) prior = directory + tile * directory_slots;
    }
    while (at + 4 <= raw) {
        auto best = find_match<Linked>(input, start, raw, at, candidates, prior, last_distance);
        if constexpr (Linked) {
            if (best.savings() > 0 && best.length <= 32 && at + 5 <= raw) {
                const auto next = find_match<true>(input, start, raw, at + 1, candidates, prior,
                                                   last_distance);
                const unsigned literals = at - anchor;
                const unsigned literal_cost = 1 + varsize(literals + 1) - varsize(literals);
                if (next.savings() > best.savings() + int(literal_cost)) {
                    ++at;
                    best = next;
                }
            }
        }
        if (best.savings() <= 0) {
            ++at;
            continue;
        }
        const unsigned len = best.length, distance = best.code();
        const unsigned literals = at - anchor;
        const unsigned cost = varsize(literals) + literals + varsize(len - 4) + varsize(distance);
        if (unsigned(out - dst) + cost >= raw) return;
        putvar(out, literals);
        while (anchor < at) *out++ = src[anchor++];
        putvar(out, len - 4);
        putvar(out, distance);
        if constexpr (Linked) last_distance = best.distance;
        at += len;
        anchor = at;
    }
    if (anchor != raw) {
        const unsigned literals = raw - anchor;
        if (unsigned(out - dst) + varsize(literals) + literals >= raw) return;
        putvar(out, literals);
        while (anchor < raw) *out++ = src[anchor++];
    }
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

__device__ unsigned split_field(const byte *&src, byte *&control) {
    unsigned x, value = 0, shift = 0;
    do {
        x = *src++;
        *--control = byte(x);
        value |= (x & 127) << shift;
        shift += 7;
    } while (x & 128);
    return value;
}

template<bool Split>
__global__ void entropy_encode(const byte *input, unsigned size, const byte *scratch,
                               unsigned *records, byte *encoded, byte *flags, byte *partitioned) {
    constexpr unsigned threads = 128;
    constexpr unsigned lane_capacity = 2 * (max_tile / ans_lanes) + 4;
    const unsigned t = threadIdx.x;
    const unsigned base = blockIdx.x * max_tile;
    const unsigned raw = min(max_tile, size - base);
    const unsigned payload = records[blockIdx.x] - record;
    if (t == 0) flags[blockIdx.x] = 0;
    const bool split = Split && raw != payload;
    if (payload <= (split ? 4 + 64 : 2 + 256) + ans_lanes * 6) return;
    const byte *src = (raw == payload ? input : scratch) + base;
    constexpr unsigned models = Split ? 2 : 1;
    __shared__ unsigned hist[4][256], start[models][256], freq[models][256], reciprocal[models][256];
    __shared__ byte streams[ans_lanes][lane_capacity];
    __shared__ unsigned lengths[ans_lanes], offsets[ans_lanes];
    __shared__ unsigned total, header, nliterals;
    if (split) {
        auto *flat = partitioned + base;
        if (t == 0) {
            auto *literal = flat;
            auto *control = flat + payload;
            const auto *cursor = src;
            const auto *endp = cursor + payload;
            while (cursor < endp) {
                unsigned count = split_field(cursor, control);
                while (count--) *literal++ = *cursor++;
                if (cursor == endp) break;
                split_field(cursor, control);
                split_field(cursor, control);
            }
            nliterals = unsigned(literal - flat);
        }
        src = flat;
    }
    for (unsigned i = t; i < 256; i += threads)
        for (unsigned w = 0; w < 4; ++w) hist[w][i] = 0;
    __syncthreads();
    const unsigned lane = t & 31;
    for (unsigned at = t; at < ((payload + 127) & ~127u); at += threads) {
        const bool valid = at < payload;
        const unsigned mask = __ballot_sync(0xffffffff, valid);
        if (valid) {
            const unsigned symbol = src[at];
            const unsigned model = split && at >= nliterals;
            const unsigned peers = __match_any_sync(mask, symbol | (model << 8));
            if (lane == unsigned(__ffs(peers) - 1))
                atomicAdd(&hist[split ? 2 * model + (t / 32 % 2) : t / 32][symbol],
                          unsigned(__popc(peers)));
        }
    }
    __syncthreads();
    if (t == 0) {
        for (unsigned model = 0; model < (split ? 2u : 1u); ++model) {
            const unsigned row = model * 2;
            const unsigned length = split ? (model == 0 ? nliterals : payload - nliterals) : payload;
            unsigned different = 0, dominant = 0, peak = 0;
            for (unsigned i = 0; i < 256; ++i) {
                unsigned count = hist[row][i] + hist[row + 1][i];
                if (!split) count += hist[2][i] + hist[3][i];
                hist[row][i] = count;
                different += count != 0;
                if (count > peak) { peak = count; dominant = i; }
            }
            unsigned sum = 0;
            for (unsigned i = 0; i < 256; ++i) {
                const unsigned count = hist[row][i];
                freq[model][i] = count ? 1 + count * (ans_scale - different) / length : 0;
                sum += freq[model][i];
            }
            if (length) freq[model][dominant] += ans_scale - sum;
            sum = 0;
            for (unsigned i = 0; i < 256; ++i) {
                start[model][i] = sum;
                sum += freq[model][i];
            }
        }
    }
    __syncthreads();
    for (unsigned model = 0; model < (split ? 2u : 1u); ++model)
        for (unsigned i = t; i < 256; i += threads)
            reciprocal[model][i] = freq[model][i] > 1 ? unsigned((1ull << 32) / freq[model][i]) : 0;
    __syncthreads();
    if (t < ans_lanes) {
        byte *const endp = streams[t] + lane_capacity;
        byte *out = endp;
        unsigned state = ans_lower;
        const unsigned first = t * payload / ans_lanes;
        for (unsigned j = (t + 1) * payload / ans_lanes; j > first;) {
            const unsigned symbol = src[--j], model = split && j >= nliterals, f = freq[model][symbol];
            const unsigned limit = ((ans_lower >> ans_bits) << 8) * f;
            while (state >= limit) {
                *--out = byte(state);
                state >>= 8;
            }
            // The floor reciprocal underestimates the quotient by at most one.
            unsigned q = f == 1 ? state : __umulhi(state, reciprocal[model][symbol]);
            unsigned remainder = state - q * f;
            if (remainder >= f) { ++q; remainder -= f; }
            state = (q << ans_bits) + remainder + start[model][symbol];
        }
        out -= 4;
        put32(out, state);
        lengths[t] = unsigned(endp - out);
    }
    __syncthreads();
    byte *dst = encoded + base;
    if (t == 0) {
        header = (split ? 4 + 64 : 2) + ans_lanes * 2;
        for (unsigned model = 0; model < (split ? 2u : 1u); ++model)
            for (unsigned i = 0; i < 256; ++i)
                if (!split || freq[model][i]) header += varsize(freq[model][i]);
        total = header;
        for (unsigned i = 0; i < ans_lanes; ++i) {
            offsets[i] = total;
            total += lengths[i];
        }
        if (total < payload) {
            put16(dst, payload);
            byte *fields = dst + 2;
            if (split) {
                put16(fields, nliterals);
                fields += 2;
            }
            for (unsigned model = 0; model < (split ? 2u : 1u); ++model) {
                byte *bitmap = fields;
                if (split) {
                    for (unsigned i = 0; i < 32; ++i) *fields++ = 0;
                }
                for (unsigned i = 0; i < 256; ++i) {
                    const unsigned count = freq[model][i];
                    if (split && count) bitmap[i / 8] |= byte(1u << (i % 8));
                    if (!split || count) putvar(fields, count);
                }
            }
            for (unsigned i = 0; i < ans_lanes; ++i) put16(fields + 2 * i, lengths[i]);
            records[blockIdx.x] = total + record;
            flags[blockIdx.x] = split ? 3 : 1;
        }
    }
    __syncthreads();
    if (total < payload) {
        const unsigned stream = t / (threads / ans_lanes);
        const unsigned count = lengths[stream];
        for (unsigned i = t % (threads / ans_lanes); i < count; i += threads / ans_lanes)
            dst[offsets[stream] + i] = streams[stream][lane_capacity - count + i];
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
                        (long_history ? repeat_flag : 0u) | ((mode & 2) ? split_flag : 0u));
        put32(dst + 8, ((b % 65521) << 16) | (a % 65521));
    }
}

cudaError_t reserve(fg_encoder &enc, unsigned count) {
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
         ((err = cudaMalloc(&enc.directory, count * directory_slots * sizeof(unsigned))) != cudaSuccess ||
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

fg_status fg::gpu_create(fg_encoder **encoder, fg_preset preset, int device) {
    if (device == -1) device = 0;
    auto result = cudaSetDevice(device);
    if (result != cudaSuccess) return status(result);
    auto *ctx = new (std::nothrow) fg_encoder;
    if (!ctx) return FG_NO_MEMORY;
    ctx->device = device;
    ctx->preset = preset;
    result = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (result != cudaSuccess) {
        delete ctx;
        return status(result);
    }
    *encoder = ctx;
    return FG_OK;
}

void fg::gpu_destroy(fg_encoder *encoder) {
    if (!encoder) return;
    int previous = 0;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(encoder->device) == cudaSuccess) {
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

#ifdef FG_BENCHMARK
fg_status fg::gpu_measure(fg_encoder *enc, gpu_metrics *metrics) {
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

fg_status fg::gpu_compress(fg_encoder *encoder, const byte *src, unsigned size,
                           byte *dst, size_t capacity, unsigned *written) {
    auto &enc = *encoder;
    auto err = cudaSetDevice(enc.device);
    if (err != cudaSuccess) return status(err);
    const unsigned tile = tile_size(enc.preset), count = (size + tile - 1) / tile;
    err = reserve(enc, count);
    if (err != cudaSuccess) return status(err);
    const auto fail = [&enc](cudaError_t error) {
        cudaStreamSynchronize(enc.stream);
        return status(error);
    };
    err = cudaMemcpyAsync(enc.input, src, size, cudaMemcpyHostToDevice, enc.stream);
    if (err != cudaSuccess) return fail(err);
#ifdef FG_BENCHMARK
    if (enc.metrics && (err = cudaEventRecord(enc.marks[0], enc.stream)) != cudaSuccess)
        return fail(err);
#endif
    if (enc.preset == FG_HIGH) {
        publish_directory<<<count, 128, 0, enc.stream>>>(enc.input, size, enc.directory);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        const dim3 grid(directory_slots / 128, (count + group_tiles - 1) / group_tiles);
        prefix_directory<<<grid, 128, 0, enc.stream>>>(enc.directory, count);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
        encode<12, max_tile, true><<<count, 128, 0, enc.stream>>>(
            enc.input, size, enc.scratch, enc.lengths, enc.directory);
    } else if (enc.preset == FG_FAST) {
        encode<10, min_tile><<<count, 128, 0, enc.stream>>>(
            enc.input, size, enc.scratch, enc.lengths, nullptr);
    } else {
        encode<12, max_tile><<<count, 128, 0, enc.stream>>>(
            enc.input, size, enc.scratch, enc.lengths, nullptr);
    }
    if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    if (enc.preset == FG_HIGH) {
        entropy_encode<true><<<count, 128, 0, enc.stream>>>(enc.input, size, enc.scratch, enc.lengths,
                                                            enc.entropy, enc.flags, enc.split);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    } else if (enc.preset == FG_BALANCED) {
        entropy_encode<false><<<count, 128, 0, enc.stream>>>(enc.input, size, enc.scratch, enc.lengths,
                                                             enc.entropy, enc.flags, nullptr);
        if ((err = cudaGetLastError()) != cudaSuccess) return fail(err);
    }
#ifdef FG_BENCHMARK
    if (enc.metrics && (err = cudaEventRecord(enc.marks[1], enc.stream)) != cudaSuccess)
        return fail(err);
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
    if (enc.metrics && (err = cudaEventRecord(enc.marks[2], enc.stream)) != cudaSuccess)
        return fail(err);
#endif
    if ((err = cudaMemcpyAsync(enc.host, enc.offsets + count, sizeof(unsigned),
                               cudaMemcpyDeviceToHost, enc.stream)) != cudaSuccess ||
        (err = cudaStreamSynchronize(enc.stream)) != cudaSuccess)
        return fail(err);
#ifdef FG_BENCHMARK
    if (enc.metrics) {
        float encode_ms, compact_ms;
        if ((err = cudaEventElapsedTime(&encode_ms, enc.marks[0], enc.marks[1])) != cudaSuccess ||
            (err = cudaEventElapsedTime(&compact_ms, enc.marks[1], enc.marks[2])) != cudaSuccess)
            return fail(err);
        enc.metrics->encode_ms += encode_ms;
        enc.metrics->compact_ms += compact_ms;
        const size_t records = enc.tiles * record;
        const size_t input = enc.tiles * tile;
        enc.metrics->pinned_bytes = input + records;
        enc.metrics->device_bytes = 3 * input + records + 8 * (enc.tiles + 1) + enc.scan_size;
        if (enc.entropy) enc.metrics->device_bytes += input + enc.tiles;
        if (enc.directory)
            enc.metrics->device_bytes += enc.tiles * directory_slots * sizeof(unsigned);
        if (enc.split) enc.metrics->device_bytes += input;
    }
#endif
    unsigned total;
    std::memcpy(&total, enc.host, sizeof(total));
    if (total > capacity) return FG_NO_SPACE;
    if ((err = cudaMemcpyAsync(enc.host, enc.packed, total, cudaMemcpyDeviceToHost,
                               enc.stream)) != cudaSuccess ||
        (err = cudaStreamSynchronize(enc.stream)) != cudaSuccess)
        return fail(err);
    std::memcpy(dst, enc.host, total);
    *written = total;
    return FG_OK;
}
