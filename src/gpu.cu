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
    unsigned *table = nullptr, *lengths = nullptr, *offsets = nullptr;
    void *scan = nullptr;
    size_t scan_size = 0;
    unsigned tiles = 0;

    void release_buffers() {
        cudaFree(input); input = nullptr;
        cudaFree(scratch); scratch = nullptr;
        cudaFree(packed); packed = nullptr;
        cudaFree(table); table = nullptr;
        cudaFree(lengths); lengths = nullptr;
        cudaFree(offsets); offsets = nullptr;
        cudaFree(scan); scan = nullptr;
        if (host) cudaFreeHost(host);
        host = nullptr;
        tiles = 0;
    }
};

namespace {
constexpr unsigned lanes = 32;

__device__ unsigned load4(const byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

__device__ void put32(byte *p, unsigned x) {
    p[0] = byte(x); p[1] = byte(x >> 8); p[2] = byte(x >> 16); p[3] = byte(x >> 24);
}

__device__ unsigned varsize(unsigned val) { return val < 128 ? 1 : 2; }

__device__ void putvar(byte *&p, unsigned val) {
    if (val >= 128) {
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

template<unsigned Log, bool Two>
__global__ void encode(const byte *input, unsigned size, unsigned tile_size,
                       unsigned *tables, byte *scratch, unsigned *records) {
    const unsigned tile = blockIdx.x * lanes + threadIdx.x;
    const unsigned start = tile * tile_size;
    if (start >= size) return;
    constexpr unsigned slots = 1 << Log;
    unsigned *table = tables + blockIdx.x * slots * lanes + threadIdx.x;
    for (unsigned i = 0; i < slots; ++i) table[i * lanes] = 0;
    const byte *src = input + start;
    const unsigned raw = min(tile_size, size - start);
    byte *dst = scratch + start, *out = dst;
    unsigned anchor = 0, at = 0;
    records[tile] = raw + record;
    while (at + 4 <= raw) {
        const unsigned key = (load4(src + at) * 2654435761u >> (32 - Log)) * lanes;
        const unsigned previous = table[key];
        const unsigned nearest = previous & 65535;
        table[key] = (Two ? previous << 16 : 0) | (at + 1);
        unsigned len = 0, distance = 0;
        if (nearest) {
            len = match(src, at, nearest - 1, raw);
            distance = at - nearest + 1;
        }
        if (Two && len != raw - at && (previous >> 16)) {
            const unsigned other = (previous >> 16) - 1;
            const unsigned candidate = match(src, at, other, raw);
            if (candidate > len) {
                len = candidate;
                distance = at - other;
            }
        }
        if (len < 4 || len <= varsize(distance) + 2) {
            ++at;
            continue;
        }
        const unsigned literals = at - anchor;
        const unsigned cost = varsize(literals) + literals + varsize(len - 4) + varsize(distance);
        if (unsigned(out - dst) + cost >= raw) return;
        putvar(out, literals);
        while (anchor < at) *out++ = src[anchor++];
        putvar(out, len - 4);
        putvar(out, distance);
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

__global__ void pack(const byte *input, unsigned size, unsigned tile_size,
                     const byte *scratch, const unsigned *records,
                     const unsigned *offsets, byte *packed) {
    const unsigned start = blockIdx.x * tile_size;
    const unsigned raw = min(tile_size, size - start);
    const unsigned payload = records[blockIdx.x] - record;
    const byte *src = input + start;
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
        put32(dst + 4, payload);
        put32(dst + 8, ((b % 65521) << 16) | (a % 65521));
    }
}

unsigned slots(fg_preset preset) { return preset == FG_FAST ? 1024 : 4096; }

cudaError_t reserve(fg_encoder &enc, unsigned count) {
    if (count <= enc.tiles) return cudaSuccess;
    enc.release_buffers();
    const unsigned input = count * tile_size(enc.preset);
    const unsigned output = input + count * record;
    const unsigned table = ((count + lanes - 1) / lanes) * lanes * slots(enc.preset);
    cudaError_t err;
    if ((err = cudaMalloc(&enc.input, input)) != cudaSuccess ||
        (err = cudaMalloc(&enc.scratch, input)) != cudaSuccess ||
        (err = cudaMalloc(&enc.packed, output)) != cudaSuccess ||
        (err = cudaMalloc(&enc.table, table * sizeof(unsigned))) != cudaSuccess ||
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
        cudaStreamDestroy(encoder->stream);
        cudaSetDevice(previous);
    }
    delete encoder;
}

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
    const unsigned blocks = (count + lanes - 1) / lanes;
    if (enc.preset == FG_FAST)
        encode<10, false><<<blocks, lanes, 0, enc.stream>>>(
            enc.input, size, tile, enc.table, enc.scratch, enc.lengths);
    else
        encode<12, true><<<blocks, lanes, 0, enc.stream>>>(
            enc.input, size, tile, enc.table, enc.scratch, enc.lengths);
    if ((err = cudaGetLastError()) != cudaSuccess ||
        (err = cudaMemsetAsync(enc.lengths + count, 0, sizeof(unsigned), enc.stream)) != cudaSuccess ||
        (err = cub::DeviceScan::ExclusiveSum(enc.scan, enc.scan_size, enc.lengths,
                                            enc.offsets, count + 1, enc.stream)) != cudaSuccess)
        return fail(err);
    pack<<<count, 128, 0, enc.stream>>>(enc.input, size, tile, enc.scratch,
                                       enc.lengths, enc.offsets, enc.packed);
    if ((err = cudaGetLastError()) != cudaSuccess ||
        (err = cudaMemcpyAsync(enc.host, enc.offsets + count, sizeof(unsigned),
                               cudaMemcpyDeviceToHost, enc.stream)) != cudaSuccess ||
        (err = cudaStreamSynchronize(enc.stream)) != cudaSuccess)
        return fail(err);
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
