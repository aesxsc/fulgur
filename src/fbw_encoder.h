#pragma once
#include "fbw_format.h"
#include "fbw_lz.h"
#include "libcubwt.cuh"

#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <future>
#include <iterator>
#include <new>
#include <system_error>

namespace fg::fbw {
namespace {
using Clock = std::chrono::steady_clock;
// 0 preserves the conservative both-path minimum. Levels 1 (cautious) and 2
// (aggressive) may commit to LZ after sampling. sample_lz_bytes marks those
// choices; differential archive sizes against level 0 measure false-selection
// loss. There is deliberately no oracle path that can force BWT afterwards.
#ifndef BWT_HYBRID_SELECT
#define BWT_HYBRID_SELECT 0
#endif
static_assert(BWT_HYBRID_SELECT >= 0 && BWT_HYBRID_SELECT <= 2);
struct PhaseTimes {
    double periods = 0, lz = 0, entropy = 0, selection = 0, framing = 0;
    size_t bwt_bytes = 0, lz_bytes = 0, period_bytes = 0, verbatim_bytes = 0;
    size_t sampled_bytes = 0, sample_lz_bytes = 0;
};

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
constexpr unsigned mask_span = 128, alphabet = 256;

struct InitialOrder {
    Byte bytes[alphabet];
    unsigned count;
};

__device__ unsigned read4(const Byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

#if BWT_HYBRID_SELECT
constexpr unsigned sample_threads = 256, samples_per_thread = 2;
constexpr unsigned sample_count = sample_threads * samples_per_thread;

__device__ unsigned sample_hash(unsigned value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

// One jittered position per systematic stratum. Eight-byte duplicate keys
// catch irregular repeats; fixed lags and adjacent transitions distinguish
// local repetition from noise without inspecting file signatures.
__global__ void sample_source(const Byte *input, unsigned size, unsigned *result) {
    __shared__ unsigned long long keys[sample_count];
    if (threadIdx.x < 3) result[threadIdx.x] = 0;
    unsigned lagged = 0, noisy = 0;
    const unsigned limit = size - 7;
    for (unsigned i = 0; i < samples_per_thread; ++i) {
        const unsigned sample = threadIdx.x + i * sample_threads;
        const unsigned begin = unsigned((static_cast<unsigned long long>(sample) * limit) / sample_count);
        const unsigned end = unsigned((static_cast<unsigned long long>(sample + 1) * limit) / sample_count);
        const unsigned at = begin + sample_hash(sample ^ size) % (end - begin);
        const unsigned long long key = read4(input + at) |
                                       (static_cast<unsigned long long>(read4(input + at + 4)) << 32);
        keys[sample] = key;
        lagged += (at >= 1 && read4(input + at) == read4(input + at - 1)) ||
                  (at >= 16 && read4(input + at) == read4(input + at - 16)) ||
                  (at >= 256 && read4(input + at) == read4(input + at - 256));
        unsigned transitions = 0;
        for (unsigned byte = 0; byte < 7; ++byte)
            transitions += Byte(key >> (byte * 8)) != Byte(key >> ((byte + 1) * 8));
        noisy += transitions >= 6;
    }
    __syncthreads();
    unsigned duplicate = 0;
    for (unsigned i = 0; i < samples_per_thread; ++i) {
        const unsigned sample = threadIdx.x + i * sample_threads;
        for (unsigned other = 0; other < sample_count; ++other) {
            if (other != sample && keys[other] == keys[sample]) { ++duplicate; break; }
        }
    }
    if (duplicate) atomicAdd(result, duplicate);
    if (lagged) atomicAdd(result + 1, lagged);
    if (noisy) atomicAdd(result + 2, noisy);
}
#endif

__global__ void find_period(const Byte *input, unsigned limit, unsigned *result) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const bool found = at <= limit && read4(input) == read4(input + at) &&
                       read4(input + 4) == read4(input + at + 4);
    const unsigned mask = __ballot_sync(0xffffffff, found);
    if (mask && (threadIdx.x & 31) == 0) atomicMin(result, at + unsigned(__ffs(mask) - 1));
}

__global__ void verify_period(const Byte *input, unsigned size, unsigned period, unsigned *result) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned step = gridDim.x * blockDim.x * 4;
    bool unequal = false;
    for (unsigned at = period + lane * 4; at < size; at += step) {
        if (at + 4 <= size) {
            if (read4(input + at) != read4(input + at - period)) { unequal = true; break; }
        } else {
            for (unsigned i = at; i < size; ++i) unequal |= input[i] != input[i - period];
        }
    }
    if (__syncthreads_or(unequal) && threadIdx.x == 0) atomicExch(result, 0);
}

__global__ void period_checksum(const Byte *input, unsigned size, unsigned period, unsigned *result) {
    if (!result[0]) return;
    __shared__ unsigned long long a[128], b[128];
    const unsigned t = threadIdx.x;
    unsigned long long sum = 0, weight = 0;
    for (unsigned i = t; i < period; i += blockDim.x) {
        const unsigned long long count = 1 + (size - 1 - i) / period;
        sum += count * input[i];
        weight += (count * (size - i) - period * count * (count - 1) / 2) * input[i];
    }
    a[t] = sum;
    b[t] = weight;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step; step /= 2) {
        if (t < step) { a[t] += a[t + step]; b[t] += b[t + step]; }
        __syncthreads();
    }
    if (t == 0) result[1] = unsigned((a[0] + 1) % adler_mod) |
                             (unsigned((b[0] + size) % adler_mod) << 16);
}

__device__ ulonglong2 sum_checksum(unsigned long long sum, unsigned long long weight) {
    __shared__ unsigned long long a[256], b[256];
    const unsigned t = threadIdx.x;
    a[t] = sum;
    b[t] = weight;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step; step /= 2) {
        if (t < step) { a[t] += a[t + step]; b[t] += b[t + step]; }
        __syncthreads();
    }
    return make_ulonglong2(a[0], b[0]);
}

__global__ void source_checksum(const Byte *input, unsigned size, uint2 *parts) {
    const unsigned start = blockIdx.x * tile_size;
    const unsigned end = min(start + tile_size, size);
    unsigned long long sum = 0, weight = 0;
    for (unsigned i = start + threadIdx.x; i < end; i += blockDim.x) {
        const unsigned long long value = input[i];
        sum += value;
        weight += value * (size - i);
    }
    const auto totals = sum_checksum(sum, weight);
    if (threadIdx.x == 0) parts[blockIdx.x] = make_uint2(unsigned(totals.x % adler_mod),
                                                       unsigned(totals.y % adler_mod));
}

__global__ void finish_checksum(const uint2 *parts, unsigned count, unsigned size, unsigned *result) {
    unsigned sum = 0, weight = 0;
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        sum += parts[i].x;
        weight += parts[i].y;
    }
    const auto totals = sum_checksum(sum, weight);
    if (threadIdx.x == 0) *result = unsigned((totals.x + 1) % adler_mod) |
                                   (unsigned((totals.y + size) % adler_mod) << 16);
}

__global__ void summarize_spans(const Byte *input, unsigned size, unsigned *masks,
                                unsigned *first, unsigned *last) {
    const unsigned base = blockIdx.x * mask_span;
    const unsigned at = base + threadIdx.x;
    const unsigned tile = base / tile_size;
    __shared__ unsigned present[8];
    if (threadIdx.x < 8) present[threadIdx.x] = 0;
    __syncthreads();
    const unsigned valid = __ballot_sync(0xffffffff, at < size);
    if (at < size) {
        const unsigned symbol = input[at], lane = threadIdx.x & 31;
        const unsigned peers = __match_any_sync(valid, symbol);
        if (lane == unsigned(__ffs(peers) - 1)) {
            const unsigned warp_start = at - lane - tile * tile_size;
            atomicMin(first + tile * alphabet + symbol, warp_start + lane);
            atomicMax(last + tile * alphabet + symbol, warp_start + 31 - __clz(peers));
            atomicOr(&present[symbol >> 5], 1u << (symbol & 31));
        }
    }
    __syncthreads();
    if (threadIdx.x < 8) masks[blockIdx.x * 8 + threadIdx.x] = present[threadIdx.x];
}

__global__ void first_occurrence_order(const unsigned *first, InitialOrder *output) {
    using Sort = cub::BlockRadixSort<unsigned, 128, 2>;
    __shared__ Sort::TempStorage temp;
    unsigned items[2];
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned symbol = threadIdx.x * 2 + i;
        items[i] = (first[blockIdx.x * alphabet + symbol] << 8) | symbol;
    }
    const unsigned first_count = __syncthreads_count(items[0] < 0xffffff00u);
    const unsigned second_count = __syncthreads_count(items[1] < 0xffffff00u);
    Sort(temp).SortBlockedToStriped(items);
    for (unsigned i = 0; i < 2; ++i)
        output[blockIdx.x].bytes[threadIdx.x + i * 128] = Byte(items[i]);
    if (threadIdx.x == 0) output[blockIdx.x].count = first_count + second_count;
}

// After removing the current run, reverse MTF orders the remaining bytes
// by first occurrence in the suffix. The current byte's rank is the number
// of distinct symbols before its next run, or zero when it retires.
__global__ void reverse_ranks(const Byte *input, unsigned size, const unsigned *masks,
                              const unsigned *last, Byte *ranks) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= size || (at % tile_size && input[at - 1] == input[at])) return;
    const unsigned tile = at / tile_size, base = tile * tile_size;
    const unsigned end = min(size, base + tile_size), symbol = input[at];
    const unsigned word = symbol >> 5, bit = 1u << (symbol & 31);
    unsigned next = at + 1;
    while (next < end) {
        if (next % mask_span == 0 && next + mask_span <= end &&
            masks[(next / mask_span) * 8 + word] == bit) {
            unsigned other = 0;
            for (unsigned i = 0; i < 8; ++i)
                if (i != word) other |= masks[(next / mask_span) * 8 + i];
            if (!other) {
                next += mask_span;
                continue;
            }
        }
        if (input[next] != symbol) break;
        ++next;
    }
    const unsigned final = base + last[tile * alphabet + symbol];
    if (next > final) {
        ranks[at] = 0;
        return;
    }
    unsigned seen[8]{};
    for (;;) {
        if (next % mask_span == 0 && next + mask_span <= end &&
            !(masks[(next / mask_span) * 8 + word] & bit)) {
            for (unsigned i = 0; i < 8; ++i) seen[i] |= masks[(next / mask_span) * 8 + i];
            next += mask_span;
        } else {
            const unsigned candidate = input[next++];
            if (candidate == symbol) break;
            seen[candidate >> 5] |= 1u << (candidate & 31);
        }
    }
    unsigned rank = 0;
    for (unsigned item : seen) rank += __popc(item);
    ranks[at] = Byte(rank);
}

struct CudaException { cudaError_t error; };

fg_status cuda_status(cudaError_t error) {
    return error == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw CudaException{status};
}

template<bool Extreme>
__global__ void encode_tiles(const Byte *input, unsigned size, Byte *output, Byte *run_output,
                             const Byte *ranks, const InitialOrder *initial, uint2 *metadata) {
    __shared__ bwt::Model<Extreme> model;
    __shared__ unsigned lengths[2], packed, integrity;
    const unsigned at = blockIdx.x * tile_size;
    const unsigned raw = min(tile_size, size - at);
    const unsigned t = threadIdx.x;
    if (t < 32) {
        unsigned a = 0;
        unsigned long long b = 0;
        for (unsigned i = t; i < raw; i += 32) {
            const unsigned value = input[at + i];
            a += value;
            b += static_cast<unsigned long long>(value) * (raw - i);
        }
        for (unsigned step = 16; step; step >>= 1) {
            a += __shfl_down_sync(0xffffffff, a, step);
            b += __shfl_down_sync(0xffffffff, b, step);
        }
        if (t == 0) integrity = ((a + 1) % adler_mod) | (unsigned((b + raw) % adler_mod) << 16);
    }
    if (t == 0 && raw > 4) model.init();
    __syncthreads();
    if (raw > 4) {
        const auto &order = initial[blockIdx.x];
        if (t == 0)
            lengths[0] = bwt::encode_field<true, false, Extreme>(input + at, raw, output + at + 4, raw - 4,
                                                ranks + at, model, order.bytes, order.count);
        if (t == 32)
            lengths[1] = bwt::encode_field<false, false, Extreme>(input + at, raw, run_output + at, raw,
                                                 ranks + at, model, order.bytes, order.count);
    }
    __syncthreads();
    if (t == 0) {
        packed = raw > 4 ? min(raw, 4 + lengths[0] + lengths[1]) : raw;
        if (packed < raw)
            for (unsigned i = 0; i < 4; ++i) output[at + i] = Byte(lengths[0] >> (8 * i));
        metadata[blockIdx.x] = make_uint2(packed, integrity);
    }
    __syncthreads();
    if (packed == raw)
        for (unsigned i = t; i < raw; i += 64) output[at + i] = input[at + i];
    else
        for (unsigned i = t; i < lengths[1]; i += 64)
            output[at + 4 + lengths[0] + i] = run_output[at + i];
}

} // namespace

struct Encoder {
    bool extreme = false;
    int device = 0;
    void *bwt_storage = nullptr;
    lz::LzEncoder *lz = nullptr;
    Byte *device_input = nullptr, *device_output = nullptr, *device_ranks = nullptr, *device_runs = nullptr;
    unsigned *device_first = nullptr, *device_last = nullptr, *device_masks = nullptr;
    InitialOrder *device_order = nullptr;
    uint2 *device_metadata = nullptr;
    unsigned *device_period = nullptr;
    cudaStream_t stream{};
    Buffer transformed, encoded, lz_output, archive;
    std::array<uint2, tile_count> metadata{};
    fg_status failure = FG_OK;

    bool init() { return init_status(-1) == FG_OK; }

    fg_status init_status(int selected_device) {
        device = selected_device == -1 ? 0 : selected_device;
        try {
            cuda_check(cudaSetDevice(device));
            if (libcubwt_allocate_device_storage(&bwt_storage, block_size) != 0) return FG_GPU_ERROR;
            const auto created = lz::create(&lz, device);
            if (created != FG_OK) return created;
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            cuda_check(cudaMalloc(&device_input, block_size));
            cuda_check(cudaMalloc(&device_output, block_size));
            cuda_check(cudaMalloc(&device_ranks, block_size));
            cuda_check(cudaMalloc(&device_runs, block_size));
            cuda_check(cudaMalloc(&device_first, tile_count * alphabet * sizeof(unsigned)));
            cuda_check(cudaMalloc(&device_last, tile_count * alphabet * sizeof(unsigned)));
            cuda_check(cudaMalloc(&device_masks, (block_size / mask_span) * 8 * sizeof(unsigned)));
            cuda_check(cudaMalloc(&device_order, tile_count * sizeof(InitialOrder)));
            cuda_check(cudaMalloc(&device_metadata, sizeof(metadata)));
            cuda_check(cudaMalloc(&device_period, 4 * sizeof(unsigned)));
            transformed.resize(block_size);
            encoded.resize(block_size);
            lz_output.resize(fg_compress_bound(block_size));
            archive.reserve(fg_compress_bound(block_size));
            return FG_OK;
        } catch (const CudaException &error) {
            return cuda_status(error.error);
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        } catch (const std::system_error &) {
            return FG_NO_MEMORY;
        }
    }

    ~Encoder() {
        int previous = 0;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess &&
                             cudaSetDevice(device) == cudaSuccess;
        cudaFree(device_input);
        cudaFree(device_output);
        cudaFree(device_ranks);
        cudaFree(device_runs);
        cudaFree(device_first);
        cudaFree(device_last);
        cudaFree(device_masks);
        cudaFree(device_order);
        cudaFree(device_metadata);
        cudaFree(device_period);
        if (stream) cudaStreamDestroy(stream);
        if (bwt_storage) libcubwt_free_device_storage(bwt_storage);
        lz::destroy(lz);
        if (restore) cudaSetDevice(previous);
    }

    bool pack_period(const Byte *input, unsigned raw, Buffer &output) {
        if (raw < 16) return false;
        const unsigned limit = std::min(max_period, raw / 2);
        cuda_check(cudaMemcpyAsync(device_input, input, limit + 8, cudaMemcpyHostToDevice, stream));
        cuda_check(cudaMemsetAsync(device_period, 255, 2 * sizeof(unsigned), stream));
        find_period<<<(limit + 255) / 256, 256, 0, stream>>>(device_input, limit, device_period);
        cuda_check(cudaGetLastError());
        unsigned period;
        cuda_check(cudaMemcpyAsync(&period, device_period, sizeof(period), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        if (period > limit) return false;
        const unsigned prefix = limit + 8;
        cuda_check(cudaMemcpyAsync(device_input + prefix, input + prefix, raw - prefix,
                                   cudaMemcpyHostToDevice, stream));
        verify_period<<<132, 128, 0, stream>>>(device_input, raw, period, device_period);
        cuda_check(cudaGetLastError());
        period_checksum<<<1, 128, 0, stream>>>(device_input, raw, period, device_period);
        cuda_check(cudaGetLastError());
        unsigned result[2];
        cuda_check(cudaMemcpyAsync(result, device_period, sizeof(result), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        if (!result[0]) return false;
        std::size_t length = 0;
        failure = lz::compress(lz, input, period, lz_output.data(), lz_output.size(), &length);
        if (failure != FG_OK) return false;
        const unsigned packed = unsigned(std::min<std::size_t>(period, length));
        append_word(output, raw);
        append_word(output, periodic_member);
        append_word(output, period);
        append_word(output, packed);
        append_word(output, result[1]);
        const Byte *body = packed == period ? input : lz_output.data();
        output.insert(output.end(), body, body + packed);
        return true;
    }

    void pack_verbatim(const Byte *bytes, unsigned raw, Buffer &output) {
        const unsigned tiles = (raw + tile_size - 1) / tile_size;
        source_checksum<<<tiles, 256, 0, stream>>>(device_input, raw, device_metadata);
        cuda_check(cudaGetLastError());
        finish_checksum<<<1, 256, 0, stream>>>(device_metadata, tiles, raw, device_period + 3);
        cuda_check(cudaGetLastError());
        unsigned integrity;
        cuda_check(cudaMemcpyAsync(&integrity, device_period + 3, sizeof(integrity),
                                   cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
        append_word(output, raw);
        append_word(output, verbatim_member);
        append_word(output, integrity);
        output.insert(output.end(), bytes, bytes + raw);
    }

    bool compress_blocks(const Byte *original, std::size_t original_size, Buffer &output,
                         double &transform_ms, PhaseTimes *phases) {
        output.assign(std::begin(magic), std::end(magic));
        transform_ms = 0;
        for (std::size_t at = 0; at < original_size;) {
            const unsigned raw = unsigned(std::min<std::size_t>(block_size, original_size - at));
            const Byte *bytes = original + at;
            const auto period_begin = Clock::now();
            const bool periodic = pack_period(bytes, raw, output);
            if (failure != FG_OK) return false;
            if (phases) phases->periods += elapsed_ms(period_begin);
            if (periodic) {
                if (phases) phases->period_bytes += raw;
                at += raw;
                continue;
            }
            std::size_t lz_size = 0;
            const auto lz_begin = Clock::now();
#ifdef BWT_OVERLAP_LZ
            double lz_ms = 0;
            auto lz_result = std::async(std::launch::async, [&, bytes] {
                const auto status = lz::compress(lz, bytes, raw, lz_output.data(), lz_output.size(), &lz_size);
                lz_ms = elapsed_ms(lz_begin);
                return status;
            });
#else
            failure = lz::compress(lz, bytes, raw, lz_output.data(), lz_output.size(), &lz_size);
            if (failure != FG_OK) return false;
            if (phases) phases->lz += elapsed_ms(lz_begin);
#endif
#if BWT_HYBRID_SELECT
            if (raw >= 4096) {
                const auto selection_begin = Clock::now();
                cuda_check(cudaMemcpyAsync(device_input, bytes, raw, cudaMemcpyHostToDevice, stream));
                sample_source<<<1, sample_threads, 0, stream>>>(device_input, raw, device_period);
                cuda_check(cudaGetLastError());
                unsigned sample[3];
                cuda_check(cudaMemcpyAsync(sample, device_period, sizeof(sample),
                                           cudaMemcpyDeviceToHost, stream));
                cuda_check(cudaStreamSynchronize(stream));
#if BWT_HYBRID_SELECT == 1
                const bool likely_verbatim = sample[0] <= 2 && sample[1] <= 64 && sample[2] >= 256;
                const unsigned lz_threshold = raw - raw / 512;
#else
                const bool likely_verbatim = sample[0] <= 32 && sample[1] <= 192 && sample[2] >= 128;
                const unsigned lz_threshold = raw - raw / 16;
#endif
#ifdef BWT_OVERLAP_LZ
                if (likely_verbatim) {
                    failure = lz_result.get();
                    if (failure != FG_OK) return false;
                    if (phases) phases->lz += lz_ms;
                }
#endif
                const std::size_t framed_lz = likely_verbatim ? lz_size + 12 : 0;
                const bool sampled_lz = likely_verbatim && framed_lz >= lz_threshold;
                if (phases) {
                    phases->selection += elapsed_ms(selection_begin);
                    phases->sampled_bytes += raw;
                }
                if (sampled_lz) {
                    const auto frame_start = Clock::now();
                    if (raw + 12 < framed_lz) {
                        pack_verbatim(bytes, raw, output);
                        if (phases) phases->verbatim_bytes += raw;
                    } else {
                        append_word(output, raw);
                        append_word(output, lz_member);
                        append_word(output, unsigned(lz_size));
                        output.insert(output.end(), lz_output.begin(), lz_output.begin() + lz_size);
                        if (phases) {
                            phases->lz_bytes += raw;
                            phases->sample_lz_bytes += raw;
                        }
                    }
                    if (phases) phases->framing += elapsed_ms(frame_start);
                    at += raw;
                    continue;
                }
            }
#endif
            unsigned primary = 0;
            std::array<unsigned, index_count> indexes{};
            if (raw >= 16) {
                const auto begin = Clock::now();
                const auto status = libcubwt_bwt_aux(bwt_storage, bytes, transformed.data(), raw,
                                                     member_stride(raw), indexes.data());
                transform_ms += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                if (status != 0 || indexes[0] == 0 || indexes[0] > raw) {
                    if (status != 0) failure = FG_GPU_ERROR;
                    return false;
                }
                primary = indexes[0];
                bytes = transformed.data();
            }
            const unsigned tiles = (raw + tile_size - 1) / tile_size;
            const auto entropy_start = Clock::now();
            cuda_check(cudaMemcpyAsync(device_input, bytes, raw, cudaMemcpyHostToDevice, stream));
            cuda_check(cudaMemsetAsync(device_first, 0xff, tiles * alphabet * sizeof(unsigned), stream));
            cuda_check(cudaMemsetAsync(device_last, 0, tiles * alphabet * sizeof(unsigned), stream));
            summarize_spans<<<(raw + mask_span - 1) / mask_span, mask_span, 0, stream>>>(
                device_input, raw, device_masks, device_first, device_last);
            cuda_check(cudaGetLastError());
            first_occurrence_order<<<tiles, 128, 0, stream>>>(device_first, device_order);
            cuda_check(cudaGetLastError());
            reverse_ranks<<<(raw + 255) / 256, 256, 0, stream>>>(
                device_input, raw, device_masks, device_last, device_ranks);
            cuda_check(cudaGetLastError());
            if (extreme) encode_tiles<true><<<tiles, 64, 0, stream>>>(device_input, raw, device_output, device_runs,
                                                   device_ranks, device_order, device_metadata);
            else encode_tiles<false><<<tiles, 64, 0, stream>>>(device_input, raw, device_output, device_runs,
                                                   device_ranks, device_order, device_metadata);
            cuda_check(cudaGetLastError());
            cuda_check(cudaMemcpyAsync(encoded.data(), device_output, raw, cudaMemcpyDeviceToHost, stream));
            cuda_check(cudaMemcpyAsync(metadata.data(), device_metadata, tiles * sizeof(uint2),
                                       cudaMemcpyDeviceToHost, stream));
            cuda_check(cudaStreamSynchronize(stream));
            if (phases) phases->entropy += elapsed_ms(entropy_start);
#ifdef BWT_OVERLAP_LZ
            if (lz_result.valid()) {
                failure = lz_result.get();
                if (failure != FG_OK) return false;
                if (phases) phases->lz += lz_ms;
            }
#endif
            const auto frame_start = Clock::now();
            const unsigned checkpoints = primary ? (raw - 1) / member_stride(raw) : 0;
            std::size_t framed_bwt = 8 + 4 * checkpoints + 8 * tiles;
            for (unsigned tile = 0; tile < tiles; ++tile) framed_bwt += metadata[tile].x;
            const auto framed_lz = 12 + lz_size;
            if (raw + 12 < std::min(framed_bwt, framed_lz)) {
                const Byte *source = original + at;
                if (source != bytes)
                    cuda_check(cudaMemcpyAsync(device_input, source, raw, cudaMemcpyHostToDevice, stream));
                pack_verbatim(source, raw, output);
                if (phases) phases->verbatim_bytes += raw;
            } else if (framed_lz < framed_bwt) {
                if (phases) phases->lz_bytes += raw;
                append_word(output, raw);
                append_word(output, lz_member);
                append_word(output, unsigned(lz_size));
                output.insert(output.end(), lz_output.begin(), lz_output.begin() + lz_size);
            } else {
                append_word(output, raw);
                append_word(output, primary);
                for (unsigned i = 1; i <= checkpoints; ++i) append_word(output, indexes[i]);
                for (unsigned tile = 0; tile < tiles; ++tile) {
                    const auto part = metadata[tile];
                    append_word(output, part.x);
                    append_word(output, part.y ^ primary);
                    const auto begin = encoded.begin() + tile * tile_size;
                    output.insert(output.end(), begin, begin + part.x);
                }
                if (phases) phases->bwt_bytes += raw;
            }
            if (phases) phases->framing += elapsed_ms(frame_start);
            at += raw;
        }
        append_word(output, 0);
        return true;
    }

    fg_status encode(const Byte *original, std::size_t original_size, Buffer &output,
                     double &transform_ms, PhaseTimes *phases = nullptr) {
        failure = FG_OK;
        try {
            cuda_check(cudaSetDevice(device));
            if (!compress_blocks(original, original_size, output, transform_ms, phases))
                return failure == FG_OK ? FG_GPU_ERROR : failure;
            return FG_OK;
        } catch (const CudaException &error) {
            return cuda_status(error.error);
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        } catch (const std::system_error &) {
            return FG_NO_MEMORY;
        }
    }

    bool compress(const Buffer &original, Buffer &output, double &transform_ms,
                  PhaseTimes *phases = nullptr) {
        return encode(original.data(), original.size(), output, transform_ms, phases) == FG_OK;
    }

    fg_status compress_member(const Byte *input, unsigned size, Byte *output, size_t capacity,
                              unsigned *written) {
        if (!written) return FG_INVALID_ARGUMENT;
        *written = 0;
        if ((!input && size) || (!output && capacity) || size > block_size)
            return FG_INVALID_ARGUMENT;
        double transform_ms;
        const auto status = encode(input, size, archive, transform_ms);
        if (status != FG_OK) return status;
        const size_t count = archive.size() - sizeof(magic) - sizeof(unsigned);
        if (count > capacity) return FG_NO_SPACE;
        if (count) std::memcpy(output, archive.data() + sizeof(magic), count);
        *written = unsigned(count);
        return FG_OK;
    }
};
} // namespace fg::fbw
