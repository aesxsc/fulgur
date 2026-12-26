#pragma once
#include "fbw_format.h"
#include "fbw_lz.h"
#include "bwt_inverse.h"
#include "extreme.h"
#include "parallelism.h"
#include "libcubwt.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <future>
#include <iterator>
#include <memory>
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
constexpr unsigned alphabet = 256;

#if BWT_HYBRID_SELECT
constexpr unsigned sample_count = 512;

unsigned read4(const Byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

unsigned sample_hash(unsigned value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

// One jittered position per systematic stratum. Eight-byte duplicate keys
// catch irregular repeats; fixed lags and adjacent transitions distinguish
// local repetition from noise without inspecting file signatures.
void sample_source(const Byte *input, unsigned size, unsigned *result) {
    std::array<unsigned long long, sample_count> keys;
    unsigned lagged = 0, noisy = 0;
    std::array<unsigned, 256> counts{};
    const unsigned limit = size - 7;
    for (unsigned sample = 0; sample < sample_count; ++sample) {
        const unsigned begin = unsigned((static_cast<unsigned long long>(sample) * limit) / sample_count);
        const unsigned end = unsigned((static_cast<unsigned long long>(sample + 1) * limit) / sample_count);
        const unsigned at = begin + sample_hash(sample ^ size) % (end - begin);
        const unsigned long long key = read4(input + at) |
                                       (static_cast<unsigned long long>(read4(input + at + 4)) << 32);
        keys[sample] = key;
        for (unsigned i = 0; i < 8; ++i) ++counts[input[at + i]];
        lagged += (at >= 1 && read4(input + at) == read4(input + at - 1)) ||
                  (at >= 16 && read4(input + at) == read4(input + at - 16)) ||
                  (at >= 256 && read4(input + at) == read4(input + at - 256));
        unsigned transitions = 0;
        for (unsigned byte = 0; byte < 7; ++byte)
            transitions += Byte(key >> (byte * 8)) != Byte(key >> ((byte + 1) * 8));
        noisy += transitions >= 6;
    }
    // Count every occurrence of repeated keys, including the first.
    std::sort(keys.begin(), keys.end());
    unsigned duplicate = 0;
    for (unsigned i = 0; i < sample_count; ++i)
        duplicate += (i && keys[i - 1] == keys[i]) ||
                     (i + 1 < sample_count && keys[i + 1] == keys[i]);
    result[0] = duplicate;
    result[1] = lagged;
    result[2] = noisy;
    // A broad alphabet can still be skewed. If compression is
    // likely, transform first so host entropy coding overlaps CUDA
    // LZ. The usual smaller-of-both selection still applies.
    unsigned deviation = 0;
    for (auto n : counts) {
        const int delta = int(n) - int(8 * sample_count / 256);
        deviation += unsigned(delta * delta);
    }
    result[3] = deviation;
}
#endif

// Sum the contributions of each position in the period, including any
// incomplete final copy. At 256 MiB the weighted sum still fits uint64_t.
unsigned period_checksum(const Byte *input, unsigned size, unsigned period) {
    unsigned long long a = 1, b = size;
    for (unsigned i = 0; i < period; ++i) {
        const unsigned long long n = 1 + (size - 1 - i) / period;
        a += n * input[i];
        b += (n * (size - i) - period * n * (n - 1) / 2) * input[i];
    }
    return unsigned(a % adler_mod) | (unsigned(b % adler_mod) << 16);
}

struct CudaException { cudaError_t error; };

fg_status cuda_status(cudaError_t error) {
    return error == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw CudaException{status};
}

template<bool Extreme>
bool encode_tiles_host(const Byte *input, unsigned size, unsigned tiles, Byte *output,
                       std::array<uint2, tile_count> &metadata) {
    constexpr unsigned width = Extreme ? bwt::joint_tile : tile_size;
    bwt::TileQueue queue;
    const auto worker = [&](unsigned, unsigned) {
        try {
            std::vector<Byte> ranks(std::min(size, width));
            std::unique_ptr<bwt::Model<Extreme>> model;
            std::unique_ptr<bwt::Joint> joint;
            if constexpr (Extreme) joint = std::make_unique<bwt::Joint>();
            else model = std::make_unique<bwt::Model<Extreme>>();
            Byte initial[alphabet];
            for (unsigned tile = queue.take(); tile < tiles; tile = queue.take()) {
                const unsigned at = tile * width;
                const unsigned raw = std::min(width, size - at);
                const Byte *data = input + at;
                Byte *payload = output + at;
                unsigned packed = raw;
                if constexpr (Extreme) packed = bwt::encode_joint(data, raw, payload, ranks.data(), *joint);
                else if (raw > 4) {
                    const unsigned symbols = bwt::reverse_runs(data, raw, ranks.data(), initial);
                    model->init();
                    const unsigned rank_size = bwt::encode_field<true, false, Extreme>(
                        data, raw, payload + 4, raw - 4, ranks.data(), *model, initial, symbols);
                    if (rank_size + 4 < raw) {
                        const unsigned available = raw - 4 - rank_size;
                        const unsigned run_size = bwt::encode_field<false, false, Extreme>(
                            data, raw, payload + 4 + rank_size, available, ranks.data(), *model,
                            initial, symbols);
                        if (run_size < available) {
                            packed = 4 + rank_size + run_size;
                            for (unsigned i = 0; i < 4; ++i)
                                payload[i] = Byte(rank_size >> (8 * i));
                        }
                    }
                }
                if (packed == raw) std::memcpy(payload, data, raw);
                metadata[tile] = make_uint2(packed, checksum(data, raw));
            }
        } catch (const std::bad_alloc &) {
            return false;
        }
        return true;
    };
    const unsigned limit = size < (8u << 20) ? 8u : 16u;
    return bwt::parallel_ranges<64>(tiles, Extreme ? available_threads() : std::min(limit, available_threads()), worker);
}

} // namespace

struct Encoder {
    bool extreme = false;
    int device = 0;
    void *bwt_storage = nullptr;
    unsigned bwt_capacity = 0;
    lz::LzEncoder *lz = nullptr;
    Buffer transformed, encoded, lz_output, archive;
    std::array<uint2, tile_count> metadata{};
    fg_status failure = FG_OK;

    bool init() { return init_status(-1) == FG_OK; }

    fg_status init_status(int selected_device) {
        device = selected_device == -1 ? 0 : selected_device;
        try {
            cuda_check(cudaSetDevice(device));
            const auto created = lz::create(&lz, device);
            if (created != FG_OK) return created;
            return FG_OK;
        } catch (const CudaException &error) {
            return cuda_status(error.error);
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        } catch (const std::system_error &) {
            return FG_NO_MEMORY;
        }
    }

    // Max-ratio rounds up reusable buffers. Extreme requests only the
    // transformed input length, including for a short first member.
    static unsigned workspace_size(unsigned size) {
        unsigned capacity = 1u << 20;
        while (capacity < size) capacity *= 2;
        return capacity;
    }

    fg_status reserve_transform(unsigned size) {
        const unsigned capacity = extreme ? size : workspace_size(size);
        if (transformed.size() < size) transformed.resize(capacity);
        if (encoded.size() < size) encoded.resize(capacity);
        if (bwt_capacity >= size || size < 16) return FG_OK;
        if (bwt_storage) {
            const auto status = libcubwt_free_device_storage(bwt_storage);
            bwt_storage = nullptr;
            bwt_capacity = 0;
            if (status != LIBCUBWT_NO_ERROR) return FG_GPU_ERROR;
        }
        void *fresh = nullptr;
        const auto status = libcubwt_allocate_device_storage(&fresh, capacity);
        if (status == LIBCUBWT_GPU_NOT_ENOUGH_MEMORY || status == LIBCUBWT_NOT_ENOUGH_MEMORY)
            return FG_NO_MEMORY;
        if (status != LIBCUBWT_NO_ERROR || !fresh) return FG_GPU_ERROR;
        bwt_storage = fresh;
        bwt_capacity = capacity;
        return FG_OK;
    }

    void reserve_lz(unsigned size) {
        if (lz_output.size() < fg_compress_bound(size))
            lz_output.resize(fg_compress_bound(extreme ? size : workspace_size(size)));
    }

    fg_status ensure_lz() {
        if (lz) return FG_OK;
        return lz::create(&lz, device);
    }

    fg_status trim() {
        int previous = 0;
        const bool have_prev = cudaGetDevice(&previous) == cudaSuccess;
        fg_status result = FG_OK;
        if (cudaSetDevice(device) != cudaSuccess) {
            cudaGetLastError();
            return FG_GPU_ERROR;
        }
        if (bwt_storage) {
            const auto st = libcubwt_free_device_storage(bwt_storage);
            bwt_storage = nullptr;
            bwt_capacity = 0;
            if (st != LIBCUBWT_NO_ERROR) result = FG_GPU_ERROR;
        }
        if (lz) {
            lz::destroy(lz);
            lz = nullptr;
        }
        Buffer().swap(transformed);
        Buffer().swap(encoded);
        Buffer().swap(lz_output);
        Buffer().swap(archive);
        if (have_prev && previous != device && cudaSetDevice(previous) != cudaSuccess) {
            cudaGetLastError();
            if (result == FG_OK) result = FG_GPU_ERROR;
        }
        return result;
    }

    ~Encoder() {
        int previous = 0;
        const bool restore = cudaGetDevice(&previous) == cudaSuccess &&
                             cudaSetDevice(device) == cudaSuccess;
        if (bwt_storage) libcubwt_free_device_storage(bwt_storage);
        lz::destroy(lz);
        if (restore) cudaSetDevice(previous);
    }

    bool pack_period(const Byte *input, unsigned raw, Buffer &output) {
        if (raw < 16) return false;
        const unsigned limit = std::min(max_period, raw / 2);
        // Match the CUDA search exactly. Only the first eight-byte
        // recurrence is eligible for a whole-member comparison.
        unsigned period = 1;
        while (period <= limit && std::memcmp(input, input + period, 8)) ++period;
        if (period > limit || std::memcmp(input, input + period, raw - period)) return false;
        std::size_t length = 0;
        failure = ensure_lz();
        if (failure != FG_OK) return false;
        reserve_lz(period);
        failure = lz::compress(lz, input, period, lz_output.data(), lz_output.size(), &length);
        if (failure != FG_OK) return false;
        const unsigned packed = unsigned(std::min<std::size_t>(period, length));
        append_word(output, raw);
        append_word(output, periodic_member);
        append_word(output, period);
        append_word(output, packed);
        append_word(output, period_checksum(input, raw, period));
        const Byte *body = packed == period ? input : lz_output.data();
        output.insert(output.end(), body, body + packed);
        return true;
    }

    void pack_verbatim(const Byte *bytes, unsigned raw, Buffer &output) {
        append_word(output, raw);
        append_word(output, verbatim_member);
        append_word(output, checksum(bytes, raw));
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
            const auto start = output.size();
            const bool periodic = pack_period(bytes, raw, output);
            const auto period_bytes = output.size() - start;
            if (failure != FG_OK) return false;
            if (phases) phases->periods += elapsed_ms(period_begin);
            // A BWT record needs two words, a tile header, and at
            // least six range bytes. A shorter period wins outright.
            if (periodic && (!extreme || period_bytes <= 22)) {
                if (phases) phases->period_bytes += raw;
                at += raw;
                continue;
            }
            if (!extreme) reserve_lz(raw);
            std::size_t lz_size = 0;
            bool lz_done = false;
            const auto run_lz = [&](double *elapsed) -> fg_status {
                const auto begin = Clock::now();
                const auto ready = ensure_lz();
                if (ready != FG_OK) return ready;
                const auto status = lz::compress(lz, original + at, raw, lz_output.data(),
                                                 lz_output.size(), &lz_size);
                if (elapsed) *elapsed = elapsed_ms(begin);
                return status;
            };
#if BWT_HYBRID_SELECT
            if (extreme && !periodic && raw >= 8192 && fg::extreme::likely_incompressible(bytes, raw)) {
                const auto frame_start = Clock::now();
                pack_verbatim(bytes, raw, output);
                if (phases) {
                    phases->verbatim_bytes += raw;
                    phases->framing += elapsed_ms(frame_start);
                }
                at += raw;
                continue;
            }
            if (!extreme && raw >= 4096) {
                const auto selection_begin = Clock::now();
                unsigned sample[4];
                sample_source(bytes, raw, sample);
#if BWT_HYBRID_SELECT == 1
                const bool likely_verbatim = sample[0] <= 2 && sample[1] <= 64 && sample[2] >= 256 &&
                                             sample[3] < 2 * 8 * sample_count;
                const unsigned lz_threshold = raw - raw / 512;
#else
                const bool likely_verbatim = sample[0] <= 32 && sample[1] <= 192 && sample[2] >= 128;
                const unsigned lz_threshold = raw - raw / 16;
#endif
                if (likely_verbatim) {
                    double lz_ms = 0;
                    failure = run_lz(&lz_ms);
                    if (failure != FG_OK) return false;
                    if (phases) phases->lz += lz_ms;
                    lz_done = true;
                }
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
            failure = reserve_transform(raw);
            if (failure != FG_OK) return false;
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
            const unsigned width = extreme ? bwt::joint_tile : tile_size;
            const unsigned tiles = (raw + width - 1) / width;
            const auto entropy_start = Clock::now();
            // Run GPU LZ concurrently with parallel CPU tile range coding so
            // libcubwt_bwt_aux runs without GPU contention and sequential range
            // coding executes across CPU cores without extra H2D/D2H copies.
            double lz_ms = 0;
            std::future<fg_status> lz_result;
            // A sparse BWT of printable input rarely benefits from LZ.
            // Keep competing on binary streams, even with many zero runs.
            // Only dictionary streams can exceed the LZ trial limit.
            if (extreme && raw > (512u << 20)) {
                lz_done = true;
                lz_size = raw + 1;
            } else if (extreme && raw >= (8u << 20)) {
                unsigned changes = 0, printable = 0;
                for (unsigned k = 0; k < 4096; ++k) {
                    const unsigned i = 1 + k * ((raw - 1) / 4096);
                    changes += bytes[i] != bytes[i - 1];
                    printable += bytes[i] >= 32 && bytes[i] < 127;
                }
                if (changes < 1024 && printable > 3584) {
                    lz_done = true;
                    lz_size = raw + 1;
                }
            }
            if (!lz_done) {
                if (extreme) reserve_lz(raw);
#ifdef BWT_OVERLAP_LZ
                lz_result = std::async(std::launch::async, [&] { return run_lz(&lz_ms); });
#else
                failure = run_lz(&lz_ms);
                if (failure != FG_OK) return false;
                if (phases) phases->lz += lz_ms;
#endif
            }
            const bool encoded_ok = extreme
                ? encode_tiles_host<true>(bytes, raw, tiles, encoded.data(), metadata)
                : encode_tiles_host<false>(bytes, raw, tiles, encoded.data(), metadata);
            if (phases) phases->entropy += elapsed_ms(entropy_start);
            if (lz_result.valid()) {
                const auto lz_status = lz_result.get();
                if (phases) phases->lz += lz_ms;
                if (extreme && lz_status == FG_NO_MEMORY) {
                    // The optional LZ arenas can exceed the remaining VRAM.
                    lz_size = raw + 1;
                } else if (lz_status != FG_OK) {
                    failure = lz_status;
                    return false;
                }
            }
            if (!encoded_ok) {
                failure = FG_NO_MEMORY;
                return false;
            }
            const auto frame_start = Clock::now();
            const unsigned checkpoints = primary ? (raw - 1) / member_stride(raw) : 0;
            std::size_t framed_bwt = 8 + 4 * checkpoints + 8 * tiles;
            for (unsigned tile = 0; tile < tiles; ++tile) framed_bwt += metadata[tile].x;
            const auto framed_lz = 12 + lz_size;
            if (periodic) {
                if (period_bytes <= std::min<std::size_t>(raw + 12, std::min(framed_bwt, framed_lz))) {
                    if (phases) phases->period_bytes += raw;
                    at += raw;
                    continue;
                }
                output.resize(start);
            }
            if (raw + 12 < std::min(framed_bwt, framed_lz)) {
                pack_verbatim(original + at, raw, output);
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
                    const auto begin = encoded.begin() + tile * width;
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
            output.reserve(fg_compress_bound(original_size));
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
