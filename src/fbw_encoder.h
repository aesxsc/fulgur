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
#include <cstring>
#include <future>
#include <iterator>
#include <memory>
#include <new>
#include <system_error>

namespace fg::fbw {
namespace {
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

bool encode_tiles_host(const Byte *input, unsigned size, unsigned tiles, Byte *output,
                       std::array<uint2, tile_count> &metadata) {
    constexpr unsigned width = bwt::joint_tile;
    bwt::TileQueue queue;
    const auto worker = [&](unsigned, unsigned) {
        try {
            std::vector<Byte> ranks(std::min(size, width));
            auto joint = std::make_unique<bwt::Joint>();
            for (unsigned tile = queue.take(); tile < tiles; tile = queue.take()) {
                const unsigned at = tile * width;
                const unsigned raw = std::min(width, size - at);
                const Byte *data = input + at;
                Byte *payload = output + at;
                const unsigned packed = bwt::encode_joint(data, raw, payload, ranks.data(), *joint);
                if (packed == raw) std::memcpy(payload, data, raw);
                metadata[tile] = make_uint2(packed, checksum(data, raw));
            }
        } catch (const std::bad_alloc &) {
            return false;
        }
        return true;
    };
    return bwt::parallel_ranges<64>(tiles, available_threads(), worker);
}

} // namespace

struct Encoder {
    int device = 0;
    void *bwt_storage = nullptr;
    unsigned bwt_capacity = 0;
    lz::LzEncoder *lz = nullptr;
    Buffer transformed, encoded, lz_output, archive;
    std::array<uint2, tile_count> metadata{};
    fg_status failure = FG_OK;

    fg_status init_status(int selected_device) {
        device = selected_device == -1 ? 0 : selected_device;
        try {
            cuda_check(cudaSetDevice(device));
            return lz::create(&lz, device);
        } catch (const CudaException &error) {
            return cuda_status(error.error);
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        } catch (const std::system_error &) {
            return FG_NO_MEMORY;
        }
    }

    fg_status reserve_transform(unsigned size) {
        if (transformed.size() < size) transformed.resize(size);
        if (encoded.size() < size) encoded.resize(size);
        if (bwt_capacity >= size || size < 16) return FG_OK;
        if (bwt_storage) {
            const auto status = libcubwt_free_device_storage(bwt_storage);
            bwt_storage = nullptr;
            bwt_capacity = 0;
            if (status != LIBCUBWT_NO_ERROR) return FG_GPU_ERROR;
        }
        void *fresh = nullptr;
        const auto status = libcubwt_allocate_device_storage(&fresh, size);
        if (status == LIBCUBWT_GPU_NOT_ENOUGH_MEMORY || status == LIBCUBWT_NOT_ENOUGH_MEMORY)
            return FG_NO_MEMORY;
        if (status != LIBCUBWT_NO_ERROR || !fresh) return FG_GPU_ERROR;
        bwt_storage = fresh;
        bwt_capacity = size;
        return FG_OK;
    }

    void reserve_lz(unsigned size) {
        const size_t bound = fg_compress_bound(size);
        if (lz_output.size() < bound) lz_output.resize(bound);
    }

    fg_status ensure_lz() {
        return lz ? FG_OK : lz::create(&lz, device);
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
        // Only the first eight-byte recurrence is eligible for a whole-member comparison.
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

    bool compress_blocks(const Byte *original, std::size_t original_size, Buffer &output) {
        output.assign(std::begin(magic), std::end(magic));
        for (std::size_t at = 0; at < original_size;) {
            const unsigned raw = unsigned(std::min<std::size_t>(block_size, original_size - at));
            const Byte *bytes = original + at;
            const auto start = output.size();
            const bool periodic = pack_period(bytes, raw, output);
            const auto period_bytes = output.size() - start;
            if (failure != FG_OK) return false;
            // A BWT record needs two words, a tile header, and at
            // least six range bytes. A shorter period wins outright.
            if (periodic && period_bytes <= 22) {
                at += raw;
                continue;
            }
            if (!periodic && raw >= 8192 && fg::extreme::likely_incompressible(bytes, raw)) {
                pack_verbatim(bytes, raw, output);
                at += raw;
                continue;
            }
            failure = reserve_transform(raw);
            if (failure != FG_OK) return false;
            unsigned primary = 0;
            std::array<unsigned, index_count> indexes{};
            if (raw >= 16) {
                const auto status = libcubwt_bwt_aux(bwt_storage, bytes, transformed.data(), raw,
                                                     member_stride(raw), indexes.data());
                if (status != 0 || indexes[0] == 0 || indexes[0] > raw) {
                    if (status != 0) failure = FG_GPU_ERROR;
                    return false;
                }
                primary = indexes[0];
                bytes = transformed.data();
            }
            constexpr unsigned width = bwt::joint_tile;
            const unsigned tiles = (raw + width - 1) / width;
            // Run GPU LZ concurrently with parallel CPU tile range coding so
            // libcubwt_bwt_aux runs without GPU contention and sequential range
            // coding executes across CPU cores without extra H2D/D2H copies.
            std::size_t lz_size = 0;
            bool lz_done = false;
            std::future<fg_status> lz_result;
            // A sparse BWT of printable input rarely benefits from LZ.
            // Keep competing on binary streams, even with many zero runs.
            // Only dictionary streams can exceed the LZ trial limit.
            if (raw > (512u << 20)) {
                lz_done = true;
                lz_size = raw + 1;
            } else if (raw >= (8u << 20)) {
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
                reserve_lz(raw);
                lz_result = std::async(std::launch::async, [&] {
                    const auto ready = ensure_lz();
                    if (ready != FG_OK) return ready;
                    return lz::compress(lz, original + at, raw, lz_output.data(),
                                        lz_output.size(), &lz_size);
                });
            }
            const bool encoded_ok = encode_tiles_host(bytes, raw, tiles, encoded.data(), metadata);
            if (lz_result.valid()) {
                const auto lz_status = lz_result.get();
                if (lz_status == FG_NO_MEMORY) {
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
            const unsigned checkpoints = primary ? (raw - 1) / member_stride(raw) : 0;
            std::size_t framed_bwt = 8 + 4 * checkpoints + 8 * tiles;
            for (unsigned tile = 0; tile < tiles; ++tile) framed_bwt += metadata[tile].x;
            const auto framed_lz = 12 + lz_size;
            if (periodic) {
                if (period_bytes <= std::min<std::size_t>(raw + 12, std::min(framed_bwt, framed_lz))) {
                    at += raw;
                    continue;
                }
                output.resize(start);
            }
            if (raw + 12 < std::min(framed_bwt, framed_lz)) {
                pack_verbatim(original + at, raw, output);
            } else if (framed_lz < framed_bwt) {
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
            }
            at += raw;
        }
        append_word(output, 0);
        return true;
    }

    fg_status encode(const Byte *original, std::size_t original_size, Buffer &output) {
        failure = FG_OK;
        try {
            cuda_check(cudaSetDevice(device));
            output.reserve(fg_compress_bound(original_size));
            if (!compress_blocks(original, original_size, output))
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

    fg_status compress_member(const Byte *input, unsigned size, Byte *output, size_t capacity,
                              unsigned *written) {
        if (!written) return FG_INVALID_ARGUMENT;
        *written = 0;
        if ((!input && size) || (!output && capacity) || size > block_size)
            return FG_INVALID_ARGUMENT;
        const auto status = encode(input, size, archive);
        if (status != FG_OK) return status;
        const size_t count = archive.size() - sizeof(magic) - sizeof(unsigned);
        if (count > capacity) return FG_NO_SPACE;
        if (count) std::memcpy(output, archive.data() + sizeof(magic), count);
        *written = unsigned(count);
        return FG_OK;
    }
};
} // namespace fg::fbw
