#include "fulgur_cuda.h"
#include "stream_checksum.h"
#include "warp_restore.cuh"
#include "cuda_high_decoder.cuh"
#include "fbw_unbwt.cuh"
#include <cstring>
#include <new>

struct fg_cuda_decoder {
    fg::warp_decode::Decoder impl;
    fg::high_decode::HighDecoder high;
    fg::fbw_decode::UnbwtDecoder unbwt;
};

namespace {
struct UnifiedStreamAccel : fg::StreamAccelerator {
    fg_cuda_decoder &dec;
    unsigned version = 7u;
    int device = 0;
    bool slot_used_high[2]{};
    bool used_gpu = false;

    explicit UnifiedStreamAccel(fg_cuda_decoder &d) : dec(d) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            device = 0;
        }
    }

    void set_version(unsigned v) override { version = v; }

    fg::byte *finished_input(unsigned index) override {
        if (!fg::v16::is_superblock(version)) return nullptr;
        return dec.high.finished_stream_input(index);
    }

    fg_status submit(unsigned index, const fg::byte *src, size_t size, fg::byte *dst,
                     size_t raw, bool &accepted) override {
        accepted = false;
        slot_used_high[index] = false;
        if (version == 7u) {
            const auto st = dec.impl.submit(index, src, size, dst, raw, accepted);
            if (accepted) { used_gpu = true; return st; }
            if (st != FG_OK) return st;
        }
        const auto st = dec.high.submit_stream_range(index, version, src, size, raw, accepted);
        if (accepted) {
            slot_used_high[index] = true;
            used_gpu = true;
        }
        return st;
    }

    fg_status finish(unsigned index, fg::byte *dst, const fg::byte **view) override {
        if (slot_used_high[index]) {
            slot_used_high[index] = false;
            return dec.high.finish_stream_range(index, dst, view);
        }
        return dec.impl.finish(index, dst, view);
    }

    void fbw_prewarm(unsigned size) override {
        if (size < (8u << 20)) return;
        if (cudaSetDevice(device) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        const size_t other_vram = dec.high.device_bytes() + dec.impl.device_bytes();
        (void)dec.unbwt.ensure(size, other_vram);
    }

    fg_status fbw_inverse_bwt(const fg::byte *transformed, fg::byte *output, unsigned size,
                              const unsigned *indexes, unsigned stride) override {
        const size_t other_vram = dec.high.device_bytes() + dec.impl.device_bytes();
        const auto st = dec.unbwt.inverse_bwt(transformed, output, size, indexes, stride, other_vram);
        if (st == FG_OK) used_gpu = true;
        return st;
    }
};
} // namespace

fg_status fg_cuda_decoder_create(fg_cuda_decoder **decoder) {
    fg::clear_last_error();
    if (!decoder) return FG_INVALID_ARGUMENT;
    *decoder = nullptr;
    auto *ctx = new (std::nothrow) fg_cuda_decoder;
    if (!ctx) return FG_NO_MEMORY;
    const auto status = ctx->high.on_device() ? ctx->impl.init() : FG_GPU_ERROR;
    if (status != FG_OK) delete ctx;
    else *decoder = ctx;
    return status;
}

fg_status fg_cuda_decoder_trim(fg_cuda_decoder *decoder) {
    fg::clear_last_error();
    if (!decoder) return FG_INVALID_ARGUMENT;
    if (!decoder->high.on_device()) return FG_GPU_ERROR;
    const auto high_st = decoder->high.trim();
    const auto warp_st = decoder->impl.trim();
    const auto unbwt_st = decoder->unbwt.trim();
    if (high_st != FG_OK) return high_st;
    return warp_st != FG_OK ? warp_st : unbwt_st;
}

void fg_cuda_decoder_destroy(fg_cuda_decoder *decoder) {
    delete decoder;
}

fg_status fg_cuda_decompress_host(fg_cuda_decoder *decoder, const void *src, size_t size,
                                  void *dst, size_t capacity, size_t *written, fg_backend *backend) {
    fg::clear_last_error();
    if (backend) *backend = FG_BACKEND_NONE;
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if (!decoder) return FG_INVALID_ARGUMENT;
    if (!decoder->high.on_device()) return FG_GPU_ERROR;
    const auto *in = static_cast<const fg::byte *>(src);
    auto *out = static_cast<fg::byte *>(dst);
    if ((!in && size) || (!out && capacity)) return FG_INVALID_ARGUMENT;

    // Fast path for independent v7 records via warp_restore (low memory, no jump).
    size_t total = 0;
    if (fg::warp_decode::eligible(in, size, capacity, total)) {
        bool used = false;
        const auto status = decoder->impl.decode(in, size, out, capacity, written, used);
        if (status == FG_OK && backend) *backend = used ? FG_BACKEND_CUDA : FG_BACKEND_CPU;
        return status;
    }

    // Try production High GPU decoder (v17/v19 superblocks, interleaved direct rANS,
    // WPPE, SPPE, verbatim, and v7 linked/plain records).
    bool used_high = false;
    const auto high_status = decoder->high.decode_host(in, size, out, capacity, written, used_high);
    if (high_status == FG_OK) {
        if (backend) *backend = used_high ? FG_BACKEND_CUDA : FG_BACKEND_CPU;
        return FG_OK;
    }
    if (high_status != FG_UNSUPPORTED) return high_status;

    // GPU-accelerated inverse BWT for raw or FGIC-checked FBW archives
    // (falls back cleanly to CPU on small blocks or VRAM limits).
    {
        const fg::byte *fbw_in = in;
        size_t fbw_size = size;
        bool is_fbw = (fbw_size >= 3 && std::memcmp(fbw_in, fg::extreme_magic, 3) == 0);
        if (!is_fbw && fg_checksum::has_magic(in, size)) {
            constexpr size_t hdr_sz = sizeof(fg_checksum::header);
            if (size >= hdr_sz + fg_checksum::footer_size &&
                std::memcmp(in, fg_checksum::header, hdr_sz) == 0 &&
                size - hdr_sz - fg_checksum::footer_size >= 3 &&
                std::memcmp(in + hdr_sz, fg::extreme_magic, 3) == 0) {
                const size_t covered = size - fg_checksum::footer_size;
                const auto footer = fg_checksum::canonical(XXH3_128bits(in, covered));
                if (std::memcmp(in + covered, footer.digest, fg_checksum::footer_size) != 0)
                    return FG_BAD_DATA;
                fbw_in = in + hdr_sz;
                fbw_size = covered - hdr_sz;
                is_fbw = true;
            }
        }
        if (is_fbw) {
            UnifiedStreamAccel accel(*decoder);
            const auto fbw_st = fg::fbw_decompress(fbw_in, fbw_size, dst, capacity, written, &accel);
            if (fbw_st == FG_OK && backend) *backend = accel.used_gpu ? FG_BACKEND_CUDA : FG_BACKEND_CPU;
            return fbw_st;
        }
    }

    // Seamless portable CPU fallback for small/CPU-only archives (v10, small v7/v17/v19, etc.).
    const auto cpu_status = fg_decompress(src, size, dst, capacity, written);
    if (cpu_status == FG_OK && backend) *backend = FG_BACKEND_CPU;
    return cpu_status;
}

fg_status fg_cuda_decompress_stream(fg_cuda_decoder *decoder, fg_read_fn reader,
                                    fg_write_fn writer, void *user, fg_backend *backend) {
    fg::clear_last_error();
    if (backend) *backend = FG_BACKEND_NONE;
    if (!decoder) return FG_INVALID_ARGUMENT;
    if (!decoder->high.on_device()) return FG_GPU_ERROR;
    decoder->impl.used = false;
    UnifiedStreamAccel accel(*decoder);
    auto result = fg::accelerated_stream(reader, writer, user, accel);
    if (result == FG_OK && backend) *backend = accel.used_gpu ? FG_BACKEND_CUDA : FG_BACKEND_CPU;
    return result;
}

fg_status fg_cuda_decompress(fg_cuda_decoder *decoder, const void *src, size_t size,
                             void *dst, size_t capacity, fg_cuda_decode_result *result,
                             struct CUstream_st *stream) {
    fg::clear_last_error();
    if (!decoder || !result || (!src && size) || (!dst && capacity))
        return FG_INVALID_ARGUMENT;
    if ((reinterpret_cast<uintptr_t>(dst) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(result) & (alignof(fg_cuda_decode_result) - 1u)) != 0u)
        return FG_INVALID_ARGUMENT;
    if (!decoder->high.on_device()) return FG_GPU_ERROR;
    return decoder->high.decode_device(
        static_cast<const fg::byte *>(src), size,
        static_cast<fg::byte *>(dst), capacity, result,
        reinterpret_cast<cudaStream_t>(stream));
}

fg_status fg_cuda_decompress_batch(fg_cuda_decoder *decoder,
                                   const void *const *d_srcs, const size_t *d_src_sizes,
                                   void *const *d_dsts, const size_t *d_dst_capacities,
                                   size_t *d_written, int32_t *d_statuses, size_t count,
                                   const fg_cuda_batch_options *options,
                                   struct CUstream_st *stream) {
    fg::clear_last_error();
    if (!decoder) return FG_INVALID_ARGUMENT;
    if (!decoder->high.on_device()) return FG_GPU_ERROR;
    return decoder->high.decode_device_batch(
        d_srcs, d_src_sizes, d_dsts, d_dst_capacities,
        d_written, d_statuses, count, options,
        reinterpret_cast<cudaStream_t>(stream));
}
