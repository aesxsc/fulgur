#include "fulgur_cuda.h"
#include "warp_restore.cuh"
#include "cuda_high_decoder.cuh"
#include <new>

struct fg_cuda_decoder {
    fg::warp_decode::Decoder impl;
    fg::high_decode::HighDecoder high;
};

fg_status fg_cuda_decoder_create(fg_cuda_decoder **decoder) {
    if (!decoder) return FG_INVALID_ARGUMENT;
    *decoder = nullptr;
    auto *ctx = new (std::nothrow) fg_cuda_decoder;
    if (!ctx) return FG_NO_MEMORY;
    const auto status = ctx->impl.init();
    if (status != FG_OK) delete ctx;
    else *decoder = ctx;
    return status;
}

void fg_cuda_decoder_destroy(fg_cuda_decoder *decoder) {
    delete decoder;
}

fg_status fg_cuda_decompress_host(fg_cuda_decoder *decoder, const void *src, size_t size,
                                  void *dst, size_t capacity, size_t *written, fg_backend *backend) {
    if (backend) *backend = FG_BACKEND_NONE;
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if (!decoder) return FG_INVALID_ARGUMENT;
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

    // Try production High GPU decoder (v64 parallel shared rANS, v12/v64 direct rANS,
    // SPPE structured entropy, verbatim, and v7 linked/plain records).
    bool used_high = false;
    const auto high_status = decoder->high.decode_host(in, size, out, capacity, written, used_high, false);
    if (high_status == FG_OK) {
        if (backend) *backend = used_high ? FG_BACKEND_CUDA : FG_BACKEND_CPU;
        return FG_OK;
    }
    if (high_status != FG_UNSUPPORTED) return high_status;

    // Seamless portable CPU fallback for small/legacy/atypical archives (v10, v12 serial, FBW, etc.).
    const auto cpu_status = fg_decompress(src, size, dst, capacity, written);
    if (cpu_status == FG_OK && backend) *backend = FG_BACKEND_CPU;
    return cpu_status;
}

fg_status fg_cuda_decompress_stream(fg_cuda_decoder *decoder, fg_read_fn reader,
                                    fg_write_fn writer, void *user, fg_backend *backend) {
    if (backend) *backend = FG_BACKEND_NONE;
    if (!decoder) return FG_INVALID_ARGUMENT;
    decoder->impl.used = false;
    auto result = fg::accelerated_stream(reader, writer, user, decoder->impl);
    if (result == FG_OK && backend) *backend = decoder->impl.used ? FG_BACKEND_CUDA : FG_BACKEND_CPU;
    return result;
}
