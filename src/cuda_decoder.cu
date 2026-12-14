#include "fulgur_cuda.h"
#include "warp_restore.cuh"
#include <new>

struct fg_cuda_decoder {
    fg::warp_decode::Decoder impl;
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
    bool used = false;
    const auto status = decoder->impl.decode(static_cast<const fg::byte *>(src), size,
                                              static_cast<fg::byte *>(dst), capacity, written, used);
    if (status == FG_OK && backend) *backend = used ? FG_BACKEND_CUDA : FG_BACKEND_CPU;
    return status;
}
