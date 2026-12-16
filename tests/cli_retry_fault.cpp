#include "fulgur.h"
#ifdef FG_TEST_CUDA_DECODE
#include "fulgur_cuda.h"
#endif

#include <cstdlib>
#include <cstring>

// Link only into the test CLI, with its stream calls renamed to these wrappers.
namespace {
const char partial[256 << 10] = "injected partial output";

template <class Compress>
fg_status run(Compress compress, fg_encoder *encoder,
              fg_read_fn read, fg_write_fn write, void *user) {
    const char *fault = std::getenv("FULGUR_TEST_CUDA_FAILURE");
    if (!fault) return compress(encoder, read, write, user);
    if (fg_encoder_backend(encoder) != FG_BACKEND_CUDA) {
        if (std::strcmp(fault, "both") == 0) return FG_IO_ERROR;
        return compress(encoder, read, write, user);
    }
    char input[4096];
    size_t consumed = 0;
    auto status = read(user, input, sizeof(input), &consumed);
    if (status != FG_OK) return status;
    if (consumed != sizeof(input)) return FG_IO_ERROR;
    status = write(user, partial, sizeof(partial));
    if (status != FG_OK) return status;
    if (std::strcmp(fault, "memory") == 0) return FG_NO_MEMORY;
    if (std::strcmp(fault, "io") == 0) return FG_IO_ERROR;
    return FG_GPU_ERROR;
}
}

extern "C" fg_status injected_stream(fg_encoder *encoder, fg_read_fn read,
                                       fg_write_fn write, void *user) {
    return run(fg_compress_stream, encoder, read, write, user);
}

extern "C" fg_status injected_pipelined(fg_encoder *encoder, fg_read_fn read,
                                          fg_write_fn write, void *user) {
    return run(fg_compress_stream_pipelined, encoder, read, write, user);
}

extern "C" fg_status injected_checked(fg_encoder *encoder, fg_read_fn read,
                                        fg_write_fn write, void *user, int pipelined) {
    const auto compress = [pipelined](fg_encoder *context, fg_read_fn reader,
                                       fg_write_fn writer, void *opaque) {
        return fg_compress_stream_checked(context, reader, writer, opaque, pipelined);
    };
    return run(compress, encoder, read, write, user);
}

#ifdef FG_TEST_CUDA_DECODE
extern "C" fg_status injected_cuda_decompress_stream(fg_cuda_decoder *decoder, fg_read_fn read,
                                                       fg_write_fn write, void *user,
                                                       fg_backend *backend) {
    const char *fault = std::getenv("FULGUR_TEST_CUDA_DECODE_FAILURE");
    if (!fault) return fg_cuda_decompress_stream(decoder, read, write, user, backend);
    *backend = FG_BACKEND_NONE;
    if (std::strncmp(fault, "archive-", 8) == 0) {
        struct DecodeFault {
            fg_read_fn read;
            fg_write_fn write;
            void *user;
            size_t remaining;
            fg_status failure;
        } state{read, write, user, 384 << 10,
                std::strcmp(fault, "archive-memory") == 0 ? FG_NO_MEMORY : FG_GPU_ERROR};
        auto source = [](void *opaque, void *dst, size_t capacity, size_t *count) {
            auto &state = *static_cast<DecodeFault *>(opaque);
            return state.read(state.user, dst, capacity, count);
        };
        auto target = [](void *opaque, const void *src, size_t size) {
            auto &state = *static_cast<DecodeFault *>(opaque);
            // Emit a complete small TAR member and part of the next member.
            const size_t bytes = size < state.remaining ? size : state.remaining;
            const auto status = state.write(state.user, src, bytes);
            if (status != FG_OK) return status;
            state.remaining -= bytes;
            return state.remaining ? FG_OK : state.failure;
        };
        return fg_decompress_stream(source, target, &state);
    }
    char input[64];
    // Consume past the CLI's saved prefix so a retry must reset both the
    // FILE position and the replay bookkeeping.
    for (size_t total = 0; total < sizeof(input);) {
        size_t consumed = 0;
        const auto status = read(user, input + total, sizeof(input) - total, &consumed);
        if (status != FG_OK) return status;
        if (!consumed) return FG_IO_ERROR;
        total += consumed;
    }
    const auto status = write(user, partial, sizeof(partial));
    if (status != FG_OK) return status;
    if (std::strcmp(fault, "memory") == 0) return FG_NO_MEMORY;
    if (std::strcmp(fault, "bad-data") == 0) return FG_BAD_DATA;
    return FG_GPU_ERROR;
}
#endif
