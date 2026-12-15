#include "fulgur_cuda.h"
#include <cuda_runtime_api.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void require(int ok, const char *message) {
    if (ok) return;
    fprintf(stderr, "%s\n", message);
    exit(1);
}

static void check_cuda(cudaError_t status) {
    require(status == cudaSuccess, cudaGetErrorString(status));
}

static void check_fulgur(fg_status status) {
    require(status == FG_OK, fg_status_string(status));
}

struct transfer {
    const unsigned char *src;
    unsigned char *dst;
    size_t left, capacity, written;
};

static fg_status read_chunk(void *user, void *dst, size_t cap, size_t *n) {
    struct transfer *t = user;
    if (cap > 4093) cap = 4093;
    *n = t->left < cap ? t->left : cap;
    memcpy(dst, t->src, *n);
    t->src += *n;
    t->left -= *n;
    return FG_OK;
}

static fg_status write_chunk(void *user, const void *src, size_t n) {
    struct transfer *t = user;
    if (n > t->capacity - t->written) return FG_IO_ERROR;
    memcpy(t->dst + t->written, src, n);
    t->written += n;
    return FG_OK;
}

static void check_stream(fg_cuda_decoder *decoder, fg_encoder *encoder, unsigned char *input,
                         size_t bytes, unsigned char *decoded, unsigned char *archive, size_t capacity) {
    struct transfer encode = {input, archive, bytes, capacity, 0};
    check_fulgur(fg_compress_stream_checked(encoder, read_chunk, write_chunk, &encode, 1));
    for (unsigned trial = 0; trial < 5; ++trial) {
        struct transfer decode = {archive, decoded, encode.written, bytes, 0};
        fg_backend backend = FG_BACKEND_CPU;
        fg_status expected = FG_OK;
        if (trial == 0) {
            decode.capacity = 0;
            expected = FG_IO_ERROR;
        } else if (trial == 1) {
            archive[24] ^= 1;
            expected = FG_BAD_DATA;
        } else if (trial == 2) {
            archive[encode.written - 1] ^= 1;
            expected = FG_BAD_DATA;
        } else if (trial == 3) {
            decode.left -= 7;
            expected = FG_BAD_DATA;
        }
        memset(decoded, 0xa5, bytes);
        require(fg_cuda_decompress_stream(decoder, read_chunk, write_chunk, &decode, &backend)
                    == expected, "Unexpected checked CUDA stream status");
        if (trial == 1) archive[24] ^= 1;
        if (trial == 2) archive[encode.written - 1] ^= 1;
        if (expected == FG_OK) {
            require(!decode.left && decode.written == bytes && !memcmp(input, decoded, bytes),
                    "Checked CUDA stream recovery failed");
            require(backend == FG_BACKEND_CUDA, "Expected GPU acceleration for CUDA stream");
        } else require(backend == FG_BACKEND_NONE, "Failed stream reported success");
    }
}

static void check_device_decompress(fg_cuda_decoder *decoder, void *d_archive, size_t arc_bytes,
                                    void *d_output, size_t out_bytes, const unsigned char *expected,
                                    unsigned char *host_scratch, cudaStream_t stream) {
    fg_cuda_decode_result *d_res = NULL;
    fg_cuda_decode_result *h_res = NULL;
    check_cuda(cudaMalloc((void **)&d_res, sizeof(*d_res)));
    check_cuda(cudaMallocHost((void **)&h_res, sizeof(*h_res)));

    /* Synchronous NULL-stream device-to-device decode */
    check_cuda(cudaMemset(d_output, 0x5a, out_bytes));
    check_fulgur(fg_cuda_decompress(decoder, d_archive, arc_bytes, d_output, out_bytes, d_res, NULL));
    check_cuda(cudaMemcpy(h_res, d_res, sizeof(*h_res), cudaMemcpyDeviceToHost));
    require(h_res->status == FG_OK && h_res->written == out_bytes && h_res->reserved == 0,
            "Sync device-to-device decode result mismatch");
    check_cuda(cudaMemcpy(host_scratch, d_output, out_bytes, cudaMemcpyDeviceToHost));
    require(memcmp(host_scratch, expected, out_bytes) == 0, "Sync device-to-device payload mismatch");

    /* Asynchronous stream-ordered device-to-device decode */
    check_cuda(cudaMemsetAsync(d_output, 0x3c, out_bytes, stream));
    check_fulgur(fg_cuda_decompress(decoder, d_archive, arc_bytes, d_output, out_bytes, d_res, stream));
    check_cuda(cudaMemcpyAsync(h_res, d_res, sizeof(*h_res), cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaMemcpyAsync(host_scratch, d_output, out_bytes, cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaStreamSynchronize(stream));
    require(h_res->status == FG_OK && h_res->written == out_bytes && h_res->reserved == 0,
            "Async device-to-device decode result mismatch");
    require(memcmp(host_scratch, expected, out_bytes) == 0, "Async device-to-device payload mismatch");

    /* Capacity too small -> FG_NO_SPACE (sync) */
    if (out_bytes > 0) {
        require(fg_cuda_decompress(decoder, d_archive, arc_bytes, d_output, out_bytes - 1, d_res, NULL)
                    == FG_NO_SPACE, "Device decode accepted undersized capacity");
        check_cuda(cudaMemcpy(h_res, d_res, sizeof(*h_res), cudaMemcpyDeviceToHost));
        require(h_res->status == FG_NO_SPACE && h_res->written == 0,
                "Undersized device decode result mismatch");
    }

    /* Corrupted archive -> FG_BAD_DATA and zero stale bytes leaked into d_output */
    if (arc_bytes > 24 && out_bytes >= 64) {
        unsigned char flip_byte = 0;
        check_cuda(cudaMemcpy(&flip_byte, (unsigned char *)d_archive + 16, 1, cudaMemcpyDeviceToHost));
        flip_byte ^= 1;
        check_cuda(cudaMemcpy((unsigned char *)d_archive + 16, &flip_byte, 1, cudaMemcpyHostToDevice));
        check_cuda(cudaMemsetAsync(d_output, 0x5a, out_bytes, stream));
        check_fulgur(fg_cuda_decompress(decoder, d_archive, arc_bytes, d_output, out_bytes, d_res, stream));
        check_cuda(cudaMemcpyAsync(h_res, d_res, sizeof(*h_res), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaMemcpyAsync(host_scratch, d_output, out_bytes, cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        require(h_res->status == FG_BAD_DATA && h_res->written == 0,
                "Corrupt async device decode did not report FG_BAD_DATA");
        for (size_t i = 0; i < out_bytes; ++i) {
            require(host_scratch[i] == 0x5a, "Corrupt async device decode leaked bytes into d_output");
        }
        flip_byte ^= 1;
        check_cuda(cudaMemcpy((unsigned char *)d_archive + 16, &flip_byte, 1, cudaMemcpyHostToDevice));
        /* Verify decoder recovers cleanly on subsequent valid decode */
        check_fulgur(fg_cuda_decompress(decoder, d_archive, arc_bytes, d_output, out_bytes, d_res, NULL));
        check_cuda(cudaMemcpy(h_res, d_res, sizeof(*h_res), cudaMemcpyDeviceToHost));
        require(h_res->status == FG_OK && h_res->written == out_bytes,
                "Device decoder failed to recover after corrupt archive");
    }

    check_cuda(cudaFreeHost(h_res));
    check_cuda(cudaFree(d_res));
}

int main(void) {
    int devices = 0;
    const cudaError_t availability = cudaGetDeviceCount(&devices);
    if (availability == cudaErrorNoDevice || availability == cudaErrorInsufficientDriver ||
        (availability == cudaSuccess && !devices)) return 77;
    check_cuda(availability);
    struct cudaDeviceProp properties;
    check_cuda(cudaGetDeviceProperties(&properties, 0));
    if (properties.major * 10 + properties.minor < 75) return 77;
    fg_cuda_encoder *encoder = NULL;
    require(fg_cuda_encoder_create(&encoder, FG_HIGH, -1, 0) == FG_INVALID_ARGUMENT && !encoder,
            "The CUDA SDK accepted zero queues");
    require(fg_cuda_encoder_create(&encoder, FG_HIGH, -1, 9) == FG_INVALID_ARGUMENT && !encoder,
            "The CUDA SDK accepted more than eight queues");
    require(fg_cuda_encoder_create(&encoder, FG_MAX_RATIO, -1, 1) == FG_UNSUPPORTED && !encoder,
            "The CUDA SDK accepted an unsupported preset");

    const size_t bytes = (16u << 20) + 524289u;
    const size_t capacity = fg_compress_bound(bytes);
    void *device_input = NULL, *device_archive = NULL, *device_output = NULL, *device_length = NULL;
    void *pinned_input = NULL, *pinned_length = NULL;
    check_cuda(cudaMalloc(&device_input, bytes));
    check_cuda(cudaMalloc(&device_archive, capacity));
    check_cuda(cudaMalloc(&device_output, bytes));
    check_cuda(cudaMalloc(&device_length, sizeof(size_t)));
    check_cuda(cudaMallocHost(&pinned_input, bytes));
    check_cuda(cudaMallocHost(&pinned_length, sizeof(size_t)));
    unsigned char *input = pinned_input;
    size_t *archive_length = pinned_length;
    unsigned char *decoded = malloc(bytes), *archive = malloc(capacity);
    require(decoded && archive, "Unable to allocate CUDA SDK test buffers");
    uint32_t rng = 42;
    for (size_t i = 0; i < bytes; ++i) {
        rng = rng * 1664525u + 1013904223u;
        input[i] = i < (8u << 20) ? (unsigned char)(i % 127u) : (unsigned char)(rng >> 24);
    }
    cudaStream_t stream = NULL;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    fg_cuda_decoder *decoder = NULL;
    require(fg_cuda_decoder_create(NULL) == FG_INVALID_ARGUMENT, "Accepted null decoder handle");
    fg_cuda_decoder_destroy(NULL);
    check_fulgur(fg_cuda_decoder_create(&decoder));
    const fg_preset presets[] = {FG_FAST, FG_BALANCED, FG_HIGH};
    for (unsigned i = 0; i < sizeof(presets) / sizeof(presets[0]); ++i) {
        check_fulgur(fg_cuda_encoder_create(&encoder, presets[i], -1, 8));
        check_fulgur(fg_cuda_compress(encoder, NULL, 0, device_archive, capacity, device_length, NULL));
        check_cuda(cudaMemcpy(archive_length, device_length, sizeof(*archive_length), cudaMemcpyDeviceToHost));
        require(*archive_length <= fg_compress_bound(0), "Empty CUDA archive exceeds its bound");
        check_cuda(cudaMemcpy(archive, device_archive, *archive_length, cudaMemcpyDeviceToHost));
        size_t written = 1;
        check_fulgur(fg_decompress(archive, *archive_length, NULL, 0, &written));
        require(written == 0, "Empty CUDA archive produced bytes");
        {
            fg_cuda_decode_result *d_empty_res = NULL, h_empty_res;
            check_cuda(cudaMalloc((void **)&d_empty_res, sizeof(*d_empty_res)));
            check_fulgur(fg_cuda_decompress(decoder, device_archive, *archive_length, NULL, 0,
                                            d_empty_res, NULL));
            check_cuda(cudaMemcpy(&h_empty_res, d_empty_res, sizeof(h_empty_res), cudaMemcpyDeviceToHost));
            require(h_empty_res.status == FG_OK && h_empty_res.written == 0,
                    "Empty device-to-device decode failed");
            check_cuda(cudaFree(d_empty_res));
        }

        require(fg_cuda_compress(encoder, device_input, bytes, device_archive, capacity - 1,
                                 device_length, stream) == FG_NO_SPACE,
                "The CUDA SDK accepted a destination smaller than the bound");
        check_cuda(cudaMemcpyAsync(device_input, input, bytes, cudaMemcpyHostToDevice, stream));
        check_fulgur(fg_cuda_compress(encoder, device_input, bytes, device_archive, capacity,
                                     device_length, stream));
        check_cuda(cudaMemcpyAsync(archive_length, device_length, sizeof(*archive_length),
                                   cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        require(*archive_length <= capacity, "CUDA archive exceeds its bound");
        check_cuda(cudaMemcpy(archive, device_archive, *archive_length, cudaMemcpyDeviceToHost));
        check_fulgur(fg_decompress(archive, *archive_length, decoded, bytes, &written));
        require(written == bytes && memcmp(input, decoded, bytes) == 0, "CUDA SDK archive differs from input");
        fg_backend backend = FG_BACKEND_NONE;
        memset(decoded, 0xa5, bytes);
        check_fulgur(fg_cuda_decompress_host(decoder, archive, *archive_length, decoded, bytes,
                                             &written, &backend));
        require(backend == FG_BACKEND_CUDA && written == bytes && !memcmp(input, decoded, bytes),
                "Host restoration differs from input");
        check_device_decompress(decoder, device_archive, *archive_length, device_output, bytes,
                                input, decoded, stream);
        fg_cuda_encoder_destroy(encoder);
    }
    fg_encoder *balanced = NULL;
    check_fulgur(fg_encoder_create_with_backend(&balanced, FG_BALANCED, FG_BACKEND_CUDA, -1));
    for (size_t i = 0; i < bytes; ++i) {
        rng = rng * 1664525u + 1013904223u;
        input[i] = (unsigned char)(rng >> 28);
    }
    check_fulgur(fg_compress(balanced, input, bytes, archive, capacity, archive_length));

    fg_backend backend = FG_BACKEND_CPU;
    size_t count = 1;
    archive[16] ^= 1;
    require(fg_cuda_decompress_host(decoder, archive, *archive_length, decoded, bytes,
                                    &count, &backend) == FG_BAD_DATA && !count && backend == FG_BACKEND_NONE,
            "Damaged archive was accepted");
    archive[16] ^= 1;
    check_fulgur(fg_cuda_decompress_host(decoder, archive, *archive_length, decoded, bytes,
                                         &count, &backend));
    require(backend == FG_BACKEND_CUDA && count == bytes && !memcmp(input, decoded, bytes),
            "CUDA decoder failed to recover");
    // Alternate raw and entropy-coded regions in a single batch. Exercise
    // unaligned pageable input, pinned output and recovery after bad data.
    const size_t single = (8u << 20) - 7;
    for (size_t i = 0; i < single; ++i) {
        rng = rng * 1664525u + 1013904223u;
        if ((i >> 14) & 1) input[i] = (unsigned char)(rng >> 24);
    }
    memcpy(decoded, input, single);
    check_fulgur(fg_compress(balanced, input, single, archive + 1, capacity - 1, archive_length));
    memset(input, 0xcc, single);
    archive[17] ^= 1;
    require(fg_cuda_decompress_host(decoder, archive + 1, *archive_length, input, single,
                                    &count, &backend) == FG_BAD_DATA && !count && backend == FG_BACKEND_NONE,
            "Single-batch checksum mismatch was ignored");
    archive[17] ^= 1;
    check_fulgur(fg_cuda_decompress_host(decoder, archive + 1, *archive_length, input, single,
                                         &count, &backend));
    require(backend == FG_BACKEND_CUDA && count == single && !memcmp(input, decoded, single),
            "Single-batch recovery failed");
    check_stream(decoder, balanced, input, bytes, decoded, archive, capacity);
    fg_encoder *high_enc = NULL;
    check_fulgur(fg_encoder_create_with_backend(&high_enc, FG_HIGH, FG_BACKEND_CUDA, -1));
    check_stream(decoder, high_enc, input, bytes, decoded, archive, capacity);
    fg_encoder_destroy(high_enc);
    fg_encoder_destroy(balanced);
    fg_cuda_decoder_destroy(decoder);
    check_cuda(cudaStreamDestroy(stream));
    check_cuda(cudaFreeHost(pinned_length));
    check_cuda(cudaFreeHost(pinned_input));
    check_cuda(cudaFree(device_length));
    check_cuda(cudaFree(device_output));
    check_cuda(cudaFree(device_archive));
    check_cuda(cudaFree(device_input));
    free(archive);
    free(decoded);
    return 0;
}
