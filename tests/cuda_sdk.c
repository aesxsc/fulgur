#include <cuda_runtime_api.h>
#include "fulgur_cuda.h"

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
    void *device_input = NULL, *device_archive = NULL, *device_length = NULL;
    void *pinned_input = NULL, *pinned_length = NULL;
    check_cuda(cudaMalloc(&device_input, bytes));
    check_cuda(cudaMalloc(&device_archive, capacity));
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
        require(backend != FG_BACKEND_NONE && written == bytes && !memcmp(input, decoded, bytes),
                "Host restoration differs from input");
        fg_cuda_encoder_destroy(encoder);
    }
    fg_encoder *balanced = NULL;
    check_fulgur(fg_encoder_create_with_backend(&balanced, FG_BALANCED, FG_BACKEND_CUDA, -1));
    for (size_t i = 0; i < bytes; ++i) {
        rng = rng * 1664525u + 1013904223u;
        input[i] = (unsigned char)(rng >> 28);
    }
    check_fulgur(fg_compress(balanced, input, bytes, archive, capacity, archive_length));
    fg_encoder_destroy(balanced);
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
    fg_cuda_decoder_destroy(decoder);
    check_cuda(cudaStreamDestroy(stream));
    check_cuda(cudaFreeHost(pinned_length));
    check_cuda(cudaFreeHost(pinned_input));
    check_cuda(cudaFree(device_length));
    check_cuda(cudaFree(device_archive));
    check_cuda(cudaFree(device_input));
    free(archive);
    free(decoded);
    return 0;
}
