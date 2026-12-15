#include <fulgur_cuda.h>
#include <cuda_runtime_api.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

static void check(fg_status status) {
    if (status != FG_OK) {
        fprintf(stderr, "Fulgur: %s\n", fg_status_string(status));
        exit(EXIT_FAILURE);
    }
}

int main(void) {
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !devices)) {
        fprintf(stderr, "No CUDA device or compatible driver available\n");
        return 77;
    }
    check_cuda(status);
    struct cudaDeviceProp gpu;
    check_cuda(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major * 10 + gpu.minor < 75) {
        fprintf(stderr, "Device 0 requires compute capability 7.5 or newer\n");
        return 77;
    }

    const size_t bytes = (4u << 20) + 17;
    const size_t capacity = fg_compress_bound(bytes);
    unsigned char *input = malloc(bytes), *output = malloc(bytes);
    if (!input || !output) {
        fprintf(stderr, "Host allocation failed\n");
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < bytes; ++i)
        input[i] = (unsigned char)((i >> 3) ^ (i >> 13));

    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    void *source, *compressed, *restored, *length, *result;
    check_cuda(cudaMalloc(&source, bytes));
    check_cuda(cudaMalloc(&compressed, capacity));
    check_cuda(cudaMalloc(&restored, bytes));
    check_cuda(cudaMalloc(&length, sizeof(size_t)));
    check_cuda(cudaMalloc(&result, sizeof(fg_cuda_decode_result)));
    check_cuda(cudaMemcpyAsync(source, input, bytes, cudaMemcpyHostToDevice, stream));

    fg_cuda_decoder *decoder = NULL;
    check(fg_cuda_decoder_create(&decoder));
    const struct { fg_preset preset; const char *name; } presets[] = {
        {FG_FAST, "Fast"}, {FG_BALANCED, "Balanced"}, {FG_HIGH, "High"}
    };
    for (size_t i = 0; i < sizeof(presets) / sizeof(presets[0]); ++i) {
        fg_cuda_encoder *encoder = NULL;
        check(fg_cuda_encoder_create(&encoder, presets[i].preset, 0, 1));
        check(fg_cuda_compress(encoder, source, bytes, compressed, capacity, length, stream));

        /* Only the size crosses back to the host before decoding. */
        size_t encoded;
        check_cuda(cudaMemcpyAsync(&encoded, length, sizeof(encoded), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        if (!encoded || encoded > capacity) {
            fprintf(stderr, "Invalid compressed length\n");
            return EXIT_FAILURE;
        }

        /* Submission success is separate from the completed decoder status. */
        fg_cuda_decode_result decoded;
        check_cuda(cudaMemsetAsync(restored, 0xa5, bytes, stream));
        check(fg_cuda_decompress(decoder, compressed, encoded, restored, bytes, result, stream));
        check_cuda(cudaMemcpyAsync(&decoded, result, sizeof(decoded), cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        check((fg_status)decoded.status);
        check_cuda(cudaMemcpy(output, restored, bytes, cudaMemcpyDeviceToHost));
        if (decoded.written != bytes || memcmp(input, output, bytes)) {
            fprintf(stderr, "Device round trip failed\n");
            return EXIT_FAILURE;
        }
        printf("%s verified %zu bytes (%zu compressed)\n", presets[i].name, bytes, encoded);
        fg_cuda_encoder_destroy(encoder);
    }
    fg_cuda_decoder_destroy(decoder);
    check_cuda(cudaStreamDestroy(stream));
    check_cuda(cudaFree(result));
    check_cuda(cudaFree(length));
    check_cuda(cudaFree(restored));
    check_cuda(cudaFree(compressed));
    check_cuda(cudaFree(source));
    free(output);
    free(input);
    return EXIT_SUCCESS;
}
