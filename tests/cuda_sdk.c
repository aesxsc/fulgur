#include "fulgur_cuda.h"
#include <cudaTypedefs.h>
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

static PFN_cuCtxGetCurrent_v4000 get_context;
static PFN_cuCtxSetCurrent_v4000 set_context;

static void *driver_entry(const char *name) {
    void *entry = NULL;
    enum cudaDriverEntryPointQueryResult query;
#if CUDART_VERSION >= 12050
    check_cuda(cudaGetDriverEntryPointByVersion(name, &entry, 4000, cudaEnableDefault, &query));
#else
    check_cuda(cudaGetDriverEntryPoint(name, &entry, cudaEnableDefault, &query));
#endif
    require(query == cudaDriverEntryPointSuccess && entry, "CUDA context entry point unavailable");
    return entry;
}

static void check_current_context(CUcontext expected) {
    CUcontext current;
    require(get_context(&current) == CUDA_SUCCESS && current == expected,
            "Fulgur changed the caller's CUDA context");
}

struct context_transfer {
    struct transfer data;
    CUcontext expected, next;
    int switch_on_read, fail_on_write;
};

static fg_status context_read(void *user, void *dst, size_t cap, size_t *n) {
    struct context_transfer *t = user;
    check_current_context(t->expected);
    if (t->switch_on_read) {
        require(set_context(t->next) == CUDA_SUCCESS, "Unable to change context from callback");
        t->expected = t->next;
        t->switch_on_read = 0;
    }
    return read_chunk(&t->data, dst, cap, n);
}

static fg_status context_write(void *user, const void *src, size_t n) {
    struct context_transfer *t = user;
    check_current_context(t->expected);
    if (t->fail_on_write && t->data.written >= 8) return FG_IO_ERROR;
    return write_chunk(&t->data, src, n);
}

static void check_host_encoder_context(int devices, const unsigned char *input, size_t bytes,
                                       unsigned char *archive, size_t capacity, unsigned char *decoded,
                                       void *device_archive, size_t *device_length) {
    get_context = (PFN_cuCtxGetCurrent_v4000)driver_entry("cuCtxGetCurrent");
    set_context = (PFN_cuCtxSetCurrent_v4000)driver_entry("cuCtxSetCurrent");
    CUcontext primary = NULL, alternate = NULL;
    require(get_context(&primary) == CUDA_SUCCESS && primary, "CUDA primary context unavailable");
    fg_encoder *automatic = NULL;
    require(set_context(NULL) == CUDA_SUCCESS, "Unable to clear the caller context");
    check_fulgur(fg_encoder_create_with_backend(&automatic, FG_FAST, FG_BACKEND_AUTO, -1));
    check_current_context(NULL);
    require(fg_encoder_backend(automatic) == FG_BACKEND_CUDA, "Expected automatic CUDA encoding");
    fg_encoder_destroy(automatic);
    check_current_context(NULL);

    if (devices > 1) {
        check_cuda(cudaSetDevice(1));
        require(get_context(&alternate) == CUDA_SUCCESS && alternate && alternate != primary,
                "CUDA secondary device context unavailable");
    }
#if CUDART_VERSION >= 12050
    else {
        PFN_cuCtxCreate_v3020 create_context = (PFN_cuCtxCreate_v3020)driver_entry("cuCtxCreate");
        require(create_context(&alternate, 0, 0) == CUDA_SUCCESS && alternate && alternate != primary,
                "Unable to create a secondary CUDA context");
    }
#endif
    require(set_context(alternate) == CUDA_SUCCESS, "Unable to set the caller context");

    fg_encoder *encoder = NULL;
    require(fg_encoder_create(&encoder, FG_FAST, devices) == FG_GPU_ERROR && !encoder,
            "The host encoder accepted a nonexistent CUDA device");
    check_current_context(alternate);
    check_fulgur(fg_encoder_create(&encoder, FG_FAST, 0));
    check_current_context(alternate);
    require(fg_encoder_backend(encoder) == FG_BACKEND_CUDA, "Expected host CUDA encoding");
    // Fill all 512 tiles, spill into another launch, then use two normal queues.
    enum { files = 19, small = 512u << 10 };
    const void *src[files];
    void *dst[files];
    size_t lengths[files], caps[files], packed_sizes[files], offset = 0;
    for (unsigned i = 0; i < files; ++i) {
        src[i] = input + i * small;
        lengths[i] = i < 16 ? small : i == 16 ? 17 : small + 1;
        caps[i] = fg_compress_checked_bound(lengths[i]);
        require(offset + caps[i] <= capacity, "Fast batch test buffer too small");
        dst[i] = archive + offset;
        offset += caps[i];
    }
    check_fulgur(fg_compress_batch(encoder, src, lengths, dst, caps, packed_sizes, NULL, files, 1));
    check_current_context(alternate);
    for (unsigned i = 0; i < files; ++i) {
        size_t n = 0;
        check_fulgur(fg_compress_checked(encoder, src[i], lengths[i], decoded, caps[i], &n));
        require(n == packed_sizes[i] && !memcmp(decoded, dst[i], n),
                "Fast batch differs from single-item CUDA framing");
    }
    check_current_context(alternate);
    const size_t sizes[] = {32u << 10, bytes};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        const size_t size = sizes[i];
        size_t packed = 0, written = 0;
        check_fulgur(fg_compress(encoder, input, size, archive, capacity, &packed));
        check_current_context(alternate);
        check_fulgur(fg_decompress(archive, packed, decoded, size, &written));
        require(written == size && !memcmp(input, decoded, size), "Host encode round trip failed");

        require(set_context(primary) == CUDA_SUCCESS, "Unable to set the primary context");
        struct context_transfer stream = {{input, archive, size, capacity, 0},
                                          primary, alternate, 1, 0};
        check_fulgur(fg_compress_stream_checked(encoder, context_read, context_write, &stream, 1));
        check_current_context(alternate);
        check_fulgur(fg_decompress(archive, stream.data.written, decoded, size, &written));
        require(written == size && !memcmp(input, decoded, size), "Checked stream round trip failed");

        struct context_transfer failure = {{input, archive, size, capacity, 0},
                                           alternate, NULL, 0, 1};
        require(fg_compress_stream(encoder, context_read, context_write, &failure) == FG_IO_ERROR,
                "Writer failure was not propagated");
        check_current_context(alternate);
    }
    fg_encoder_destroy(encoder);
    check_current_context(alternate);

    fg_cuda_encoder *resident = NULL;
    check_fulgur(fg_cuda_encoder_create(&resident, FG_FAST, 0, 2));
    check_current_context(alternate);
    if (alternate)
        require(fg_cuda_compress(resident, NULL, 0, device_archive, capacity, device_length, NULL)
                    == FG_INVALID_ARGUMENT,
                "The CUDA device SDK accepted a different current context");
    require(set_context(NULL) == CUDA_SUCCESS, "Unable to clear the caller context");
    require(fg_cuda_compress(resident, NULL, 0, device_archive, capacity, device_length, NULL) == FG_OK,
            "Synchronous device encode failed without a current context");
    check_current_context(NULL);
    require(set_context(alternate) == CUDA_SUCCESS, "Unable to set the caller context");
    check_fulgur(fg_cuda_encoder_trim(resident));
    check_current_context(alternate);
    fg_cuda_encoder_destroy(resident);
    check_current_context(alternate);
    require(set_context(primary) == CUDA_SUCCESS, "Unable to restore the test CUDA context");
    if (devices == 1 && alternate) {
        PFN_cuCtxDestroy_v4000 destroy_context = (PFN_cuCtxDestroy_v4000)driver_entry("cuCtxDestroy");
        require(destroy_context(alternate) == CUDA_SUCCESS, "Unable to destroy the secondary CUDA context");
    }
}

static void store_u32(unsigned char *dst, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) dst[i] = (unsigned char)(value >> (i * 8));
}

static void check_verbatim_stream(fg_cuda_decoder *decoder, const unsigned char *input,
                                  unsigned char *decoded, unsigned char *archive) {
    const uint32_t tile = 16u << 10;
    const size_t bytes = 12u << 20;
    memcpy(archive, "FULG\x07\0\0\0", 8);
    unsigned char *record = archive + 8;
    for (size_t offset = 0; offset < bytes; offset += tile) {
        uint32_t a = 1, b = 0;
        for (uint32_t i = 0; i < tile; ++i) {
            a = (a + input[offset + i]) % 65521u;
            b = (b + a) % 65521u;
        }
        store_u32(record, tile);
        store_u32(record + 4, tile);
        store_u32(record + 8, (b << 16) | a);
        memcpy(record + 12, input + offset, tile);
        record += 12 + tile;
    }
    memset(record, 0, 12);
    const size_t packed = (size_t)(record - archive) + 12;
    const unsigned versions[] = {7, 18};
    for (unsigned i = 0; i < sizeof(versions) / sizeof(versions[0]); ++i) {
        archive[4] = (unsigned char)versions[i];
        struct transfer decode = {archive, decoded, packed, bytes, 0};
        fg_backend backend = FG_BACKEND_NONE;
        check_fulgur(fg_cuda_decompress_stream(decoder, read_chunk, write_chunk, &decode, &backend));
        require(backend == FG_BACKEND_CPU && !decode.left && decode.written == bytes &&
                !memcmp(input, decoded, bytes), "Verbatim stream did not restore on the CPU");
    }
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

static void bcj_word(unsigned char *p, unsigned value) {
    for (unsigned i = 0; i < 4; ++i) p[i] = (unsigned char)(value >> (8 * i));
}

static void check_bcj_restarts(fg_cuda_decoder *decoder, unsigned char *archive,
                               unsigned char *decoded, void *d_archive, void *d_output) {
    enum { tile = 16384, linked = 1u << 30, shared = 1u << 21, install = 1u << 20 };
    /* Literal zeros make BCJ a no-op. Each negative case changes only restart validity. */
    static const struct {
        unsigned blocks, plain_last, prefix, split;
        fg_status expected;
    } cases[] = {
        {32, 0, 0, 0, FG_OK}, {33, 0, 0, 0, FG_BAD_DATA}, {33, 0, 0, 1, FG_OK},
        {32, 1, 0, 0, FG_BAD_DATA}, {32, 0, 1, 0, FG_BAD_DATA},
        {32, 0, 2, 0, FG_BAD_DATA}, {32, 0, 2, 1, FG_OK}
    };
    static const unsigned char zeros[33 * tile] = {0};
    fg_cuda_decode_result *result = NULL;
    check_cuda(cudaMalloc((void **)&result, sizeof(*result)));
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k) {
        const unsigned blocks = cases[k].blocks, prefix = cases[k].prefix;
        const size_t raw = (blocks + !!prefix) * tile;
        const unsigned checksum = (tile << 16) | 1u; /* Adler-32 of one zero tile */
        memset(archive, 0, raw + 4096);
        memcpy(archive, "FULG\021", 5);
        unsigned char *p = archive + 8;
        if (prefix) {
            bcj_word(p, tile);
            bcj_word(p + 4, prefix == 1 ? tile : (1u << 23) | 133u);
            bcj_word(p + 8, checksum);
            p += 12;
            if (prefix == 1) p += tile;
            else {
                /* Interleaved direct rANS, constant zero symbol and 32 terminal states. */
                p[0] = 0x20;
                for (unsigned lane = 0; lane < 32; ++lane) bcj_word(p + 5 + lane * 4, 65536);
                p += 133;
            }
        }
        for (unsigned i = 0; i < blocks; ++i) {
            const unsigned first = i % 32 == 0;
            const unsigned link = (i || prefix) && !(first && cases[k].split);
            bcj_word(p, tile);
            bcj_word(p + 4, shared | (link ? linked : 0) | (first ? install : 0) |
                            (tile + 24 + (first ? 7 : 0)));
            bcj_word(p + 8, checksum);
            p += 12;
            if (first) {
                /* New table group every 32 records, independent of restart boundaries. */
                p[0] = (unsigned char)(blocks - i > 32 ? 32 : blocks - i);
                p[1] = 1;
                p[5] = 0x80;
                p[6] = 32;
                p += 7;
            }
            bcj_word(p, tile);
            p[12] = 1;
            p[15] = !(cases[k].plain_last && i + 1 == blocks);
            p[19] = tile >> 8;
            p += 24 + tile;
        }
        const size_t size = (size_t)(p - archive) + 12;
        size_t written = 0;
        const fg_status expected = cases[k].expected;
        require(fg_decompress(archive, size, decoded, raw, &written) == expected, "CPU BCJ restart");
        if (expected == FG_OK)
            require(written == raw && !memcmp(decoded, zeros, raw), "CPU BCJ output");
        memset(decoded, 0x5a, raw);
        fg_backend backend = FG_BACKEND_NONE;
        require(fg_cuda_decompress_host(decoder, archive, size, decoded, raw, &written, &backend)
                    == expected, "CUDA host BCJ restart");
        if (expected == FG_OK)
            require(backend == FG_BACKEND_CUDA && written == raw && !memcmp(decoded, zeros, raw),
                    "CUDA host BCJ output or backend");
        check_cuda(cudaMemcpy(d_archive, archive, size, cudaMemcpyHostToDevice));
        require(fg_cuda_decompress(decoder, d_archive, size, d_output, raw, result, NULL)
                    == expected, "CUDA device BCJ restart");
        if (expected == FG_OK) {
            check_cuda(cudaMemcpy(decoded, d_output, raw, cudaMemcpyDeviceToHost));
            require(!memcmp(decoded, zeros, raw), "CUDA device BCJ output");
        }
    }
    check_cuda(cudaFree(result));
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
    // The decoder accepts unaligned input, while the encoder output is aligned.
    check_cuda(cudaMalloc(&device_archive, capacity + 1));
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
        input[i] = i < (8u << 20) && (!(i & (1u << 14)) || i >= (8u << 20) - (2u << 14))
            ? (unsigned char)(i % 127u) : (unsigned char)(rng >> 24);
    }
    check_host_encoder_context(devices, input, bytes, archive, capacity, decoded,
                               device_archive, device_length);
    cudaStream_t stream = NULL;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    fg_cuda_decoder *decoder = NULL;
    require(fg_cuda_decoder_create(NULL) == FG_INVALID_ARGUMENT, "Accepted null decoder handle");
    require(fg_cuda_decoder_trim(NULL) == FG_INVALID_ARGUMENT &&
            fg_cuda_encoder_trim(NULL) == FG_INVALID_ARGUMENT, "Accepted null trim handle");
    fg_cuda_decoder_destroy(NULL);
    check_fulgur(fg_cuda_decoder_create(&decoder));
    check_bcj_restarts(decoder, archive, decoded, device_archive, device_output);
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
        if (presets[i] == FG_FAST) {
            fg_encoder *fast = NULL;
            check_fulgur(fg_encoder_create_with_backend(&fast, FG_FAST, FG_BACKEND_CUDA, -1));
            unsigned char *host_archive = malloc(*archive_length + 1u);
            require(host_archive != NULL, "Unable to allocate Fast host archive");
            const size_t expected = *archive_length;
            host_archive[expected - 1] = 0xa5;
            require(fg_compress(fast, decoded, bytes, host_archive, expected - 1u, &written)
                    == FG_NO_SPACE && written == 0 && host_archive[expected - 1] == 0xa5,
                    "Fast host encode exceeded destination capacity");
            host_archive[expected] = 0xa5;
            check_fulgur(fg_compress(fast, decoded, bytes, host_archive, expected, &written));
            require(written == expected && host_archive[expected] == 0xa5 &&
                    memcmp(host_archive, archive, expected) == 0,
                    "Fast host archive differs from device archive");
            struct transfer encode = {decoded, host_archive, bytes, expected, 0};
            check_fulgur(fg_compress_stream_pipelined(fast, read_chunk, write_chunk, &encode));
            require(!encode.left && encode.written == expected &&
                    host_archive[expected] == 0xa5 && memcmp(host_archive, archive, expected) == 0,
                    "Fast stream archive differs from device archive");
            check_fulgur(fg_encoder_trim(fast));
            memset(host_archive, 0, expected);
            check_fulgur(fg_compress(fast, decoded, bytes, host_archive, expected, &written));
            require(written == expected && memcmp(host_archive, archive, expected) == 0,
                    "Fast host archive after fg_encoder_trim differs from device archive");
            free(host_archive);
            fg_encoder_destroy(fast);
        }
        unsigned char *unaligned_archive = (unsigned char *)device_archive + 1;
        check_cuda(cudaMemcpy(unaligned_archive, archive, *archive_length, cudaMemcpyHostToDevice));
        check_device_decompress(decoder, unaligned_archive, *archive_length, device_output, bytes,
                                input, decoded, stream);
        fg_backend backend = FG_BACKEND_NONE;
        memset(decoded, 0xa5, bytes);
        check_fulgur(fg_cuda_decompress_host(decoder, archive, *archive_length, decoded, bytes,
                                             &written, &backend));
        require(backend == FG_BACKEND_CUDA && written == bytes && !memcmp(input, decoded, bytes),
                "Host restoration differs from input");
        check_fulgur(fg_cuda_encoder_trim(encoder));
        check_fulgur(fg_cuda_decoder_trim(decoder));
        const size_t small = 65537;
        check_cuda(cudaMemset(device_archive, 0, fg_compress_bound(small)));
        check_fulgur(fg_cuda_compress(encoder, device_input, small, device_archive, capacity,
                                     device_length, stream));
        check_cuda(cudaMemcpyAsync(archive_length, device_length, sizeof(*archive_length),
                                   cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));
        require(*archive_length <= fg_compress_bound(small), "Post-trim archive exceeds bound");
        check_device_decompress(decoder, device_archive, *archive_length, device_output, small,
                                input, decoded, stream);
        fg_cuda_encoder_destroy(encoder);

        // Restore a CPU batch through the CUDA host API, including portable fallback.
        fg_encoder *cpu = NULL;
        check_fulgur(fg_encoder_create_with_backend(&cpu, presets[i], FG_BACKEND_CPU, -1));
        const void *sources[] = {input, input + small};
        size_t sizes[] = {small, small - 1};
        size_t caps[] = {fg_compress_bound(small), fg_compress_bound(small)};
        void *frames[] = {archive, archive + caps[0]};
        size_t lengths[2];
        check_fulgur(fg_compress_batch(cpu, sources, sizes, frames, caps, lengths, NULL, 2, 0));
        fg_encoder_destroy(cpu);
        check_fulgur(fg_cuda_decoder_trim(decoder));
        for (unsigned j = 0; j < 2; ++j) {
            memset(decoded, 0xcc, sizes[j]);
            check_fulgur(fg_cuda_decompress_host(decoder, frames[j], lengths[j], decoded,
                                                 sizes[j], &written, &backend));
            require(written == sizes[j] && !memcmp(decoded, sources[j], written),
                    "CPU batch restoration after trim failed");
        }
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
    /* Start with a streaming-only decoder, then reuse it for a full buffer. */
    fg_cuda_decoder_destroy(decoder);
    check_fulgur(fg_cuda_decoder_create(&decoder));
    check_verbatim_stream(decoder, input, decoded, archive);
    check_stream(decoder, balanced, input, bytes, decoded, archive, capacity);
    fg_encoder *high_enc = NULL;
    check_fulgur(fg_encoder_create_with_backend(&high_enc, FG_HIGH, FG_BACKEND_CUDA, -1));
    check_stream(decoder, high_enc, input, bytes, decoded, archive, capacity);
    check_fulgur(fg_compress(high_enc, input, bytes, archive, capacity, archive_length));
    memset(decoded, 0xa5, bytes);
    check_fulgur(fg_cuda_decompress_host(decoder, archive, *archive_length, decoded, bytes,
                                         &count, &backend));
    require(backend == FG_BACKEND_CUDA && count == bytes && !memcmp(input, decoded, bytes),
            "Buffer restoration after streaming failed");
    /* Seven compressible ranges force the host pipeline to wrap, then
       switch the same context to the wider device schedule and back. */
    const size_t large = (48u << 20) + 524289u;
    const size_t bound = fg_compress_checked_bound(large);
    unsigned char *source = malloc(large), *restored = malloc(large), *packed = malloc(bound);
    require(source && restored && packed, "Unable to allocate host pipeline test buffers");
    for (size_t i = 0; i < large; ++i)
        source[i] = (unsigned char)((i % 127u) ^ (i >> 20));
    /* Recycle both checked-stream upload slots before switching to buffers. */
    check_stream(decoder, high_enc, source, large, restored, packed, bound);
    size_t size = 0;
    check_fulgur(fg_compress_checked(high_enc, source, large, packed, bound, &size));
    check_fulgur(fg_decompress(packed, size, restored, large, &count));
    require(count == large && !memcmp(source, restored, large),
            "Portable restoration of a checked CUDA host buffer differs from input");
    for (unsigned pass = 0; pass < 2; ++pass) {
        memset(restored, 0xa5, large);
        check_fulgur(fg_cuda_decompress_host(decoder, packed, size, restored, large, &count, &backend));
        require(backend == FG_BACKEND_CUDA && count == large && !memcmp(source, restored, large),
                "Pipelined host restoration differs from input");
        if (!pass) {
            check_cuda(cudaMemcpy(device_archive, archive, *archive_length, cudaMemcpyHostToDevice));
            check_device_decompress(decoder, device_archive, *archive_length, device_output, bytes,
                                    input, decoded, stream);
        }
    }
    free(packed);
    free(restored);
    free(source);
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
