#include "fulgur.h"

#include <stdint.h>
#include <string.h>

static fg_status unused_read(void *user, void *dst, size_t capacity, size_t *count) {
    (void)user;
    (void)dst;
    (void)capacity;
    *count = 0;
    return FG_OK;
}

static fg_status unused_write(void *user, const void *src, size_t size) {
    (void)user;
    (void)src;
    (void)size;
    return FG_OK;
}

static fg_status overread(void *user, void *dst, size_t capacity, size_t *count) {
    (void)user;
    (void)dst;
    *count = capacity == SIZE_MAX ? SIZE_MAX : capacity + 1;
    return FG_OK;
}

struct stream_io {
    const unsigned char *input;
    size_t size, read;
    unsigned char output[256];
    size_t written, writes;
    int reject_payload;
};

static fg_status read_fragment(void *user, void *dst, size_t capacity, size_t *count) {
    struct stream_io *io = user;
    size_t length = io->size - io->read;
    if (length > 3) length = 3;
    if (length > capacity) length = capacity;
    if (length) memcpy(dst, io->input + io->read, length);
    io->read += length;
    *count = length;
    return FG_OK;
}

static fg_status collect(void *user, const void *src, size_t size) {
    struct stream_io *io = user;
    if (++io->writes == 2 && io->reject_payload) return FG_NO_SPACE;
    if (size > sizeof(io->output) - io->written) return FG_NO_SPACE;
    if (size) memcpy(io->output + io->written, src, size);
    io->written += size;
    return FG_OK;
}

static int retry_stream(fg_encoder *encoder, const void *input, size_t size) {
    struct stream_io rejected = {0}, compressed = {0}, restored = {0};
    rejected.input = compressed.input = input;
    rejected.size = compressed.size = size;
    rejected.reject_payload = 1;
    if (fg_compress_stream_pipelined(encoder, read_fragment, collect, &rejected) != FG_NO_SPACE ||
        rejected.writes != 2 || rejected.read != size) return 0;
    if (fg_compress_stream_pipelined(encoder, read_fragment, collect, &compressed) != FG_OK) return 0;

    restored.input = compressed.output;
    restored.size = compressed.written;
    return fg_decompress_stream(read_fragment, collect, &restored) == FG_OK &&
           restored.written == size && memcmp(input, restored.output, size) == 0;
}

static int checked_stream(fg_encoder *encoder, const void *input, size_t size) {
    struct stream_io compressed = {0}, restored = {0};
    compressed.input = input;
    compressed.size = size;
    if (fg_compress_stream_checked(encoder, read_fragment, collect, &compressed, 1) != FG_OK ||
        compressed.written <= 24 || memcmp(compressed.output, "FGIC", 4) != 0) return 0;

    restored.input = compressed.output;
    restored.size = compressed.written;
    if (fg_decompress_stream(read_fragment, collect, &restored) != FG_OK ||
        restored.written != size || memcmp(restored.output, input, size) != 0) return 0;
    if (fg_decompress(compressed.output, compressed.written, restored.output,
                      sizeof(restored.output), &restored.written) != FG_OK ||
        restored.written != size || memcmp(restored.output, input, size) != 0) return 0;

    restored.read = restored.written = 0;
    restored.size = compressed.written - 1;
    if (fg_decompress_stream(read_fragment, collect, &restored) != FG_BAD_DATA) return 0;
    restored.read = restored.written = 0;
    restored.size = compressed.written;
    compressed.output[compressed.written - 1] ^= 1;
    if (fg_decompress_stream(read_fragment, collect, &restored) != FG_BAD_DATA) return 0;
    memset(restored.output, 0x5a, sizeof(restored.output));
    return fg_decompress(compressed.output, compressed.written, restored.output,
                         sizeof(restored.output), &restored.written) == FG_BAD_DATA &&
           restored.written == 0 && restored.output[0] == 0x5a;
}

int main(void) {
    static const char input[] = "C API compatibility regression";
    unsigned char compressed[256];
    unsigned char restored[sizeof(input)];
    size_t compressed_size = 0;
    size_t restored_size = 0;
    fg_encoder *encoder = NULL;

    if (fg_compress_bound(SIZE_MAX) != 0 || fg_compress_bound(SIZE_MAX - 1) != 0) {
        return 5;
    }

    if (fg_encoder_create_with_backend(&encoder, FG_BALANCED, FG_BACKEND_CPU, -1) != FG_OK ||
        encoder == NULL) {
        return 1;
    }
    if (fg_compress_stream(NULL, unused_read, unused_write, NULL) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(encoder, NULL, unused_write, NULL) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(encoder, unused_read, NULL, NULL) != FG_INVALID_ARGUMENT ||
        fg_compress_stream_pipelined(NULL, unused_read, unused_write, NULL) != FG_INVALID_ARGUMENT ||
        fg_compress_stream_pipelined(encoder, NULL, unused_write, NULL) != FG_INVALID_ARGUMENT ||
        fg_compress_stream_pipelined(encoder, unused_read, NULL, NULL) != FG_INVALID_ARGUMENT ||
        fg_decompress_stream(NULL, unused_write, NULL) != FG_INVALID_ARGUMENT ||
        fg_decompress_stream(unused_read, NULL, NULL) != FG_INVALID_ARGUMENT) {
        fg_encoder_destroy(encoder);
        return 6;
    }
    if (fg_compress_stream(encoder, overread, unused_write, NULL) != FG_IO_ERROR ||
        fg_decompress_stream(overread, unused_write, NULL) != FG_IO_ERROR) {
        fg_encoder_destroy(encoder);
        return 8;
    }
    compressed_size = SIZE_MAX;
    if (fg_compress(encoder, input, sizeof(input), NULL, 1, &compressed_size) != FG_INVALID_ARGUMENT ||
        compressed_size != 0) {
        fg_encoder_destroy(encoder);
        return 7;
    }
    if (fg_compress(encoder, input, sizeof(input), compressed, sizeof(compressed), &compressed_size) !=
        FG_OK) {
        fg_encoder_destroy(encoder);
        return 2;
    }
    if (!retry_stream(encoder, input, sizeof(input))) {
        fg_encoder_destroy(encoder);
        return 9;
    }
    if (!checked_stream(encoder, input, sizeof(input))) {
        fg_encoder_destroy(encoder);
        return 12;
    }
    fg_encoder_destroy(encoder);

    restored_size = SIZE_MAX;
    restored[sizeof(restored) - 1] = 0x7f;
    if (fg_decompress(compressed, compressed_size, restored, sizeof(restored) - 1, &restored_size) !=
        FG_NO_SPACE || restored_size != 0 || restored[sizeof(restored) - 1] != 0x7f) return 10;
    restored_size = SIZE_MAX;
    if (compressed_size >= sizeof(compressed)) return 11;
    compressed[compressed_size] = 1;
    if (fg_decompress(compressed, compressed_size + 1, restored, sizeof(restored), &restored_size) !=
        FG_BAD_DATA || restored_size != 0) return 11;
    if (fg_decompress(compressed, compressed_size, restored, sizeof(restored), &restored_size) != FG_OK) {
        return 3;
    }
    return restored_size == sizeof(input) && memcmp(input, restored, sizeof(input)) == 0 ? 0 : 4;
}
