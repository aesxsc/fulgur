#include "fulgur.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _MSC_VER
__declspec(thread) static int calling_thread;
#else
static _Thread_local int calling_thread;
#endif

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
    if (fg_compress_stream(encoder, read_fragment, collect, &rejected, FG_STREAM_PIPELINED) != FG_NO_SPACE ||
        rejected.writes != 2 || rejected.read != size) return 0;
    if (fg_compress_stream(encoder, read_fragment, collect, &compressed, FG_STREAM_PIPELINED) != FG_OK) return 0;

    restored.input = compressed.output;
    restored.size = compressed.written;
    return fg_decompress_stream(read_fragment, collect, &restored, 0) == FG_OK &&
           restored.written == size && memcmp(input, restored.output, size) == 0;
}

static int checked_stream(fg_encoder *encoder, const void *input, size_t size) {
    struct stream_io compressed = {0}, restored = {0};
    compressed.input = input;
    compressed.size = size;
    if (fg_compress_stream(encoder, read_fragment, collect, &compressed,
                           FG_STREAM_CHECKED | FG_STREAM_PIPELINED) != FG_OK ||
        compressed.written <= 24 || memcmp(compressed.output, "FGIC", 4) != 0) return 0;

    restored.input = compressed.output;
    restored.size = compressed.written;
    if (fg_decompress_stream(read_fragment, collect, &restored, 0) != FG_OK ||
        restored.written != size || memcmp(restored.output, input, size) != 0) return 0;
    if (fg_decompress(compressed.output, compressed.written, restored.output,
                      sizeof(restored.output), &restored.written) != FG_OK ||
        restored.written != size || memcmp(restored.output, input, size) != 0) return 0;

    restored.read = restored.written = 0;
    restored.size = compressed.written - 1;
    if (fg_decompress_stream(read_fragment, collect, &restored, 0) != FG_BAD_DATA) return 0;
    restored.read = restored.written = 0;
    restored.size = compressed.written;
    compressed.output[compressed.written - 1] ^= 1;
    if (fg_decompress_stream(read_fragment, collect, &restored, 0) != FG_BAD_DATA) return 0;
    memset(restored.output, 0x5a, sizeof(restored.output));
    return fg_decompress(compressed.output, compressed.written, restored.output,
                         sizeof(restored.output), &restored.written) == FG_BAD_DATA &&
           restored.written == 0 && restored.output[0] == 0x5a;
}

static int checked_buffer(fg_encoder *encoder, const void *input, size_t size) {
    unsigned char archive[256];
    struct stream_io restored = {0};
    fg_frame_info info = {0};
    info.struct_size = sizeof(info);
    const size_t capacity = fg_compress_checked_bound(size);
    size_t packed = SIZE_MAX;
    if (capacity < size || capacity >= sizeof(archive)) return 0;
    if (fg_compress_checked(encoder, input, size, NULL, 1, &packed) != FG_INVALID_ARGUMENT ||
        packed != 0 ||
        fg_compress_checked(encoder, NULL, size, archive, capacity, &packed) != FG_INVALID_ARGUMENT ||
        fg_compress_checked(NULL, input, size, archive, capacity, &packed) != FG_INVALID_ARGUMENT ||
        fg_compress_checked(encoder, input, size, archive, capacity, NULL) != FG_INVALID_ARGUMENT ||
        fg_compress_checked(encoder, input, size, NULL, 0, &packed) != FG_NO_SPACE || packed != 0)
        return 0;
    if (fg_compress_checked(encoder, input, size, archive + 1, capacity, &packed) != FG_OK ||
        fg_inspect(archive + 1, packed, &info) != FG_OK ||
        !(info.flags & FG_FRAME_CHECKED) || info.decoded_size != size) return 0;
    restored.input = archive + 1;
    restored.size = packed;
    if (fg_decompress_stream(read_fragment, collect, &restored, 0) != FG_OK ||
        restored.written != size || memcmp(input, restored.output, size) != 0) return 0;

    const size_t empty_capacity = fg_compress_checked_bound(0);
    if (!empty_capacity || empty_capacity > sizeof(archive) ||
        fg_compress_checked(encoder, NULL, 0, archive, empty_capacity, &packed) != FG_OK ||
        fg_decompress(archive, packed, NULL, 0, &restored.written) != FG_OK ||
        restored.written != 0 || !packed) return 0;
    const size_t empty_size = packed;
    return fg_compress_checked(encoder, NULL, 0, archive, empty_size - 1, &packed) == FG_NO_SPACE &&
           packed == 0 &&
           fg_compress_checked(encoder, NULL, 0, archive, empty_size, &packed) == FG_OK &&
           packed == empty_size;
}

struct large_stream {
    const unsigned char *input;
    size_t input_size, read;
    unsigned char *output;
    size_t capacity, written, writes;
    size_t reject_write;
};

static fg_status read_large(void *user, void *dst, size_t capacity, size_t *count) {
    struct large_stream *io = user;
    if (!calling_thread) return FG_INVALID_ARGUMENT;
    *count = io->input_size - io->read;
    if (*count > capacity) *count = capacity;
    if (*count) memcpy(dst, io->input + io->read, *count);
    io->read += *count;
    return FG_OK;
}

static fg_status write_large(void *user, const void *src, size_t size) {
    struct large_stream *io = user;
    if (!calling_thread) return FG_INVALID_ARGUMENT;
    if (++io->writes == io->reject_write || size > io->capacity - io->written) return FG_NO_SPACE;
    if (size) memcpy(io->output + io->written, src, size);
    io->written += size;
    return FG_OK;
}

struct fragmented_stream {
    struct large_stream io;
    size_t limit;
    int large_request;
};

static fg_status split_read(void *user, void *dst, size_t capacity, size_t *count) {
    struct fragmented_stream *stream = user;
    if (capacity > 4096) {
        stream->large_request = 1;
        if (!stream->limit) return overread(user, dst, capacity, count);
    }
    if (stream->limit && capacity > stream->limit) capacity = stream->limit;
    return read_large(&stream->io, dst, capacity, count);
}

static int fragmented_checked_stream(fg_encoder *encoder) {
    unsigned char input[8193], archive[9216], output[sizeof input];
    uint32_t rng = 73;
    for (size_t i = 0; i < sizeof input; ++i) {
        rng = rng * 1664525u + 1013904223u;
        input[i] = (unsigned char)(rng >> 24);
    }
    struct large_stream encode = {input, sizeof input, 0, archive, sizeof archive, 0, 0, 0};
    if (fg_compress_stream(encoder, read_large, write_large, &encode,
                           FG_STREAM_CHECKED | FG_STREAM_PIPELINED) != FG_OK)
        return 0;
    const size_t limits[] = {0, 1, 15, 16, 17, 239, 240, 241, 255, 256, 257, 4093, 4096, 4111, 4112, 4113, 8192};
    for (size_t i = 0; i < sizeof limits / sizeof limits[0]; ++i) {
        struct fragmented_stream stream = {
            {archive, encode.written, 0, output, sizeof output, 0, 0, 0}, limits[i], 0
        };
        memset(output, 0, sizeof output);
        fg_status status = fg_decompress_stream(split_read, write_large, &stream, FG_STREAM_PIPELINED);
        if (!stream.large_request || status != (limits[i] ? FG_OK : FG_IO_ERROR)) return 0;
        if (limits[i] && (stream.io.written != sizeof input || memcmp(output, input, sizeof input)))
            return 0;
    }
    for (size_t cut = 1; cut <= 17; ++cut) {
        struct fragmented_stream stream = {
            {archive, encode.written - cut, 0, output, sizeof output, 0, 0, 0}, 257, 0
        };
        if (fg_decompress_stream(split_read, write_large, &stream, 0) != FG_BAD_DATA) return 0;
    }
    return 1;
}

static int retry_large_checked_stream(fg_backend backend) {
    const size_t batch = 8u << 20;
    const size_t size = 4 * batch + 333;
    const size_t capacity = fg_compress_checked_bound(size);
    fg_encoder *encoder = NULL;
    const fg_status created = fg_encoder_create(&encoder, FG_HIGH, backend, -1);
    if (created != FG_OK) {
        fprintf(stderr, "Cannot create a High encoder: %s\n", fg_status_string(created));
        return 13;
    }

    unsigned char *input = malloc(size), *archive = malloc(capacity), *restored = malloc(size);
    int result = 13;
    if (!input || !archive || !restored) goto cleanup;
    for (size_t offset = 0; offset < size; offset += 4096) {
        const size_t length = size - offset < 4096 ? size - offset : 4096;
        memset(input + offset, (int)((offset / 4096) % 251), length);
    }

    // Accept the checked header, inner header, and one encoded batch.
    struct large_stream io = {input, size, 0, archive, capacity, 0, 0, 4};
    calling_thread = 1;
    if (fg_compress_stream(encoder, read_large, write_large, &io,
                           FG_STREAM_CHECKED | FG_STREAM_PIPELINED) != FG_NO_SPACE ||
        io.writes != 4 || io.written <= 16 || io.read < 2 * batch) goto cleanup;

    // Discard the partial stream and retry immediately with the same context.
    io.read = io.written = io.writes = io.reject_write = 0;
    if (fg_compress_stream(encoder, read_large, write_large, &io,
                           FG_STREAM_CHECKED | FG_STREAM_PIPELINED) != FG_OK ||
        io.read != size) goto cleanup;
    struct large_stream decode = {archive, io.written, 0, restored, size, 0, 0, 2};
    if (fg_decompress_stream(read_large, write_large, &decode, 0) != FG_NO_SPACE ||
        decode.writes != 2 || decode.written == 0) goto cleanup;
    decode.read = decode.written = decode.writes = decode.reject_write = 0;
    if (fg_decompress_stream(read_large, write_large, &decode, 0) != FG_OK ||
        decode.written != size || memcmp(restored, input, size) != 0) goto cleanup;
    // Reuse the same checked archive. Both callbacks must stay on the caller.
    decode.read = decode.written = decode.writes = 0;
    decode.reject_write = 2;
    if (fg_decompress_stream(read_large, write_large, &decode, FG_STREAM_PIPELINED) != FG_NO_SPACE ||
        decode.writes != 2 || !decode.written) goto cleanup;
    decode.read = decode.written = decode.writes = decode.reject_write = 0;
    memset(restored, 0, size);
    if (fg_decompress_stream(read_large, write_large, &decode, FG_STREAM_PIPELINED) != FG_OK ||
        decode.written != size || memcmp(restored, input, size) != 0) goto cleanup;
    archive[io.written - 1] ^= 1;
    decode.read = decode.written = decode.writes = 0;
    if (fg_decompress_stream(read_large, write_large, &decode, FG_STREAM_PIPELINED) != FG_BAD_DATA)
        goto cleanup;
    result = 0;

cleanup:
    calling_thread = 0;
    fg_encoder_destroy(encoder);
    free(restored);
    free(archive);
    free(input);
    if (result) fputs("Checked stream callback recovery failed\n", stderr);
    return result;
}

static int inspect_formats(const unsigned char *fulg, size_t fulg_size, size_t raw_size,
                           fg_encoder *encoder, const void *input) {
    fg_frame_info info;
    memset(&info, 0xaa, sizeof(info));
    if (fg_inspect(fulg, fulg_size, NULL) != FG_INVALID_ARGUMENT) return 0;
    if (fg_inspect(NULL, 1, &info) != FG_INVALID_ARGUMENT) return 0;
    info.struct_size = 0;
    if (fg_inspect(fulg, fulg_size, &info) != FG_INVALID_ARGUMENT) return 0;
    info.struct_size = sizeof(info) - 1;
    if (fg_inspect(fulg, fulg_size, &info) != FG_INVALID_ARGUMENT) return 0;

    /* Valid plain FULG */
    info.struct_size = sizeof(info);
    if (fg_inspect(fulg, fulg_size, &info) != FG_OK) return 0;
    if (info.format != FG_FORMAT_FULG || info.version == 0 ||
        (info.flags & FG_FRAME_CHECKED) != 0 ||
        (info.flags & FG_FRAME_SIZE_KNOWN) == 0 ||
        info.decoded_size != raw_size || info.record_count == 0) return 0;

    /* Truncated FULG and trailing garbage */
    info.struct_size = sizeof(info);
    if (fg_inspect(fulg, fulg_size - 1, &info) != FG_BAD_DATA ||
        info.struct_size != sizeof(info) || info.format != FG_FORMAT_UNKNOWN ||
        info.decoded_size != 0) return 0;

    unsigned char buf[300];
    if (fulg_size + 16 > sizeof(buf)) return 0;
    memcpy(buf, fulg, fulg_size);
    buf[fulg_size] = 0x42;
    info.struct_size = sizeof(info);
    if (fg_inspect(buf, fulg_size + 1, &info) != FG_BAD_DATA) return 0;

    /* FGIC checked FULG */
    struct stream_io checked = {0};
    checked.input = input;
    checked.size = raw_size;
    if (fg_compress_stream(encoder, read_fragment, collect, &checked, FG_STREAM_CHECKED) != FG_OK) return 0;
    info.struct_size = sizeof(info);
    if (fg_inspect(checked.output, checked.written, &info) != FG_OK) return 0;
    if (info.format != FG_FORMAT_FULG ||
        (info.flags & (FG_FRAME_CHECKED | FG_FRAME_SIZE_KNOWN)) !=
            (FG_FRAME_CHECKED | FG_FRAME_SIZE_KNOWN) ||
        info.decoded_size != raw_size || info.record_count == 0) return 0;

    /* Corrupted FGIC digest must fail */
    checked.output[checked.written - 1] ^= 1;
    info.struct_size = sizeof(info);
    if (fg_inspect(checked.output, checked.written, &info) != FG_BAD_DATA) return 0;
    checked.output[checked.written - 1] ^= 1;

    /* FGAR directory archive wrapper (plain + checked) */
    memcpy(buf, "FGAR\x01\0\0\0", 8);
    if (fg_inspect(buf, 8, &info) != FG_BAD_DATA || info.format != FG_FORMAT_UNKNOWN) return 0;
    memcpy(buf + 8, buf, 8);
    memcpy(buf + 16, fulg, fulg_size);
    if (fg_inspect(buf, 16 + fulg_size, &info) != FG_BAD_DATA) return 0;
    memcpy(buf + 8, fulg, fulg_size);
    info.struct_size = sizeof(info);
    if (fg_inspect(buf, 8 + fulg_size, &info) != FG_OK) return 0;
    if (info.format != FG_FORMAT_FGAR || info.version != 1 ||
        (info.flags & FG_FRAME_CHECKED) != 0 ||
        (info.flags & FG_FRAME_SIZE_KNOWN) == 0 ||
        info.decoded_size != raw_size) return 0;

    memcpy(buf + 8, checked.output, checked.written);
    info.struct_size = sizeof(info);
    if (fg_inspect(buf, 8 + checked.written, &info) != FG_OK) return 0;
    if (info.format != FG_FORMAT_FGAR || info.version != 1 ||
        (info.flags & (FG_FRAME_CHECKED | FG_FRAME_SIZE_KNOWN)) !=
            (FG_FRAME_CHECKED | FG_FRAME_SIZE_KNOWN) ||
        info.decoded_size != raw_size) return 0;

    /* Fragmented reads across headers, records and the digest. */
    fg_frame_info inner = {0};
    inner.struct_size = sizeof(inner);
    struct stream_io stream = {0};
    stream.input = buf;
    stream.size = 8 + checked.written;
    if (fg_inspect_stream(read_fragment, &stream, &info, &inner) != FG_OK ||
        stream.read != stream.size || info.format != FG_FORMAT_FGAR ||
        inner.format != FG_FORMAT_FULG || inner.version != fulg[4] ||
        inner.flags != info.flags || inner.decoded_size != raw_size) return 0;
    stream.read = 0;
    buf[stream.size - 1] ^= 1;
    if (fg_inspect_stream(read_fragment, &stream, &info, &inner) != FG_BAD_DATA ||
        info.format || inner.format || inner.struct_size != sizeof(inner)) return 0;
    if (fg_inspect_stream(overread, NULL, &info, NULL) != FG_IO_ERROR ||
        fg_inspect_stream(NULL, NULL, &info, NULL) != FG_INVALID_ARGUMENT ||
        fg_inspect_stream(unused_read, NULL, &info, &info) != FG_INVALID_ARGUMENT) return 0;

    /* FBW v56 format & retired pre-release FBW rejection */
    static const unsigned char fbw[10] = {'F', 'B', 'W', 56, 21, 30, 0, 0, 0, 0};
    info.struct_size = sizeof(info);
    if (fg_inspect(fbw, sizeof(fbw), &info) != FG_OK) return 0;
    if (info.format != FG_FORMAT_FBW || info.version != 56 ||
        (info.flags & FG_FRAME_SIZE_KNOWN) != 0 || info.decoded_size != 0) return 0;

    if (fg_inspect(fbw, 6, &info) != FG_BAD_DATA ||
        fg_inspect(fbw, 9, &info) != FG_BAD_DATA) return 0;
    memcpy(buf, fbw, sizeof(fbw));
    for (unsigned retired = 51; retired <= 55; ++retired) {
        buf[3] = (unsigned char)retired;
        if (fg_inspect(buf, sizeof(fbw), &info) != FG_UNSUPPORTED) return 0;
    }
    buf[3] = 56;
    buf[10] = 0;
    if (fg_inspect(buf, 11, &info) != FG_BAD_DATA) return 0;
    buf[4] = 20;
    if (fg_inspect(buf, 10, &info) != FG_UNSUPPORTED) return 0;
    buf[4] = 21;
    buf[5] = 29;
    if (fg_inspect(buf, 10, &info) != FG_UNSUPPORTED) return 0;
    buf[5] = 30;
    /* Tiny transformed v56 block (raw=1, integrity=0, filter=0, size=1, primary=1) must fail. */
    memset(buf + 6, 0, 29);
    buf[6] = 1;  /* raw = 1 */
    buf[18] = 1; /* size = 1 */
    buf[22] = 1; /* primary = 1 (forbidden for raw < 16) */
    if (fg_inspect(buf, 35, &info) != FG_BAD_DATA) return 0;
    return 1;
}

static int check_batches(fg_backend backend, fg_preset preset) {
    enum { count = 64 };
    static const size_t lengths[] = {0, 1, 17, 16384, 65536, 262144};
    fg_encoder *encoder = NULL;
    void *raw[count] = {0}, *frames[count] = {0}, *out[count] = {0};
    const void *sources[count], *archives[count];
    size_t sizes[count], capacities[count], packed[count], written[count];
    fg_status statuses[count];
    int result = 1;
    if (fg_compress_batch(NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0) != FG_OK ||
        fg_decompress_batch(NULL, NULL, NULL, NULL, NULL, NULL, 0) != FG_OK ||
        fg_encoder_create(&encoder, preset, backend, -1) != FG_OK) goto done;
    for (size_t i = 0; i < count; ++i) {
        sizes[i] = lengths[i % (sizeof(lengths) / sizeof(lengths[0]))];
        capacities[i] = fg_compress_checked_bound(sizes[i]);
        raw[i] = malloc(sizes[i] + 1);
        out[i] = malloc(sizes[i] + 1);
        frames[i] = malloc(capacities[i]);
        if (!raw[i] || !out[i] || !frames[i]) goto done;
        for (size_t j = 0; j < sizes[i]; ++j)
            ((unsigned char *)raw[i])[j] = (unsigned char)(i * 73 + j * 17 + (j >> 10));
        sources[i] = raw[i];
        archives[i] = frames[i];
    }
    for (int checked = 0; checked <= 1; ++checked) {
        if (fg_compress_batch(encoder, sources + 2, sizes + 2, frames + 2, capacities + 2,
                              packed + 2, NULL, 1, checked) != FG_OK ||
            fg_decompress_batch(archives + 2, packed + 2, out + 2, sizes + 2,
                                written + 2, NULL, 1) != FG_OK ||
            written[2] != sizes[2] || memcmp(raw[2], out[2], sizes[2])) goto done;
        memset(statuses, 0xff, sizeof(statuses));
        if (fg_compress_batch(encoder, sources, sizes, frames, capacities, packed,
                              statuses, count, checked) != FG_OK) goto done;
        for (size_t i = 0; i < count; ++i) {
            if (statuses[i] != FG_OK || packed[i] < 4 || packed[i] > capacities[i] ||
                memcmp(frames[i], checked ? "FGIC" : "FULG", 4)) goto done;
            memset(out[i], 0xcc, sizes[i]);
        }
        memset(statuses, 0xff, sizeof(statuses));
        if (fg_decompress_batch(archives, packed, out, sizes, written, statuses, count) != FG_OK)
            goto done;
        for (size_t i = 0; i < count; ++i)
            if (statuses[i] != FG_OK || written[i] != sizes[i] ||
                memcmp(raw[i], out[i], sizes[i])) goto done;

        /* Exercise fg_encoder_trim + reusable fg_decoder batch/single/trim/reuse. */
        if (fg_encoder_trim(NULL) != FG_INVALID_ARGUMENT ||
            fg_encoder_trim(encoder) != FG_OK) goto done;
        fg_decoder *decoder = NULL;
        if (fg_decoder_create(NULL) != FG_INVALID_ARGUMENT ||
            fg_decoder_trim(NULL) != FG_INVALID_ARGUMENT ||
            fg_decoder_decompress(NULL, archives[2], packed[2], out[2], sizes[2], written + 2) != FG_INVALID_ARGUMENT ||
            fg_decoder_decompress_batch(NULL, archives, packed, out, sizes, written, statuses, count) != FG_INVALID_ARGUMENT ||
            fg_decoder_decompress_stream(NULL, NULL, NULL, NULL, 0) != FG_INVALID_ARGUMENT ||
            fg_decoder_create(&decoder) != FG_OK) goto done;
        for (size_t i = 0; i < count; ++i) memset(out[i], 0xaa, sizes[i]);
        memset(statuses, 0xff, sizeof(statuses));
        if (fg_decoder_decompress_batch(decoder, archives, packed, out, sizes, written, statuses, count) != FG_OK ||
            fg_decoder_trim(decoder) != FG_OK) {
            fg_decoder_destroy(decoder);
            goto done;
        }
        for (size_t i = 0; i < count; ++i) {
            if (statuses[i] != FG_OK || written[i] != sizes[i] || memcmp(raw[i], out[i], sizes[i])) {
                fg_decoder_destroy(decoder);
                goto done;
            }
        }
        memset(out[2], 0x55, sizes[2]);
        if (fg_decoder_decompress(decoder, archives[2], packed[2], out[2], sizes[2], written + 2) != FG_OK ||
            written[2] != sizes[2] || memcmp(raw[2], out[2], sizes[2])) {
            fg_decoder_destroy(decoder);
            goto done;
        }
        fg_decoder_destroy(decoder);

        // A later overlap must not hide the first capacity error or suppress later successes.
        void *targets[] = {out[1], frames[2], out[3]};
        size_t limits[] = {0, 1, sizes[3]};
        if (fg_decompress_batch(archives + 1, packed + 1, targets, limits, written,
                                statuses, 3) != FG_NO_SPACE ||
            statuses[0] != FG_NO_SPACE || written[0] ||
            statuses[1] != FG_INVALID_ARGUMENT || written[1] ||
            statuses[2] != FG_OK || written[2] != sizes[3]) goto done;
        targets[0] = raw[1];
        targets[1] = frames[2];
        targets[2] = frames[3];
        limits[0] = 1;
        limits[1] = 0;
        limits[2] = capacities[3];
        if (fg_compress_batch(encoder, sources + 1, sizes + 1, targets, limits, written,
                              statuses, 3, checked) != FG_INVALID_ARGUMENT ||
            statuses[0] != FG_INVALID_ARGUMENT || written[0] ||
            statuses[1] != FG_NO_SPACE || written[1] ||
            statuses[2] != FG_OK || !written[2]) goto done;
    }
    result = 0;
done:
    for (size_t i = 0; i < count; ++i) {
        free(raw[i]);
        free(frames[i]);
        free(out[i]);
    }
    fg_encoder_destroy(encoder);
    if (result) fprintf(stderr, "Batch test failed for backend %d preset %d\n", backend, preset);
    return result;
}

int main(int argc, char **argv) {
#ifdef FG_TEST_VERSION
    const uint32_t expected_features = (FG_TEST_CUDA ? FG_FEATURE_CUDA : 0u) |
        (FG_TEST_CUDA_DEVICE ? FG_FEATURE_CUDA_DEVICE_API : 0u) |
        (FG_TEST_CUDA_EXTREME ? FG_FEATURE_CUDA_EXTREME : 0u);
    if (strcmp(fg_version_string(), FG_TEST_VERSION) != 0 ||
        fg_build_features() != expected_features) {
        fprintf(stderr, "Incorrect library metadata: '%s', features 0x%lx\n",
                fg_version_string(), (unsigned long)fg_build_features());
        return 1;
    }
#endif
    if (FG_LZ != 1 || FG_FAST != 2 || FG_HIGH != 3 || FG_EXTREME != 4) return 1;
    if (argc == 2 && strcmp(argv[1], "--cuda") == 0) {
        fg_encoder *probe = NULL;
        const fg_status probe_status = fg_encoder_create(&probe, FG_LZ, FG_BACKEND_CUDA, -1);
        if (probe_status != FG_OK) {
            fg_error_info err_info;
            memset(&err_info, 0, sizeof(err_info));
            err_info.struct_size = (uint32_t)sizeof(err_info);
            (void)fg_get_last_error(&err_info);
            const char *req = getenv("FULGUR_REQUIRE_CUDA");
            const int require_cuda = req && req[0] && strcmp(req, "0") != 0;
            if (!require_cuda && probe_status == FG_GPU_ERROR &&
                (err_info.gpu_error == 100 || err_info.gpu_error == 35 ||
                 strstr(err_info.message, "compute capability") != NULL ||
                 strstr(err_info.message, "found 0 devices") != NULL))
                return 77;
            fprintf(stderr, "CUDA encoder probe failed (%s): %s\n",
                    fg_status_string(probe_status), err_info.message);
            return 1;
        }
        fg_encoder_destroy(probe);
        if (check_batches(FG_BACKEND_CUDA, FG_LZ) ||
            check_batches(FG_BACKEND_CUDA, FG_FAST) ||
            check_batches(FG_BACKEND_CUDA, FG_HIGH)) return 1;
        return retry_large_checked_stream(FG_BACKEND_CUDA);
    }
    if (argc != 1) return 2;
    if (check_batches(FG_BACKEND_CPU, FG_LZ) ||
        check_batches(FG_BACKEND_CPU, FG_FAST) ||
        check_batches(FG_BACKEND_CPU, FG_HIGH)) return 1;
    static const char input[] = "C API compatibility regression";
    unsigned char compressed[256];
    unsigned char restored[sizeof(input)];
    size_t compressed_size = 0;
    size_t restored_size = 0;
    fg_encoder *encoder = NULL;

    if (fg_compress_bound(SIZE_MAX) != 0 || fg_compress_bound(SIZE_MAX - 1) != 0 ||
        fg_compress_checked_bound(SIZE_MAX) != 0) return 5;
    // The last representable ordinary bound overflows with the checked envelope.
    size_t low = 0, high = SIZE_MAX;
    while (high - low > 1) {
        const size_t middle = low + (high - low) / 2;
        if (fg_compress_bound(middle)) low = middle;
        else high = middle;
    }
    if (fg_compress_checked_bound(low) != 0) return 5;

    if (fg_encoder_create(&encoder, FG_FAST, FG_BACKEND_CPU, -1) != FG_OK ||
        encoder == NULL) {
        return 1;
    }
    if (fg_compress_stream(NULL, unused_read, unused_write, NULL, 0) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(encoder, NULL, unused_write, NULL, 0) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(encoder, unused_read, NULL, NULL, 0) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(encoder, unused_read, unused_write, NULL, ~0u) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(NULL, unused_read, unused_write, NULL, FG_STREAM_PIPELINED) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(encoder, NULL, unused_write, NULL, FG_STREAM_PIPELINED) != FG_INVALID_ARGUMENT ||
        fg_compress_stream(encoder, unused_read, NULL, NULL, FG_STREAM_PIPELINED) != FG_INVALID_ARGUMENT ||
        fg_decompress_stream(NULL, unused_write, NULL, 0) != FG_INVALID_ARGUMENT ||
        fg_decompress_stream(unused_read, NULL, NULL, 0) != FG_INVALID_ARGUMENT ||
        fg_decompress_stream(unused_read, unused_write, NULL, FG_STREAM_CHECKED) != FG_INVALID_ARGUMENT ||
        fg_decompress_stream(unused_read, unused_write, NULL, ~0u) != FG_INVALID_ARGUMENT) {
        fg_encoder_destroy(encoder);
        return 6;
    }
    if (fg_compress_stream(encoder, overread, unused_write, NULL, 0) != FG_IO_ERROR ||
        fg_decompress_stream(overread, unused_write, NULL, 0) != FG_IO_ERROR) {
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
    calling_thread = 1;
    const int fragmented_ok = fragmented_checked_stream(encoder);
    calling_thread = 0;
    if (!fragmented_ok || !checked_stream(encoder, input, sizeof(input))) {
        fg_encoder_destroy(encoder);
        return 12;
    }
    if (!inspect_formats(compressed, compressed_size, sizeof(input), encoder, input)) {
        fg_encoder_destroy(encoder);
        return 14;
    }
    if (!checked_buffer(encoder, input, sizeof(input))) {
        fg_encoder_destroy(encoder);
        return 15;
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
    if (restored_size != sizeof(input) || memcmp(input, restored, sizeof(input)) != 0) return 4;

    /* Resource control & structured last-error API checks */
    if (!fg_last_error()) return 16;
    fg_clear_last_error();
    {
        fg_error_info err_info;
        memset(&err_info, 0, sizeof(err_info));
        if (fg_get_last_error(&err_info) != FG_INVALID_ARGUMENT) return 16;
        err_info.struct_size = (uint32_t)sizeof(err_info);
        if (fg_get_last_error(&err_info) != FG_OK || err_info.status != FG_OK || err_info.message[0]) return 16;
    }
    if (fg_set_thread_limit(257) != FG_INVALID_ARGUMENT || !fg_last_error()[0]) return 17;
    {
        fg_error_info err_info;
        memset(&err_info, 0, sizeof(err_info));
        err_info.struct_size = (uint32_t)sizeof(err_info);
        if (fg_get_last_error(&err_info) != FG_OK ||
            err_info.status != FG_INVALID_ARGUMENT || !err_info.message[0]) return 17;
        /* A subsequent public API call must not inherit stale diagnostics from an earlier call. */
        fg_encoder *tmp_enc = NULL;
        size_t tmp_w = 99;
        if (fg_encoder_create(&tmp_enc, FG_FAST, FG_BACKEND_CPU, -1) != FG_OK) return 17;
        if (fg_set_thread_limit(257) != FG_INVALID_ARGUMENT || !fg_last_error()[0]) {
            fg_encoder_destroy(tmp_enc);
            return 17;
        }
        if (fg_compress(tmp_enc, input, 3, NULL, 0, &tmp_w) != FG_NO_SPACE || tmp_w != 0) {
            fg_encoder_destroy(tmp_enc);
            return 17;
        }
        fg_encoder_destroy(tmp_enc);
        if (fg_last_error()[0] != '\0') return 17;
        if (fg_get_last_error(&err_info) != FG_OK || err_info.status != FG_OK || err_info.message[0]) return 17;
        fg_clear_last_error();
        if (fg_get_last_error(&err_info) != FG_OK || err_info.status != FG_OK || err_info.message[0]) return 17;
    }
    if (fg_set_thread_limit(2) != FG_OK || fg_get_thread_limit() != 2) return 18;
    if (fg_set_thread_limit(0) != FG_OK || fg_get_thread_limit() < 1) return 19;
    if (fg_set_decode_memory_limit(128ULL << 20) != FG_OK ||
        fg_get_decode_memory_limit() != (128ULL << 20)) return 20;
    if (fg_set_decode_memory_limit(0) != FG_OK || fg_get_decode_memory_limit() != 0) return 21;
    if (fg_set_vram_limit(256ULL << 20) != FG_OK ||
        fg_get_vram_limit() != (256ULL << 20)) return 22;
    if (fg_set_vram_limit(0) != FG_OK) return 23;

    /* Verify FBW decode memory limit sets exact FG_NO_MEMORY diagnostic status (I4) */
    {
        static const unsigned char fbw_hdr[6] = {'F', 'B', 'W', 56, 21, 30};
        fg_encoder *ext_enc = NULL;
        unsigned char *ext_raw = (unsigned char *)malloc(65536);
        size_t ext_cap = fg_compress_bound(65536);
        unsigned char *ext_arc = (unsigned char *)malloc(ext_cap);
        unsigned char *ext_out = (unsigned char *)malloc(65536);
        size_t ext_len = 0, ext_out_len = 0;
        if (!ext_raw || !ext_arc || !ext_out) return 29;
        for (size_t i = 0; i < 65536; ++i) ext_raw[i] = (unsigned char)((i * 31 + (i >> 8)) & 0xff);
        if (fg_encoder_create(&ext_enc, FG_EXTREME, FG_BACKEND_CPU, -1) != FG_OK ||
            fg_compress(ext_enc, ext_raw, 65536, ext_arc, ext_cap, &ext_len) != FG_OK ||
            ext_len < 6 || memcmp(ext_arc, fbw_hdr, 3) != 0) return 29;
        fg_encoder_destroy(ext_enc);
        fg_clear_last_error();
        if (fg_set_decode_memory_limit(1024) != FG_OK) return 29;
        fg_status lim_st = fg_decompress(ext_arc, ext_len, ext_out, 65536, &ext_out_len);
        fg_error_info err_info;
        memset(&err_info, 0, sizeof(err_info));
        err_info.struct_size = (uint32_t)sizeof(err_info);
        if (lim_st != FG_NO_MEMORY || fg_get_last_error(&err_info) != FG_OK ||
            err_info.status != FG_NO_MEMORY || !err_info.message[0]) return 30;
        if (fg_set_decode_memory_limit(0) != FG_OK) return 30;
        if (fg_decompress(ext_arc, ext_len, ext_out, 65536, &ext_out_len) != FG_OK ||
            ext_out_len != 65536 || memcmp(ext_raw, ext_out, 65536) != 0) return 31;
        free(ext_raw);
        free(ext_arc);
        free(ext_out);
    }

    int retry = retry_large_checked_stream(FG_BACKEND_CPU);
    if (retry) return retry;
#if defined(__linux__) || defined(__APPLE__)
    /* Change only this test process, after all worker tests have finished. */
    if (unsetenv("FULGUR_THREADS")) return 24;
    const unsigned automatic = fg_get_thread_limit();
    if (setenv("FULGUR_THREADS", "-1", 1) || fg_get_thread_limit() != automatic) return 25;
    if (setenv("FULGUR_THREADS", "3", 1) || fg_get_thread_limit() != 3) return 26;
    if (setenv("FULGUR_MAX_VRAM_MIB", "-1", 1) || fg_get_vram_limit() != 0) return 27;
    if (setenv("FULGUR_MAX_VRAM_MIB", "128", 1) || fg_get_vram_limit() != (128ULL << 20)) return 28;
#endif
    return 0;
}
