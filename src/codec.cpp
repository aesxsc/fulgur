#include "internal.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>

namespace fg {
static unsigned get32(const byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

static unsigned get16(const byte *p) { return unsigned(p[0]) | unsigned(p[1]) << 8; }

static unsigned adler32(const byte *src, size_t size) {
    unsigned a = 1, b = 0;
    while (size) {
        unsigned count = unsigned(std::min<size_t>(size, 5552));
        size -= count;
        for (; count >= 4; count -= 4, src += 4) {
            b += 4 * a + 4 * src[0] + 3 * src[1] + 2 * src[2] + src[3];
            a += src[0] + src[1] + src[2] + src[3];
        }
        while (count--) {
            a += *src++;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    return b << 16 | a;
}

static bool varint(const byte *&p, const byte *endp, unsigned &value, unsigned limit = max_tile) {
    if (p == endp) return false;
    value = *p++;
    if (value < 128) return true;
    if (p == endp) return false;
    const unsigned middle = *p++;
    if (middle == 0) return false;
    value = (value & 127) + ((middle & 127) << 7);
    if (middle >= 128) {
        if (p == endp || *p == 0 || *p >= 128) return false;
        value += unsigned(*p++) << 14;
    }
    return value <= limit;
}

static fg_status read_magic(const byte *src) {
    if (std::memcmp(src, magic, 4) != 0) return FG_BAD_DATA;
    const auto version = get32(src + 4);
    return version >= 1 && version <= magic[4] ? FG_OK : FG_UNSUPPORTED;
}

struct Record {
    unsigned raw, packed, checksum;
    bool entropy, linked;
    Record(const byte *header, unsigned version)
        : raw(get32(header)), packed(get32(header + 4)), checksum(get32(header + 8)),
          entropy(version >= 2 && (packed & entropy_flag) != 0),
          linked(version >= 3 && (packed & linked_flag) != 0) {
        if (entropy) packed &= ~entropy_flag;
        if (linked) packed &= ~linked_flag;
    }
    bool valid(unsigned history) const {
        if (raw == 0) return packed == 0 && checksum == 0 && !entropy && !linked;
        return raw <= max_tile && packed != 0 && packed <= raw && (!entropy || packed < raw) &&
               (!linked || (history != 0 && raw <= group_size - history));
    }
};

static bool decode_entropy(const byte *src, unsigned packed, byte *out, unsigned &decoded) {
    const byte *endp = src + packed;
    if (packed < 2 + 256 + ans_lanes * 6) return false;
    const unsigned expected = get16(src);
    src += 2;
    if (expected <= packed || expected > decoded) return false;
    unsigned frequency[256], start[256];
    byte symbols[ans_scale];
    unsigned total = 0;
    for (unsigned i = 0; i < 256; ++i) {
        unsigned f;
        if (!varint(src, endp, f) || f > ans_scale - total) return false;
        frequency[i] = f;
        start[i] = total;
        std::memset(symbols + total, i, f);
        total += f;
    }
    if (total != ans_scale || endp - src < ans_lanes * 2) return false;
    const byte *sizes = src;
    src += ans_lanes * 2;
    for (unsigned lane = 0; lane < ans_lanes; ++lane) {
        const unsigned count = get16(sizes + 2 * lane);
        if (count < 4 || count > unsigned(endp - src)) return false;
        const byte *limit = src + count;
        unsigned state = get32(src);
        src += 4;
        if (state < ans_lower || state >= (ans_lower << 8)) return false;
        for (unsigned i = lane * expected / ans_lanes; i < (lane + 1) * expected / ans_lanes; ++i) {
            const unsigned slot = state & (ans_scale - 1);
            const unsigned symbol = symbols[slot];
            out[i] = byte(symbol);
            state = frequency[symbol] * (state >> ans_bits) + slot - start[symbol];
            while (state < ans_lower) {
                if (src == limit) return false;
                state = (state << 8) | *src++;
            }
        }
        if (state != ans_lower || src != limit) return false;
    }
    decoded = expected;
    return src == endp;
}

static fg_status decode(const byte *src, byte *dst, const Record &info, unsigned history) {
    const unsigned raw = info.raw;
    unsigned packed = info.packed;
    byte decoded[max_tile];
    if (info.entropy) {
        unsigned count = raw;
        if (!decode_entropy(src, packed, decoded, count)) return FG_BAD_DATA;
        src = decoded;
        packed = count;
    }
    if (packed == raw) {
        std::memcpy(dst, src, raw);
    } else {
        const byte *endp = src + packed;
        unsigned out = 0;
        while (out < raw) {
            unsigned literals;
            if (!varint(src, endp, literals) || literals > raw - out ||
                literals > unsigned(endp - src)) return FG_BAD_DATA;
            std::memcpy(dst + out, src, literals);
            out += literals;
            src += literals;
            if (out == raw) break;

            unsigned length, distance;
            if (!varint(src, endp, length) || !varint(src, endp, distance, group_size) ||
                distance == 0 || distance > history + out || length + 4 > raw - out)
                return FG_BAD_DATA;
            length += 4;
            const byte *match = dst + out - distance;
            if (distance >= length) {
                std::memcpy(dst + out, match, length);
            } else if (distance == 1) {
                std::memset(dst + out, *match, length);
            } else {
                for (unsigned i = 0; i < length; ++i)
                    dst[out + i] = match[i];
            }
            out += length;
        }
        if (src != endp) return FG_BAD_DATA;
    }
    return adler32(dst, raw) == info.checksum ? FG_OK : FG_BAD_DATA;
}

static fg_status fill(fg_read_fn reader, void *user, byte *buf, size_t size, size_t &read) {
    read = 0;
    while (read < size) {
        size_t count = 0;
        const auto status = reader(user, buf + read, size - read, &count);
        if (status != FG_OK) return status;
        if (count > size - read) return FG_IO_ERROR;
        if (!count) break;
        read += count;
    }
    return FG_OK;
}
}

using namespace fg;

const char *fg_status_string(fg_status status) {
    switch (status) {
        case FG_OK: return "success";
        case FG_INVALID_ARGUMENT: return "invalid argument";
        case FG_NO_SPACE: return "output buffer too small";
        case FG_BAD_DATA: return "invalid, truncated, or corrupt Fulgur data";
        case FG_UNSUPPORTED: return "unsupported Fulgur version or encoder unavailable in this build";
        case FG_NO_MEMORY: return "allocation failed";
        case FG_GPU_ERROR: return "CUDA operation failed (check device index, driver, and available VRAM)";
        case FG_IO_ERROR: return "input/output failed";
    }
    return "unknown error";
}

fg_status fg_encoder_create(fg_encoder **encoder, fg_preset preset, int device) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    *encoder = nullptr;
    if ((preset != FG_FAST && preset != FG_BALANCED && preset != FG_HIGH) || device < -1)
        return FG_INVALID_ARGUMENT;
#ifdef FG_CUDA
    return gpu_create(encoder, preset, device);
#else
    return FG_UNSUPPORTED;
#endif
}

void fg_encoder_destroy(fg_encoder *encoder) {
#ifdef FG_CUDA
    gpu_destroy(encoder);
#else
    (void)encoder;
#endif
}

size_t fg_compress_bound(size_t size) {
    const size_t tiles = size / min_tile + (size % min_tile != 0);
    const size_t framing = sizeof(magic) + record + tiles * record;
    return size > SIZE_MAX - framing ? 0 : size + framing;
}

fg_status fg_compress(fg_encoder *encoder, const void *src, size_t size,
                      void *dst, size_t capacity, size_t *written) {
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if (!encoder || (!src && size) || (!dst && capacity)) return FG_INVALID_ARGUMENT;
#ifndef FG_CUDA
    return FG_UNSUPPORTED;
#else
    if (capacity < sizeof(magic) + record) return FG_NO_SPACE;
    auto *output = static_cast<byte *>(dst);
    auto *input = static_cast<const byte *>(src);
    std::memcpy(output, magic, sizeof(magic));
    size_t offset = sizeof(magic);
    while (size) {
        const auto chunk = unsigned(std::min<size_t>(size, batch));
        unsigned count = 0;
        const auto status = gpu_compress(encoder, input, chunk, output + offset,
                                         capacity - record - offset, &count);
        if (status != FG_OK) return status;
        offset += count;
        input += chunk;
        size -= chunk;
    }
    std::memcpy(output + offset, end, record);
    *written = offset + record;
    return FG_OK;
#endif
}

fg_status fg_decompress(const void *src, size_t size, void *dst, size_t capacity, size_t *written) {
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if ((!src && size) || (!dst && capacity)) return FG_INVALID_ARGUMENT;
    if (size < sizeof(magic)) return FG_BAD_DATA;
    auto *input = static_cast<const byte *>(src);
    auto *output = static_cast<byte *>(dst);
    auto status = read_magic(input);
    if (status != FG_OK) return status;
    const unsigned version = input[4];
    input += sizeof(magic);
    size -= sizeof(magic);
    size_t offset = 0;
    unsigned history = 0;
    while (size >= record) {
        const Record info(input, version);
        input += record;
        size -= record;
        if (!info.valid(history) || info.packed > size) return FG_BAD_DATA;
        if (info.raw == 0) {
            if (size != 0) return FG_BAD_DATA;
            *written = offset;
            return FG_OK;
        }
        if (info.raw > capacity - offset) return FG_NO_SPACE;
        if (!info.linked) history = 0;
        status = decode(input, output + offset, info, history);
        if (status != FG_OK) return status;
        offset += info.raw;
        history += info.raw;
        input += info.packed;
        size -= info.packed;
    }
    return FG_BAD_DATA;
}

fg_status fg_compress_stream(fg_encoder *encoder, fg_read_fn reader, fg_write_fn writer, void *user) {
    if (!encoder || !reader || !writer) return FG_INVALID_ARGUMENT;
#ifndef FG_CUDA
    return FG_UNSUPPORTED;
#else
    constexpr auto capacity = batch + (batch / min_tile) * record;
    std::unique_ptr<byte[]> input(new (std::nothrow) byte[batch]);
    std::unique_ptr<byte[]> output(new (std::nothrow) byte[capacity]);
    if (!input || !output) return FG_NO_MEMORY;
    auto status = writer(user, magic, sizeof(magic));
    while (status == FG_OK) {
        size_t size;
        status = fill(reader, user, input.get(), batch, size);
        if (status != FG_OK) return status;
        if (!size) return writer(user, end, record);
        unsigned count = 0;
        status = gpu_compress(encoder, input.get(), unsigned(size), output.get(), capacity, &count);
        if (status != FG_OK) return status;
        status = writer(user, output.get(), count);
    }
    return status;
#endif
}

fg_status fg_decompress_stream(fg_read_fn reader, fg_write_fn writer, void *user) {
    if (!reader || !writer) return FG_INVALID_ARGUMENT;
    byte input[max_tile], header[record];
    size_t got;
    auto status = fill(reader, user, header, sizeof(magic), got);
    if (status != FG_OK) return status;
    if (got != sizeof(magic)) return FG_BAD_DATA;
    status = read_magic(header);
    if (status != FG_OK) return status;
    const unsigned version = header[4];
    const unsigned capacity = version >= 3 ? group_size : max_tile;
    std::unique_ptr<byte[]> output(new (std::nothrow) byte[capacity]);
    if (!output) return FG_NO_MEMORY;
    unsigned history = 0;
    while (true) {
        status = fill(reader, user, header, record, got);
        if (status != FG_OK) return status;
        if (got != record) return FG_BAD_DATA;
        const Record info(header, version);
        if (!info.valid(history)) return FG_BAD_DATA;
        status = fill(reader, user, input, info.raw ? info.packed : 1, got);
        if (status != FG_OK) return status;
        if (!info.raw) return got == 0 ? FG_OK : FG_BAD_DATA;
        if (got != info.packed) return FG_BAD_DATA;
        if (!info.linked) history = 0;
        status = decode(input, output.get() + history, info, history);
        if (status != FG_OK) return status;
        status = writer(user, output.get() + history, info.raw);
        if (status != FG_OK) return status;
        history += info.raw;
    }
}
