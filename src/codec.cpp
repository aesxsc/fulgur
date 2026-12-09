#include "internal.h"
#include "adaptive.h"
#include "cpu_encoder.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <thread>
#ifdef FG_CUDA
#include <condition_variable>
#include <mutex>
#include <optional>
#include <system_error>
#endif

struct fg_encoder {
    fg_preset preset;
    fg::CpuEncoder *cpu = nullptr;
#ifdef FG_CUDA
    GpuEncoder *gpu = nullptr;
#endif
};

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

static bool varint(const byte *&p, const byte *endp, unsigned &value, unsigned limit = largest_record,
                   bool reverse = false) {
    value = 0;
    for (unsigned shift = 0; shift <= 21; shift += 7) {
        if (p == endp) return false;
        const unsigned x = reverse ? *--p : *p++;
        value |= (x & 127) << shift;
        if (!(x & 128)) return value <= limit && (shift == 0 || x != 0);
    }
    return false;
}

static fg_status read_magic(const byte *src) {
    if (std::memcmp(src, magic, 4) != 0) return FG_BAD_DATA;
    const auto version = get32(src + 4);
    return (version >= 1 && version <= 7) ||
           version == 35 || version == 36 || version == 49 || version == 50
           ? FG_OK : FG_UNSUPPORTED;
}

static unsigned record_capacity(unsigned version, unsigned flags) {
    if (!(flags & repeat_flag)) return max_tile;
    if (version == 35 || version == 49) return 1u << 17;
    return version == 36 || version == 50 ? largest_record : max_tile;
}

static unsigned history_capacity(unsigned version) {
    if (version >= 35) return adaptive_history_size;
    if (version >= 5) return group_size;
    return version >= 3 ? legacy_group_size : max_tile;
}

struct Record {
    unsigned raw, packed, checksum;
    unsigned history_limit, record_limit;
    bool entropy, linked, split, slots, adaptive, short_repeats, rep0_literal, repeats, repeat_list;
    Record(const byte *header, unsigned version)
        : raw(get32(header)), packed(get32(header + 4)), checksum(get32(header + 8)),
          history_limit(history_capacity(version)),
          record_limit(record_capacity(version, packed)),
          entropy(version >= 2 && (packed & entropy_flag) != 0),
          linked(version >= 3 && (packed & linked_flag) != 0),
          split(version >= 4 && (packed & split_flag) != 0),
          slots(version >= 7 && (packed & slot_flag) != 0),
          adaptive(version >= 35 && (packed & adaptive_flag) != 0),
          short_repeats(version >= 49 && (packed & short_repeat_flag) != 0),
          rep0_literal(version >= 49 && (packed & rep0_literal_flag) != 0),
          repeats(version >= 4 && (packed & repeat_flag) != 0),
          repeat_list(version >= 6 && repeats) {
        if (entropy) packed &= ~entropy_flag;
        if (linked) packed &= ~linked_flag;
        if (split) packed &= ~split_flag;
        if (slots) packed &= ~slot_flag;
        if (adaptive) packed &= ~adaptive_flag;
        if (short_repeats) packed &= ~short_repeat_flag;
        if (rep0_literal) packed &= ~rep0_literal_flag;
        if (repeats) packed &= ~repeat_flag;
    }
    bool valid(unsigned history) const {
        if (raw == 0)
            return packed == 0 && checksum == 0 && !entropy && !linked && !split && !slots &&
                   !adaptive && !short_repeats && !rep0_literal && !repeats;
        return raw <= record_limit && packed != 0 && packed <= raw &&
               ((!entropy && !adaptive) || packed < raw) && (!split || entropy) &&
               (!slots || split) && (!adaptive || (!entropy && !split && !slots && repeats)) &&
               (!short_repeats || adaptive) && (!rep0_literal || short_repeats) &&
               (!linked || (history != 0 && raw <= history_limit - history));
    }
};

struct RansLane {
    const byte *next, *end;
    byte *output;
    unsigned state;

    template<unsigned Models>
    bool step(const unsigned (&tables)[4][ans_scale], const byte *boundary, const byte *limit) {
        unsigned model = 0;
        if constexpr (Models == 4) {
            if (output >= boundary) model = 1 + unsigned(limit - 1 - output) % 3;
        } else if constexpr (Models == 2) {
            model = output >= boundary;
        }
        const unsigned entry = tables[model][state & (ans_scale - 1)];
        *output++ = byte(entry);
        state = ((entry >> 8) & 2047) * (state >> ans_bits) + (entry >> 19);
        while (state < ans_lower) {
            if (next == end) return false;
            state = (state << 8) | *next++;
        }
        return true;
    }
};

template<unsigned Models>
static bool decode_lanes(RansLane (&lanes)[ans_lanes], const unsigned (&tables)[4][ans_scale],
                         const byte *out, unsigned expected, unsigned literals) {
    const auto *boundary = out + literals;
    const auto *limit = out + expected;
    const unsigned common = expected / ans_lanes;
    // Four independent states let the CPU overlap table lookups and arithmetic.
    for (unsigned lane = 0; lane < ans_lanes; lane += 4) {
        auto &a = lanes[lane], &b = lanes[lane + 1], &c = lanes[lane + 2], &d = lanes[lane + 3];
        for (unsigned i = 0; i < common; ++i) {
            const bool ok_a = a.step<Models>(tables, boundary, limit);
            const bool ok_b = b.step<Models>(tables, boundary, limit);
            const bool ok_c = c.step<Models>(tables, boundary, limit);
            const bool ok_d = d.step<Models>(tables, boundary, limit);
            if (!(ok_a && ok_b && ok_c && ok_d)) return false;
        }
    }
    for (unsigned lane = 0; lane < ans_lanes; ++lane) {
        auto &cursor = lanes[lane];
        if (cursor.output < out + (lane + 1) * expected / ans_lanes &&
            !cursor.step<Models>(tables, boundary, limit)) return false;
        if (cursor.state != ans_lower || cursor.next != cursor.end) return false;
    }
    return true;
}

struct SideReader {
    const byte *next = nullptr;
    unsigned remaining = 0, buffered = 0;
    uint64_t pending = 0;

    bool field(unsigned slot, unsigned limit, unsigned &value) {
        value = slot;
        if (slot < 16) return slot <= limit;
        const unsigned msb = 4 + (slot - 16) / 2;
        const unsigned tail = msb - 1;
        if (tail > remaining) return false;
        while (buffered < tail) {
            pending |= uint64_t(*next++) << buffered;
            buffered += 8;
        }
        const unsigned mask = (1u << tail) - 1;
        value = ((2 + (slot & 1)) << tail) | (unsigned(pending) & mask);
        pending >>= tail;
        buffered -= tail;
        remaining -= tail;
        return value <= limit;
    }
};

static bool decode_entropy(const byte *src, unsigned packed, byte *out, unsigned &decoded,
                           const Record &info, unsigned &literals, SideReader &sides) {
    const bool split = info.split, slots = info.slots;
    const byte *endp = src + packed;
    if (packed < (slots ? 8 + 56 : split ? 4 + 64 : 2 + 256) + ans_lanes * 6) return false;
    const unsigned expected = get16(src);
    src += 2;
    if ((!slots && expected <= packed) || expected > decoded || (split && expected == decoded))
        return false;
    if (split) {
        literals = get16(src);
        src += 2;
        if (literals >= expected) return false;
    }
    if (slots) {
        const unsigned controls = expected - literals;
        if (controls < 3 || controls % 3 == 2) return false;
        const unsigned bits = get32(src);
        if (bits > info.record_limit * 7) return false;
        src += 4;
        const unsigned bytes = (bits + 7) / 8;
        if (bytes > unsigned(endp - src)) return false;
        if ((bits & 7) && (endp[-1] >> (bits & 7))) return false;
        endp -= bytes;
        sides = {endp, bits};
    }
    unsigned tables[4][ans_scale];
    const unsigned models = slots ? 4 : split ? 2 : 1;
    for (unsigned model = 0; model < models; ++model) {
        const unsigned alphabet = slots && model ? 64 : 256;
        const byte *bitmap = src;
        if (split) {
            if (endp - src < alphabet / 8) return false;
            src += alphabet / 8;
        }
        unsigned total = 0;
        for (unsigned i = 0; i < alphabet; ++i) {
            unsigned f = 0;
            if (!split || (bitmap[i / 8] & (1u << (i % 8)))) {
                if (!varint(src, endp, f) || f > ans_scale - total || (split && !f))
                    return false;
            }
            for (unsigned offset = 0; offset < f; ++offset)
                tables[model][total + offset] = i | (f << 8) | (offset << 19);
            total += f;
        }
        const unsigned required = split && model == 0 && !literals ? 0 : ans_scale;
        if (total != required) return false;
    }
    if (endp - src < ans_lanes * 2) return false;
    const byte *sizes = src;
    src += ans_lanes * 2;
    RansLane lanes[ans_lanes];
    for (unsigned lane = 0; lane < ans_lanes; ++lane) {
        const unsigned count = get16(sizes + 2 * lane);
        if (count < 4 || count > unsigned(endp - src)) return false;
        const unsigned state = get32(src);
        if (state < ans_lower || state >= (ans_lower << 8)) return false;
        lanes[lane] = {src + 4, src + count, out + lane * expected / ans_lanes, state};
        src += count;
    }
    if (src != endp) return false;
    const bool ok = slots ? decode_lanes<4>(lanes, tables, out, expected, literals)
                  : split ? decode_lanes<2>(lanes, tables, out, expected, literals)
                          : decode_lanes<1>(lanes, tables, out, expected, literals);
    if (!ok) return false;
    decoded = expected;
    return true;
}

struct ignore_literals {
    void literals(const byte *, unsigned, unsigned, unsigned) const {}
    void record_end(bool, bool) const {}
    void control(unsigned, unsigned) const {}
    void matched(unsigned) const {}
};

static void copy_match(byte *dst, unsigned out, unsigned distance, unsigned length) {
    const byte *match = dst + out - distance;
    if (distance >= length) {
        std::memcpy(dst + out, match, length);
    } else if (distance == 1) {
        std::memset(dst + out, *match, length);
    } else if (length >= 32) {
        byte *const output = dst + out;
        std::memcpy(output, match, distance);
        unsigned written = distance;
        while (written < length - written) {
            std::memcpy(output + written, output, written);
            written *= 2;
        }
        std::memcpy(output + written, output, length - written);
    } else {
        for (unsigned i = 0; i < length; ++i) dst[out + i] = match[i];
    }
}

template<typename Observer>
static bool decode_adaptive(const byte *src, unsigned packed, byte *dst, unsigned raw,
                            unsigned history, const Record &info, Observer observer) {
    if (packed < 5 || src[0] != 0) return false;
    AdaptiveModel model;
    for (unsigned i = 0; i < AdaptiveModel::count; ++i)
        model.probability[i] = AdaptiveModel::initial_probability(i);
    AdaptiveRangeDecoder decoder(src, packed);
    recent_distances recent;
    const byte *group = dst - history;
    unsigned out = 0;
    while (out < raw) {
        unsigned literals;
        if (!adaptive_decode_value(decoder, model, 0, literals) || literals > raw - out)
            return false;
        observer.control(0, literals);
        const unsigned literal_start = out;
        for (unsigned i = 0; i < literals; ++i) {
            const unsigned position = history + out;
            dst[out] = adaptive_decode_literal(decoder, model, group, position, recent.first,
                                               info.rep0_literal && i > 0, i);
            ++out;
        }
        observer.literals(dst, literal_start, out - literal_start, history);
        if (out == raw) break;

        unsigned length, code, min_length;
        if (info.short_repeats) {
            if (!adaptive_decode_value(decoder, model, 2, code)) return false;
            const bool is_rep = code < 3;
            if (!adaptive_decode_value(decoder, model, is_rep ? 3 : 1, length)) return false;
            min_length = is_rep ? 2u : 4u;
        } else {
            if (!adaptive_decode_value(decoder, model, 1, length) ||
                !adaptive_decode_value(decoder, model, 2, code)) return false;
            min_length = 4u;
        }
        observer.control(1, length);
        observer.control(2, code);
        const unsigned distance = recent.resolve(code);
        const unsigned remaining = raw - out;
        if (distance == 0 || distance > history + out ||
            remaining < min_length || length > remaining - min_length)
            return false;
        observer.matched(distance);
        length += min_length;
        recent.use(distance);
        copy_match(dst, out, distance, length);
        out += length;
    }
    return decoder.finished();
}


template<typename Observer = ignore_literals>
static fg_status decode(const byte *src, byte *dst, const Record &info, unsigned history,
                        Observer observer = {}) {
    const unsigned raw = info.raw;
    if (info.adaptive) {
        if (!decode_adaptive(src, info.packed, dst, raw, history, info, observer) ||
            adler32(dst, raw) != info.checksum) return FG_BAD_DATA;
        observer.record_end(true, false);
        return FG_OK;
    }
    unsigned packed = info.packed;
    unsigned split_literals = 0;
    byte decoded[65535];
    SideReader sides;
    if (info.entropy) {
        unsigned count = raw;
        if (!decode_entropy(src, packed, decoded, count, info, split_literals, sides)) return FG_BAD_DATA;
        src = decoded;
        packed = count;
    }
    if (packed == raw) {
        std::memcpy(dst, src, raw);
        observer.literals(dst, 0, raw, history);
    } else {
        const byte *endp = src + packed;
        const byte *control = endp;
        const byte *literal_end = info.split ? src + split_literals : endp;
        const auto count = [&](unsigned &val, unsigned limit) {
            if (info.slots) return control != literal_end && sides.field(*--control, limit, val);
            if (info.split) return varint(control, literal_end, val, limit, true);
            return varint(src, endp, val, limit);
        };
        unsigned out = 0, previous_distance = 0;
        recent_distances recent;
        const unsigned code_limit = info.history_limit + (info.repeat_list ? 2 : 0);
        while (out < raw) {
            unsigned literals;
            if (!count(literals, info.record_limit) || literals > raw - out ||
                literals > unsigned(literal_end - src)) return FG_BAD_DATA;
            observer.control(0, literals);
            std::memcpy(dst + out, src, literals);
            observer.literals(dst, out, literals, history);
            out += literals;
            src += literals;
            if (out == raw) break;

            unsigned length, distance;
            if (!count(length, info.record_limit) || !count(distance, code_limit)) return FG_BAD_DATA;
            observer.control(1, length);
            observer.control(2, distance);
            if (info.repeat_list) distance = recent.resolve(distance);
            else if (distance == 0 && info.repeats) distance = previous_distance;
            if (distance == 0 || distance > history + out || length + 4 > raw - out)
                return FG_BAD_DATA;
            observer.matched(distance);
            length += 4;
            if (info.repeat_list) recent.use(distance);
            else previous_distance = distance;
            copy_match(dst, out, distance, length);
            out += length;
        }
        if (src != literal_end || (info.split && control != literal_end) || sides.remaining)
            return FG_BAD_DATA;
    }
    if (adler32(dst, raw) != info.checksum) return FG_BAD_DATA;
    observer.record_end(info.entropy, info.split);
    return FG_OK;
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

#ifdef FG_CUDA
struct StreamBuffer {
    explicit StreamBuffer(unsigned chunk, bool borrow, byte *pinned = nullptr)
        : capacity(chunk + (chunk / min_tile) * record),
          owned_input(pinned ? nullptr : new (std::nothrow) byte[chunk]),
          input(pinned ? pinned : owned_input.get()),
          owned_output(borrow ? nullptr : new (std::nothrow) byte[capacity]),
          output(owned_output.get()) {}

    const unsigned capacity;
    std::unique_ptr<byte[]> owned_input;
    byte *input;
    std::unique_ptr<byte[]> owned_output;
    const byte *output;
    size_t size = 0;
    unsigned packed = 0;
    fg_status status = FG_OK;

    bool ready(bool borrow) const { return input && (borrow || owned_output); }

    void encode(GpuEncoder *encoder) {
        status = gpu_compress(encoder, input, unsigned(size), owned_output.get(), capacity,
                              &packed, owned_output ? nullptr : &output);
    }
};

class StreamWorker {
    GpuEncoder *encoder;
    std::mutex mutex;
    std::condition_variable changed;
    StreamBuffer *pending = nullptr;
    bool closing = false;
    std::thread worker;

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock, [&] { return pending || closing; });
            auto *job = pending;
            if (!job) return;
            lock.unlock();
            job->encode(encoder);
            lock.lock();
            pending = nullptr;
            changed.notify_one();
        }
    }

public:
    explicit StreamWorker(GpuEncoder *context) : encoder(context), worker([this] { run(); }) {}
    ~StreamWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            closing = true;
            changed.notify_one();
        }
        worker.join();
    }

    void submit(StreamBuffer &job) {
        std::lock_guard<std::mutex> lock(mutex);
        pending = &job;
        changed.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return pending == nullptr; });
    }
};

// The first buffer is already submitted and the second was filled by the
// two-stream caller. Add another slot while preserving input order.
static fg_status compress_three_streams(StreamBuffer &first, StreamBuffer &second, StreamBuffer &third,
                                         StreamWorker &worker, StreamWorker &peer, StreamWorker &third_worker,
                                         fg_read_fn reader, fg_write_fn writer, void *user) {
    StreamBuffer *slots[] = {&first, &second, &third};
    StreamWorker *workers[] = {&worker, &peer, &third_worker};
    peer.submit(second);
    auto status = fill(reader, user, third.input, batch, third.size);
    if (status != FG_OK) return status;
    if (third.size) third_worker.submit(third);
    bool reached_end = third.size < batch;
    for (unsigned slot = 0; ; slot = (slot + 1u) % 3u) {
        auto &buffer = *slots[slot];
        if (!buffer.size) return writer(user, end, record);
        auto &owner = *workers[slot];
        owner.wait();
        if (buffer.status != FG_OK) return buffer.status;
        status = writer(user, buffer.output, buffer.packed);
        if (status != FG_OK) return status;
        if (reached_end) {
            buffer.size = 0;
        } else {
            status = fill(reader, user, buffer.input, batch, buffer.size);
            if (status != FG_OK) return status;
            if (buffer.size) owner.submit(buffer);
            reached_end = buffer.size < batch;
        }
    }
}

#endif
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
    return fg_encoder_create_with_backend(encoder, preset, FG_BACKEND_CUDA, device);
}

fg_status fg_encoder_create_with_backend(fg_encoder **encoder, fg_preset preset,
                                         fg_backend backend, int device) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    *encoder = nullptr;
    if ((preset != FG_FAST && preset != FG_BALANCED && preset != FG_HIGH &&
         preset != FG_MAX_RATIO) || device < -1 ||
        (backend != FG_BACKEND_CUDA && backend != FG_BACKEND_AUTO && backend != FG_BACKEND_CPU) ||
        (backend != FG_BACKEND_CUDA && device != -1))
        return FG_INVALID_ARGUMENT;
    auto result = FG_UNSUPPORTED;
    std::unique_ptr<fg_encoder> context(new (std::nothrow) fg_encoder{preset});
    if (!context) return FG_NO_MEMORY;
#ifdef FG_CUDA
    if (backend != FG_BACKEND_CPU) result = gpu_create(&context->gpu, preset, device);
#endif
    if (result != FG_OK && backend != FG_BACKEND_CUDA)
        result = cpu_create(&context->cpu, preset);
    if (result == FG_OK) *encoder = context.release();
    return result;
}

fg_backend fg_encoder_backend(const fg_encoder *encoder) {
    if (!encoder) return FG_BACKEND_NONE;
    return encoder->cpu ? FG_BACKEND_CPU : FG_BACKEND_CUDA;
}

void fg_encoder_destroy(fg_encoder *encoder) {
    if (!encoder) return;
#ifdef FG_CUDA
    gpu_destroy(encoder->gpu);
#endif
    cpu_destroy(encoder->cpu);
    delete encoder;
}

#ifdef FG_BENCHMARK
fg_status fg::gpu_measure(fg_encoder *encoder, gpu_metrics *metrics) {
    return encoder && encoder->gpu ? gpu_measure_context(encoder->gpu, metrics) : FG_INVALID_ARGUMENT;
}
#endif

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
    const bool fbw = encoder->preset == FG_MAX_RATIO;
    const auto *header = fbw ? fbw_magic : magic;
    const size_t header_size = fbw ? sizeof(fbw_magic) : sizeof(magic);
    const size_t end_size = fbw ? 4 : record;
    const unsigned chunk_size = fbw && !encoder->cpu ? fbw_block_size : batch;
    if (capacity < header_size + end_size) return FG_NO_SPACE;
    auto *output = static_cast<byte *>(dst);
    auto *input = static_cast<const byte *>(src);
    std::memcpy(output, header, header_size);
    size_t offset = header_size;
    while (size) {
        const auto chunk = unsigned(std::min<size_t>(size, chunk_size));
        unsigned count = 0;
        const size_t available = capacity - end_size - offset;
        auto status = FG_UNSUPPORTED;
        if (encoder->cpu)
            status = cpu_compress(encoder->cpu, input, chunk, output + offset, available, &count);
#ifdef FG_CUDA
        else
            status = gpu_compress(encoder->gpu, input, chunk, output + offset, available, &count);
#endif
        if (status != FG_OK) return status;
        offset += count;
        input += chunk;
        size -= chunk;
    }
    std::memcpy(output + offset, end, end_size);
    *written = offset + end_size;
    return FG_OK;
}

template<typename Observer>
static fg_status decompress_records(const byte *input, size_t size, byte *output, size_t capacity,
                                    size_t *written, unsigned version, bool expect_end,
                                    Observer observer) {
    size_t offset = 0;
    unsigned history = 0;
    while (size >= record) {
        const Record info(input, version);
        input += record;
        size -= record;
        if (!info.valid(history) || info.packed > size) return FG_BAD_DATA;
        if (info.raw == 0) {
            if (!expect_end || size != 0) return FG_BAD_DATA;
            *written = offset;
            return FG_OK;
        }
        if (info.raw > capacity - offset) return FG_NO_SPACE;
        if (!info.linked) history = 0;
        const auto status = decode(input, output + offset, info, history, observer);
        if (status != FG_OK) return status;
        offset += info.raw;
        history += info.raw;
        input += info.packed;
        size -= info.packed;
    }
    if (expect_end || size != 0 || offset != capacity) return FG_BAD_DATA;
    *written = offset;
    return FG_OK;
}

template<typename Observer>
static fg_status decompress_buffer(const void *src, size_t size, void *dst, size_t capacity,
                                   size_t *written, Observer observer) {
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if ((!src && size) || (!dst && capacity)) return FG_INVALID_ARGUMENT;
    auto *input = static_cast<const byte *>(src);
    auto *output = static_cast<byte *>(dst);
    if (size >= 3 && std::memcmp(input, fbw_magic, 3) == 0)
        return fbw_decompress(src, size, dst, capacity, written);
    if (size < sizeof(magic)) return FG_BAD_DATA;
    const auto status = read_magic(input);
    if (status != FG_OK) return status;
    return decompress_records(input + sizeof(magic), size - sizeof(magic), output, capacity,
                              written, input[4], true, observer);
}

static constexpr unsigned v7_version = 7;
static constexpr unsigned max_decode_workers = 8;
static constexpr size_t min_decode_range = 4u << 20;

struct DecodeBoundary {
    size_t packed, raw;
};

enum class DecodeRangeEnd { next, terminal, serial };

static DecodeRangeEnd find_v7_range(const byte *input, size_t size, size_t capacity,
                                    DecodeBoundary begin, DecodeBoundary &end) {
    // Bound lookahead even when records produce very little output. Only an
    // unlinked record can start decoding with no access to preceding output.
    constexpr unsigned max_headers = 2048;
    size_t packed = begin.packed;
    size_t raw = begin.raw;
    unsigned history = 0;
    for (unsigned seen = 0; seen < max_headers && size - packed >= record; ++seen) {
        const Record info(input + packed, v7_version);
        if (!info.valid(history) || info.packed > size - packed - record || info.raw > capacity - raw)
            break;
        if (info.raw == 0) {
            if (size - packed != record) break;
            end = {packed, raw};
            return DecodeRangeEnd::terminal;
        }
        if (!info.linked && raw - begin.raw >= min_decode_range) {
            end = {packed, raw};
            return DecodeRangeEnd::next;
        }
        history = (info.linked ? history : 0) + info.raw;
        packed += record + info.packed;
        raw += info.raw;
    }
    return DecodeRangeEnd::serial;
}

static fg_status decompress_v7_parallel(const byte *input, size_t size, byte *output, size_t capacity,
                                        size_t *written, unsigned workers) {
    *written = 0;
    DecodeBoundary next{sizeof(magic), 0};
    for (;;) {
        std::array<DecodeBoundary, max_decode_workers + 1> ranges;
        ranges[0] = next;
        unsigned count = 0;
        auto range_end = DecodeRangeEnd::next;
        while (count < workers && range_end == DecodeRangeEnd::next) {
            DecodeBoundary end;
            range_end = find_v7_range(input, size, capacity, ranges[count], end);
            if (range_end != DecodeRangeEnd::serial && end.packed != ranges[count].packed)
                ranges[++count] = end;
        }

        std::array<fg_status, max_decode_workers> statuses;
        const auto run = [&](unsigned index) {
            const auto begin = ranges[index];
            const auto end = ranges[index + 1];
            size_t decoded;
            statuses[index] = decompress_records(input + begin.packed, end.packed - begin.packed,
                output + begin.raw, end.raw - begin.raw, &decoded, v7_version, false, ignore_literals{});
        };
        if (count != 0) {
            std::array<std::thread, max_decode_workers - 1> threads;
            unsigned first_inline = 1;
            try {
                for (; first_inline < count; ++first_inline)
                    threads[first_inline - 1] = std::thread(run, first_inline);
            } catch (const std::exception &) {
                // Decode any ranges whose worker could not be started in the caller.
            }
            run(0);
            for (unsigned i = first_inline; i < count; ++i) run(i);
            for (unsigned i = 1; i < first_inline; ++i) threads[i - 1].join();
            for (unsigned i = 0; i < count; ++i)
                if (statuses[i] != FG_OK) return statuses[i];
        }

        next = ranges[count];
        if (range_end == DecodeRangeEnd::terminal) {
            *written = next.raw;
            return FG_OK;
        }
        if (range_end == DecodeRangeEnd::serial) {
            // The first error could be in a payload before the header that stopped lookahead.
            size_t decoded;
            const auto status = decompress_records(input + next.packed, size - next.packed,
                output + next.raw, capacity - next.raw, &decoded, v7_version, true, ignore_literals{});
            if (status == FG_OK) *written = next.raw + decoded;
            return status;
        }
    }
}

fg_status fg_decompress(const void *src, size_t size, void *dst, size_t capacity, size_t *written) {
    const auto *input = static_cast<const byte *>(src);
    if (input && dst && written && size >= sizeof(magic) && capacity >= 2 * min_decode_range &&
        std::memcmp(input, magic, 4) == 0 && get32(input + 4) == v7_version) {
        const auto workers = std::min(max_decode_workers, std::thread::hardware_concurrency());
        if (workers > 1)
            return decompress_v7_parallel(input, size, static_cast<byte *>(dst), capacity, written, workers);
    }
    return decompress_buffer(src, size, dst, capacity, written, ignore_literals{});
}

#ifdef FG_BENCHMARK
fg_status fg::decompress_observed(const void *src, size_t size, void *dst, size_t capacity,
                                   size_t *written, literal_observer observer) {
    return decompress_buffer(src, size, dst, capacity, written, observer);
}
#endif

#ifdef FG_CUDA
static fg_status compress_gpu_stream(GpuEncoder *encoder, fg_preset preset, fg_read_fn reader,
                                     fg_write_fn writer, void *user, bool extra_read_ahead) {
    const bool fbw = preset == FG_MAX_RATIO;
    // High can use independent encoders. Other presets keep separate output
    // slots so a single encoder can run while the writer drains its last batch.
    const bool borrow = preset == FG_HIGH;
    const auto *header = fbw ? fbw_magic : magic;
    const size_t header_size = fbw ? sizeof(fbw_magic) : sizeof(magic);
    const size_t end_size = fbw ? 4 : record;
    const unsigned chunk_size = fbw ? fbw_block_size : batch;
    StreamBuffer first(chunk_size, borrow);
    if (!first.ready(borrow)) return FG_NO_MEMORY;
    auto status = writer(user, header, header_size);
    if (status != FG_OK) return status;
    status = fill(reader, user, first.input, chunk_size, first.size);
    if (status != FG_OK) return status;
    if (first.size < chunk_size) {
        if (first.size) {
            first.encode(encoder);
            status = first.status;
            if (status == FG_OK) status = writer(user, first.output, first.packed);
        }
        return status == FG_OK ? writer(user, end, end_size) : status;
    }

    // Pin only a stream known to have a full first batch. Share one allocation
    // across the three input slots and retain ordinary allocations on failure.
    const std::unique_ptr<byte, decltype(&gpu_free_upload_slab)> pinned(
        extra_read_ahead && !fbw ? gpu_allocate_upload_slab(*encoder, 3 * batch) : nullptr,
        gpu_free_upload_slab);
    if (pinned) {
        std::memcpy(pinned.get(), first.input, first.size);
        first.input = pinned.get();
        first.owned_input.reset();
    }
    StreamBuffer second(chunk_size, borrow, pinned ? pinned.get() + batch : nullptr);
    if (!second.ready(borrow)) return FG_NO_MEMORY;
    auto *current = &first, *ahead = &second;
    try {
        StreamWorker worker(encoder);
        std::unique_ptr<GpuEncoder, decltype(&gpu_destroy)> peer(nullptr, gpu_destroy);
        std::optional<StreamWorker> peer_worker;
        auto *current_worker = &worker, *ahead_worker = &worker;
        worker.submit(*current);
        bool checked_peer = false;
        for (;;) {
            ahead->size = 0;
            if (current->size == chunk_size) {
                status = fill(reader, user, ahead->input, chunk_size, ahead->size);
                if (status != FG_OK) return status;
            }
            if (!fbw && !checked_peer && ahead->size == chunk_size) {
                checked_peer = true;
                GpuEncoder *context = nullptr;
                if (gpu_create_peer(&context, *encoder) == FG_OK) {
                    peer.reset(context);
                    peer_worker.emplace(context);
                    ahead_worker = &*peer_worker;
                    GpuEncoder *third_context = nullptr;
                    if (extra_read_ahead && gpu_create_peer(&third_context, *encoder) == FG_OK) {
                        const std::unique_ptr<GpuEncoder, decltype(&gpu_destroy)> third_peer(third_context, gpu_destroy);
                        StreamBuffer third(chunk_size, borrow, pinned ? pinned.get() + 2 * batch : nullptr);
                        if (third.ready(borrow)) {
                            std::optional<StreamWorker> third_worker;
                            try {
                                third_worker.emplace(third_context);
                            } catch (const std::system_error &) {
                                // Keep serving the stream with the existing two slots.
                            }
                            if (third_worker)
                                return compress_three_streams(*current, *ahead, third, *current_worker,
                                                              *ahead_worker, *third_worker, reader, writer, user);
                        }
                    }
                }
            }
            if (ahead->size && ahead_worker != current_worker) ahead_worker->submit(*ahead);
            current_worker->wait();
            if (current->status != FG_OK) return current->status;
            const bool same_worker = ahead->size && ahead_worker == current_worker;
            if (same_worker && !borrow) ahead_worker->submit(*ahead);
            status = writer(user, current->output, current->packed);
            if (status != FG_OK) return status;
            if (!ahead->size) return writer(user, end, end_size);
            if (same_worker && borrow) ahead_worker->submit(*ahead);
            std::swap(current, ahead);
            std::swap(current_worker, ahead_worker);
        }
    } catch (const std::system_error &) {
        return FG_NO_MEMORY;
    }
}
#endif

static fg_status compress_stream(fg_encoder *encoder, fg_read_fn reader,
                                 fg_write_fn writer, void *user, bool extra_read_ahead) {
    if (!encoder || !reader || !writer) return FG_INVALID_ARGUMENT;
    const bool fbw = encoder->preset == FG_MAX_RATIO;
#ifdef FG_CUDA
    if (encoder->gpu) return compress_gpu_stream(encoder->gpu, encoder->preset, reader, writer, user, extra_read_ahead);
#else
    (void)extra_read_ahead;
#endif
    std::unique_ptr<byte[]> input(new (std::nothrow) byte[batch]);
    const size_t capacity = fg_compress_bound(batch);
    std::unique_ptr<byte[]> output(new (std::nothrow) byte[capacity]);
    if (!input || !output) return FG_NO_MEMORY;
    auto status = fbw ? writer(user, fbw_magic, sizeof(fbw_magic)) : writer(user, magic, sizeof(magic));
    if (status != FG_OK) return status;
    size_t size;
    do {
        status = fill(reader, user, input.get(), batch, size);
        if (status != FG_OK) return status;
        if (!size) break;
        unsigned packed = 0;
        status = cpu_compress(encoder->cpu, input.get(), unsigned(size), output.get(), capacity, &packed);
        if (status != FG_OK) return status;
        status = writer(user, output.get(), packed);
        if (status != FG_OK) return status;
    } while (size == batch);
    return writer(user, end, fbw ? 4 : record);
}

fg_status fg_compress_stream(fg_encoder *encoder, fg_read_fn reader, fg_write_fn writer, void *user) {
    return compress_stream(encoder, reader, writer, user, false);
}

fg_status fg_compress_stream_pipelined(fg_encoder *encoder, fg_read_fn reader, fg_write_fn writer, void *user) {
    return compress_stream(encoder, reader, writer, user, true);
}

fg_status fg_decompress_stream(fg_read_fn reader, fg_write_fn writer, void *user) {
    if (!reader || !writer) return FG_INVALID_ARGUMENT;
    byte header[record];
    size_t got;
    auto status = fill(reader, user, header, sizeof(fbw_magic), got);
    if (status != FG_OK) return status;
    if (got != sizeof(fbw_magic)) return FG_BAD_DATA;
    if (std::memcmp(header, fbw_magic, 3) == 0)
        return fbw_decompress_stream(header, reader, writer, user);
    status = fill(reader, user, header + sizeof(fbw_magic),
                  sizeof(magic) - sizeof(fbw_magic), got);
    if (status != FG_OK) return status;
    if (got != sizeof(magic) - sizeof(fbw_magic)) return FG_BAD_DATA;
    status = read_magic(header);
    if (status != FG_OK) return status;
    const unsigned version = header[4];
    const unsigned capacity = history_capacity(version);
    std::unique_ptr<byte[]> input(new (std::nothrow) byte[largest_record]);
    std::unique_ptr<byte[]> output(new (std::nothrow) byte[capacity]);
    if (!input || !output) return FG_NO_MEMORY;
    unsigned history = 0;
    while (true) {
        status = fill(reader, user, header, record, got);
        if (status != FG_OK) return status;
        if (got != record) return FG_BAD_DATA;
        const Record info(header, version);
        if (!info.valid(history)) return FG_BAD_DATA;
        status = fill(reader, user, input.get(), info.raw ? info.packed : 1, got);
        if (status != FG_OK) return status;
        if (!info.raw) return got == 0 ? FG_OK : FG_BAD_DATA;
        if (got != info.packed) return FG_BAD_DATA;
        if (!info.linked) history = 0;
        status = decode(input.get(), output.get() + history, info, history);
        if (status != FG_OK) return status;
        status = writer(user, output.get() + history, info.raw);
        if (status != FG_OK) return status;
        history += info.raw;
    }
}
