#define BWT_TILE_LOG 18
#include "joint.h"
#include "bwt_inverse.h"
#include "internal.h"
#include "extreme.h"
#include "parallelism.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace fg {
namespace {
constexpr unsigned block_size = extreme::transform_limit;
// Legacy blocks use at most 64 MiB / 256 KiB. Modern blocks
// use at most 640 MiB / 2 MiB. Avoid scaling stack space by eight.
constexpr unsigned tile_count = block_size / bwt::joint_tile;
static_assert(tile_count >= (64u << 20) / bwt::tile_size);
constexpr unsigned index_stride = 256 << 10;
constexpr unsigned index_count = 255;
constexpr unsigned max_period = 64 << 10;
constexpr unsigned lz_member = ~0u;
constexpr unsigned periodic_member = ~1u;
constexpr unsigned verbatim_member = ~2u;
static_assert(bwt::tile_log == 18 && sizeof(fbw_magic) == 6);

bool read_fbw_header(const byte *header) {
    if (!std::memcmp(header, extreme_magic, sizeof(extreme_magic))) return true;
    if (!std::memcmp(header, fbw_magic, 3) && header[3] == 55 && header[4] == 21)
        return header[5] == 26 || header[5] == 28;
    return std::memcmp(header, fbw_magic, 3) == 0 &&
           (header[3] == 51 || header[3] == 54 || header[3] == fbw_magic[3]) &&
           header[4] == fbw_magic[4] && header[5] == fbw_magic[5];
}

using Buffer = std::vector<byte>;

unsigned get32(const byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

bool read_word(const byte *&input, const byte *end, unsigned &value) {
    if (end - input < 4) return false;
    value = get32(input);
    input += 4;
    return true;
}

void append_word(Buffer &buffer, unsigned value) {
    for (unsigned i = 0; i < 32; i += 8) buffer.push_back(byte(value >> i));
}

unsigned member_stride(unsigned raw) {
    unsigned stride = index_stride;
    while ((raw + stride - 1) / stride > index_count) stride *= 2;
    return stride;
}

fg_status nested_fulgur(const byte *src, unsigned packed, byte *dst, unsigned raw, unsigned version) {
    // FBW members nest only the ordinary FULG format, never another FBW frame.
    if (packed < 4 || std::memcmp(src, magic, 4) != 0) return FG_BAD_DATA;
    if (version >= 54 && (packed < 8 || (src[4] != 7 && src[4] != 49) ||
                          src[5] || src[6] || src[7])) return FG_BAD_DATA;
    size_t written = 0;
    const auto status = fg_decompress(src, packed, dst, raw, &written);
    if (status == FG_NO_SPACE) return FG_BAD_DATA;
    if (status != FG_OK) return status;
    return written == raw ? FG_OK : FG_BAD_DATA;
}

struct Tile {
    const byte *data;
    unsigned packed, raw, integrity;
};

// All three decode stages fully initialize their output before use.
// Avoid touching pages for a declared length before decoding its bytes.
struct Scratch {
    std::unique_ptr<byte[]> bytes;
    unsigned capacity = 0;

    byte *prepare(unsigned size) {
        if (size > capacity) {
            bytes.reset(new byte[size]);
            capacity = size;
        }
        return bytes.get();
    }
};

inline uint64_t link_alloc_bytes(unsigned count) noexcept {
    const uint64_t bytes = uint64_t(count) * sizeof(unsigned);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (bytes >= (32ULL << 20))
        return (bytes + (2ULL << 20) - 1ULL) & ~uint64_t((2ULL << 20) - 1ULL);
#endif
    return bytes;
}

struct LinkBuffer {
    unsigned *ptr = nullptr;
    unsigned capacity = 0;
    bool aligned = false;

    void reset() noexcept {
        if (!ptr) return;
        if (aligned) std::free(ptr);
        else delete[] ptr;
        ptr = nullptr;
        capacity = 0;
        aligned = false;
    }
    unsigned *prepare(unsigned count) {
        if (count <= capacity) return ptr;
        reset();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        const size_t bytes = size_t(count) * sizeof(unsigned);
        if (bytes >= (32u << 20)) {
            void *mem = nullptr;
            const size_t rounded = size_t(link_alloc_bytes(count));
            if (posix_memalign(&mem, 2u << 20, rounded) == 0 && mem) {
                (void)madvise(mem, rounded, MADV_HUGEPAGE);
                ptr = static_cast<unsigned *>(mem);
                capacity = count;
                aligned = true;
                return ptr;
            }
        }
#endif
        ptr = new unsigned[count];
        capacity = count;
        aligned = false;
        return ptr;
    }
    ~LinkBuffer() { reset(); }
    LinkBuffer() = default;
    LinkBuffer(const LinkBuffer &) = delete;
    LinkBuffer &operator=(const LinkBuffer &) = delete;
    LinkBuffer(LinkBuffer &&o) noexcept : ptr(o.ptr), capacity(o.capacity), aligned(o.aligned) {
        o.ptr = nullptr;
        o.capacity = 0;
        o.aligned = false;
    }
    LinkBuffer &operator=(LinkBuffer &&o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            capacity = o.capacity;
            aligned = o.aligned;
            o.ptr = nullptr;
            o.capacity = 0;
            o.aligned = false;
        }
        return *this;
    }
};

struct Workspace {
    Scratch transformed, filtered;
    LinkBuffer links;
    std::array<Tile, tile_count> parts;
};

inline unsigned adler32_parallel(const byte *data, size_t size) {
    const unsigned threads = std::clamp(available_threads(), 1u, 16u);
    if (size < (16u << 20) || threads <= 1u) return adler32(data, size);
    std::array<unsigned, 16> parts{};
    std::array<size_t, 17> off{};
    for (unsigned i = 0; i <= threads; ++i) off[i] = (size * i) / threads;
    bwt::parallel_ranges<16>(threads, threads, [&](unsigned first, unsigned last) {
        for (unsigned i = first; i < last; ++i)
            parts[i] = adler32(data + off[i], off[i + 1] - off[i]);
        return true;
    });
    unsigned acc = parts[0];
    for (unsigned i = 1; i < threads; ++i)
        acc = adler32_combine(acc, parts[i], off[i + 1] - off[i]);
    return acc;
}

fg_status decode_record(const byte *&input, const byte *end, unsigned raw, unsigned primary,
                        byte *output, Workspace &work, unsigned version, bool serial,
                        StreamAccelerator *gpu = nullptr) {
    // A filtered member can advertise hundreds of MiB. Check framing
    // first, then materialize the inverse-filter input only on demand.
    const auto target = [&] {
        return output ? output : work.filtered.prepare(raw);
    };
    if (primary == verbatim_member) {
        unsigned integrity;
        if (!read_word(input, end, integrity) || raw > size_t(end - input)) return FG_BAD_DATA;
        output = target();
        std::memcpy(output, input, raw);
        if (adler32(output, raw) != integrity) return FG_BAD_DATA;
        input += raw;
        return FG_OK;
    }
    if (primary == periodic_member) {
        unsigned period, packed, integrity;
        if (!read_word(input, end, period) || !read_word(input, end, packed) ||
            !read_word(input, end, integrity) || !period ||
            period > std::min(max_period, raw / 2) || !packed || packed > period ||
            (packed < period && packed < 8) || (version >= 55 && 8 + packed > raw) ||
            packed > size_t(end - input)) return FG_BAD_DATA;
        output = target();
        if (packed == period) {
            std::memcpy(output, input, period);
        } else {
            const auto status = nested_fulgur(input, packed, output, period, version);
            if (status != FG_OK) return status;
        }
        for (unsigned at = period; at < raw;) {
            const unsigned count = std::min(at, raw - at);
            std::memcpy(output + at, output, count);
            at += count;
        }
        if (adler32(output, raw) != integrity) return FG_BAD_DATA;
        input += packed;
        return FG_OK;
    }
    if (primary == lz_member) {
        unsigned packed;
        if (!read_word(input, end, packed) || packed < 8 ||
            (version >= 55 ? packed > raw : size_t(packed) > fg_compress_bound(raw)) ||
            packed > size_t(end - input))
            return FG_BAD_DATA;
        const auto status = nested_fulgur(input, packed, target(), raw, version);
        if (status != FG_OK) return status;
        input += packed;
        return FG_OK;
    }

    if (primary > raw || (raw < 16) != (primary == 0)) return FG_BAD_DATA;
    std::array<unsigned, index_count> indexes{};
    indexes[0] = primary;
    const unsigned stride = member_stride(raw);
    const unsigned checkpoints = primary ? (raw - 1) / stride : 0;
    for (unsigned i = 1; i <= checkpoints; ++i)
        if (!read_word(input, end, indexes[i]) || !indexes[i] || indexes[i] > raw)
            return FG_BAD_DATA;

    const unsigned width = version >= 55 ? bwt::joint_tile : bwt::tile_size;
    const unsigned tiles = (raw + width - 1) / width;
    // A v55 or later record, including indexes and tile headers, cannot exceed
    // the verbatim alternative. Four bytes remain for its checksum.
    unsigned body = 4 * checkpoints;
    unsigned coded = 0;
    for (unsigned tile = 0; tile < tiles; ++tile) {
        unsigned packed, integrity;
        const unsigned count = std::min<unsigned>(width, raw - tile * width);
        if (!read_word(input, end, packed) || !read_word(input, end, integrity) ||
            !packed || packed > count || packed > size_t(end - input)) return FG_BAD_DATA;
        body += 8 + packed;
        if (version >= 55 && body > raw + 4) return FG_BAD_DATA;
        coded += packed != count;
        work.parts[tile] = {input, packed, count, integrity ^ primary};
        input += packed;
    }
    byte *transformed = work.transformed.prepare(raw);
    // A software member can have four independent entropy tiles in 1 MiB.
    // Keep the previous per-MiB schedule for cheap stored tiles.
    unsigned workers = std::max(coded, 1 + (raw - 1) / (1u << 20));
    if (serial) workers = 1;
    else if (workers > 1) workers = std::min(workers, available_threads());
    if (raw < (8u << 20)) workers = std::min(workers, 8u);
    // Estimate work by compressed bytes. Starting expensive range
    // streams first keeps a long tail from occupying just one core.
    std::array<unsigned, tile_count> order;
    const bool prioritize = version >= 55 && workers > 1 && tiles > workers;
    if (prioritize) {
        for (unsigned i = 0; i < tiles; ++i) order[i] = i;
        const auto cost = [&](unsigned i) {
            const auto &part = work.parts[i];
            return part.packed == part.raw ? 0u : part.packed;
        };
        std::sort(order.begin(), order.begin() + tiles,
                  [&](unsigned a, unsigned b) { return cost(a) > cost(b); });
    }
    bwt::TileQueue queue;
    std::atomic<bool> exhausted{false};
    const bool decoded = bwt::parallel_ranges<64>(tiles, version >= 55 ? workers : std::min(workers, 16u),
        [&](unsigned, unsigned) {
            std::unique_ptr<bwt::Joint> model;
            for (unsigned job = queue.take(); job < tiles; job = queue.take()) {
                const unsigned tile = prioritize ? order[job] : job;
                byte *dst = transformed + tile * width;
                const auto &part = work.parts[tile];
                if (part.packed == part.raw) std::memcpy(dst, part.data, part.raw);
                else {
                    const bool valid = version >= 55
                        ? bwt::decode_joint(part.data, part.packed, dst, part.raw, exhausted, model)
                        : version == 54
                        ? bwt::decode_tile<false, true>(part.data, part.packed, dst, part.raw)
                        : version == 51 ? bwt::decode_tile<true>(part.data, part.packed, dst, part.raw)
                                               : bwt::decode_tile<false>(part.data, part.packed, dst, part.raw);
                    if (!valid) return false;
                }
                if (adler32(dst, part.raw) != part.integrity) return false;
            }
            return true;
        });
    if (!decoded) return exhausted ? FG_NO_MEMORY : FG_BAD_DATA;
    output = target();
    if (primary) {
        if (gpu && !serial && raw >= (8u << 20)) {
            const auto gst = gpu->fbw_inverse_bwt(transformed, output, raw, indexes.data(), stride);
            if (gst != FG_UNSUPPORTED) return gst;
        }
        // The forward-link builder writes every entry before traversal.
        unsigned *link_data = work.links.prepare(raw + 1);
        if (!bwt::inverse_bwt_sampled(transformed, output, raw, indexes.data(), stride,
                                      link_data)) return FG_BAD_DATA;
    } else {
        std::memcpy(output, transformed, raw);
    }
    return FG_OK;
}

struct Member {
    unsigned raw = 0, primary = 0, integrity = 0, filter = 0, size = 0, version = 0;

    template<class Word>
    fg_status read(const byte *header, Word word) {
        version = header[3];
        if (raw > (1u << header[5])) return FG_BAD_DATA;
        size = raw;
        if (version >= 54) {
            for (auto *field : {&integrity, &filter, &size}) {
                const auto status = word(*field);
                if (status != FG_OK) return status;
            }
            if (!extreme::valid(raw, filter, size, version)) return FG_BAD_DATA;
        }
        return word(primary);
    }

    uint64_t estimated_ram(uint64_t record_bytes = 0ULL) const noexcept {
        return uint64_t(size) + (filter ? uint64_t(size) : 0ULL) +
               (primary && primary < verbatim_member ? link_alloc_bytes(size + 1u) : 0ULL) +
               uint64_t(raw) + record_bytes;
    }

    fg_status check_memlimit(uint64_t record_bytes = 0ULL) const {
        if (const uint64_t limit = fg::decode_memlimit()) {
            const uint64_t need = estimated_ram(record_bytes);
            if (need > limit) {
                fg::set_last_error_detail(
                    FG_NO_MEMORY, 0, 0,
                    "FBW member requires ~%llu MiB RAM, exceeding decode memory limit of %llu MiB",
                    static_cast<unsigned long long>((need + (1ULL << 20) - 1) >> 20),
                    static_cast<unsigned long long>((limit + (1ULL << 20) - 1) >> 20));
                return FG_NO_MEMORY;
            }
        }
        return FG_OK;
    }

    fg_status decode(const byte *&input, const byte *end, byte *output, Workspace &work,
                     bool serial = false, StreamAccelerator *gpu = nullptr) const {
        if (const auto lim = check_memlimit(); lim != FG_OK) return lim;
        auto status = decode_record(input, end, size, primary, filter ? nullptr : output,
                                    work, version, serial, gpu);
        if (status != FG_OK) return status;
        if (filter == extreme::word_table && size > extreme::plain_limit) {
            // The link table can exceed 2 GiB on giant dictionary members. Release it
            // before touching the larger expansion buffer, including on repeated members.
            work.links.reset();
        }
        if (filter && !extreme::restore(work.filtered.bytes.get(), size, output, raw, filter))
            return FG_BAD_DATA;
        if (version >= 54 && adler32_parallel(output, raw) != integrity) return FG_BAD_DATA;
        return FG_OK;
    }
};

struct StreamInput {
    fg_read_fn reader;
    void *user;

    fg_status read(void *dst, size_t size, size_t &got) {
        got = 0;
        while (got < size) {
            size_t count = 0;
            const auto status = reader(user, static_cast<byte *>(dst) + got, size - got, &count);
            if (status != FG_OK) return status;
            if (count > size - got) return FG_IO_ERROR;
            if (!count) break;
            got += count;
        }
        return FG_OK;
    }

    fg_status word(unsigned &value) {
        byte bytes[4];
        size_t got;
        const auto status = read(bytes, sizeof(bytes), got);
        if (status != FG_OK) return status;
        if (got != sizeof(bytes)) return FG_BAD_DATA;
        value = get32(bytes);
        return FG_OK;
    }

    fg_status payload(Buffer *output, unsigned count) {
        if (!output) {
            byte scratch[16384];
            while (count) {
                const auto chunk = std::min<unsigned>(count, sizeof scratch);
                size_t got;
                const auto status = read(scratch, chunk, got);
                if (status != FG_OK) return status;
                if (got != chunk) return FG_BAD_DATA;
                count -= chunk;
            }
            return FG_OK;
        }
        auto &buffer = *output;
        // A truncated large member should not allocate its advertised payload.
        while (count) {
            const auto previous = buffer.size();
            const auto available = buffer.capacity() - previous;
            const auto chunk = std::min<size_t>(count, std::max<size_t>(available, bwt::tile_size));
            const auto required = previous + chunk;
            if (required > buffer.capacity()) {
                const auto limit = fg_compress_bound(block_size) + 8 * (tile_count + index_count);
                buffer.reserve(std::min(limit, std::max(required, 2 * buffer.capacity())));
            }
            buffer.resize(required);
            size_t got;
            const auto status = read(buffer.data() + previous, chunk, got);
            if (status != FG_OK) return status;
            if (got != chunk) return FG_BAD_DATA;
            count -= static_cast<unsigned>(chunk);
        }
        return FG_OK;
    }
};

fg_status stream_field(StreamInput &input, Buffer *buffer, unsigned &value) {
    const auto status = input.word(value);
    if (status != FG_OK) return status;
    if (buffer) append_word(*buffer, value);
    return FG_OK;
}

fg_status read_record(StreamInput &input, Buffer *buffer, unsigned raw, unsigned primary, unsigned version) {
    const unsigned width = version >= 55 ? bwt::joint_tile : bwt::tile_size;
    if (buffer) buffer->clear();
    if (primary == verbatim_member) {
        unsigned integrity;
        auto status = stream_field(input, buffer, integrity);
        if (status != FG_OK) return status;
        return input.payload(buffer, raw);
    }
    if (primary == periodic_member) {
        unsigned period, packed, integrity;
        auto status = stream_field(input, buffer, period);
        if (status != FG_OK) return status;
        status = stream_field(input, buffer, packed);
        if (status != FG_OK) return status;
        status = stream_field(input, buffer, integrity);
        if (status != FG_OK) return status;
        if (!period || period > std::min(max_period, raw / 2) || !packed || packed > period ||
            (packed < period && packed < 8) || (version >= 55 && 8 + packed > raw))
            return FG_BAD_DATA;
        return input.payload(buffer, packed);
    }
    if (primary == lz_member) {
        unsigned packed;
        const auto status = stream_field(input, buffer, packed);
        if (status != FG_OK) return status;
        if (packed < 8 || (version >= 55 ? packed > raw : size_t(packed) > fg_compress_bound(raw))) return FG_BAD_DATA;
        return input.payload(buffer, packed);
    }
    if (primary > raw || (raw < 16) != (primary == 0)) return FG_BAD_DATA;
    const unsigned checkpoints = primary ? (raw - 1) / member_stride(raw) : 0;
    for (unsigned i = 1; i <= checkpoints; ++i) {
        unsigned index;
        const auto status = stream_field(input, buffer, index);
        if (status != FG_OK) return status;
        if (!index || index > raw) return FG_BAD_DATA;
    }
    unsigned body = 4 * checkpoints;
    for (unsigned at = 0; at < raw; at += width) {
        unsigned packed, integrity;
        auto status = stream_field(input, buffer, packed);
        if (status != FG_OK) return status;
        status = stream_field(input, buffer, integrity);
        if (status != FG_OK) return status;
        if (!packed || packed > std::min<unsigned>(width, raw - at)) return FG_BAD_DATA;
        body += 8 + packed;
        if (version >= 55 && body > raw + 4) return FG_BAD_DATA;
        status = input.payload(buffer, packed);
        if (status != FG_OK) return status;
    }
    return FG_OK;
}
// Batch small BWT members or independent, unfiltered LZ chains.
// Large transforms already have internal parallelism.
struct StreamMember : Member {
    Workspace work;
    Buffer record;
    Scratch restored;
    fg_status status;

    void run() { status = restore(true); }

    fg_status restore(bool serial, StreamAccelerator *gpu = nullptr) {
        // A nested FULG stream can also start range workers. Keep
        // parallelism at one level, including on the calling thread.
        struct WorkerScope {
            bool previous = batch_worker;
            ~WorkerScope() { batch_worker = previous; }
        } scope;
        if (serial) batch_worker = true;
        try {
            const byte *cursor = record.data(), *end = cursor + record.size();
            const auto result = decode(cursor, end, restored.prepare(raw), work, serial, gpu);
            return result == FG_OK && cursor != end ? FG_BAD_DATA : result;
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        }
    }
};
} // namespace

fg_status fbw_inspect(const byte *header, fg_read_fn reader, void *user) {
    if (!read_fbw_header(header)) return FG_UNSUPPORTED;
    StreamInput input{reader, user};
    for (;;) {
        Member member;
        auto status = input.word(member.raw);
        if (status != FG_OK || !member.raw) return status;
        status = member.read(header, [&](unsigned &v) { return input.word(v); });
        if (status != FG_OK) return status;
        status = read_record(input, nullptr, member.size, member.primary, member.version);
        if (status != FG_OK) return status;
    }
}

fg_status fbw_decompress(const void *src, size_t size, void *dst, size_t capacity,
                         size_t *written, StreamAccelerator *gpu) {
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if ((!src && size) || (!dst && capacity)) return FG_INVALID_ARGUMENT;
    if (size < sizeof(fbw_magic)) return FG_BAD_DATA;
    const auto *begin = static_cast<const byte *>(src);
    if (!read_fbw_header(begin)) return FG_UNSUPPORTED;
    try {
        const byte *input = begin + sizeof(fbw_magic), *end = begin + size;
        auto *output = static_cast<byte *>(dst);
        size_t offset = 0;
        Workspace work;
        for (;;) {
            Member member;
            auto &raw = member.raw;
            if (!read_word(input, end, raw)) return FG_BAD_DATA;
            if (!raw) {
                if (input != end) return FG_BAD_DATA;
                *written = offset;
                return FG_OK;
            }
            if (member.read(begin, [&](unsigned &v) {
                    return read_word(input, end, v) ? FG_OK : FG_BAD_DATA;
                }) != FG_OK) return FG_BAD_DATA;
            if (raw > capacity - offset) return FG_NO_SPACE;
            const auto status = member.decode(input, end, output + offset, work, false, gpu);
            if (status != FG_OK) return status;
            offset += raw;
        }
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
}

fg_status fbw_decompress_stream(const byte *header, fg_read_fn reader, fg_write_fn writer,
                                void *user, bool pipeline, StreamAccelerator *gpu) {
    if (!read_fbw_header(header)) return FG_UNSUPPORTED;
    try {
        StreamInput input{reader, user};
        std::unique_ptr<std::array<StreamMember, 8>> batch_owner(new std::array<StreamMember, 8>);
        auto &batch = *batch_owner;
        // Deliver the first member without waiting for the rest of a batch.
        bool first_member = true, lz_batch = false;
        // Small inverse transforms use one thread per queued member.
        // Bound read-ahead as well as worker creation by the caller's budget.
        const unsigned batch_limit = pipeline ? std::clamp(available_threads(), 1u, unsigned(batch.size())) : 1u;
        const uint64_t memlim = fg::decode_memlimit();
        unsigned lz_limit = std::min(batch_limit, 3u);
        if (memlim > 0u) {
            if (memlim < (192ULL << 20)) lz_limit = 1u;
            else lz_limit = std::min(lz_limit, std::max(1u, unsigned(memlim / (128ULL << 20))));
        }
        unsigned count = 0, head = 0;
        uint64_t queued_ram = 0u;
        // Jobs finish before batch storage is released, including on
        // early return from either callback. Only the caller writes.
        using Worker = StreamJobWorker<StreamMember, decltype(&StreamMember::run)>;
        std::array<std::optional<Worker>, 3> jobs;
        bool can_start = true;
        const auto publish = [&]() -> fg_status {
            auto &entry = batch[head];
            if (jobs[head]) jobs[head]->wait();
            if (entry.status != FG_OK) return entry.status;
            const uint64_t est = entry.estimated_ram();
            queued_ram = queued_ram > est ? queued_ram - est : 0u;
            --count;
            head = (head + 1) % lz_limit;
            return writer(user, entry.restored.bytes.get(), entry.raw);
        };
        const auto flush = [&]() -> fg_status {
            if (lz_batch) {
                while (count) {
                    const auto result = publish();
                    if (result != FG_OK) return result;
                }
                head = 0;
                queued_ram = 0u;
                return FG_OK;
            }
            if (!count) return FG_OK;
            if (count == 1) {
                batch[0].status = batch[0].restore(false, gpu);
            } else {
                bwt::parallel_ranges(count, count, [&](unsigned first, unsigned end) {
                    for (unsigned i = first; i < end; ++i)
                        batch[i].status = batch[i].restore(true, nullptr);
                    return true;
                });
            }
            // Report failures in archive order, including errors before a
            // malformed or unreadable following member.
            for (unsigned i = 0; i < count; ++i) {
                auto &entry = batch[i];
                if (entry.status != FG_OK) return entry.status;
                const auto status = writer(user, entry.restored.bytes.get(), entry.raw);
                if (status != FG_OK) return status;
            }
            count = 0;
            queued_ram = 0u;
            return FG_OK;
        };
        for (;;) {
            Member member;
            auto &raw = member.raw;
            auto &primary = member.primary;
            auto status = input.word(raw);
            if (status == FG_OK && raw)
                status = member.read(header, [&](unsigned &v) { return input.word(v); });
            const bool ready = pipeline && !first_member && status == FG_OK && raw >= bwt::tile_size;
            const bool lz = ready && primary == lz_member && !member.filter && lz_limit > 1;
            const bool eligible = lz || (ready && raw <= (1u << 20) && primary && primary <= raw);
            first_member = false;
            const uint64_t member_ram = (status == FG_OK && raw) ? member.estimated_ram(uint64_t(member.size)) : 0u;
            const bool exceeds_batch_budget =
                memlim > 0u && count > 0u && member_ram > 0u &&
                (member_ram > memlim || queued_ram > memlim - member_ram);
            if (!eligible || lz != lz_batch || exceeds_batch_budget) {
                const auto pending = flush();
                if (pending != FG_OK) return pending;
            }
            if (lz != lz_batch) {
                // Never retain a full BWT link table alongside multiple
                // large record buffers. Reuse slot zero for the next member.
                batch[0].work = Workspace{};
                for (unsigned i = 1; i < batch.size(); ++i) batch[i] = StreamMember{};
                lz_batch = lz;
            }
            if (status != FG_OK) return status;
            if (!raw) {
                byte extra;
                size_t got;
                status = input.read(&extra, 1, got);
                if (status != FG_OK) return status;
                return got == 0 ? FG_OK : FG_BAD_DATA;
            }
            const unsigned slot = lz ? (head + count) % lz_limit : count;
            auto &entry = batch[slot];
            static_cast<Member &>(entry) = member;
            status = member.check_memlimit(uint64_t(member.size));
            if (status == FG_OK) {
                try {
                    status = read_record(input, &entry.record, member.size, primary, member.version);
                    if (status == FG_OK)
                        status = member.check_memlimit(entry.record.capacity());
                } catch (const std::bad_alloc &) {
                    // Pending members still precede this failure in archive order.
                    status = FG_NO_MEMORY;
                }
            }
            if (status != FG_OK) {
                const auto pending = flush();
                return pending == FG_OK ? status : pending;
            }
            // With no inverse filter the stored bytes are the output. Both
            // Extreme checksums cover those same bytes. Validate before delivery.
            if (primary == verbatim_member && !member.filter) {
                const byte *output = entry.record.data() + 4;
                const auto checksum = get32(entry.record.data());
                if ((member.version >= 54 && checksum != member.integrity) ||
                    adler32(output, raw) != checksum) return FG_BAD_DATA;
                status = writer(user, output, raw);
            } else if (lz) {
                auto &job = jobs[slot];
                if (!job && can_start) can_start = start_stream_worker(job, &StreamMember::run);
                if (job) job->submit(entry);
                else entry.run();
                queued_ram += member_ram;
                if (++count == lz_limit) status = publish();
            } else {
                ++count;
                queued_ram += member_ram;
                if (!eligible || count == batch_limit ||
                    (memlim > 0u && queued_ram >= memlim))
                    status = flush();
            }
            if (status != FG_OK) return status;
        }
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
}
} // namespace fg
