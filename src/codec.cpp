#include "internal.h"
#include "hybrid.h"
#include "parallelism.h"
#include "adaptive.h"
#include "cpu_encoder.h"
#include "cpu_group.h"
#include "stream_checksum.h"
#include "v16_cpu_decoder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef FG_CUDA
static constexpr unsigned max_buffer_queues = 4;

namespace fg { struct GpuBufferPool; }

struct GpuPeerDeleter {
    void operator()(GpuEncoder *encoder) const { fg::gpu_destroy(encoder); }
};
#endif

struct fg_encoder {
    fg_preset preset;
    fg::CpuEncoder *cpu = nullptr;
    std::unique_ptr<fg::byte[]> stream_in{}, stream_out{};
    size_t stream_in_capacity = 0, stream_out_capacity = 0;
    fg::BatchPool batch_pool{};
#ifdef FG_CUDA
    GpuEncoder *gpu = nullptr;
#ifdef FG_BENCHMARK
    bool measuring = false;
#endif
    fg::byte *stream_upload = nullptr;
    bool stream_registered = false;
    std::array<std::unique_ptr<GpuEncoder, GpuPeerDeleter>, 7> buffer_peers{};
    std::unique_ptr<fg::GpuBufferPool> buffer_pool{};
#endif
};

namespace fg {
struct StreamDecodeBank;
void destroy_stream_bank(StreamDecodeBank *bank) noexcept;
void trim_stream_decode_cache() noexcept;
}

struct StreamBankDeleter {
    void operator()(fg::StreamDecodeBank *bank) const noexcept { fg::destroy_stream_bank(bank); }
};

struct fg_decoder {
    fg::BatchPool batch_pool{};
    std::unique_ptr<fg::StreamDecodeBank, StreamBankDeleter> stream_bank{};
};

namespace fg {
static unsigned get32(const byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

static unsigned get16(const byte *p) { return unsigned(p[0]) | unsigned(p[1]) << 8; }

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

static bool striped_version(unsigned version) {
    return version == striped_rans_version || version == run_version || v16::is_v16_like(version);
}

static bool adaptive_version(unsigned version) {
    return version == 35 || version == 36 || version == 49 || version == 50;
}

static fg_status read_magic(const byte *src) {
    if (std::memcmp(src, magic, 4) != 0) return FG_BAD_DATA;
    const auto version = get32(src + 4);
    return (version >= 1 && version <= 7) || version == contextual_group_version ||
           striped_version(version) ||
           adaptive_version(version)
           ? FG_OK : FG_UNSUPPORTED;
}

static unsigned record_capacity(unsigned version, unsigned flags) {
    if (v16::is_v16_like(version)) {
        constexpr unsigned flags_v7_nonlink = entropy_flag | repeat_flag | split_flag | slot_flag |
                                              short_repeat_flag | adaptive_flag | rep0_literal_flag;
        if ((flags & (shared_rans_flag | direct_rans_flag | structured_entropy_flag)) ||
            !(flags & flags_v7_nonlink))
            return largest_record;
        return max_tile;
    }
    if (version == contextual_group_version || striped_version(version)) {
        if (version == contextual_group_version && (flags & group_codec::flag)) return max_tile;
        constexpr unsigned flags_v7 = entropy_flag | linked_flag | repeat_flag | split_flag | slot_flag |
                                      short_repeat_flag | adaptive_flag | rep0_literal_flag;
        if ((flags & (direct_rans_flag | structured_entropy_flag)) || !(flags & flags_v7))
            return largest_record;
        return max_tile;
    }
    if (!(flags & repeat_flag)) return max_tile;
    if (version == 35 || version == 49) return 1u << 17;
    return version == 36 || version == 50 ? largest_record : max_tile;
}

static unsigned history_capacity(unsigned version) {
    if (adaptive_version(version)) return adaptive_history_size;
    if (version >= 5) return group_size;
    return version >= 3 ? legacy_group_size : max_tile;
}

struct Record {
    unsigned raw, packed, checksum;
    unsigned history_limit, record_limit;
    bool entropy, linked, split, slots, adaptive, short_repeats, rep0_literal, repeats, repeat_list;
    bool direct_rans, structured_entropy, shared_rans, shared_tables, context_group, independent_literals, large_record, is_v16, is_v17, is_v18, is_v19;
    Record(const byte *header, unsigned version)
        : raw(get32(header)), packed(get32(header + 4)), checksum(get32(header + 8)),
          history_limit(history_capacity(version)),
          record_limit(record_capacity(version, packed)),
          entropy(version >= 2 && (packed & entropy_flag) != 0),
          linked(version >= 3 && (packed & linked_flag) != 0),
          split(version >= 4 && (packed & split_flag) != 0),
          slots(version >= 7 && (packed & slot_flag) != 0),
          adaptive(adaptive_version(version) && (packed & adaptive_flag) != 0),
          short_repeats((version == 49 || version == 50) && (packed & short_repeat_flag) != 0),
          rep0_literal((version == 49 || version == 50) && (packed & rep0_literal_flag) != 0),
          repeats(version >= 4 && (packed & repeat_flag) != 0),
          repeat_list(version >= 6 && repeats),
          direct_rans((version == contextual_group_version || striped_version(version)) &&
                      (packed & direct_rans_flag)),
          structured_entropy((version == contextual_group_version || striped_version(version)) &&
                             (packed & structured_entropy_flag)),
          shared_rans(striped_version(version) && (packed & shared_rans_flag)),
          shared_tables(striped_version(version) && (packed & shared_rans_install_flag)),
          context_group(version == contextual_group_version && (packed & group_codec::flag)),
          independent_literals(version == run_version),
          large_record((version == contextual_group_version || striped_version(version)) &&
                       raw > max_tile),
          is_v16(v16::is_v16_like(version)),
          is_v17(v16::is_v17(version)),
          is_v18(v16::is_v18(version)),
          is_v19(v16::is_v19(version)) {
        if (entropy) packed &= ~entropy_flag;
        if (linked) packed &= ~linked_flag;
        if (split) packed &= ~split_flag;
        if (slots) packed &= ~slot_flag;
        if (adaptive) packed &= ~adaptive_flag;
        if (short_repeats) packed &= ~short_repeat_flag;
        if (rep0_literal) packed &= ~rep0_literal_flag;
        if (repeats) packed &= ~repeat_flag;
        if (direct_rans) packed &= ~direct_rans_flag;
        if (structured_entropy) packed &= ~structured_entropy_flag;
        if (shared_rans) packed &= ~shared_rans_flag;
        if (shared_tables) packed &= ~shared_rans_install_flag;
        if (context_group) packed &= ~group_codec::flag;
    }
    bool valid(unsigned history) const {
        if (context_group)
            return raw != 0 && raw <= group_codec::max_raw && packed != 0 &&
                   packed <= group_codec::max_payload && history <= history_limit &&
                   raw <= history_limit - history && !entropy && !linked && !split && !slots &&
                   !adaptive && !short_repeats && !rep0_literal && !repeats &&
                   !direct_rans && !structured_entropy;
        if (shared_rans || shared_tables) {
            if (is_v16) {
                const unsigned max_overhead = shared_tables
                    ? (is_v18 ? v16::v18_max_table_bytes : v16::max_table_bytes)
                    : (is_v17 ? (v16::sb_header_bytes + v16::sb_tiles * v16::tile_dir_bytes) : 0u);
                return shared_rans && raw != 0 && raw <= v16::sb_bytes && packed >= v16::sb_header_bytes &&
                       (max_overhead ? packed <= raw + max_overhead : packed < raw) &&
                       !entropy && !split && !slots && !adaptive && !short_repeats && !rep0_literal &&
                       !repeats && !direct_rans && !structured_entropy &&
                       (!linked || (history != 0 && raw <= history_limit - history));
            }
            return shared_rans && raw <= max_tile && raw > 4 && packed >= 4 &&
                   (shared_tables ? packed <= raw + shared_rans_max_tables : packed < raw) &&
                   !entropy && !split && !slots && !adaptive && !short_repeats && !rep0_literal &&
                   !repeats && !direct_rans && !structured_entropy &&
                   (!linked || (history != 0 && raw <= history_limit - history));
        }
        if (direct_rans || structured_entropy)
            return direct_rans != structured_entropy && raw <= record_limit && packed != 0 && packed < raw &&
                   !entropy && !linked && !split && !slots && !adaptive &&
                   !short_repeats && !rep0_literal && !repeats;
        if (raw == 0)
            return packed == 0 && checksum == 0 && !entropy && !linked && !split && !slots &&
                   !adaptive && !short_repeats && !rep0_literal && !repeats;
        if (large_record)
            return raw <= record_limit && packed == raw &&
                   !entropy && (!linked || (is_v16 && history != 0 && raw <= history_limit - history)) &&
                   !split && !slots && !adaptive && !short_repeats &&
                   !rep0_literal && !repeats;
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
    std::unique_ptr<AdaptiveModel> model_owner(new (std::nothrow) AdaptiveModel);
    if (!model_owner) return false;
    AdaptiveModel &model = *model_owner;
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


struct Rans12Lane {
    const byte *next, *end;
    byte *output, *limit;
    unsigned state;

    bool step(const unsigned (&table)[ans12_scale]) {
        const unsigned entry = table[state & (ans12_scale - 1)];
        *output++ = byte(entry);
        state = (((entry >> 8) & (ans12_scale - 1)) + 1u) * (state >> ans12_bits) + (entry >> 20);
        while (state < ans12_lower) {
            if (next == end) return false;
            state = (state << 8) | *next++;
        }
        return true;
    }
};

constexpr unsigned replay_limit = 65536;
constexpr size_t replay_capacity = 1u << 24;
// Only shared records produce descriptors. The output offset is strictly
// below replay_capacity, and the longest match fits in a single tile.
static_assert(group_size < (1u << 24) && max_tile < (1u << 16));
struct DeferredCopy {
    uint64_t offset : 24;
    uint64_t distance : 24;
    uint64_t length : 16;
};
static_assert(sizeof(DeferredCopy) == 8);

class SharedRansGroup {
    struct Tables {
        unsigned entry[shared_rans_models][ans12_scale];
    };
    std::unique_ptr<Tables> tables_;
    unsigned remaining_ = 0, present_ = 0;

    static bool read_table(const byte *&src, const byte *endp, bool bitmap, unsigned *table) {
        unsigned total = 0;
        const auto read_frequency = [&](unsigned symbol) {
            unsigned frequency;
            if (!varint(src, endp, frequency, ans12_scale - total) || !frequency) return false;
            const unsigned entry = symbol | ((frequency - 1u) << 8);
            for (unsigned i = 0; i < frequency; ++i) table[total + i] = entry | (i << 20);
            total += frequency;
            return true;
        };
        if (bitmap) {
            constexpr unsigned bitmap_bytes = 32;
            if (endp - src < bitmap_bytes) return false;
            const byte *const flags = src;
            src += bitmap_bytes;
            for (unsigned symbol = 0; symbol < 256; ++symbol)
                if ((flags[symbol >> 3] & (1u << (symbol & 7u))) && !read_frequency(symbol)) return false;
        } else {
            if (src == endp) return false;
            const unsigned count = unsigned(*src++) + 1u;
            unsigned previous = 0;
            for (unsigned i = 0; i < count; ++i) {
                if (src == endp) return false;
                const unsigned symbol = *src++;
                if ((i && symbol <= previous) || !read_frequency(symbol)) return false;
                previous = symbol;
            }
        }
        return total == ans12_scale;
    }

    fg_status install(const byte *&src, const byte *endp) {
        if (endp - src < shared_rans_group_header) return FG_BAD_DATA;
        const unsigned span = *src++, present = *src++, bitmap = *src++;
        constexpr unsigned allowed = (1u << shared_rans_models) - 1u;
        if (!span || span > shared_rans_group_records || !present ||
            (present & ~allowed) || (bitmap & ~present)) return FG_BAD_DATA;
        if (!tables_) {
            tables_.reset(new (std::nothrow) Tables);
            if (!tables_) return FG_NO_MEMORY;
        }
        for (unsigned model = 0; model < shared_rans_models; ++model) {
            const unsigned bit = 1u << model;
            if ((present & bit) && !read_table(src, endp, (bitmap & bit) != 0, tables_->entry[model]))
                return FG_BAD_DATA;
        }
        remaining_ = span;
        present_ = present;
        return FG_OK;
    }

public:
    bool valid(const Record &info) const {
        if (remaining_ != 0) return info.raw && info.linked && !info.shared_tables;
        return !info.shared_rans || info.shared_tables;
    }

    void finish_record() {
        if (remaining_) --remaining_;
    }

    bool complete() const { return remaining_ == 0; }

    template<typename Observer>
    fg_status decode(const byte *src, byte *dst, const Record &info, unsigned history, Observer observer,
                     DeferredCopy *copies = nullptr, unsigned *count = nullptr, unsigned base = 0) {
        constexpr unsigned stripes = shared_rans_stripes;
        const byte *const endp = src + info.packed;
        if (info.shared_tables) {
            const auto status = install(src, endp);
            if (status != FG_OK) return status;
        }
        constexpr unsigned header = 2u * (stripes - 1u);
        const auto size = endp - src;
        if (size < header + 4u * stripes || size >= info.raw) return FG_BAD_DATA;
        const byte *stripe = src + header;
        struct Stripe {
            const byte *next, *end;
        };
        Stripe lanes[stripes];
        unsigned states[stripes];
        for (unsigned i = 0; i < stripes; ++i) {
            const unsigned available = unsigned(endp - stripe);
            const unsigned length = i + 1u == stripes ? available :
                unsigned(src[2u * i]) | (unsigned(src[2u * i + 1u]) << 8u);
            if (length < 4u || length > available) return FG_BAD_DATA;
            const unsigned initial = get32(stripe);
            if (initial < ans12_lower || initial >= (ans12_lower << 8)) return FG_BAD_DATA;
            lanes[i] = {stripe + 4, stripe + length};
            states[i] = initial;
            stripe += length;
        }
        // Rotate only the states. The front always belongs to ordinal % stripes.
        // Every stripe must finish at the same lower bound, in any rotation.
        static_assert(stripes == 4);
        unsigned first = states[0], second = states[1], third = states[2], last = states[3];
        unsigned ordinal = 0;
        const auto read_symbol = [&](unsigned model, byte *symbol) {
            if (!(present_ & (1u << model))) return false;
            auto &lane = lanes[ordinal++ % stripes];
            const unsigned entry = tables_->entry[model][first & (ans12_scale - 1)];
            *symbol = byte(entry);
            const unsigned state = (((entry >> 8) & (ans12_scale - 1)) + 1u) *
                                   (first >> ans12_bits) + (entry >> 20);
            // A normalized state divided by at most 4096 needs at most two bytes.
            // Read ahead only inside the stripe. At the tail the exact remaining
            // length is also the maximum legal refill.
            static_assert(ans12_bits <= 16);
            const unsigned count = unsigned(state < ans12_lower) +
                                   unsigned(state < (ans12_lower >> 8));
            first = second;
            second = third;
            third = last;
            const auto *p = lane.next;
            if (lane.end - p >= 2) {
                const unsigned suffix = (unsigned(p[0]) << 8) | p[1];
                last = unsigned(((uint64_t(state) << 16) | suffix) >> (16 - count * 8));
            } else {
                if (count > unsigned(lane.end - p)) return false;
                last = count ? (state << 8) | *p : state;
            }
            lane.next += count;
            return true;
        };
        const auto read_field = [&](unsigned model, unsigned limit, unsigned &value) {
            value = 0;
            for (unsigned shift = 0; shift <= 21; shift += 7) {
                byte symbol;
                if (!read_symbol(model, &symbol)) return false;
                value |= unsigned(symbol & 127u) << shift;
                if (!(symbol & 128u)) return value <= limit && (shift == 0 || symbol != 0);
            }
            return false;
        };

        unsigned out = 0;
        recent_distances recent;
        while (out < info.raw) {
            unsigned literals;
            if (!read_field(4, info.raw - out, literals)) return FG_BAD_DATA;
            observer.control(0, literals);
            const unsigned begin = out;
            for (unsigned n = 0; n < literals; ++n, ++out) {
                const unsigned context = info.independent_literals && out == begin ? 2u :
                                         out ? dst[out - 1u] >> 6 : 0u;
                if (!read_symbol(context, dst + out)) return FG_BAD_DATA;
            }
            observer.literals(dst, begin, literals, history);
            if (out == info.raw) break;

            unsigned length, code;
            if (info.raw - out < 4 || !read_field(5, info.raw - out - 4u, length) ||
                !read_field(6, info.history_limit + 2u, code)) return FG_BAD_DATA;
            observer.control(1, length);
            observer.control(2, code);
            const unsigned distance = recent.resolve(code);
            if (!distance || distance > history + out) return FG_BAD_DATA;
            observer.matched(distance);
            recent.use(distance);
            length += 4;
            if (copies) {
                if (*count == replay_limit) return FG_NO_SPACE;
                copies[(*count)++] = {base + out, distance, length};
            } else copy_match(dst, out, distance, length);
            out += length;
        }
        for (const auto &lane : lanes)
            if (lane.next != lane.end) return FG_BAD_DATA;
        if (first != ans12_lower || second != ans12_lower ||
            third != ans12_lower || last != ans12_lower) return FG_BAD_DATA;
        if (!copies && adler32(dst, info.raw) != info.checksum) return FG_BAD_DATA;
        observer.record_end(true, false);
        return FG_OK;
    }
};

template<unsigned Stride>
static bool decode_direct_lanes(Rans12Lane (&lanes)[direct_rans_max_lanes], unsigned lanes_count,
                                const unsigned (&tables)[4][ans12_scale], unsigned raw) {
    const unsigned common = (raw / Stride) / lanes_count;
    for (unsigned lane = 0; lane < lanes_count; lane += 4) {
        auto &a = lanes[lane], &b = lanes[lane + 1], &c = lanes[lane + 2], &d = lanes[lane + 3];
        for (unsigned i = 0; i < common; ++i) {
            for (unsigned k = 0; k < Stride; ++k) {
                const bool ok_a = a.step(tables[k]);
                const bool ok_b = b.step(tables[k]);
                const bool ok_c = c.step(tables[k]);
                const bool ok_d = d.step(tables[k]);
                if (!(ok_a && ok_b && ok_c && ok_d)) return false;
            }
        }
    }
    for (unsigned lane = 0; lane < lanes_count; ++lane) {
        auto &cursor = lanes[lane];
        if (size_t(cursor.limit - cursor.output) >= Stride) {
            for (unsigned k = 0; k < Stride; ++k)
                if (!cursor.step(tables[k])) return false;
        }
        if (lane + 1 == lanes_count) {
            for (unsigned k = 0; cursor.output < cursor.limit; ++k)
                if (k >= Stride || !cursor.step(tables[k])) return false;
        }
        if (cursor.output != cursor.limit || cursor.state != ans12_lower ||
            cursor.next != cursor.end)
            return false;
    }
    return true;
}

template<unsigned Stride>
static bool decode_interleaved_group(uint32_t (&states)[direct_rans_warp_lanes],
                                     const byte *wp, const byte *wp_end,
                                     const unsigned (&tables)[4][ans12_scale],
                                     byte *out, unsigned len) {
    const unsigned full_stripes = len >> 5;
    const unsigned tail = len & 31u;
    auto step_safe = [&](uint32_t &s, const unsigned (&table)[ans12_scale], byte &dst_byte) -> bool {
        const unsigned entry = table[s & (ans12_scale - 1u)];
        dst_byte = byte(entry);
        s = (((entry >> 8) & (ans12_scale - 1u)) + 1u) * (s >> ans12_bits) + (entry >> 20);
        if (s < ans16_lower) {
            if (wp == wp_end) return false;
            s = (s << 16) | get16(wp);
            wp += 2;
        }
        return true;
    };

    for (unsigned st = 0; st < full_stripes; ++st, out += 32) {
        if (size_t(wp_end - wp) >= 64u) {
            for (unsigned l = 0; l < 32u; l += 4u) {
                uint32_t s0 = states[l], s1 = states[l + 1u];
                uint32_t s2 = states[l + 2u], s3 = states[l + 3u];
                const unsigned e0 = tables[0][s0 & (ans12_scale - 1u)];
                const unsigned e1 = tables[Stride > 1 ? 1 : 0][s1 & (ans12_scale - 1u)];
                const unsigned e2 = tables[Stride > 2 ? 2 : 0][s2 & (ans12_scale - 1u)];
                const unsigned e3 = tables[Stride > 2 ? 3 : Stride > 1 ? 1 : 0][s3 & (ans12_scale - 1u)];
                out[l] = byte(e0);
                out[l + 1u] = byte(e1);
                out[l + 2u] = byte(e2);
                out[l + 3u] = byte(e3);
                s0 = (((e0 >> 8) & (ans12_scale - 1u)) + 1u) * (s0 >> ans12_bits) + (e0 >> 20);
                s1 = (((e1 >> 8) & (ans12_scale - 1u)) + 1u) * (s1 >> ans12_bits) + (e1 >> 20);
                s2 = (((e2 >> 8) & (ans12_scale - 1u)) + 1u) * (s2 >> ans12_bits) + (e2 >> 20);
                s3 = (((e3 >> 8) & (ans12_scale - 1u)) + 1u) * (s3 >> ans12_bits) + (e3 >> 20);
                // At least 64 bytes remain, so even unconditional word loads
                // for all 32 lanes are safe. Consume only the required words.
                const unsigned n0 = s0 < ans16_lower;
                s0 = (s0 << (16u * n0)) | (get16(wp) & (0u - n0));
                wp += size_t(n0) * 2u;
                const unsigned n1 = s1 < ans16_lower;
                s1 = (s1 << (16u * n1)) | (get16(wp) & (0u - n1));
                wp += size_t(n1) * 2u;
                const unsigned n2 = s2 < ans16_lower;
                s2 = (s2 << (16u * n2)) | (get16(wp) & (0u - n2));
                wp += size_t(n2) * 2u;
                const unsigned n3 = s3 < ans16_lower;
                s3 = (s3 << (16u * n3)) | (get16(wp) & (0u - n3));
                wp += size_t(n3) * 2u;
                states[l] = s0;
                states[l + 1u] = s1;
                states[l + 2u] = s2;
                states[l + 3u] = s3;
            }
        } else {
            for (unsigned l = 0; l < 32u; ++l) {
                if (!step_safe(states[l], tables[l & (Stride - 1u)], out[l])) return false;
            }
        }
    }
    for (unsigned l = 0; l < tail; ++l) {
        if (!step_safe(states[l], tables[l & (Stride - 1u)], out[l])) return false;
    }
    if (wp != wp_end) return false;
    for (unsigned l = 0; l < 32u; ++l) {
        if (states[l] != ans16_lower) return false;
    }
    return true;
}

static bool decode_interleaved_group_mod3(uint32_t (&states)[direct_rans_warp_lanes],
                                          const byte *wp, const byte *wp_end,
                                          const unsigned (&tables)[4][ans12_scale],
                                          byte *out, unsigned first, unsigned len) {
    const unsigned full_stripes = len >> 5;
    const unsigned tail = len & 31u;
    auto step_safe = [&](uint32_t &s, const unsigned (&table)[ans12_scale], byte &dst_byte) -> bool {
        const unsigned entry = table[s & (ans12_scale - 1u)];
        dst_byte = byte(entry);
        s = (((entry >> 8) & (ans12_scale - 1u)) + 1u) * (s >> ans12_bits) + (entry >> 20);
        if (s < ans16_lower) {
            if (wp == wp_end) return false;
            s = (s << 16) | get16(wp);
            wp += 2;
        }
        return true;
    };
    unsigned base_pos = first;
    for (unsigned st = 0; st < full_stripes; ++st, out += 32, base_pos += 32) {
        unsigned m = base_pos % 3u;
        if (size_t(wp_end - wp) >= 64u) {
            for (unsigned l = 0; l < 32u; ++l) {
                uint32_t s = states[l];
                const unsigned e = tables[m][s & (ans12_scale - 1u)];
                out[l] = byte(e);
                s = (((e >> 8) & (ans12_scale - 1u)) + 1u) * (s >> ans12_bits) + (e >> 20);
                const unsigned need = s < ans16_lower;
                s = (s << (16u * need)) | (get16(wp) & (0u - need));
                wp += size_t(need) * 2u;
                states[l] = s;
                if (++m == 3u) m = 0u;
            }
        } else {
            for (unsigned l = 0; l < 32u; ++l) {
                if (!step_safe(states[l], tables[m], out[l])) return false;
                if (++m == 3u) m = 0u;
            }
        }
    }
    unsigned m = base_pos % 3u;
    for (unsigned l = 0; l < tail; ++l) {
        if (!step_safe(states[l], tables[m], out[l])) return false;
        if (++m == 3u) m = 0u;
    }
    if (wp != wp_end) return false;
    for (unsigned l = 0; l < 32u; ++l) {
        if (states[l] != ans16_lower) return false;
    }
    return true;
}

static bool decode_wppe_rans(const byte *src, unsigned packed, byte *dst, unsigned raw) {
    if (packed < 4u) return false;
    const byte mode = src[0];
    const unsigned tr = mode & 3u;
    const unsigned models = 1u + ((mode >> 2) & 3u);
    const unsigned groups_log = (mode >> 4) & 3u;
    const unsigned groups = 1u << groups_log;
    const bool has_bypass = (mode & 0x40u) != 0u;
    const unsigned P = unsigned(src[1]) + 1u;
    if (tr == 3u || P < 2u || P > v16::wppe_max_period || groups > direct_rans_max_groups)
        return false;
    const unsigned prefix = tr ? P : 0u;
    if (raw < prefix + P) return false;
    const unsigned rows = (raw - prefix) / P;
    const unsigned tail = (raw - prefix) % P;

    const byte *p = src + 2;
    const byte *const endp = src + packed;
    const unsigned bits = (!has_bypass && models == 1u) ? 0u
                        : (has_bypass && models == 1u) ? 1u
                        : ((!has_bypass) || models <= 3u) ? 2u : 4u;
    const unsigned map_bytes = (bits * P + 7u) / 8u;
    const unsigned rem_bits = (bits * P) % 8u;
    if (size_t(endp - p) < map_bytes) return false;
    if (rem_bits && (p[map_bytes - 1u] >> rem_bits) != 0u) return false;

    uint8_t coded_col[v16::wppe_max_period];
    uint8_t coded_model[v16::wppe_max_period];
    uint8_t byp_col[v16::wppe_max_period];
    unsigned coded_cols = 0u, byp_cols = 0u, used_mask = 0u;
    for (unsigned c = 0u; c < P; ++c) {
        unsigned id = 1u;
        if (bits) {
            const unsigned val = (p[(c * bits) >> 3] >> ((c * bits) & 7u)) & ((1u << bits) - 1u);
            id = has_bypass ? val : (val + 1u);
        }
        if (id > models) return false;
        if (id == 0u) {
            byp_col[byp_cols++] = uint8_t(c);
        } else {
            coded_col[coded_cols] = uint8_t(c);
            coded_model[coded_cols] = uint8_t(id - 1u);
            ++coded_cols;
            used_mask |= 1u << (id - 1u);
        }
    }
    if ((byp_cols != 0u) != has_bypass || coded_cols == 0u || used_mask != ((1u << models) - 1u))
        return false;
    p += map_bytes;

    struct WppeTables { unsigned t[4][ans12_scale]; };
    std::unique_ptr<WppeTables> tables_owner(new (std::nothrow) WppeTables);
    if (!tables_owner) return false;
    auto &tables = tables_owner->t;
    for (unsigned m = 0u; m < models; ++m) {
        if (p == endp) return false;
        const byte tag = *p++;
        if (tag == 0u) {
            if (p == endp) return false;
            const unsigned sym = *p++;
            for (unsigned slot = 0u; slot < ans12_scale; ++slot)
                tables[m][slot] = sym | ((ans12_scale - 1u) << 8) | (slot << 20);
        } else if (tag == 1u || tag == 2u) {
            const byte *bitmap = nullptr;
            if (tag == 2u) {
                if (endp - p < 32) return false;
                bitmap = p;
                p += 32;
            }
            unsigned total = 0u;
            for (unsigned i = 0u; i < 256u; ++i) {
                unsigned f = 0u;
                if (tag == 1u || (bitmap[i >> 3] & (1u << (i & 7u)))) {
                    if (!varint(p, endp, f, ans12_scale) || f > ans12_scale - total ||
                        (tag == 2u && f == 0u))
                        return false;
                }
                for (unsigned off = 0u; off < f; ++off)
                    tables[m][total + off] = i | ((f - 1u) << 8) | (off << 20);
                total += f;
            }
            if (total != ans12_scale) return false;
        } else {
            return false;
        }
    }

    if (size_t(endp - p) < size_t(groups) * 2u) return false;
    const byte *counts = p;
    p += size_t(groups) * 2u;
    const size_t plain_bytes = size_t(prefix) + size_t(rows) * byp_cols + size_t(tail);
    if (size_t(endp - p) < plain_bytes) return false;
    const byte *plain_prefix = p;
    const byte *plain_byp = p + prefix;
    const byte *plain_tail = plain_byp + size_t(rows) * byp_cols;
    p += plain_bytes;

    size_t total_group_bytes = 0u;
    for (unsigned g = 0u; g < groups; ++g)
        total_group_bytes += direct_rans_warp_lanes * 4u + size_t(get16(counts + 2u * g)) * 2u;
    if (total_group_bytes != size_t(endp - p)) return false;

    if (prefix) std::memcpy(dst, plain_prefix, prefix);
    if (tail) std::memcpy(dst + prefix + rows * P, plain_tail, tail);
    if (byp_cols) {
        const byte *bp = plain_byp;
        for (unsigned r = 0u; r < rows; ++r) {
            byte *row_dst = dst + prefix + r * P;
            for (unsigned b = 0u; b < byp_cols; ++b) row_dst[byp_col[b]] = *bp++;
        }
    }

    const unsigned total_coded = rows * coded_cols;
    const unsigned blocks32 = total_coded >> 5;
    for (unsigned g = 0u; g < groups; ++g) {
        const unsigned word_count = get16(counts + 2u * g);
        const size_t group_bytes = direct_rans_warp_lanes * 4u + size_t(word_count) * 2u;
        uint32_t states[direct_rans_warp_lanes];
        for (unsigned l = 0u; l < direct_rans_warp_lanes; ++l) {
            states[l] = get32(p + 4u * l);
            if (states[l] < ans16_lower) return false;
        }
        const byte *wp = p + direct_rans_warp_lanes * 4u;
        const byte *const wp_end = p + group_bytes;
        p += group_bytes;

        const unsigned first = (g * blocks32 / groups) * 32u;
        const unsigned last = (g + 1u == groups) ? total_coded : ((g + 1u) * blocks32 / groups) * 32u;
        unsigned row = first / coded_cols;
        unsigned ci = first % coded_cols;
        for (unsigned i = first; i < last; i += direct_rans_warp_lanes) {
            const unsigned chunk = std::min(direct_rans_warp_lanes, last - i);
            for (unsigned l = 0u; l < chunk; ++l) {
                const unsigned m = coded_model[ci];
                const unsigned e = tables[m][states[l] & (ans12_scale - 1u)];
                const unsigned sym = e & 255u;
                const unsigned f = ((e >> 8) & (ans12_scale - 1u)) + 1u;
                states[l] = f * (states[l] >> ans12_bits) + (e >> 20);
                if (states[l] < ans16_lower) {
                    if (size_t(wp_end - wp) < 2u) return false;
                    states[l] = (states[l] << 16) | get16(wp);
                    wp += 2;
                }
                dst[prefix + row * P + coded_col[ci]] = byte(sym);
                if (++ci == coded_cols) { ci = 0u; ++row; }
            }
        }
        if (wp != wp_end) return false;
        for (unsigned l = 0u; l < direct_rans_warp_lanes; ++l)
            if (states[l] != ans16_lower) return false;
    }

    if (tr == 1u) {
        if (byp_cols == 0u) {
            const unsigned xend = prefix + rows * P;
            for (unsigned i = P; i < xend; ++i) dst[i] = byte(dst[i] + dst[i - P]);
        } else {
            for (unsigned r = 0u; r < rows; ++r) {
                byte *cur = dst + prefix + r * P;
                const byte *prev = cur - P;
                for (unsigned ci = 0u; ci < coded_cols; ++ci) {
                    const unsigned c = coded_col[ci];
                    cur[c] = byte(cur[c] + prev[c]);
                }
            }
        }
    } else if (tr == 2u) {
        if (byp_cols == 0u) {
            const unsigned xend = prefix + rows * P;
            for (unsigned i = P; i < xend; ++i) dst[i] ^= dst[i - P];
        } else {
            for (unsigned r = 0u; r < rows; ++r) {
                byte *cur = dst + prefix + r * P;
                const byte *prev = cur - P;
                for (unsigned ci = 0u; ci < coded_cols; ++ci) {
                    const unsigned c = coded_col[ci];
                    cur[c] ^= prev[c];
                }
            }
        }
    }
    return true;
}

static bool decode_direct_rans(const byte *src, unsigned packed, byte *dst, unsigned raw,
                               bool is_v16 = false, bool is_v17 = false) {
    if (packed < 2) return false;
    const byte mode = src[0];
    if (is_v17 && (mode & v16::wppe_flag)) return decode_wppe_rans(src, packed, dst, raw);
    const unsigned transform = mode & 7u;
    const unsigned lane_log = (mode >> 3) & 3u;
    const bool interleaved = (mode & direct_rans_interleaved_flag) != 0u;
    if (transform > (is_v16 && interleaved ? 7u : 6u) || (mode >> 6) != 0u || (!interleaved && lane_log > 1u))
        return false;
    const unsigned models = (transform == 0u || transform == 6u) ? 1u
                          : (transform == 1u || transform == 3u) ? 2u
                          : (transform == 7u) ? 3u : 4u;
    if (raw < models) return false;
    const byte *p = src + 1;
    const byte *const endp = src + packed;
    struct DirectTables { unsigned t[4][ans12_scale]; };
    std::unique_ptr<DirectTables> tables_owner(new (std::nothrow) DirectTables);
    if (!tables_owner) return false;
    auto &tables = tables_owner->t;
    for (unsigned m = 0; m < models; ++m) {
        if (p == endp) return false;
        const byte tag = *p++;
        if (tag == 0u) {
            if (p == endp) return false;
            const unsigned sym = *p++;
            for (unsigned slot = 0; slot < ans12_scale; ++slot)
                tables[m][slot] = sym | ((ans12_scale - 1u) << 8) | (slot << 20);
        } else if (tag == 1u || tag == 2u) {
            const byte *bitmap = nullptr;
            if (tag == 2u) {
                if (endp - p < 32) return false;
                bitmap = p;
                p += 32;
            }
            unsigned total = 0;
            for (unsigned i = 0; i < 256; ++i) {
                unsigned f = 0;
                if (tag == 1u || (bitmap[i >> 3] & (1u << (i & 7u)))) {
                    if (!varint(p, endp, f, ans12_scale) || f > ans12_scale - total ||
                        (tag == 2u && f == 0))
                        return false;
                }
                for (unsigned off = 0; off < f; ++off)
                    tables[m][total + off] = i | ((f - 1u) << 8) | (off << 20);
                total += f;
            }
            if (total != ans12_scale) return false;
        } else {
            return false;
        }
    }
    if (interleaved) {
        const unsigned groups = 1u << lane_log;
        if (size_t(endp - p) < size_t(groups) * 2u) return false;
        const byte *counts = p;
        p += groups * 2u;
        size_t total_group_bytes = 0;
        for (unsigned g = 0; g < groups; ++g)
            total_group_bytes += direct_rans_warp_lanes * 4u + size_t(get16(counts + 2u * g)) * 2u;
        if (total_group_bytes != size_t(endp - p)) return false;
        const unsigned blocks32 = raw >> 5;
        for (unsigned g = 0; g < groups; ++g) {
            const unsigned word_count = get16(counts + 2u * g);
            const size_t group_bytes = direct_rans_warp_lanes * 4u + size_t(word_count) * 2u;
            uint32_t states[direct_rans_warp_lanes];
            for (unsigned l = 0; l < direct_rans_warp_lanes; ++l) {
                states[l] = get32(p + 4u * l);
                if (states[l] < ans16_lower) return false;
            }
            const byte *wp = p + direct_rans_warp_lanes * 4u;
            const byte *const wp_end = p + group_bytes;
            p += group_bytes;
            const unsigned first = (g * blocks32 / groups) * 32u;
            const unsigned last = (g + 1u == groups) ? raw : ((g + 1u) * blocks32 / groups) * 32u;
            const bool ok =
                models == 1u ? decode_interleaved_group<1>(states, wp, wp_end, tables, dst + first, last - first)
              : models == 2u ? decode_interleaved_group<2>(states, wp, wp_end, tables, dst + first, last - first)
              : models == 3u ? decode_interleaved_group_mod3(states, wp, wp_end, tables, dst + first, first, last - first)
                             : decode_interleaved_group<4>(states, wp, wp_end, tables, dst + first, last - first);
            if (!ok) return false;
        }
    } else {
        const unsigned lanes_count = lane_log ? 32u : 16u;
        if (unsigned(endp - p) < lanes_count * 2u) return false;
        const byte *sizes = p;
        p += lanes_count * 2u;
        Rans12Lane lanes[direct_rans_max_lanes];
        const unsigned elems = raw / models;
        for (unsigned l = 0; l < lanes_count; ++l) {
            const unsigned count = get16(sizes + 2u * l);
            if (count < 4u || count > unsigned(endp - p)) return false;
            const unsigned state = get32(p);
            if (state < ans12_lower || state >= (ans12_lower << 8)) return false;
            const unsigned first = (l * elems / lanes_count) * models;
            const unsigned last = (l + 1u == lanes_count) ? raw : ((l + 1u) * elems / lanes_count) * models;
            lanes[l] = {p + 4, p + count, dst + first, dst + last, state};
            p += count;
        }
        if (p != endp) return false;
        const bool ok = models == 1u ? decode_direct_lanes<1>(lanes, lanes_count, tables, raw)
                      : models == 2u ? decode_direct_lanes<2>(lanes, lanes_count, tables, raw)
                                     : decode_direct_lanes<4>(lanes, lanes_count, tables, raw);
        if (!ok) return false;
    }
    if (transform == 6u) {
        for (unsigned i = 1; i < raw; ++i) dst[i] = byte(dst[i] + dst[i - 1]);
    } else if (transform == 3u) {
        for (unsigned i = 2; i < raw; ++i) dst[i] = byte(dst[i] + dst[i - 2]);
    } else if (transform == 4u) {
        for (unsigned i = 4; i < raw; ++i) dst[i] = byte(dst[i] + dst[i - 4]);
    } else if (transform == 5u) {
        for (unsigned i = 4; i < raw; ++i) dst[i] ^= dst[i - 4];
    } else if (transform == 7u) {
        for (unsigned i = 3; i < raw; ++i) dst[i] = byte(dst[i] + dst[i - 3]);
        for (unsigned i = 0; i + 2 < raw; i += 3) {
            const unsigned g = dst[i + 1];
            dst[i] = byte(dst[i] + g);
            dst[i + 2] = byte(dst[i + 2] + g);
        }
    }
    return true;
}

static uint64_t load_sppe_word(const byte *p) {
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    uint64_t word;
    std::memcpy(&word, p, sizeof(word));
    return word;
#else
    return uint64_t(get32(p)) | (uint64_t(get32(p + 4)) << 32);
#endif
}

struct SppeBitReader {
    const byte *start = nullptr;
    const byte *ptr = nullptr;
    const byte *end = nullptr;
    unsigned bit_off = 0; // always in 0..7

    void init(const byte *s, const byte *e) {
        start = ptr = s;
        end = e;
        bit_off = 0;
    }

    inline bool can_fast4() const { return size_t(end - ptr) >= 8u; }

    inline void decode4_fast(const uint16_t (&table)[sppe_lut_size], byte *out) {
        uint64_t w = load_sppe_word(ptr) >> bit_off; // >= 57 valid bits, 4 symbols <= 44 bits
        const unsigned e0 = table[w & (sppe_lut_size - 1u)];
        const unsigned l0 = e0 >> 8;
        out[0] = byte(e0);
        w >>= l0;
        const unsigned e1 = table[w & (sppe_lut_size - 1u)];
        const unsigned l1 = e1 >> 8;
        out[1] = byte(e1);
        w >>= l1;
        const unsigned e2 = table[w & (sppe_lut_size - 1u)];
        const unsigned l2 = e2 >> 8;
        out[2] = byte(e2);
        w >>= l2;
        const unsigned e3 = table[w & (sppe_lut_size - 1u)];
        const unsigned l3 = e3 >> 8;
        out[3] = byte(e3);
        const unsigned total = bit_off + l0 + l1 + l2 + l3;
        ptr += total >> 3;
        bit_off = total & 7u;
    }

    inline bool decode_sym(const uint16_t (&table)[sppe_lut_size], byte &out) {
        uint64_t w = 0;
        const size_t rem = size_t(end - ptr);
        if (rem >= 8u) {
            w = load_sppe_word(ptr) >> bit_off;
            const unsigned entry = table[w & (sppe_lut_size - 1u)];
            const unsigned len = entry >> 8;
            out = byte(entry);
            const unsigned total = bit_off + len;
            ptr += total >> 3;
            bit_off = total & 7u;
            return true;
        }
        if (rem == 0u) return false;
        for (size_t i = 0u; i < rem; ++i) w |= uint64_t(ptr[i]) << (i * 8u);
        const unsigned avail = unsigned(rem * 8u) - bit_off;
        w >>= bit_off;
        const unsigned entry = table[w & (sppe_lut_size - 1u)];
        const unsigned len = entry >> 8;
        if (len > avail) return false;
        out = byte(entry);
        const unsigned total = bit_off + len;
        ptr += total >> 3;
        bit_off = total & 7u;
        return true;
    }

    bool verify_end() const {
        const size_t total_bytes = size_t(end - start);
        if (ptr > end) return false;
        const size_t consumed_bits = size_t(ptr - start) * 8u + bit_off;
        if (((consumed_bits + 7u) >> 3) != total_bytes) return false;
        const unsigned rem = unsigned(consumed_bits & 7u);
        if (rem != 0u && (end[-1] >> rem) != 0u) return false;
        return true;
    }
};

static bool decode_structured_entropy(const byte *src, unsigned packed, byte *dst, unsigned raw) {
    if (packed < 2u) return false;
    const byte mode = src[0];
    const unsigned transform = mode & 3u;
    const unsigned models_m1 = (mode >> 2) & 7u;
    const unsigned stream_log = (mode >> 5) & 3u;
    const bool has_bypass = (mode >> 7) != 0u;
    if (transform > 2u || models_m1 >= sppe_max_models) return false;
    const unsigned num_models = models_m1 + 1u;
    const unsigned G = 1u << stream_log;
    const unsigned P = unsigned(src[1]) + 1u;
    const unsigned prefix = (transform == 0u) ? 0u : P;
    if (raw < prefix + P) return false;
    const unsigned rows = (raw - prefix) / P;
    const unsigned tail = (raw - prefix) - rows * P;

    const byte *p = src + 2;
    const byte *const endp = src + packed;

    byte pos_map[sppe_max_period];
    if (num_models == 1u && !has_bypass) {
        std::memset(pos_map, 1, P);
    } else if (num_models == 1u) {
        const unsigned map_bytes = (P + 7u) >> 3;
        if (size_t(endp - p) < map_bytes) return false;
        if ((P & 7u) != 0u && (p[map_bytes - 1u] >> (P & 7u)) != 0u) return false;
        for (unsigned j = 0u; j < P; ++j)
            pos_map[j] = byte((p[j >> 3] >> (j & 7u)) & 1u);
        p += map_bytes;
    } else if (num_models <= 3u) {
        const unsigned map_bytes = (P + 3u) >> 2;
        if (size_t(endp - p) < map_bytes) return false;
        if ((P & 3u) != 0u && (p[map_bytes - 1u] >> ((P & 3u) * 2u)) != 0u) return false;
        for (unsigned j = 0u; j < P; ++j)
            pos_map[j] = byte((p[j >> 2] >> ((j & 3u) * 2u)) & 3u);
        p += map_bytes;
    } else {
        const unsigned map_bytes = (P + 1u) >> 1;
        if (size_t(endp - p) < map_bytes) return false;
        if ((P & 1u) != 0u && (p[map_bytes - 1u] >> 4) != 0u) return false;
        for (unsigned j = 0u; j < P; ++j)
            pos_map[j] = byte((p[j >> 1] >> ((j & 1u) * 4u)) & 15u);
        p += map_bytes;
    }

    unsigned used_mask = 0u;
    unsigned bypass_cols = 0u;
    for (unsigned j = 0u; j < P; ++j) {
        const unsigned cid = pos_map[j];
        if (cid > num_models) return false;
        if (cid == 0u) ++bypass_cols;
        else used_mask |= (1u << cid);
    }
    if ((bypass_cols != 0u) != has_bypass) return false;
    if (used_mask != (((1u << num_models) - 1u) << 1)) return false;

    bool is_const[sppe_max_models]{};
    byte const_sym[sppe_max_models]{};
    uint16_t lut[sppe_max_models][sppe_lut_size];
    for (unsigned m = 0u; m < num_models; ++m) {
        if (p == endp) return false;
        const byte tag = *p++;
        if (tag == 0u) {
            if (p == endp) return false;
            is_const[m] = true;
            const_sym[m] = *p++;
            continue;
        }
        byte lens[256]{};
        unsigned nonzero = 0u;
        if (tag == 1u) {
            if (size_t(endp - p) < 128u) return false;
            for (unsigned i = 0u; i < 128u; ++i) {
                const unsigned b = p[i];
                const unsigned l0 = b & 15u, l1 = b >> 4;
                if (l0 > sppe_max_code_bits || l1 > sppe_max_code_bits) return false;
                lens[2u * i] = byte(l0);
                lens[2u * i + 1u] = byte(l1);
                nonzero += (l0 != 0u) + (l1 != 0u);
            }
            p += 128u;
        } else if (tag == 2u) {
            if (size_t(endp - p) < 32u) return false;
            const byte *const bitmap = p;
            p += 32u;
            unsigned syms[256];
            for (unsigned s = 0u; s < 256u; ++s)
                if (bitmap[s >> 3] & (1u << (s & 7u))) syms[nonzero++] = s;
            if (nonzero < 2u) return false;
            const unsigned nib_bytes = (nonzero + 1u) >> 1;
            if (size_t(endp - p) < nib_bytes) return false;
            if ((nonzero & 1u) != 0u && (p[nib_bytes - 1u] >> 4) != 0u) return false;
            for (unsigned i = 0u; i < nonzero; ++i) {
                const unsigned l = (p[i >> 1] >> ((i & 1u) * 4u)) & 15u;
                if (l == 0u || l > sppe_max_code_bits) return false;
                lens[syms[i]] = byte(l);
            }
            p += nib_bytes;
        } else if (tag == 3u) {
            if (p == endp) return false;
            const unsigned cnt_m1 = *p++;
            if (cnt_m1 < 1u || cnt_m1 > 63u) return false;
            const unsigned cnt = cnt_m1 + 1u;
            const unsigned nib_bytes = (cnt + 1u) >> 1;
            if (size_t(endp - p) < size_t(cnt) + nib_bytes) return false;
            const byte *const syms = p;
            p += cnt;
            for (unsigned i = 1u; i < cnt; ++i)
                if (syms[i] <= syms[i - 1u]) return false;
            if ((cnt & 1u) != 0u && (p[nib_bytes - 1u] >> 4) != 0u) return false;
            for (unsigned i = 0u; i < cnt; ++i) {
                const unsigned l = (p[i >> 1] >> ((i & 1u) * 4u)) & 15u;
                if (l == 0u || l > sppe_max_code_bits) return false;
                lens[syms[i]] = byte(l);
            }
            p += nib_bytes;
            nonzero = cnt;
        } else {
            return false;
        }
        if (nonzero < 2u) return false;
        unsigned bl_count[sppe_max_code_bits + 1]{};
        for (unsigned s = 0u; s < 256u; ++s)
            if (lens[s]) ++bl_count[lens[s]];
        unsigned kraft = 0u;
        for (unsigned l = 1u; l <= sppe_max_code_bits; ++l)
            kraft += bl_count[l] << (sppe_max_code_bits - l);
        if (kraft != sppe_lut_size) return false;
        unsigned next_code[sppe_max_code_bits + 1]{};
        unsigned code = 0u;
        for (unsigned l = 1u; l <= sppe_max_code_bits; ++l) {
            code = (code + bl_count[l - 1u]) << 1;
            next_code[l] = code;
        }
        for (unsigned s = 0u; s < 256u; ++s) {
            const unsigned l = lens[s];
            if (!l) continue;
            const unsigned rev = reverse_code_bits(next_code[l]++, l);
            const uint16_t entry = uint16_t((l << 8) | s);
            const unsigned step = 1u << l;
            for (unsigned slot = rev; slot < sppe_lut_size; slot += step)
                lut[m][slot] = entry;
        }
    }

    unsigned coded_cols = 0u;
    for (unsigned j = 0u; j < P; ++j)
        if (pos_map[j] != 0u && !is_const[pos_map[j] - 1u]) ++coded_cols;

    unsigned stream_len[sppe_max_streams]{};
    if (coded_cols == 0u) {
        if (stream_log != 0u) return false;
    } else {
        if (size_t(endp - p) < size_t(G) * 4u) return false;
        for (unsigned g = 0u; g < G; ++g)
            stream_len[g] = get32(p + 4u * g);
        p += size_t(G) * 4u;
    }

    const size_t body_raw_bytes = size_t(rows) * bypass_cols;
    const size_t raw_sec_bytes = size_t(prefix) + body_raw_bytes + size_t(tail);
    if (size_t(endp - p) < raw_sec_bytes) return false;
    const byte *const raw_sec = p;
    p += raw_sec_bytes;

    const byte *stream_ptr[sppe_max_streams]{};
    const byte *stream_end[sppe_max_streams]{};
    if (coded_cols == 0u) {
        if (p != endp) return false;
    } else {
        for (unsigned g = 0u; g < G; ++g) {
            if (stream_len[g] > size_t(endp - p)) return false;
            stream_ptr[g] = p;
            p += stream_len[g];
            stream_end[g] = p;
        }
        if (p != endp) return false;
    }

    if (prefix) std::memcpy(dst, raw_sec, prefix);
    if (tail) std::memcpy(dst + prefix + rows * P, raw_sec + prefix + body_raw_bytes, tail);
    const byte *const bypass_base = raw_sec + prefix;

    // Build compact run-list over [0..P-1]: kind 0=bypass, 1=const, 2=coded.
    struct SppeRun {
        byte kind;
        byte param; // const_sym if kind==1, model_idx if kind==2
        uint16_t len;
    };
    SppeRun runs[sppe_max_period];
    unsigned num_runs = 0u;
    for (unsigned j = 0u; j < P;) {
        const unsigned cid = pos_map[j];
        byte kind = 0u, param = 0u;
        if (cid == 0u) {
            kind = 0u;
        } else if (is_const[cid - 1u]) {
            kind = 1u;
            param = const_sym[cid - 1u];
        } else {
            kind = 2u;
            param = byte(cid - 1u);
        }
        unsigned end_j = j + 1u;
        while (end_j < P) {
            const unsigned ncid = pos_map[end_j];
            byte nkind = 0u, nparam = 0u;
            if (ncid == 0u) nkind = 0u;
            else if (is_const[ncid - 1u]) { nkind = 1u; nparam = const_sym[ncid - 1u]; }
            else { nkind = 2u; nparam = byte(ncid - 1u); }
            if (nkind != kind || nparam != param) break;
            ++end_j;
        }
        runs[num_runs++] = {kind, param, uint16_t(end_j - j)};
        j = end_j;
    }

    if (coded_cols == 0u) {
        if (num_runs == 1u && runs[0].kind == 1u) {
            const size_t body_bytes = size_t(rows) * P;
            if (transform == 0u) {
                std::memset(dst + prefix, runs[0].param, body_bytes);
                return true;
            }
            if ((transform == 1u || transform == 2u) && runs[0].param == 0u) {
                const size_t total = size_t(prefix) + body_bytes;
                if (P == 1u) {
                    std::memset(dst + 1u, dst[0], body_bytes);
                } else {
                    size_t filled = P;
                    while (filled < total) {
                        const size_t step = std::min(filled, total - filled);
                        std::memcpy(dst + filled, dst, step);
                        filled += step;
                    }
                }
                return true;
            }
        }
        const byte *bp = bypass_base;
        byte *out = dst + prefix;
        for (unsigned r = 0u; r < rows; ++r) {
            for (unsigned ri = 0u; ri < num_runs; ++ri) {
                const unsigned rl = runs[ri].len;
                if (runs[ri].kind == 0u) {
                    std::memcpy(out, bp, rl);
                    bp += rl;
                } else {
                    std::memset(out, runs[ri].param, rl);
                }
                out += rl;
            }
        }
    } else {
        auto decode_one_chunk = [&](unsigned g) -> bool {
            const unsigned r0 = (g * rows) / G;
            const unsigned r1 = ((g + 1u) * rows) / G;
            if (r0 == r1) return stream_len[g] == 0u;
            SppeBitReader br;
            br.init(stream_ptr[g], stream_end[g]);
            const byte *bp = bypass_base + size_t(r0) * bypass_cols;
            byte *out = dst + prefix + size_t(r0) * P;
            for (unsigned r = r0; r < r1; ++r) {
                for (unsigned ri = 0u; ri < num_runs; ++ri) {
                    const auto &run = runs[ri];
                    const unsigned rl = run.len;
                    if (run.kind == 0u) {
                        std::memcpy(out, bp, rl);
                        bp += rl;
                        out += rl;
                    } else if (run.kind == 1u) {
                        std::memset(out, run.param, rl);
                        out += rl;
                    } else {
                        const auto &tab = lut[run.param];
                        unsigned k = 0u;
                        while (k + 4u <= rl && br.can_fast4()) {
                            br.decode4_fast(tab, out + k);
                            k += 4u;
                        }
                        for (; k < rl; ++k) {
                            if (!br.decode_sym(tab, out[k])) return false;
                        }
                        out += rl;
                    }
                }
            }
            return br.verify_end();
        };

        if (G >= 4u && rows >= G * 2u) {
            // 4-way interleaved chunk decode for ILP across 4 independent bitstreams.
            for (unsigned gbase = 0u; gbase < G; gbase += 4u) {
                SppeBitReader br[4];
                const byte *bp[4];
                byte *out[4];
                unsigned r_cur[4], r_end[4];
                unsigned common = ~0u;
                for (unsigned q = 0u; q < 4u; ++q) {
                    const unsigned g = gbase + q;
                    r_cur[q] = (g * rows) / G;
                    r_end[q] = ((g + 1u) * rows) / G;
                    common = std::min(common, r_end[q] - r_cur[q]);
                    br[q].init(stream_ptr[g], stream_end[g]);
                    bp[q] = bypass_base + size_t(r_cur[q]) * bypass_cols;
                    out[q] = dst + prefix + size_t(r_cur[q]) * P;
                }
                // Rows have no padding between them. With a single coded
                // run, decode across row boundaries directly into each span.
                if (num_runs == 1u) {
                    const auto &tab = lut[runs[0].param];
                    unsigned left = common * P;
                    while (left >= 4u && br[0].can_fast4() && br[1].can_fast4() &&
                           br[2].can_fast4() && br[3].can_fast4()) {
                        for (unsigned q = 0; q < 4; ++q) {
                            br[q].decode4_fast(tab, out[q]);
                            out[q] += 4;
                        }
                        left -= 4;
                    }
                    for (unsigned q = 0; q < 4; ++q) {
                        const unsigned remaining = left + (r_end[q] - r_cur[q] - common) * P;
                        for (unsigned k = 0; k < remaining; ++k)
                            if (!br[q].decode_sym(tab, out[q][k])) return false;
                        if (!br[q].verify_end()) return false;
                    }
                    continue;
                }
                for (unsigned step = 0u; step < common; ++step) {
                    for (unsigned ri = 0u; ri < num_runs; ++ri) {
                        const auto &run = runs[ri];
                        const unsigned rl = run.len;
                        if (run.kind == 0u) {
                            for (unsigned q = 0u; q < 4u; ++q) {
                                std::memcpy(out[q], bp[q], rl);
                                bp[q] += rl;
                                out[q] += rl;
                            }
                        } else if (run.kind == 1u) {
                            for (unsigned q = 0u; q < 4u; ++q) {
                                std::memset(out[q], run.param, rl);
                                out[q] += rl;
                            }
                        } else {
                            const auto &tab = lut[run.param];
                            unsigned k = 0u;
                            while (k + 4u <= rl &&
                                   br[0].can_fast4() && br[1].can_fast4() &&
                                   br[2].can_fast4() && br[3].can_fast4()) {
                                br[0].decode4_fast(tab, out[0] + k);
                                br[1].decode4_fast(tab, out[1] + k);
                                br[2].decode4_fast(tab, out[2] + k);
                                br[3].decode4_fast(tab, out[3] + k);
                                k += 4u;
                            }
                            for (; k < rl; ++k) {
                                if (!(br[0].decode_sym(tab, out[0][k]) &&
                                      br[1].decode_sym(tab, out[1][k]) &&
                                      br[2].decode_sym(tab, out[2][k]) &&
                                      br[3].decode_sym(tab, out[3][k])))
                                    return false;
                            }
                            for (unsigned q = 0u; q < 4u; ++q) out[q] += rl;
                        }
                    }
                }
                for (unsigned q = 0u; q < 4u; ++q) {
                    for (unsigned r = r_cur[q] + common; r < r_end[q]; ++r) {
                        for (unsigned ri = 0u; ri < num_runs; ++ri) {
                            const auto &run = runs[ri];
                            const unsigned rl = run.len;
                            if (run.kind == 0u) {
                                std::memcpy(out[q], bp[q], rl);
                                bp[q] += rl;
                                out[q] += rl;
                            } else if (run.kind == 1u) {
                                std::memset(out[q], run.param, rl);
                                out[q] += rl;
                            } else {
                                const auto &tab = lut[run.param];
                                for (unsigned k = 0u; k < rl; ++k)
                                    if (!br[q].decode_sym(tab, out[q][k])) return false;
                                out[q] += rl;
                            }
                        }
                    }
                    if (!br[q].verify_end()) return false;
                }
            }
        } else {
            for (unsigned g = 0u; g < G; ++g)
                if (!decode_one_chunk(g)) return false;
        }
    }

    if (transform == 1u) {
        const unsigned xend = prefix + rows * P;
        for (unsigned i = P; i < xend; ++i) dst[i] = byte(dst[i] + dst[i - P]);
    } else if (transform == 2u) {
        const unsigned xend = prefix + rows * P;
        for (unsigned i = P; i < xend; ++i) dst[i] ^= dst[i - P];
    }
    return true;
}

template<typename Observer = ignore_literals>
static fg_status decode(const byte *src, byte *dst, const Record &info, unsigned history,
                        Observer observer = {}) {
    const unsigned raw = info.raw;
    if (info.context_group) {
        if (!group_codec::decode(src, info.packed, dst, raw, history, info.checksum))
            return FG_BAD_DATA;
        observer.literals(dst, 0, raw, history);
        observer.record_end(true, false);
        return FG_OK;
    }
    if (info.structured_entropy || info.direct_rans) {
        const bool decoded = info.structured_entropy ? decode_structured_entropy(src, info.packed, dst, raw)
                                                     : decode_direct_rans(src, info.packed, dst, raw, info.is_v16, info.is_v17);
        if (!decoded || adler32(dst, raw) != info.checksum) return FG_BAD_DATA;
        observer.literals(dst, 0, raw, history);
        observer.record_end(true, false);
        return FG_OK;
    }
    if (info.adaptive) {
        if (!decode_adaptive(src, info.packed, dst, raw, history, info, observer) ||
            adler32(dst, raw) != info.checksum) return FG_BAD_DATA;
        observer.record_end(true, false);
        return FG_OK;
    }
    unsigned packed = info.packed;
    unsigned split_literals = 0;
    std::unique_ptr<byte[]> decoded_owner;
    std::unique_ptr<SideReader> sides_owner;
    if (info.entropy) {
        decoded_owner.reset(new (std::nothrow) byte[65535]);
        sides_owner.reset(new (std::nothrow) SideReader);
        if (!decoded_owner || !sides_owner) return FG_NO_MEMORY;
        unsigned count = raw;
        if (!decode_entropy(src, packed, decoded_owner.get(), count, info, split_literals, *sides_owner))
            return FG_BAD_DATA;
        src = decoded_owner.get();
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
            if (info.slots) return control != literal_end && sides_owner->field(*--control, limit, val);
            if (info.split) return varint(control, literal_end, val, limit, true);
            return varint(src, endp, val, limit);
        };
        unsigned out = 0, previous_distance = 0;
        recent_distances recent;
        const unsigned code_limit = info.history_limit + (info.repeat_list ? 2 : 0);
        const auto runs = [&](auto linked) {
            // A rounded literal copy needs 128 bytes, a rounded
            // match at most 144. Fall back at either record boundary.
            while (endp - src >= 133 && raw - out >= 272 && *src < 128) {
                const unsigned n = *src;
                const byte *fields = src + 1 + n;
                const unsigned len = fields[0] + 4u;
                const unsigned lo = fields[1], hi = fields[2];
                const unsigned wide = lo >> 7;
                unsigned width = 2 + wide;
                unsigned dist = (lo & 127u) + ((hi << 7) & (0u - wide));
                unsigned invalid = wide & unsigned(hi - 1u >= 127u);
                if constexpr (decltype(linked)::value) {
                    const unsigned third = wide & (hi >> 7);
                    const unsigned top = fields[3];
                    // A third byte replaces the continuation bit already
                    // included in dist (worth 1 << 14). Zero is invalid.
                    dist += (((top - 1u) << 14) & (0u - third));
                    invalid = (wide & unsigned(hi == 0)) | (third & unsigned(top - 1u >= 127u));
                    width += third;
                }
                if (invalid | unsigned(len > 131) | unsigned(dist < 16) |
                    unsigned(dist > history + out + n)) break;
                observer.control(0, n);
                std::memcpy(dst + out, src + 1, 16);
                for (unsigned i = 16; i < n; i += 16)
                    std::memcpy(dst + out + i, src + 1 + i, 16);
                observer.literals(dst, out, n, history);
                observer.control(1, len - 4);
                observer.control(2, dist);
                observer.matched(dist);
                out += n;
                // Even when the full match overlaps, distance >= 16
                // keeps each individual copy disjoint and ordered.
                std::memcpy(dst + out, dst + out - dist, 16);
                for (unsigned i = 16; i < len; i += 16)
                    std::memcpy(dst + out + i, dst + out + i - dist, 16);
                out += len;
                src = fields + width;
            }
        };
        while (out < raw) {
            if (!info.split && !info.repeats) {
                if (history) runs(std::true_type{});
                else runs(std::false_type{});
            }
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
        if (src != literal_end || (info.split && control != literal_end) ||
            (sides_owner && sides_owner->remaining))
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

template<class Encoder>
struct StreamEncodeTask {
    Encoder *encoder;

    StreamEncodeTask(Encoder *encoder) : encoder(encoder) {}

    template<class Buffer>
    void operator()(Buffer &job) const { job.encode(encoder); }
};

template<class Encoder, class Buffer>
using StreamWorkerFor = StreamJobWorker<Buffer, StreamEncodeTask<Encoder>>;

static const byte *encoding_magic(const fg_encoder &encoder) {
    if (encoder.preset == FG_EXTREME) return extreme_magic;
    if (encoder.preset == FG_HIGH) return encoder.cpu ? magic_v10 : v16::magic_v19;
    if (!encoder.cpu && encoder.preset == FG_FAST) return v16::magic_v17;
    return magic;
}

#ifdef FG_CUDA
struct StreamBuffer {
    explicit StreamBuffer(unsigned chunk, bool borrow, byte *pinned = nullptr,
                          bool share_staging = false,
                          std::unique_ptr<byte[]> prefilled = nullptr)
        : capacity(chunk + (chunk / min_tile) * record),
          owned_input(pinned ? nullptr : (prefilled ? std::move(prefilled)
                                                    : std::unique_ptr<byte[]>(new (std::nothrow) byte[chunk]))),
          input(pinned ? pinned : owned_input.get()),
          owned_output(borrow ? nullptr : new (std::nothrow) byte[capacity]),
          output(owned_output.get()), shared_staging(share_staging ? pinned : nullptr) {}

    const unsigned capacity;
    std::unique_ptr<byte[]> owned_input;
    byte *input;
    std::unique_ptr<byte[]> owned_output;
    const byte *output;
    byte *shared_staging;
    size_t size = 0;
    unsigned packed = 0;
    fg_status status = FG_OK;

    bool ready(bool borrow) const { return input && (borrow || owned_output); }

    void encode(GpuEncoder *encoder) {
        status = gpu_compress(encoder, input, unsigned(size), owned_output.get(), capacity,
                              &packed, owned_output ? nullptr : &output, shared_staging);
    }
};

using StreamWorker = StreamWorkerFor<GpuEncoder, StreamBuffer>;

struct GpuBufferBatch {
    const byte *input = nullptr;
    const byte *output = nullptr;
    unsigned size = 0;
    unsigned packed = 0;
    fg_status status = FG_OK;
    bool compact_raw = false;

    void encode(GpuEncoder *encoder) noexcept try {
        constexpr unsigned capacity = batch + (batch / min_tile) * record;
        status = gpu_compress(encoder, input, size, nullptr, capacity, &packed, &output, nullptr,
                              compact_raw);
    } catch (const std::bad_alloc &) {
        status = FG_NO_MEMORY;
    } catch (...) {
        status = FG_GPU_ERROR;
    }

    fg_status publish(byte *dst, size_t capacity, size_t &written) const {
        if (!compact_raw) {
            if (packed > capacity) return FG_NO_SPACE;
            std::memcpy(dst, output, packed);
            written = packed;
            return FG_OK;
        }
        // GPU Fast supplies checksummed record headers. Raw payloads can
        // come straight from the immutable input instead of crossing PCIe.
        unsigned cursor = 0, run = 0;
        size_t offset = 0;
        for (unsigned start = 0; start < size;) {
            const unsigned raw = std::min(size - start, max_tile);
            if (packed - cursor < record || get32(output + cursor) != raw)
                return FG_BAD_DATA;
            const unsigned field = get32(output + cursor + 4u);
            const unsigned payload = field & ~repeat_flag;
            cursor += record;
            if (field == raw) {
                const unsigned chunk = cursor - run;
                if (chunk + raw > capacity - offset) return FG_NO_SPACE;
                std::memcpy(dst + offset, output + run, chunk);
                std::memcpy(dst + offset + chunk, input + start, raw);
                offset += chunk + raw;
                run = cursor;
            } else {
                if (payload > packed - cursor) return FG_BAD_DATA;
                cursor += payload;
            }
            start += raw;
        }
        if (cursor != packed) return FG_BAD_DATA;
        if (cursor - run > capacity - offset) return FG_NO_SPACE;
        if (cursor != run) std::memcpy(dst + offset, output + run, cursor - run);
        written = offset + cursor - run;
        return FG_OK;
    }
};

struct GpuBufferPool {
    using Worker = StreamWorkerFor<GpuEncoder, GpuBufferBatch>;
    std::array<std::optional<Worker>, max_buffer_queues> workers;
};

static std::optional<fg_status> compress_buffer_queued(fg_encoder &encoder, const byte *input, size_t remaining,
                                                       byte *output, size_t capacity, size_t *written) {
    // Keep the first large call on two queues. Reuse additional arenas on later calls.
    const unsigned requested = encoder.buffer_peers.front()
        ? unsigned(std::min<size_t>(remaining / batch, max_buffer_queues))
        : 2u;
    const unsigned desired = std::min(requested, available_threads());
    unsigned available = 1u;
    for (; available < desired; ++available) {
        auto &peer = encoder.buffer_peers[available - 1u];
        if (!peer) {
            peer.reset(gpu_create_buffer_peer(*encoder.gpu));
#ifdef FG_BENCHMARK
            if (peer && encoder.measuring) {
                const auto result = gpu_measure_context(peer.get(), nullptr);
                if (result != FG_OK) return result;
            }
#endif
        }
        if (!peer) break;
    }
    if (available < 2u) return std::nullopt;
    std::array<GpuBufferBatch, max_buffer_queues> jobs;
    const auto submit = [&](GpuBufferPool::Worker &worker, GpuBufferBatch &job) {
        job.input = input;
        job.size = unsigned(std::min<size_t>(remaining, batch));
        job.compact_raw = encoder.preset == FG_LZ;
        input += job.size;
        remaining -= job.size;
        worker.submit(job);
    };
    try {
        // Borrow the pool until success. On early exit its destructor joins
        // pending work before the stack jobs go out of scope.
        auto pool = std::move(encoder.buffer_pool);
        if (!pool) pool.reset(new (std::nothrow) GpuBufferPool);
        if (!pool) {
            for (auto &peer : encoder.buffer_peers) peer.reset();
            return std::nullopt;
        }
        auto &workers = pool->workers;
        unsigned active = 0;
        for (; active < available; ++active) {
            if (workers[active]) continue;
            auto *gpu = active ? encoder.buffer_peers[active - 1u].get() : encoder.gpu;
            if (!start_stream_worker(workers[active], gpu)) {
                // Workers form a contiguous prefix. Release only unbound peers.
                for (unsigned i = active ? active - 1u : 0u; i < encoder.buffer_peers.size(); ++i)
                    encoder.buffer_peers[i].reset();
                break;
            }
        }
        if (active < 2u) return std::nullopt;
        for (unsigned slot = 0; slot < active; ++slot) submit(*workers[slot], jobs[slot]);
        std::memcpy(output, encoding_magic(encoder), sizeof(magic));
        size_t offset = sizeof(magic);
        for (unsigned slot = 0; jobs[slot].size; slot = (slot + 1u == active) ? 0u : slot + 1u) {
            auto &job = jobs[slot];
            auto &worker = *workers[slot];
            worker.wait();
            if (job.status != FG_OK) return job.status;
            size_t published = 0;
            const auto status = job.publish(output + offset, capacity - record - offset, published);
            if (status != FG_OK) return status;
            offset += published;
            job.size = 0;
            if (remaining) submit(worker, job);
        }
        std::memcpy(output + offset, end, record);
        *written = offset + record;
        // Every submitted slot has been waited on. Batch calls can now
        // borrow the same GPU contexts while these workers sleep.
        encoder.buffer_pool = std::move(pool);
        return FG_OK;
    } catch (const std::system_error &) {
        for (auto &peer : encoder.buffer_peers) peer.reset();
        return std::nullopt;
    }
}

// The first buffer is already submitted and the second was filled by the
// two-stream caller. Add another slot while preserving input order.
static fg_status compress_three_pinned_slots(StreamBuffer &first, StreamBuffer &second, StreamBuffer &third,
                                             StreamWorker &worker, StreamWorker &peer,
                                             fg_read_fn reader, fg_write_fn writer, void *user) {
    StreamBuffer *slots[] = {&first, &second, &third};
    StreamWorker *workers[] = {&worker, &peer, nullptr};
    peer.submit(second);
    auto status = fill(reader, user, third.input, batch, third.size);
    if (status != FG_OK) return status;
    bool reached_end = third.size < batch;
    for (unsigned slot = 0; ; slot = (slot + 1u) % 3u) {
        auto &buffer = *slots[slot];
        if (!buffer.size) return writer(user, end, record);
        auto &owner = *workers[slot];
        owner.wait();
        if (buffer.status != FG_OK) return buffer.status;
        const auto ready = (slot + 2u) % 3u;
        // Each pinned slot owns its output, so the worker can start the
        // prefetched batch while the writer drains the completed slot.
        workers[ready] = &owner;
        if (slots[ready]->size) owner.submit(*slots[ready]);
        status = writer(user, buffer.output, buffer.packed);
        if (status != FG_OK) return status;
        if (reached_end) {
            buffer.size = 0;
        } else {
            status = fill(reader, user, buffer.input, batch, buffer.size);
            if (status != FG_OK) return status;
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
    if ((preset != FG_LZ && preset != FG_FAST && preset != FG_HIGH &&
         !is_fbw(preset)) || device < -1 ||
        (backend != FG_BACKEND_CUDA && backend != FG_BACKEND_AUTO && backend != FG_BACKEND_CPU) ||
        (backend != FG_BACKEND_CUDA && device != -1))
        return FG_INVALID_ARGUMENT;
    try {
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
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    } catch (...) {
        return FG_IO_ERROR;
    }
}

fg_backend fg_encoder_backend(const fg_encoder *encoder) {
    if (!encoder) return FG_BACKEND_NONE;
    return encoder->cpu ? FG_BACKEND_CPU : FG_BACKEND_CUDA;
}

#ifdef FG_CUDA
fg_status fg::encoder_trim(fg_encoder *encoder) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    encoder->stream_in.reset();
    encoder->stream_out.reset();
    encoder->stream_in_capacity = 0;
    encoder->stream_out_capacity = 0;
    encoder->batch_pool.trim();
    encoder->buffer_pool.reset();
    for (auto &peer : encoder->buffer_peers) peer.reset();
    if (encoder->stream_upload && encoder->gpu) {
        gpu_free_upload_slab(*encoder->gpu, encoder->stream_upload, encoder->stream_registered);
        encoder->stream_upload = nullptr;
        encoder->stream_registered = false;
    }
    if (encoder->gpu) return gpu_trim(encoder->gpu);
    return FG_OK;
}

fg_status fg::encoder_prepare_lane(fg_encoder *encoder, unsigned lane) {
    if (!encoder || !encoder->gpu || is_fbw(encoder->preset) || lane >= 2u)
        return FG_INVALID_ARGUMENT;
    if (lane == 0u) return FG_OK;
    if (!encoder->buffer_peers[0]) {
        GpuEncoder *peer = nullptr;
        const auto st = gpu_create_lazy_peer(&peer, *encoder->gpu);
        if (st != FG_OK) return st;
        encoder->buffer_peers[0].reset(peer);
    }
    return FG_OK;
}

fg_status fg::encoder_compress_batch_records(fg_encoder *encoder, unsigned lane,
                                             const byte *src, unsigned size,
                                             byte *dst, size_t capacity, unsigned *written,
                                             bool pinned_io) {
    if (!encoder || !encoder->gpu || !written || (!src && size) || (!dst && capacity) ||
        size > batch || is_fbw(encoder->preset) || lane >= 2u)
        return FG_INVALID_ARGUMENT;
    *written = 0;
    if (size == 0) return FG_OK;
    GpuEncoder *target = (lane == 1u && encoder->buffer_peers[0])
        ? encoder->buffer_peers[0].get() : encoder->gpu;
    return gpu_compress(target, src, size, dst, capacity, written, nullptr,
                        pinned_io ? dst : nullptr);
}
#endif

fg_status fg_encoder_trim(fg_encoder *encoder) {
    if (!encoder) return FG_INVALID_ARGUMENT;
    try {
#ifdef FG_CUDA
        return fg::encoder_trim(encoder);
#else
        encoder->stream_in.reset();
        encoder->stream_out.reset();
        encoder->stream_in_capacity = 0;
        encoder->stream_out_capacity = 0;
        encoder->batch_pool.trim();
        return FG_OK;
#endif
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    } catch (...) {
        return FG_IO_ERROR;
    }
}

fg_status fg_decoder_create(fg_decoder **decoder) {
    if (!decoder) return FG_INVALID_ARGUMENT;
    *decoder = nullptr;
    try {
        auto *ctx = new (std::nothrow) fg_decoder;
        if (!ctx) return FG_NO_MEMORY;
        *decoder = ctx;
        return FG_OK;
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    } catch (...) {
        return FG_IO_ERROR;
    }
}

fg_status fg_decoder_trim(fg_decoder *decoder) {
    if (!decoder) return FG_INVALID_ARGUMENT;
    try {
        decoder->batch_pool.trim();
        decoder->stream_bank.reset();
        fg::trim_stream_decode_cache();
        return FG_OK;
    } catch (...) {
        return FG_IO_ERROR;
    }
}

void fg_decoder_destroy(fg_decoder *decoder) {
    delete decoder;
}

void fg_encoder_destroy(fg_encoder *encoder) {
    if (!encoder) return;
#ifdef FG_CUDA
    encoder->buffer_pool.reset();
    if (encoder->stream_upload)
        gpu_free_upload_slab(*encoder->gpu, encoder->stream_upload, encoder->stream_registered);
    gpu_destroy(encoder->gpu);
#endif
    cpu_destroy(encoder->cpu);
    delete encoder;
}

#ifdef FG_BENCHMARK
fg_status fg::gpu_measure(fg_encoder *encoder, gpu_metrics *metrics) {
    if (!encoder || !encoder->gpu) return FG_INVALID_ARGUMENT;
    if (metrics) *metrics = {};
    encoder->measuring = !metrics;
    auto result = gpu_measure_context(encoder->gpu, metrics);
    for (auto &peer : encoder->buffer_peers)
        if (peer && result == FG_OK) result = gpu_measure_context(peer.get(), metrics);
    return result;
}
#endif

size_t fg_compress_bound(size_t size) {
    const size_t tiles = size / min_tile + (size % min_tile != 0);
    const size_t fixed_framing = sizeof(magic) + record;
    if (tiles > (SIZE_MAX - fixed_framing) / record) return 0;
    // Extreme needs 10 frame bytes plus 24 per nonempty member. From
    // two 8 KiB tiles onward the ordinary record allowance covers this.
    const size_t framing = std::max<size_t>(size ? 34 : 10, fixed_framing + tiles * record);
    return size > SIZE_MAX - framing ? 0 : size + framing;
}

static constexpr size_t checked_overhead = sizeof fg_checksum::header + fg_checksum::footer_size;

size_t fg_compress_checked_bound(size_t size) {
    const size_t bound = fg_compress_bound(size);
    return bound && bound <= SIZE_MAX - checked_overhead ? bound + checked_overhead : 0;
}

fg_status fg_compress(fg_encoder *encoder, const void *src, size_t size,
                      void *dst, size_t capacity, size_t *written) {
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if (!encoder || (!src && size) || (!dst && capacity)) return FG_INVALID_ARGUMENT;
    const bool fbw = is_fbw(encoder->preset);
    const auto *header = encoding_magic(*encoder);
    const size_t header_size = fbw ? sizeof(fbw_magic) : sizeof(magic);
    const size_t end_size = fbw ? 4 : record;
    unsigned chunk_size = encoder->preset == FG_EXTREME ? fbw_block_size : batch;
#ifdef FG_CUDA
    if (encoder->gpu && fbw)
        chunk_size = encoder->preset == FG_EXTREME ? gpu_extreme_limit(*encoder->gpu) : fbw_block_size;
#endif
    if (capacity < header_size + end_size) return FG_NO_SPACE;
    auto *output = static_cast<byte *>(dst);
    auto *input = static_cast<const byte *>(src);
#ifdef FG_CUDA
    if (!batch_worker && encoder->gpu && !fbw && size / batch >= 2) {
        const auto status = compress_buffer_queued(*encoder, input, size, output, capacity, written);
        if (status) return *status;
    }
#endif
    std::memcpy(output, header, header_size);
    size_t offset = header_size;
    while (size) {
        const auto chunk = unsigned(std::min<size_t>(size, chunk_size));
        unsigned count = 0;
        const size_t available = capacity - end_size - offset;
        auto status = FG_UNSUPPORTED;
        if (encoder->cpu)
            status = cpu_compress(encoder->cpu, input, chunk, output + offset, available, &count,
                                  offset != header_size);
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

static size_t finish_checked(byte *output, size_t covered) {
    std::memcpy(output, fg_checksum::header, sizeof fg_checksum::header);
    const auto footer = fg_checksum::canonical(XXH3_128bits(output, covered));
    std::memcpy(output + covered, footer.digest, fg_checksum::footer_size);
    return covered + fg_checksum::footer_size;
}

fg_status fg_compress_checked(fg_encoder *encoder, const void *src, size_t size,
                              void *dst, size_t capacity, size_t *written) {
    if (!written) return FG_INVALID_ARGUMENT;
    *written = 0;
    if (!encoder || (!src && size) || (!dst && capacity)) return FG_INVALID_ARGUMENT;
    if (capacity < checked_overhead) return FG_NO_SPACE;

    auto *output = static_cast<byte *>(dst);
    constexpr size_t header_size = sizeof fg_checksum::header;
    size_t encoded = 0;
    const auto status = fg_compress(encoder, src, size, output + header_size,
                                    capacity - checked_overhead, &encoded);
    if (status != FG_OK) return status;

    *written = finish_checked(output, header_size + encoded);
    return FG_OK;
}

namespace {
template<class Work>
void batch_workers(size_t count, unsigned limit, Work work) {
    const auto workers = std::min<size_t>(count, std::max(1u, limit));
    std::atomic<size_t> next{0};
    auto run = [&](unsigned id) {
        const bool previous = batch_worker;
        batch_worker = true;
        work(id, next);
        batch_worker = previous;
    };
    std::vector<std::thread> threads;
    try {
        threads.reserve(workers - 1);
        for (unsigned i = 1; i < workers; ++i) threads.emplace_back(run, i);
    } catch (...) {
        // The caller and any started workers can finish all remaining items.
    }
    run(0);
    for (auto &thread : threads) thread.join();
}

struct FileBatch {
    const void *const *src;
    const size_t *size;
    void *const *dst;
    const size_t *capacity;
    size_t *written;
    fg_status *status;
    size_t count;
    bool checked;

    bool valid(size_t i) const {
        if ((!src[i] && size[i]) || (!dst[i] && capacity[i])) return false;
        if (!size[i] || !capacity[i]) return true;
        const auto a = reinterpret_cast<uintptr_t>(src[i]);
        const auto b = reinterpret_cast<uintptr_t>(dst[i]);
        return a <= b ? b - a >= size[i] : a - b >= capacity[i];
    }

    fg_status single(fg_encoder *encoder, size_t i) const {
        if (!encoder) return fg_decompress(src[i], size[i], dst[i], capacity[i], written + i);
        return (checked ? fg_compress_checked : fg_compress)(
            encoder, src[i], size[i], dst[i], capacity[i], written + i);
    }

#ifdef FG_CUDA
    void frame(size_t i, const FastBatchTile *tiles, const byte *lengths, const byte *payload) const {
        auto *base = static_cast<byte *>(dst[i]);
        auto *out = base + (checked ? sizeof fg_checksum::header : 0);
        std::memcpy(out, magic, sizeof magic);
        out += sizeof magic;
        const auto *in = static_cast<const byte *>(src[i]);
        for (size_t pos = 0; pos < size[i]; ++tiles, lengths += 4) {
            const unsigned raw = tiles->raw_len;
            const unsigned word = get32(lengths);
            const unsigned flags = word & repeat_flag;
            const unsigned packed = (word & ~repeat_flag) - record;
            if (packed > raw) {
                status[i] = FG_GPU_ERROR;
                return;
            }
            const unsigned field = packed == raw ? raw : (packed | flags);
            for (unsigned word_out : {raw, field, adler32(in + pos, raw)})
                for (unsigned shift = 0; shift < 32; shift += 8) *out++ = byte(word_out >> shift);
            std::memcpy(out, packed == raw ? in + pos : payload + tiles->dst_off, packed);
            out += packed;
            pos += raw;
        }
        std::memcpy(out, end, record);
        written[i] = out + record - base;
        if (checked) written[i] = finish_checked(base, written[i]);
    }

    size_t fast(GpuEncoder &gpu) const {
        constexpr unsigned limit = batch / max_tile;
        FastBatchTile tiles[limit];
        const void *sources[limit];
        size_t indices[limit];
        unsigned starts[limit];
        size_t remaining = 0;
        for (size_t i = 0; i < count;) {
            unsigned n = 0, items = 0, offset = 0;
            for (; i < count; ++i) {
                if (status[i] != FG_OK) continue;
                if (!size[i] || size[i] > (512u << 10) ||
                    capacity[i] < fg_compress_bound(size[i]) + (checked ? checked_overhead : 0)) {
                    ++remaining;
                    continue;
                }
                if (size[i] > (limit - n) * max_tile) break;
                indices[items] = i;
                starts[items++] = n;
                for (size_t pos = 0; pos < size[i]; pos += max_tile) {
                    const unsigned raw = unsigned(std::min<size_t>(max_tile, size[i] - pos));
                    sources[n] = static_cast<const byte *>(src[i]) + pos;
                    tiles[n++] = {offset, raw, offset};
                    offset += (raw + 15u) & ~15u;
                }
            }
            if (!items) continue;
            const byte *result = nullptr;
            const auto s = gpu_fast_batch(gpu, tiles, n, sources, result);
            batch_workers(items, available_threads(), [&](unsigned, std::atomic<size_t> &next) {
                for (;;) {
                    const auto j = next.fetch_add(1, std::memory_order_relaxed);
                    if (j >= items) break;
                    if (s != FG_OK) status[indices[j]] = s;
                    else frame(indices[j], tiles + starts[j], result + 4 * starts[j], result + 4 * n);
                }
            });
        }
        return remaining;
    }
#endif

    fg_status run(fg_encoder *encoder, fg::BatchPool *pool = nullptr) {
        if (!src || !size || !dst || !capacity || !written) return FG_INVALID_ARGUMENT;
        if (count == 1) {
            const auto s = valid(0) ? single(encoder, 0) : FG_INVALID_ARGUMENT;
            if (s != FG_OK) written[0] = 0;
            if (status) status[0] = s;
            return s;
        }
        std::unique_ptr<fg_status[]> storage;
        if (!status) {
            if (count > PTRDIFF_MAX / sizeof(fg_status)) return FG_INVALID_ARGUMENT;
            storage.reset(new (std::nothrow) fg_status[count]);
            if (!storage) {
                std::fill_n(written, count, 0);
                return FG_NO_MEMORY;
            }
            status = storage.get();
        }
        for (size_t i = 0; i < count; ++i) {
            written[i] = 0;
            status[i] = valid(i) ? FG_OK : FG_INVALID_ARGUMENT;
        }
        unsigned workers = available_threads();
        size_t remaining = count;
#ifdef FG_CUDA
        if (encoder && encoder->gpu) {
            if (encoder->preset == FG_LZ) remaining = fast(*encoder->gpu);
            const unsigned peer_limit = std::min(workers, 8u);
            workers = 1;
            while (!is_fbw(encoder->preset) && workers < remaining && workers < peer_limit) {
                auto &peer = encoder->buffer_peers[workers - 1];
                if (!peer) {
                    GpuEncoder *p = nullptr;
                    if (gpu_create_lazy_peer(&p, *encoder->gpu) != FG_OK) break;
                    peer.reset(p);
                }
                ++workers;
            }
        }
#endif
        if (remaining) {
            auto task = [&](unsigned id, std::atomic<size_t> &next) {
                fg_encoder local{encoder ? encoder->preset : FG_LZ};
                fg_status init = FG_OK;
                if (encoder && encoder->cpu) init = cpu_create(&local.cpu, local.preset);
#ifdef FG_CUDA
                else if (encoder) local.gpu = id ? encoder->buffer_peers[id - 1].get() : encoder->gpu;
#else
                (void)id;
#endif
                for (;;) {
                    const auto i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    if (status[i] != FG_OK || written[i]) continue;
                    status[i] = init == FG_OK ? single(encoder ? &local : nullptr, i) : init;
                    if (status[i] != FG_OK) written[i] = 0;
                }
                cpu_destroy(local.cpu);
            };
            if (pool) pool->run(remaining, workers, task);
            else batch_workers(remaining, workers, task);
        }
        for (size_t i = 0; i < count; ++i)
            if (status[i] != FG_OK) return status[i];
        return FG_OK;
    }
};
} // namespace

fg_status fg_compress_batch(fg_encoder *encoder, const void *const *srcs, const size_t *sizes,
                            void *const *dsts, const size_t *capacities, size_t *written,
                            fg_status *statuses, size_t count, int checked) {
    if (!count) return FG_OK;
    if (!encoder) return FG_INVALID_ARGUMENT;
    return FileBatch{srcs, sizes, dsts, capacities, written, statuses, count, checked != 0}.run(
        encoder, &encoder->batch_pool);
}

fg_status fg_decompress_batch(const void *const *srcs, const size_t *sizes, void *const *dsts,
                              const size_t *capacities, size_t *written, fg_status *statuses, size_t count) {
    if (!count) return FG_OK;
    return FileBatch{srcs, sizes, dsts, capacities, written, statuses, count, false}.run(nullptr);
}

fg_status fg_decoder_decompress(fg_decoder *decoder, const void *src, size_t size,
                                void *dst, size_t capacity, size_t *written) {
    if (!decoder) {
        if (written) *written = 0;
        return FG_INVALID_ARGUMENT;
    }
    return fg_decompress(src, size, dst, capacity, written);
}

fg_status fg_decoder_decompress_batch(fg_decoder *decoder, const void *const *srcs,
                                      const size_t *sizes, void *const *dsts,
                                      const size_t *capacities, size_t *written,
                                      fg_status *statuses, size_t count) {
    if (!decoder) return FG_INVALID_ARGUMENT;
    if (!count) return FG_OK;
    return FileBatch{srcs, sizes, dsts, capacities, written, statuses, count, false}.run(
        nullptr, &decoder->batch_pool);
}

template<bool ReportProgress = false, typename Observer>
static fg_status decompress_records(const byte *input, size_t size, byte *output, size_t capacity,
                                    size_t *written, unsigned version, bool expect_end,
                                    Observer observer, std::atomic<size_t> *ready = nullptr,
                                    unsigned sub_workers = 1u) {
    SharedRansGroup shared;
    v16::CpuGroup shared_v16;
    size_t offset = 0;
    unsigned history = 0;
    struct PendingBcj { size_t off; unsigned raw, hist, checksum; };
    PendingBcj bcj_sbs[v16::max_sbs_per_batch];
    unsigned bcj_count = 0u;
    int batch_bcj = -1; // -1 = unset, 0 = normal, 1 = BCJ batch

    auto flush_bcj = [&]() -> fg_status {
        if (bcj_count == 0u) return FG_OK;
        for (unsigned i = 0u; i < bcj_count; ++i) {
            const auto &sb = bcj_sbs[i];
            v16::bcj_x86_range(output + sb.off, sb.raw, sb.hist, false);
            if (adler32(output + sb.off, sb.raw) != sb.checksum) return FG_BAD_DATA;
        }
        bcj_count = 0u;
        if constexpr (ReportProgress) {
            if (ready) ready->store(offset, std::memory_order_release);
        }
        return FG_OK;
    };

    while (size >= record) {
        // Fast parallel path for v16-v19 shared_rans linked batches when
        // multiple sub-workers are available for this range (e.g. 4-64 MiB
        // CUDA High/Fast archives where independent 8 MiB batches < cores).
        if constexpr (std::is_same_v<Observer, ignore_literals>) {
            if (sub_workers > 1u && v16::is_v16_like(version) && shared_v16.complete()) {
                const Record first_info(input, version);
                if (first_info.raw != 0u && first_info.shared_rans && first_info.shared_tables &&
                    !first_info.linked && first_info.valid(0u) &&
                    first_info.packed <= size - record && first_info.raw <= capacity - offset) {
                    const uint64_t memlim = fg::decode_memlimit();
                    if (memlim == 0u || memlim >= (32ULL << 20)) {
                        const auto bstat = flush_bcj();
                        if (bstat != FG_OK) return bstat;
                        v16::BatchRecord batch_recs[v16::max_sbs_per_batch];
                        unsigned nrec = 0u;
                        const byte *scan_p = input;
                        size_t scan_rem = size;
                        size_t scan_off = offset;
                        unsigned scan_hist = 0u;
                        while (nrec < v16::max_sbs_per_batch && scan_rem >= record) {
                            const Record ri(scan_p, version);
                            if (ri.raw == 0u || !ri.shared_rans) break;
                            if (nrec > 0u && !ri.linked) break;
                            if (!ri.valid(scan_hist) || ri.packed > scan_rem - record ||
                                ri.raw > capacity - scan_off)
                                break;
                            batch_recs[nrec++] = {
                                scan_p + record, ri.packed, ri.raw, ri.checksum,
                                scan_hist, scan_off, ri.shared_tables
                            };
                            scan_p += record + ri.packed;
                            scan_rem -= record + ri.packed;
                            scan_off += ri.raw;
                            scan_hist += ri.raw;
                        }
                        // Require the entire linked batch to consist solely of
                        // shared_rans records ending cleanly at a non-linked or
                        // terminal boundary; any mixed linked verbatim/non-BCJ
                        // chain falls back to the exact serial decoder.
                        const bool batch_ended = (scan_rem == 0u) ||
                            (scan_rem >= record &&
                             (Record(scan_p, version).raw == 0u || !Record(scan_p, version).linked));
                        if (nrec >= 4u && batch_ended) {
                            batch_bcj = -1;
                            const auto st = v16::CpuGroup::decode_batch_parallel(
                                batch_recs, nrec, output,
                                first_info.is_v17, first_info.is_v18, first_info.is_v19,
                                sub_workers, ReportProgress ? ready : nullptr,
                                batch_bcj, ReportProgress ? written : nullptr);
                            if (st != FG_OK) return st;
                            input = scan_p;
                            size = scan_rem;
                            offset = scan_off;
                            history = scan_hist;
                            batch_bcj = -1;
                            continue;
                        }
                    }
                }
            }
        }
        const Record info(input, version);
        input += record;
        size -= record;
        const bool group_ok = info.is_v16
            ? shared_v16.valid(info.raw, info.linked, info.shared_rans, info.shared_tables)
            : shared.valid(info);
        if (!info.valid(history) || !group_ok || info.packed > size) return FG_BAD_DATA;
        if (info.raw == 0) {
            if (!expect_end || size != 0) return FG_BAD_DATA;
            const auto bstat = flush_bcj();
            if (bstat != FG_OK) return bstat;
            *written = offset;
            return FG_OK;
        }
        if (info.raw > capacity - offset) return FG_NO_SPACE;
        if (!info.linked && !info.context_group) {
            const auto bstat = flush_bcj();
            if (bstat != FG_OK) return bstat;
            history = 0;
            batch_bcj = -1;
        }
        bool rec_bcj = false;
        const auto status = info.shared_rans
            ? (info.is_v16
                   ? shared_v16.decode(input, info.packed, output + offset, info.raw, history,
                                       info.checksum, info.shared_tables, info.is_v17, &rec_bcj, info.is_v18, info.is_v19)
                   : shared.decode(input, output + offset, info, history, observer))
            : decode(input, output + offset, info, history, observer);
        if (status != FG_OK) return status;
        if (info.is_v17) {
            const int flag = rec_bcj ? 1 : 0;
            if (batch_bcj == -1) batch_bcj = flag;
            else if (batch_bcj != flag) return FG_BAD_DATA;
            if (rec_bcj) {
                if (!info.shared_rans || bcj_count >= v16::max_sbs_per_batch) return FG_BAD_DATA;
                bcj_sbs[bcj_count++] = {offset, info.raw, history, info.checksum};
            }
        }
        if (info.is_v16) shared_v16.finish_record();
        else shared.finish_record();
        offset += info.raw;
        if constexpr (ReportProgress) {
            *written = offset;
            if (ready && batch_bcj != 1 && (offset >> 20) != ((offset - info.raw) >> 20))
                ready->store(offset, std::memory_order_release);
        }
        history += info.raw;
        input += info.packed;
        size -= info.packed;
    }
    const bool group_done = v16::is_v16_like(version) ? shared_v16.complete() : shared.complete();
    if (expect_end || size != 0 || offset != capacity || !group_done) return FG_BAD_DATA;
    const auto bstat = flush_bcj();
    if (bstat != FG_OK) return bstat;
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
// Linked replay allocates per-worker copy lists. Independent ranges write
// directly to the caller's buffer and can use a wider pool.
static constexpr unsigned max_decode_workers = 8;
static constexpr unsigned max_range_workers = 16;

static unsigned range_workers() {
    return std::min(max_range_workers, fg::available_threads());
}

static constexpr size_t min_decode_range = 4u << 20;
static constexpr size_t min_group_range = 512u << 10;

struct DecodeBoundary {
    size_t packed, raw;
};

enum class DecodeRangeEnd { next, terminal, serial };

template<unsigned Version>
static DecodeRangeEnd find_decode_range(const byte *input, size_t size, size_t capacity,
                                       DecodeBoundary begin, DecodeBoundary &end) {
    // Bound lookahead even when records produce very little output. Only an
    // unlinked record without implicit v10 history can start without preceding output.
    // If a malformed v12 group crosses that boundary, the preceding range
    // will reject it when it checks that its shared table group is complete.
    constexpr unsigned max_headers = 2048;
    size_t packed = begin.packed;
    size_t raw = begin.raw;
    size_t target = min_decode_range;
    unsigned history = 0;
    for (unsigned seen = 0; seen < max_headers && size - packed >= record; ++seen) {
        const Record info(input + packed, Version);
        if (!info.valid(history) || info.packed > size - packed - record || info.raw > capacity - raw)
            break;
        if (info.raw == 0) {
            if (size - packed != record) break;
            end = {packed, raw};
            return DecodeRangeEnd::terminal;
        }
        const bool carries_history = info.linked || info.context_group;
        // CPU High restarts every four partitions, as small as 512 KiB
        // in a partial batch. Only split early for expensive context groups.
        // Stored and column-coded ranges amortize worker startup over 4 MiB.
        if constexpr (Version == contextual_group_version) {
            if (info.context_group) target = min_group_range;
            else if (info.packed != info.raw) target = 1u << 20;
            else target = 2u << 20;
        } else if constexpr (Version == v7_version) {
            if (info.entropy || info.split) target = min_group_range;
            else if (info.packed != info.raw) target = 1u << 20;
            else target = 2u << 20;
        }
        if (!carries_history && raw - begin.raw >= target) {
            end = {packed, raw};
            return DecodeRangeEnd::next;
        }
        history = (carries_history ? history : 0) + info.raw;
        packed += record + info.packed;
        raw += info.raw;
    }
    return DecodeRangeEnd::serial;
}

template<unsigned Version>
static fg_status decompress_parallel(const byte *input, size_t size, byte *output, size_t capacity,
                                     size_t *written, unsigned workers) {
    *written = 0;
    DecodeBoundary next{sizeof(magic), 0};
    // Bound both lookahead and cancellation latency. A longer window lets
    // idle workers take more ranges without waiting for a slow predecessor.
    constexpr unsigned window = 64;
    for (;;) {
        std::array<DecodeBoundary, window + 1> ranges;
        ranges[0] = next;
        unsigned count = 0;
        auto range_end = DecodeRangeEnd::next;
        while (count < window && range_end == DecodeRangeEnd::next) {
            DecodeBoundary end;
            range_end = find_decode_range<Version>(input, size, capacity, ranges[count], end);
            if (range_end != DecodeRangeEnd::serial && end.packed != ranges[count].packed)
                ranges[++count] = end;
        }

        std::array<fg_status, window> statuses;
        const unsigned active = count ? std::min(workers, count) : 1u;
        const unsigned range_sub = (v16::is_v16_like(Version) && workers > active)
            ? std::min(8u, std::max(1u, workers / active)) : 1u;
        const auto decode_range = [&](unsigned index) {
            const auto begin = ranges[index];
            const auto end = ranges[index + 1];
            size_t decoded;
            statuses[index] = decompress_records(input + begin.packed, end.packed - begin.packed,
                output + begin.raw, end.raw - begin.raw, &decoded, Version, false,
                ignore_literals{}, nullptr, range_sub);
        };
        if (count != 0) {
            std::array<std::thread, max_range_workers - 1> threads;
            std::atomic<unsigned> cursor{active};
            const auto run = [&](unsigned index) {
                decode_range(index);
                if (count > active) {
                    while ((index = cursor.fetch_add(1, std::memory_order_relaxed)) < count)
                        decode_range(index);
                }
            };
            unsigned first_inline = 1;
            try {
                for (; first_inline < active; ++first_inline)
                    threads[first_inline - 1] = std::thread(run, first_inline);
            } catch (const std::exception &) {
                // Reserved ranges without a worker stay with the caller.
            }
            for (unsigned i = first_inline; i < active; ++i) decode_range(i);
            run(0);
            for (unsigned i = 1; i < first_inline; ++i) threads[i - 1].join();
            // Preserve archive order when multiple ranges fail.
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
            const unsigned tail_sub = v16::is_v16_like(Version) ? std::min(8u, workers) : 1u;
            const auto status = decompress_records(input + next.packed, size - next.packed,
                output + next.raw, capacity - next.raw, &decoded, Version, true,
                ignore_literals{}, nullptr, tail_sub);
            if (status == FG_OK) *written = next.raw + decoded;
            return status;
        }
    }
}

// Two-pass restore for short linked streams. A task starts
// at a fresh entropy table, even when it carries LZ history.
static std::optional<fg_status> restore_runs(const byte *input, size_t size, byte *output,
                                            size_t capacity, size_t *written, unsigned workers) {
    struct Task {
        DecodeBoundary begin{};
        unsigned history = 0;
        std::unique_ptr<DeferredCopy[]> copies;
        unsigned count = 0;
        fg_status status = FG_OK;
    };
    std::array<Task, max_decode_workers + 1> tasks;
    unsigned n = 0, history = 0;
    size_t pos = sizeof(magic), raw = 0;
    const size_t target = capacity / workers;
    bool ended = false;
    while (size - pos >= record) {
        const Record info(input + pos, run_version);
        if (!info.valid(history) || info.raw > capacity - raw || info.packed > size - pos - record)
            return std::nullopt;
        if (!info.raw) {
            ended = pos + record == size;
            break;
        }
        if (!info.linked) history = 0;
        if (info.shared_tables) {
            if (!n || (n < workers && raw >= n * target)) {
                auto &task = tasks[n++];
                task.begin = {pos, raw};
                task.history = history;
            }
        }
        if (!n) return std::nullopt;
        pos += record + info.packed;
        raw += info.raw;
        history += info.raw;
    }
    if (!ended || n < 2) return std::nullopt;
    tasks[n].begin = {pos, raw};
    *written = 0;
    auto run = [&](unsigned i) {
        auto &t = tasks[i];
        // Every match consumes at least four output bytes.
        const auto limit = std::min<size_t>(replay_limit, (tasks[i + 1].begin.raw - t.begin.raw) / 4);
        t.copies.reset(new (std::nothrow) DeferredCopy[limit]);
        if (!t.copies) return;
        auto at = t.begin;
        unsigned prior = t.history;
        SharedRansGroup group;
        while (at.packed < tasks[i + 1].begin.packed) {
            const Record info(input + at.packed, run_version);
            if (!group.valid(info)) { t.status = FG_BAD_DATA; return; }
            if (!info.linked) prior = 0;
            if (info.shared_rans) {
                t.status = group.decode(input + at.packed + record, output + at.raw, info, prior,
                                        ignore_literals{}, t.copies.get(), &t.count, unsigned(at.raw));
                if (t.status == FG_NO_SPACE || t.status == FG_NO_MEMORY) {
                    t.copies.reset();
                    t.status = FG_OK;
                    return;
                }
                if (t.status != FG_OK) return;
            }
            group.finish_record();
            prior += info.raw;
            at.packed += record + info.packed;
            at.raw += info.raw;
        }
        if (!group.complete()) t.status = FG_BAD_DATA;
    };
    std::array<std::thread, max_decode_workers> threads;
    unsigned started = 1;
    try {
        for (; started < n; ++started) threads[started] = std::thread(run, started);
    } catch (const std::exception &) {}
    // Restore the first task directly while later tasks prepare their copies.
    struct JoinRemaining {
        std::thread *pool;
        unsigned count;
        ~JoinRemaining() {
            for (unsigned k = 1; k < count; ++k)
                if (pool[k].joinable()) pool[k].join();
        }
    } join{threads.data(), started};
    for (unsigned i = 0; i < n; ++i) {
        if (i && i < started) threads[i].join();
        const auto &t = tasks[i];
        if (t.status != FG_OK) return t.status;
        auto at = t.begin;
        SharedRansGroup direct;
        unsigned prior = t.history, j = 0;
        while (at.packed < tasks[i + 1].begin.packed) {
            const Record info(input + at.packed, run_version);
            if (!info.linked) prior = 0;
            byte *dst = output + at.raw;
            if (!t.copies) {
                if (!direct.valid(info)) return FG_BAD_DATA;
                auto status = info.shared_rans
                    ? direct.decode(input + at.packed + record, dst, info, prior, ignore_literals{})
                    : decode(input + at.packed + record, dst, info, prior);
                if (status != FG_OK) return status;
                direct.finish_record();
            } else if (info.shared_rans) {
                while (j < t.count && t.copies[j].offset < at.raw + info.raw) {
                    const auto &c = t.copies[j++];
                    copy_match(output, c.offset, c.distance, c.length);
                }
                if (adler32(dst, info.raw) != info.checksum) return FG_BAD_DATA;
            } else {
                auto status = decode(input + at.packed + record, dst, info, prior);
                if (status != FG_OK) return status;
            }
            prior += info.raw;
            at.packed += record + info.packed;
            at.raw += info.raw;
        }
        if (!direct.complete()) return FG_BAD_DATA;
    }
    *written = raw;
    return FG_OK;
}

namespace {
// Never read ahead across a frame boundary. This lets both formats consume
// exactly the bytes covered by FGIC, even on nonseekable inputs.
struct Inspection {
    fg_read_fn reader;
    void *user;
    XXH3_state_t digest{};
    bool checked = false;

    static fg_status pull(void *opaque, void *dst, size_t capacity, size_t *got) {
        auto &self = *static_cast<Inspection *>(opaque);
        *got = 0;
        const auto status = self.reader(self.user, dst, capacity, got);
        if (status != FG_OK) return status;
        if (*got > capacity) return FG_IO_ERROR;
        if (self.checked && *got && XXH3_128bits_update(&self.digest, dst, *got) != XXH_OK)
            return FG_IO_ERROR;
        return FG_OK;
    }

    fg_status exact(byte *dst, size_t size) {
        while (size) {
            size_t got;
            const auto status = pull(this, dst, size, &got);
            if (status != FG_OK) return status;
            if (!got) return FG_BAD_DATA;
            dst += got;
            size -= got;
        }
        return FG_OK;
    }

    fg_status fulg(unsigned version, fg_frame_info &frame) {
        unsigned history = 0, remaining = 0;
        byte scratch[16384];
        for (;;) {
            auto status = exact(scratch, record);
            if (status != FG_OK) return status;
            const Record rec(scratch, version);
            if (!rec.valid(history)) return FG_BAD_DATA;
            if (!rec.raw) return remaining ? FG_BAD_DATA : FG_OK;
            unsigned packed = rec.packed;
            if (remaining) {
                if (!rec.linked || rec.shared_tables) return FG_BAD_DATA;
                --remaining;
            } else if (rec.shared_rans) {
                const unsigned header = rec.is_v18 ? v16::v18_group_header_bytes : shared_rans_group_header;
                if (!rec.shared_tables || packed < header) return FG_BAD_DATA;
                status = exact(scratch, header);
                if (status != FG_OK) return status;
                packed -= header;
                // CpuGroup and the older shared rANS decoder use the same span limit.
                if (!scratch[0] || scratch[0] > shared_rans_group_records) return FG_BAD_DATA;
                remaining = scratch[0] - 1u;
            }
            if (!rec.linked && !rec.context_group) history = 0;
            if (rec.raw > UINT64_MAX - frame.decoded_size) return FG_BAD_DATA;
            frame.decoded_size += rec.raw;
            history += rec.raw;
            ++frame.record_count;
            while (packed) {
                const auto chunk = std::min<unsigned>(packed, sizeof scratch);
                status = exact(scratch, chunk);
                if (status != FG_OK) return status;
                packed -= chunk;
            }
        }
    }

    fg_status scan(fg_frame_info &frame, bool &archive) {
        byte header[8];
        auto status = exact(header, 4);
        if (status != FG_OK) return status;
        archive = std::memcmp(header, "FGAR", 4) == 0;
        if (archive) {
            status = exact(header + 4, 4);
            if (status != FG_OK) return status;
            if (get32(header + 4) != 1) return FG_UNSUPPORTED;
            status = exact(header, 4);
            if (status != FG_OK) return status;
        }
        if (fg_checksum::has_magic(header, 4)) {
            status = exact(header + 4, 4);
            if (status != FG_OK) return status;
            if (std::memcmp(header, fg_checksum::header, sizeof header)) return FG_UNSUPPORTED;
            if (XXH3_128bits_reset(&digest) != XXH_OK ||
                XXH3_128bits_update(&digest, header, sizeof header) != XXH_OK) return FG_IO_ERROR;
            checked = true;
            frame.flags = FG_FRAME_CHECKED;
            status = exact(header, 4);
            if (status != FG_OK) return status;
        }
        if (!std::memcmp(header, fbw_magic, 3)) {
            status = exact(header + 4, sizeof(fbw_magic) - 4);
            if (status != FG_OK) return status;
            frame.format = FG_FORMAT_FBW;
            frame.version = header[3];
            status = fbw_inspect(header, pull, this);
        } else {
            if (std::memcmp(header, magic, 4)) return FG_BAD_DATA;
            status = exact(header + 4, 4);
            if (status != FG_OK) return status;
            status = read_magic(header);
            if (status != FG_OK) return status;
            frame.format = FG_FORMAT_FULG;
            frame.version = get32(header + 4);
            frame.flags |= FG_FRAME_SIZE_KNOWN;
            status = fulg(frame.version, frame);
        }
        if (status != FG_OK) return status;
        if (checked) {
            checked = false;
            const auto expected = fg_checksum::canonical(XXH3_128bits_digest(&digest));
            byte footer[fg_checksum::footer_size];
            status = exact(footer, sizeof footer);
            if (status != FG_OK) return status;
            if (std::memcmp(footer, expected.digest, sizeof footer)) return FG_BAD_DATA;
        }
        size_t extra;
        status = pull(this, header, 1, &extra);
        if (status != FG_OK) return status;
        return extra ? FG_BAD_DATA : FG_OK;
    }
};

bool clear_frame(fg_frame_info *info) {
    if (!info || info->struct_size < sizeof(*info)) return false;
    const auto size = info->struct_size;
    *info = {};
    info->struct_size = size;
    return true;
}
} // namespace

fg_status fg_inspect_stream(fg_read_fn read, void *user, fg_frame_info *info, fg_frame_info *inner) {
    if (!clear_frame(info) || (inner && !clear_frame(inner)) || inner == info || !read)
        return FG_INVALID_ARGUMENT;
    Inspection input{read, user};
    fg_frame_info frame{};
    bool archive;
    const auto status = input.scan(frame, archive);
    if (status != FG_OK) return status;
    if (archive) {
        if (inner) {
            frame.struct_size = inner->struct_size;
            *inner = frame;
        }
        frame.format = FG_FORMAT_FGAR;
        frame.version = 1;
    }
    frame.struct_size = info->struct_size;
    *info = frame;
    return FG_OK;
}

fg_status fg_inspect(const void *src, size_t size, fg_frame_info *info) {
    struct Buffer {
        const byte *data;
        size_t left;
    } input{static_cast<const byte *>(src), size};
    const auto read = [](void *user, void *dst, size_t capacity, size_t *got) -> fg_status {
        auto &buffer = *static_cast<Buffer *>(user);
        if (!buffer.data && buffer.left) return FG_INVALID_ARGUMENT;
        *got = std::min(capacity, buffer.left);
        if (*got) {
            std::memcpy(dst, buffer.data, *got);
            buffer.data += *got;
            buffer.left -= *got;
        }
        return FG_OK;
    };
    return fg_inspect_stream(read, &input, info, nullptr);
}

fg_status fg_decompress(const void *src, size_t size, void *dst, size_t capacity, size_t *written) {
    const auto *input = static_cast<const byte *>(src);
    if (input && written && fg_checksum::has_magic(input, size)) {
        *written = 0;
        if (!dst && capacity) return FG_INVALID_ARGUMENT;
        constexpr size_t header_size = sizeof(fg_checksum::header);
        if (size < header_size) return FG_BAD_DATA;
        if (std::memcmp(input, fg_checksum::header, header_size)) return FG_UNSUPPORTED;
        if (size < header_size + fg_checksum::footer_size) return FG_BAD_DATA;
        const size_t covered = size - fg_checksum::footer_size;
        const auto footer = fg_checksum::canonical(XXH3_128bits(input, covered));
        if (std::memcmp(input + covered, footer.digest, fg_checksum::footer_size))
            return FG_BAD_DATA;
        input += header_size;
        size = covered - header_size;
        src = input;
    }
    if (input && dst && written && size >= sizeof(magic) && capacity >= 2 * min_group_range &&
        std::memcmp(input, magic, 4) == 0) {
        const auto version = get32(input + 4);
        if (version == run_version && capacity <= replay_capacity) {
            const auto workers = std::min(max_decode_workers, fg::available_threads());
            if (workers > 1) {
                auto result = restore_runs(input, size, static_cast<byte *>(dst), capacity, written, workers);
                if (result) return *result;
            }
        }
        if (version == contextual_group_version ||
            version == v7_version || striped_version(version)) {
            const auto workers = range_workers();
            if (workers > 1) {
                auto *output = static_cast<byte *>(dst);
                if (version == v7_version)
                    return decompress_parallel<v7_version>(input, size, output, capacity, written, workers);
                if (version == contextual_group_version)
                    return decompress_parallel<contextual_group_version>(input, size, output, capacity, written, workers);
                if (version == run_version)
                    return decompress_parallel<run_version>(input, size, output, capacity, written, workers);
                if (version == v16::version)
                    return decompress_parallel<v16::version>(input, size, output, capacity, written, workers);
                if (version == v16::version_v17)
                    return decompress_parallel<v16::version_v17>(input, size, output, capacity, written, workers);
                if (version == v16::version_v18)
                    return decompress_parallel<v16::version_v18>(input, size, output, capacity, written, workers);
                if (version == v16::version_v19)
                    return decompress_parallel<v16::version_v19>(input, size, output, capacity, written, workers);
                return decompress_parallel<striped_rans_version>(input, size, output, capacity, written, workers);
            }
        }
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
static fg_status compress_gpu_stream(fg_encoder &context, fg_read_fn reader,
                                     fg_write_fn writer, void *user, bool extra_read_ahead,
                                     std::unique_ptr<byte[]> *prefill_buf = nullptr,
                                     size_t prefill_size = 0) {
    auto *encoder = context.gpu;
    const auto preset = context.preset;
    const bool fbw = is_fbw(preset);
    // Ranked and pipelined CUDA file jobs can borrow output. Others keep separate output
    // slots so a single encoder can run while the writer drains its last batch.
    const bool gpu_ranked = preset == FG_HIGH || preset == FG_FAST;
    const bool borrow = gpu_ranked || (extra_read_ahead && !fbw);
    const auto *header = encoding_magic(context);
    const size_t header_size = fbw ? sizeof(fbw_magic) : sizeof(magic);
    const size_t end_size = fbw ? 4 : record;
    const unsigned chunk_size = preset == FG_EXTREME ? gpu_extreme_limit(*encoder) :
                                fbw ? fbw_block_size : batch;
    const bool reusable = extra_read_ahead && borrow;
    constexpr unsigned shared_stride = batch + (batch / min_tile) * record;
    byte *pinned = reusable ? context.stream_upload : nullptr;
    std::unique_ptr<byte[]> adopted = (!pinned && prefill_buf && *prefill_buf)
        ? std::move(*prefill_buf) : nullptr;
    StreamBuffer first(chunk_size, borrow, pinned, reusable, std::move(adopted));
    if (!first.ready(borrow)) return FG_NO_MEMORY;
    fg_status status = FG_OK;
    if (prefill_buf) {
        if (pinned && *prefill_buf) {
            std::memcpy(first.input, prefill_buf->get(), prefill_size);
            prefill_buf->reset();
        }
        first.size = prefill_size;
    } else {
        status = writer(user, header, header_size);
        if (status != FG_OK) return status;
        status = fill(reader, user, first.input, chunk_size, first.size);
        if (status != FG_OK) return status;
    }
    const auto serial = [&]() {
        while (first.size) {
            first.encode(encoder);
            if (first.status != FG_OK) return first.status;
            status = writer(user, first.output, first.packed);
            if (status != FG_OK) return status;
            if (first.size < chunk_size) break;
            status = fill(reader, user, first.input, chunk_size, first.size);
            if (status != FG_OK) return status;
        }
        return writer(user, end, end_size);
    };
    if (first.size < chunk_size) return serial();

    // Reuse an existing pinned upload slab immediately on warm encoders.
    // On cold encoders, defer allocating the 24 MiB slab until the stream
    // actually continues past two full batches (16 MiB) so short files skip
    // page-locking overhead while keeping two-queue overlap.
    bool transient_registered = false;
    const auto free_upload = [encoder, &transient_registered](byte *buffer) {
        gpu_free_upload_slab(*encoder, buffer, transient_registered);
    };
    std::unique_ptr<byte, decltype(free_upload)> transient(nullptr, free_upload);
    std::optional<StreamBuffer> second(std::in_place, chunk_size, borrow,
                                       pinned ? pinned + shared_stride : nullptr, reusable && pinned);
    std::optional<StreamBuffer> third;
    std::optional<StreamWorker> worker;
    if (!second->ready(borrow) || !start_stream_worker(worker, encoder)) {
        second.reset();
        return serial();
    }
    auto *current = &first, *ahead = &*second;
    try {
        std::unique_ptr<GpuEncoder, decltype(&gpu_destroy)> peer(nullptr, gpu_destroy);
        std::optional<StreamWorker> peer_worker;
        auto *current_worker = &*worker, *ahead_worker = &*worker;
        worker->submit(*current);
        bool checked_peer = false;
        unsigned full_batches = 1u;
        for (;;) {
            ahead->size = 0;
            if (current->size == chunk_size) {
                status = fill(reader, user, ahead->input, chunk_size, ahead->size);
                if (status != FG_OK) return status;
                if (ahead->size == chunk_size) ++full_batches;
            }
            if (!fbw && !checked_peer && ahead->size == chunk_size) {
                checked_peer = true;
                GpuEncoder *context = nullptr;
                const bool share_staging = reusable && pinned;
                if (gpu_create_peer(&context, *encoder, share_staging) == FG_OK) {
                    peer.reset(context);
                    if (start_stream_worker(peer_worker, context)) ahead_worker = &*peer_worker;
                    else peer.reset();
                    if (peer_worker && share_staging && gpu_ranked) {
                        third.emplace(chunk_size, borrow, pinned + 2 * shared_stride, true);
                        return compress_three_pinned_slots(*current, *ahead, *third, *current_worker,
                                                           *ahead_worker, reader, writer, user);
                    }
                }
            }
            if (!fbw && !pinned && peer_worker && full_batches >= 3u && ahead->size == chunk_size) {
                if (reusable) {
                    const unsigned slots = gpu_ranked ? 3 : 2;
                    pinned = context.stream_upload = gpu_allocate_upload_slab(
                        *encoder, slots * shared_stride, context.stream_registered);
                } else if (borrow) {
                    transient.reset(gpu_allocate_upload_slab(*encoder, 2 * batch, transient_registered));
                    pinned = transient.get();
                }
                if (pinned && reusable && gpu_ranked) {
                    std::memcpy(pinned + shared_stride, ahead->input, ahead->size);
                    ahead->input = pinned + shared_stride;
                    ahead->shared_staging = pinned + shared_stride;
                    ahead->owned_input.reset();
                    // Finish current (on its old pageable buffer), emit it, and hand off
                    // into the three-slot pinned pipeline with ahead as slot 1 and a new batch.
                    ahead_worker->submit(*ahead);
                    current_worker->wait();
                    if (current->status != FG_OK) return current->status;
                    status = writer(user, current->output, current->packed);
                    if (status != FG_OK) return status;
                    current->input = pinned;
                    current->shared_staging = pinned;
                    current->owned_input.reset();
                    status = fill(reader, user, current->input, chunk_size, current->size);
                    if (status != FG_OK) {
                        ahead_worker->wait();
                        return status;
                    }
                    if (!current->size) {
                        ahead_worker->wait();
                        if (ahead->status != FG_OK) return ahead->status;
                        status = writer(user, ahead->output, ahead->packed);
                        return status == FG_OK ? writer(user, end, end_size) : status;
                    }
                    if (current->size < chunk_size) {
                        current_worker->submit(*current);
                        ahead_worker->wait();
                        if (ahead->status != FG_OK) {
                            current_worker->wait();
                            return ahead->status;
                        }
                        status = writer(user, ahead->output, ahead->packed);
                        current_worker->wait();
                        if (status != FG_OK) return status;
                        if (current->status != FG_OK) return current->status;
                        status = writer(user, current->output, current->packed);
                        return status == FG_OK ? writer(user, end, end_size) : status;
                    }
                    third.emplace(chunk_size, borrow, pinned + 2 * shared_stride, true);
                    return compress_three_pinned_slots(*ahead, *current, *third, *ahead_worker,
                                                       *current_worker, reader, writer, user);
                }
            }
            if (ahead->size && ahead_worker != current_worker) ahead_worker->submit(*ahead);
            current_worker->wait();
            if (current->status != FG_OK) return current->status;
            if (pinned && current->owned_input) {
                const size_t slot_stride = reusable ? shared_stride : batch;
                current->input = pinned + (current == &first ? 0 : slot_stride);
                if (reusable) current->shared_staging = current->input;
                current->owned_input.reset();
            }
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

struct CpuStreamBatch {
    byte *input, *output;
    size_t capacity, size;
    bool reset_history;
    unsigned packed = 0;
    fg_status status = FG_OK;

    void encode(CpuEncoder *encoder) {
        status = cpu_compress(encoder, input, unsigned(size), output, capacity,
                              &packed, reset_history);
    }
};

// A full High batch uses up to 16 independent partitions. Overlap two
// batches only when there is room for both sets of compression workers.
static bool can_overlap_high() {
    return available_threads() >= 32u;
}

static fg_status compress_cpu_pipelined(StreamWorkerFor<CpuEncoder, CpuStreamBatch> &worker,
                                         CpuStreamBatch &first, CpuStreamBatch &second, fg_preset preset,
                                         fg_read_fn reader, fg_write_fn writer, void *user) {
    auto *current = &first, *ahead = &second;
    using Worker = StreamWorkerFor<CpuEncoder, CpuStreamBatch>;
    // Both workers join before their contexts and the caller's buffers
    // are destroyed, including on early returns from either callback.
    std::unique_ptr<CpuEncoder, decltype(&cpu_destroy)> context(nullptr, cpu_destroy);
    std::optional<Worker> peer;
    Worker *active = &worker, *next = &worker;
    active->submit(*current);
    for (;;) {
        ahead->size = 0;
        if (current->size == batch) {
            const auto status = fill(reader, user, ahead->input, batch, ahead->size);
            if (status != FG_OK) return status;
        }
        if (!current->reset_history && preset == FG_HIGH && ahead->size == batch && can_overlap_high()) {
            CpuEncoder *cpu = nullptr;
            if (cpu_create(&cpu, FG_HIGH) == FG_OK) {
                context.reset(cpu);
                if (start_stream_worker(peer, cpu)) next = &*peer;
            }
        }
        if (ahead->size && next != active) next->submit(*ahead);
        active->wait();
        if (current->status != FG_OK) return current->status;
        if (ahead->size && next == active) next->submit(*ahead);
        const auto status = writer(user, current->output, current->packed);
        if (status != FG_OK) return status;
        if (!ahead->size) return writer(user, end, record);
        current->reset_history = true;
        std::swap(current, ahead);
        std::swap(active, next);
    }
}

static fg_status compress_stream(fg_encoder *encoder, fg_read_fn reader,
                                 fg_write_fn writer, void *user, bool extra_read_ahead) {
    if (!encoder || !reader || !writer) return FG_INVALID_ARGUMENT;
    const bool fbw = is_fbw(encoder->preset);
#ifdef FG_CUDA
    if (encoder->gpu) {
        // Streaming manages its own read-ahead slots.
        encoder->buffer_pool.reset();
        for (auto &peer : encoder->buffer_peers) peer.reset();
        return compress_gpu_stream(*encoder, reader, writer, user, extra_read_ahead);
    }
#endif
    const byte *header = encoding_magic(*encoder);
    const size_t end_size = fbw ? 4 : record;
    auto status = writer(user, header, fbw ? sizeof(fbw_magic) : sizeof(magic));
    if (status != FG_OK) return status;

    const size_t input_limit = encoder->preset == FG_EXTREME ? fbw_block_size : batch;
    auto &buffer = encoder->stream_in;
    size_t size = 0;
    for (size_t limit = 64u << 10;; limit = std::min<size_t>(input_limit, limit * 4)) {
        if (limit > encoder->stream_in_capacity) {
            std::unique_ptr<byte[]> larger(new (std::nothrow) byte[limit]);
            if (!larger) return FG_NO_MEMORY;
            if (size) std::memcpy(larger.get(), buffer.get(), size);
            buffer = std::move(larger);
            encoder->stream_in_capacity = limit;
        }
        size_t rest;
        status = fill(reader, user, buffer.get() + size, limit - size, rest);
        if (status != FG_OK) return status;
        size += rest;
        if (size < limit || size == input_limit) break;
    }
    if (!size) return writer(user, end, end_size);
    byte *input = buffer.get();
    const size_t capacity = fg_compress_bound(size);
    auto &output = encoder->stream_out;
    if (capacity > encoder->stream_out_capacity) {
        std::unique_ptr<byte[]> larger(new (std::nothrow) byte[capacity]);
        if (!larger) return FG_NO_MEMORY;
        output = std::move(larger);
        encoder->stream_out_capacity = capacity;
    }
    if (extra_read_ahead && !fbw && size == batch) {
        std::unique_ptr<byte[]> next_input(new (std::nothrow) byte[batch]);
        std::unique_ptr<byte[]> next_output(new (std::nothrow) byte[capacity]);
        if (next_input && next_output) {
            CpuStreamBatch first{input, output.get(), capacity, size, false};
            CpuStreamBatch second{next_input.get(), next_output.get(), capacity, 0, true};
            std::optional<StreamWorkerFor<CpuEncoder, CpuStreamBatch>> worker;
            if (start_stream_worker(worker, encoder->cpu))
                return compress_cpu_pipelined(*worker, first, second, encoder->preset, reader, writer, user);
        }
    }
    bool reset_history = false;
    while (size) {
        unsigned packed = 0;
        status = cpu_compress(encoder->cpu, input, unsigned(size), output.get(), capacity,
                              &packed, reset_history);
        if (status != FG_OK) return status;
        status = writer(user, output.get(), packed);
        if (status != FG_OK) return status;
        if (size < input_limit) break;
        reset_history = true;
        status = fill(reader, user, input, input_limit, size);
        if (status != FG_OK) return status;
    }
    return writer(user, end, end_size);
}

fg_status fg_compress_stream(fg_encoder *encoder, fg_read_fn reader, fg_write_fn writer, void *user) {
    return compress_stream(encoder, reader, writer, user, false);
}

fg_status fg_compress_stream_pipelined(fg_encoder *encoder, fg_read_fn reader, fg_write_fn writer, void *user) {
    return compress_stream(encoder, reader, writer, user, true);
}

template<class EmitFn>
static fg_status run_checked_stream(fg_read_fn reader, fg_write_fn writer, void *user, EmitFn &&emit) {
    struct CheckedStream {
        fg_read_fn read;
        fg_write_fn write;
        void *user;
        fg_checksum::Digest digest;
    } ctx{reader, writer, user, {}};
    auto status = ctx.digest.start();
    if (status != FG_OK) return status;
    status = writer(user, fg_checksum::header, sizeof(fg_checksum::header));
    if (status != FG_OK) return status;
    auto checked_read = [](void *opaque, void *data, size_t capacity, size_t *count) -> fg_status {
        auto &state = *static_cast<CheckedStream *>(opaque);
        return state.read(state.user, data, capacity, count);
    };
    auto checked_write = [](void *opaque, const void *data, size_t size) -> fg_status {
        auto &state = *static_cast<CheckedStream *>(opaque);
        const auto result = state.digest.add(data, size);
        return result == FG_OK ? state.write(state.user, data, size) : result;
    };
    status = emit(checked_read, checked_write, &ctx);
    if (status != FG_OK) return status;
    const auto footer = ctx.digest.finish();
    return writer(user, footer.digest, fg_checksum::footer_size);
}

fg_status fg_compress_stream_checked(fg_encoder *encoder, fg_read_fn reader,
                                     fg_write_fn writer, void *user, int pipelined) {
    if (!encoder || !reader || !writer) return FG_INVALID_ARGUMENT;
    return run_checked_stream(reader, writer, user, [&](fg_read_fn r, fg_write_fn w, void *u) {
        return compress_stream(encoder, r, w, u, pipelined != 0);
    });
}

static fg_status decompress_stream_serial(fg_read_fn reader, fg_write_fn writer, void *user,
                                          unsigned version) {
    byte header[record];
    size_t got;
    fg_status status;
    SharedRansGroup shared;
    v16::CpuGroup shared_v16;
    const unsigned capacity = history_capacity(version);
    std::unique_ptr<byte[]> input, output, bcj_tmp;
    unsigned history = 0;
    int batch_bcj = -1;
    while (true) {
        status = fill(reader, user, header, record, got);
        if (status != FG_OK) return status;
        if (got != record) return FG_BAD_DATA;
        const Record info(header, version);
        const bool group_ok = info.is_v16
            ? shared_v16.valid(info.raw, info.linked, info.shared_rans, info.shared_tables)
            : shared.valid(info);
        if (!info.valid(history) || !group_ok) return FG_BAD_DATA;
        if (!info.raw) {
            byte trailing;
            status = fill(reader, user, &trailing, 1, got);
            if (status != FG_OK) return status;
            return got == 0 ? FG_OK : FG_BAD_DATA;
        }
        if (!input) {
            input.reset(new (std::nothrow) byte[largest_record + v16::v18_max_table_bytes]);
            if (!input) return FG_NO_MEMORY;
        }
        status = fill(reader, user, input.get(), info.packed, got);
        if (status != FG_OK) return status;
        if (got != info.packed) return FG_BAD_DATA;
        if (!output) {
            output.reset(new (std::nothrow) byte[capacity]);
            if (!output) return FG_NO_MEMORY;
        }
        if (!info.linked && !info.context_group) {
            history = 0;
            batch_bcj = -1;
        }
        bool rec_bcj = false;
        status = info.shared_rans
            ? (info.is_v16
                   ? shared_v16.decode(input.get(), info.packed, output.get() + history, info.raw,
                                       history, info.checksum, info.shared_tables, info.is_v17, &rec_bcj, info.is_v18, info.is_v19)
                   : shared.decode(input.get(), output.get() + history, info, history,
                                   ignore_literals{}))
            : decode(input.get(), output.get() + history, info, history);
        if (status != FG_OK) return status;
        if (info.is_v17) {
            const int flag = rec_bcj ? 1 : 0;
            if (batch_bcj == -1) batch_bcj = flag;
            else if (batch_bcj != flag) return FG_BAD_DATA;
        }
        if (info.is_v16) shared_v16.finish_record();
        else shared.finish_record();
        const byte *emit_ptr = output.get() + history;
        if (rec_bcj) {
            if (!bcj_tmp) {
                bcj_tmp.reset(new (std::nothrow) byte[v16::sb_bytes]);
                if (!bcj_tmp) return FG_NO_MEMORY;
            }
            std::memcpy(bcj_tmp.get(), emit_ptr, info.raw);
            v16::bcj_x86_range(bcj_tmp.get(), info.raw, history, false);
            if (adler32(bcj_tmp.get(), info.raw) != info.checksum) return FG_BAD_DATA;
            emit_ptr = bcj_tmp.get();
        }
        status = writer(user, emit_ptr, info.raw);
        if (status != FG_OK) return status;
        history += info.raw;
    }
}

namespace {
// Keep a bounded working set even for many tiny records or long linked chains.
// If a range would exceed either limit, replay it through the serial decoder.
constexpr unsigned stream_decode_workers = 16;
constexpr size_t stream_decode_raw = group_size;
constexpr size_t short_range = 1u << 20;
constexpr size_t stream_cache_max_bytes = 64u << 20;

struct StreamDecodeSlot {
    std::unique_ptr<byte[]> owned_input, output;
    size_t input_cap = 0, output_cap = 0;
    byte *input = nullptr;
    size_t packed = 0, raw = 0, written = 0;
    unsigned version = 0;
    unsigned sub_workers = 1u;
    fg_status status = FG_OK;
    bool coded = false;
    bool done = true;

    // Publish only complete, verified records. Later records can read
    // this prefix as history but never write to it. The caller takes one
    // snapshot, then waits for completion before touching written/status.
    std::atomic<size_t> ready{0};

    bool ensure_input(size_t need, size_t max_cap, size_t initial_hint) {
        if (input && !owned_input) return need <= max_cap; // externally pinned GPU staging
        if (owned_input && input_cap >= need) {
            input = owned_input.get();
            return true;
        }
        if (need > max_cap) return false;
        size_t cap = std::max(need, initial_hint);
        if (input_cap && cap < input_cap * 2u) cap = input_cap * 2u;
        cap = std::min(cap, max_cap);
        std::unique_ptr<byte[]> next(new (std::nothrow) byte[cap]);
        if (!next) return false;
        if (packed && owned_input) std::memcpy(next.get(), owned_input.get(), packed);
        owned_input = std::move(next);
        input = owned_input.get();
        input_cap = cap;
        return true;
    }

    bool ensure_output(size_t need, size_t max_cap) {
        if (output && output_cap >= need) return true;
        if (need > max_cap) return false;
        size_t cap = std::max(need, size_t(512u << 10));
        if (output_cap && cap < output_cap * 2u) cap = output_cap * 2u;
        cap = std::min(cap, max_cap);
        std::unique_ptr<byte[]> next(new (std::nothrow) byte[cap]);
        if (!next) return false;
        output = std::move(next);
        output_cap = cap;
        return true;
    }

    size_t retained_bytes() const noexcept {
        return (owned_input ? input_cap : 0u) + (output ? output_cap : 0u);
    }

    void reset_buffers() noexcept {
        owned_input.reset();
        output.reset();
        input = nullptr;
        input_cap = output_cap = 0;
    }

    void run() {
        status = decompress_records<true>(input, packed, output.get(), raw, &written,
                                         version, false, ignore_literals{},
                                         striped_version(version) ? &ready : nullptr,
                                         sub_workers);
    }
};
} // namespace

namespace fg {
struct StreamDecodeBank {
    std::array<StreamDecodeSlot, stream_decode_workers> slots;

    void trim_to(size_t budget) noexcept {
        size_t total = 0;
        for (auto &s : slots) {
            if (!s.owned_input) s.input = nullptr;
            total += s.retained_bytes();
        }
        if (total <= budget) return;
        for (size_t i = slots.size(); i > 0 && total > budget; --i) {
            auto &s = slots[i - 1];
            const size_t had = s.retained_bytes();
            if (!had) continue;
            s.reset_buffers();
            total -= had;
        }
    }
};

void destroy_stream_bank(StreamDecodeBank *bank) noexcept { delete bank; }
} // namespace fg

namespace {
class StreamSlotCache {
    std::mutex mutex_;
    std::unique_ptr<fg::StreamDecodeBank> cached_;

public:
    std::unique_ptr<fg::StreamDecodeBank> acquire() {
        std::unique_ptr<fg::StreamDecodeBank> bank;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            bank = std::move(cached_);
        }
        if (!bank) bank.reset(new (std::nothrow) fg::StreamDecodeBank);
        if (bank) {
            const uint64_t memlim = fg::decode_memlimit();
            if (memlim > 0) bank->trim_to(memlim < (32ULL << 20) ? 0u : std::min<size_t>(stream_cache_max_bytes, size_t(memlim / 2)));
        }
        return bank;
    }

    void release(std::unique_ptr<fg::StreamDecodeBank> bank) noexcept {
        if (!bank) return;
        const uint64_t memlim = fg::decode_memlimit();
        const size_t budget = memlim > 0
            ? (memlim < (32ULL << 20) ? 0u : std::min<size_t>(stream_cache_max_bytes, size_t(memlim / 2)))
            : stream_cache_max_bytes;
        if (budget == 0) return;
        bank->trim_to(budget);
        std::lock_guard<std::mutex> lock(mutex_);
        if (!cached_) cached_ = std::move(bank);
    }

    void trim() noexcept {
        std::unique_ptr<fg::StreamDecodeBank> drop;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            drop = std::move(cached_);
        }
    }
};

StreamSlotCache &stream_slot_cache() {
    static StreamSlotCache cache;
    return cache;
}
} // namespace

namespace fg {
void trim_stream_decode_cache() noexcept { stream_slot_cache().trim(); }
} // namespace fg

namespace {
// Shared lazy worker pool for a single pipelined stream decode.
// Spawns workers only when all existing workers are busy, avoiding 16-thread
// spawn storms on fast verbatim/small streams while saturating all cores on
// large coded streams. Destructor joins all workers before slot storage exits.
class StreamDecodePool {
    StreamDecodeSlot *slots_;
    unsigned max_workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_cv_;
    std::array<unsigned, stream_decode_workers> queue_{};
    unsigned q_head_ = 0, q_tail_ = 0, q_count_ = 0;
    unsigned idle_ = 0;
    bool closing_ = false;
    bool can_spawn_ = true;
    std::vector<std::thread> workers_;

    void worker_loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ++idle_;
            wake_.wait(lock, [&] { return closing_ || q_count_ > 0; });
            --idle_;
            if (closing_) return;
            const unsigned idx = queue_[q_head_];
            q_head_ = (q_head_ + 1) % stream_decode_workers;
            --q_count_;
            lock.unlock();
            slots_[idx].run();
            lock.lock();
            slots_[idx].done = true;
            done_cv_.notify_one();
        }
    }

public:
    StreamDecodePool(StreamDecodeSlot *slots, unsigned max_workers)
        : slots_(slots), max_workers_(std::min(max_workers, stream_decode_workers)) {}

    ~StreamDecodePool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closing_ = true;
        }
        wake_.notify_all();
        for (auto &t : workers_) t.join();
    }

    bool has_workers() const noexcept { return !workers_.empty(); }

    bool submit(unsigned idx, bool allow_spawn) {
        std::unique_lock<std::mutex> lock(mutex_);
        slots_[idx].done = false;
        // Ramp quickly up to 8 workers (single CCD on multi-chiplet CPUs), then
        // only spawn additional workers when a real backlog (q_count_ >= 4) proves
        // the decode stage is outpacing 8 cores.
        const unsigned soft_cap = std::min(max_workers_, 8u);
        const bool want_worker = workers_.size() < soft_cap
            ? (q_count_ >= idle_)
            : (idle_ == 0 && q_count_ >= 4u);
        const bool need_worker = want_worker && (workers_.size() < max_workers_) &&
                                 can_spawn_ && allow_spawn;
        if (need_worker) {
            lock.unlock();
            bool ok = false;
            try {
                workers_.emplace_back(&StreamDecodePool::worker_loop, this);
                ok = true;
            } catch (const std::system_error &) {
                can_spawn_ = false;
            } catch (const std::bad_alloc &) {
                can_spawn_ = false;
            }
            lock.lock();
            if (!ok && workers_.empty()) {
                slots_[idx].done = true;
                return false;
            }
        }
        if (workers_.empty()) {
            slots_[idx].done = true;
            return false;
        }
        queue_[q_tail_] = idx;
        q_tail_ = (q_tail_ + 1) % stream_decode_workers;
        ++q_count_;
        lock.unlock();
        wake_.notify_one();
        return true;
    }

    void wait(unsigned idx) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&] { return slots_[idx].done; });
    }
};

struct StreamDecodeScan {
    fg_read_fn reader;
    fg_write_fn writer;
    void *user;
    unsigned version;
    byte header[record + 1];
    size_t header_bytes = 0;
    fg_status read_status = FG_OK;
    bool eof = false;

    DecodeRangeEnd stage(StreamDecodeSlot &slot, size_t limit) {
        unsigned history = 0;
        const size_t max_input = limit + (limit >> 4);
        const size_t init_hint = version == contextual_group_version ? (256u << 10)
                               : version == v7_version ? (512u << 10)
                               : max_input;
        slot.version = version;
        slot.packed = slot.raw = slot.written = 0;
        slot.coded = false;
        size_t target = version == contextual_group_version ? (2u << 20)
                      : version == v7_version ? (2u << 20)
                      : min_decode_range;
        for (;;) {
            if (header_bytes == 0) {
                read_status = fill(reader, user, header, record, header_bytes);
                if (read_status != FG_OK || header_bytes != record) {
                    eof = read_status == FG_OK;
                    return DecodeRangeEnd::serial;
                }
            }
            const Record info(header, version);
            if (!info.valid(history)) return DecodeRangeEnd::serial;
            if (info.raw == 0) {
                size_t tail;
                read_status = fill(reader, user, header + record, 1, tail);
                header_bytes += tail;
                eof = read_status == FG_OK && tail == 0;
                return eof ? DecodeRangeEnd::terminal : DecodeRangeEnd::serial;
            }
            const size_t bytes = record + info.packed;
            const bool over_limit = info.raw > limit - slot.raw ||
                                    bytes > max_input - slot.packed;
            const bool carries_history = info.linked || info.context_group;
            if (version == contextual_group_version) {
                if (info.context_group) target = std::min(target, min_group_range);
                else if (info.packed != info.raw) target = std::min(target, size_t(1u << 20));
            } else if (version == v7_version) {
                if (info.entropy || info.split) target = std::min(target, min_group_range);
                else if (info.packed != info.raw) target = std::min(target, size_t(1u << 20));
            }
            if (!carries_history && (slot.raw >= target || over_limit))
                return DecodeRangeEnd::next;
            if (over_limit) return DecodeRangeEnd::serial;
            if (!slot.ensure_input(slot.packed + bytes, max_input, init_hint))
                return DecodeRangeEnd::serial;
            std::memcpy(slot.input + slot.packed, header, record);
            header_bytes = 0;
            size_t got;
            read_status = fill(reader, user, slot.input + slot.packed + record,
                               info.packed, got);
            slot.packed += record + got;
            if (read_status != FG_OK || got != info.packed) {
                eof = read_status == FG_OK;
                return DecodeRangeEnd::serial;
            }
            slot.raw += info.raw;
            slot.coded |= info.packed != info.raw || info.shared_rans || info.context_group;
            history = (carries_history ? history : 0) + info.raw;
        }
    }

    fg_status replay(const StreamDecodeSlot &slot) {
        // A staged range always begins unlinked. Preserve any bytes that the
        // reader has already delivered and defer a read failure to its position.
        struct Replay {
            StreamDecodeScan &scan;
            const byte *input;
            size_t packed;
            size_t header_offset = 0;

            static fg_status read(void *user, void *dst, size_t capacity, size_t *count) {
                auto &state = *static_cast<Replay *>(user);
                auto &scan = state.scan;
                if (state.packed) {
                    *count = std::min(capacity, state.packed);
                    std::memcpy(dst, state.input, *count);
                    state.input += *count;
                    state.packed -= *count;
                    return FG_OK;
                }
                if (state.header_offset != scan.header_bytes) {
                    *count = std::min(capacity, scan.header_bytes - state.header_offset);
                    std::memcpy(dst, scan.header + state.header_offset, *count);
                    state.header_offset += *count;
                    return FG_OK;
                }
                if (scan.eof || scan.read_status != FG_OK) {
                    *count = 0;
                    return scan.read_status;
                }
                return scan.reader(scan.user, dst, capacity, count);
            }

            static fg_status write(void *user, const void *src, size_t size) {
                auto &scan = static_cast<Replay *>(user)->scan;
                return scan.writer(scan.user, src, size);
            }
        } state{*this, slot.input, slot.packed};
        return decompress_stream_serial(Replay::read, Replay::write, &state, version);
    }
};
} // namespace

static fg_status decompress_stream_parallel(fg_read_fn reader, fg_write_fn writer, void *user,
                                            unsigned workers, unsigned version,
                                            StreamAccelerator *gpu, fg_decoder *ctx = nullptr) {
    // Acquire reusable slot storage (decoder-owned, global cache, or local for GPU).
    std::unique_ptr<StreamDecodeBank> owned_bank;
    StreamDecodeBank *bank = nullptr;
    struct CacheRelease {
        std::unique_ptr<StreamDecodeBank> *owned;
        StreamDecodeBank *ctx_bank;
        bool to_cache;
        ~CacheRelease() {
            if (to_cache && owned && *owned) {
                stream_slot_cache().release(std::move(*owned));
            } else if (ctx_bank) {
                const uint64_t memlim = fg::decode_memlimit();
                if (memlim > 0) {
                    const size_t budget = memlim < (32ULL << 20) ? 0u
                        : std::min<size_t>(stream_cache_max_bytes, size_t(memlim / 2));
                    ctx_bank->trim_to(budget);
                }
            }
        }
    } release_guard{&owned_bank, nullptr, false};

    if (!gpu && ctx) {
        if (!ctx->stream_bank) ctx->stream_bank.reset(new (std::nothrow) StreamDecodeBank);
        bank = ctx->stream_bank.get();
        if (bank) {
            const uint64_t memlim = fg::decode_memlimit();
            if (memlim > 0) {
                const size_t budget = memlim < (32ULL << 20) ? 0u
                    : std::min<size_t>(stream_cache_max_bytes, size_t(memlim / 2));
                bank->trim_to(budget);
            }
            release_guard.ctx_bank = bank;
        }
    } else if (!gpu) {
        owned_bank = stream_slot_cache().acquire();
        bank = owned_bank.get();
        release_guard.to_cache = true;
    }
    if (!bank) {
        owned_bank.reset(new (std::nothrow) StreamDecodeBank);
        if (!owned_bank) return decompress_stream_serial(reader, writer, user, version);
        bank = owned_bank.get();
        release_guard.to_cache = false;
    }

    auto &slots = bank->slots;
    for (auto &s : slots) {
        if (!s.owned_input) s.input = nullptr;
        s.done = true;
    }

    StreamDecodeScan scan{reader, writer, user, version, {}};
    unsigned first = 0, count = 0;
    // For v16-v19 8 MiB linked batches, keep <= 4 pipeline slots (staying within
    // the 64 MiB slot cache to avoid mmap/munmap page-fault storms on large streams)
    // and split remaining CPU cores into intra-batch parallel super-block workers!
    const bool v16_parallel = !gpu && v16::is_v16_like(version) && workers >= 4u;
    unsigned window = v16_parallel ? std::min(4u, workers)
                    : version == contextual_group_version ? std::min(4u, workers)
                                                          : std::min<unsigned>(stream_decode_workers, workers);
    const unsigned slot_sub_workers = v16_parallel ? std::min(8u, std::max(1u, workers / window)) : 1u;

    bool queued[2]{};
    struct Drain {
        StreamAccelerator *gpu;
        bool *queued;
        ~Drain() {
            for (unsigned i = 0; i < 2; ++i)
                if (queued[i]) gpu->finish(i, nullptr);
        }
    } drain{gpu, queued};
    if (gpu) window = 2;

    // Pool is declared AFTER bank/release_guard so its destructor joins all
    // workers BEFORE bank storage is returned to cache or freed.
    std::optional<StreamDecodePool> pool;
    if (!gpu) pool.emplace(slots.data(), v16_parallel ? window : workers);

    std::array<bool, stream_decode_workers> async_slot{};
    const auto publish = [&]() {
        auto &slot = slots[first];
        const byte *output = slot.output.get();
        size_t sent = 0;
        if (gpu && queued[first]) {
            queued[first] = false;
            slot.status = gpu->finish(first, slot.output.get(), &output);
            if (slot.status == FG_OK) {
                slot.written = slot.raw;
                if (auto *pinned = gpu->finished_input(first)) {
                    slot.input = pinned;
                    slot.owned_input.reset();
                    slot.input_cap = 0;
                }
            }
        } else if (async_slot[first]) {
            if (striped_version(version)) {
                sent = slot.ready.load(std::memory_order_acquire);
                if (sent) {
                    const auto status = writer(user, slot.output.get(), sent);
                    if (status != FG_OK) return status;
                }
            }
            pool->wait(first);
            async_slot[first] = false;
        }
        if (slot.written > sent) {
            const auto status = writer(user, output + sent, slot.written - sent);
            if (status != FG_OK) return status;
        }
        first = (first + 1) % window;
        --count;
        return slot.status;
    };

    auto end = DecodeRangeEnd::next;
    while (end == DecodeRangeEnd::next) {
        if (count == window) {
            const auto status = publish();
            if (status != FG_OK) return status;
        }
        const unsigned index = (first + count) % window;
        auto &slot = slots[index];
        const auto limit = window > 4 && index && version == contextual_group_version
            ? 3 * short_range : stream_decode_raw;
        end = scan.stage(slot, limit);
        if (end == DecodeRangeEnd::serial || slot.raw == 0) break;
        if (!slot.ensure_output(slot.raw, limit)) {
            end = DecodeRangeEnd::serial;
            break;
        }
        if (gpu && slot.coded) {
            auto status = gpu->submit(index, slot.input, slot.packed, slot.output.get(),
                                      slot.raw, queued[index]);
            if (status != FG_OK) return status;
            if (queued[index]) {
                ++count;
                continue;
            }
        }
        if (pool && !pool->has_workers() && version == contextual_group_version &&
            slot.raw <= 2 * short_range)
            window = workers;
        slot.sub_workers = slot_sub_workers;
        slot.ready.store(0, std::memory_order_relaxed);
        const bool allow_async = pool && (pool->has_workers() || end == DecodeRangeEnd::next);
        if (allow_async && pool->submit(index, true)) {
            async_slot[index] = true;
        } else {
            async_slot[index] = false;
            slot.run();
        }
        ++count;
    }
    while (count) {
        const auto status = publish();
        if (status != FG_OK) return status;
    }
    if (end == DecodeRangeEnd::terminal) return FG_OK;
    pool.reset();
    return scan.replay(slots[first]);
}

static fg_status decode_stream(byte (&header)[record], fg_read_fn reader,
                               fg_write_fn writer, void *user, bool pipeline,
                               StreamAccelerator *gpu = nullptr, fg_decoder *ctx = nullptr) {
    if (std::memcmp(header, fbw_magic, 3) == 0)
        return fbw_decompress_stream(header, reader, writer, user, pipeline);
    size_t got;
    auto status = fill(reader, user, header + sizeof(fbw_magic),
                       sizeof(magic) - sizeof(fbw_magic), got);
    if (status != FG_OK) return status;
    if (got != sizeof(magic) - sizeof(fbw_magic)) return FG_BAD_DATA;
    status = read_magic(header);
    if (status != FG_OK) return status;
    const unsigned version = header[4];
    if (pipeline && (version == v7_version || version == contextual_group_version ||
                     striped_version(version))) {
        auto workers = std::min(stream_decode_workers, fg::available_threads());
        const uint64_t memlim = fg::decode_memlimit();
        if (memlim > 0) {
            // Each pipelined slot reserves up to ~17 MiB for 8 MiB linked chains,
            // though short v7/v10 ranges grow lazily to 1-2 MiB.
            if (memlim < (24ULL << 20)) workers = 1u;
            else workers = std::min(workers, std::max(1u, unsigned(memlim / (17ULL << 20))));
        }
        const bool gpu_eligible = gpu && (version == v7_version || v16::is_v16_like(version) ||
                                          version == run_version) &&
                                  (memlim == 0 || memlim >= (34ULL << 20));
        if (gpu_eligible) gpu->set_version(version);
        if (workers > 1 || gpu_eligible)
            return decompress_stream_parallel(reader, writer, user, std::max(workers, 2u), version,
                                              gpu_eligible ? gpu : nullptr, ctx);
    }
    return decompress_stream_serial(reader, writer, user, version);
}

static fg_status decompress_stream(fg_read_fn reader, fg_write_fn writer, void *user, bool pipeline,
                                   StreamAccelerator *gpu = nullptr, fg_decoder *ctx = nullptr) {
    if (!reader || !writer) return FG_INVALID_ARGUMENT;
    byte header[record];
    size_t got;
    auto status = fill(reader, user, header, sizeof(fbw_magic), got);
    if (status != FG_OK) return status;
    if (got != sizeof(fbw_magic)) return FG_BAD_DATA;
    if (!fg_checksum::has_magic(header, got))
        return decode_stream(header, reader, writer, user, pipeline, gpu, ctx);

    constexpr size_t suffix = sizeof(fg_checksum::header) - sizeof(fbw_magic);
    status = fill(reader, user, header + sizeof(fbw_magic), suffix, got);
    if (status != FG_OK) return status;
    if (got != suffix) return FG_BAD_DATA;
    if (std::memcmp(header, fg_checksum::header, sizeof(fg_checksum::header)))
        return FG_UNSUPPORTED;

    fg_checksum::Reader checked(reader, writer, user);
    status = checked.start();
    if (status != FG_OK) return status;
    status = fill(checked.read, &checked, header, sizeof(fbw_magic), got);
    if (status != FG_OK) return status;
    if (got != sizeof(fbw_magic)) return FG_BAD_DATA;
    status = decode_stream(header, checked.read, checked.write, &checked, pipeline, gpu, ctx);
    return status == FG_OK && !checked.verified() ? FG_BAD_DATA : status;
}

fg_status fg::accelerated_stream(fg_read_fn reader, fg_write_fn writer, void *user, StreamAccelerator &gpu) {
    return decompress_stream(reader, writer, user, true, &gpu);
}

fg_status fg_decompress_stream(fg_read_fn reader, fg_write_fn writer, void *user) {
    return decompress_stream(reader, writer, user, false);
}

fg_status fg_decompress_stream_pipelined(fg_read_fn reader, fg_write_fn writer, void *user) {
    return decompress_stream(reader, writer, user, true);
}

fg_status fg_decoder_decompress_stream(fg_decoder *decoder, fg_read_fn reader,
                                       fg_write_fn writer, void *user, int pipelined) {
    if (!decoder) return FG_INVALID_ARGUMENT;
    return decompress_stream(reader, writer, user, pipelined != 0, nullptr, decoder);
}

#ifdef FG_CUDA
namespace fg {

struct HybridSession {
    fg_preset preset = FG_HIGH;
    int device = -1;
    std::atomic<bool> attempted{false};
    std::atomic<bool> ready{false};
    std::atomic<bool> failed{false};
    std::atomic<bool> tearing_down{false};
    fg_encoder *gpu_enc = nullptr;
    CpuV19Encoder *cpu_v19 = nullptr;
    HybridRemoteProvider remote{};
    bool has_remote = false;
    std::thread init_thread;
    std::thread teardown_thread;
    std::mutex mu;

    HybridSession(fg_preset p, int d) : preset(p), device(d) {}

    void destroy_gpu_handles() noexcept {
        if (gpu_enc) {
            fg_encoder_destroy(gpu_enc);
            gpu_enc = nullptr;
        }
    }

    ~HybridSession() {
        // Join teardown_thread first: when started, it owns joining init_thread.
        if (teardown_thread.joinable()) teardown_thread.join();
        if (init_thread.joinable()) init_thread.join();
        destroy_gpu_handles();
        if (cpu_v19) {
            cpu_v19_destroy(cpu_v19);
            cpu_v19 = nullptr;
        }
    }
};

HybridSession *hybrid_session_create(fg_preset preset, int device) {
    return new (std::nothrow) HybridSession(preset, device);
}

void hybrid_session_set_remote(HybridSession *session, const HybridRemoteProvider *provider) {
    if (!session) return;
    std::lock_guard<std::mutex> lock(session->mu);
    if (provider && provider->start_async && provider->is_ready &&
        provider->has_failed && provider->wait_ready && provider->stream_remainder) {
        session->remote = *provider;
        session->has_remote = true;
    } else {
        session->remote = {};
        session->has_remote = false;
    }
}

void hybrid_session_start_gpu(HybridSession *session) {
    if (!session || is_fbw(session->preset)) return;
    bool expected = false;
    if (!session->attempted.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        return;
    std::lock_guard<std::mutex> lock(session->mu);
    if (session->tearing_down.load(std::memory_order_relaxed)) {
        session->failed.store(true, std::memory_order_release);
        return;
    }
    if (session->has_remote) {
        session->remote.start_async(session->remote.user);
        return;
    }
    try {
        session->init_thread = std::thread([session]() {
            fg_encoder *enc = nullptr;
            const auto st = fg_encoder_create_with_backend(&enc, session->preset, FG_BACKEND_CUDA,
                                                           session->device);
            if (st == FG_OK && enc && enc->gpu) {
                session->gpu_enc = enc;
                session->ready.store(true, std::memory_order_release);
            } else {
                if (enc) fg_encoder_destroy(enc);
                session->failed.store(true, std::memory_order_release);
            }
        });
    } catch (...) {
        session->failed.store(true, std::memory_order_release);
    }
}

bool hybrid_session_gpu_attempted(const HybridSession *session) {
    return session && session->attempted.load(std::memory_order_acquire);
}

bool hybrid_session_gpu_ready(const HybridSession *session) {
    if (!session || session->failed.load(std::memory_order_acquire) ||
        session->tearing_down.load(std::memory_order_acquire))
        return false;
    if (session->has_remote) return session->remote.is_ready(session->remote.user);
    return session->ready.load(std::memory_order_acquire);
}

bool hybrid_session_gpu_failed(const HybridSession *session) {
    if (!session) return false;
    if (session->failed.load(std::memory_order_acquire)) return true;
    if (session->has_remote) return session->remote.has_failed(session->remote.user);
    return false;
}

void hybrid_session_retire_gpu(HybridSession *session) {
    if (!session) return;
    session->failed.store(true, std::memory_order_release);
    session->ready.store(false, std::memory_order_release);
}

fg_encoder *hybrid_session_gpu_encoder(HybridSession *session) {
    if (!hybrid_session_gpu_ready(session)) return nullptr;
    return session->gpu_enc;
}

fg_encoder *hybrid_session_wait_gpu(HybridSession *session) {
    if (!session) return nullptr;
    if (!session->attempted.load(std::memory_order_acquire))
        hybrid_session_start_gpu(session);
    if (session->has_remote) {
        if (!session->failed.load(std::memory_order_acquire) &&
            !session->tearing_down.load(std::memory_order_acquire))
            session->remote.wait_ready(session->remote.user);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(session->mu);
        if (session->tearing_down.load(std::memory_order_acquire)) return nullptr;
        if (session->init_thread.joinable()) session->init_thread.join();
    }
    return hybrid_session_gpu_encoder(session);
}

void hybrid_session_begin_teardown(HybridSession *session, bool device_reset) {
    if (!session) return;
    bool expected = false;
    if (!session->tearing_down.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        return;
    session->ready.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(session->mu);
    if (!session->attempted.load(std::memory_order_acquire)) return;
    const int dev = session->device;
    // Keep init_thread owned by session until teardown_thread is constructed;
    // if thread creation throws, tear down synchronously with zero unwinding risk.
    try {
        session->teardown_thread = std::thread([session, dev, device_reset]() {
            if (session->init_thread.joinable()) session->init_thread.join();
            const bool had_gpu = session->gpu_enc != nullptr;
            session->destroy_gpu_handles();
            if (device_reset && had_gpu) gpu_device_reset(dev);
        });
    } catch (...) {
        if (session->init_thread.joinable()) session->init_thread.join();
        const bool had_gpu = session->gpu_enc != nullptr;
        session->destroy_gpu_handles();
        if (device_reset && had_gpu) gpu_device_reset(dev);
    }
}

void hybrid_session_destroy(HybridSession *session) {
    delete session;
}

namespace {
unsigned init_cpu_thread_cap() {
    const unsigned avail = std::max<unsigned>(1u, available_threads());
    // Empirically measured on Linux NVRM: <= 4 concurrent CPU threads keep cuInit
    // within ~10 ms of idle (~140 ms vs 235-360 ms at 16-24 threads).
    return avail >= 8u ? 4u : std::max<unsigned>(1u, avail / 2u);
}

double gpu_rate_prior_mbps(fg_preset preset) {
    if (preset == FG_LZ) return 5000.0;
    if (preset == FG_FAST) return 3800.0;
    return 3000.0;
}

double cpu_rate_prior_mbps(fg_preset preset, unsigned threads = 0) {
    const unsigned avail = std::max<unsigned>(1u, available_threads());
    const unsigned t = threads ? std::min(threads, avail) : avail;
    const double eff_threads = double(std::min<unsigned>(16u, t));
    if (preset == FG_LZ) return std::min(2200.0, 145.0 * eff_threads);
    if (preset == FG_FAST) return std::min(1400.0, 90.0 * eff_threads);
    return std::min(900.0, 58.0 * eff_threads);
}

struct StreamPlan {
    const byte *magic_header = magic;
    bool gpu_handoff_allowed = false;
    bool use_v19_cpu = false;
    bool wait_for_gpu_first = false;
    unsigned init_cpu_budget = 4u;
};

struct ThreadJoinGuard {
    std::thread thread;
    ~ThreadJoinGuard() {
        if (thread.joinable()) thread.join();
    }
};
} // namespace

bool hybrid_should_start_gpu(fg_preset preset, uint64_t remaining_bytes,
                             double live_cpu_mbps, bool warm) {
    if (is_fbw(preset) || remaining_bytes == 0) return false;
    const double r_gpu = gpu_rate_prior_mbps(preset);
    const double c_full = live_cpu_mbps > 1.0 ? live_cpu_mbps : cpu_rate_prior_mbps(preset);
    if (c_full >= r_gpu * 0.85) return false;
    const double b_mb = double(remaining_bytes) / 1e6;
    const double t_cpu = b_mb / c_full;
    const double factor = (preset == FG_HIGH) ? 1.05 : 0.98;
    if (warm) {
        // Warm GPU session has zero CUDA init overhead and lower fixed per-job
        // startup (~0.5 ms IPC + kernel launch) than fresh-process CPU encoder
        // setup (~1.5 ms hash-table + worker init). Keep tiny inputs on CPU.
        const double min_warm_mb = (preset == FG_LZ) ? 1.0 : 0.25;
        if (b_mb < min_warm_mb) return false;
        constexpr double ipc_sec = 0.0005;
        constexpr double cpu_setup_sec = 0.0015;
        const double t_warm = b_mb / r_gpu + ipc_sec;
        return t_warm <= (t_cpu + cpu_setup_sec) * factor;
    }
    // With 4-thread init cap, cold NVRM primary context + prewarm completes in ~145 ms.
    constexpr double init_sec = 0.145;
    constexpr double tear_sec = 0.015;
    if (t_cpu <= init_sec) return false;
    const double c_capped = std::min(c_full, cpu_rate_prior_mbps(preset, init_cpu_thread_cap()));
    const double prefix_mb = (preset == FG_FAST && remaining_bytes >= (192ULL << 20))
        ? 0.0 : c_capped * init_sec;
    const double after_init = std::max(0.0, b_mb - prefix_mb);
    if (after_init < 24.0) return false;
    const double t_hybrid = init_sec + after_init / r_gpu + tear_sec;
    // High gains ~3% compression density from GPU v19; prefer GPU when wall time is tied or better.
    return t_hybrid <= t_cpu * factor;
}

static fg_status hybrid_compress_stream_inner(HybridSession *session, const HybridOptions &opt,
                                              fg_read_fn reader, fg_write_fn writer, void *user,
                                              HybridReport *report) {
    HybridReport local_report{};
    if (!report) report = &local_report;
    *report = {};
    if (!session || !reader || !writer || is_fbw(opt.preset)) return FG_INVALID_ARGUMENT;

    const unsigned chunk_size = batch; // 8 MiB
    const size_t out_cap = fg_compress_bound(chunk_size);

    std::unique_ptr<byte[]> buf_in0(new (std::nothrow) byte[chunk_size]);
    std::unique_ptr<byte[]> buf_out0;
    if (!buf_in0) return FG_NO_MEMORY;

    // Early predictive GPU launch from known size or folder hint BEFORE reading Batch 0.
    const bool warm_at_entry = !opt.force_no_gpu && hybrid_session_gpu_ready(session);
    report->gpu_session_warm = warm_at_entry;
    const uint64_t early_est = opt.known_size ? opt.known_size : opt.remaining_hint;
    if (!opt.force_no_gpu && !hybrid_session_gpu_attempted(session) && early_est > 0 &&
        hybrid_should_start_gpu(opt.preset, early_est, 0.0, warm_at_entry)) {
        hybrid_session_start_gpu(session);
    }
    report->gpu_attempted = hybrid_session_gpu_attempted(session) || warm_at_entry;

    size_t cur_size = 0;
    auto status = fill(reader, user, buf_in0.get(), chunk_size, cur_size);
    if (status != FG_OK) return status;

    const bool eof_after_first = (cur_size < chunk_size);
    const bool gpu_ready_now = !opt.force_no_gpu && hybrid_session_gpu_ready(session);
    const bool gpu_failed_now = hybrid_session_gpu_failed(session);
    const uint64_t effective_est = early_est ? early_est : (eof_after_first ? cur_size : 0);

    // Authoritative immutable StreamPlan: every subsequent launch, handoff, fallback,
    // and tail decision strictly obeys this committed wire-format contract.
    StreamPlan plan{};
    plan.init_cpu_budget = init_cpu_thread_cap();
    const bool warm_worth_gpu = gpu_ready_now &&
        (effective_est == 0 || hybrid_should_start_gpu(opt.preset, effective_est, 0.0, true));
    const bool can_use_gpu = !opt.force_no_gpu && !gpu_failed_now &&
        (warm_worth_gpu || hybrid_session_gpu_attempted(session) ||
         (!eof_after_first && opt.known_size == 0));
    plan.gpu_handoff_allowed = can_use_gpu;
    if (opt.preset == FG_HIGH) {
        plan.use_v19_cpu = can_use_gpu;
        plan.magic_header = can_use_gpu ? v16::magic_v19 : magic_v10;
    } else if (opt.preset == FG_FAST) {
        plan.magic_header = can_use_gpu ? v16::magic_v17 : magic;
        // For large known-size Fast files (>= 192 MiB), wait for uncontended GPU init
        // after prefetching Batch 0 so 100% of the stream achieves GPU v17 density.
        plan.wait_for_gpu_first = can_use_gpu && !gpu_ready_now &&
            opt.known_size >= (192ULL << 20) && hybrid_session_gpu_attempted(session);
    } else {
        plan.magic_header = magic;
    }

    status = writer(user, plan.magic_header, sizeof(magic));
    if (status != FG_OK) return status;
    if (cur_size == 0) return writer(user, end, record);

    if (plan.wait_for_gpu_first) {
        (void)hybrid_session_wait_gpu(session);
        report->gpu_init_failed = hybrid_session_gpu_failed(session);
    }

    // Determine active per-batch CPU concurrency budget: cap to <= 4 threads ONLY while
    // async CUDA init is actively in flight; restore full threads otherwise.
    auto active_cpu_threads = [&]() -> unsigned {
        if (hybrid_session_gpu_attempted(session) &&
            !hybrid_session_gpu_ready(session) &&
            !hybrid_session_gpu_failed(session) &&
            !session->tearing_down.load(std::memory_order_acquire)) {
            return plan.init_cpu_budget;
        }
        return 0u; // Full available threads.
    };

    // Lazy CPU encoder handle (reused across batches & files in session).
    std::unique_ptr<CpuEncoder, decltype(&cpu_destroy)> cpu_enc(nullptr, cpu_destroy);
    auto encode_cpu_batch = [&](const byte *in, unsigned sz, byte *out, size_t cap,
                                unsigned &packed, bool reset_hist, unsigned thread_cap) -> fg_status {
        if (opt.preset == FG_HIGH && plan.use_v19_cpu) {
            if (!session->cpu_v19) {
                const auto cs = cpu_v19_create(&session->cpu_v19);
                if (cs != FG_OK) return cs;
            }
            return cpu_v19_compress(session->cpu_v19, in, sz, out, cap, &packed, thread_cap);
        }
        if (!cpu_enc) {
            CpuEncoder *raw = nullptr;
            const auto cs = cpu_create(&raw, opt.preset);
            if (cs != FG_OK) return cs;
            cpu_enc.reset(raw);
        }
        return cpu_compress(cpu_enc.get(), in, sz, out, cap, &packed, reset_hist, thread_cap);
    };

    double live_cpu_mbps = 0.0;
    double cpu_busy_ms = 0.0;
    uint64_t committed_bytes = 0;
    bool gpu_disabled_midstream = opt.force_no_gpu || !plan.gpu_handoff_allowed;
    bool reset_hist = false;

    // Optional second CPU input/output buffer for overlapped I/O + encoding on multi-batch streams.
    std::unique_ptr<byte[]> buf_in1;
    std::unique_ptr<byte[]> buf_out1;
    bool prev_valid = false;
    size_t prev_packed = 0;

    while (cur_size > 0) {
        // Hand off directly to the battle-tested overlapped GPU pipeline once ready!
        if (!gpu_disabled_midstream && plan.gpu_handoff_allowed &&
            hybrid_session_gpu_ready(session)) {
            if (prev_valid) {
                status = writer(user, buf_out1.get(), prev_packed);
                if (status != FG_OK) return status;
                prev_valid = false;
            }
            if (session->has_remote) {
                struct CpuFallbackCtx {
                    decltype(encode_cpu_batch) *encode_fn;
                    bool reset_hist;
                } fctx{&encode_cpu_batch, reset_hist};
                auto cpu_cb = [](void *opaque, const byte *in, unsigned sz, byte *out,
                                 size_t cap, unsigned *packed) -> fg_status {
                    auto &c = *static_cast<CpuFallbackCtx *>(opaque);
                    const auto st = (*c.encode_fn)(in, sz, out, cap, *packed, c.reset_hist, 0u);
                    c.reset_hist = true;
                    return st;
                };
                uint64_t rem_gpu = 0, rem_cpu = 0;
                const auto rs = session->remote.stream_remainder(
                    session->remote.user, opt.preset, buf_in0.get(), cur_size,
                    reader, writer, user, cpu_cb, &fctx, &rem_gpu, &rem_cpu);
                if (rs == FG_OK) {
                    status = writer(user, end, record);
                    if (status != FG_OK) return status;
                    report->gpu_used = rem_gpu > 0;
                    report->gpu_bytes += rem_gpu;
                    report->cpu_bytes += rem_cpu;
                    report->gpu_attempted = true;
                    report->gpu_init_failed = (rem_gpu == 0);
                    return FG_OK;
                }
                if (rs == FG_UNSUPPORTED) {
                    // Remote helper was busy or unavailable before writing any bytes:
                    // fall back cleanly to local in-process hybrid CUDA (if still profitable) or CPU.
                    session->has_remote = false;
                    session->attempted.store(false, std::memory_order_release);
                    session->ready.store(false, std::memory_order_release);
                    session->failed.store(false, std::memory_order_release);
                    const uint64_t left = opt.known_size > committed_bytes
                        ? (opt.known_size - committed_bytes)
                        : (opt.remaining_hint > committed_bytes ? (opt.remaining_hint - committed_bytes) : 0);
                    if (left == 0 || hybrid_should_start_gpu(opt.preset, left, live_cpu_mbps, false)) {
                        hybrid_session_start_gpu(session);
                    } else {
                        gpu_disabled_midstream = true;
                    }
                    continue;
                }
                report->gpu_attempted = true;
                report->gpu_init_failed = true;
                return rs;
            }
            fg_encoder *genc = hybrid_session_gpu_encoder(session);
            if (genc && genc->gpu) {
                // Delegate to compress_gpu_stream (reusing its lazy peer + 3-slot pinned
                // promotion overlapped with GPU Batch 0/1/2, zero duplicated GPU loop!).
                struct GpuCountCtx {
                    fg_read_fn read;
                    fg_write_fn write;
                    void *user;
                    uint64_t gpu_bytes;
                } gctx{reader, writer, user, cur_size};
                auto g_read = [](void *opaque, void *dst, size_t cap, size_t *got) -> fg_status {
                    auto &c = *static_cast<GpuCountCtx *>(opaque);
                    const auto s = c.read(c.user, dst, cap, got);
                    if (s == FG_OK && got) c.gpu_bytes += *got;
                    return s;
                };
                auto g_write = [](void *opaque, const void *src, size_t sz) -> fg_status {
                    auto &c = *static_cast<GpuCountCtx *>(opaque);
                    return c.write(c.user, src, sz);
                };
                const bool extra_ra = (cur_size == chunk_size);
                const auto gs = compress_gpu_stream(*genc, g_read, g_write, &gctx, extra_ra,
                                                    &buf_in0, cur_size);
                if (gs != FG_OK) {
                    if (gs == FG_GPU_ERROR || gs == FG_NO_MEMORY)
                        hybrid_session_retire_gpu(session);
                    report->gpu_attempted = true;
                    report->gpu_init_failed = hybrid_session_gpu_failed(session);
                    return gs;
                }
                report->gpu_used = true;
                report->gpu_bytes += gctx.gpu_bytes;
                report->gpu_attempted = true;
                report->gpu_init_failed = false;
                return FG_OK; // compress_gpu_stream already emitted the stream terminator.
            }
        }

        // Productive CPU batch encode: overlap write(prev_out) + fill(next_in) with current CPU encode!
        if (!buf_out0) {
            buf_out0.reset(new (std::nothrow) byte[out_cap]);
            if (!buf_out0) return FG_NO_MEMORY;
        }
        const unsigned thread_cap = active_cpu_threads();
        const bool want_overlap = (cur_size == chunk_size);
        if (want_overlap && (!buf_in1 || !buf_out1)) {
            buf_in1.reset(new (std::nothrow) byte[chunk_size]);
            buf_out1.reset(new (std::nothrow) byte[out_cap]);
        }

        const auto t_cpu0 = std::chrono::steady_clock::now();
        unsigned packed = 0;
        fg_status enc_status = FG_OK;
        size_t next_size = 0;
        fg_status io_status = FG_OK;

        if (want_overlap && buf_in1 && buf_out1) {
            ThreadJoinGuard io_guard;
            bool io_spawned = false;
            try {
                io_guard.thread = std::thread([&]() {
                    if (prev_valid) {
                        io_status = writer(user, buf_out1.get(), prev_packed);
                        if (io_status != FG_OK) return;
                    }
                    io_status = fill(reader, user, buf_in1.get(), chunk_size, next_size);
                });
                io_spawned = true;
            } catch (...) {
                io_spawned = false;
            }
            enc_status = encode_cpu_batch(buf_in0.get(), unsigned(cur_size),
                                          buf_out0.get(), out_cap, packed, reset_hist, thread_cap);
            // Measure pure CPU encode latency before joining the overlapped I/O thread
            // so slow pipes or storage stalls cannot distort live_cpu_mbps.
            const double cpu_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_cpu0).count();
            if (io_spawned) {
                io_guard.thread.join();
            } else {
                if (prev_valid) {
                    io_status = writer(user, buf_out1.get(), prev_packed);
                    prev_valid = false;
                }
                if (io_status == FG_OK)
                    io_status = fill(reader, user, buf_in1.get(), chunk_size, next_size);
            }
            if (io_status != FG_OK) return io_status;
            if (enc_status != FG_OK) return enc_status;
            reset_hist = true;
            if (thread_cap == 0u && cpu_ms > 0.05) {
                const double inst_mbps = (double(cur_size) / 1e6) / (cpu_ms / 1e3);
                live_cpu_mbps = live_cpu_mbps > 0.0 ? (0.5 * live_cpu_mbps + 0.5 * inst_mbps) : inst_mbps;
            }
            cpu_busy_ms += cpu_ms;
            report->cpu_bytes += cur_size;
            committed_bytes += cur_size;

            std::swap(buf_out0, buf_out1);
            prev_packed = packed;
            prev_valid = true;
            std::swap(buf_in0, buf_in1);
            cur_size = next_size;
        } else {
            if (prev_valid) {
                status = writer(user, buf_out1.get(), prev_packed);
                if (status != FG_OK) return status;
                prev_valid = false;
            }
            enc_status = encode_cpu_batch(buf_in0.get(), unsigned(cur_size),
                                          buf_out0.get(), out_cap, packed, reset_hist, thread_cap);
            const double batch_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_cpu0).count();
            if (enc_status != FG_OK) return enc_status;
            reset_hist = true;
            if (thread_cap == 0u && batch_ms > 0.05) {
                const double inst_mbps = (double(cur_size) / 1e6) / (batch_ms / 1e3);
                live_cpu_mbps = live_cpu_mbps > 0.0 ? (0.5 * live_cpu_mbps + 0.5 * inst_mbps) : inst_mbps;
            }
            cpu_busy_ms += batch_ms;
            report->cpu_bytes += cur_size;
            committed_bytes += cur_size;

            status = writer(user, buf_out0.get(), packed);
            if (status != FG_OK) return status;
            if (cur_size < chunk_size) {
                cur_size = 0;
                break;
            }
            status = fill(reader, user, buf_in0.get(), chunk_size, cur_size);
            if (status != FG_OK) return status;
        }

        if (cur_size == 0) break;

        // Live hardware-aware predictive router: recalibrate after each uncapped CPU batch
        // if GPU handoff is permitted by the committed StreamPlan and not yet launched.
        if (!gpu_disabled_midstream && plan.gpu_handoff_allowed &&
            !hybrid_session_gpu_attempted(session)) {
            bool trigger = false;
            if (opt.known_size > 0) {
                if (opt.known_size > committed_bytes)
                    trigger = hybrid_should_start_gpu(opt.preset, opt.known_size - committed_bytes, live_cpu_mbps);
            } else if (opt.remaining_hint > 0) {
                if (opt.remaining_hint > committed_bytes)
                    trigger = hybrid_should_start_gpu(opt.preset, opt.remaining_hint - committed_bytes, live_cpu_mbps);
            } else if (committed_bytes >= (32ULL << 20) && cpu_busy_ms >= 35.0 &&
                       live_cpu_mbps < gpu_rate_prior_mbps(opt.preset) * 0.65) {
                trigger = true;
            }
            if (trigger) {
                hybrid_session_start_gpu(session);
                report->gpu_attempted = true;
            }
        }
    }

    if (prev_valid) {
        status = writer(user, buf_out1.get(), prev_packed);
        if (status != FG_OK) return status;
        prev_valid = false;
    }

    report->gpu_attempted = hybrid_session_gpu_attempted(session);
    report->gpu_init_failed = hybrid_session_gpu_failed(session);
    return writer(user, end, record);
}

fg_status hybrid_compress_stream(HybridSession *session, const HybridOptions &opt,
                                 fg_read_fn reader, fg_write_fn writer, void *user,
                                 HybridReport *report) {
    if (!opt.checked) {
        return hybrid_compress_stream_inner(session, opt, reader, writer, user, report);
    }
    return run_checked_stream(reader, writer, user, [&](fg_read_fn r, fg_write_fn w, void *u) {
        return hybrid_compress_stream_inner(session, opt, r, w, u, report);
    });
}

} // namespace fg
#endif
