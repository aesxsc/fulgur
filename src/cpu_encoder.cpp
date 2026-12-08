#include "cpu_encoder.h"

#define BWT_TILE_LOG 18
#include "fbw_format.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <memory>
#include <new>
#include <system_error>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace fg {
namespace {
constexpr unsigned hash_bits = 16;
constexpr unsigned hash_slots = 1u << hash_bits;
constexpr unsigned history = 1u << 18u;

struct MatchIndex {
    unsigned heads[hash_slots]{};
    unsigned links[history];

    unsigned add(unsigned hash, unsigned position) {
        const unsigned previous = heads[hash];
        links[position & (history - 1u)] = previous;
        heads[hash] = position + 1u;
        return previous;
    }
};

void put32(byte *p, unsigned value) {
    for (unsigned i = 0; i < 4; ++i) p[i] = byte(value >> (8u * i));
}

void put16(byte *p, unsigned value) {
    p[0] = byte(value);
    p[1] = byte(value >> 8u);
}

unsigned varsize(unsigned value) {
    return value < (1u << 7) ? 1u : value < (1u << 14) ? 2u
           : value < (1u << 21) ? 3u : 4u;
}

void putvar(byte *&p, unsigned value) {
    while (value >= 128) {
        *p++ = byte(value | 128u);
        value >>= 7u;
    }
    *p++ = byte(value);
}

template<typename Word>
Word load(const byte *p) {
    Word word;
    std::memcpy(&word, p, sizeof(word));
    return word;
}

unsigned hash_word(uint32_t word) {
    return (word * 2654435761u) >> (32u - hash_bits);
}

unsigned match_length(const byte *a, const byte *b, unsigned limit) {
    unsigned length = 4;
    while (limit - length >= 8 && load<uint64_t>(a + length) == load<uint64_t>(b + length))
        length += 8;
    while (length < limit && a[length] == b[length]) ++length;
    return length;
}

unsigned encode_lz(const byte *input, unsigned start, unsigned raw, unsigned size,
                   MatchIndex &index, byte *scratch, unsigned search_depth) {
    const unsigned end = start + raw;
    unsigned cursor = start, anchor = start;
    recent_distances recent;
    byte *out = scratch;
    while (cursor + 4u <= end) {
        const uint32_t word = load<uint32_t>(input + cursor);
        unsigned previous = index.add(hash_word(word), cursor);
        unsigned chosen_distance = 0, chosen_length = 0, gain = 0;
        const auto consider = [&](unsigned candidate) {
            if (load<uint32_t>(input + candidate) != word) return;
            const unsigned distance = cursor - candidate;
            const unsigned length = match_length(input + cursor, input + candidate, end - cursor);
            const unsigned cost = 1u + varsize(length - 4u) + varsize(recent.code(distance));
            if (length <= cost + gain) return;
            gain = length - cost;
            chosen_distance = distance;
            chosen_length = length;
        };
        for (unsigned depth = 0; previous && depth < search_depth && chosen_length < 64u; ++depth) {
            const unsigned candidate = previous - 1u;
            if (cursor - candidate >= history) break;
            consider(candidate);
            previous = index.links[candidate & (history - 1u)];
        }
        for (unsigned distance : {recent.first, recent.second, recent.third})
            if (search_depth > 1 && distance && chosen_length < 64u) consider(cursor - distance);
        if (!chosen_distance) {
            ++cursor;
            continue;
        }
        if (search_depth > 2 && chosen_length <= 16u && cursor + 5u <= end) {
            const unsigned next = cursor + 1u;
            const uint32_t next_word = load<uint32_t>(input + next);
            const unsigned head = index.heads[hash_word(next_word)];
            if (head && next - (head - 1u) < history &&
                load<uint32_t>(input + head - 1u) == next_word) {
                const unsigned length = match_length(input + next, input + head - 1u, end - next);
                const unsigned distance = next - (head - 1u);
                const unsigned cost = 2u + varsize(length - 4u) + varsize(recent.code(distance));
                if (length > cost + gain) {
                    cursor = next;
                    continue;
                }
            }
        }
        const unsigned next = cursor + chosen_length;
        while (cursor > anchor && cursor > chosen_distance &&
               input[cursor - 1u] == input[cursor - chosen_distance - 1u]) {
            --cursor;
            ++chosen_length;
        }
        const unsigned literals = cursor - anchor;
        const unsigned command = varsize(literals) + literals +
            varsize(chosen_length - 4u) + varsize(chosen_distance);
        if (command >= raw - unsigned(out - scratch)) return raw;
        putvar(out, literals);
        std::memcpy(out, input + anchor, literals);
        out += literals;
        putvar(out, chosen_length - 4u);
        putvar(out, chosen_distance);
        recent.use(chosen_distance);
        cursor = next;
        anchor = next;
        for (unsigned near = next - 3u; near < next && near + 4u <= size; ++near)
            index.add(hash_word(load<uint32_t>(input + near)), near);
    }
    if (anchor != end) {
        const unsigned literals = end - anchor;
        if (varsize(literals) + literals >= raw - unsigned(out - scratch)) return raw;
        putvar(out, literals);
        std::memcpy(out, input + anchor, literals);
        out += literals;
    }
    return unsigned(out - scratch);
}

struct ControlBits {
    byte *out;
    unsigned pending = 0, buffered = 0, bits = 0;

    unsigned slot(unsigned value) {
        if (value < 16u) return value;
        const unsigned tail = high_bit(value) - 1u;
        pending |= (value & ((1u << tail) - 1u)) << buffered;
        buffered += tail;
        bits += tail;
        while (buffered >= 8u) {
            *out++ = byte(pending);
            pending >>= 8u;
            buffered -= 8u;
        }
        return 16u + 2u * (tail - 3u) + ((value >> tail) & 1u);
    }

    void finish() const {
        if (buffered) *out = byte(pending);
    }

private:
    static unsigned high_bit(unsigned value) {
#ifdef _MSC_VER
        unsigned long bit;
        _BitScanReverse(&bit, value);
        return unsigned(bit);
#else
        unsigned bit = 0;
        while (value >>= 1u) ++bit;
        return bit;
#endif
    }
};

struct SplitLz {
    byte symbols[max_tile], side[max_tile];
    unsigned count = 0, literals = 0, bits = 0;
};

unsigned read_var(const byte *&input, const byte *end) {
    unsigned value = 0;
    for (unsigned shift = 0; input != end && shift <= 21u; shift += 7u) {
        const unsigned part = *input++;
        value |= (part & 127u) << shift;
        if (!(part & 128u)) return value;
    }
    return ~0u;
}

bool partition_lz(const byte *input, unsigned packed, unsigned raw, SplitLz &split) {
    // Each field uses a single slot and at most seven side bits per original
    // varint byte, even when an explicit recent-distance code adds two.
    const byte *const input_end = input + packed;
    byte *const control_end = split.symbols + packed;
    byte *control = control_end, *literal = split.symbols;
    ControlBits sides{split.side};
    recent_distances recent;
    unsigned produced = 0;
    while (produced < raw) {
        const unsigned count = read_var(input, input_end);
        if (count > raw - produced || count > unsigned(input_end - input)) return false;
        *--control = byte(sides.slot(count));
        std::memcpy(literal, input, count);
        literal += count;
        input += count;
        produced += count;
        if (produced == raw) break;
        const unsigned length = read_var(input, input_end);
        const unsigned distance = read_var(input, input_end);
        if (raw - produced < 4u || length > raw - produced - 4u ||
            distance == 0u || distance > group_size) return false;
        *--control = byte(sides.slot(length));
        *--control = byte(sides.slot(recent.code(distance)));
        recent.use(distance);
        produced += length + 4u;
    }
    if (input != input_end || control_end - control < 3) return false;
    sides.finish();
    split.literals = unsigned(literal - split.symbols);
    split.count = split.literals + unsigned(control_end - control);
    split.bits = sides.bits;
    std::memmove(literal, control, size_t(control_end - control));
    return true;
}

constexpr unsigned log_scale = 4096u;
constexpr std::array<unsigned, ans_scale + 1u> rans_costs() {
    // Upper bounds on log2((32+i)/32) in Q12, as in the GPU hot-local rANS bound.
    constexpr unsigned log_upper[] = {
           0,  182,  359,  530,  697,  858, 1016, 1170, 1319, 1465, 1607,
        1746, 1882, 2015, 2145, 2272, 2397, 2518, 2638, 2755, 2870, 2982,
        3093, 3201, 3307, 3412, 3515, 3616, 3715, 3813, 3909, 4003, 4096,
    };
    std::array<unsigned, ans_scale + 1u> cost{};
    for (unsigned f = 1; f <= ans_scale; ++f) {
        unsigned exponent = 0;
        while ((2u << exponent) <= f) ++exponent;
        const unsigned unit = 1u << exponent;
        const unsigned mantissa = ((f << 5u) + unit - 1u) >> exponent;
        cost[f] = (ans_bits - exponent) * log_scale - log_upper[mantissa - 32u];
    }
    return cost;
}

constexpr unsigned lane_metadata = ans_lanes * (2u + 4u);
constexpr unsigned min_split_header = 8u + 56u + lane_metadata;

unsigned symbol_index(const byte *input, unsigned i, unsigned size, unsigned literals) {
    return i < literals ? input[i] : 256u + ((size - 1u - i) % 3u) * 64u + input[i];
}

template<bool Slots>
unsigned encode_rans(const byte *input, unsigned size, byte *scratch, unsigned limit,
                     const SplitLz *split = nullptr) {
    const unsigned side_bytes = Slots ? (split->bits + 7u) / 8u : 0u;
    if (limit <= (Slots ? min_split_header : 2u + 256u + lane_metadata) + side_bytes)
        return limit;

    constexpr unsigned entries = Slots ? 256u + 3u * 64u : 256u;
    constexpr unsigned models = Slots ? 4u : 1u;
    const unsigned literals = Slots ? split->literals : size;
    unsigned counts[entries]{};
    for (unsigned i = 0; i < size; ++i)
        ++counts[Slots ? symbol_index(input, i, size, literals) : input[i]];

    byte *sizes = scratch + (Slots ? 8u : 2u);
    put16(scratch, size);
    if constexpr (Slots) {
        put16(scratch + 2, literals);
        put32(scratch + 4, split->bits);
    }
    static constexpr auto cost = rans_costs();
    unsigned freq[entries]{}, start[entries], cost_sum = 0;
    for (unsigned model = 0, base = 0; model < models; ++model) {
        const unsigned alphabet = model ? 64u : 256u;
        const unsigned past = base + alphabet;
        unsigned distinct = 0, total = 0, dominant = base;
        for (unsigned i = base; i < past; ++i) {
            distinct += counts[i] != 0;
            total += counts[i];
            if (counts[i] > counts[dominant]) dominant = i;
        }
        if (total) {
            unsigned sum = 0;
            for (unsigned i = base; i < past; ++i) {
                if (counts[i]) freq[i] = 1u + counts[i] * (ans_scale - distinct) / total;
                sum += freq[i];
            }
            freq[dominant] += ans_scale - sum;
        }
        byte *const bitmap = sizes;
        if constexpr (Slots) {
            std::memset(bitmap, 0, alphabet / 8u);
            sizes += alphabet / 8u;
        }
        unsigned cumulative = 0;
        for (unsigned i = base; i < past; ++i) {
            start[i] = cumulative;
            cumulative += freq[i];
            cost_sum += counts[i] * cost[freq[i]];
            if constexpr (Slots) {
                if (!freq[i]) continue;
                const unsigned symbol = i - base;
                bitmap[symbol / 8u] |= byte(1u << (symbol % 8u));
            }
            putvar(sizes, freq[i]);
        }
        base = past;
    }
    const unsigned header = unsigned(sizes - scratch) + lane_metadata + side_bytes;
    if (header >= limit) return limit;
    // Each coding step loses less than 1/4096 bit to state rounding. Each
    // lane's final state can absorb less than eight bits above its initial
    // state. As emitted bits are byte multiples, crossing this lower bound
    // by any amount proves the full payload will be at least its input size.
    static_assert(ans_lower / ans_scale >= 2u * log_scale);
    if (cost_sum >= (limit - header + ans_lanes - 1u) * (8u * log_scale) + size)
        return limit;

    unsigned reciprocal[entries]{};
    for (unsigned i = 0; i < entries; ++i)
        if (freq[i] > 1) reciprocal[i] = unsigned((uint64_t(1) << 32u) / freq[i]);
    byte *const streams = sizes + 2u * ans_lanes;
    byte *const end = scratch + limit - 1u - side_bytes;
    byte *out = end;
    for (unsigned lane = ans_lanes; lane-- > 0;) {
        byte *const lane_end = out;
        unsigned state = ans_lower;
        const unsigned first = lane * size / ans_lanes;
        for (unsigned i = (lane + 1u) * size / ans_lanes; i > first;) {
            --i;
            const unsigned symbol = Slots ? symbol_index(input, i, size, literals) : input[i];
            const unsigned frequency = freq[symbol];
            const unsigned upper = ((ans_lower >> ans_bits) << 8u) * frequency;
            while (state >= upper) {
                if (out == streams) return limit;
                *--out = byte(state);
                state >>= 8u;
            }
            unsigned q = frequency == 1u ? state
                : unsigned((uint64_t(state) * reciprocal[symbol]) >> 32u);
            unsigned remainder = state - q * frequency;
            if (remainder >= frequency) {
                ++q;
                remainder -= frequency;
            }
            state = (q << ans_bits) + remainder + start[symbol];
        }
        if (out - streams < 4) return limit;
        out -= 4;
        put32(out, state);
        put16(sizes + lane * 2u, unsigned(lane_end - out));
    }
    const size_t coded = size_t(end - out);
    std::memmove(streams, out, coded);
    if constexpr (Slots) std::memcpy(streams + coded, split->side, side_bytes);
    return unsigned(streams - scratch) + unsigned(coded) + side_bytes;
}
constexpr unsigned member_size = 1u << 20;
constexpr unsigned max_workers = 8;

struct Workspace {
    MatchIndex index;
    byte lz[max_tile], rans[max_tile], split_rans[max_tile];
    SplitLz split;
    std::vector<byte> nested, transformed, bw_frame, ranks;
    std::vector<unsigned> order, shifted, classes, next_classes, counts;

    fg_status fulg(const byte *input, unsigned size, byte *output, size_t capacity,
                   unsigned &written, fg_preset preset) {
        std::fill(std::begin(index.heads), std::end(index.heads), 0u);
        const unsigned tile = tile_size(preset);
        const unsigned depth = preset == FG_FAST ? 1u : preset == FG_BALANCED ? 2u : 8u;
        written = 0;
        for (unsigned start = 0; start < size;) {
            const unsigned raw = std::min(tile, size - start);
            const byte *const body = input + start;
            unsigned packed = encode_lz(input, start, raw, size, index, lz, depth);
            const byte *payload = packed < raw ? lz : body;
            unsigned flags = start ? linked_flag : 0;
            if (preset != FG_FAST) {
                unsigned slotted = packed;
                if (depth > 2 && packed < raw && packed > min_split_header &&
                    partition_lz(lz, packed, raw, split))
                    slotted = encode_rans<true>(split.symbols, split.count, split_rans, packed, &split);
                const unsigned limit = slotted < packed ? slotted + 1 : packed;
                const unsigned coded = encode_rans<false>(payload, packed, rans, limit);
                if (coded < limit) {
                    packed = coded;
                    flags |= entropy_flag;
                    payload = rans;
                } else if (slotted < packed) {
                    packed = slotted;
                    flags |= entropy_flag | split_flag | slot_flag | repeat_flag;
                    payload = split_rans;
                }
            }
            if (record + packed > capacity - written) return FG_NO_SPACE;
            byte *header = output + written;
            put32(header, raw);
            put32(header + 4, packed | flags);
            put32(header + 8, fbw::checksum(body, raw));
            std::memcpy(header + record, payload, packed);
            written += record + packed;
            start += raw;
        }
        return FG_OK;
    }

    // Sort cyclic rotations of input plus a virtual low sentinel using
    // stable integer sorts over doubling prefixes. The sentinel makes their
    // order equivalent to conventional suffix order.
    void transform(const byte *input, unsigned size) {
        const unsigned count = size + 1;
        order.resize(count);
        shifted.resize(count);
        classes.resize(count);
        next_classes.resize(count);
        counts.resize(std::max(count, 257u));
        transformed.resize(size);

        std::fill_n(counts.data(), 257, 0u);
        counts[0] = 1;
        for (unsigned i = 0; i < size; ++i) ++counts[1u + input[i]];
        unsigned offset = 0;
        for (unsigned i = 0; i < 257; ++i) {
            const unsigned total = counts[i];
            counts[i] = offset;
            offset += total;
        }
        order[0] = size;
        for (unsigned i = 0; i < size; ++i) order[counts[1u + input[i]]++] = i;
        unsigned classes_used = 1;
        classes[size] = 0;
        for (unsigned row = 1; row < count; ++row) {
            if (row == 1 || input[order[row - 1]] != input[order[row]]) ++classes_used;
            classes[order[row]] = classes_used - 1;
        }
        for (unsigned length = 1; length < count && classes_used < count; length *= 2) {
            std::fill_n(counts.data(), classes_used, 0u);
            for (unsigned i = 0; i < count; ++i) {
                const unsigned pos = order[i];
                shifted[i] = pos >= length ? pos - length : count + pos - length;
                ++counts[classes[shifted[i]]];
            }
            offset = 0;
            for (unsigned i = 0; i < classes_used; ++i) {
                const unsigned total = counts[i];
                counts[i] = offset;
                offset += total;
            }
            for (unsigned pos : shifted) order[counts[classes[pos]]++] = pos;
            classes_used = 1;
            next_classes[order[0]] = 0;
            for (unsigned i = 1; i < count; ++i) {
                const unsigned before = order[i - 1], pos = order[i];
                unsigned a = before + length, b = pos + length;
                if (a >= count) a -= count;
                if (b >= count) b -= count;
                if (classes[before] != classes[pos] || classes[a] != classes[b]) ++classes_used;
                next_classes[pos] = classes_used - 1;
            }
            classes.swap(next_classes);
        }

        unsigned at = 0;
        for (unsigned pos : order)
            if (pos) transformed[at++] = input[pos - 1];
    }

    void bwt_tiles(const byte *input, unsigned size) {
        transform(input, size);
        // Once ranks are unique, each suffix class is its row number. The
        // omitted sentinel occupies row classes[0] in the suffix order.
        const unsigned primary = classes[0], stride = fbw::member_stride(size);
        bw_frame.clear();
        fbw::append_word(bw_frame, size);
        fbw::append_word(bw_frame, primary);
        for (unsigned start = stride; start < size; start += stride)
            fbw::append_word(bw_frame, classes[start]);

        for (unsigned start = 0; start < size; start += bwt::tile_size) {
            const byte *const data = transformed.data() + start;
            const unsigned raw = std::min(bwt::tile_size, size - start);
            const size_t header = bw_frame.size();
            bw_frame.resize(header + 8 + raw);
            auto *payload = bw_frame.data() + header + 8;
            unsigned packed = raw;
            if (raw > 14) {
                byte initial[256];
                ranks.resize(raw);
                const unsigned symbols = bwt::reverse_runs(data, raw, ranks.data(), initial);
                bwt::TileModel model;
                model.init();
                const unsigned rank_size = bwt::encode_field<true, false>(data, raw, payload + 4, raw - 4,
                                                                          ranks.data(), model, initial, symbols);
                const unsigned available = raw - 4 - rank_size;
                if (available > 5) {
                    const unsigned run_size = bwt::encode_field<false, false>(
                        data, raw, payload + 4 + rank_size, available, ranks.data(), model, initial, symbols);
                    if (run_size < available) {
                        packed = 4 + rank_size + run_size;
                        put32(payload, rank_size);
                    }
                }
            }
            if (packed == raw) std::memcpy(payload, data, raw);
            put32(bw_frame.data() + header, packed);
            put32(bw_frame.data() + header + 4, fbw::checksum(data, raw) ^ primary);
            bw_frame.resize(header + 8 + packed);
        }
    }

    static unsigned period(const byte *input, unsigned size) {
        if (size < 16) return 0;
        const auto prefix = load<uint64_t>(input);
        const unsigned limit = std::min(size / 2, fbw::max_period);
        // Limit whole-block tests when many starts share a common prefix.
        for (unsigned step = 1, attempts = 0; step <= limit && attempts < 8; ++step) {
            if (load<uint64_t>(input + step) != prefix) continue;
            ++attempts;
            if (std::memcmp(input, input + step, size - step) == 0) return step;
        }
        return 0;
    }

    fg_status fbw_member(const byte *input, unsigned size, byte *output, size_t capacity,
                         unsigned &written) {
        constexpr unsigned info_size = 12;
        constexpr unsigned period_info_size = 20;
        const unsigned step = period(input, size);
        if (step && period_info_size + step < info_size + size) {
            if (period_info_size + step > capacity) return FG_NO_SPACE;
            put32(output, size);
            put32(output + 4, fbw::periodic_member);
            put32(output + 8, step);
            put32(output + 12, step);
            put32(output + 16, fbw::checksum(input, size));
            std::memcpy(output + period_info_size, input, step);
            written = period_info_size + step;
            return FG_OK;
        }

        const size_t limit = fg_compress_bound(size);
        nested.resize(limit);
        std::memcpy(nested.data(), magic, sizeof(magic));
        unsigned payload = 0;
        const auto status = fulg(input, size, nested.data() + sizeof(magic), limit - sizeof(magic) - record,
                                 payload, FG_HIGH);
        if (status != FG_OK) return status;
        std::memcpy(nested.data() + sizeof(magic) + payload, end, record);
        const unsigned nested_size = unsigned(sizeof(magic)) + payload + record;
        const unsigned smaller = std::min(size, nested_size);
        // Below 22 bytes a BWT member with even one entropy-coded tile
        // cannot beat the alternatives.
        if (size >= 16 && info_size + smaller > 22) {
            bwt_tiles(input, size);
            if (bw_frame.size() < info_size + smaller) {
                if (bw_frame.size() > capacity) return FG_NO_SPACE;
                std::memcpy(output, bw_frame.data(), bw_frame.size());
                written = unsigned(bw_frame.size());
                return FG_OK;
            }
        }
        if (info_size + smaller > capacity) return FG_NO_SPACE;
        const bool stored = size <= nested_size;
        put32(output, size);
        put32(output + 4, stored ? fbw::verbatim_member : fbw::lz_member);
        put32(output + 8, stored ? fbw::checksum(input, size) : nested_size);
        std::memcpy(output + info_size, stored ? input : nested.data(), smaller);
        written = info_size + smaller;
        return FG_OK;
    }
};

struct Chunk {
    unsigned raw, start, room, packed = 0;
    size_t offset;
};
}

struct CpuEncoder {
    fg_preset preset;
    std::array<std::unique_ptr<Workspace>, max_workers> workspace;
};

fg_status cpu_create(CpuEncoder **encoder, fg_preset preset) {
    *encoder = new (std::nothrow) CpuEncoder{preset, {}};
    return *encoder ? FG_OK : FG_NO_MEMORY;
}

void cpu_destroy(CpuEncoder *encoder) {
    delete encoder;
}

fg_status cpu_compress(CpuEncoder *encoder, const byte *src, unsigned size, byte *dst,
                       size_t capacity, unsigned *written) {
    *written = 0;
    if (!size) return FG_OK;
    const auto preset = encoder->preset;
    if (size > (preset == FG_MAX_RATIO ? fbw_block_size : batch)) return FG_INVALID_ARGUMENT;
    if (!capacity) return FG_NO_SPACE;
    const unsigned count = 1 + (size - 1) / member_size;
    // Each parallel member owns an independent slice. These slices are
    // compacted in input order after all workers have finished.
    std::array<Chunk, fbw_block_size / member_size> chunks{};
    size_t needed = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto &chunk = chunks[i];
        chunk.start = i * member_size;
        chunk.raw = std::min(member_size, size - chunk.start);
        const unsigned tile = tile_size(preset);
        chunk.room = chunk.raw + (preset == FG_MAX_RATIO ? 12 : record * (1 + (chunk.raw - 1) / tile));
        chunk.offset = needed;
        needed += chunk.room;
    }
    const unsigned concurrent = std::max(1u, std::thread::hardware_concurrency());
    const unsigned workers = std::min({count, concurrent, preset == FG_MAX_RATIO ? 4u : max_workers});
    std::vector<byte> staging;
    auto *out = dst;
    try {
        if (count > 1 && capacity < needed) {
            staging.resize(needed);
            out = staging.data();
        }
    } catch (const std::bad_alloc &) {
        return FG_NO_MEMORY;
    }
    std::array<fg_status, max_workers> results{};
    const auto work = [&](unsigned worker) {
        try {
            auto &slot = encoder->workspace[worker];
            if (!slot) slot.reset(new Workspace);
            for (unsigned i = worker; i < count; i += workers) {
                auto &chunk = chunks[i];
                const auto room = count > 1 ? chunk.room : std::min<size_t>(capacity, chunk.room);
                const auto status = preset == FG_MAX_RATIO
                    ? slot->fbw_member(src + chunk.start, chunk.raw, out + chunk.offset, room, chunk.packed)
                    : slot->fulg(src + chunk.start, chunk.raw, out + chunk.offset, room, chunk.packed, preset);
                if (status != FG_OK) {
                    results[worker] = status;
                    return;
                }
            }
        } catch (const std::bad_alloc &) {
            results[worker] = FG_NO_MEMORY;
        }
    };

    std::array<std::thread, max_workers - 1> threads;
    unsigned next = 1;
    try {
        for (; next < workers; ++next) threads[next - 1] = std::thread(work, next);
    } catch (const std::bad_alloc &) {
        // A worker's launch allocation can fail after other workers have started.
    } catch (const std::system_error &) {
        // Unstarted workers are processed by the caller.
    }
    work(0);
    for (unsigned i = next; i < workers; ++i) work(i);
    for (unsigned i = 1; i < next; ++i) threads[i - 1].join();
    for (unsigned i = 0; i < workers; ++i)
        if (results[i] != FG_OK) return results[i];

    size_t at = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto &chunk = chunks[i];
        if (chunk.packed > capacity - at) return FG_NO_SPACE;
        std::memmove(dst + at, out + chunk.offset, chunk.packed);
        at += chunk.packed;
    }
    *written = unsigned(at);
    return FG_OK;
}
}
