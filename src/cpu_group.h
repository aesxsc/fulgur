#pragma once
#include "cpu_entropy.h"
#include "adler32.h"

#include <array>
#include <cstring>
#include <numeric>
#include <vector>

namespace fg::group_codec {

constexpr unsigned flag = 1u << 21;
constexpr unsigned max_members = 8;
constexpr unsigned max_raw = max_members * max_tile;
constexpr unsigned max_payload = max_raw + max_members * record;
static_assert(max_payload < flag);
static_assert(max_payload <= largest_record);

struct Range {
    unsigned start;
    unsigned frequency;
};

// The caller selects a model for each symbol in the lane.
template<unsigned Bits>
class Lane {
    unsigned state_ = ans_lower;
    std::vector<byte> bytes_;

public:
    bool push(Range range) {
        constexpr unsigned scale = 1u << Bits;
        if (!range.frequency || range.start >= scale || range.frequency > scale - range.start)
            return false;
        while (state_ >= (ans_lower / scale) * 256u * range.frequency) {
            bytes_.push_back(byte(state_));
            state_ >>= 8;
        }
        state_ = (state_ / range.frequency) * scale + state_ % range.frequency + range.start;
        return true;
    }

    std::vector<byte> serialize() const {
        std::vector<byte> wire;
        wire.reserve(4 + bytes_.size());
        for (unsigned shift = 0; shift < 32; shift += 8) wire.push_back(byte(state_ >> shift));
        wire.insert(wire.end(), bytes_.rbegin(), bytes_.rend());
        return wire;
    }
};

template<unsigned Bits>
class Reader {
    const byte *next_ = nullptr;
    const byte *end_ = nullptr;
    unsigned state_ = 0;

public:
    Reader() = default;

    Reader(const byte *wire, size_t size) {
        if (size < 4) return;
        next_ = wire + 4;
        end_ = wire + size;
        for (unsigned i = 0; i < 4; ++i) state_ |= unsigned(wire[i]) << (8u * i);
    }

    // Check once at lane admission. The update never increases the state
    // and each refill shifts only a state below ans_lower.
    bool valid() const { return state_ >= ans_lower && state_ < 256u * ans_lower; }

    template<class Model>
    bool pop(const Model &model, unsigned &symbol) {
        const unsigned slot = state_ & ((1u << Bits) - 1u);
        const unsigned entry = model.entries[slot];
        if (!entry) return false;
        symbol = entry & 255u;
        const unsigned frequency = (entry >> 8u) & ((2u << Bits) - 1u);
        const unsigned offset = entry >> (9u + Bits);
        state_ = frequency * (state_ >> Bits) + offset;
        // The updated state is at least ans_lower >> Bits. One byte
        // suffices for literals, two for controls. Never read past a lane.
        static_assert(Bits <= 16);
        if constexpr (Bits <= 8) {
            if (next_ != end_) {
                const unsigned refill = state_ < ans_lower;
                const uint64_t extended = (uint64_t(state_) << 8u) | *next_;
                state_ = unsigned(extended >> (8u - 8u * refill));
                next_ += refill;
                return true;
            }
            return state_ >= ans_lower;
        }
        if (size_t(end_ - next_) >= 2) {
            const unsigned bytes = (state_ < ans_lower) + (state_ < (ans_lower >> 8u));
            const unsigned pair = (unsigned(next_[0]) << 8u) | next_[1];
            state_ = unsigned(((uint64_t(state_) << 16u) | pair) >> (16u - 8u * bytes));
            next_ += bytes;
            return true;
        }
        while (state_ < ans_lower) {
            if (next_ == end_) return false;
            state_ = (state_ << 8u) | *next_++;
        }
        return true;
    }

    bool finished() const { return state_ == ans_lower && next_ == end_; }
};

inline void put(std::vector<byte> &wire, unsigned value) {
    while (value >= 128u) {
        wire.push_back(byte(value | 128u));
        value >>= 7u;
    }
    wire.push_back(byte(value));
}

struct Cursor {
    const byte *next, *end;

    const byte *take(size_t size) {
        if (size > size_t(end - next)) return nullptr;
        const auto *start = next;
        next += size;
        return start;
    }

    bool read(unsigned &value) {
        value = 0;
        for (unsigned shift = 0; shift <= 21u && next != end; shift += 7u) {
            const unsigned part = *next++;
            value |= (part & 127u) << shift;
            if (part < 128u) return true;
        }
        return false;
    }
};

template<unsigned Bits, size_t Size>
struct Model : std::array<Range, Size> {
    uint64_t serialize(std::vector<byte> &wire, const unsigned (&counts)[Size]) {
        const unsigned total = std::accumulate(counts, counts + Size, 0u);
        const unsigned occupied = unsigned(std::count_if(counts, counts + Size,
                                                         [](unsigned n) { return n != 0; }));
        const size_t bitmap = wire.size();
        wire.resize(bitmap + Size / 8u);
        if (!total) return 0;
        const size_t largest = std::max_element(counts, counts + Size) - counts;
        constexpr unsigned scale = 1u << Bits;
        unsigned freq[Size]{}, mass = 0;
        for (size_t i = 0; i < Size; ++i) {
            if (!counts[i]) continue;
            freq[i] = 1u + counts[i] * (scale - occupied) / total;
            mass += freq[i];
        }
        freq[largest] += scale - mass;
        // Reuse the conservative Q12 cost table at a common 10-bit scale.
        // Each rANS update can lose at most 2*scale/ans_lower bits to
        // rounding. Deduct one Q12 unit per nonconstant symbol.
        static_assert(scale <= ans_scale && 2u * scale * cpu_entropy::log_scale <= ans_lower);
        static constexpr auto prices = cpu_entropy::rans_costs();
        uint64_t price = 0;
        for (size_t i = 0, sum = 0; i < Size; ++i) {
            (*this)[i] = {unsigned(sum), freq[i]};
            if (!freq[i]) continue;
            wire[bitmap + i / 8u] |= byte(1u << (i % 8u));
            put(wire, freq[i]);
            sum += freq[i];
            const unsigned cost = prices[freq[i] * (ans_scale / scale)];
            if (cost) price += uint64_t(counts[i]) * (cost - 1u);
        }
        return price;
    }
};

template<unsigned Bits, size_t Size>
struct DecodeModel {
    static constexpr unsigned scale = 1u << Bits;
    static_assert(Bits <= 11 && Size <= 256);
    // Low to high: symbol, nonzero frequency, offset within symbol range.
    std::array<unsigned, scale> entries;

    bool read(Cursor &cursor) {
        const byte *bitmap = cursor.take(Size / 8u);
        if (!bitmap) return false;
        unsigned sum = 0;
        for (size_t i = 0; i < Size; ++i) {
            if (!(bitmap[i / 8u] & (1u << (i % 8u)))) continue;
            unsigned freq;
            if (!cursor.read(freq) || !freq || freq > scale - sum) return false;
            const unsigned entry = unsigned(i) | (freq << 8u);
            for (unsigned k = 0; k < freq; ++k) entries[sum + k] = entry | (k << (9u + Bits));
            sum += freq;
        }
        if (!sum) entries.fill(0);
        return !sum || sum == scale;
    }
};

struct DecodeGroup {
    DecodeModel<ans_bits, 64> control[3];
    DecodeModel<8, 16> high[16], low[16];
};

// Encoder view of one record. The caller owns the bytes; the group model is
// shared across every tile in the group.
struct TileView {
    unsigned literals, count, side_bits;
    const byte *symbols, *contexts, *side;
};

struct Group {
    Model<ans_bits, 64> control[3]{};
    Model<8, 16> high[16]{}, low[16]{};

    bool emit(std::vector<byte> &wire, const TileView &tile) const {
        Lane<ans_bits> controls[2];
        Lane<8> literals[2];
        const unsigned count = tile.count - tile.literals;
        for (unsigned i = 0; i < count; ++i) {
            const unsigned ordinal = count - 1u - i;
            if (!controls[ordinal & 1u].push(control[ordinal % 3u][tile.symbols[tile.literals + i]]))
                return false;
        }
        for (unsigned i = tile.literals; i != 0;) {
            const unsigned value = tile.symbols[--i];
            auto &lane = literals[i & 1u];
            if (!lane.push(low[value >> 4u][value & 15u]) ||
                !lane.push(high[tile.contexts[i]][value >> 4u])) return false;
        }
        put(wire, tile.side_bits);
        const auto append = [&](const std::vector<byte> &lane) {
            put(wire, unsigned(lane.size()));
            wire.insert(wire.end(), lane.begin(), lane.end());
        };
        append(controls[0].serialize());
        append(controls[1].serialize());
        append(literals[0].serialize());
        append(literals[1].serialize());
        if (tile.side_bits)
            wire.insert(wire.end(), tile.side, tile.side + ((tile.side_bits + 7u) >> 3u));
        return true;
    }
};

template<unsigned Bits>
inline bool read_lane(Reader<Bits> &lane, Cursor &cursor) {
    unsigned size;
    if (!cursor.read(size) || size < 4) return false;
    const byte *coded = cursor.take(size);
    if (!coded) return false;
    lane = Reader<Bits>(coded, size);
    return lane.valid();
}

inline bool decode_tile(const DecodeGroup &models, Reader<ans_bits> controls[2],
                        Reader<8> literals[2], const byte *side, unsigned side_bits,
                        byte *dst, unsigned history, unsigned start, unsigned raw) {
    unsigned field = 0, bit = 0;
    const auto value = [&](unsigned model, unsigned &result) {
        const bool ok = controls[field & 1u].pop(models.control[model], result);
        ++field;
        if (!ok || result < 16u) return ok;
        const unsigned tail = 3u + (result - 16u) / 2u;
        if (tail > side_bits - bit) return false;
        // Control symbols are at most 63, so the field spans at most
        // 26 bits plus seven bits of initial offset. Keep the last
        // partial word inside the declared side stream.
        const byte *p = side + (bit >> 3u);
        const unsigned available = ((side_bits + 7u) >> 3u) - (bit >> 3u);
        uint64_t word = 0;
        if (available >= 8) {
            for (unsigned i = 0; i < 8; ++i) word |= uint64_t(p[i]) << (8u * i);
        } else {
            for (unsigned i = 0; i < available; ++i) word |= uint64_t(p[i]) << (8u * i);
        }
        result = ((2u + (result & 1u)) << tail) |
                 (unsigned(word >> (bit & 7u)) & ((1u << tail) - 1u));
        bit += tail;
        return true;
    };
    byte *const body = dst + start;
    recent_distances recent;
    unsigned out = 0, ordinal = 0;
    while (out < raw) {
        unsigned count;
        if (!value(0, count) || count > raw - out) return false;
        // The match controls are independent of the literal lanes. Check
        // their bounds against the position after the pending literal run.
        const unsigned after = out + count;
        unsigned length = 0, distance = 0;
        if (after != raw) {
            unsigned code;
            if (!value(1, length) || !value(2, code) ||
                raw - after < 4u || length > raw - after - 4u) return false;
            distance = recent.resolve(code);
            if (!distance || distance > history + start + after) return false;
            recent.use(distance);
            length += 4u;
        }
        if (count) {
            unsigned prev = out ? body[out - 1u] >> 4u : 0u;
            auto &a = literals[ordinal & 1u];
            auto &b = literals[(ordinal + 1u) & 1u];
            ordinal += count;
            // The next context depends only on the preceding high nibble.
            // Start the other lane before resolving either low nibble.
            while (count >= 2) {
                unsigned hi0, hi1, lo0, lo1;
                if (!a.pop(models.high[prev], hi0) || !b.pop(models.high[hi0], hi1) ||
                    !a.pop(models.low[hi0], lo0) || !b.pop(models.low[hi1], lo1))
                    return false;
                body[out++] = byte((hi0 << 4u) | lo0);
                body[out++] = byte((hi1 << 4u) | lo1);
                prev = hi1;
                count -= 2;
            }
            if (count) {
                unsigned hi, lo;
                if (!a.pop(models.high[prev], hi) || !a.pop(models.low[hi], lo)) return false;
                body[out++] = byte((hi << 4u) | lo);
            }
        }
        if (out == raw) break;

        byte *const at = dst + start + out;
        byte *const from = at - distance;
        // Copy a full vector only within this tile, from initialized,
        // disjoint history. Later commands overwrite the excess bytes.
        if (length <= 16 && distance >= 16 && raw - out >= 16)
            std::memcpy(at, from, 16);
        else if (distance >= length) std::memcpy(at, from, length);
        else for (unsigned i = 0; i < length; ++i) at[i] = from[i];
        out += length;
    }
    return bit == side_bits && controls[0].finished() && controls[1].finished() &&
           literals[0].finished() && literals[1].finished();
}

// Wire layout of the group payload, after the v10 group record header:
//   varint member count
//   member count * uint16 little-endian raw lengths
//   3 control models, then 16 pairs of high- and low-nibble models
//   for each member: varint side bit count, four rANS lanes, side bytes
// Member starts are the running sum of raw lengths, so record boundaries need
// no separate offsets. The outer header checksum is the Adler-32 of the whole
// concatenated group output.
inline bool decode(const byte *src, unsigned packed, byte *dst, unsigned raw,
                   unsigned history, unsigned checksum) {
    if (!src || !packed || !dst || !raw || raw > max_raw ||
        history > group_size || raw > group_size - history) return false;
    Cursor cursor{src, src + packed};
    unsigned members;
    if (!cursor.read(members) || !members || members > max_members) return false;
    unsigned lengths[max_members]{}, total = 0;
    for (unsigned i = 0; i < members; ++i) {
        const byte *field = cursor.take(2);
        if (!field) return false;
        const unsigned length = unsigned(field[0]) | (unsigned(field[1]) << 8u);
        if (!length || length > max_tile || length > raw - total) return false;
        lengths[i] = length;
        total += length;
    }
    if (total != raw) return false;

    std::unique_ptr<DecodeGroup> models_owner(new (std::nothrow) DecodeGroup);
    if (!models_owner) return false;
    DecodeGroup &models = *models_owner;
    for (auto &model : models.control)
        if (!model.read(cursor)) return false;
    for (unsigned i = 0; i < 16; ++i)
        if (!models.high[i].read(cursor) || !models.low[i].read(cursor)) return false;

    unsigned start = 0;
    for (unsigned i = 0; i < members; ++i) {
        unsigned side_bits;
        if (!cursor.read(side_bits) || side_bits > lengths[i] * 7u) return false;
        Reader<ans_bits> controls[2];
        Reader<8> literals[2];
        for (auto &lane : controls)
            if (!read_lane(lane, cursor)) return false;
        for (auto &lane : literals)
            if (!read_lane(lane, cursor)) return false;
        const byte *side = cursor.take((side_bits + 7u) >> 3u);
        if (!side) return false;
        if ((side_bits & 7u) && (side[side_bits >> 3u] >> (side_bits & 7u))) return false;
        if (!decode_tile(models, controls, literals, side, side_bits, dst, history, start,
                         lengths[i])) return false;
        start += lengths[i];
    }
    if (cursor.next != cursor.end) return false;
    return adler32(dst, raw) == checksum;
}

}
