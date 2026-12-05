#pragma once

#ifdef __CUDACC__
#define FG_ADAPTIVE_HD __host__ __device__
#else
#define FG_ADAPTIVE_HD
#endif

namespace fg {
constexpr unsigned adaptive_prob_bits = 12;
constexpr unsigned adaptive_prob_scale = 1u << adaptive_prob_bits;
constexpr unsigned adaptive_prob_initial = adaptive_prob_scale / 2;
constexpr unsigned adaptive_rep0_exact_initial = adaptive_prob_scale - adaptive_prob_scale / 16;
constexpr unsigned adaptive_range_top = 1u << 24;
constexpr unsigned adaptive_literal_plain_contexts = 64;
constexpr unsigned adaptive_literal_match_contexts = 16;
constexpr unsigned adaptive_literal_nodes = 255;
constexpr unsigned adaptive_slot_nodes = 63;
constexpr unsigned adaptive_value_kinds = 4;
constexpr unsigned adaptive_rep0_exact_contexts = 16;
constexpr unsigned adaptive_max_msb = 26;
constexpr unsigned adaptive_max_slot = 61;

struct AdaptiveModel {
    static constexpr unsigned literal_plain_count =
        adaptive_literal_plain_contexts * adaptive_literal_nodes;
    static constexpr unsigned literal_match_count =
        adaptive_literal_match_contexts * adaptive_literal_nodes;
    static constexpr unsigned literal_count = literal_plain_count + literal_match_count;
    static constexpr unsigned slot_base = literal_count;
    static constexpr unsigned control_base = slot_base + adaptive_value_kinds * adaptive_slot_nodes;
    static constexpr unsigned control_stride = (adaptive_max_msb + 1) * (adaptive_max_msb + 1);
    static constexpr unsigned rep0_exact_base =
        control_base + adaptive_value_kinds * control_stride;
    static constexpr unsigned count = rep0_exact_base + adaptive_rep0_exact_contexts;

    uint16_t probability[count];

    FG_ADAPTIVE_HD static uint16_t initial_probability(unsigned index) {
        return index >= rep0_exact_base ? adaptive_rep0_exact_initial : adaptive_prob_initial;
    }

    // Plain contexts pack the previous byte's top three bits with the position's
    // low three bits. Match contexts pack the same class with the expected bit.
    // Value kinds: 0 = literals, 1 = normal match length, 2 = distance code, 3 = repeat length.
    FG_ADAPTIVE_HD uint16_t &literal_plain(unsigned context, unsigned node) {
        return probability[context * adaptive_literal_nodes + node];
    }
    FG_ADAPTIVE_HD uint16_t literal_plain(unsigned context, unsigned node) const {
        return probability[context * adaptive_literal_nodes + node];
    }
    FG_ADAPTIVE_HD uint16_t &literal_match(unsigned context, unsigned expected, unsigned node) {
        return probability[literal_plain_count +
                           (context * 2 + expected) * adaptive_literal_nodes + node];
    }
    FG_ADAPTIVE_HD uint16_t literal_match(unsigned context, unsigned expected, unsigned node) const {
        return probability[literal_plain_count +
                           (context * 2 + expected) * adaptive_literal_nodes + node];
    }
    FG_ADAPTIVE_HD uint16_t &slot(unsigned kind, unsigned node) {
        return probability[slot_base + kind * adaptive_slot_nodes + node];
    }
    FG_ADAPTIVE_HD uint16_t slot(unsigned kind, unsigned node) const {
        return probability[slot_base + kind * adaptive_slot_nodes + node];
    }
    FG_ADAPTIVE_HD uint16_t &control(unsigned kind, unsigned msb, unsigned bit) {
        return probability[control_base + kind * control_stride +
                           msb * (adaptive_max_msb + 1) + bit];
    }
    FG_ADAPTIVE_HD uint16_t control(unsigned kind, unsigned msb, unsigned bit) const {
        return probability[control_base + kind * control_stride +
                           msb * (adaptive_max_msb + 1) + bit];
    }
    FG_ADAPTIVE_HD uint16_t &rep0_exact(unsigned context) {
        return probability[rep0_exact_base + context];
    }
    FG_ADAPTIVE_HD uint16_t rep0_exact(unsigned context) const {
        return probability[rep0_exact_base + context];
    }
};
static_assert(sizeof(AdaptiveModel) <= 48 * 1024,
              "adaptive model exceeds the 48 KiB shared-memory tile budget");

struct AdaptiveRangeEncoder {
    byte *next, *end;
    uint64_t low = 0;
    unsigned range = 0xffffffffu, cache_size = 1;
    byte cache = 0;
    bool overflow = false;

    FG_ADAPTIVE_HD void shift_low() {
        const unsigned carry = unsigned(low >> 32);
        if (unsigned(low) < 0xff000000u || carry) {
            byte pending = cache;
            do {
                if (next != end) *next++ = byte(pending + carry);
                else overflow = true;
                pending = 0xff;
            } while (--cache_size);
            cache = byte(low >> 24);
        }
        ++cache_size;
        low = uint64_t(unsigned(low) << 8);
    }

    FG_ADAPTIVE_HD void finish() {
        for (unsigned i = 0; i < 5; ++i) shift_low();
    }
};

struct AdaptiveRangeDecoder {
    const byte *next, *end;
    unsigned range = 0xffffffffu, code = 0;
    bool truncated = false;

    FG_ADAPTIVE_HD byte read() {
        if (next == end) {
            truncated = true;
            return 0;
        }
        return *next++;
    }

    FG_ADAPTIVE_HD explicit AdaptiveRangeDecoder(const byte *src, unsigned size)
        : next(src), end(src + size) {
        for (unsigned i = 0; i < 5; ++i) code = (code << 8) | read();
        truncated |= code >= range;
    }

    FG_ADAPTIVE_HD bool finished() const {
        return !truncated && next == end && code == 0;
    }
};

FG_ADAPTIVE_HD inline void adaptive_encode_bit(AdaptiveRangeEncoder &encoder,
                                               uint16_t &probability, unsigned bit) {
    unsigned p = probability;
    const unsigned bound = (encoder.range >> adaptive_prob_bits) * p;
    if (bit) {
        encoder.low += bound;
        encoder.range -= bound;
        p -= p >> 5;
    } else {
        encoder.range = bound;
        p += (adaptive_prob_scale - p) >> 5;
    }
    probability = uint16_t(p);
    while (encoder.range < adaptive_range_top) {
        encoder.range <<= 8;
        encoder.shift_low();
    }
}

FG_ADAPTIVE_HD inline unsigned adaptive_decode_bit(AdaptiveRangeDecoder &decoder,
                                                   uint16_t &probability) {
    unsigned p = probability;
    const unsigned bound = (decoder.range >> adaptive_prob_bits) * p;
    unsigned bit;
    if (decoder.code < bound) {
        decoder.range = bound;
        bit = 0;
        p += (adaptive_prob_scale - p) >> 5;
    } else {
        decoder.code -= bound;
        decoder.range -= bound;
        bit = 1;
        p -= p >> 5;
    }
    probability = uint16_t(p);
    while (decoder.range < adaptive_range_top) {
        decoder.range <<= 8;
        decoder.code = (decoder.code << 8) | decoder.read();
    }
    return bit;
}

FG_ADAPTIVE_HD inline unsigned adaptive_slot(unsigned value) {
    if (value < 16) return value;
    unsigned msb = 0;
    while (value >> (msb + 1)) ++msb;
    return 16 + 2 * (msb - 4) + ((value >> (msb - 1)) & 1);
}

FG_ADAPTIVE_HD inline void adaptive_encode_value(AdaptiveRangeEncoder &encoder,
                                                 AdaptiveModel &model, unsigned kind,
                                                 unsigned value) {
    const unsigned slot = adaptive_slot(value);
    unsigned node = 0;
    for (unsigned depth = 0; depth < 6; ++depth) {
        const unsigned bit = (slot >> (5 - depth)) & 1;
        adaptive_encode_bit(encoder, model.slot(kind, node), bit);
        node = 2 * node + 1 + bit;
    }
    if (slot < 16) return;
    const unsigned msb = 4 + (slot - 16) / 2;
    const unsigned tail = msb - 1;
    for (unsigned bit = tail; bit--;) {
        adaptive_encode_bit(encoder, model.control(kind, msb, bit), (value >> bit) & 1);
    }
}

FG_ADAPTIVE_HD inline bool adaptive_decode_value(AdaptiveRangeDecoder &decoder,
                                                 AdaptiveModel &model, unsigned kind,
                                                 unsigned &value) {
    unsigned node = 0;
    for (unsigned depth = 0; depth < 6; ++depth)
        node = 2 * node + 1 + adaptive_decode_bit(decoder, model.slot(kind, node));
    const unsigned slot = node - 63;
    if (slot > adaptive_max_slot) return false;
    value = slot;
    if (slot < 16) return true;
    const unsigned msb = 4 + (slot - 16) / 2;
    const unsigned tail = msb - 1;
    value = (2 + (slot & 1)) << tail;
    for (unsigned bit = tail; bit--;) {
        value |= adaptive_decode_bit(decoder, model.control(kind, msb, bit)) << bit;
    }
    return true;
}

FG_ADAPTIVE_HD inline unsigned adaptive_literal_plain_context(const byte *group,
                                                              unsigned position) {
    const unsigned previous = position ? group[position - 1] : 0;
    return ((previous >> 5) << 3) | (position & 7);
}

FG_ADAPTIVE_HD inline unsigned adaptive_literal_match_context(const byte *group,
                                                              unsigned position) {
    return (position ? group[position - 1] : 0) >> 5;
}

FG_ADAPTIVE_HD inline unsigned adaptive_rep0_exact_context(unsigned literal_index,
                                                           unsigned position) {
    const unsigned bucket = literal_index >= 4 ? 3u : literal_index ? literal_index - 1u : 0u;
    return (bucket << 2) | (position & 3u);
}

FG_ADAPTIVE_HD inline void adaptive_encode_literal(AdaptiveRangeEncoder &encoder,
                                                   AdaptiveModel &model, const byte *group,
                                                   unsigned position, unsigned distance,
                                                   bool allow_exact = false,
                                                   unsigned literal_index = 0) {
    const unsigned value = group[position];
    const unsigned plain_context = adaptive_literal_plain_context(group, position);
    const unsigned match_context = adaptive_literal_match_context(group, position);
    const bool predicted = distance && distance <= position;
    const unsigned prediction = predicted ? group[position - distance] : 0;
    if (allow_exact && predicted) {
        const unsigned exact_context = adaptive_rep0_exact_context(literal_index, position);
        const unsigned exact = value == prediction;
        adaptive_encode_bit(encoder, model.rep0_exact(exact_context), exact);
        if (exact) return;
    }
    bool matching = predicted;
    unsigned node = 0;
    for (unsigned depth = 0; depth < 8; ++depth) {
        const unsigned bit = (value >> (7 - depth)) & 1;
        if (matching) {
            const unsigned expected = (prediction >> (7 - depth)) & 1;
            if (allow_exact && depth == 7) break;
            adaptive_encode_bit(encoder, model.literal_match(match_context, expected, node), bit);
            matching = bit == expected;
        } else {
            adaptive_encode_bit(encoder, model.literal_plain(plain_context, node), bit);
        }
        node = 2 * node + 1 + bit;
    }
}

FG_ADAPTIVE_HD inline byte adaptive_decode_literal(AdaptiveRangeDecoder &decoder,
                                                   AdaptiveModel &model, const byte *group,
                                                   unsigned position, unsigned distance,
                                                   bool allow_exact = false,
                                                   unsigned literal_index = 0) {
    const unsigned plain_context = adaptive_literal_plain_context(group, position);
    const unsigned match_context = adaptive_literal_match_context(group, position);
    const bool predicted = distance && distance <= position;
    const unsigned prediction = predicted ? group[position - distance] : 0;
    if (allow_exact && predicted) {
        const unsigned exact_context = adaptive_rep0_exact_context(literal_index, position);
        if (adaptive_decode_bit(decoder, model.rep0_exact(exact_context)))
            return byte(prediction);
    }
    bool matching = predicted;
    unsigned node = 0, value = 0;
    for (unsigned depth = 0; depth < 8; ++depth) {
        unsigned bit;
        if (matching) {
            const unsigned expected = (prediction >> (7 - depth)) & 1;
            if (allow_exact && depth == 7) {
                bit = expected ^ 1;
            } else {
                bit = adaptive_decode_bit(decoder, model.literal_match(match_context, expected, node));
                matching = bit == expected;
            }
        } else {
            bit = adaptive_decode_bit(decoder, model.literal_plain(plain_context, node));
        }
        value = (value << 1) | bit;
        node = 2 * node + 1 + bit;
    }
    return byte(value);
}
} // namespace fg

#undef FG_ADAPTIVE_HD
