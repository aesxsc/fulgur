#pragma once
#include "internal.h"

#include <algorithm>
#include <array>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace fg::cpu_entropy {
inline void put32(byte *p, unsigned value) {
    for (unsigned i = 0; i < 4; ++i) p[i] = byte(value >> (8u * i));
}

inline void put16(byte *p, unsigned value) {
    p[0] = byte(value);
    p[1] = byte(value >> 8u);
}

inline unsigned varsize(unsigned value) {
    return value < (1u << 7) ? 1u : value < (1u << 14) ? 2u
           : value < (1u << 21) ? 3u : 4u;
}

inline unsigned high_bit(unsigned value) {
#ifdef _MSC_VER
    unsigned long bit;
    _BitScanReverse(&bit, value);
    return unsigned(bit);
#else
    return 31u - unsigned(__builtin_clz(value));
#endif
}

inline unsigned side_bits(unsigned value) {
    return value < 16u ? 0u : high_bit(value) - 1u;
}

inline unsigned control_slot(unsigned value, unsigned tail) {
    return tail ? 16u + 2u * (tail - 3u) + ((value >> tail) & 1u) : value;
}

struct ParsePrices {
    static constexpr unsigned units = 16;
    unsigned literal = 7u * units;
    unsigned slots[3][64];
    bool observed = false;

    ParsePrices() {
        for (unsigned slot = 0; slot < 64; ++slot) {
            slots[0][slot] = 3u * units;
            slots[1][slot] = 4u * units;
            slots[2][slot] = (slot < 3u ? 2u : 5u) * units;
        }
    }

    unsigned control(unsigned model, unsigned value) const {
        const unsigned tail = side_bits(value);
        return slots[model][control_slot(value, tail)] + tail * units;
    }

    unsigned literal_run(unsigned count) const {
        return observed ? control(0, count) : 3u * units;
    }
};

inline void putvar(byte *&p, unsigned value) {
    while (value >= 128) {
        *p++ = byte(value | 128u);
        value >>= 7u;
    }
    *p++ = byte(value);
}

template<typename Word>
inline Word load(const byte *p) {
    Word word;
    std::memcpy(&word, p, sizeof(word));
    return word;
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
        return control_slot(value, tail);
    }

    void finish() const {
        if (buffered) *out = byte(pending);
    }

};

struct SplitLz {
    byte symbols[max_tile], side[max_tile];
    unsigned count = 0, literals = 0, bits = 0;
};

inline unsigned read_var(const byte *&input, const byte *end) {
    unsigned value = 0;
    for (unsigned shift = 0; input != end && shift <= 21u; shift += 7u) {
        const unsigned part = *input++;
        value |= (part & 127u) << shift;
        if (!(part & 128u)) return value;
    }
    return ~0u;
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

inline unsigned symbol_index(const byte *input, unsigned i, unsigned size, unsigned literals) {
    return i < literals ? input[i] : 256u + ((size - 1u - i) % 3u) * 64u + input[i];
}

template<bool Slots, bool TrackPrices = false>
unsigned encode_rans(const byte *input, unsigned size, byte *scratch, unsigned limit,
                     const SplitLz *split = nullptr, ParsePrices *prices = nullptr) {
    static_assert(!TrackPrices || Slots);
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
        unsigned model_cost = 0;
        for (unsigned i = base; i < past; ++i) {
            start[i] = cumulative;
            cumulative += freq[i];
            cost_sum += counts[i] * cost[freq[i]];
            if constexpr (TrackPrices) {
                model_cost += counts[i] * cost[freq[i]];
                if (model) {
                    auto &price = prices->slots[model - 1u][i - base];
                    // Smooth the observed cost with the preceding tile. An
                    // unseen slot can still be chosen by the next tile.
                    const unsigned estimate = freq[i]
                        ? std::max(ParsePrices::units / 2u,
                                   cost[freq[i]] * ParsePrices::units / log_scale)
                        : 9u * ParsePrices::units;
                    price = (price + estimate + 1u) / 2u;
                }
            }
            if constexpr (Slots) {
                if (!freq[i]) continue;
                const unsigned symbol = i - base;
                bitmap[symbol / 8u] |= byte(1u << (symbol % 8u));
            }
            putvar(sizes, freq[i]);
        }
        if constexpr (TrackPrices) {
            if (!model && total) {
                const unsigned estimate = model_cost / total * ParsePrices::units / log_scale;
                prices->literal = std::max(3u * ParsePrices::units,
                                           (prices->literal + estimate + 1u) / 2u);
            }
            prices->observed = true;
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
}
