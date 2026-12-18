#pragma once

#include <cstdint>
#include <type_traits>

namespace bwt {
using Byte = std::uint8_t;

#ifdef __CUDACC__
#define BWT_BOTH __host__ __device__
#else
#define BWT_BOTH
#endif

#ifndef BWT_TILE_LOG
#define BWT_TILE_LOG 16
#endif
constexpr unsigned tile_log = BWT_TILE_LOG;
static_assert(tile_log >= 16 && tile_log <= 18);
constexpr unsigned tile_size = 1u << tile_log;
constexpr unsigned total_probability = 4096;
#ifndef BWT_MIX_SHIFT
#define BWT_MIX_SHIFT 15
#endif
constexpr unsigned mix_shift = BWT_MIX_SHIFT;
static_assert(mix_shift >= 13 && mix_shift <= 17);

struct RangeWriter {
    Byte *output;
    unsigned capacity;
    unsigned used = 0, range = 0xffffffffu, pending = 1;
    std::uint64_t low = 0;
    Byte cache = 0;

    BWT_BOTH void shift() {
        const unsigned word = unsigned(low), carry = unsigned(low >> 32);
        if (word < 0xff000000u || carry) {
            unsigned value = cache;
            do {
                if (used < capacity) output[used] = Byte(value + carry);
                ++used;
                value = 255;
            } while (--pending);
            cache = Byte(word >> 24);
        }
        ++pending;
        low = word << 8;
    }
    BWT_BOTH void bit(unsigned digit, unsigned probability) {
        const unsigned split = (range >> 12) * probability;
        if (digit) {
            low += split;
            range -= split;
        } else {
            range = split;
        }
        if (range < (1u << 24)) {
            range <<= 8;
            shift();
        }
    }
    BWT_BOTH unsigned finish() {
        for (unsigned i = 0; i < 5; ++i) shift();
        return used;
    }
};

struct RangeReader {
    const Byte *input;
    unsigned size;
    unsigned used = 0, range = 0xffffffffu, code = 0;
    bool valid = true;

    bool begin() {
        if (size < 5 || input[0] != 0) return false;
        for (; used < 5; ++used) code = (code << 8) | input[used];
        return code < range;
    }
    BWT_BOTH unsigned bit(unsigned probability) {
        if (!valid) return 0;
        const unsigned split = (range >> 12) * probability;
        const unsigned digit = code >= split;
        if (digit) {
            code -= split;
            range -= split;
        } else {
            range = split;
        }
        if (range < (1u << 24)) {
            if (used == size) {
                valid = false;
                return 0;
            }
            code = (code << 8) | input[used++];
            range <<= 8;
        }
        return digit;
    }
    bool finished() const { return valid && used == size && code == 0; }
};

struct TileModel {
    std::uint16_t retire;
    std::uint16_t ranks[256][8], rank_prior[4][8];
    std::uint16_t runs[256][tile_log + 1], run_prior[4][tile_log + 1];
    std::uint16_t rank_tail[8][8], run_tail[8][tile_log];
    std::uint16_t rank_chain[256][3], run_chain[256][3];
    std::uint16_t rank_trend[4][8], run_trend[4][tile_log + 1];
    std::int32_t rank_mix[8][8][3], run_mix[8][tile_log + 1][3];
    Byte list[256], rank_history[256], run_history[256];
    Byte rank_trend_state, run_trend_state;

    BWT_BOTH void init() {
        retire = 4064;
        for (auto &row : ranks)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : runs)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : rank_prior)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : run_prior)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : rank_tail)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : run_tail)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : rank_chain)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : run_chain)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : rank_trend)
            for (auto &p : row) p = total_probability / 2;
        for (auto &row : run_trend)
            for (auto &p : row) p = total_probability / 2;
        for (auto &group : rank_mix)
            for (auto &row : group) {
                row[0] = row[1] = 21845;
                row[2] = 21846;
            }
        for (auto &group : run_mix)
            for (auto &row : group) {
                row[0] = row[1] = 21845;
                row[2] = 21846;
            }
        for (auto &value : rank_history) value = 0;
        for (auto &value : run_history) value = 0;
        rank_trend_state = 0;
        run_trend_state = 0;
    }

    BWT_BOTH void insert(unsigned rank) {
        const Byte current = list[0];
        for (unsigned i = 0; i < rank; ++i) list[i] = list[i + 1];
        list[rank] = current;
    }
};

template <typename Coder>
BWT_BOTH unsigned transfer(Coder &coder, unsigned digit, unsigned probability) {
    if constexpr (std::is_same_v<Coder, RangeWriter>) {
        coder.bit(digit, probability);
        return digit;
    } else {
        return coder.bit(probability);
    }
}

BWT_BOTH inline void train(std::uint16_t &p, unsigned digit, unsigned shift) {
    if (digit) p -= p >> shift;
    else p += (total_probability - p) >> shift;
}

template <typename Coder>
BWT_BOTH unsigned fixed(Coder &coder, unsigned value, unsigned bits) {
    unsigned result = 0;
    while (bits) {
        const unsigned digit = transfer(coder, (value >> --bits) & 1, total_probability / 2);
        result = (result << 1) | digit;
    }
    return result;
}

BWT_BOTH inline unsigned exponent_probability(unsigned local, unsigned prior, unsigned trend) {
    const unsigned mixed = (2u * local + prior + trend + 2u) / 4;
    return mixed < 32 ? 32 : mixed > 4064 ? 4064 : mixed;
}

BWT_BOTH inline void train_exponent(std::uint16_t &local, std::uint16_t &prior,
                                   std::uint16_t &trend, unsigned digit) {
    train(local, digit, 4);
    train(prior, digit, 5);
    train(trend, digit, 5);
}

// Truncated gamma code. A learned linear mixer combines three experts for
// every exponent bit: the per-byte counts, the shared prior keyed on the
// byte's own previous magnitude bucket, and a tile-wide trend prior keyed on
// the previous value's magnitude bucket. The mantissa probabilities remain
// shared by the top three bits of the byte.
template <bool Learned = true, typename Coder>
BWT_BOTH unsigned integer_body(Coder &coder, unsigned value, unsigned limit, std::uint16_t *local,
                          std::uint16_t *prior, std::uint16_t *trend, std::uint16_t *tail,
                          Byte &history, Byte &trend_state, std::int32_t (*mix)[3],
                          std::uint16_t *chain, unsigned exp) {
    while (2u << exp <= limit) {
        unsigned digit;
        if constexpr (Learned) {
            constexpr std::int32_t half_probability = std::int32_t(total_probability / 2);
            constexpr std::int32_t mix_min = -(1 << 15);
            constexpr std::int32_t mix_max = 1 << 17;
            constexpr std::uint32_t dot_bias = 1u << 30;
            constexpr std::uint32_t dot_round = dot_bias + (1u << 15);
            constexpr std::int32_t dot_unbias = std::int32_t(dot_bias >> 16) - half_probability;
            constexpr std::uint32_t prod_bias = 1u << 27;
            constexpr std::uint32_t prod_round = prod_bias + (1u << (mix_shift - 1));
            constexpr std::int32_t prod_unbias = std::int32_t(prod_bias >> mix_shift);
            const std::int32_t d[3] = {std::int32_t(local[exp]) - half_probability,
                                       std::int32_t(prior[exp]) - half_probability,
                                       std::int32_t(trend[exp]) - half_probability};
            std::int32_t *w = mix[exp];
            const std::int32_t dot = w[0] * d[0] + w[1] * d[1] + w[2] * d[2];
            const std::int32_t mixed =
                std::int32_t((static_cast<std::uint32_t>(dot) + dot_round) >> 16) - dot_unbias;
            // The range coder renormalizes by one byte per step.
            const unsigned probability = mixed < 32 ? 32u : mixed > 4064 ? 4064u : unsigned(mixed);
            digit = transfer(coder, (2u << exp) <= value, probability);
            const std::int32_t pred = mixed < 0 ? 0
                : mixed > std::int32_t(total_probability) ? std::int32_t(total_probability) : mixed;
            const std::int32_t err = std::int32_t((1u - digit) << 12) - pred;
            const std::int32_t sum_d = d[0] + d[1] + d[2];
            for (unsigned i = 0; i < 3; ++i) {
                const std::int32_t feature = 4 * d[i] - sum_d;
                const std::int32_t product = feature * err;
                const std::int32_t delta =
                    std::int32_t((static_cast<std::uint32_t>(product) + prod_round) >> mix_shift) -
                    prod_unbias;
                std::int32_t updated = w[i] + delta;
                if (updated > mix_max) updated = mix_max;
                else if (updated < mix_min) updated = mix_min;
                w[i] = updated;
            }
        } else {
            const unsigned probability = exponent_probability(local[exp], prior[exp], trend[exp]);
            digit = transfer(coder, (2u << exp) <= value, probability);
        }
        train_exponent(local[exp], prior[exp], trend[exp], digit);
        if (!digit) break;
        ++exp;
    }
    const Byte bucket = Byte(exp < 3 ? exp : 3);
    history = bucket;
    trend_state = bucket;
    unsigned result = 1u << exp;
    unsigned context = 0;
    while (exp) {
        const unsigned mask = 1u << --exp;
        if ((result | mask) <= limit) {
            const unsigned probability = (chain[context] + tail[exp] + 1) / 2;
            const unsigned digit = transfer(coder, (value & mask) != 0, probability);
            train(tail[exp], digit, 5);
            train(chain[context], digit, 5);
            context = 1 + digit;
            if (digit) result |= mask;
        } else context = 1;
    }
    return result;
}

template <bool Learned = true, typename Coder>
BWT_BOTH inline unsigned integer(Coder &coder, unsigned value, unsigned limit, std::uint16_t *local,
                                 std::uint16_t *prior, std::uint16_t *trend, std::uint16_t *tail,
                                 Byte &history, Byte &trend_state, std::int32_t (*mix)[3],
                                 std::uint16_t *chain) {
    if constexpr (!Learned && std::is_same_v<Coder, RangeReader>) {
        // Keep the common unit-length run on the caller's hot path.
        unsigned digit = 0;
        if (limit >= 2) {
            digit = coder.bit(exponent_probability(local[0], prior[0], trend[0]));
            train_exponent(local[0], prior[0], trend[0], digit);
        }
        if (!digit) {
            history = trend_state = 0;
            return 1;
        }
        return integer_body<false>(coder, value, limit, local, prior, trend, tail,
                                   history, trend_state, mix, chain, 1);
    }
    return integer_body<Learned>(coder, value, limit, local, prior, trend, tail,
                                 history, trend_state, mix, chain, 0);
}

// Reverse MTF records how far the head should move back after each run.
// A zero code retires a byte on its last occurrence.
BWT_BOTH inline unsigned reverse_runs(const Byte *input, unsigned size, Byte *ranks,
                                       Byte *list) {
    unsigned live = 0;
    for (unsigned end = size; end;) {
        const Byte byte = input[--end];
        while (end && input[end - 1] == byte) --end;
        unsigned rank = 0;
        while (rank < live && list[rank] != byte) ++rank;
        ranks[end] = rank == live ? 0 : Byte(rank);
        if (rank == live) ++live;
        for (unsigned i = rank; i; --i) list[i] = list[i - 1];
        list[0] = byte;
    }
    return live;
}

// v54 keeps the two CUDA lanes independent. Run prediction can see the
// current rank (already available to the decoder), never the converse.
struct ExtremeField {
    std::uint16_t state[32][tile_log + 1], calibration[8][17], prefix[16][16];
    unsigned recent;

    BWT_BOTH void init() {
        recent = 0;
        for (auto &row : state)
            for (auto &p : row) p = 2048;
        for (auto &row : calibration)
            for (unsigned i = 0; i <= 16; ++i) row[i] = i * 256;
        for (auto &row : prefix)
            for (auto &p : row) p = 2048;
    }

    template<typename Coder>
    BWT_BOTH unsigned code(Coder &coder, unsigned value, unsigned limit, unsigned rank,
                           std::uint16_t *local, std::uint16_t *prior, Byte &history) {
        auto *context = state[recent + (rank > 1 ? 16 : 0)];
        unsigned exp = 0;
        while ((2u << exp) <= limit) {
            auto &a = local[exp], &b = prior[exp], &c = context[exp];
            const unsigned p = (2 * a + b + c) >> 2;
            // Piecewise linear secondary probability estimation. All
            // arithmetic is integer so host and device use identical splits.
            auto *map = calibration[(exp < 3 ? exp : 3) + (history ? 4 : 0)];
            const unsigned i = p >> 8, f = p & 255;
            const unsigned estimate = (map[i] * (256 - f) + map[i + 1] * f) >> 8;
            const unsigned mixed = (p + 3 * estimate) >> 2;
            const unsigned digit = transfer(coder, (2u << exp) <= value,
                                             mixed < 32 ? 32 : mixed > 4064 ? 4064 : mixed);
            train(map[i + (f >= 128)], digit, 6);
            train(a, digit, 4);
            train(b, digit, 6);
            train(c, digit, 4);
            if (!digit) break;
            ++exp;
        }
        history = Byte(exp < 3 ? exp : 3);
        recent = ((recent << 2) | history) & 15;
        unsigned result = 1u << exp, path = 1;
        auto *tail = prefix[exp < 15 ? exp : 15];
        while (exp) {
            const unsigned bit = 1u << --exp;
            unsigned digit = 0;
            if ((result | bit) <= limit) {
                auto &p = tail[path < 16 ? path : 0];
                digit = transfer(coder, (value & bit) != 0, p);
                train(p, digit, 6);
                if (digit) result |= bit;
            }
            path = 2 * path + digit;
        }
        return result;
    }
};

struct ExtremeModel : TileModel {
    ExtremeField rank_field, run_field;
    BWT_BOTH void init() {
        TileModel::init();
        rank_field.init();
        run_field.init();
    }
};

template<bool Extreme>
using Model = std::conditional_t<Extreme, ExtremeModel, TileModel>;

template<bool Ranks, bool Learned = true, bool Extreme = false>
BWT_BOTH unsigned encode_field(const Byte *input, unsigned size, Byte *output, unsigned capacity,
                               const Byte *ranks, Model<Extreme> &model,
                               const Byte *initial, unsigned live) {
    RangeWriter writer{output, capacity};
    if constexpr (Ranks) {
        fixed(writer, live - 1, 8);
        for (unsigned i = 0; i < live; ++i) fixed(writer, initial[i], 8);
    }
    for (unsigned at = 0; at < size && live > 1;) {
        if (writer.used >= capacity) return capacity;
        const unsigned byte = input[at], group = byte >> 5, rank = ranks[at];
        unsigned end = at + 1;
        while (end < size && input[end] == byte) ++end;
        if constexpr (Ranks) {
            writer.bit(rank == 0, model.retire);
            train(model.retire, rank == 0, 6);
            auto &history = model.rank_history[byte];
            if constexpr (Extreme) {
                if (rank) model.rank_field.code(writer, rank, live - 1, 0, model.ranks[byte],
                                                model.rank_prior[history], history);
            } else if (rank)
                integer<Learned>(writer, rank, live - 1, model.ranks[byte], model.rank_prior[history],
                        model.rank_trend[model.rank_trend_state], model.rank_tail[group], history,
                        model.rank_trend_state, model.rank_mix[group], model.rank_chain[byte]);
        } else {
            const unsigned limit = size - at - live + unsigned(!rank);
            auto &history = model.run_history[byte];
            if constexpr (Extreme)
                model.run_field.code(writer, end - at, limit, rank, model.runs[byte],
                                     model.run_prior[history], history);
            else integer<Learned>(writer, end - at, limit, model.runs[byte], model.run_prior[history],
                    model.run_trend[model.run_trend_state], model.run_tail[group], history,
                    model.run_trend_state, model.run_mix[group], model.run_chain[byte]);
        }
        at = end;
        live -= rank == 0;
    }
    const unsigned used = writer.finish();
    return used < capacity ? used : capacity;
}

template <bool Learned = true, bool Extreme = false>
inline bool decode_tile(const Byte *input, unsigned size, Byte *output, unsigned raw) {
    if (size < 14) return false;
    const unsigned rank_size = unsigned(input[0]) | unsigned(input[1]) << 8 |
                               unsigned(input[2]) << 16 | unsigned(input[3]) << 24;
    if (rank_size < 5 || rank_size > size - 9) return false;
    RangeReader reader{input + 4, rank_size};
    RangeReader runs{input + 4 + rank_size, size - 4 - rank_size};
    if (!reader.begin() || !runs.begin()) return false;
    Model<Extreme> model;
    model.init();
    unsigned live = fixed(reader, 0, 8) + 1;
    if (live > raw) return false;
    bool present[256]{};
    for (unsigned i = 0; i < live; ++i) {
        const unsigned byte = fixed(reader, 0, 8);
        if (present[byte]) return false;
        present[byte] = true;
        model.list[i] = Byte(byte);
    }
    unsigned at = 0;
    while (live > 1 && at < raw) {
        const unsigned byte = model.list[0], group = byte >> 5;
        const bool retire = reader.bit(model.retire) != 0;
        train(model.retire, retire, 6);
        auto &rank_history = model.rank_history[byte];
        unsigned rank = 0;
        if (!retire) {
            if constexpr (Extreme)
                rank = model.rank_field.code(reader, 0, live - 1, 0, model.ranks[byte],
                                             model.rank_prior[rank_history], rank_history);
            else rank = integer<Learned>(reader, 0, live - 1, model.ranks[byte], model.rank_prior[rank_history],
                      model.rank_trend[model.rank_trend_state], model.rank_tail[group],
                      rank_history, model.rank_trend_state, model.rank_mix[group], model.rank_chain[byte]);
        }
        // The other active bytes must still occur. A non-retired byte must
        // also occur again in some later run.
        const unsigned future = live - unsigned(retire);
        if (raw - at <= future) return false;
        const unsigned limit = raw - at - future;
        auto &run_history = model.run_history[byte];
        unsigned count;
        if constexpr (Extreme)
            count = model.run_field.code(runs, 0, limit, rank, model.runs[byte],
                                         model.run_prior[run_history], run_history);
        else count = integer<Learned>(runs, 0, limit, model.runs[byte],
                                       model.run_prior[run_history],
                                       model.run_trend[model.run_trend_state],
                                       model.run_tail[group], run_history,
                                       model.run_trend_state, model.run_mix[group], model.run_chain[byte]);
        if (!reader.valid || !runs.valid || count > limit) return false;
        for (unsigned i = 0; i < count; ++i) output[at++] = Byte(byte);
        model.insert(rank ? rank : --live);
    }
    if (live != 1 || at == raw) return false;
    while (at < raw) output[at++] = model.list[0];
    return reader.finished() && runs.finished();
}

#undef BWT_BOTH
}
