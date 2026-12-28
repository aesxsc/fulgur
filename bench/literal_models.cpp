#include "internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <vector>

namespace {
using fg::byte;
using Histogram = std::array<unsigned, 256>;
using Contexts = std::array<Histogram, 8>;
constexpr unsigned record_models = 16; // 256 KiB at the high preset's 16 KiB tile size.
constexpr unsigned lane_overhead = fg::ans_lanes * 6; // state plus compressed size per lane.

unsigned samples(const Histogram &histogram) {
    return std::accumulate(histogram.begin(), histogram.end(), 0u);
}

// Quantize like the GPU's current table builder. The terms estimate expected
// coded byte cost, with explicit table bytes but without rANS rounding effects.
double model_cost(const Histogram &histogram, unsigned count, bool sparse, unsigned bitmap = 32) {
    if (!count) return 0;
    const auto dominant = std::max_element(histogram.begin(), histogram.end());
    const unsigned distinct = unsigned(std::count_if(histogram.begin(), histogram.end(),
                                                       [](unsigned n) { return n != 0; }));
    Histogram frequency{};
    unsigned total = 0;
    for (unsigned i = 0; i < 256; ++i) {
        if (!histogram[i]) continue;
        frequency[i] = 1 + histogram[i] * (fg::ans_scale - distinct) / count;
        total += frequency[i];
    }
    frequency[dominant - histogram.begin()] += fg::ans_scale - total;
    double bytes = sparse ? double(bitmap) : 0.0;
    for (unsigned i = 0; i < 256; ++i) {
        const unsigned f = frequency[i];
        if (f) bytes += histogram[i] * std::log2(double(fg::ans_scale) / f) / 8.0;
        if (!sparse || f) bytes += f < 128 ? 1 : 2;
    }
    return bytes;
}

double contexts_cost(const Contexts &contexts) {
    double cost = 1; // mask identifies the active context tables.
    for (const auto &hist : contexts) cost += model_cost(hist, samples(hist), true);
    return cost;
}

struct LiteralStats {
    Histogram tile{}, group{}, match_xor{};
    Contexts tile_context{}, group_context{};
    std::array<Histogram, 3> controls{}, slots{};
    size_t literal_count = 0;
    double baseline = 0, per_group_baseline = 0;
    double tile_gain = 0, group_plain_gain = 0, group_context_gain = 0;
    double control_base = 0, separated_gain = 0, slot_gain = 0, slot_adaptive_gain = 0;
    double matched_literal_gain = 0;
    unsigned group_records = 0, extra_bits = 0, last_distance = 0;

    static void observe(void *user, const byte *raw, unsigned offset, unsigned size,
                        unsigned history) {
        auto &self = *static_cast<LiteralStats *>(user);
        for (unsigned i = offset; i < offset + size; ++i) {
            const unsigned prev = i ? raw[i - 1] : history ? raw[-1] : 0;
            const unsigned predicted = self.last_distance ? *(raw + i - self.last_distance) : 0;
            ++self.tile[raw[i]];
            ++self.tile_context[prev >> 5][raw[i]];
            ++self.match_xor[raw[i] ^ predicted];
        }
    }

    static void match(void *user, unsigned distance) {
        static_cast<LiteralStats *>(user)->last_distance = distance;
    }

    static void field(void *user, unsigned kind, unsigned value) {
        auto &self = *static_cast<LiteralStats *>(user);
        unsigned slot = value;
        if (value >= 16) {
            unsigned msb = 4;
            for (unsigned n = value >> 5; n; n >>= 1) ++msb;
            slot = 16 + 2 * (msb - 4) + ((value >> (msb - 1)) & 1);
            self.extra_bits += msb - 1;
        }
        ++self.slots[kind][slot];
        while (value >= 128) {
            ++self.controls[kind][(value & 127) | 128];
            value >>= 7;
        }
        ++self.controls[kind][value];
    }

    void finish_control(bool split) {
        if (split) {
            Histogram all{};
            double separated = 0;
            // Charge 16-bit counts for the side-bit count and the number of slots.
            double slotted = 4 + (extra_bits + 7) / 8;
            for (unsigned kind = 0; kind < controls.size(); ++kind) {
                for (unsigned s = 0; s < 256; ++s) all[s] += controls[kind][s];
                separated += model_cost(controls[kind], samples(controls[kind]), true);
                slotted += model_cost(slots[kind], samples(slots[kind]), true, 8);
            }
            const double base = model_cost(all, samples(all), true);
            control_base += base;
            separated_gain += base - separated;
            slot_gain += base - slotted;
            slot_adaptive_gain += std::max(0.0, base - slotted);
        }
        controls = {};
        slots = {};
        extra_bits = 0;
    }

    static void end(void *user, bool coded, bool split) {
        auto &self = *static_cast<LiteralStats *>(user);
        const unsigned count = samples(self.tile);
        self.literal_count += count;
        const double base = coded ? model_cost(self.tile, count, split) : count;
        self.baseline += base;
        self.per_group_baseline += base;
        if (split) self.matched_literal_gain += std::max(0.0,
            base - model_cost(self.match_xor, count, true));
        const double conditional = contexts_cost(self.tile_context) + lane_overhead + 1;
        self.tile_gain += std::max(0.0, base - conditional);
        for (unsigned symbol = 0; symbol < 256; ++symbol) {
            self.group[symbol] += self.tile[symbol];
            for (unsigned c = 0; c < 8; ++c)
                self.group_context[c][symbol] += self.tile_context[c][symbol];
        }
        self.tile = {};
        self.tile_context = {};
        self.match_xor = {};
        self.last_distance = 0;
        self.finish_control(split);
        if (++self.group_records == record_models) self.flush_group();
    }

    void flush_group() {
        if (!group_records) return;
        const double overhead = lane_overhead * group_records + 1;
        group_plain_gain += std::max(0.0, per_group_baseline -
                                    model_cost(group, samples(group), true) - overhead);
        group_context_gain += std::max(0.0, per_group_baseline -
                                      contexts_cost(group_context) - overhead);
        per_group_baseline = 0;
        group_records = 0;
        group = {};
        group_context = {};
    }
};
} // namespace

bool probe_literal_models(const char *name, const std::vector<byte> &input) {
    fg_encoder *encoder = nullptr;
    if (fg_encoder_create(&encoder, FG_HIGH, FG_BACKEND_CUDA, 0) != FG_OK) return false;
    const std::unique_ptr<fg_encoder, decltype(&fg_encoder_destroy)> ctx(encoder, fg_encoder_destroy);
    std::vector<byte> packed(fg_compress_bound(input.size())), restored(input.size());
    size_t packed_size = 0, restored_size = 0;
    if (fg_compress(encoder, input.data(), input.size(), packed.data(), packed.size(), &packed_size) != FG_OK)
        return false;
    LiteralStats stats;
    const fg::literal_observer observer{&stats, LiteralStats::observe, LiteralStats::end,
                                        LiteralStats::field, LiteralStats::match};
    if (fg::decompress_observed(packed.data(), packed_size, restored.data(), restored.size(),
                               &restored_size, observer) != FG_OK ||
        restored_size != input.size() || restored != input) return false;
    stats.flush_group();
    std::printf("%s,%zu,%zu,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n", name, input.size(), packed_size,
                stats.literal_count, stats.baseline, stats.tile_gain, stats.group_plain_gain,
                stats.group_context_gain, stats.control_base, stats.separated_gain, stats.slot_gain,
                stats.slot_adaptive_gain, stats.matched_literal_gain);
    return true;
}
