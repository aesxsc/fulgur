#pragma once

#include "v16_format.h"
#include <cmath>
#include <cstddef>

namespace fg::v16_reparse {

constexpr unsigned group_tiles = v16::group_sbs * v16::sb_tiles;
constexpr unsigned max_tiles = batch / max_tile;
constexpr unsigned ll_alphabet = 38u;
constexpr unsigned ml_alphabet = 38u;
constexpr unsigned dist_alphabet = 171u;
constexpr unsigned q_bias = 16384u;

struct alignas(16) Pass1Stats {
    uint32_t lit[v16::alpha_lit];
    uint32_t ll[v16::alpha_ll];
    uint32_t ml[2][v16::alpha_ml];
    uint32_t dist[4][v16::alpha_dist];
    uint32_t align[v16::alpha_align];
};

// Compact per-pilot SUB-rep0 literal histogram stats (16-bit counts: max 16,384 literals/tile).
struct alignas(16) PilotSubStats {
    uint16_t raw_h[4][256];
    uint16_t sub_h[4][256];
    uint32_t pred_lits;
    uint32_t overlap_lits;
    uint32_t pad[2];
};

struct alignas(16) Pass2Prices {
    uint16_t lit[v16::alpha_lit];
    uint16_t ml_cost[v16::alpha_ml]; // Marginalized LL + ML slot price in Q4.
    uint16_t dist[4][v16::alpha_dist];
    uint16_t align[v16::alpha_align];
};

static_assert(sizeof(Pass1Stats) == 4384u && sizeof(PilotSubStats) == 4112u && sizeof(Pass2Prices) == 2032u);
static_assert(offsetof(Pass1Stats, ll) == sizeof(Pass1Stats::lit) &&
              offsetof(Pass1Stats, ml) == offsetof(Pass1Stats, ll) + sizeof(Pass1Stats::ll) &&
              offsetof(Pass1Stats, dist) == offsetof(Pass1Stats, ml) + sizeof(Pass1Stats::ml) &&
              offsetof(Pass1Stats, align) == offsetof(Pass1Stats, dist) + sizeof(Pass1Stats::dist) &&
              sizeof(Pass1Stats) == offsetof(Pass1Stats, align) + sizeof(Pass1Stats::align));

constexpr size_t align256(size_t size) {
    return (size + 255u) & ~size_t(255u);
}

#if defined(__CUDACC__)
#define FG_REPARSE_HD __host__ __device__
#else
#define FG_REPARSE_HD
#endif

FG_REPARSE_HD constexpr unsigned group_count(unsigned active) {
    return (active + group_tiles - 1u) / group_tiles;
}

FG_REPARSE_HD constexpr unsigned group_pilot_step(unsigned gt, unsigned max_stride) {
    // Each step must leave at least four pilots when gt >= 4.
    // Steps 2, 4 and 8 first satisfy that bound at 7, 13 and 25 tiles.
    if (gt <= 6u || max_stride <= 1u) return 1u;
    if (gt <= 12u) return max_stride < 2u ? max_stride : 2u;
    if (gt <= 24u) return max_stride < 4u ? max_stride : 4u;
    return max_stride;
}

FG_REPARSE_HD constexpr unsigned group_pilot_count(unsigned gt, unsigned max_stride) {
    const unsigned step = group_pilot_step(gt, max_stride);
    return (gt + step - 1u) / step;
}

FG_REPARSE_HD constexpr unsigned total_pilot_count(unsigned total_tiles, unsigned max_stride) {
    return (total_tiles / group_tiles) * group_pilot_count(group_tiles, max_stride) +
           group_pilot_count(total_tiles % group_tiles, max_stride);
}

FG_REPARSE_HD constexpr unsigned group_pilot_offset(unsigned group, unsigned total_tiles,
                                                    unsigned max_stride) {
    if (group >= group_count(total_tiles)) return total_pilot_count(total_tiles, max_stride);
    return group * group_pilot_count(group_tiles, max_stride);
}

FG_REPARSE_HD constexpr unsigned pilot_tile_for_index(unsigned pilot_idx, unsigned total_tiles,
                                                      unsigned max_stride) {
    if (max_stride <= 1u) return pilot_idx;
    const unsigned full_pilots = group_pilot_count(group_tiles, max_stride);
    const unsigned full_groups = total_tiles / group_tiles;
    // A partial last group may have more pilots than a full group.
    const unsigned g = pilot_idx / full_pilots < full_groups
        ? pilot_idx / full_pilots : full_groups;
    const unsigned first = g * group_tiles;
    const unsigned remaining = total_tiles - first;
    const unsigned gt = remaining < group_tiles ? remaining : group_tiles;
    return first + (pilot_idx - g * full_pilots) * group_pilot_step(gt, max_stride);
}

static_assert(total_pilot_count(max_tiles, 4u) == 128u);
static_assert(total_pilot_count(max_tiles, 8u) == 64u);

// Verified against WavefrontScratch::words_per_tile at the CUDA call site.
constexpr size_t pricing_bytes(unsigned active) {
    return size_t(active) * (898u + 32u * 172u * 2u) * sizeof(unsigned);
}

struct Layout {
    size_t stats_offset;
    size_t sub_stats_offset;
    size_t prices_offset;
    size_t end;
};

constexpr Layout layout(unsigned active) {
    const size_t stats_offset = align256(pricing_bytes(active));
    // Pilot collection writes only the compact prefix of each reservation.
    // Keep offsets independent of the chosen sampling stride.
    const size_t sub_stats_offset = align256(stats_offset + size_t(active) * sizeof(Pass1Stats));
    const size_t prices_offset = align256(sub_stats_offset + size_t(active) * sizeof(PilotSubStats));
    return {stats_offset, sub_stats_offset, prices_offset,
            prices_offset + align256(size_t(group_count(active)) * sizeof(Pass2Prices))};
}

// The start of the live dense anchor offsets, bounded from below by the
// tile-stream span of keys[0] and the dense radix positions in positions[1].
constexpr size_t ranked_anchor_offsets_bytes(unsigned capacity) {
    const size_t input = size_t(capacity) * max_tile;
    return align256(2u * input) + (input ? (input - 2u) / 2u : 0u) * sizeof(unsigned);
}

constexpr bool fits(unsigned capacity, unsigned active) {
    return layout(active).end <= ranked_anchor_offsets_bytes(capacity);
}

constexpr bool all_layouts_fit() {
    // Layout components grow monotonically with active, so active == capacity
    // bounds every smaller active count for the same allocation.
    for (unsigned capacity = 1u; capacity <= max_tiles; ++capacity)
        if (!fits(capacity, capacity)) return false;
    return true;
}
static_assert(all_layouts_fit());

FG_REPARSE_HD inline unsigned q4_price(unsigned hits, unsigned total, unsigned alphabet) {
    const float ratio = float(total + alphabet) / float(hits + 1u);
#if defined(__CUDA_ARCH__)
    return __float2uint_rn(16.0f * __log2f(ratio));
#else
    return unsigned(std::lrint(16.0f * std::log2(ratio)));
#endif
}

FG_REPARSE_HD inline unsigned marginalized_ml_cost(unsigned ml0_hits, unsigned ml1_hits,
                                                    unsigned tot_ml0, unsigned tot_ml1,
                                                    unsigned ll0_price, unsigned ll1_weighted_cost) {
    const unsigned total = tot_ml0 + tot_ml1;
    const unsigned ml0 = q4_price(ml0_hits, tot_ml0, ml_alphabet);
    if (!total) return ll0_price + ml0;
    const unsigned ml1 = q4_price(ml1_hits, tot_ml1, ml_alphabet);
    // Weight the conditional LL and ML costs before rounding. The LL1 sum
    // already incorporates its conditional count, so no intermediate divide
    // or rounding is needed. A 512 KiB group has at most 174762 sequences.
    const unsigned weighted = tot_ml0 * (ll0_price + ml0) + ll1_weighted_cost + tot_ml1 * ml1;
    return (weighted + total / 2u) / total;
}

#undef FG_REPARSE_HD

} // namespace fg::v16_reparse
