#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "v16_reparse.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <numeric>

namespace {
namespace reparse = fg::v16_reparse;
using Frequencies = std::array<unsigned, 256>;

bool arena_layout() {
    constexpr unsigned max_tiles = fg::batch / fg::max_tile;
    static_assert(max_tiles == 512u);
    for (unsigned capacity = 1u; capacity <= max_tiles; ++capacity) {
        for (unsigned active = 1u; active <= capacity; ++active) {
            const auto arena = reparse::layout(active);
            const size_t stats_bytes = active * sizeof(reparse::Pass1Stats);
            const size_t sub_stats_bytes = active * sizeof(reparse::PilotSubStats);
            const size_t prices_bytes = reparse::group_count(active) * sizeof(reparse::Pass2Prices);
            if (!reparse::fits(capacity, active) ||
                arena.stats_offset != reparse::align256(reparse::pricing_bytes(active)) ||
                arena.sub_stats_offset % alignof(reparse::PilotSubStats) ||
                arena.sub_stats_offset != reparse::align256(arena.stats_offset + stats_bytes) ||
                arena.prices_offset % alignof(reparse::Pass2Prices) ||
                arena.prices_offset != reparse::align256(arena.sub_stats_offset + sub_stats_bytes) ||
                arena.end != arena.prices_offset + reparse::align256(prices_bytes) ||
                arena.end > reparse::ranked_anchor_offsets_bytes(capacity)) {
                std::fprintf(stderr, "Reparse arena overlaps at capacity %u and active count %u\n",
                             capacity, active);
                return false;
            }
        }
    }
    return true;
}

bool pilot_mapping() {
    constexpr unsigned max_tiles = reparse::max_tiles;
    for (unsigned stride : {1u, 4u, 8u}) {
        for (unsigned tiles = 1u; tiles <= max_tiles; ++tiles) {
            const unsigned pilots = reparse::total_pilot_count(tiles, stride);
            if (pilots > tiles || (stride == 4u && pilots > 128u)) return false;

            // The collector initializes exactly these compact stats entries.
            // Store the tile identity to check the reducer's group ranges.
            std::array<unsigned, max_tiles> stats{};
            stats.fill(max_tiles);
            for (unsigned p = 0u; p < pilots; ++p) {
                const unsigned tile = reparse::pilot_tile_for_index(p, tiles, stride);
                if (tile >= tiles || (p && tile <= stats[p - 1u])) {
                    std::fprintf(stderr, "Invalid pilot %u for %u tiles and stride %u\n", p, tiles, stride);
                    return false;
                }
                stats[p] = tile;
            }

            unsigned expected_begin = 0u;
            for (unsigned g = 0u; g < reparse::group_count(tiles); ++g) {
                const unsigned first = g * reparse::group_tiles;
                const unsigned gt = std::min(reparse::group_tiles, tiles - first);
                const unsigned step = reparse::group_pilot_step(gt, stride);
                const unsigned begin = reparse::group_pilot_offset(g, tiles, stride);
                const unsigned count = reparse::group_pilot_count(gt, stride);
                const unsigned end = begin + count;
                if (begin != expected_begin || end > pilots || count < std::min(gt, 4u) ||
                    (gt == reparse::group_tiles && count != reparse::group_tiles / stride)) {
                    std::fprintf(stderr, "Invalid pilot range for group %u, %u tiles, stride %u\n",
                                 g, tiles, stride);
                    return false;
                }
                for (unsigned p = begin; p < end; ++p) {
                    if (stats[p] != first + (p - begin) * step || stats[p] >= first + gt) {
                        std::fprintf(stderr, "Reducer reads invalid stats at %u for group %u, %u tiles, stride %u\n",
                                     p, g, tiles, stride);
                        return false;
                    }
                }
                if (stats[begin] != first ||
                    (gt > fg::v16::sb_tiles && stats[end - 1u] < first + fg::v16::sb_tiles)) {
                    std::fprintf(stderr, "Missing superblock pilot for group %u, %u tiles, stride %u\n",
                                 g, tiles, stride);
                    return false;
                }
                expected_begin = end;
            }
            if (expected_begin != pilots ||
                reparse::group_pilot_offset(reparse::group_count(tiles), tiles, stride) != pilots)
                return false;
        }
    }
    return true;
}

bool check_prefix_max(const Frequencies &freq, const char *name) {
    std::array<unsigned, 256> ends{};
    std::array<unsigned, 4096> marks{};
    unsigned start = 0u;
    for (unsigned s = 0u; s < freq.size(); ++s) {
        if (freq[s]) marks[start] = s;
        start += freq[s];
        ends[s] = start;
    }
    if (start != marks.size()) return false;

    // Build local prefixes, then carry the preceding threads in each warp
    // and the preceding warps into each 16-slot block.
    constexpr unsigned slots_per_thread = 16u, warp_size = 32u;
    std::array<unsigned, 256> incoming{};
    std::array<unsigned, 8> warp_max{};
    for (unsigned thread = 0u; thread < incoming.size(); ++thread) {
        const auto first = marks.begin() + thread * slots_per_thread;
        std::partial_sum(first, first + slots_per_thread, first,
                         [](unsigned a, unsigned b) { return std::max(a, b); });
        const unsigned warp = thread / warp_size;
        incoming[thread] = warp_max[warp];
        warp_max[warp] = std::max(warp_max[warp], first[slots_per_thread - 1u]);
    }
    unsigned earlier_warps = 0u;
    for (unsigned warp = 0u; warp < warp_max.size(); ++warp) {
        for (unsigned lane = 0u; lane < warp_size; ++lane) {
            const unsigned thread = warp * warp_size + lane;
            const unsigned carry = std::max(earlier_warps, incoming[thread]);
            for (unsigned i = thread * slots_per_thread; i < (thread + 1u) * slots_per_thread; ++i) {
                const unsigned sym = unsigned(std::upper_bound(ends.begin(), ends.end(), i) - ends.begin());
                if (std::max(marks[i], carry) != sym) {
                    std::fprintf(stderr, "Prefix-max mismatch for %s at slot %u\n", name, i);
                    return false;
                }
            }
        }
        earlier_warps = std::max(earlier_warps, warp_max[warp]);
    }
    return true;
}

bool symbol_tables() {
    Frequencies single_zero{}, single_255{}, sparse{}, peaked{}, dense{}, boundaries{};
    single_zero[0] = 4096u;
    single_255[255] = 4096u;
    sparse[13] = 147u;
    sparse[227] = 3949u;
    peaked[0] = 4095u;
    peaked[255] = 1u;
    dense.fill(16u);
    boundaries[0] = 15u;
    boundaries[1] = 1u;
    boundaries[7] = 495u;
    boundaries[127] = 1u;
    boundaries[198] = 1u;
    boundaries[255] = 3583u;
    return check_prefix_max(single_zero, "symbol 0") &&
           check_prefix_max(single_255, "symbol 255") &&
           check_prefix_max(sparse, "sparse pair") &&
           check_prefix_max(peaked, "peaked pair") &&
           check_prefix_max(dense, "dense alphabet") &&
           check_prefix_max(boundaries, "thread and warp boundaries");
}

bool entropy_prices() {
    using reparse::marginalized_ml_cost;
    using reparse::q4_price;
    constexpr unsigned group_bytes = reparse::group_tiles * fg::max_tile;
    const unsigned max_lit = q4_price(0u, group_bytes, fg::v16::alpha_lit);
    if (max_lit != 304u || q4_price(group_bytes, group_bytes, fg::v16::alpha_lit) != 0u ||
        q4_price(0u, 0u, fg::v16::alpha_lit) != 128u ||
        q4_price(0u, 0u, reparse::dist_alphabet) != 119u ||
        q4_price(0u, 0u, fg::v16::alpha_align) != 64u ||
        32u * max_lit >= reparse::q_bias || 512u * max_lit >= (1u << 20)) {
        std::fputs("Slot prices violate smoothing or the DP bounds\n", stderr);
        return false;
    }

    const unsigned empty_ll = q4_price(0u, 0u, reparse::ll_alphabet);
    const unsigned ll0 = q4_price(4u, 16u, reparse::ll_alphabet);
    const unsigned ll1 = q4_price(12u, 16u, reparse::ll_alphabet);
    if (marginalized_ml_cost(0u, 0u, 0u, 0u, empty_ll, 0u) != 168u ||
        marginalized_ml_cost(2u, 6u, 4u, 12u, ll0, 12u * ll1) != 88u) {
        std::fputs("Marginalized ML prices violate empty or mixed-context smoothing\n", stderr);
        return false;
    }

    // One match after 8192 literals in each tile suffices to exceed 304
    // Q4 at an unseen ML slot. The LL expectation includes its extra bits.
    unsigned slot = 0u, tail = 0u, bits = 0u;
    fg::v16::encode_ll_ml(8192u, slot, tail, bits);
    constexpr unsigned matches = reparse::group_tiles;
    const unsigned weighted_ll = matches * (q4_price(matches, matches, reparse::ll_alphabet) + 16u * bits);
    const unsigned rare_ml = marginalized_ml_cost(0u, 0u, 0u, matches,
        q4_price(0u, matches, reparse::ll_alphabet), weighted_ll);
    const unsigned max_matches = group_bytes / 3u;
    const unsigned ml_bound = q4_price(0u, max_matches, reparse::ll_alphabet) +
        q4_price(0u, max_matches, reparse::ml_alphabet) + 16u * 13u;
    if (rare_ml != 307u || rare_ml > ml_bound ||
        ml_bound > std::numeric_limits<uint16_t>::max()) {
        std::fputs("Marginalized ML prices violate the long-literal case or storage bound\n", stderr);
        return false;
    }
    return true;
}
} // namespace

int main() {
    return arena_layout() && pilot_mapping() && symbol_tables() && entropy_prices() ? 0 : 1;
}
