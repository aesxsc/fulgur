// Included by gpu.cu after the common ranked-match helpers.
#ifndef FG_CONTENT_ANCHORS
struct RankVerifyTile {
    unsigned keys[staged_ranks], positions[staged_ranks];
    unsigned bytes[3][staged_ranks];
    byte first_pred[verify_ranks];
};
#endif

__device__ __forceinline__ unsigned probe_gap(unsigned idx) {
    if (idx < 8) return idx + 1;
    const unsigned k = idx - 8;
    return ((k & 1u) ? 16u : 12u) << (k >> 1);
}

__device__ __forceinline__ unsigned load4_aligned(const byte *input, unsigned at, unsigned size) {
    const unsigned base_word = at >> 2;
    if ((base_word + 2) * 4 <= size) {
        const auto *words = reinterpret_cast<const unsigned *>(input);
        const unsigned shift = (at & 3u) << 3;
        const unsigned w0 = words[base_word];
        return shift ? __funnelshift_r(w0, words[base_word + 1], shift) : w0;
    }
    if (at + 4 <= size) return load4(input + at);
    unsigned value = 0;
    for (unsigned i = 0; i < 4 && at + i < size; ++i)
        value |= unsigned(input[at + i]) << (i * 8);
    return value;
}

__device__ __forceinline__ void load12_fast(const byte *input, unsigned start, unsigned size,
                                            unsigned &v0, unsigned &v1, unsigned &v2) {
    const unsigned base_word = start >> 2;
    if ((base_word + 4) * 4 <= size) {
        const auto *words = reinterpret_cast<const unsigned *>(input);
        const unsigned w0 = words[base_word];
        const unsigned w1 = words[base_word + 1];
        const unsigned w2 = words[base_word + 2];
        const unsigned shift = (start & 3u) << 3;
        if (!shift) {
            v0 = w0;
            v1 = w1;
            v2 = w2;
        } else {
            const unsigned w3 = words[base_word + 3];
            v0 = __funnelshift_r(w0, w1, shift);
            v1 = __funnelshift_r(w1, w2, shift);
            v2 = __funnelshift_r(w2, w3, shift);
        }
        return;
    }
    v0 = load4_aligned(input, start, size);
    v1 = load4_aligned(input, start + 4, size);
    v2 = load4_aligned(input, start + 8, size);
}

__device__ __forceinline__ void load16_fast(const byte *input, unsigned start, unsigned size,
                                            unsigned &v0, unsigned &v1,
                                            unsigned &v2, unsigned &v3) {
    const unsigned base_word = start >> 2;
    if ((base_word + 5) * 4 <= size) {
        const auto *words = reinterpret_cast<const unsigned *>(input);
        const unsigned w0 = words[base_word];
        const unsigned w1 = words[base_word + 1];
        const unsigned w2 = words[base_word + 2];
        const unsigned w3 = words[base_word + 3];
        const unsigned shift = (start & 3u) << 3;
        if (!shift) {
            v0 = w0;
            v1 = w1;
            v2 = w2;
            v3 = w3;
        } else {
            const unsigned w4 = words[base_word + 4];
            v0 = __funnelshift_r(w0, w1, shift);
            v1 = __funnelshift_r(w1, w2, shift);
            v2 = __funnelshift_r(w2, w3, shift);
            v3 = __funnelshift_r(w3, w4, shift);
        }
        return;
    }
    v0 = load4_aligned(input, start, size);
    v1 = load4_aligned(input, start + 4, size);
    v2 = load4_aligned(input, start + 8, size);
    v3 = load4_aligned(input, start + 12, size);
}

#ifndef FG_CONTENT_ANCHORS
__device__ __forceinline__ unsigned prefix_cached(unsigned cur0, unsigned cur1, unsigned cur2,
                                                  unsigned previous,
                                                  const RankVerifyTile &tile,
                                                  unsigned limit_len) {
    unsigned diff = cur0 ^ tile.bytes[0][previous];
    if (diff) return min(limit_len, 4u + unsigned((__ffs(diff) - 1) / 8));
    diff = cur1 ^ tile.bytes[1][previous];
    if (diff) return min(limit_len, 8u + unsigned((__ffs(diff) - 1) / 8));
    diff = cur2 ^ tile.bytes[2][previous];
    if (diff) return min(limit_len, 12u + unsigned((__ffs(diff) - 1) / 8));
    return min(limit_len, 16u);
}
#endif

__device__ __forceinline__ bool sentinel_matches(const byte *input, unsigned prev_at,
                                                 unsigned cur_off, unsigned size,
                                                 unsigned e0, unsigned e1,
                                                 unsigned e2, unsigned e3) {
    const unsigned word_idx = cur_off >> 2;
    const unsigned shift = (cur_off & 3u) << 3;
    unsigned lo = e0, hi = e1;
    if (word_idx == 1) { lo = e1; hi = e2; }
    else if (word_idx == 2) { lo = e2; hi = e3; }
    else if (word_idx == 3) { lo = e3; hi = 0; }
    const unsigned cur_word = shift ? __funnelshift_r(lo, hi, shift) : lo;
    return cur_word == load4_aligned(input, prev_at, size);
}

__device__ __forceinline__ unsigned match_ext_cached(const byte *input, unsigned prev_at,
                                                     unsigned ext_max, unsigned size,
                                                     unsigned e0, unsigned e1,
                                                     unsigned e2, unsigned e3) {
    const unsigned ext[4] = {e0, e1, e2, e3};
    unsigned matched = 0;
#pragma unroll
    for (unsigned w = 0; w < 4; ++w) {
        if (matched >= ext_max) break;
        const unsigned rem = ext_max - matched;
        const unsigned prev_word = load4_aligned(input, prev_at + matched, size);
        if (rem >= 4) {
            const unsigned diff = ext[w] ^ prev_word;
            if (diff) return matched + unsigned((__ffs(diff) - 1) / 8);
            matched += 4;
        } else {
            const unsigned mask = (1u << (rem * 8)) - 1u;
            const unsigned diff = (ext[w] ^ prev_word) & mask;
            if (diff) return matched + unsigned((__ffs(diff) - 1) / 8);
            return ext_max;
        }
    }
    return matched;
}

#ifdef FG_CONTENT_ANCHORS
#include "cover_verify.cuh"
#else
__device__ Match long_predecessor_exact(const byte *input, unsigned size, unsigned pos,
                                        unsigned end, unsigned slot, unsigned first_valid,
                                        unsigned first_d, unsigned cur0, unsigned cur1,
                                        unsigned cur2, const RankVerifyTile &tile,
                                        Match nearest, Match alternate,
                                        bool bucket_exhausted, unsigned exact_seen) {
    if (pos + 8 > end || !nearest.length ||
        (bucket_exhausted && exact_seen <= 2) ||
        (nearest.distance == 1 && nearest.length == min(quick_limit, end - pos))) return {};
    const unsigned key = tile.keys[slot];
    const unsigned limit = min(end, pos + 32);
    const unsigned max_len = limit - pos;
    unsigned e0 = 0, e1 = 0, e2 = 0, e3 = 0;
    bool cur_ext_loaded = false;
    Match best;
    for (unsigned idx = 0; idx < 16; ++idx) {
        const unsigned gap = probe_gap(idx);
        if (gap < first_d) continue;
        if (slot < first_valid + gap) break;
        const unsigned previous = slot - gap;
        const unsigned difference = tile.keys[previous] ^ key;
        if (difference & key_mask) break;
        if (difference) continue;
        if (tile.bytes[0][previous] != cur0) continue;
        const unsigned prev = tile.positions[previous], distance = pos - prev;
        if (distance == nearest.distance || distance == alternate.distance) continue;
        unsigned length = min(max_len, 16u);
        unsigned diff1 = cur1 ^ tile.bytes[1][previous];
        if (diff1) {
            length = min(max_len, 8u + unsigned((__ffs(diff1) - 1) / 8));
        } else {
            unsigned diff2 = cur2 ^ tile.bytes[2][previous];
            if (diff2) length = min(max_len, 12u + unsigned((__ffs(diff2) - 1) / 8));
        }
        const unsigned needed = unsigned(best.savings()) + 3 + varsize(distance);
        if (needed > max_len) break;
        if (length == 16 && pos + 16 < limit) {
            if (!cur_ext_loaded) {
                load16_fast(input, pos + 16, size, e0, e1, e2, e3);
                cur_ext_loaded = true;
            }
            if (needed >= 20 &&
                !sentinel_matches(input, prev + needed - 4, needed - 20, size, e0, e1, e2, e3))
                continue;
            length += match_ext_cached(input, prev + 16, max_len - 16u, size, e0, e1, e2, e3);
        }
        const Match candidate{length, distance, distance};
        if (candidate.savings() > best.savings()) {
            best = candidate;
            if (best.length == max_len) break;
        }
    }
    return best;
}

__device__ void verify_rank_staged(const byte *input, unsigned size, unsigned slot,
                                      unsigned first_valid, const RankVerifyTile &tile,
                                      PreparedMatches *prepared) {
    const unsigned first_d = tile.first_pred[slot - rank_halo];
    if (!first_d) return;
    const unsigned pos = tile.positions[slot];
    const unsigned end = min(size, (pos / max_tile + 1) * max_tile);
    if (pos + 4 > end) return;
    const unsigned key = tile.keys[slot];
    const unsigned limit = min(end, pos + quick_limit);
    const unsigned limit_len = limit - pos;
    const unsigned cur0 = tile.bytes[0][slot];
    const unsigned cur1 = tile.bytes[1][slot];
    const unsigned cur2 = tile.bytes[2][slot];
    Match nearest, alternate;
    bool bucket_exhausted = false;
    unsigned exact_seen = 0;
    constexpr unsigned probes = 8;
    for (unsigned d = first_d; d <= probes && slot >= first_valid + d; ++d) {
        const unsigned previous = slot - d;
        const unsigned difference = tile.keys[previous] ^ key;
        if (difference & key_mask) {
            bucket_exhausted = true;
            break;
        }
        if (difference) continue;
        ++exact_seen;
        const unsigned distance = pos - tile.positions[previous];
        const Match candidate{prefix_cached(cur0, cur1, cur2, previous, tile, limit_len),
                              distance, distance};
        if (candidate.length && !nearest.length) {
            nearest = candidate;
            if (nearest.distance == 1 && nearest.length == limit_len) break;
        } else if (candidate.savings() > alternate.savings()) {
            alternate = candidate;
            if (alternate.length == limit_len) break;
        }
    }
    const auto long_key = long_predecessor_exact(input, size, pos, end, slot, first_valid,
                                                 first_d, cur0, cur1, cur2, tile, nearest,
                                                 alternate, bucket_exhausted, exact_seen);
    if (nearest.length) {
        prepared[pos].local = pack_match(nearest);
        if (alternate.length) prepared[pos].remote = pack_match(alternate);
        if (long_key.length) prepared[pos].long_key = pack_match(long_key);
    }
}

__global__ void sorted_matches_staged(const byte *input, unsigned size, const unsigned *keys,
                                         const unsigned *positions, PreparedMatches *prepared) {
    __shared__ RankVerifyTile tile;
    const unsigned base = blockIdx.x * verify_ranks;
    const unsigned first_valid = base < rank_halo ? rank_halo - base : 0;
    const unsigned valid_end = min(staged_ranks, rank_halo + (size - base));

    for (unsigned slot = threadIdx.x; slot < staged_ranks; slot += verify_threads) {
        if (slot < first_valid || slot >= valid_end) continue;
        tile.keys[slot] = keys[base + slot - rank_halo];
    }
    __syncthreads();

    const unsigned base_key24 = tile.keys[rank_halo] & key_mask;
    for (unsigned slot = threadIdx.x; slot < staged_ranks; slot += verify_threads) {
        if (slot < first_valid || slot >= valid_end) continue;
        const unsigned key = tile.keys[slot];
        unsigned pred = 0;
        bool need_stage = false;

        if (slot >= rank_halo) {
            for (unsigned d = 1; d <= 8 && slot >= first_valid + d; ++d) {
                const unsigned diff = tile.keys[slot - d] ^ key;
                if (diff & key_mask) break;
                if (!diff) {
                    pred = d;
                    break;
                }
            }
            tile.first_pred[slot - rank_halo] = byte(pred);
            need_stage = pred != 0;
        } else if ((key & key_mask) != base_key24) {
            continue;
        }

        if (!need_stage) {
            for (unsigned idx = 0; idx < 16; ++idx) {
                const unsigned target = slot + probe_gap(idx);
                if (target >= valid_end) break;
                if (target < rank_halo) continue;
                const unsigned diff = tile.keys[target] ^ key;
                if (diff & key_mask) break;
                if (!diff) {
                    need_stage = true;
                    break;
                }
            }
        }

        if (!need_stage) continue;
        const unsigned rank = base + slot - rank_halo;
        const unsigned pos = positions[rank];
        tile.positions[slot] = pos;
        load12_fast(input, pos + 4, size, tile.bytes[0][slot], tile.bytes[1][slot],
                    tile.bytes[2][slot]);
    }
    __syncthreads();

    for (unsigned i = threadIdx.x; i < verify_ranks && base + i < size; i += verify_threads)
        verify_rank_staged(input, size, i + rank_halo, first_valid, tile, prepared);
}
#endif
