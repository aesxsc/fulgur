// Included by rank_verify.cuh when FG_DC6_REFINE or FG_DC7_REFINE is enabled.
// Implements a 3-residue sparse difference cover rank-sorted directory:
//   - FG_DC6_REFINE: {0, 1, 3} mod 6 (50.0% density, max shift 5, 32.0 MiB prepared / 8 MiB)
//   - FG_DC7_REFINE: {0, 1, 3} mod 7 (42.9% density, max shift 6, 27.4 MiB prepared / 8 MiB)
// Uses 9-bit lookahead tags, 5- or 6-byte backward-match verification,
// back-aware alternate scoring, and 64-bit aligned two-slot compact storage.

__host__ __device__ __forceinline__ unsigned cover_div3_fast(unsigned x) {
#ifdef __CUDA_ARCH__
    // Exact for all x < 2^31.
    return __umulhi(x, 0x55555556u);
#else
    return x / 3u;
#endif
}

__host__ __device__ __forceinline__ unsigned cover_div7_fast(unsigned x) {
#ifdef __CUDA_ARCH__
    // Exact for all x < 10^9 (batch <= 8 MiB < 10^7).
    return __umulhi(x, 0x24924925u);
#else
    return x / 7u;
#endif
}

constexpr unsigned cover_mod = 7u;
constexpr unsigned cover_max_back = 6u;
constexpr unsigned cover_rem_lut = 0x03332210u; // count of {0,1,3} < r for r = 0..6

__host__ __device__ __forceinline__ unsigned cover_div_mod(unsigned x) {
    return cover_div7_fast(x);
}

__host__ __device__ __forceinline__ unsigned cover_rem_cnt(unsigned r) {
    return (cover_rem_lut >> (r * 4u)) & 3u;
}

// Count of cover anchors in [0, n), which also equals both the compact index of
// any cover anchor at n and the index of the first cover anchor >= n.
__host__ __device__ __forceinline__ unsigned cover_count(unsigned n) {
    const unsigned q = cover_div_mod(n);
    const unsigned r = n - q * cover_mod;
    return q * 3u + cover_rem_cnt(r);
}

__host__ __device__ __forceinline__ unsigned cover_pos(unsigned idx) {
    const unsigned q = cover_div3_fast(idx);
    const unsigned r = idx - q * 3u;
    // Residue map: 0 -> 0, 1 -> 1, 2 -> 3.
    return q * cover_mod + r + (r >> 1);
}

__host__ __device__ __forceinline__ unsigned cover_index(unsigned pos) {
    return cover_count(pos);
}

// Bit layout of each 32-bit packed cover match word in prepared[]:
//   bits  0..22 : distance   (23 bits, 1 .. group_size - 1)
//   bits 23..27 : len_code   ( 5 bits, 0 = empty, 1 .. 29 => forward length 4 .. 32)
//   bits 28..30 : back       ( 3 bits, 0 .. cover_max_back verified bytes before anchor)
//   bit  31     : needs_ext  ( 1 bit,  1 iff forward match reached verification cap and may extend)
//
// Post-shift candidate word returned by shift_cand_cover(packed, k):
//   bits  0..22 : distance   (23 bits)
//   bits 23..28 : actual_len ( 6 bits, 4 .. 38)
//   bits 29..30 : 0
//   bit  31     : needs_ext  ( 1 bit)
__device__ __forceinline__ unsigned shift_cand_cover(unsigned packed, unsigned k) {
    if (!packed) return 0u;
    const unsigned back = (packed >> 28) & 7u;
    if (back < k) return 0u;
    const unsigned len = ((packed >> distance_bits) & 31u) + 3u + k;
    return (packed & 0x807fffffu) | (len << distance_bits);
}

// Loads input[pos-6 .. pos-1]: b4 holds [pos-4..pos-1] (pos-1 in bits 24..31),
// b2 holds [pos-6, pos-5] (pos-5 in bits 8..15). Caller guarantees pos + 4 <= size.
__device__ __forceinline__ void load_back_fast(const byte *input, unsigned pos,
                                               unsigned &b4, uint16_t &b2) {
    if (pos >= 6u) {
        const unsigned at = pos - 6u;
        const unsigned base = at >> 2;
        const unsigned rem = at & 3u;
        const auto *words = reinterpret_cast<const unsigned *>(input);
        const unsigned w0 = words[base];
        const unsigned w1 = words[base + 1u];
        if (rem == 0u) {
            b2 = uint16_t(w0 & 0xffffu);
            b4 = __funnelshift_r(w0, w1, 16);
        } else if (rem == 1u) {
            b2 = uint16_t((w0 >> 8) & 0xffffu);
            b4 = __funnelshift_r(w0, w1, 24);
        } else if (rem == 2u) {
            b2 = uint16_t(w0 >> 16);
            b4 = w1;
        } else {
            const unsigned w2 = words[base + 2u];
            b2 = uint16_t(__funnelshift_r(w0, w1, 24) & 0xffffu);
            b4 = __funnelshift_r(w1, w2, 8);
        }
        return;
    }
    b4 = 0u;
    b2 = 0u;
    if (pos >= 1u) b4 |= unsigned(input[pos - 1u]) << 24;
    if (pos >= 2u) b4 |= unsigned(input[pos - 2u]) << 16;
    if (pos >= 3u) b4 |= unsigned(input[pos - 3u]) << 8;
    if (pos >= 4u) b4 |= unsigned(input[pos - 4u]);
    if (pos >= 5u) b2 |= uint16_t(unsigned(input[pos - 5u]) << 8);
}

__device__ __forceinline__ unsigned back_match_cover(unsigned cur_b4, uint16_t cur_b2,
                                                     unsigned prev_b4, uint16_t prev_b2,
                                                     unsigned max_back) {
    if (!max_back) return 0u;
    const unsigned diff4 = cur_b4 ^ prev_b4;
    if (diff4) return min(max_back, unsigned(__clz(diff4) >> 3));
    if (max_back <= 4u) return max_back;
    const unsigned diff2 = unsigned(cur_b2 ^ prev_b2);
    if (diff2 & 0xff00u) return 4u;
    if (diff2) return 5u;
    return min(max_back, 6u);
}

__global__ void build_keys_cover(const byte *input, unsigned size, unsigned num_keys,
                                 unsigned *keys, unsigned *positions) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;
    static_assert(batch == group_size);
    const unsigned pos = cover_pos(idx);
    // Caller guarantees num_keys == cover_count(size - 3), so pos + 4 <= size.
    const unsigned word = load4_aligned(input, pos, size);
    const unsigned digest = word * 2654435761u;
    keys[idx] = (digest >> (32u - key_bits)) | (digest << key_bits);

    // Pack a 9-bit tag of input[pos+4..pos+7] into the unused upper 9 bits of positions.
    const unsigned next4 = load4_aligned(input, pos + 4u, size);
    const unsigned tag9 = (next4 * 2654435761u) >> distance_bits;
    positions[idx] = (tag9 << distance_bits) | pos;
}

struct RankVerifyTileCover {
    unsigned keys[staged_ranks];
    unsigned positions[staged_ranks];
    unsigned bytes[3][staged_ranks];
    unsigned back4[staged_ranks];
    uint16_t back_hi[staged_ranks];
    byte first_pred[verify_ranks];
};

__device__ __forceinline__ unsigned prefix_cached_cover(unsigned cur0, unsigned cur1, unsigned cur2,
                                                        unsigned previous,
                                                        const RankVerifyTileCover &tile,
                                                        unsigned limit_len) {
    unsigned diff = cur0 ^ tile.bytes[0][previous];
    if (diff) return min(limit_len, 4u + unsigned((__ffs(diff) - 1) / 8));
    diff = cur1 ^ tile.bytes[1][previous];
    if (diff) return min(limit_len, 8u + unsigned((__ffs(diff) - 1) / 8));
    diff = cur2 ^ tile.bytes[2][previous];
    if (diff) return min(limit_len, 12u + unsigned((__ffs(diff) - 1) / 8));
    return min(limit_len, 16u);
}

__device__ __forceinline__ int total_savings_cover(unsigned total_len, unsigned distance) {
    // total_len is in 4..38, so varsize(total_len - 4) == 1 always.
    return int(total_len) - int(2u + varsize(distance));
}

__device__ __forceinline__ unsigned pack_cover_match(Match m, unsigned back, bool needs_ext) {
    if (!m.length) return 0u;
    return (needs_ext ? 0x80000000u : 0u) | (back << 28) |
           ((m.length - 3u) << distance_bits) | m.distance;
}

__device__ void verify_rank_cover(const byte *input, unsigned size, unsigned slot,
                                  unsigned first_valid, const RankVerifyTileCover &tile,
                                  uint2 *prepared) {
    const unsigned first_d = tile.first_pred[slot - rank_halo];
    if (!first_d) return;
    const unsigned raw_pos = tile.positions[slot];
    const unsigned pos = raw_pos & (group_size - 1u);
    const unsigned tile_off = pos & (max_tile - 1u);
    const unsigned end = min(size, (pos - tile_off) + max_tile);
    if (pos + 4u > end) return;
    const unsigned key = tile.keys[slot];
    const unsigned limit_len = min(quick_limit, end - pos);
    const unsigned tile_max_back = min(cover_max_back, tile_off);
    const unsigned cur0 = tile.bytes[0][slot];
    const unsigned cur1 = tile.bytes[1][slot];
    const unsigned cur2 = tile.bytes[2][slot];
    const unsigned cur_b4 = tile.back4[slot];
    const auto cur_bhi = tile.back_hi[slot];

    Match nearest, alt;
    unsigned nearest_back = 0u, alt_back = 0u;
    int alt_sav = 0;
    bool bucket_exhausted = false;
    for (unsigned d = first_d; d <= 8u && slot >= first_valid + d; ++d) {
        const unsigned previous = slot - d;
        const unsigned diff = tile.keys[previous] ^ key;
        if (diff & key_mask) {
            bucket_exhausted = true;
            break;
        }
        if (diff) continue;
        const unsigned prev = tile.positions[previous] & (group_size - 1u);
        const unsigned distance = pos - prev;
        const unsigned fwd_len = prefix_cached_cover(cur0, cur1, cur2, previous, tile, limit_len);
        const unsigned b = back_match_cover(cur_b4, cur_bhi, tile.back4[previous],
                                            tile.back_hi[previous], min(tile_max_back, prev));
        if (!nearest.length) {
            nearest = {fwd_len, distance, distance};
            nearest_back = b;
            if (nearest.distance == 1u && nearest.length == limit_len &&
                nearest_back == tile_max_back)
                break;
        } else {
            const int sav = total_savings_cover(fwd_len + b, distance);
            if (sav > alt_sav) {
                alt = {fwd_len, distance, distance};
                alt_back = b;
                alt_sav = sav;
                if (alt.length == limit_len && alt_back == tile_max_back) break;
            }
        }
    }
    if (!nearest.length) return;

    bool alt_extended = false;
    const unsigned max_len = min(32u, end - pos);
    if (!bucket_exhausted && pos + 8u <= end &&
        !(nearest.distance == 1u && nearest.length == limit_len &&
          nearest_back == tile_max_back)) {
        const unsigned my_tag9 = raw_pos >> distance_bits;
        unsigned e0 = 0u, e1 = 0u, e2 = 0u, e3 = 0u;
        bool cur_ext_loaded = false;
        for (unsigned idx = 8u; idx < 16u; ++idx) {
            const unsigned gap = probe_gap(idx);
            if (slot < first_valid + gap) break;
            const unsigned previous = slot - gap;
            const unsigned diff = tile.keys[previous] ^ key;
            if (diff & key_mask) break;
            if (diff) continue;
            const unsigned prev_raw = tile.positions[previous];
            if ((prev_raw >> distance_bits) != my_tag9) continue;
            if (tile.bytes[0][previous] != cur0) continue;
            const unsigned prev = prev_raw & (group_size - 1u);
            const unsigned distance = pos - prev;
            unsigned length = min(max_len, 16u);
            const unsigned diff1 = cur1 ^ tile.bytes[1][previous];
            if (diff1) {
                length = min(max_len, 8u + unsigned((__ffs(diff1) - 1) / 8));
            } else {
                const unsigned diff2 = cur2 ^ tile.bytes[2][previous];
                if (diff2) length = min(max_len, 12u + unsigned((__ffs(diff2) - 1) / 8));
            }
            const unsigned b = back_match_cover(cur_b4, cur_bhi, tile.back4[previous],
                                                tile.back_hi[previous], min(tile_max_back, prev));
            if (alt.length == 16u && !alt_extended && max_len > 16u &&
                (length == 16u || total_savings_cover(length + b, distance) > alt_sav)) {
                if (!cur_ext_loaded) {
                    load16_fast(input, pos + 16u, size, e0, e1, e2, e3);
                    cur_ext_loaded = true;
                }
                const unsigned alt_prev = pos - alt.distance;
                alt.length += match_ext_cached(input, alt_prev + 16u, max_len - 16u, size,
                                               e0, e1, e2, e3);
                alt_sav = total_savings_cover(alt.length + alt_back, alt.distance);
                alt_extended = true;
                if (alt.length == max_len && alt_back == tile_max_back) break;
            }
            const unsigned needed_total = unsigned(alt_sav) + 3u + varsize(distance);
            if (needed_total > max_len + tile_max_back) break;
            const unsigned needed_fwd = (needed_total > b) ? (needed_total - b) : 0u;
            if (needed_fwd > max_len) continue;
            if (length < 16u) {
                if (length < needed_fwd) continue;
            } else if (max_len > 16u) {
                if (!cur_ext_loaded) {
                    load16_fast(input, pos + 16u, size, e0, e1, e2, e3);
                    cur_ext_loaded = true;
                }
                if (needed_fwd >= 20u &&
                    !sentinel_matches(input, prev + needed_fwd - 4u, needed_fwd - 20u, size,
                                      e0, e1, e2, e3))
                    continue;
                length += match_ext_cached(input, prev + 16u, max_len - 16u, size,
                                           e0, e1, e2, e3);
            }
            const int sav = total_savings_cover(length + b, distance);
            if (sav > alt_sav) {
                alt = {length, distance, distance};
                alt_back = b;
                alt_sav = sav;
                alt_extended = (length >= 16u && max_len > 16u);
                if (alt.length == max_len && alt_back == tile_max_back) break;
            }
        }
    }

    const bool nearest_ext = (nearest.length == quick_limit) && (pos + quick_limit < end);
    const bool alt_ext = alt_extended
                             ? (alt.length == max_len && pos + max_len < end)
                             : (alt.length == quick_limit && pos + quick_limit < end);
    const unsigned p0 = pack_cover_match(nearest, nearest_back, nearest_ext);
    const unsigned p1 = pack_cover_match(alt, alt_back, alt_ext);
    prepared[cover_index(pos)] = make_uint2(p0, p1);
}

__global__ void sorted_matches_staged_cover(const byte *input, unsigned size, unsigned num_keys,
                                            const unsigned *keys, const unsigned *positions,
                                            uint2 *prepared) {
    __shared__ RankVerifyTileCover tile;
    const unsigned base = blockIdx.x * verify_ranks;
    const unsigned first_valid = base < rank_halo ? rank_halo - base : 0u;
    const unsigned valid_end = min(staged_ranks, rank_halo + (num_keys - base));

    for (unsigned slot = threadIdx.x; slot < staged_ranks; slot += verify_threads) {
        if (slot < first_valid || slot >= valid_end) continue;
        const unsigned rank = base + slot - rank_halo;
        tile.keys[slot] = keys[rank];
        tile.positions[slot] = positions[rank];
    }
    __syncthreads();

    const unsigned base_key24 = tile.keys[rank_halo] & key_mask;
    for (unsigned slot = threadIdx.x; slot < staged_ranks; slot += verify_threads) {
        if (slot < first_valid || slot >= valid_end) continue;
        const unsigned key = tile.keys[slot];
        unsigned pred = 0u;
        bool need_stage = false;

        if (slot >= rank_halo) {
            for (unsigned d = 1u; d <= 8u && slot >= first_valid + d; ++d) {
                const unsigned diff = tile.keys[slot - d] ^ key;
                if (diff & key_mask) break;
                if (!diff) {
                    pred = d;
                    break;
                }
            }
            tile.first_pred[slot - rank_halo] = byte(pred);
            need_stage = pred != 0u;
        } else if ((key & key_mask) != base_key24) {
            continue;
        }

        bool bucket_open = true;
        if (!need_stage && slot + 8u >= rank_halo) {
            const unsigned d_start = (slot < rank_halo) ? (rank_halo - slot) : 1u;
            for (unsigned d = d_start; d <= 8u && slot + d < valid_end; ++d) {
                const unsigned diff = tile.keys[slot + d] ^ key;
                if (diff & key_mask) {
                    bucket_open = false;
                    break;
                }
                if (!diff) {
                    need_stage = true;
                    break;
                }
            }
        }

        if (!need_stage && bucket_open) {
            const unsigned my_tag9 = tile.positions[slot] >> distance_bits;
            for (unsigned idx = 8u; idx < 16u; ++idx) {
                const unsigned target = slot + probe_gap(idx);
                if (target >= valid_end) break;
                if (target < rank_halo) continue;
                const unsigned diff = tile.keys[target] ^ key;
                if (diff & key_mask) break;
                if (!diff && (tile.positions[target] >> distance_bits) == my_tag9) {
                    need_stage = true;
                    break;
                }
            }
        }

        if (!need_stage) continue;
        const unsigned pos = tile.positions[slot] & (group_size - 1u);
        load12_fast(input, pos + 4u, size, tile.bytes[0][slot], tile.bytes[1][slot],
                    tile.bytes[2][slot]);
        load_back_fast(input, pos, tile.back4[slot], tile.back_hi[slot]);
    }
    __syncthreads();

    for (unsigned i = threadIdx.x; i < verify_ranks && base + i < num_keys; i += verify_threads)
        verify_rank_cover(input, size, i + rank_halo, first_valid, tile, prepared);
}
