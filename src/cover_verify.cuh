__device__ __forceinline__ unsigned load4_cover(const byte *input, unsigned at, unsigned size) {
    const unsigned base_word = at >> 2;
    if ((base_word + 2u) * 4u <= size) {
        const auto *words = reinterpret_cast<const unsigned *>(input);
        return __funnelshift_r(words[base_word], words[base_word + 1u], (at & 3u) << 3);
    }
    if (at + 4u <= size) return load4(input + at);
    unsigned value = 0;
    for (unsigned i = 0; i < 4 && at + i < size; ++i)
        value |= unsigned(input[at + i]) << (i * 8);
    return value;
}

__device__ __forceinline__ void load12_fast_cover(const byte *input, unsigned start, unsigned size,
                                                  unsigned &v0, unsigned &v1, unsigned &v2) {
    const unsigned base_word = start >> 2;
    if ((base_word + 4u) * 4u <= size) {
        const auto *words = reinterpret_cast<const unsigned *>(input);
        const unsigned w0 = words[base_word];
        const unsigned w1 = words[base_word + 1u];
        const unsigned w2 = words[base_word + 2u];
        const unsigned w3 = words[base_word + 3u];
        const unsigned shift = (start & 3u) << 3;
        v0 = __funnelshift_r(w0, w1, shift);
        v1 = __funnelshift_r(w1, w2, shift);
        v2 = __funnelshift_r(w2, w3, shift);
        return;
    }
    v0 = load4_cover(input, start, size);
    v1 = load4_cover(input, start + 4u, size);
    v2 = load4_cover(input, start + 8u, size);
}

__device__ __forceinline__ void load_back_fast_cover(const byte *input, unsigned pos, unsigned size,
                                                     unsigned &b4, uint16_t &b2) {
    if (pos >= 6u) {
        const unsigned at = pos - 6u;
        const unsigned base = at >> 2;
        if ((base + 3u) * 4u <= size) {
            const auto *words = reinterpret_cast<const unsigned *>(input);
            const unsigned w0 = words[base];
            const unsigned w1 = words[base + 1u];
            const unsigned w2 = words[base + 2u];
            const unsigned sh = (at & 3u) << 3;
            const unsigned u0 = __funnelshift_r(w0, w1, sh);
            const unsigned u1 = __funnelshift_r(w1, w2, sh);
            b2 = uint16_t(u0 & 0xffffu);
            b4 = (u0 >> 16) | (u1 << 16);
            return;
        }
    }
    b4 = 0u;
    b2 = 0u;
    if (pos >= 1u) b4 |= unsigned(input[pos - 1u]) << 24;
    if (pos >= 2u) b4 |= unsigned(input[pos - 2u]) << 16;
    if (pos >= 3u) b4 |= unsigned(input[pos - 3u]) << 8;
    if (pos >= 4u) b4 |= unsigned(input[pos - 4u]);
    if (pos >= 5u) b2 |= uint16_t(unsigned(input[pos - 5u]) << 8);
}

// Select one four-byte word per triple of possible starts. Truncate the
// last triple so even its final candidate has four accessible bytes.
constexpr unsigned cover_max_back = 6u;
static_assert(quick_limit == 16u, "Cover verification stages three words after the key");
__host__ __device__ constexpr unsigned cover_count(unsigned n) {
    return n ? (n - 1u) / 3u : 0u;
}
__host__ __device__ constexpr unsigned cover_count_dense(unsigned n) {
    return n >= 4u ? (n - 2u) / 2u : 0u;
}
// Bit layout of each 32-bit packed cover match word in prepared[]:
//   bits  0..22 : distance   (23 bits, 1 .. group_size - 1)
//   bits 23..26 : len_code   ( 4 bits, 0 = empty, 1 .. 13 => forward length 4 .. 16)
//   bit  27     : dense pair offset (High only, carried with the group anchor)
//   bits 28..30 : back       ( 3 bits, 0 .. cover_max_back verified bytes before anchor)
//   bit  31     : needs_ext  ( 1 bit,  1 iff forward match reached verification cap and may extend)
//
// Post-shift candidate word returned by shift_cand_cover(packed, k):
//   bits  0..22 : distance   (23 bits)
//   bits 23..28 : actual_len ( 6 bits, 4 .. 22)
//   bits 29..30 : 0
//   bit  31     : needs_ext  ( 1 bit)
__device__ __forceinline__ unsigned shift_cand_cover(unsigned packed, unsigned k) {
    if (!packed) return 0u;
    const unsigned back = (packed >> 28) & 7u;
    if (back < k) return 0u;
    const unsigned len = ((packed >> distance_bits) & 15u) + 3u + k;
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
    // CUDA clz(0) is 32. Count the extra halfword only on a four-byte tie.
    const unsigned diff = cur_b4 ^ prev_b4;
    const unsigned tail = unsigned(cur_b2 ^ prev_b2);
    const unsigned equal = diff ? unsigned(__clz(diff)) : 16u + unsigned(__clz(tail));
    return min(max_back, equal >> 3);
}

template<bool Dense>
__global__ void build_keys_cover(const byte *input, unsigned size, unsigned num_keys,
                                 unsigned *keys, unsigned *positions, byte *offsets) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;
    static_assert(batch == group_size);
    // Prefer the same word even when the repeated region changes alignment.
    constexpr unsigned stride = Dense ? 2u : 3u;
    const unsigned base = idx * stride;
    unsigned lo, hi;
    if constexpr (Dense) {
        const unsigned shift = (base & 3u) << 3;
        if (base + 12u <= size) {
            const auto *w = reinterpret_cast<const unsigned *>(input) + (base >> 2);
            const unsigned w0 = w[0];
            const unsigned w1 = w[1];
            const unsigned w2 = w[2];
            lo = __funnelshift_r(w0, w1, shift);
            hi = __funnelshift_r(w1, w2, shift);
        } else {
            lo = load4_cover(input, base, size);
            hi = load4_cover(input, base + 4u, size);
        }
    } else {
        lo = load4_aligned(input, base, size);
        hi = load4_aligned(input, base + 4u, size);
    }
    unsigned digest = lo * 2654435761u;
    unsigned pos = base;
    #pragma unroll
    for (unsigned k = 1; k < stride; ++k) {
        const unsigned h = __funnelshift_r(lo, hi, k * 8u) * 2654435761u;
        if (base + k + 4u <= size && h < digest) {
            pos = base + k;
            digest = h;
        }
    }
    offsets[idx] = byte(pos - base);
    keys[idx] = (digest >> (32u - key_bits)) | (digest << key_bits);

    // Pack a 9-bit tag of the word after the cached prefix into the unused upper 9 bits of positions.
    const unsigned next4 = Dense ? load4_cover(input, pos + quick_limit, size)
                                 : load4_aligned(input, pos + quick_limit, size);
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
    // Stop at the first differing word instead of loading the later words.
    unsigned diff = cur0 ^ tile.bytes[0][previous];
    if (diff) return min(limit_len, 4u + (unsigned(__clz(__brev(diff))) >> 3));
    diff = cur1 ^ tile.bytes[1][previous];
    if (diff) return min(limit_len, 8u + (unsigned(__clz(__brev(diff))) >> 3));
    diff = cur2 ^ tile.bytes[2][previous];
    return min(limit_len, 12u + (unsigned(__clz(__brev(diff))) >> 3));
}

__device__ __forceinline__ int total_savings_cover(unsigned total_len, unsigned distance) {
    // Exact v16 bit-savings ranking: 1-cycle log2(distance) instead of coarse 7-bit varint steps.
    const unsigned log_d = 31u - unsigned(__clz(distance));
    const unsigned dist_bits = (distance <= 16u) ? 7u : (7u + log_d);
    return int(total_len * 8u) - int(dist_bits);
}

__device__ __forceinline__ unsigned pack_cover_match(Match m, unsigned back, bool needs_ext) {
    if (!m.length) return 0u;
    return (needs_ext ? 0x80000000u : 0u) | (back << 28) |
           ((m.length - 3u) << distance_bits) | m.distance;
}

template<bool Dense>
__device__ void verify_rank_cover(unsigned size, unsigned slot,
                                  unsigned first_valid, const RankVerifyTileCover &tile,
                                  uint2 *prepared, const byte *offsets) {
    constexpr unsigned max_d = Dense ? 20u : 8u;
    constexpr unsigned gap_start = Dense ? 10u : 8u;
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

    // A tag collision can affect ordering only. Pricing must still check
    // every byte beyond the 16-byte prefix, including the tagged word.
    const unsigned bonus = pos + quick_limit + 4u <= end ? 4u : 0u;
    const unsigned best_span = limit_len + tile_max_back + bonus;
    Match nearest, alt;
    unsigned nearest_back = 0u, alt_back = 0u;
    int alt_sav = 0;
    bool bucket_exhausted = false;
    for (unsigned d = first_d; d <= max_d && slot >= first_valid + d; ++d) {
        const unsigned previous = slot - d;
        const unsigned diff = tile.keys[previous] ^ key;
        if (diff & key_mask) {
            bucket_exhausted = true;
            break;
        }
        if (diff) continue;
        const unsigned prev = tile.positions[previous] & (group_size - 1u);
        const unsigned distance = pos - prev;
        if (nearest.length && total_savings_cover(best_span, distance) <= alt_sav) {
            bucket_exhausted = true;
            break;
        }
        if (nearest.length) {
            const bool tag_same = ((raw_pos ^ tile.positions[previous]) >> distance_bits) == 0u;
            const unsigned span_cap = limit_len + tile_max_back +
                ((tag_same && limit_len == quick_limit) ? bonus : 0u);
            if (total_savings_cover(span_cap, distance) <= alt_sav) continue;
        }
        const unsigned fwd_len = prefix_cached_cover(cur0, cur1, cur2, previous, tile, limit_len);
        if (!nearest.length) {
            const unsigned b = back_match_cover(cur_b4, cur_bhi, tile.back4[previous],
                                                tile.back_hi[previous], min(tile_max_back, prev));
            nearest = {fwd_len, distance, distance};
            nearest_back = b;
            if (nearest.distance == 1u && nearest.length == limit_len &&
                nearest_back == tile_max_back)
                break;
        } else {
            const bool continuation = fwd_len == quick_limit &&
                ((raw_pos ^ tile.positions[previous]) >> distance_bits) == 0u;
            const unsigned max_span = fwd_len + tile_max_back + (continuation ? bonus : 0u);
            if (total_savings_cover(max_span, distance) <= alt_sav) continue;
            const unsigned b = back_match_cover(cur_b4, cur_bhi, tile.back4[previous],
                                                tile.back_hi[previous], min(tile_max_back, prev));
            const unsigned span = fwd_len + b + (continuation ? bonus : 0u);
            const int sav = total_savings_cover(span, distance);
            if (sav > alt_sav) {
                alt = {fwd_len, distance, distance};
                alt_back = b;
                alt_sav = sav;
                if (span == best_span) break;
            }
        }
    }
    if (!nearest.length) return;

    if (!bucket_exhausted && bonus && total_savings_cover(best_span, 1u) > alt_sav) {
        for (unsigned idx = gap_start; idx < 16u; ++idx) {
            const unsigned gap = probe_gap(idx);
            if (slot < first_valid + gap) break;
            const unsigned previous = slot - gap;
            const unsigned diff = tile.keys[previous] ^ key;
            if (diff & key_mask) break;
            const unsigned prev_raw = tile.positions[previous];
            if (diff || ((raw_pos ^ prev_raw) >> distance_bits)) continue;
            const unsigned mismatch = (cur0 ^ tile.bytes[0][previous]) |
                                      (cur1 ^ tile.bytes[1][previous]) |
                                      (cur2 ^ tile.bytes[2][previous]);
            if (mismatch) continue;
            const unsigned prev = prev_raw & (group_size - 1u);
            const unsigned distance = pos - prev;
            const unsigned b = back_match_cover(cur_b4, cur_bhi, tile.back4[previous],
                                                tile.back_hi[previous], min(tile_max_back, prev));
            if (total_savings_cover(quick_limit + b + bonus, distance) > alt_sav) {
                alt = {quick_limit, distance, distance};
                alt_back = b;
                break;
            }
        }
    }
    const bool nearest_ext = nearest.length == quick_limit && pos + quick_limit < end;
    const bool alt_ext = alt.length == quick_limit && pos + quick_limit < end;
    unsigned p0 = pack_cover_match(nearest, nearest_back, nearest_ext);
    unsigned p1 = pack_cover_match(alt, alt_back, alt_ext);
    if constexpr (Dense) {
        if (offsets[pos / 2u]) {
            p0 |= 1u << 27;
            if (p1) p1 |= 1u << 27;
        }
    }
    prepared[pos / (Dense ? 2u : 3u)] = make_uint2(p0, p1);
}

template<bool Dense>
__global__ void sorted_matches_staged_cover(const byte *input, unsigned size, unsigned num_keys,
                                            const unsigned *keys, const unsigned *positions,
                                            uint2 *prepared, const byte *offsets) {
    constexpr unsigned max_d = Dense ? 20u : 8u;
    constexpr unsigned gap_start = Dense ? 10u : 8u;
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
            for (unsigned d = 1u; d <= max_d && slot >= first_valid + d; ++d) {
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
        if (!need_stage && slot + max_d >= rank_halo) {
            const unsigned d_start = (slot < rank_halo) ? (rank_halo - slot) : 1u;
            for (unsigned d = d_start; d <= max_d && slot + d < valid_end; ++d) {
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
            for (unsigned idx = gap_start; idx < 16u; ++idx) {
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
        if constexpr (Dense) {
            load12_fast_cover(input, pos + 4u, size, tile.bytes[0][slot], tile.bytes[1][slot],
                              tile.bytes[2][slot]);
            load_back_fast_cover(input, pos, size, tile.back4[slot], tile.back_hi[slot]);
        } else {
            load12_fast(input, pos + 4u, size, tile.bytes[0][slot], tile.bytes[1][slot],
                        tile.bytes[2][slot]);
            load_back_fast(input, pos, tile.back4[slot], tile.back_hi[slot]);
        }
    }
    __syncthreads();

    for (unsigned i = threadIdx.x; i < verify_ranks && base + i < num_keys; i += verify_threads)
        verify_rank_cover<Dense>(size, i + rank_halo, first_valid, tile, prepared, offsets);
}
