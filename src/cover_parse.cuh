// Included by wavefront_parse.cuh.
// Combines short warp-local matches with the ranked sparse cover.

__device__ __forceinline__ void load_warp32_words(const byte *src, unsigned base, unsigned raw,
                                                  unsigned lane, unsigned &word0, unsigned &word1) {
    unsigned w = 0u;
    if (lane < 10u) {
        const unsigned woff = base + (lane << 2);
        if (woff + 4u <= raw) {
            w = __ldg(reinterpret_cast<const unsigned *>(src) + (woff >> 2));
        } else if (woff < raw) {
            for (unsigned b = 0u; b < 4u && woff + b < raw; ++b)
                w |= unsigned(__ldg(src + woff + b)) << (b << 3);
        }
    }
    const unsigned w_idx = lane >> 2;
    const unsigned bit_shift = (lane & 3u) << 3;
    const unsigned rw0 = __shfl_sync(0xffffffffu, w, int(w_idx));
    const unsigned rw1 = __shfl_sync(0xffffffffu, w, int(w_idx + 1u));
    const unsigned rw2 = __shfl_sync(0xffffffffu, w, int(w_idx + 2u));
    word0 = __funnelshift_r(rw0, rw1, bit_shift);
    word1 = __funnelshift_r(rw1, rw2, bit_shift);
}

// Warp-parallel full-suffix equality check for greedy tile verification.
// Compares [at, end) against [prev, prev + (end - at)) using 4-byte loads per lane,
// returning true iff every byte matches through end.
__device__ __forceinline__ bool match_warp_equal_to_end(const byte *src, unsigned at,
                                                        unsigned prev, unsigned end,
                                                        unsigned lane) {
    const unsigned count = end - at;
    unsigned off = 0u;
    while (off + 128u <= count) {
        const unsigned p = at + off + (lane << 2);
        const unsigned q = prev + off + (lane << 2);
        const unsigned a = unsigned(src[p]) | (unsigned(src[p + 1u]) << 8) |
                           (unsigned(src[p + 2u]) << 16) | (unsigned(src[p + 3u]) << 24);
        const unsigned b = unsigned(src[q]) | (unsigned(src[q + 1u]) << 8) |
                           (unsigned(src[q + 2u]) << 16) | (unsigned(src[q + 3u]) << 24);
        if (__any_sync(0xffffffffu, a != b)) return false;
        off += 128u;
    }
    while (off < count) {
        const unsigned i = off + lane;
        const bool bad = (i < count) && (src[at + i] != src[prev + i]);
        if (__any_sync(0xffffffffu, bad)) return false;
        off += 32u;
    }
    return true;
}

template<bool Dense>
__device__ unsigned check_greedy_cover_warp(const byte *input, unsigned start, unsigned raw,
                                            unsigned at, const uint2 *prepared,
                                            const byte *offsets, unsigned lane) {
    constexpr unsigned stride = Dense ? 2u : 3u;
    const unsigned pos = start + at;
    const unsigned needed = raw - at;
    const unsigned keys = Dense ? cover_count_dense(start + raw) : cover_count(start + raw);
    for (unsigned i = pos / stride; i < keys && stride * i <= pos + 6u; ++i) {
        const unsigned k = stride * i + offsets[i] - pos;
        if (k > 6u || k + 4u > needed) continue;
        const uint2 p = prepared[i];
        const unsigned pair[2] = {shift_cand_cover(p.x, k), shift_cand_cover(p.y, k)};
        for (unsigned j = 0u; j < 2u; ++j) {
            const unsigned packed = pair[j];
            if (!packed) continue;
            const unsigned dist = packed & (group_size - 1u);
            unsigned len = (packed >> distance_bits) & 63u;
            if (len > needed) len = needed;
            if (len == needed) return ((at + 1u) << distance_bits) | dist;
            if ((packed >> 31) &&
                match_warp_equal_to_end(input, pos + len, pos + len - dist, start + raw, lane)) {
                return ((at + 1u) << distance_bits) | dist;
            }
        }
    }
    return 0u;
}

// A 12-bit bucket plus the low 16 bits uniquely identifies a 24-bit key.
// Keys sharing the tag differ by k * 2^16. Check that every possible
// nonzero difference moves the hash by at least one bucket, even on wrap.
constexpr unsigned triple_multiplier = 2654435761u;
constexpr unsigned triple_shift = 20u;
constexpr bool exact_triple_tags() {
    for (unsigned k = 1; k < 256; ++k) {
        const unsigned delta = (k << 16) * triple_multiplier;
        if (delta < (1u << triple_shift) || 0u - delta < (1u << triple_shift)) return false;
    }
    return true;
}
static_assert(exact_triple_tags() && max_tile <= (1u << 14));

// Warp-local matches (Balanced) plus a tile-local three-byte dictionary
// (High). The ranked cover supplies cross-tile matches.
template<bool Dense>
__global__ void prep_tiles_cover(const byte *input, unsigned size,
                                 const uint2 *prepared, const byte *offsets, unsigned *literal_prices,
                                 unsigned *tile_seg_mask, unsigned *tile_greedy,
                                 uint16_t *local_near) {
    const unsigned tile = blockIdx.x;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned t = threadIdx.x;
    const unsigned lane = t & 31u;
    const unsigned warp = t >> 5;
    const byte *const src = input + start;
    __shared__ unsigned hist[256];
    __shared__ unsigned mass;
    __shared__ unsigned table3[Dense ? 4096 : 2];
    __shared__ unsigned greedy_flag;
    __shared__ unsigned classes[Dense ? 32 : 1];
    hist[t] = 0u;
    if constexpr (Dense) if (t < 32u) classes[t] = 0u;
    if constexpr (Dense) {
        for (unsigned s = t; s < 4096u; s += 256u) table3[s] = 0u;
    }
    if (warp == 0u) {
        unsigned greedy = 0u;
        if (raw >= quick_limit) {
            for (unsigned at = 0u; at < 2u && raw - at >= quick_limit && !greedy; ++at)
                greedy = check_greedy_cover_warp<Dense>(input, start, raw, at, prepared, offsets, lane);
        }
        if (lane == 0u) {
            if constexpr (Dense) mass = 0u;
            tile_seg_mask[tile] = 0u;
            tile_greedy[tile] = greedy;
            greedy_flag = greedy;
        }
    }
    __syncthreads();
    if (raw < (Dense ? 3u : 4u) || greedy_flag) return;

    if constexpr (Dense) {
        const unsigned stop = min(cover_count_dense(size), (start + raw + 1u) / 2u);
        for (unsigned i = start / 2u + t; i < stop; i += 256u) {
            // Even tile boundaries contain both starts of each pair.
            // cover_count_dense excludes incomplete anchors at the input tail.
            const unsigned d = prepared[i].x & (group_size - 1u);
            if (d)
                atomicAdd(classes + (31u - unsigned(__clz(d))), 1u);
        }
    }

    for (unsigned epoch = 0u; epoch < raw; epoch += 256u) {
        const unsigned base = epoch + warp * 32u;
        const unsigned pos = base + lane;
        unsigned word0, word1;
        load_warp32_words(src, base, raw, lane, word0, word1);
        const bool valid4 = pos + 4u <= raw;
        const bool valid3 = Dense && (pos + 3u <= raw);
        // Invalid starts form a suffix, so they cannot be earlier peers.
        // Give invalid triples a distinct high bit to exclude them as writers.
        const unsigned lower = (1u << lane) - 1u;
        const unsigned earlier = __match_any_sync(0xffffffffu, word0) & lower;
        const unsigned w3 = word0 & 0xffffffu;
        unsigned peers3 = 0u, earlier3 = 0u, hash3 = 0u;
        if constexpr (Dense) {
            peers3 = __match_any_sync(0xffffffffu, valid3 ? w3 : 0x1000000u);
            earlier3 = peers3 & lower;
            hash3 = (w3 * triple_multiplier) >> triple_shift;
        }
        // Lane zero is a safe shuffle source when there is no match.
        const unsigned peer = 31u - unsigned(__clz(earlier | 1u));
        const unsigned prev1 = __shfl_sync(0xffffffffu, word1, int(peer));
        uint16_t packed = 0u;
        if (pos < raw) {
            unsigned best_extra = 0u, best_dist = 0u;
            bool found = false;
            const unsigned max_extra = valid4 ? min(Dense ? 2u : 3u, raw - pos - 4u) : 0u;
            if (valid4 && earlier) {
                const unsigned diff = word1 ^ prev1;
                best_extra = diff ? min(max_extra, unsigned(__ffs(diff) - 1) >> 3) : max_extra;
                best_dist = lane - peer;
                found = true;
            }
            if constexpr (Dense) {
                unsigned length = found ? 4u + best_extra : 0u;
                if (valid3 && length < 6u) {
                    const unsigned entry = table3[hash3];
                    if (earlier3) {
                        const unsigned peer3 = 31u - unsigned(__clz(earlier3));
                        if (!length) {
                            length = 3u;
                            best_dist = lane - peer3;
                        }
                    }
                    if ((entry >> 16) && uint16_t(entry) == uint16_t(w3)) {
                        const unsigned prev = (entry >> 16) - 1u;
                        const unsigned suffix = (word0 >> 24) | (word1 << 8);
                        const unsigned diff = suffix ^ load4_cover(src, prev + 3u, raw);
                        const unsigned extra = min(min(3u, raw - pos - 3u),
                                                   diff ? unsigned(__ffs(diff) - 1) >> 3 : 3u);
                        const unsigned dist = pos - prev;
                        if (3u + extra > length || (3u + extra == length && dist < best_dist)) {
                            length = 3u + extra;
                            best_dist = dist;
                        }
                    }
                }
                if (length) packed = uint16_t(((length - 3u) << 14) | best_dist);
            } else {
                if (found) packed = uint16_t((best_extra << 14) | best_dist);
            }
            local_near[start + pos] = packed;
        }
        // Discount bytes covered by a local three-byte match. This estimates
        // the literal stream without running a pilot parse or reading it back.
        unsigned weight = 1u;
        if constexpr (Dense) {
            const unsigned starts = __ballot_sync(0xffffffffu, packed != 0u);
            const unsigned covered = starts | (starts << 1) | (starts << 2);
            weight = covered & (1u << lane) ? 1u : 8u;
        }
        if (pos < raw) atomicAdd(&hist[word0 & 255u], weight);
        if constexpr (Dense) {
            __syncthreads();
            if (valid3) {
                const unsigned last3 = 31u - unsigned(__clz(peers3));
                if (lane == last3)
                    atomicMax(&table3[hash3], ((pos + 1u) << 16) | uint16_t(w3));
            }
            __syncthreads();
        }
    }
    if constexpr (!Dense) __syncthreads();
    const unsigned count = hist[t];
    if constexpr (Dense) {
#if __CUDA_ARCH__ >= 800
        const unsigned subtotal = __reduce_add_sync(0xffffffffu, count);
#else
        unsigned subtotal = count;
        for (int i = 16; i; i >>= 1)
            subtotal += __shfl_down_sync(0xffffffffu, subtotal, i);
#endif
        if (!lane) atomicAdd(&mass, subtotal);
        __syncthreads();
    }
    // If almost every position is covered, one observation weighs
    // about one unit. Avoid smoothing as if every byte were uncovered.
    const unsigned prior = Dense && mass >= 2u * raw ? 8u : 1u;
    const float literal_total = float((Dense ? mass : raw) + 256u * prior);
    unsigned overhead = 0u;
    if constexpr (Dense) {
        if (t < 32u) {
            unsigned n = classes[t];
#if __CUDA_ARCH__ >= 800
            n = __reduce_add_sync(0xffffffffu, n);
#else
            for (int i = 16; i; i >>= 1) n += __shfl_xor_sync(0xffffffffu, n, i);
#endif
            overhead = 4u + __float2uint_rn(__log2f(float(n + 32u) / float(classes[t] + 1u)));
        }
    }
    literal_prices[tile * 256u + t] = (overhead << 16) |
        __float2uint_rn(price_unit * __log2f(literal_total / float(count + prior)));
}

// Compare rank first, then prefer smaller distances. At equal distance
// the length increment (6) dominates the extension bonus (4), so this
// also selects the larger packed word for equal distances. Adding 31
// to the old rank keeps zero as the empty key.
__device__ __forceinline__ unsigned cand_rank_cover_ord(unsigned c) {
    static_assert((quick_limit + cover_max_back) * 6u + 4u + 31u < (1u << (32 - distance_bits)));
    const unsigned d = c & (group_size - 1u);
    const unsigned l = c >> 24;
    const unsigned bonus = (c >> 21) & 4u;
    return ((l * 6u + bonus + unsigned(__clz(d))) << distance_bits) | (group_size - 1u - d);
}

// Rank an anchor once, before it fans out to as many as seven starts.
// Using its end relative to the warp instead of the length adds the same
// 6 * lane to every score seen by a given start. A zero mask hides misses.
__device__ __forceinline__ unsigned cover_end_rank(unsigned packed, unsigned anchor) {
    static_assert((quick_limit + 37u) * 6u + 4u + 31u < (1u << (32 - distance_bits)));
    const unsigned dist = packed & (group_size - 1u);
    const unsigned length = ((packed >> distance_bits) & 15u) + 3u;
    const unsigned bonus = (packed >> 29) & 4u;
    const unsigned score = (length + anchor) * 6u + bonus + unsigned(__clz(dist));
    return (score << distance_bits) | (group_size - 1u - dist);
}

// Bit i means that the start at (pair base + 1 - i) is covered.
// Even anchors begin at bit one, odd anchors at bit zero.
__device__ __forceinline__ unsigned cover_start_mask(unsigned packed, unsigned odd) {
    const unsigned back = (packed >> 28) & 7u;
    return packed ? ((2u << back) - 1u) << (1u - odd) : 0u;
}

__device__ __forceinline__ unsigned unpack_cover_rank(unsigned rank) {
    const unsigned dist = (group_size - 1u) - (rank & (group_size - 1u));
    const unsigned score = (rank >> distance_bits) - unsigned(__clz(dist));
    // The only possible residues are zero and the four-point extension bonus.
    return ((score / 6u) << 24) | (score % 6u ? 0x800000u : 0u) | dist;
}

// Retain the economically best candidate for the single-slot warp DP.
__device__ __forceinline__ void consider_single_cover(unsigned packed, unsigned k,
                                                      unsigned &c0, unsigned &r0) {
    if (!packed || ((packed >> 28) & 7u) < k) return;
    const unsigned len = ((packed >> distance_bits) & 15u) + 3u + k;
    const unsigned dist = packed & (group_size - 1u);
    const unsigned cand = (len << 24) | ((packed >> 8) & 0x800000u) | dist;
    const unsigned rank = cand_rank_cover_ord(cand);
    if (rank > r0) {
        c0 = cand;
        r0 = rank;
    }
}

__device__ __forceinline__ unsigned match_ext_cover(const byte *src, unsigned at,
                                                    unsigned prev, unsigned end) {
    unsigned len = 0u;
    const unsigned count = end - at;
    if (count >= 8u) {
        const auto *base = reinterpret_cast<const unsigned *>(src);
        const unsigned *pa = base + (at >> 2);
        const unsigned *pb = base + (prev >> 2);
        const unsigned a_sh = (at & 3u) << 3;
        const unsigned b_sh = (prev & 3u) << 3;
        const unsigned a0 = pa[0];
        const unsigned b0 = pb[0];
        const unsigned a1 = pa[1];
        const unsigned b1 = pb[1];
        unsigned diff = (a_sh ? __funnelshift_r(a0, a1, a_sh) : a0) ^
                        (b_sh ? __funnelshift_r(b0, b1, b_sh) : b0);
        if (diff) return unsigned((__ffs(diff) - 1) >> 3);
        unsigned ca = a1, cb = b1;
        const unsigned *qa = pa + 1;
        const unsigned *qb = pb + 1;
        len = 4u;
        while (len + 12u <= count) {
            const unsigned na = qa[1];
            const unsigned nb = qb[1];
            const unsigned ma = qa[2];
            const unsigned mb = qb[2];
            const unsigned d0 = (a_sh ? __funnelshift_r(ca, na, a_sh) : ca) ^
                                (b_sh ? __funnelshift_r(cb, nb, b_sh) : cb);
            if (d0) return len + unsigned((__ffs(d0) - 1) >> 3);
            const unsigned d1 = (a_sh ? __funnelshift_r(na, ma, a_sh) : na) ^
                                (b_sh ? __funnelshift_r(nb, mb, b_sh) : nb);
            if (d1) return len + 4u + unsigned((__ffs(d1) - 1) >> 3);
            ca = ma;
            cb = mb;
            qa += 2;
            qb += 2;
            len += 8u;
        }
        if (len + 8u <= count) {
            const unsigned na = qa[1];
            const unsigned nb = qb[1];
            diff = (a_sh ? __funnelshift_r(ca, na, a_sh) : ca) ^
                   (b_sh ? __funnelshift_r(cb, nb, b_sh) : cb);
            if (diff) return len + unsigned((__ffs(diff) - 1) >> 3);
            len += 4u;
        }
    }
    while (len < count && src[at + len] == src[prev + len]) ++len;
    return len;
}

__device__ __forceinline__ unsigned match_warp_ext_cover(const byte *src, unsigned at,
                                                         unsigned prev, unsigned end,
                                                         unsigned lane) {
    const unsigned count = end - at;
    const byte *pa = src + at + lane;
    const byte *pb = src + prev + lane;
    unsigned len = 0u;
    while (len + 32u <= count) {
        const bool eq = pa[0] == pb[0];
        const unsigned mask = __ballot_sync(0xffffffffu, eq);
        if (mask != 0xffffffffu)
            return len + unsigned(__ffs(~mask) - 1u);
        pa += 32;
        pb += 32;
        len += 32u;
    }
    if (len < count) {
        const unsigned rem = count - len;
        const bool eq = lane < rem && pa[0] == pb[0];
        const unsigned mask = __ballot_sync(0xffffffffu, eq);
        const unsigned valid = (1u << rem) - 1u;
        if ((mask & valid) == valid) return count;
        return len + unsigned(__ffs((~mask) & valid) - 1u);
    }
    return len;
}

__device__ __forceinline__ void extend_slot_capped_cover(const byte *input, unsigned start,
                                                         unsigned seg_stop, unsigned at,
                                                         unsigned lane, bool active, bool capped,
                                                         unsigned carry,
                                                         unsigned &l, unsigned d) {
    const bool need_ext = active && capped && (seg_stop - at > l);
    if (!__any_sync(0xffffffffu, need_ext)) return;
    // Only lane zero's previous window result is needed by lane 31.
    const unsigned next = __shfl_sync(0xffffffffu, carry, 0);
    bool from_carry = false;
    if (need_ext && lane == 31u) {
        const unsigned len = next >> distance_bits;
        if ((next & (group_size - 1u)) == d && len >= l - 1u) {
            l = len + 1u;
            from_carry = true;
        }
    }
    const bool still_need = need_ext && !from_carry;
    const unsigned next_d = __shfl_down_sync(0xffffffffu, d, 1);
    const unsigned next_l = __shfl_down_sync(0xffffffffu, l, 1);
    const bool can_inherit = still_need && (lane < 31u) && (next_d == d) && (next_l >= l - 1u);
    const bool need_match = still_need && !can_inherit;
    const unsigned need_mask = __ballot_sync(0xffffffffu, need_match);
    if (need_mask) {
        const unsigned cont_lane = start + at + l;
        const unsigned prev_lane = cont_lane - d;
        if (__popc(need_mask) <= 4) {
            const unsigned end = start + seg_stop;
            unsigned rem_mask = need_mask;
            while (rem_mask) {
                const int ldr = int(__ffs(rem_mask) - 1u);
                rem_mask &= rem_mask - 1u;
                const unsigned cont = __shfl_sync(0xffffffffu, cont_lane, ldr);
                const unsigned prev = __shfl_sync(0xffffffffu, prev_lane, ldr);
                const unsigned ext = match_warp_ext_cover(input, cont, prev, end, lane);
                if (int(lane) == ldr) l += ext;
            }
        } else if (need_match) {
            l += match_ext_cover(input, cont_lane, prev_lane, start + seg_stop);
        }
    }
    const unsigned inherit_mask = __ballot_sync(0xffffffffu, can_inherit);
    if (inherit_mask) {
        const unsigned leader_mask = ~inherit_mask;
        int src_lane = int(lane);
        if (can_inherit) {
            const unsigned above = leader_mask & (~0u << (lane + 1u));
            src_lane = __ffs(above) - 1;
        }
        const unsigned leader_l = __shfl_sync(0xffffffffu, l, src_lane);
        if (can_inherit) l = leader_l + unsigned(src_lane - int(lane));
    }
}

__device__ __forceinline__ unsigned length_cost_v18(
    unsigned ml, const uint16_t *ml_cost, unsigned &ml_slot) {
    unsigned ml_tail, ml_bits;
    v16::encode_ll_ml(ml - 3u, ml_slot, ml_tail, ml_bits);
    return ml_cost[ml_slot] + 16u * ml_bits;
}

__device__ __forceinline__ unsigned encoded_distance_cost_v18(
    unsigned ml_ctx, unsigned ds_slot, unsigned ds_tail, unsigned ds_bits,
    unsigned rep, unsigned seg_rep_hits, const v16_reparse::Pass2Prices *prices,
    const uint16_t (*rep_prices)[3], const uint16_t *align_prices) {
    const unsigned explicit_cost = unsigned(__ldg(&prices->dist[ml_ctx][ds_slot])) +
        (ds_slot >= v16::v18_align_slot_min
            ? unsigned(align_prices[ds_tail & 15u]) + 16u * (ds_bits - 4u)
            : 16u * ds_bits);
    if (rep == 0u) {
        const unsigned r0 = unsigned(rep_prices[ml_ctx][0u]);
        const unsigned estimate = seg_rep_hits >= 2u ? r0
            : seg_rep_hits == 1u ? r0 + 16u : (r0 + explicit_cost) >> 1;
        return min(explicit_cost, estimate);
    }
    if (rep < 3u && seg_rep_hits >= 1u)
        return min(explicit_cost, unsigned(rep_prices[ml_ctx][rep]) +
                                  (seg_rep_hits >= 2u ? 0u : 16u));
    return explicit_cost;
}

__device__ __forceinline__ unsigned distance_cost_v18(
    unsigned ml_ctx, unsigned dist, unsigned seg_rep0, unsigned seg_rep1, unsigned seg_rep2,
    unsigned seg_rep_hits, const v16_reparse::Pass2Prices *prices,
    const uint16_t (*rep_prices)[3], const uint16_t *align_prices) {
    unsigned ds_slot, ds_tail, ds_bits;
    v16::encode_dist(dist + 2u, ds_slot, ds_tail, ds_bits);
    const unsigned rep = dist == seg_rep0 && seg_rep0 ? 0u
        : dist == seg_rep1 && seg_rep1 ? 1u
        : dist == seg_rep2 && seg_rep2 ? 2u : 3u;
    return encoded_distance_cost_v18(ml_ctx, ds_slot, ds_tail, ds_bits, rep,
                                     seg_rep_hits, prices, rep_prices, align_prices);
}

template<bool Dense, bool Reprice = false>
__global__ void
#if __CUDA_ARCH__ >= 800
__launch_bounds__(128, 10)
#else
__launch_bounds__(128, 8)
#endif
price_segments_cover(const byte *input, unsigned size, const uint2 *prepared, const byte *offsets,
                     const uint16_t *local_near, unsigned *wf_base,
                     unsigned *choices, unsigned total_tiles, unsigned pilot_stride = 1u,
                     const v16_reparse::Pass2Prices *prices = nullptr) {
    constexpr unsigned segments = 32u;
    constexpr unsigned step = max_tile / segments;
    static_assert(!Reprice || Dense);
    static_assert(step <= 1u << (32 - distance_bits));
    static_assert(price_unit * 16u <= 0xffffu);
    const auto wf = WavefrontScratch::from(wf_base, total_tiles);
    const unsigned tile = Dense && !Reprice
        ? v16_reparse::pilot_tile_for_index(blockIdx.x >> 3, total_tiles, pilot_stride)
        : blockIdx.x >> 3;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    if (raw < 4u || wf.tile_greedy[tile]) return;
    // Pass 2 stages literal, ML, align (32 B), and repeat (24 B) prices in SMEM while
    // keeping 10 CTAs/SM occupancy on Ada; full distance slots stay in the read-only cache.
    using TokenPrice = std::conditional_t<Reprice, uint16_t, unsigned>;
    constexpr unsigned token_prices = Reprice ? v16::alpha_ml : (Dense ? 32u : 1u);
    const auto *const group_prices = Reprice ? prices + tile / v16_reparse::group_tiles : nullptr;
    __shared__ uint16_t literal[256];
    __shared__ TokenPrice token_price[token_prices];
    __shared__ uint16_t s_align[Reprice ? v16::alpha_align : 1];
    __shared__ uint16_t s_rep[Reprice ? 4 : 1][3];
    __shared__ unsigned smem_price[4][step];
    __shared__ unsigned smem_masks[4][16];
    for (unsigned i = threadIdx.x; i < 256u; i += 128u) {
        if constexpr (Reprice) {
            literal[i] = __ldg(&group_prices->lit[i]);
            if (i < token_prices) token_price[i] = __ldg(&group_prices->ml_cost[i]);
            if (i < v16::alpha_align) s_align[i] = __ldg(&group_prices->align[i]);
            if (i < 12u) s_rep[i / 3u][i % 3u] = __ldg(&group_prices->dist[i / 3u][i % 3u]);
        } else {
            const unsigned price = wf.literal_prices[tile * 256u + i];
            literal[i] = uint16_t(price);
            if constexpr (Dense) {
                if (i < 32u) {
                    const unsigned learned = price >> 16;
                    token_price[i] = price_unit * ((learned ? learned : 5u) + i);
                }
            }
        }
    }
    __syncthreads();

    const unsigned warp_id = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned seg = ((blockIdx.x & 7u) << 2) | warp_id;
    const unsigned seg_begin = min(raw, seg * step);
    const unsigned seg_stop = min(raw, seg_begin + step);
    if (seg_begin >= seg_stop) return;

    const byte *const src = input + start;
    unsigned *const decision = choices + start;
    unsigned *const seg_price = smem_price[warp_id];
    // Only windows with a predecessor consume carry, so length <= step - 32.
    unsigned carry = 0u;
    const unsigned seg_len = seg_stop - seg_begin;
    const unsigned num_windows = (seg_len + 31u) >> 5;
    bool seg_has_decision = false;
    unsigned seg_rep0 = 0u, seg_rep1 = 0u, seg_rep2 = 0u;
    unsigned seg_rep_hits = 0u;

    for (int w = int(num_windows) - 1; w >= 0; --w) {
        const unsigned w_base = seg_begin + unsigned(w) * 32u;
        const unsigned w_cnt = min(32u, seg_stop - w_base);
        const bool active = lane < w_cnt;
        const unsigned at = w_base + lane;
        const unsigned pos = start + at;
        const unsigned g_base = start + w_base;

        // 32 starts plus six bytes of backward reach span.
        // High samples pairs; Balanced keeps its triples.
        uint2 anch = make_uint2(0u, 0u);
        unsigned offset = 0u;
        int rel = 0;
        if constexpr (Dense) {
            const unsigned idx = g_base / 2u + lane;
            const bool have = lane < 19u && idx < cover_count_dense(size);
            anch = have ? prepared[idx] : make_uint2(0u, 0u);
            rel = int(lane >> 1);
        } else {
            const unsigned idx = g_base / 3u + lane;
            const bool have = lane < 14u && idx < cover_count(size);
            anch = have ? prepared[idx] : make_uint2(0u, 0u);
            offset = have ? offsets[idx] : 0u;
            rel = int(pos / 3u - g_base / 3u);
        }
        constexpr unsigned min_ml = Dense ? 3u : 4u;
        const bool can_match = active && (at + min_ml <= seg_stop);
        const bool can_match4 = active && (at + 4u <= seg_stop);
        const unsigned raw_byte = active ? unsigned(src[at]) : 0u;
        const unsigned near16 = can_match ? unsigned(local_near[pos]) : 0u;
        const unsigned right_price =
            (w_base + w_cnt == seg_stop) ? 0u : (seg_price[w_base + w_cnt - seg_begin] & 0xfffffu);

        // Compute S suffix sum before consuming local_near/prepared to hide global load latency.
        const unsigned lit_c = active ? unsigned(literal[raw_byte]) : 0u;
        unsigned S = lit_c;
        #pragma unroll
        for (unsigned delta = 1u; delta < 32u; delta <<= 1u) {
            const unsigned other = __shfl_down_sync(0xffffffffu, S, delta);
            if (lane + delta < 32u) S += other;
        }
        unsigned avg_lit_q4 = 0u;
        if constexpr (Reprice) {
            const unsigned window_lit = __shfl_sync(0xffffffffu, S, 0);
            avg_lit_q4 = w_cnt == 32u ? (window_lit + 16u) >> 5 : (window_lit + w_cnt / 2u) / w_cnt;
        }

        unsigned c0 = 0u;
        unsigned best_rank = 0u;
        if (near16) {
            const unsigned nd = near16 & 0x3fffu;
            const unsigned nl = min_ml + (near16 >> 14);
            const unsigned cap_len = Dense ? 6u : 7u;
            if (at + nl <= seg_stop) {
                c0 = (nl << 24) | ((nl == cap_len) ? 0x800000u : 0u) | nd;
                best_rank = cand_rank_cover_ord(c0);
            }
        }

        const unsigned anch_flags = cover_warp_or(
            (anch.x ? 1u : 0u) | (anch.y ? 2u : 0u));
        if (anch_flags) {
            const bool any_y = (anch_flags & 2u) != 0u;
            if constexpr (Dense) {
                // The 19 source lanes cover starts 0..31 plus six bytes
                // of lookahead. Share both reach masks in one shuffle.
                const unsigned odd = (anch.x >> 27) & 1u;
                const unsigned anchor = 2u * lane + odd;
                const unsigned rank_x = cover_end_rank(anch.x, anchor);
                const unsigned rank_y = any_y ? cover_end_rank(anch.y, anchor) : 0u;
                const unsigned masks = cover_start_mask(anch.x, odd) |
                                       (cover_start_mask(anch.y, odd) << 8);
                const unsigned first_bit = 2u >> (lane & 1u);
                unsigned winner = 0u;
                #pragma unroll
                for (unsigned j = 0u; j <= 3u; ++j) {
                    const int src_lane = rel + int(j);
                    const unsigned valid = __shfl_sync(0xffffffffu, masks, src_lane);
                    const unsigned bit = first_bit << (2u * j);
                    const unsigned x = __shfl_sync(0xffffffffu, rank_x, src_lane);
                    if (valid & bit) winner = max(winner, x);
                    if (any_y) {
                        const unsigned y = __shfl_sync(0xffffffffu, rank_y, src_lane);
                        if (valid & (bit << 8)) winner = max(winner, y);
                    }
                }
                const unsigned bias = (6u * lane) << distance_bits;
                if (can_match4 && winner > best_rank + bias)
                    c0 = unpack_cover_rank(winner - bias);
            } else {
                const unsigned a0x = __shfl_sync(0xffffffffu, anch.x, rel);
                const unsigned a1x = __shfl_sync(0xffffffffu, anch.x, rel + 1);
                const unsigned a2x = __shfl_sync(0xffffffffu, anch.x, rel + 2);
                unsigned a0y = 0u, a1y = 0u, a2y = 0u;
                if (any_y) {
                    a0y = __shfl_sync(0xffffffffu, anch.y, rel);
                    a1y = __shfl_sync(0xffffffffu, anch.y, rel + 1);
                    a2y = __shfl_sync(0xffffffffu, anch.y, rel + 2);
                }

                // Backward reach rejects offsets before this lane by unsigned wrap.
                const unsigned k0 = __shfl_sync(0xffffffffu, offset, rel) - (pos % 3u);
                const unsigned k1 = __shfl_sync(0xffffffffu, offset, rel + 1) + 3u - (pos % 3u);
                const unsigned k2 = __shfl_sync(0xffffffffu, offset, rel + 2) + 6u - (pos % 3u);
                if (can_match) {
                    consider_single_cover(a0x, k0, c0, best_rank);
                    if (any_y) consider_single_cover(a0y, k0, c0, best_rank);
                    consider_single_cover(a1x, k1, c0, best_rank);
                    if (any_y) consider_single_cover(a1y, k1, c0, best_rank);
                    consider_single_cover(a2x, k2, c0, best_rank);
                    if (any_y) consider_single_cover(a2y, k2, c0, best_rank);
                }
            }
        }

        // Coalesced warp-parallel rep0/rep1/rep2 probing (High only).
        // Counting d_i == d_{i+1} during backward DP is symmetric with forward rep0 hits.
        // Probe seg_rep0 when unconfirmed, expanding to rep0/rep1/rep2 once reuse is confirmed
        // in the segment; extend edge-reaching runs via extend_slot_capped_cover with carry.
        unsigned l_rep = 0u, d_rep = 0u, rep_tok_bits = 32u;
        bool rep_hits_edge = false;
        if constexpr (Dense) {
            const unsigned reps[3] = {seg_rep0, seg_rep1, seg_rep2};
            const unsigned rnum = (seg_rep_hits >= 1u) ? 3u : 1u;
            int best_rep_score = -10000;
            #pragma unroll
            for (unsigned ri = 0u; ri < 3u; ++ri) {
                if (ri >= rnum) continue;
                const unsigned r = reps[ri];
                if (!r || g_base + w_cnt <= r) continue;
                const bool ok_r = active && pos >= r;
                const unsigned pbyte = ok_r ? unsigned(input[pos - r]) : (raw_byte ^ 1u);
                const unsigned eq_mask = __ballot_sync(0xffffffffu, ok_r && pbyte == raw_byte);
                if (!eq_mask) continue;
                // ok_r already clears every inactive lane in the ballot.
                const unsigned inv_above = (~eq_mask) >> lane;
                const unsigned rlen = inv_above ? unsigned(__ffs(inv_above) - 1) : 32u - lane;
                const bool hits_edge = active && rlen > 0u && (lane + rlen == w_cnt) && (w_base + w_cnt < seg_stop);
                unsigned rep_score_cost = 0u, rep_dc = 0u;
                if constexpr (Reprice) {
                    const bool elig = can_match && (rlen >= 3u || hits_edge);
                    if (!__any_sync(0xffffffffu, elig)) continue;
                    // Each of the first four lanes prices one ML context for
                    // this uniform distance; every candidate reuses that cost.
                    unsigned rc = 0u;
                    if (lane < 4u) {
                        unsigned ds_slot, ds_tail, ds_bits;
                        v16::encode_dist(r + 2u, ds_slot, ds_tail, ds_bits);
                        rc = encoded_distance_cost_v18(lane, ds_slot, ds_tail, ds_bits, ri,
                                                       seg_rep_hits, group_prices, s_rep, s_align);
                    }
                    unsigned ml_slot = 0u, len_cost = 0u;
                    if (elig) {
                        const unsigned len = min(seg_stop - at, rlen + (hits_edge ? 4u : 0u));
                        len_cost = length_cost_v18(len, token_price, ml_slot);
                    }
                    rep_dc = __shfl_sync(0xffffffffu, rc, min(ml_slot, 3u));
                    rep_score_cost = max(1u, len_cost + rep_dc);
                }
                if (can_match && (rlen >= 3u || hits_edge)) {
                    unsigned rbits = 0u;
                    int score;
                    if constexpr (Reprice) {
                        // Use the same edge lookahead as the first pass to
                        // choose which repeat to extend, then price its full length.
                        const unsigned len = min(seg_stop - at, rlen + (hits_edge ? 4u : 0u));
                        score = int(len * avg_lit_q4) - int(rep_score_cost);
                    } else {
                        const unsigned log_r = 31u - unsigned(__clz(r));
                        const unsigned base_bits = (r <= 16u) ? 8u : (7u + log_r);
                        if (seg_rep_hits >= 2u) {
                            rbits = min(base_bits, (ri == 0u) ? 6u : (ri == 1u ? 8u : 10u));
                        } else if (seg_rep_hits == 1u) {
                            rbits = min(base_bits, (ri == 0u) ? 7u : (ri == 1u ? 9u : 11u));
                        } else {
                            rbits = min(base_bits, max(12u, base_bits - 5u));
                        }
                        score = int(rlen + (hits_edge ? 4u : 0u)) * 8 - int(rbits);
                    }
                    if (score > best_rep_score) {
                        best_rep_score = score;
                        l_rep = rlen;
                        d_rep = r;
                        rep_tok_bits = rbits;
                        rep_hits_edge = hits_edge;
                    }
                }
            }
        }

        const unsigned any_mask = __ballot_sync(0xffffffffu, c0 != 0u || l_rep >= min_ml || rep_hits_edge);
        if (!any_mask) {
            if (active) seg_price[at - seg_begin] = S + right_price;
            if (!lane) {
                wf.choice_masks[(start + w_base) / 32u] = 0u;
                smem_masks[warp_id][w] = 0u;
            }
            carry = 0u;
            __syncwarp();
            continue;
        }

        // Price the winning candidate plus the repeat-offset candidate in High.
        unsigned d0 = c0 & (group_size - 1u);
        const unsigned raw_l = c0 >> 24;
        unsigned l0 = active ? min(raw_l, seg_stop - at) : 0u;
        const bool capped = (c0 & 0x800000u) != 0u;
        extend_slot_capped_cover(input, start, seg_stop, at, lane, active, capped,
                                 carry, l0, d0);
        unsigned tok = 0u, dist_cost = 0u;
        if constexpr (Dense) {
            // The helper already votes on whether any lane needs extension.
            extend_slot_capped_cover(input, start, seg_stop, at, lane, active, rep_hits_edge,
                                     carry, l_rep, d_rep);
            if (l_rep >= min_ml && d_rep != d0) {
                if (l0 < min_ml) {
                    l0 = l_rep; d0 = d_rep;
                } else if constexpr (Reprice) {
                    unsigned rep_slot, ml_slot;
                    const unsigned len_rep = length_cost_v18(l_rep, token_price, rep_slot);
                    const unsigned len0 = length_cost_v18(l0, token_price, ml_slot);
                    const unsigned dist_rep = distance_cost_v18(min(rep_slot, 3u), d_rep, seg_rep0,
                        seg_rep1, seg_rep2, seg_rep_hits, group_prices, s_rep, s_align);
                    dist_cost = distance_cost_v18(min(ml_slot, 3u), d0, seg_rep0,
                        seg_rep1, seg_rep2, seg_rep_hits, group_prices, s_rep, s_align);
                    const unsigned tok_rep = max(1u, len_rep + dist_rep);
                    tok = max(1u, len0 + dist_cost);
                    if (int(l_rep * avg_lit_q4) - int(tok_rep) >= int(l0 * avg_lit_q4) - int(tok)) {
                        l0 = l_rep;
                        d0 = d_rep;
                        tok = tok_rep;
                        dist_cost = dist_rep;
                    }
                } else {
                    const unsigned log2_c0 = 31u - unsigned(__clz(d0));
                    const int s_rep = int(l_rep) * 8 - int(rep_tok_bits);
                    const int s_c0 = int(l0) * 8 - int(d0 <= 16u ? 8u : (7u + log2_c0));
                    if (s_rep >= s_c0) {
                        l0 = l_rep; d0 = d_rep;
                    }
                }
            }
        }
        carry = (l0 << distance_bits) | d0;

        // Exact Reduced-Cost Sparse Min-Plus Warp DP in Q8 = (P + Q_BIAS - S) << 3 space.
        constexpr unsigned Q_BIAS = v16_reparse::q_bias;
        const unsigned right_q8 = (right_price + Q_BIAS) << 3;
        unsigned best_key = 0xffffffffu;
        int w0 = 0;
        unsigned ql_tok = 0u;

        if (l0 >= min_ml) {
            unsigned tok_ql = 0u;
            if constexpr (Reprice) {
                if (!tok) {
                    unsigned ml_slot;
                    const unsigned len_cost = length_cost_v18(l0, token_price, ml_slot);
                    dist_cost = distance_cost_v18(min(ml_slot, 3u), d0, seg_rep0,
                        seg_rep1, seg_rep2, seg_rep_hits, group_prices, s_rep, s_align);
                    tok = max(1u, len_cost + dist_cost);
                }
                // Both lengths map to context 3, including the repeat blend.
                static_assert(quick_limit - 3u >= 3u);
                if (l0 > quick_limit) {
                    unsigned ml_slot;
                    tok_ql = max(1u, length_cost_v18(quick_limit, token_price, ml_slot) + dist_cost);
                }
            } else {
                const unsigned log_d = 31u - unsigned(__clz(d0));
                unsigned dist_tok;
                if constexpr (Dense) {
                    dist_tok = token_price[log_d];
                } else {
                    dist_tok = (d0 <= 16u)
                        ? (7u * price_unit + 6u * log_d)
                        : (price_unit * (7u + log_d) + 8u);
                }
                if constexpr (Dense) {
                    if (d0 == seg_rep0 && seg_rep0 != 0u) {
                        const unsigned base_b = (d0 <= 16u) ? 8u : (7u + log_d);
                        const unsigned r0b = (seg_rep_hits >= 2u) ? 6u
                                           : (seg_rep_hits == 1u) ? 7u
                                                                  : max(12u, base_b - 5u);
                        dist_tok = min(dist_tok, r0b * price_unit);
                    } else if (seg_rep_hits >= 1u && d0 == seg_rep1 && seg_rep1 != 0u) {
                        const unsigned r1b = (seg_rep_hits >= 2u) ? 8u : 9u;
                        dist_tok = min(dist_tok, r1b * price_unit);
                    } else if (seg_rep_hits >= 1u && d0 == seg_rep2 && seg_rep2 != 0u) {
                        const unsigned r2b = (seg_rep_hits >= 2u) ? 10u : 11u;
                        dist_tok = min(dist_tok, r2b * price_unit);
                    }
                }
                tok = dist_tok + (Dense ? 13u : 12u) * (31u - unsigned(__clz(l0 - (min_ml - 1u))));
                tok_ql = dist_tok + 36u;
            }
            if (lane + l0 >= w_cnt) {
                const unsigned next_p =
                    (at + l0 == seg_stop) ? 0u : (seg_price[(at - seg_begin) + l0] & 0xfffffu);
                const unsigned key = ((tok + next_p + Q_BIAS - S) << 3) | 1u;
                best_key = min(best_key, key);
            } else {
                w0 = int(tok);
            }
            if (l0 > quick_limit) {
                if (lane + quick_limit >= w_cnt) {
                    const unsigned next_p = (at + quick_limit == seg_stop)
                                                ? 0u
                                                : (seg_price[(at - seg_begin) + quick_limit] & 0xfffffu);
                    const unsigned key = ((tok_ql + next_p + Q_BIAS - S) << 3) | 2u;
                    best_key = min(best_key, key);
                } else {
                    ql_tok = tok_ql;
                }
            }
        }

        const bool any_w0 = __any_sync(0xffffffffu, w0 > 0);
        const bool any_ql = __any_sync(0xffffffffu, ql_tok != 0u);

        unsigned min_tgt = 32u;
        int ql_w_tb = 0;
        if (any_w0 || any_ql) {
            if (any_w0) {
                const int tgt = (w0 > 0) ? int(lane + l0) : int(lane);
                const unsigned S_tgt = __shfl_sync(0xffffffffu, S, tgt);
                if (w0 > 0) {
                    const int rw = w0 - int(S - S_tgt);
                    if (rw < 0) {
                        w0 = rw * 8 + 1;
                        min_tgt = min(min_tgt, lane + l0);
                    } else {
                        w0 = 0;
                    }
                }
            }
            if (any_ql) {
                const unsigned S_ql = __shfl_down_sync(0xffffffffu, S, quick_limit);
                if (ql_tok != 0u) {
                    const int rw = int(ql_tok) - int(S - S_ql);
                    if (rw < 0) {
                        ql_w_tb = rw * 8 + 2;
                        min_tgt = min(min_tgt, lane + quick_limit);
                    }
                }
            }
        }

        unsigned Q8 = min(right_q8, best_key & ~7u);
        Q8 = min(Q8, __shfl_down_sync(0xffffffffu, Q8, 1));
        Q8 = min(Q8, __shfl_down_sync(0xffffffffu, Q8, 2));
        Q8 = min(Q8, __shfl_down_sync(0xffffffffu, Q8, 4));
        Q8 = min(Q8, __shfl_down_sync(0xffffffffu, Q8, 8));
        Q8 = min(Q8, __shfl_down_sync(0xffffffffu, Q8, 16));

        const bool live_w0 = __any_sync(0xffffffffu, w0 < 0);
        const bool live_ql = __any_sync(0xffffffffu, ql_w_tb < 0);

        if (live_w0 || live_ql) {
            unsigned hi = w_cnt - 1u;
            for (;;) {
                if (live_w0) {
                    const unsigned q8_tgt = __shfl_sync(0xffffffffu, Q8, (w0 < 0) ? int(lane + l0) : int(lane));
                    if (w0 < 0) best_key = min(best_key, unsigned(int(q8_tgt) + w0));
                }
                if (live_ql && hi >= quick_limit) {
                    const unsigned q8_tgt = __shfl_down_sync(0xffffffffu, Q8, quick_limit);
                    if (ql_w_tb < 0) best_key = min(best_key, unsigned(int(q8_tgt) + ql_w_tb));
                }

                unsigned Q8_new = min(Q8, best_key & ~7u);
                Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 1));
                Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 2));
                // A three-byte edge can move a change at lane 7 to
                // lane 4, which still needs the stride-four shuffle.
                if (hi >= 4u + min_ml) {
                    Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 4));
                    if (hi >= 8u + min_ml) {
                        Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 8));
                        if (hi >= 16u + min_ml) {
                            Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 16));
                        }
                    }
                }
                const unsigned changed = __ballot_sync(0xffffffffu, Q8_new != Q8);
                Q8 = Q8_new;
                if (!changed) break;
                hi = 31u - unsigned(__clz(changed));
                if (hi < min_ml || !__any_sync(0xffffffffu, min_tgt <= hi)) break;
            }
        }

        const unsigned Q8_down1 = __shfl_down_sync(0xffffffffu, Q8, 1);
        const unsigned Q8_next = (lane + 1u < w_cnt) ? Q8_down1 : right_q8;
        unsigned blen = 0u, bdist = 0u, dec = 0u;
        if (best_key < Q8_next) {
            const unsigned sel = best_key & 7u;
            blen = (sel & 1u) ? l0 : quick_limit;
            bdist = d0;
            dec = ((blen - 1u) << distance_bits) | bdist;
        }
        const unsigned my_price = (Q8 >> 3) + S - Q_BIAS;

        if (active) {
            seg_price[at - seg_begin] = (blen << 20) | my_price;
            if (blen) decision[at] = dec;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, active && blen != 0u);
        if constexpr (Dense) {
            if (mask) {
                // Jump straight between winning matches via __ffs(rem) (up to 3 hops, no byte loop).
                unsigned w0 = 0u, w1 = 0u, w2 = 0u;
                unsigned rem = mask;
                #pragma unroll
                for (unsigned hop = 0u; hop < 3u; ++hop) {
                    if (!rem) break;
                    const unsigned pos_i = unsigned(__ffs(rem) - 1);
                    const unsigned cl = __shfl_sync(0xffffffffu, blen, int(pos_i));
                    const unsigned cd = __shfl_sync(0xffffffffu, bdist, int(pos_i));
                    if (cd) {
                        if (!w0) w0 = cd;
                        else if (cd != w0 && !w1) w1 = cd;
                        else if (cd != w0 && cd != w1 && !w2) w2 = cd;
                    }
                    const unsigned nxt = pos_i + cl;
                    rem = (nxt < 32u) ? (rem & (~0u << nxt)) : 0u;
                }
                auto push_rep = [&](unsigned d) {
                    if (!d) return;
                    if (d == seg_rep0) {
                        if (seg_rep_hits < 4u) ++seg_rep_hits;
                        return;
                    }
                    if (d == seg_rep1) {
                        if (seg_rep_hits < 4u) ++seg_rep_hits;
                        seg_rep1 = seg_rep0;
                        seg_rep0 = d;
                    } else if (d == seg_rep2) {
                        if (seg_rep_hits < 4u) ++seg_rep_hits;
                        seg_rep2 = seg_rep1;
                        seg_rep1 = seg_rep0;
                        seg_rep0 = d;
                    } else {
                        seg_rep2 = seg_rep1;
                        seg_rep1 = seg_rep0;
                        seg_rep0 = d;
                    }
                };
                if (w2) push_rep(w2);
                if (w1) push_rep(w1);
                if (w0) push_rep(w0);
            }
        }
        if (!lane) {
            wf.choice_masks[(start + w_base) / 32u] = mask;
            smem_masks[warp_id][w] = mask;
        }
        seg_has_decision |= mask != 0u;
        __syncwarp();
    }
    finalize_segment_trace(input, start, raw, tile, seg, seg_begin, seg_stop, lane,
                           seg_has_decision, decision, seg_price, smem_masks[warp_id], wf,
                           Dense ? 3u : 4u);
}
