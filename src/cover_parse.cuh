// Included by wavefront_parse.cuh when FG_DC7_REFINE is enabled.
// Combines short warp-local matches with the ranked sparse cover.

// Shift LUTs indexed by (pos % 7) * 4 for {0, 1, 3} mod 7:
//   r = 0: (0, 1, 3)   r = 1: (0, 2, 6)   r = 2: (1, 5, 6)   r = 3: (0, 4, 5)
//   r = 4: (3, 4, 6)   r = 5: (2, 3, 5)   r = 6: (1, 2, 4)
constexpr unsigned cover_k0_lut = 0x01230100u;
constexpr unsigned cover_k1_lut = 0x02344521u;
constexpr unsigned cover_k2_lut = 0x04565663u;
constexpr unsigned cover_window_span = 38u; // 32 + max_back(6) -> at most 17 anchors
constexpr unsigned cover_seg_extra = 3u;    // at = seg_stop - 4 needs anchor <= seg_stop + 2

// Exact floor(u / cover_mod) for small window offsets u <= 45.
__device__ __forceinline__ unsigned cover_small_div(unsigned u) {
    return (u * 37u) >> 8; // exact for u <= 55
}

__device__ __forceinline__ void cover_step_down32(unsigned &q, unsigned &mod) {
    // 32 = 4 * 7 + 4
    if (mod >= 4u) {
        mod -= 4u;
        q -= 4u;
    } else {
        mod += 3u;
        q -= 5u;
    }
}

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
    word0 = bit_shift ? __funnelshift_r(rw0, rw1, bit_shift) : rw0;
    word1 = bit_shift ? __funnelshift_r(rw1, rw2, bit_shift) : rw1;
}

__device__ unsigned check_greedy_cover(const byte *input, unsigned start, unsigned raw,
                                       unsigned at, const uint2 *prepared) {
    const unsigned pos = start + at;
    const unsigned q = cover_div_mod(pos);
    const unsigned r = pos - q * cover_mod;
    const unsigned idx0 = q * 3u + cover_rem_cnt(r);
    const unsigned shift4 = r * 4u;
    const unsigned ks[3] = {
        (cover_k0_lut >> shift4) & 7u,
        (cover_k1_lut >> shift4) & 7u,
        (cover_k2_lut >> shift4) & 7u,
    };
    const unsigned needed = raw - at;
    for (unsigned m = 0u; m < 3u; ++m) {
        const unsigned k = ks[m];
        if (at + k + 4u > raw) break;
        const uint2 p = prepared[idx0 + m];
        const unsigned pair[2] = {shift_cand_cover(p.x, k), shift_cand_cover(p.y, k)};
        for (unsigned j = 0u; j < 2u; ++j) {
            const unsigned packed = pair[j];
            if (!packed) continue;
            const unsigned dist = packed & (group_size - 1u);
            unsigned len = (packed >> distance_bits) & 63u;
            if (len > needed) len = needed;
            if ((packed >> 31) && len < needed) {
                len += match(input, pos + len, pos + len - dist, start + raw);
            }
            if (len == needed) return ((at + 1u) << distance_bits) | dist;
        }
    }
    return 0u;
}

// Exact short matches within each warp stripe. The ranked cover still
// supplies longer matches and every eligible cross-tile predecessor.
__global__ void prep_tiles_cover(const byte *input, unsigned size, unsigned *records,
                                 const uint2 *prepared, unsigned *literal_prices,
                                 unsigned *tile_seg_mask, unsigned *tile_greedy,
                                 SplitInfo *split_info, uint16_t *local_near) {
    const unsigned tile = blockIdx.x;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned t = threadIdx.x;
    const unsigned lane = t & 31u;
    const unsigned warp = t >> 5;
    const byte *const src = input + start;
    __shared__ unsigned hist[8][256];
    __shared__ unsigned greedy_flag;
    for (unsigned c = lane; c < 256u; c += 32u) hist[warp][c] = 0u;
    if (t == 0u) {
        records[tile] = raw + record;
        split_info[tile] = {};
        tile_seg_mask[tile] = 0u;
        unsigned greedy = 0u;
        if (raw >= quick_limit) {
            for (unsigned at = 0u; at < 2u && raw - at >= quick_limit && !greedy; ++at)
                greedy = check_greedy_cover(input, start, raw, at, prepared);
        }
        tile_greedy[tile] = greedy;
        greedy_flag = greedy;
    }
    __syncthreads();
    if (raw < 4u || greedy_flag) return;

    for (unsigned base = warp * 32u; base < raw; base += 256u) {
        const unsigned pos = base + lane;
        unsigned word0, word1;
        load_warp32_words(src, base, raw, lane, word0, word1);
        const bool valid4 = pos + 4u <= raw;
        const unsigned valid_mask = __ballot_sync(0xffffffffu, valid4);
        unsigned earlier = 0u;
        if (valid4)
            earlier = __match_any_sync(valid_mask, word0) & ((1u << lane) - 1u);
        const unsigned peer = earlier ? 31u - unsigned(__clz(earlier)) : lane;
        const unsigned prev1 = __shfl_sync(0xffffffffu, word1, int(peer));
        if (pos < raw) {
            uint16_t packed = 0u;
            if (earlier) {
                const unsigned max_extra = min(3u, raw - pos - 4u);
                const unsigned diff = word1 ^ prev1;
                const unsigned extra = diff ? min(max_extra, unsigned(__ffs(diff) - 1) >> 3) : max_extra;
                packed = uint16_t((extra << 14) | (lane - peer));
            }
            local_near[start + pos] = packed;
            atomicAdd(&hist[warp][word0 & 255u], 1u);
        }
    }
    __syncthreads();
    unsigned count = 0u;
    for (unsigned w = 0u; w < 8u; ++w) count += hist[w][t];
    const float literal_total = float(raw + 256u);
    literal_prices[tile * 256u + t] =
        __float2uint_rn(price_unit * __log2f(literal_total / float(count + 1u)));
}

// Ordered post-shift candidate packing for fast same-distance merge via max():
//   bits  0..22 : distance   (23 bits)
//   bit  23     : needs_ext  ( 1 bit)
//   bits 24..29 : actual_len ( 6 bits, 4 .. 38)
//   bits 30..31 : 0
__device__ __forceinline__ int cand_rank_cover_ord(unsigned c) {
    const unsigned d = c & (group_size - 1u);
    const unsigned l = c >> 24;
    const unsigned bonus = (c >> 21) & 4u;
    return int(l * 6u + bonus) - int(31u - unsigned(__clz(d)));
}

// Retain one candidate using the existing length and distance price proxy.
__device__ __forceinline__ void consider_single_cover(unsigned packed, unsigned k,
                                                      unsigned &best, int &best_rank) {
    if (!packed || ((packed >> 28) & 7u) < k) return;
    const unsigned len = ((packed >> distance_bits) & 31u) + 3u + k;
    const unsigned dist = packed & (group_size - 1u);
    const unsigned candidate = (len << 24) | ((packed >> 8) & 0x800000u) | dist;
    const int rank = cand_rank_cover_ord(candidate);
    if (rank > best_rank || (rank == best_rank && dist < (best & (group_size - 1u)))) {
        best = candidate;
        best_rank = rank;
    }
}

__device__ __forceinline__ unsigned match_ext_cover(const byte *src, unsigned at,
                                                    unsigned prev, unsigned end) {
    unsigned len = 0u;
    const unsigned count = end - at;
    if (count >= 8u) {
        const auto *words = reinterpret_cast<const unsigned *>(src);
        unsigned a_idx = at >> 2;
        unsigned b_idx = prev >> 2;
        const unsigned a_sh = (at & 3u) << 3;
        const unsigned b_sh = (prev & 3u) << 3;
        unsigned a0 = words[a_idx];
        unsigned b0 = words[b_idx];
        unsigned a1 = words[++a_idx];
        unsigned b1 = words[++b_idx];
        unsigned aw = a_sh ? __funnelshift_r(a0, a1, a_sh) : a0;
        unsigned bw = b_sh ? __funnelshift_r(b0, b1, b_sh) : b0;
        unsigned diff = aw ^ bw;
        if (diff) return unsigned((__ffs(diff) - 1) >> 3);
        a0 = a1;
        b0 = b1;
        len = 4u;
        while (len + 12u <= count) {
            a1 = words[++a_idx];
            b1 = words[++b_idx];
            const unsigned a2 = words[++a_idx];
            const unsigned b2 = words[++b_idx];
            const unsigned d0 = (a_sh ? __funnelshift_r(a0, a1, a_sh) : a0) ^
                                (b_sh ? __funnelshift_r(b0, b1, b_sh) : b0);
            if (d0) return len + unsigned((__ffs(d0) - 1) >> 3);
            const unsigned d1 = (a_sh ? __funnelshift_r(a1, a2, a_sh) : a1) ^
                                (b_sh ? __funnelshift_r(b1, b2, b_sh) : b1);
            if (d1) return len + 4u + unsigned((__ffs(d1) - 1) >> 3);
            a0 = a2;
            b0 = b2;
            len += 8u;
        }
        if (len + 8u <= count) {
            a1 = words[++a_idx];
            b1 = words[++b_idx];
            diff = (a_sh ? __funnelshift_r(a0, a1, a_sh) : a0) ^
                   (b_sh ? __funnelshift_r(b0, b1, b_sh) : b0);
            if (diff) return len + unsigned((__ffs(diff) - 1) >> 3);
            len += 4u;
        }
    }
    while (len < count && src[at + len] == src[prev + len]) ++len;
    return len;
}

__device__ __forceinline__ void extend_slot_capped_cover(const byte *input, unsigned start,
                                                         unsigned seg_stop, unsigned at,
                                                         unsigned lane, bool active, bool capped,
                                                         const unsigned *carry_len,
                                                         const unsigned *carry_dist,
                                                         unsigned &l, unsigned d) {
    const bool need_ext = active && capped && (seg_stop - at > l);
    if (!__any_sync(0xffffffffu, need_ext)) return;
    bool from_carry = false;
    if (need_ext && lane == 31u) {
        #pragma unroll
        for (unsigned c = 0u; c < 3u; ++c) {
            if (carry_dist[c] == d && carry_len[c] >= l - 1u) {
                l = carry_len[c] + 1u;
                from_carry = true;
                break;
            }
        }
    }
    const bool still_need = need_ext && !from_carry;
    const unsigned next_d = __shfl_down_sync(0xffffffffu, d, 1);
    const unsigned next_l = __shfl_down_sync(0xffffffffu, l, 1);
    const bool can_inherit = still_need && (lane < 31u) && (next_d == d) && (next_l >= l - 1u);
    if (still_need && !can_inherit) {
        const unsigned pos = start + at;
        const unsigned cont = pos + l;
        l += match_ext_cover(input, cont, cont - d, min(start + seg_stop, pos + 256u));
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

__global__ void __launch_bounds__(128, 10)
price_segments_cover(const byte *input, unsigned size, const uint2 *prepared,
                     const uint16_t *local_near, unsigned *wf_base,
                     unsigned *choices) {
    constexpr unsigned segments = 32u;
    constexpr unsigned step = max_tile / segments;
    static_assert(step <= 1u << (32 - distance_bits));
    static_assert(price_unit * 16u <= 0xffffu);
    const unsigned count = gridDim.x >> 3;
    const auto wf = WavefrontScratch::from(wf_base, count);
    const unsigned tile = blockIdx.x >> 3;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    if (raw < 4u || wf.tile_greedy[tile]) return;
    // Literal prices are in [0, 224], so uint16_t is exact and keeps full
    // smem_price[4][step] (required by finalize_segment_trace for w == 0) +
    // smem_masks[4][16] + smem_carry within 9,056 B (10 blocks/SM on SM 8.9).
    __shared__ uint16_t literal[256];
    __shared__ unsigned smem_price[4][step];
    __shared__ unsigned smem_masks[4][16];
    __shared__ unsigned smem_carry_len[4][3];
    __shared__ unsigned smem_carry_dist[4][3];
    for (unsigned i = threadIdx.x; i < 256u; i += 128u)
        literal[i] = uint16_t(wf.literal_prices[tile * 256u + i]);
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
    unsigned *const carry_len = smem_carry_len[warp_id];
    unsigned *const carry_dist = smem_carry_dist[warp_id];
    const unsigned seg_len = seg_stop - seg_begin;
    const unsigned num_windows = (seg_len + 31u) >> 5;
    const unsigned valid_pos_end = start + raw - 3u;
    const unsigned seg_anchor_end = min(valid_pos_end, start + seg_stop + cover_seg_extra);

    const unsigned first_g_base = start + seg_begin + (num_windows - 1u) * 32u;
    unsigned g_q = cover_div_mod(first_g_base);
    unsigned g_mod = first_g_base - g_q * cover_mod;

    if (lane < 3u) {
        carry_len[lane] = 0u;
        carry_dist[lane] = 0u;
    }
    __syncwarp();
    bool seg_has_decision = false;

    for (int w = int(num_windows) - 1; w >= 0; --w) {
        const unsigned w_base = seg_begin + unsigned(w) * 32u;
        const unsigned w_cnt = min(32u, seg_stop - w_base);
        const bool active = lane < w_cnt;
        const unsigned at = w_base + lane;
        const unsigned pos = start + at;
        const unsigned g_base = start + w_base;

        // Compute cover anchor gather span first so all 3 global loads issue together.
        const unsigned cur_mod = g_mod;
        const unsigned cur_rem = cover_rem_cnt(cur_mod);
        const unsigned idx_first = g_q * 3u + cur_rem;
        const unsigned pos_end_excl = min(seg_anchor_end, g_base + cover_window_span);
        const unsigned span = (pos_end_excl > g_base) ? (pos_end_excl - g_base) : 0u;
        const unsigned u_end = cur_mod + span;
        const unsigned end_q = cover_small_div(u_end);
        const unsigned end_r = u_end - end_q * cover_mod;
        const unsigned anchor_cnt = end_q * 3u + cover_rem_cnt(end_r) - cur_rem;

        const bool can_match = active && (at + 4u <= seg_stop);
        const unsigned raw_byte = active ? unsigned(src[at]) : 0u;
        const unsigned near16 = can_match ? unsigned(local_near[pos]) : 0u;
        const uint2 anch = (lane < anchor_cnt) ? prepared[idx_first + lane] : make_uint2(0u, 0u);

        // Execute address math & shared read in the shadow of the global loads.
        if (w > 0) cover_step_down32(g_q, g_mod);
        const unsigned right_price =
            (w_base + w_cnt == seg_stop) ? 0u : (seg_price[w_base + w_cnt - seg_begin] & 0xfffffu);
        const unsigned u = cur_mod + lane;
        const unsigned u_q = cover_small_div(u);
        const unsigned r = u - u_q * cover_mod;
        const int rel = int(u_q * 3u + cover_rem_cnt(r) - cur_rem);
        const unsigned shift4 = r * 4u;

        // Compute S suffix sum before consuming local_near/prepared to hide global load latency.
        const unsigned lit_c = active ? unsigned(literal[raw_byte]) : 0u;
        unsigned S = lit_c;
        #pragma unroll
        for (unsigned delta = 1u; delta < 32u; delta <<= 1u) {
            const unsigned other = __shfl_down_sync(0xffffffffu, S, delta);
            if (lane + delta < 32u) S += other;
        }

        unsigned c0 = 0u;
        int best_rank = -1000;
        if (near16) {
            const unsigned nd = near16 & 0x3fffu;
            const unsigned nl = 4u + (near16 >> 14);
            c0 = (nl << 24) | ((nl == 7u) ? 0x800000u : 0u) | nd;
            best_rank = cand_rank_cover_ord(c0);
        }

        const unsigned anch_flags = cover_warp_or(
            (anch.x ? 1u : 0u) | (anch.y ? 2u : 0u));
        if (anch_flags) {
            const bool any_y = (anch_flags & 2u) != 0u;
            const unsigned a0x = __shfl_sync(0xffffffffu, anch.x, rel);
            const unsigned a1x = __shfl_sync(0xffffffffu, anch.x, rel + 1);
            const unsigned a2x = __shfl_sync(0xffffffffu, anch.x, rel + 2);
            unsigned a0y = 0u, a1y = 0u, a2y = 0u;
            if (any_y) {
                a0y = __shfl_sync(0xffffffffu, anch.y, rel);
                a1y = __shfl_sync(0xffffffffu, anch.y, rel + 1);
                a2y = __shfl_sync(0xffffffffu, anch.y, rel + 2);
            }

            if (can_match) {
                const unsigned k0 = (cover_k0_lut >> shift4) & 7u;
                const unsigned k1 = (cover_k1_lut >> shift4) & 7u;
                const unsigned k2 = (cover_k2_lut >> shift4) & 7u;
                consider_single_cover(a0x, k0, c0, best_rank);
                if (any_y) consider_single_cover(a0y, k0, c0, best_rank);
                consider_single_cover(a1x, k1, c0, best_rank);
                if (any_y) consider_single_cover(a1y, k1, c0, best_rank);
                consider_single_cover(a2x, k2, c0, best_rank);
                if (any_y) consider_single_cover(a2y, k2, c0, best_rank);
            }
        }

        const unsigned any_mask = __ballot_sync(0xffffffffu, c0 != 0u);
        if (!any_mask) {
            if (active) seg_price[at - seg_begin] = S + right_price;
            if (!lane) {
                wf.choice_masks[(start + w_base) / 32u] = 0u;
                smem_masks[warp_id][w] = 0u;
            }
            if (lane < 3u) {
                carry_len[lane] = 0u;
                carry_dist[lane] = 0u;
            }
            __syncwarp();
            continue;
        }

        // Measure pricing with one verified candidate per byte.
        const unsigned packed[3] = {c0, 0u, 0u};
        unsigned l_k[3], d_k[3];
        #pragma unroll
        for (unsigned k = 0u; k < 3u; ++k) {
            const unsigned p = packed[k];
            d_k[k] = p & (group_size - 1u);
            const unsigned raw_l = p >> 24;
            l_k[k] = active ? min(raw_l, seg_stop - at) : 0u;
            const bool capped = (p & 0x800000u) != 0u;
            extend_slot_capped_cover(input, start, seg_stop, at, lane, active, capped,
                                     carry_len, carry_dist, l_k[k], d_k[k]);
        }
        if (lane == 0u) {
            #pragma unroll
            for (unsigned k = 0u; k < 3u; ++k) {
                carry_len[k] = l_k[k];
                carry_dist[k] = d_k[k];
            }
        }

        // Exact Reduced-Cost Sparse Min-Plus Warp DP in Q8 = (P + Q_BIAS - S) << 3 space.
        // The winning slot and full/quick_limit kind are recovered once after convergence
        // from best_key & 7u, turning every relaxation step into a single min().
        constexpr unsigned Q_BIAS = 16384u;
        const unsigned right_q8 = (right_price + Q_BIAS) << 3;
        unsigned best_key = 0xffffffffu;
        int w_k[3] = {0, 0, 0};
        unsigned ql_tok_key = 0xffffffffu;
        bool has_intra_ql = false;

        #pragma unroll
        for (unsigned k = 0u; k < 3u; ++k) {
            if (l_k[k] < 4u) continue;
            const unsigned dist_cost = 5u + 31u - unsigned(__clz(d_k[k]));
            const unsigned tok = price_unit * (dist_cost + 31u - unsigned(__clz(l_k[k] - 3u)));
            if (lane + l_k[k] >= w_cnt) {
                const unsigned next_p =
                    (at + l_k[k] == seg_stop) ? 0u : (seg_price[(at - seg_begin) + l_k[k]] & 0xfffffu);
                const unsigned key = ((tok + next_p + Q_BIAS - S) << 3) | (2u * k + 1u);
                best_key = min(best_key, key);
            } else {
                w_k[k] = int(tok);
            }
            if (l_k[k] > quick_limit) {
                const unsigned tok_ql = price_unit * (dist_cost + 3u);
                if (lane + quick_limit >= w_cnt) {
                    const unsigned next_p = (at + quick_limit == seg_stop)
                                                ? 0u
                                                : (seg_price[(at - seg_begin) + quick_limit] & 0xfffffu);
                    const unsigned key = ((tok_ql + next_p + Q_BIAS - S) << 3) | (2u * k + 2u);
                    best_key = min(best_key, key);
                } else {
                    ql_tok_key = min(ql_tok_key, (tok_ql << 3) | (2u * k + 2u));
                    has_intra_ql = true;
                }
            }
        }

        const unsigned intra_slots = cover_warp_or(
            (w_k[0] > 0 ? 1u : 0u) | (w_k[1] > 0 ? 2u : 0u) |
            (w_k[2] > 0 ? 4u : 0u) | (has_intra_ql ? 8u : 0u));

        unsigned min_tgt = 32u;
        int ql_w_tb = 0;
        if (intra_slots) {
            #pragma unroll
            for (unsigned k = 0u; k < 3u; ++k) {
                if (intra_slots & (1u << k)) {
                    const bool cand_intra = w_k[k] > 0;
                    const int tgt = cand_intra ? int(lane + l_k[k]) : int(lane);
                    const unsigned S_tgt = __shfl_sync(0xffffffffu, S, tgt);
                    if (cand_intra) {
                        const int rw = w_k[k] - int(S - S_tgt);
                        if (rw < 0) {
                            w_k[k] = (rw << 3) | int(2u * k + 1u);
                            min_tgt = min(min_tgt, lane + l_k[k]);
                        } else {
                            w_k[k] = 0;
                        }
                    }
                }
            }
            if (intra_slots & 8u) {
                const unsigned S_ql = __shfl_down_sync(0xffffffffu, S, quick_limit);
                if (has_intra_ql) {
                    const int rw = int(ql_tok_key >> 3) - int(S - S_ql);
                    if (rw < 0) {
                        ql_w_tb = (rw << 3) | int(ql_tok_key & 7u);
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

        const unsigned live_slots = intra_slots ? cover_warp_or(
            (w_k[0] < 0 ? 1u : 0u) | (w_k[1] < 0 ? 2u : 0u) |
            (w_k[2] < 0 ? 4u : 0u) | (ql_w_tb < 0 ? 8u : 0u)) : 0u;

        if (live_slots) {
            unsigned hi = w_cnt - 1u;
            for (;;) {
                if (live_slots & 1u) {
                    const unsigned q8_tgt = __shfl_sync(0xffffffffu, Q8, (w_k[0] < 0) ? int(lane + l_k[0]) : int(lane));
                    if (w_k[0] < 0) best_key = min(best_key, unsigned(int(q8_tgt) + w_k[0]));
                }
                if (live_slots & 2u) {
                    const unsigned q8_tgt = __shfl_sync(0xffffffffu, Q8, (w_k[1] < 0) ? int(lane + l_k[1]) : int(lane));
                    if (w_k[1] < 0) best_key = min(best_key, unsigned(int(q8_tgt) + w_k[1]));
                }
                if (live_slots & 4u) {
                    const unsigned q8_tgt = __shfl_sync(0xffffffffu, Q8, (w_k[2] < 0) ? int(lane + l_k[2]) : int(lane));
                    if (w_k[2] < 0) best_key = min(best_key, unsigned(int(q8_tgt) + w_k[2]));
                }
                if ((live_slots & 8u) && hi >= quick_limit) {
                    const unsigned q8_tgt = __shfl_down_sync(0xffffffffu, Q8, quick_limit);
                    if (ql_w_tb < 0) best_key = min(best_key, unsigned(int(q8_tgt) + ql_w_tb));
                }

                unsigned Q8_new = min(Q8, best_key & ~7u);
                Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 1));
                Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 2));
                if (hi >= 8u) {
                    Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 4));
                    if (hi >= 12u) {
                        Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 8));
                        if (hi >= 20u) {
                            Q8_new = min(Q8_new, __shfl_down_sync(0xffffffffu, Q8_new, 16));
                        }
                    }
                }
                const unsigned changed = __ballot_sync(0xffffffffu, Q8_new != Q8);
                Q8 = Q8_new;
                if (!changed) break;
                hi = 31u - unsigned(__clz(changed));
                if (hi < 4u || !__any_sync(0xffffffffu, min_tgt <= hi)) break;
            }
        }

        const unsigned Q8_down1 = __shfl_down_sync(0xffffffffu, Q8, 1);
        const unsigned Q8_next = (lane + 1u < w_cnt) ? Q8_down1 : right_q8;
        unsigned blen = 0u, dec = 0u;
        if (best_key < Q8_next) {
            const unsigned sel = best_key & 7u;
            const unsigned slot = (sel - 1u) >> 1;
            blen = (sel & 1u) ? ((slot == 0u) ? l_k[0] : (slot == 1u) ? l_k[1] : l_k[2])
                              : quick_limit;
            const unsigned bdist = (slot == 0u) ? d_k[0] : (slot == 1u) ? d_k[1] : d_k[2];
            dec = ((blen - 1u) << distance_bits) | bdist;
        }
        const unsigned my_price = (Q8 >> 3) + S - Q_BIAS;

        if (active) {
            seg_price[at - seg_begin] = (blen << 20) | my_price;
            if (blen) decision[at] = dec;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, active && blen != 0u);
        if (!lane) {
            wf.choice_masks[(start + w_base) / 32u] = mask;
            smem_masks[warp_id][w] = mask;
        }
        seg_has_decision |= mask != 0u;
        __syncwarp();
    }
    finalize_segment_trace(input, start, raw, tile, seg, seg_begin, seg_stop, lane,
                           seg_has_decision, decision, seg_price, smem_masks[warp_id], wf);
}
