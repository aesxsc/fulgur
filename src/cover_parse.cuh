// Included by wavefront_parse.cuh when FG_CONTENT_ANCHORS is enabled.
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
    word0 = bit_shift ? __funnelshift_r(rw0, rw1, bit_shift) : rw0;
    word1 = bit_shift ? __funnelshift_r(rw1, rw2, bit_shift) : rw1;
}

__device__ unsigned check_greedy_cover(const byte *input, unsigned start, unsigned raw,
                                       unsigned at, const uint2 *prepared, const byte *offsets) {
    const unsigned pos = start + at;
    const unsigned needed = raw - at;
    for (unsigned i = pos / 3u; i < cover_count(start + raw) && 3u * i <= pos + 6u; ++i) {
        const unsigned k = 3u * i + offsets[i] - pos;
        if (k > 6u || k + 4u > needed) continue;
        const uint2 p = prepared[i];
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

// Exact short matches within each warp stripe (Balanced) or full 16 KiB 2-way
// hash table (High). The ranked cover supplies longer cross-tile matches.
template<bool Dense>
__global__ void prep_tiles_cover(const byte *input, unsigned size, unsigned *records,
                                 const uint2 *prepared, const byte *offsets, unsigned *literal_prices,
                                 unsigned *tile_seg_mask, unsigned *tile_greedy,
                                 SplitInfo *split_info, uint16_t *local_near) {
    const unsigned tile = blockIdx.x;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned t = threadIdx.x;
    const unsigned lane = t & 31u;
    const unsigned warp = t >> 5;
    const byte *const src = input + start;
    __shared__ unsigned hist[256];
    __shared__ unsigned table0[Dense ? 4096 : 1];
    __shared__ unsigned table1[Dense ? 4096 : 1];
    __shared__ unsigned greedy_flag;
    hist[t] = 0u;
    if constexpr (Dense) {
        for (unsigned s = t; s < 4096u; s += 256u) {
            table0[s] = 0u;
            table1[s] = 0u;
        }
    }
    if (t == 0u) {
        records[tile] = raw + record;
        split_info[tile] = {};
        tile_seg_mask[tile] = 0u;
        unsigned greedy = 0u;
        if (raw >= quick_limit) {
            for (unsigned at = 0u; at < 2u && raw - at >= quick_limit && !greedy; ++at)
                greedy = check_greedy_cover(input, start, raw, at, prepared, offsets);
        }
        tile_greedy[tile] = greedy;
        greedy_flag = greedy;
    }
    __syncthreads();
    if (raw < 4u || greedy_flag) return;

    for (unsigned epoch = 0u; epoch < raw; epoch += 256u) {
        const unsigned base = epoch + warp * 32u;
        const unsigned pos = base + lane;
        unsigned word0, word1;
        load_warp32_words(src, base, raw, lane, word0, word1);
        const bool valid4 = pos + 4u <= raw;
        const unsigned valid_mask = __ballot_sync(0xffffffffu, valid4);
        unsigned peers = 0u, earlier = 0u, hash = 0u;
        if (valid4) {
            peers = __match_any_sync(valid_mask, word0);
            earlier = peers & ((1u << lane) - 1u);
            if constexpr (Dense) hash = (word0 * 2654435761u) >> 20;
        }
        const unsigned peer = earlier ? 31u - unsigned(__clz(earlier)) : lane;
        const unsigned prev1 = __shfl_sync(0xffffffffu, word1, int(peer));
        unsigned prev_t0 = 0u;
        if (pos < raw) {
            uint16_t packed = 0u;
            unsigned best_extra = 0u, best_dist = 0u;
            bool found = false;
            const unsigned max_extra = valid4 ? min(3u, raw - pos - 4u) : 0u;
            if (earlier) {
                const unsigned diff = word1 ^ prev1;
                best_extra = diff ? min(max_extra, unsigned(__ffs(diff) - 1) >> 3) : max_extra;
                best_dist = lane - peer;
                found = true;
            }
            if constexpr (Dense) {
                if (valid4) {
                    prev_t0 = table0[hash];
                    const unsigned cands[2] = {prev_t0, table1[hash]};
                    #pragma unroll
                    for (unsigned way = 0u; way < 2u; ++way) {
                        if (found && best_extra == 3u) break;
                        const unsigned prev_p1 = cands[way];
                        if (!prev_p1) continue;
                        const unsigned prev = prev_p1 - 1u;
                        const unsigned pword = unsigned(src[prev]) | (unsigned(src[prev + 1u]) << 8) |
                                               (unsigned(src[prev + 2u]) << 16) | (unsigned(src[prev + 3u]) << 24);
                        if (pword == word0) {
                            unsigned extra = 0u;
                            while (extra < max_extra && src[pos + 4u + extra] == src[prev + 4u + extra]) ++extra;
                            const unsigned dist = pos - prev;
                            if (!found || extra > best_extra || (extra == best_extra && dist < best_dist)) {
                                best_extra = extra;
                                best_dist = dist;
                                found = true;
                            }
                        }
                    }
                }
            }
            if (found) packed = uint16_t((best_extra << 14) | best_dist);
            local_near[start + pos] = packed;
            atomicAdd(&hist[word0 & 255u], 1u);
        }
        if constexpr (Dense) {
            __syncthreads();
            if (valid4 && lane == 31u - unsigned(__clz(peers))) {
                atomicMax(&table0[hash], pos + 1u);
            }
            __syncthreads();
            if (valid4) {
                const unsigned cur_max = table0[hash];
                if (pos + 1u < cur_max) {
                    atomicMax(&table1[hash], pos + 1u);
                } else if (pos + 1u == cur_max && prev_t0 && prev_t0 < cur_max) {
                    atomicMax(&table1[hash], prev_t0);
                }
            }
            __syncthreads();
        }
    }
    if constexpr (!Dense) __syncthreads();
    const unsigned count = hist[t];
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

// Retain up to three economically distinct candidates for the 3-slot warp DP:
//   c0 = highest bit-savings rank, c1 = runner-up / closer distance, c2 = third distinct endpoint.
__device__ __forceinline__ void consider_triple_cover(unsigned packed, unsigned k,
                                                      unsigned &c0, int &r0,
                                                      unsigned &c1, int &r1,
                                                      unsigned &c2, int &r2) {
    if (!packed || ((packed >> 28) & 7u) < k) return;
    const unsigned len = ((packed >> distance_bits) & 31u) + 3u + k;
    const unsigned dist = packed & (group_size - 1u);
    const unsigned cand = (len << 24) | ((packed >> 8) & 0x800000u) | dist;
    const int rank = cand_rank_cover_ord(cand);
    const unsigned d0 = c0 & (group_size - 1u);
    const unsigned d1 = c1 & (group_size - 1u);
    const unsigned d2 = c2 & (group_size - 1u);
    if (c0 && d0 == dist) {
        if (cand > c0) { c0 = cand; r0 = rank; }
        return;
    }
    if (c1 && d1 == dist) {
        if (cand > c1) {
            c1 = cand; r1 = rank;
            if (r1 > r0 || (r1 == r0 && d1 < d0)) {
                const unsigned tc = c0; c0 = c1; c1 = tc;
                const int tr = r0; r0 = r1; r1 = tr;
            }
        }
        return;
    }
    if (c2 && d2 == dist) {
        if (cand > c2) {
            c2 = cand; r2 = rank;
            if (r2 > r1 || (r2 == r1 && d2 < d1)) {
                const unsigned tc = c1; c1 = c2; c2 = tc;
                const int tr = r1; r1 = r2; r2 = tr;
                if (r1 > r0 || (r1 == r0 && (c1 & (group_size - 1u)) < d0)) {
                    const unsigned tc0 = c0; c0 = c1; c1 = tc0;
                    const int tr0 = r0; r0 = r1; r1 = tr0;
                }
            }
        }
        return;
    }
    if (!c0 || rank > r0 || (rank == r0 && dist < d0)) {
        if (c1) { c2 = c1; r2 = r1; }
        if (c0) { c1 = c0; r1 = r0; }
        c0 = cand; r0 = rank;
    } else if (!c1 || rank > r1 || (rank == r1 && dist < d1)) {
        if (c1) { c2 = c1; r2 = r1; }
        c1 = cand; r1 = rank;
    } else if (!c2 || rank > r2 || (rank == r2 && dist < d2)) {
        const unsigned l0 = c0 >> 24, l1 = c1 >> 24;
        if (len != l0 || len != l1 || dist < d0 || dist < d1 || (cand & 0x800000u)) {
            c2 = cand; r2 = rank;
        }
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
        l += match_ext_cover(input, cont, cont - d, min(start + seg_stop, pos + 512u));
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

template<bool Dense>
__global__ void __launch_bounds__(128, 10)
price_segments_cover(const byte *input, unsigned size, const uint2 *prepared, const byte *offsets,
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

        // 32 starts plus six bytes of backward reach span at most
        // 14 triples. Each start consults its own triple and the next two.
        const unsigned idx = g_base / 3u + lane;
        const bool have = lane < 14u && idx < cover_count(size);
        const uint2 anch = have ? prepared[idx] : make_uint2(0u, 0u);
        const unsigned offset = have ? offsets[idx] : 0u;
        const bool can_match = active && (at + 4u <= seg_stop);
        const unsigned raw_byte = active ? unsigned(src[at]) : 0u;
        const unsigned near16 = can_match ? unsigned(local_near[pos]) : 0u;
        const unsigned right_price =
            (w_base + w_cnt == seg_stop) ? 0u : (seg_price[w_base + w_cnt - seg_begin] & 0xfffffu);
        const int rel = int(pos / 3u - g_base / 3u);

        // Compute S suffix sum before consuming local_near/prepared to hide global load latency.
        const unsigned lit_c = active ? unsigned(literal[raw_byte]) : 0u;
        unsigned S = lit_c;
        #pragma unroll
        for (unsigned delta = 1u; delta < 32u; delta <<= 1u) {
            const unsigned other = __shfl_down_sync(0xffffffffu, S, delta);
            if (lane + delta < 32u) S += other;
        }

        unsigned c0 = 0u, c1 = 0u, c2 = 0u;
        int best_rank = -1000, alt_rank = -1000, third_rank = -1000;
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

            // Backward reach rejects offsets before this lane by unsigned wrap.
            const unsigned k0 = __shfl_sync(0xffffffffu, offset, rel) - (pos % 3u);
            const unsigned k1 = __shfl_sync(0xffffffffu, offset, rel + 1) + 3u - (pos % 3u);
            const unsigned k2 = __shfl_sync(0xffffffffu, offset, rel + 2) + 6u - (pos % 3u);
            if (can_match) {
                consider_triple_cover(a0x, k0, c0, best_rank, c1, alt_rank, c2, third_rank);
                if (any_y) consider_triple_cover(a0y, k0, c0, best_rank, c1, alt_rank, c2, third_rank);
                consider_triple_cover(a1x, k1, c0, best_rank, c1, alt_rank, c2, third_rank);
                if (any_y) consider_triple_cover(a1y, k1, c0, best_rank, c1, alt_rank, c2, third_rank);
                consider_triple_cover(a2x, k2, c0, best_rank, c1, alt_rank, c2, third_rank);
                if (any_y) consider_triple_cover(a2y, k2, c0, best_rank, c1, alt_rank, c2, third_rank);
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

        // Price up to three economically distinct candidates in High, or one in Balanced.
        constexpr unsigned num_cands = Dense ? 3u : 1u;
        const unsigned packed[3] = {c0, Dense ? c1 : 0u, Dense ? c2 : 0u};
        unsigned l_k[3] = {0u, 0u, 0u}, d_k[3] = {0u, 0u, 0u};
        #pragma unroll
        for (unsigned k = 0u; k < num_cands; ++k) {
            const unsigned p = packed[k];
            d_k[k] = p & (group_size - 1u);
            const unsigned raw_l = p >> 24;
            l_k[k] = active ? min(raw_l, seg_stop - at) : 0u;
            const bool capped = (p & 0x800000u) != 0u;
            extend_slot_capped_cover(input, start, seg_stop, at, lane, active, capped,
                                     carry_len, carry_dist, l_k[k], d_k[k]);
        }
        __syncwarp();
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
        for (unsigned k = 0u; k < num_cands; ++k) {
            if (l_k[k] < 4u) continue;
            const unsigned log_d = 31u - unsigned(__clz(d_k[k]));
            const unsigned dist_tok = (d_k[k] <= 16u)
                ? (7u * price_unit + 6u * log_d)
                : (price_unit * (7u + log_d) + 8u);
            const unsigned tok = dist_tok + 12u * (31u - unsigned(__clz(l_k[k] - 3u)));
            if (lane + l_k[k] >= w_cnt) {
                const unsigned next_p =
                    (at + l_k[k] == seg_stop) ? 0u : (seg_price[(at - seg_begin) + l_k[k]] & 0xfffffu);
                const unsigned key = ((tok + next_p + Q_BIAS - S) << 3) | (2u * k + 1u);
                best_key = min(best_key, key);
            } else {
                w_k[k] = int(tok);
            }
            if (l_k[k] > quick_limit) {
                const unsigned tok_ql = dist_tok + 36u;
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
                            w_k[k] = rw * 8 + int(2u * k + 1u);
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
                        ql_w_tb = rw * 8 + int(ql_tok_key & 7u);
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
