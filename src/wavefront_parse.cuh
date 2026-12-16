// Included by gpu.cu after the shared matcher and v7 format helpers.
__device__ __forceinline__ unsigned side_bits_for(unsigned value) {
    return value < 16u ? 0u : 30u - unsigned(__clz(value));
}

__device__ __forceinline__ unsigned slot_and_tail(unsigned value, unsigned &tail_val,
                                                  unsigned &tail_bits) {
    if (value < 16u) {
        tail_val = 0u;
        tail_bits = 0u;
        return value;
    }
    const unsigned msb = 31u - unsigned(__clz(value));
    const unsigned tail = msb - 1u;
    tail_val = value & ((1u << tail) - 1u);
    tail_bits = tail;
    return 16u + 2u * (msb - 4u) + ((value >> tail) & 1u);
}

__device__ __forceinline__ unsigned warp_exclusive_sum(unsigned value, unsigned &total) {
    const unsigned lane = threadIdx.x & 31u;
    unsigned inc = value;
#pragma unroll
    for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, inc, delta);
        if (lane >= delta) inc += other;
    }
    total = __shfl_sync(0xffffffffu, inc, 31);
    const unsigned prev = __shfl_up_sync(0xffffffffu, inc, 1);
    return lane == 0u ? 0u : prev;
}

__device__ __forceinline__ recent_distances compose_recent(recent_distances a, recent_distances b) {
    if (b.third) a.use(b.third);
    if (b.second) a.use(b.second);
    if (b.first) a.use(b.first);
    return a;
}

struct WavefrontScratch {
    static constexpr unsigned trace_words_offset = 898u;
    static constexpr unsigned seg_trace_cap = 172u; // >= 512 / 3 = 170 (safe for ML=3)
    static constexpr unsigned words_per_tile = trace_words_offset + 32u * seg_trace_cap * 2u;
    unsigned *literal_prices;
    unsigned *tile_seg_mask;
    unsigned *tile_greedy;
    unsigned *choice_masks;
    unsigned *seg_exit_last;
    unsigned *seg_r1;
    unsigned *seg_r2;
    unsigned *seg_r3;
    uint2 *seg_trace;

    __host__ __device__ __forceinline__ static WavefrontScratch from(unsigned *base, unsigned count) {
        WavefrontScratch s;
        s.literal_prices = base;
        s.tile_seg_mask  = base + count * 256u;
        s.tile_greedy    = base + count * 257u;
        s.choice_masks   = base + count * 258u;
        s.seg_exit_last  = base + count * 770u;
        s.seg_r1         = base + count * 802u;
        s.seg_r2         = base + count * 834u;
        s.seg_r3         = base + count * 866u;
        // 898 is even, so base + count * 898 is 8-byte aligned for uint2.
        s.seg_trace      = reinterpret_cast<uint2 *>(base + count * trace_words_offset);
        return s;
    }
};

__device__ __forceinline__ void finalize_segment_trace(
    const byte *input, unsigned start, unsigned raw, unsigned tile, unsigned seg,
    unsigned seg_begin, unsigned seg_stop, unsigned lane, bool seg_has_decision,
    const unsigned *decision, unsigned *seg_price, const unsigned *smem_masks,
    const WavefrontScratch &wf, unsigned min_ml = 4u) {
    if (!seg_has_decision) return;
    constexpr unsigned step = max_tile / 32u;
    const unsigned seg_len = seg_stop - seg_begin;
    const unsigned trace_limit = (raw >= min_ml) ? min(seg_stop, raw - (min_ml - 1u)) : 0u;
    const unsigned local_limit = (trace_limit > seg_begin) ? (trace_limit - seg_begin) : 0u;

    unsigned m_cnt = 0u;
    unsigned last_end = 0u;
    if (lane == 0u) {
        unsigned rel = 0u;
        while (rel < local_limit) {
            unsigned win = rel >> 5;
            unsigned m = smem_masks[win] & (~0u << (rel & 31u));
            while (!m && ((win + 1u) << 5) < local_limit)
                m = smem_masks[++win];
            if (!m) break;
            rel = (win << 5) + unsigned(__ffs(m) - 1);
            if (rel >= local_limit) break;
            const unsigned len = seg_price[rel] >> 20;
            const unsigned at = seg_begin + rel;
            seg_price[m_cnt++] = (at << 16) | len;
            rel += len;
            if (rel >= seg_len) break;
        }
        if (m_cnt > 0u) {
            const unsigned last_pl = seg_price[m_cnt - 1u];
            const unsigned last_at = last_pl >> 16;
            unsigned last_len = last_pl & 0xffffu;
            if ((last_at + last_len) % step == 0u && last_at + last_len < raw) {
                const unsigned last_dist = decision[last_at] & (group_size - 1u);
                last_len += match(input, start + last_at + last_len,
                                  start + last_at + last_len - last_dist, start + raw);
                seg_price[m_cnt - 1u] = (last_at << 16) | last_len;
            }
            last_end = last_at + last_len;
        }
    }
    __syncwarp();
    m_cnt = __shfl_sync(0xffffffffu, m_cnt, 0);
    const unsigned idx = tile * 32u + seg;
    uint2 *const tr_out = wf.seg_trace + idx * WavefrontScratch::seg_trace_cap;
    for (unsigned i = lane; i < m_cnt; i += 32u) {
        const unsigned pl = seg_price[i];
        const unsigned d = decision[pl >> 16] & (group_size - 1u);
        tr_out[i] = make_uint2(pl, d);
    }
    if (lane == 0u) {
        unsigned r1 = 0u, r2 = 0u, r3 = 0u;
        for (int k = int(m_cnt) - 1; k >= 0; --k) {
            const unsigned d = decision[seg_price[k] >> 16] & (group_size - 1u);
            if (!r1) {
                r1 = d;
            } else if (d != r1) {
                if (!r2) {
                    r2 = d;
                } else if (d != r2) {
                    r3 = d;
                    break;
                }
            }
        }
        const unsigned exit_pos = max(last_end, seg_stop);
        wf.seg_exit_last[idx] = (last_end << 16) | exit_pos;
        wf.seg_r1[idx] = (m_cnt << 24) | r1;
        wf.seg_r2[idx] = r2;
        wf.seg_r3[idx] = r3;
        atomicOr(&wf.tile_seg_mask[tile], 1u << seg);
    }
}

__device__ __forceinline__ unsigned long long warp_sum64(unsigned long long value) {
#pragma unroll
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, stride);
    return value;
}

#ifdef FG_CONTENT_ANCHORS
#include "cover_parse.cuh"
#else
__device__ __forceinline__ void extend_slot(const byte *input, unsigned start, unsigned seg_stop,
                                            unsigned at, unsigned lane, bool active,
                                            unsigned ext_limit,
                                            const unsigned (&carry_len)[3],
                                            const unsigned (&carry_dist)[3],
                                            unsigned &l, unsigned d) {
    const bool need_ext = active && (l >= ext_limit) && (seg_stop - at > l);
    bool from_carry = false;
    if (need_ext && lane == 31u) {
        for (unsigned c = 0; c < 3u; ++c) {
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
        l += match(input, cont, cont - d, min(start + seg_stop, pos + 256u));
    }
    const unsigned leader_mask = __ballot_sync(0xffffffffu, !can_inherit);
    int src_lane = int(lane);
    if (can_inherit) {
        const unsigned above = leader_mask & (~0u << (lane + 1u));
        src_lane = __ffs(above) - 1;
    }
    const unsigned leader_l = __shfl_sync(0xffffffffu, l, src_lane);
    if (can_inherit) l = leader_l + unsigned(src_lane - int(lane));
}

__global__ void prep_tiles(const byte *input, unsigned size, unsigned *records,
                           const PreparedMatches *prepared, unsigned *literal_prices,
                           unsigned *tile_seg_mask, unsigned *tile_greedy,
                           SplitInfo *split_info) {
    const unsigned tile = blockIdx.x, start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned t = threadIdx.x;
    __shared__ unsigned hist[256];
    __shared__ unsigned greedy_flag;
    if (t == 0u) {
        records[tile] = raw + record;
        split_info[tile] = {};
        tile_seg_mask[tile] = 0u;
        unsigned greedy = 0u;
        if (raw >= 4u) {
            for (unsigned at = 0; at < 2u && raw - at >= quick_limit; ++at) {
                const auto candidate = extend_prepared(input, start + at, start + raw,
                                                       prepared[start + at].local, {});
                if (candidate.length == raw - at) greedy = 1u;
            }
        }
        tile_greedy[tile] = greedy;
        greedy_flag = greedy;
    }
    hist[t] = 0u;
    __syncthreads();
    if (raw < 4u || greedy_flag) return;
    const byte *const src = input + start;
    const unsigned lane = t & 31u;
    const unsigned padded = (raw + 255u) & ~255u;
    for (unsigned at = t; at < padded; at += 256u) {
        const unsigned valid = __ballot_sync(0xffffffffu, at < raw);
        if (at < raw) {
            const unsigned symbol = src[at];
            const unsigned peers = __match_any_sync(valid, symbol);
            if (lane == unsigned(__ffs(peers) - 1))
                atomicAdd(&hist[symbol], unsigned(__popc(peers)));
        }
    }
    __syncthreads();
    const float literal_total = float(raw + 256u);
    literal_prices[tile * 256u + t] =
        __float2uint_rn(price_unit * __log2f(literal_total / float(hist[t] + 1u)));
}

__global__ void price_segments(const byte *input, unsigned size, const PreparedMatches *prepared,
                               unsigned *wf_base, unsigned *choices) {
    constexpr unsigned segments = 32u;
    constexpr unsigned step = max_tile / segments;
    static_assert(step <= 1u << (32 - distance_bits));
    const unsigned count = gridDim.x >> 3;
    const auto wf = WavefrontScratch::from(wf_base, count);
    const unsigned tile = blockIdx.x >> 3;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    if (raw < 4u || wf.tile_greedy[tile]) return;
    __shared__ unsigned literal[256];
    __shared__ unsigned smem_price[4][step];
    __shared__ unsigned smem_masks[4][16];
    for (unsigned i = threadIdx.x; i < 256u; i += 128u)
        literal[i] = wf.literal_prices[tile * 256u + i];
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
    const unsigned seg_len = seg_stop - seg_begin;
    const unsigned num_windows = (seg_len + 31u) >> 5;
    const unsigned sub = lane & 3u;
    unsigned carry_len[3]{0u, 0u, 0u};
    unsigned carry_dist[3]{0u, 0u, 0u};
    bool seg_has_decision = false;

    for (int w = int(num_windows) - 1; w >= 0; --w) {
        const unsigned w_base = seg_begin + unsigned(w) * 32u;
        const unsigned w_cnt = min(32u, seg_stop - w_base);
        const bool active = lane < w_cnt;
        const unsigned at = w_base + lane;
        const unsigned right_price =
            (w_base + w_cnt == seg_stop) ? 0u : (seg_price[w_base + w_cnt - seg_begin] & 0xfffffu);
        const unsigned lit_c = active ? literal[src[at]] : 0u;
        const PreparedMatches pair =
            (active && at + 4u <= seg_stop) ? prepared[start + at] : PreparedMatches{0u, 0u, 0u};
        const unsigned cand_mask = __ballot_sync(0xffffffffu, pair.local != 0u);
        if (!cand_mask) {
            unsigned s = lit_c;
            for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
                const unsigned other = __shfl_down_sync(0xffffffffu, s, delta);
                if (lane + delta < 32u) s += other;
            }
            if (active) seg_price[at - seg_begin] = s + right_price;
            if (!lane) {
                wf.choice_masks[(start + w_base) / 32u] = 0u;
                smem_masks[warp_id][w] = 0u;
            }
            for (unsigned k = 0; k < 3u; ++k) {
                carry_len[k] = 0u;
                carry_dist[k] = 0u;
            }
            __syncwarp();
            continue;
        }

        const unsigned packed[3] = {pair.local, pair.remote, pair.long_key};
        unsigned l_k[3], d_k[3], tok_full[3];
        for (unsigned k = 0; k < 3u; ++k) {
            d_k[k] = packed[k] & (group_size - 1u);
            l_k[k] = active ? min(packed[k] >> distance_bits, seg_stop - at) : 0u;
            extend_slot(input, start, seg_stop, at, lane, active, k == 2u ? 32u : quick_limit,
                        carry_len, carry_dist, l_k[k], d_k[k]);
        }
        for (unsigned k = 0; k < 3u; ++k) {
            carry_len[k] = __shfl_sync(0xffffffffu, l_k[k], 0);
            carry_dist[k] = __shfl_sync(0xffffffffu, d_k[k], 0);
        }

        unsigned best_key = 0xffffffffu, best_len = 0u, best_dist = 0u;
        unsigned ql_tok_key = 0xffffffffu, ql_dist = 0u;
        bool has_intra = false, has_intra_ql = false;
        for (unsigned k = 0; k < 3u; ++k) {
            tok_full[k] = 0u;
            if (l_k[k] < 4u) continue;
            const unsigned dist_cost = 5u + 31u - unsigned(__clz(d_k[k]));
            tok_full[k] = price_unit * (dist_cost + 31u - unsigned(__clz(l_k[k] - 3u)));
            if (lane + l_k[k] >= w_cnt) {
                const unsigned next_p =
                    (at + l_k[k] == seg_stop) ? 0u : (seg_price[(at - seg_begin) + l_k[k]] & 0xfffffu);
                const unsigned key = ((tok_full[k] + next_p) << 3) | (2u * k + 1u);
                if (key < best_key) {
                    best_key = key;
                    best_len = l_k[k];
                    best_dist = d_k[k];
                }
            } else {
                has_intra = true;
            }
            if (l_k[k] > quick_limit) {
                const unsigned tok_ql = price_unit * (dist_cost + 3u);
                if (lane + quick_limit >= w_cnt) {
                    const unsigned next_p = (at + quick_limit == seg_stop)
                                                ? 0u
                                                : (seg_price[(at - seg_begin) + quick_limit] & 0xfffffu);
                    const unsigned key = ((tok_ql + next_p) << 3) | (2u * k + 2u);
                    if (key < best_key) {
                        best_key = key;
                        best_len = quick_limit;
                        best_dist = d_k[k];
                    }
                } else {
                    const unsigned cand_ql_key = (tok_ql << 3) | (2u * k + 2u);
                    if (cand_ql_key < ql_tok_key) {
                        ql_tok_key = cand_ql_key;
                        ql_dist = d_k[k];
                    }
                    has_intra_ql = true;
                }
            }
        }

        unsigned band_lit = lit_c;
        {
            const unsigned v1 = __shfl_down_sync(0xffffffffu, band_lit, 1);
            if (sub < 3u) band_lit += v1;
            const unsigned v2 = __shfl_down_sync(0xffffffffu, band_lit, 2);
            if (sub < 2u) band_lit += v2;
        }

        const unsigned intra_mask = __ballot_sync(0xffffffffu, has_intra);
        const unsigned ql_mask = __ballot_sync(0xffffffffu, has_intra_ql);
        unsigned my_price = 0u;
        unsigned band_right_price = right_price;
        const int top_band = int((w_cnt - 1u) >> 2);
        for (int b = top_band; b >= 0; --b) {
            const unsigned band_lo = unsigned(b) << 2;
            const bool in_band = (lane >= band_lo) && (lane < band_lo + 4u);
            if (intra_mask & (0xfu << band_lo)) {
                for (unsigned k = 0; k < 3u; ++k) {
                    const bool use_k = in_band && (l_k[k] >= 4u) && (lane + l_k[k] < w_cnt);
                    const int tgt = use_k ? int(lane + l_k[k]) : int(lane);
                    const unsigned tp = __shfl_sync(0xffffffffu, my_price, tgt);
                    if (use_k) {
                        const unsigned key = ((tok_full[k] + tp) << 3) | (2u * k + 1u);
                        if (key < best_key) {
                            best_key = key;
                            best_len = l_k[k];
                            best_dist = d_k[k];
                        }
                    }
                }
            }
            if (ql_mask & (0xfu << band_lo)) {
                const bool use_ql = in_band && has_intra_ql;
                const int tgt = use_ql ? int(lane + quick_limit) : int(lane);
                const unsigned tp = __shfl_sync(0xffffffffu, my_price, tgt);
                if (use_ql) {
                    const unsigned key = (tp << 3) + ql_tok_key;
                    if (key < best_key) {
                        best_key = key;
                        best_len = quick_limit;
                        best_dist = ql_dist;
                    }
                }
            }
            const int match_q =
                (best_key != 0xffffffffu) ? (int(best_key >> 3) - int(band_lit)) : 0x3fffffff;
            int sm = min(match_q, int(band_right_price));
            {
                const int v1 = __shfl_down_sync(0xffffffffu, sm, 1);
                if (sub < 3u) sm = min(sm, v1);
                const int v2 = __shfl_down_sync(0xffffffffu, sm, 2);
                if (sub < 2u) sm = min(sm, v2);
            }
            const int sm_right = __shfl_down_sync(0xffffffffu, sm, 1);
            const int min_after = (sub == 3u) ? int(band_right_price) : sm_right;
            if (in_band) {
                const unsigned lit_cost = unsigned(min_after + int(band_lit));
                if (best_key == 0xffffffffu || (best_key >> 3) >= lit_cost) {
                    my_price = lit_cost;
                    best_len = 0u;
                    best_dist = 0u;
                } else {
                    my_price = best_key >> 3;
                }
            }
            band_right_price = __shfl_sync(0xffffffffu, my_price, int(band_lo));
        }

        if (active) {
            seg_price[at - seg_begin] = (best_len << 20) | my_price;
            if (best_len) decision[at] = ((best_len - 1u) << distance_bits) | best_dist;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, active && best_len != 0u);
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
#endif

// Start at a known literal and skip over the remaining literal choices.
__device__ __forceinline__ unsigned next_choice(const unsigned *masks, unsigned at, unsigned stop) {
    unsigned window = at / 32u;
    unsigned choices = masks[window] & (~0u << (at & 31u));
    while (!choices && (window + 1u) * 32u < stop)
        choices = masks[++window];
    return choices ? min(stop, window * 32u + unsigned(__ffs(choices) - 1)) : stop;
}

__device__ __forceinline__ unsigned warp_mtf_code(unsigned dist, bool active, unsigned lane,
                                                  recent_distances &chunk_recent) {
    recent_distances acc = active ? recent_distances{dist, 0u, 0u} : recent_distances{};
#pragma unroll
    for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
        recent_distances other;
        other.first  = __shfl_up_sync(0xffffffffu, acc.first, delta);
        other.second = __shfl_up_sync(0xffffffffu, acc.second, delta);
        other.third  = __shfl_up_sync(0xffffffffu, acc.third, delta);
        if (lane >= delta) acc = compose_recent(other, acc);
    }
    recent_distances before;
    before.first  = __shfl_up_sync(0xffffffffu, acc.first, 1);
    before.second = __shfl_up_sync(0xffffffffu, acc.second, 1);
    before.third  = __shfl_up_sync(0xffffffffu, acc.third, 1);
    if (lane == 0u) before = chunk_recent;
    else before = compose_recent(chunk_recent, before);

    recent_distances end_r;
    end_r.first  = __shfl_sync(0xffffffffu, acc.first, 31);
    end_r.second = __shfl_sync(0xffffffffu, acc.second, 31);
    end_r.third  = __shfl_sync(0xffffffffu, acc.third, 31);
    chunk_recent = compose_recent(chunk_recent, end_r);
    return active ? before.code(dist) : 0u;
}

#ifdef FG_RESIDENT_SHARED_RANS
__device__ __forceinline__ void emit_shared_control(uint16_t *out, unsigned value, unsigned model) {
    const unsigned type = model << 8;
    while (value >= 128u) {
        *out++ = uint16_t(type | 128u | (value & 127u));
        value >>= 7;
    }
    *out = uint16_t(type | value);
}

__device__ __forceinline__ void emit_shared_literals(uint16_t *out, const byte *input,
                                                     unsigned offset, unsigned length,
                                                     unsigned lane, unsigned stride, bool replay) {
    for (unsigned i = lane; i < length; i += stride) {
        const unsigned at = offset + i;
        const unsigned model = replay && !i ? 2u : at ? input[at - 1u] >> 6 : 0u;
        out[i] = uint16_t((model << 8) | input[at]);
    }
}
#endif

__device__ __forceinline__ void emit_chunk_tokens(
    const byte *input, byte *scratch, byte *partitioned, byte *side_buffer, unsigned start,
    byte *w_ctrl, unsigned *w_side,
    unsigned chunk_cnt, unsigned lane, bool active,
    unsigned len, unsigned anchor, unsigned literals, unsigned code,
    unsigned &out_cur, unsigned &lit_cur, unsigned &ctrl_cur, unsigned &side_cur
#ifdef FG_RESIDENT_SHARED_RANS
    , uint16_t *symbols, bool replay
#endif
    ) {
    const unsigned lit_vs = active ? varsize(literals) : 0u;
    const unsigned tok_out =
        active ? (lit_vs + literals + varsize(len - 4u) + varsize(code)) : 0u;
    {
        unsigned chunk_out_tot = 0u, chunk_lit_tot = 0u;
        const unsigned rel_out = warp_exclusive_sum(tok_out, chunk_out_tot);
        const unsigned rel_lit = warp_exclusive_sum(active ? literals : 0u, chunk_lit_tot);

        const unsigned my_out = out_cur + rel_out;
        const unsigned my_lit = lit_cur + rel_lit;
        const unsigned lit_dst_out = my_out + lit_vs;
        out_cur += chunk_out_tot;
        lit_cur += chunk_lit_tot;

        byte *const dst = scratch + start;
        if (active) {
            byte *p = dst + my_out;
            putvar(p, literals);
            p += literals;
            putvar(p, len - 4u);
            putvar(p, code);
#ifdef FG_RESIDENT_SHARED_RANS
            emit_shared_control(symbols + my_out, literals, 4u);
            const unsigned len_vs = varsize(len - 4u);
            const unsigned match_at = lit_dst_out + literals;
            emit_shared_control(symbols + match_at, len - 4u, 5u);
            emit_shared_control(symbols + match_at + len_vs, code, 6u);
#endif
        }

        const byte *const src = input + start;
        byte *const flat = partitioned + start;
        unsigned long_mask = __ballot_sync(0xffffffffu, active && literals >= 16u);
        if (active && literals > 0u && literals < 16u) {
            for (unsigned i = 0u; i < literals; ++i) {
                const byte v = src[anchor + i];
                dst[lit_dst_out + i] = v;
                flat[my_lit + i] = v;
#ifdef FG_RESIDENT_SHARED_RANS
                const unsigned at = anchor + i;
                const unsigned model = replay && !i ? 2u : at ? src[at - 1u] >> 6 : 0u;
                symbols[lit_dst_out + i] = uint16_t((model << 8) | v);
#endif
            }
        }
        while (long_mask) {
            const int owner = __ffs(long_mask) - 1;
            long_mask &= long_mask - 1u;
            const unsigned r_src = __shfl_sync(0xffffffffu, anchor, owner);
            const unsigned r_len = __shfl_sync(0xffffffffu, literals, owner);
            const unsigned r_out = __shfl_sync(0xffffffffu, lit_dst_out, owner);
            const unsigned r_flt = __shfl_sync(0xffffffffu, my_lit, owner);
            copy_literals(dst + r_out, flat + r_flt, src + r_src, r_len, lane);
#ifdef FG_RESIDENT_SHARED_RANS
            emit_shared_literals(symbols + r_out, src, r_src, r_len, lane, 32u, replay);
#endif
        }
    }

    unsigned long long val64 = 0ull;
    unsigned nb = 0u;
    if (active) {
        unsigned t0, b0, t1, b1, t2, b2;
        const unsigned c0 = slot_and_tail(literals, t0, b0);
        const unsigned c1 = slot_and_tail(len - 4u, t1, b1);
        const unsigned c2 = slot_and_tail(code, t2, b2);
        const unsigned pos_c = 3u * (chunk_cnt - 1u - lane);
        w_ctrl[pos_c + 2u] = byte(c0);
        w_ctrl[pos_c + 1u] = byte(c1);
        w_ctrl[pos_c + 0u] = byte(c2);
        nb = b0 + b1 + b2;
        val64 = static_cast<unsigned long long>(t0) |
                (static_cast<unsigned long long>(t1) << b0) |
                (static_cast<unsigned long long>(t2) << (b0 + b1));
    }
    __syncwarp();
    const unsigned ctrl_bytes = 3u * chunk_cnt;
    ctrl_cur -= ctrl_bytes;
    byte *const ctrl_dst = partitioned + start + ctrl_cur;
    for (unsigned i = lane; i < ctrl_bytes; i += 32u)
        ctrl_dst[i] = w_ctrl[i];
    __syncwarp();

    unsigned chunk_bits = 0u;
    const unsigned rel_bit = warp_exclusive_sum(nb, chunk_bits);
    if (chunk_bits > 0u) {
        auto *const side_words = reinterpret_cast<unsigned *>(side_buffer + start);
        const unsigned first_word = side_cur >> 5;
        const unsigned base_shift = side_cur & 31u;
        const unsigned end_bit = side_cur + chunk_bits;
        const unsigned last_word = (end_bit - 1u) >> 5;
        const unsigned nwords = last_word - first_word + 1u;
        for (unsigned k = lane; k < nwords; k += 32u) w_side[k] = 0u;
        __syncwarp();
        if (nb > 0u) {
            const unsigned local_bit = base_shift + rel_bit;
            const unsigned wi = local_bit >> 5;
            const unsigned sh = local_bit & 31u;
            const unsigned low = unsigned(val64 << sh);
            if (low) atomicOr(&w_side[wi], low);
            if (sh + nb > 32u) {
                const unsigned mid = unsigned(val64 >> (32u - sh));
                if (mid) atomicOr(&w_side[wi + 1u], mid);
                if (sh + nb > 64u) {
                    const unsigned hi = unsigned(val64 >> (64u - sh));
                    if (hi) atomicOr(&w_side[wi + 2u], hi);
                }
            }
        }
        __syncwarp();
        for (unsigned k = lane; k < nwords; k += 32u) {
            const unsigned val = w_side[k];
            const bool boundary = ((k == 0u) && (base_shift != 0u)) ||
                                  ((k + 1u == nwords) && ((end_bit & 31u) != 0u));
            if (boundary) {
                if (val) atomicOr(&side_words[first_word + k], val);
            } else {
                side_words[first_word + k] = val;
            }
        }
        __syncwarp();
        side_cur = end_bit;
    }
}

#ifdef FG_CONTENT_ANCHORS
__global__ void __launch_bounds__(128, 8)
emit_tiles(const byte *input, unsigned size, byte *scratch, unsigned *records,
           const unsigned *choices, unsigned *wf_base,
           byte *partitioned, byte *side_buffer, SplitInfo *split_info
#ifdef FG_RESIDENT_SHARED_RANS
           , uint16_t *group_symbols, bool replay
#endif
           ) {
#else
__global__ void __launch_bounds__(128, 8)
emit_tiles(const byte *input, unsigned size, byte *scratch, unsigned *records,
           const PreparedMatches *prepared, const unsigned *choices,
           unsigned *wf_base, byte *partitioned, byte *side_buffer, SplitInfo *split_info) {
#endif
    const unsigned count = gridDim.x;
    const unsigned tile = blockIdx.x, start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned tid = threadIdx.x;
#ifdef FG_RESIDENT_SHARED_RANS
    uint16_t *const symbols = group_symbols + start;
#endif
    if (raw < 4u) return;
#ifdef FG_CONTENT_ANCHORS
    if (const unsigned greedy = WavefrontScratch::from(wf_base, count).tile_greedy[tile]) {
        if (tid == 0u) {
            const unsigned at = (greedy >> distance_bits) - 1u;
            const unsigned dist = greedy & (group_size - 1u);
            const unsigned len = raw - at;
            const unsigned code = dist + 2u;
            const unsigned cost = varsize(at) + at + varsize(len - 4u) + varsize(code);
            if (cost < raw) {
                byte *out = scratch + start;
                putvar(out, at);
                for (unsigned i = 0u; i < at; ++i) *out++ = input[start + i];
                putvar(out, len - 4u);
                putvar(out, code);
#ifdef FG_RESIDENT_SHARED_RANS
                const unsigned lit_vs = varsize(at);
                const unsigned len_vs = varsize(len - 4u);
                const unsigned match_at = lit_vs + at;
                emit_shared_control(symbols, at, 4u);
                emit_shared_literals(symbols + lit_vs, input + start, 0u, at, 0u, 1u, replay);
                emit_shared_control(symbols + match_at, len - 4u, 5u);
                emit_shared_control(symbols + match_at + len_vs, code, 6u);
#endif
                records[tile] = unsigned(out - (scratch + start)) + record;
            }
        }
        return;
    }
#else
    if (WavefrontScratch::from(wf_base, count).tile_greedy[tile]) {
        if (tid == 0u) emit<true>(input, start, raw, scratch, records[tile], nullptr, prepared);
        return;
    }
#endif
    const unsigned seg_mask = WavefrontScratch::from(wf_base, count).tile_seg_mask[tile];
    if (!seg_mask) return;

    constexpr unsigned segments = 32u;
    constexpr unsigned step = max_tile / segments;
    constexpr unsigned warps = 4u;
    const unsigned warp_id = tid >> 5;
    const unsigned lane = tid & 31u;

    __shared__ uint16_t s_match_cnt[segments];
    __shared__ uint16_t s_prev_anchor[segments];
    __shared__ uint16_t s_ctrl_off[segments];
    __shared__ uint16_t s_out_off[segments];
    __shared__ uint16_t s_lit_off[segments];
    __shared__ uint16_t s_seg_out[segments];
    __shared__ uint16_t s_seg_lit[segments];
    __shared__ unsigned s_seg_side[segments];
    __shared__ unsigned s_side_off[segments];
    __shared__ unsigned s_r1[segments];
    __shared__ unsigned s_r2[segments];
    __shared__ unsigned s_r3[segments];
    __shared__ unsigned s_final_anchor;
    __shared__ unsigned s_total_out;
    __shared__ unsigned s_total_lit;
    __shared__ unsigned s_total_ctrl;
    __shared__ unsigned s_total_side_bits;
    __shared__ byte w_ctrl[warps][96];
    __shared__ unsigned w_side[warps][48];

    // Phase 1: Warp 0 runs the instant fixpoint over pre-traced segment summaries,
    // re-tracing only segments overwritten by cross-boundary match extensions.
    if (warp_id == 0u) {
        const auto wf = WavefrontScratch::from(wf_base, count);
        const unsigned seg_begin = min(raw, lane * step);
        const unsigned seg_stop = min(raw, seg_begin + step);
        const bool seg_has_dec = (seg_mask & (1u << lane)) != 0u;
        const unsigned *const decision = choices + start;
        const unsigned *const masks = wf.choice_masks + start / 32u;
        const unsigned trace_limit = min(seg_stop, raw - 3u);

        unsigned entry = seg_begin;
        unsigned exit_pos = seg_stop;
        unsigned match_count = 0u;
        unsigned last_match_end = 0u;
        recent_distances local_recent{};
        if (seg_begin < seg_stop && seg_has_dec) {
            const unsigned idx = tile * 32u + lane;
            const unsigned el = wf.seg_exit_last[idx];
            const unsigned r1_cnt = wf.seg_r1[idx];
            exit_pos = el & 0xffffu;
            last_match_end = el >> 16;
            match_count = r1_cnt >> 24;
            local_recent.first = r1_cnt & 0xffffffu;
            local_recent.second = wf.seg_r2[idx];
            local_recent.third = wf.seg_r3[idx];
        }

        for (;;) {
            unsigned inc_max = exit_pos;
#pragma unroll
            for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
                const unsigned other = __shfl_up_sync(0xffffffffu, inc_max, delta);
                if (lane >= delta) inc_max = max(inc_max, other);
            }
            const unsigned prev_max = __shfl_up_sync(0xffffffffu, inc_max, 1);
            const unsigned max_exit_before = lane == 0u ? 0u : prev_max;
            const unsigned needed_entry = max(seg_begin, max_exit_before);
            const bool dirty = (needed_entry != entry);
            if (__all_sync(0xffffffffu, !dirty)) break;
            entry = needed_entry;
            if (dirty) {
                match_count = 0u;
                last_match_end = 0u;
                local_recent = {};
                if (entry >= seg_stop || !seg_has_dec) {
                    exit_pos = max(entry, seg_stop);
                } else {
                    uint2 *const tr_out = wf.seg_trace + (tile * 32u + lane) * WavefrontScratch::seg_trace_cap;
                    unsigned at = entry;
                    while (at < trace_limit) {
                        if (!(masks[at >> 5] & (1u << (at & 31u)))) {
                            at = next_choice(masks, at, trace_limit);
                            if (at >= trace_limit) break;
                        }
                        const unsigned packed = decision[at];
                        unsigned length = (packed >> distance_bits) + 1u;
                        const unsigned distance = packed & (group_size - 1u);
                        if ((at + length) % step == 0u && at + length < raw) {
                            length += match(input, start + at + length,
                                            start + at + length - distance, start + raw);
                        }
                        tr_out[match_count++] = make_uint2((at << 16) | length, distance);
                        local_recent.use(distance);
                        at += length;
                        last_match_end = at;
                        if (at >= seg_stop) break;
                    }
                    exit_pos = max(at, seg_stop);
                }
            }
        }

        unsigned inc_anchor = last_match_end;
#pragma unroll
        for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
            const unsigned other = __shfl_up_sync(0xffffffffu, inc_anchor, delta);
            if (lane >= delta) inc_anchor = max(inc_anchor, other);
        }
        const unsigned prev_anchor_raw = __shfl_up_sync(0xffffffffu, inc_anchor, 1);
        const unsigned prev_anchor = lane == 0u ? 0u : prev_anchor_raw;
        const unsigned final_anchor = __shfl_sync(0xffffffffu, inc_anchor, 31);

        if (final_anchor != 0u) {
            recent_distances acc = local_recent;
#pragma unroll
            for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
                recent_distances other;
                other.first = __shfl_up_sync(0xffffffffu, acc.first, delta);
                other.second = __shfl_up_sync(0xffffffffu, acc.second, delta);
                other.third = __shfl_up_sync(0xffffffffu, acc.third, delta);
                if (lane >= delta) acc = compose_recent(other, acc);
            }
            recent_distances incoming;
            incoming.first = __shfl_up_sync(0xffffffffu, acc.first, 1);
            incoming.second = __shfl_up_sync(0xffffffffu, acc.second, 1);
            incoming.third = __shfl_up_sync(0xffffffffu, acc.third, 1);
            if (lane == 0u) incoming = {};

            const unsigned ctrl_cnt =
                3u * match_count + ((lane == 31u && final_anchor < raw) ? 1u : 0u);
            unsigned total_ctrl = 0u;
            const unsigned ctrl_off = warp_exclusive_sum(ctrl_cnt, total_ctrl);

            s_match_cnt[lane] = uint16_t(match_count);
            s_prev_anchor[lane] = uint16_t(prev_anchor);
            s_ctrl_off[lane] = uint16_t(ctrl_off);
            s_r1[lane] = incoming.first;
            s_r2[lane] = incoming.second;
            s_r3[lane] = incoming.third;
            if (lane == 0u) {
                s_final_anchor = final_anchor;
                s_total_ctrl = total_ctrl;
            }
        } else if (lane == 0u) {
            s_final_anchor = 0u;
        }
    }
    __syncthreads();
    const unsigned final_anchor = s_final_anchor;
    if (final_anchor == 0u) return;

    // Phase 2A: All 4 warps size their 8 cyclic segments in parallel using
    // coalesced trace reads, warp-shuffle MTF, and a single packed 64-bit sum.
    for (unsigned s = warp_id; s < segments; s += warps) {
        const unsigned m_cnt = s_match_cnt[s];
        const bool has_tail = (s == 31u && final_anchor < raw);
        unsigned seg_out = 0u, seg_lit = 0u, seg_side = 0u;
        if (m_cnt > 0u) {
            const uint2 *const tr_base =
                WavefrontScratch::from(wf_base, count).seg_trace + (tile * 32u + s) * WavefrontScratch::seg_trace_cap;
            recent_distances chunk_recent{s_r1[s], s_r2[s], s_r3[s]};
            unsigned chunk_anchor = s_prev_anchor[s];
            for (unsigned chunk = 0u; chunk < m_cnt; chunk += 32u) {
                const unsigned m = chunk + lane;
                const bool active = m < m_cnt;
                const uint2 tr = active ? tr_base[m] : make_uint2(0u, 0u);
                const unsigned at = tr.x >> 16;
                const unsigned len = tr.x & 0xffffu;
                const unsigned end = at + len;
                const unsigned prev_end = __shfl_up_sync(0xffffffffu, end, 1);
                const unsigned anchor = (lane == 0u) ? chunk_anchor : prev_end;
                const unsigned literals = active ? (at - anchor) : 0u;
                const unsigned chunk_cnt = min(32u, m_cnt - chunk);
                chunk_anchor = __shfl_sync(0xffffffffu, end, int(chunk_cnt - 1u));

                const unsigned code = warp_mtf_code(tr.y, active, lane, chunk_recent);
                const unsigned o_b = active ? (varsize(literals) + literals +
                                               varsize(len - 4u) + varsize(code))
                                            : 0u;
                const unsigned s_b = active ? (side_bits_for(literals) +
                                               side_bits_for(len - 4u) + side_bits_for(code))
                                            : 0u;
                const unsigned long long packed =
                    (static_cast<unsigned long long>(o_b) << 32) |
                    (static_cast<unsigned long long>(literals) << 16) |
                    static_cast<unsigned long long>(s_b);
                const unsigned long long tot = warp_sum64(packed);
                if (lane == 0u) {
                    seg_out += unsigned(tot >> 32);
                    seg_lit += unsigned(tot >> 16) & 0xffffu;
                    seg_side += unsigned(tot) & 0xffffu;
                }
            }
        }
        if (lane == 0u) {
            if (has_tail) {
                const unsigned tail_lit = raw - final_anchor;
                seg_lit += tail_lit;
                seg_out += varsize(tail_lit) + tail_lit;
                seg_side += side_bits_for(tail_lit);
            }
            s_seg_out[s] = uint16_t(seg_out);
            s_seg_lit[s] = uint16_t(seg_lit);
            s_seg_side[s] = seg_side;
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        unsigned total_out = 0u, total_lit = 0u, total_side = 0u;
        const unsigned out_off = warp_exclusive_sum(s_seg_out[lane], total_out);
        const unsigned lit_off = warp_exclusive_sum(s_seg_lit[lane], total_lit);
        const unsigned side_off = warp_exclusive_sum(s_seg_side[lane], total_side);
        s_out_off[lane] = uint16_t(out_off);
        s_lit_off[lane] = uint16_t(lit_off);
        s_side_off[lane] = side_off;
        if (lane == 0u) {
            s_total_out = total_out;
            s_total_lit = total_lit;
            s_total_side_bits = total_side;
        }
    }
    __syncthreads();

    const unsigned total_out = s_total_out;
    if (total_out >= raw) return;

    auto *const side_words = reinterpret_cast<unsigned *>(side_buffer + start);
    const unsigned total_side_bits = s_total_side_bits;
    const unsigned total_side_words = (total_side_bits + 31u) >> 5;
    for (unsigned w = tid; w < total_side_words; w += 128u)
        side_words[w] = 0u;
    __syncthreads();

    // Phase 2B: All 4 warps cooperatively emit tokens, literals, controls, and side bits.
    for (unsigned s = warp_id; s < segments; s += warps) {
        const unsigned m_cnt = s_match_cnt[s];
        const bool has_tail = (s == 31u && final_anchor < raw);
        if (m_cnt == 0u && !has_tail) continue;

        unsigned out_cur = s_out_off[s];
        unsigned lit_cur = s_lit_off[s];
        unsigned ctrl_cur = raw - s_ctrl_off[s];
        unsigned side_cur = s_side_off[s];

        if (m_cnt > 0u) {
            const uint2 *const tr_base =
                WavefrontScratch::from(wf_base, count).seg_trace + (tile * 32u + s) * WavefrontScratch::seg_trace_cap;
            recent_distances chunk_recent{s_r1[s], s_r2[s], s_r3[s]};
            unsigned chunk_anchor = s_prev_anchor[s];
            for (unsigned chunk = 0u; chunk < m_cnt; chunk += 32u) {
                const unsigned m = chunk + lane;
                const bool active = m < m_cnt;
                const uint2 tr = active ? tr_base[m] : make_uint2(0u, 0u);
                const unsigned at = tr.x >> 16;
                const unsigned len = tr.x & 0xffffu;
                const unsigned end = at + len;
                const unsigned prev_end = __shfl_up_sync(0xffffffffu, end, 1);
                const unsigned anchor = (lane == 0u) ? chunk_anchor : prev_end;
                const unsigned literals = active ? (at - anchor) : 0u;
                const unsigned chunk_cnt = min(32u, m_cnt - chunk);
                chunk_anchor = __shfl_sync(0xffffffffu, end, int(chunk_cnt - 1u));
                const unsigned code = warp_mtf_code(tr.y, active, lane, chunk_recent);
                emit_chunk_tokens(input, scratch, partitioned, side_buffer, start,
                                  w_ctrl[warp_id], w_side[warp_id],
                                  chunk_cnt, lane, active, len, anchor, literals, code,
                                  out_cur, lit_cur, ctrl_cur, side_cur
#ifdef FG_RESIDENT_SHARED_RANS
                                  , symbols, replay
#endif
                                  );
            }
        }
        if (has_tail) {
            const unsigned tail_lit = raw - final_anchor;
            const unsigned tail_vs = varsize(tail_lit);
            if (lane == 0u) {
                byte *p = scratch + start + out_cur;
                putvar(p, tail_lit);
#ifdef FG_RESIDENT_SHARED_RANS
                emit_shared_control(symbols + out_cur, tail_lit, 4u);
#endif
                unsigned t_tail = 0u, b_tail = 0u;
                const unsigned c_tail = slot_and_tail(tail_lit, t_tail, b_tail);
                partitioned[start + ctrl_cur - 1u] = byte(c_tail);
                if (b_tail > 0u) {
                    const unsigned wi = side_cur >> 5;
                    const unsigned sh = side_cur & 31u;
                    const unsigned low = unsigned(static_cast<unsigned long long>(t_tail) << sh);
                    if (low) atomicOr(&side_words[wi], low);
                    if (sh + b_tail > 32u) {
                        const unsigned hi =
                            unsigned(static_cast<unsigned long long>(t_tail) >> (32u - sh));
                        if (hi) atomicOr(&side_words[wi + 1u], hi);
                    }
                }
            }
            copy_literals(scratch + start + out_cur + tail_vs, partitioned + start + lit_cur,
                          input + start + final_anchor, tail_lit, lane);
#ifdef FG_RESIDENT_SHARED_RANS
            emit_shared_literals(symbols + out_cur + tail_vs, input + start,
                                 final_anchor, tail_lit, lane, 32u, replay);
#endif
        }
    }

    if (tid == 0u) {
        const unsigned total_lit = s_total_lit;
        const unsigned total_ctrl = s_total_ctrl;
        split_info[tile] = {total_lit, raw - total_ctrl - total_lit,
                            total_lit + total_ctrl, total_side_bits};
        records[tile] = total_out + record;
    }
}
