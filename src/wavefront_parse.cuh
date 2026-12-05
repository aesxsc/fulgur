// Included by gpu.cu after the shared matcher and v7 format helpers.
__device__ __forceinline__ unsigned side_bits_for(unsigned value) {
    return value < 16u ? 0u : 30u - unsigned(__clz(value));
}

__device__ __forceinline__ unsigned warp_exclusive_sum(unsigned value, unsigned &total) {
    const unsigned lane = threadIdx.x & 31u;
    unsigned inc = value;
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

struct ParallelSideWriter {
    unsigned *words;
    unsigned word_idx;
    unsigned bits;
    unsigned long long pending;

    __device__ ParallelSideWriter(unsigned *base, unsigned bit_offset)
        : words(base), word_idx(bit_offset >> 5), bits(bit_offset & 31u), pending(0) {}

    __device__ unsigned slot(unsigned value) {
        if (value < 16u) return value;
        const unsigned msb = 31u - unsigned(__clz(value));
        const unsigned tail = msb - 1u;
        const unsigned long long mask = (1ull << tail) - 1ull;
        pending |= (static_cast<unsigned long long>(value) & mask) << bits;
        bits += tail;
        if (bits >= 32u) {
            const unsigned low = unsigned(pending);
            if (low) atomicOr(&words[word_idx], low);
            pending >>= 32;
            bits -= 32u;
            ++word_idx;
        }
        return 16u + 2u * (msb - 4u) + ((value >> tail) & 1u);
    }

    __device__ void finish() {
        if (bits) {
            const unsigned low = unsigned(pending);
            if (low) atomicOr(&words[word_idx], low);
        }
    }
};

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
                               const unsigned *literal_prices, unsigned *tile_seg_mask,
                               const unsigned *tile_greedy, unsigned *choices, unsigned *choice_masks) {
    constexpr unsigned segments = 32u;
    constexpr unsigned step = max_tile / segments;
    static_assert(step <= 1u << (32 - distance_bits));
    const unsigned tile = blockIdx.x >> 3;
    const unsigned start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    if (raw < 4u || tile_greedy[tile]) return;
    __shared__ unsigned literal[256];
    __shared__ unsigned smem_price[4][step];
    for (unsigned i = threadIdx.x; i < 256u; i += 128u)
        literal[i] = literal_prices[tile * 256u + i];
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
            (w_base + w_cnt == seg_stop) ? 0u : seg_price[w_base + w_cnt - seg_begin];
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
            if (active) {
                seg_price[at - seg_begin] = s + right_price;
                decision[at] = 0u;
            }
            if (!lane) choice_masks[(start + w_base) / 32u] = 0u;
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
                    (at + l_k[k] == seg_stop) ? 0u : seg_price[(at - seg_begin) + l_k[k]];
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
                                                : seg_price[(at - seg_begin) + quick_limit];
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
            seg_price[at - seg_begin] = my_price;
            decision[at] = best_len ? ((best_len - 1u) << distance_bits) | best_dist : 0u;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, active && best_len != 0u);
        if (!lane) choice_masks[(start + w_base) / 32u] = mask;
        seg_has_decision |= mask != 0;
        __syncwarp();
    }
    if (lane == 0u && seg_has_decision)
        atomicOr(&tile_seg_mask[tile], 1u << seg);
}

// Start at a known literal and skip over the remaining literal choices.
__device__ unsigned next_choice(const unsigned *masks, unsigned at, unsigned stop) {
    unsigned window = at / 32u;
    unsigned choices = masks[window] & (~0u << (at & 31u));
    while (!choices && (window + 1u) * 32u < stop)
        choices = masks[++window];
    return choices ? min(stop, window * 32u + unsigned(__ffs(choices) - 1)) : stop;
}

__global__ void emit_tiles(const byte *input, unsigned size, byte *scratch, unsigned *records,
                           const PreparedMatches *prepared, const unsigned *choices,
                           const unsigned *tile_seg_mask, const unsigned *tile_greedy,
                           const unsigned *choice_masks, byte *partitioned, byte *side_buffer, SplitInfo *split_info) {
    const unsigned tile = blockIdx.x, start = tile * max_tile;
    const unsigned raw = min(max_tile, size - start);
    const unsigned lane = threadIdx.x;
    if (raw < 4u) return;
    if (tile_greedy[tile]) {
        if (lane == 0u) emit<true>(input, start, raw, scratch, records[tile], nullptr, prepared);
        return;
    }
    const unsigned seg_mask = tile_seg_mask[tile];
    if (!seg_mask) return;

    constexpr unsigned segments = 32u;
    constexpr unsigned step = max_tile / segments;
    const unsigned seg_begin = min(raw, lane * step);
    const unsigned seg_stop = min(raw, seg_begin + step);
    const bool seg_has_dec = (seg_mask & (1u << lane)) != 0u;
    const unsigned *const decision = choices + start;
    const unsigned *const masks = choice_masks + start / 32u;
    const unsigned trace_limit = min(seg_stop, raw - 3u);

    unsigned entry = seg_begin;
    bool dirty = true;
    unsigned exit_pos = seg_stop;
    unsigned match_count = 0u;
    unsigned first_match_pos = 0u;
    unsigned last_match_end = 0u;
    unsigned seg_out_bytes = 0u, seg_lit_bytes = 0u, seg_side_bits = 0u;
    recent_distances local_recent{};
    unsigned first_u[3]{0u, 0u, 0u};
    unsigned n_distinct = 0u;

    for (;;) {
        if (dirty) {
            match_count = 0u;
            first_match_pos = 0u;
            last_match_end = 0u;
            seg_out_bytes = 0u;
            seg_lit_bytes = 0u;
            seg_side_bits = 0u;
            local_recent = {};
            n_distinct = 0u;
            if (entry >= seg_stop || !seg_has_dec) {
                exit_pos = max(entry, seg_stop);
            } else {
                unsigned at = entry;
                unsigned anchor = entry;
                while (at < trace_limit) {
                    unsigned packed = decision[at];
                    if (!packed) {
                        at = next_choice(masks, at, trace_limit);
                        if (at >= trace_limit) break;
                        packed = decision[at];
                    }
                    unsigned length = (packed >> distance_bits) + 1u;
                    const unsigned distance = packed & (group_size - 1u);
                    if ((at + length) % step == 0u && at + length < raw) {
                        length += match(input, start + at + length,
                                        start + at + length - distance, start + raw);
                    }
                    const unsigned literals = at - anchor;
                    if (match_count == 0u) first_match_pos = at;
                    const unsigned code = local_recent.code(distance);
                    if (n_distinct < 3u && code >= 3u) first_u[n_distinct++] = distance;
                    local_recent.use(distance);
                    seg_lit_bytes += literals;
                    seg_out_bytes +=
                        varsize(literals) + literals + varsize(length - 4u) + varsize(code);
                    seg_side_bits +=
                        side_bits_for(literals) + side_bits_for(length - 4u) + side_bits_for(code);
                    ++match_count;
                    at += length;
                    anchor = at;
                    last_match_end = at;
                    if (at >= seg_stop) break;
                }
                exit_pos = max(at, seg_stop);
            }
        }
        unsigned inc_max = exit_pos;
        for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
            const unsigned other = __shfl_up_sync(0xffffffffu, inc_max, delta);
            if (lane >= delta) inc_max = max(inc_max, other);
        }
        const unsigned prev_max = __shfl_up_sync(0xffffffffu, inc_max, 1);
        const unsigned max_exit_before = lane == 0u ? 0u : prev_max;
        const unsigned needed_entry = max(seg_begin, max_exit_before);
        dirty = (needed_entry != entry);
        if (__all_sync(0xffffffffu, !dirty)) break;
        entry = needed_entry;
    }

    unsigned inc_anchor = last_match_end;
    for (unsigned delta = 1u; delta < 32u; delta <<= 1) {
        const unsigned other = __shfl_up_sync(0xffffffffu, inc_anchor, delta);
        if (lane >= delta) inc_anchor = max(inc_anchor, other);
    }
    const unsigned prev_anchor_raw = __shfl_up_sync(0xffffffffu, inc_anchor, 1);
    const unsigned prev_anchor = lane == 0u ? 0u : prev_anchor_raw;
    const unsigned final_anchor = __shfl_sync(0xffffffffu, inc_anchor, 31);
    if (final_anchor == 0u) return;

    recent_distances acc = local_recent;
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

    if (match_count > 0u) {
        const unsigned old_first_lit = first_match_pos - entry;
        const unsigned true_first_lit = first_match_pos - prev_anchor;
        if (true_first_lit != old_first_lit) {
            seg_lit_bytes += true_first_lit - old_first_lit;
            seg_out_bytes += (varsize(true_first_lit) + true_first_lit) -
                             (varsize(old_first_lit) + old_first_lit);
            seg_side_bits += side_bits_for(true_first_lit) - side_bits_for(old_first_lit);
        }
        recent_distances r = incoming;
        for (unsigned k = 0; k < n_distinct; ++k) {
            const unsigned d = first_u[k];
            const unsigned old_code = d + 2u;
            const unsigned new_code = r.code(d);
            if (new_code != old_code) {
                seg_out_bytes = seg_out_bytes + varsize(new_code) - varsize(old_code);
                seg_side_bits = seg_side_bits + side_bits_for(new_code) - side_bits_for(old_code);
            }
            r.use(d);
        }
    }
    unsigned seg_ctrl_bytes = 3u * match_count;
    if (lane == 31u && final_anchor < raw) {
        const unsigned tail_literals = raw - final_anchor;
        seg_lit_bytes += tail_literals;
        seg_out_bytes += varsize(tail_literals) + tail_literals;
        seg_side_bits += side_bits_for(tail_literals);
        seg_ctrl_bytes += 1u;
    }

    unsigned total_out = 0u, total_lit = 0u, total_ctrl = 0u, total_side_bits = 0u;
    const unsigned out_off = warp_exclusive_sum(seg_out_bytes, total_out);
    const unsigned lit_off = warp_exclusive_sum(seg_lit_bytes, total_lit);
    const unsigned ctrl_off = warp_exclusive_sum(seg_ctrl_bytes, total_ctrl);
    const unsigned side_bit_off = warp_exclusive_sum(seg_side_bits, total_side_bits);
    if (total_out >= raw) return;

    auto *const side_words = reinterpret_cast<unsigned *>(side_buffer + start);
    const unsigned total_side_words = (total_side_bits + 31u) >> 5;
    for (unsigned w = lane; w < total_side_words; w += 32u)
        side_words[w] = 0u;
    __syncwarp();

    const byte *const src = input + start;
    byte *const dst = scratch + start;
    byte *const flat = partitioned + start;
    byte *out_p = dst + out_off;
    byte *lit_p = flat + lit_off;
    byte *ctrl_p = flat + raw - ctrl_off;
    ParallelSideWriter sides(side_words, side_bit_off);
    recent_distances recent = incoming;

    unsigned big_src = 0u, big_len = 0u, big_out_off = 0u, big_lit_off = 0u;
    if (match_count > 0u) {
        unsigned at = entry;
        unsigned anchor = prev_anchor;
        for (unsigned emitted = 0u; emitted < match_count; ++emitted) {
            unsigned packed = decision[at];
            if (!packed) {
                at = next_choice(masks, at, trace_limit);
                packed = decision[at];
            }
            unsigned length = (packed >> distance_bits) + 1u;
            const unsigned distance = packed & (group_size - 1u);
            if ((at + length) % step == 0u && at + length < raw) {
                length += match(input, start + at + length,
                                start + at + length - distance, start + raw);
            }
            const unsigned literals = at - anchor;
            const unsigned code = recent.code(distance);
            putvar(out_p, literals);
            if (emitted == 0u && literals > 64u) {
                big_src = anchor;
                big_len = literals;
                big_out_off = unsigned(out_p - dst);
                big_lit_off = unsigned(lit_p - flat);
                out_p += literals;
                lit_p += literals;
            } else {
                for (unsigned i = 0u; i < literals; ++i) {
                    const byte value = src[anchor + i];
                    *out_p++ = value;
                    *lit_p++ = value;
                }
            }
            putvar(out_p, length - 4u);
            putvar(out_p, code);
            *--ctrl_p = byte(sides.slot(literals));
            *--ctrl_p = byte(sides.slot(length - 4u));
            *--ctrl_p = byte(sides.slot(code));
            recent.use(distance);
            at += length;
            anchor = at;
        }
    }
    if (lane == 31u && final_anchor < raw) {
        const unsigned tail_literals = raw - final_anchor;
        putvar(out_p, tail_literals);
        *--ctrl_p = byte(sides.slot(tail_literals));
    }
    sides.finish();

    unsigned big_mask = __ballot_sync(0xffffffffu, big_len != 0u);
    while (big_mask) {
        const int owner = __ffs(big_mask) - 1;
        big_mask &= big_mask - 1u;
        const unsigned run_src = __shfl_sync(0xffffffffu, big_src, owner);
        const unsigned run_len = __shfl_sync(0xffffffffu, big_len, owner);
        const unsigned run_out = __shfl_sync(0xffffffffu, big_out_off, owner);
        const unsigned run_lit = __shfl_sync(0xffffffffu, big_lit_off, owner);
        copy_literals(dst + run_out, flat + run_lit, src + run_src, run_len, lane);
    }
    if (final_anchor < raw) {
        const unsigned tail_literals = raw - final_anchor;
        copy_literals(dst + total_out - tail_literals, flat + total_lit - tail_literals,
                      src + final_anchor, tail_literals, lane);
    }
    __syncwarp();
    if (lane == 0u) {
        split_info[tile] = {total_lit, raw - total_ctrl - total_lit,
                            total_lit + total_ctrl, total_side_bits};
        records[tile] = total_out + record;
    }
}
