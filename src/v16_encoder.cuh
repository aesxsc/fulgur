namespace v16_enc {

struct alignas(16) TileMeta {
    uint16_t seqs;
    uint16_t lits;
    uint32_t extra_bytes;
    uint32_t raw;
    uint32_t pad;
};

struct alignas(16) SBMeta {
    uint32_t num_lits;
    uint32_t num_seqs;
    uint32_t extra_bytes;
    uint32_t raw_bytes;
    uint32_t tile_count;
    uint32_t lit_groups;
    uint32_t ctrl_groups;
    uint32_t adler;
    uint32_t lit_words[v16::max_groups_per_stream];
    uint32_t ctrl_words[v16::max_groups_per_stream];
    uint32_t lit_stage_off[v16::max_groups_per_stream];  // byte offset inside lit_stage for this SB
    uint32_t ctrl_stage_off[v16::max_groups_per_stream]; // byte offset inside ctrl_stage for this SB
    uint32_t use_v16;
    uint32_t install_tables;
    uint32_t use_sub;
    uint32_t payload_bytes; // excludes 12B record header
    uint16_t t_seqs[v16::sb_tiles];
    uint16_t t_lits[v16::sb_tiles];
    uint32_t t_extra_off[v16::sb_tiles];
};

struct alignas(16) GroupMeta {
    uint32_t partial_hist[v16::group_sbs][v16::v18_num_models * 256u];
    uint2 codes[v16::v18_num_models * 256u]; // .x = freq | (start << 16), .y = recip
    byte header[v16::v18_max_table_bytes];
    uint32_t header_bytes;
    uint32_t present_mask;
    uint32_t bitmap_mask;
    uint32_t use_sub;
};

struct Workspace {
    __host__ __device__ static constexpr unsigned sequence_stride(bool high) {
        return high ? ((v16::v18_max_seqs_per_tile + 15u) & ~15u) : v16::max_seqs_per_tile;
    }
    byte *tile_lits;       // [batch] in the predecessor arena after pricing
    byte *tile_extra;      // [batch] in the predecessor arena after tile_lits
    uint32_t *tile_seqs;   // in enc.positions[0]
    uint32_t *sb_seqs;     // after tile_seqs in Balanced, in enc.keys[0] in High
    byte *sb_lits;         // [batch] in enc.keys[1]
    byte *sb_extra;        // [batch] in enc.keys[1] + 8 MiB
    byte *lit_stage;       // [batch] in enc.keys[1] + 16 MiB
    byte *ctrl_stage;      // [batch] in enc.keys[1] + 24 MiB
    TileMeta *tiles;       // metadata after the active pricing trace in enc.keys[0]
    SBMeta *sbs;
    GroupMeta *groups;

    static constexpr size_t pricing_bytes(unsigned tile_count) {
        return size_t(tile_count) * WavefrontScratch::words_per_tile * sizeof(unsigned);
    }

    static constexpr size_t meta_offset(unsigned tile_count) {
        return align256(pricing_bytes(tile_count));
    }

    static constexpr size_t meta_bytes(unsigned max_tiles) {
        const unsigned max_sbs = (max_tiles + v16::sb_tiles - 1u) / v16::sb_tiles;
        const unsigned max_grps = (max_sbs + v16::group_sbs - 1u) / v16::group_sbs;
        return size_t(max_tiles) * sizeof(TileMeta) +
               size_t(max_sbs) * sizeof(SBMeta) +
               size_t(max_grps) * sizeof(GroupMeta) + 256u;
    }

    template<bool IsV18>
    static constexpr size_t sequence_bytes(unsigned max_tiles) {
        return size_t(max_tiles) * sequence_stride(IsV18) * sizeof(uint32_t);
    }

    static Workspace from(byte *tile_streams, unsigned *keys0, unsigned *keys1,
                          unsigned *pos0, unsigned tile_count, bool high) {
        const unsigned max_sbs = (tile_count + v16::sb_tiles - 1u) / v16::sb_tiles;
        auto *meta = reinterpret_cast<byte *>(keys0) + meta_offset(tile_count);
        auto *tiles_ptr = reinterpret_cast<TileMeta *>(meta);
        auto *sbs_ptr = reinterpret_cast<SBMeta *>(
            (reinterpret_cast<uintptr_t>(tiles_ptr + tile_count) + 15u) & ~uintptr_t(15u));
        auto *grps_ptr = reinterpret_cast<GroupMeta *>(
            (reinterpret_cast<uintptr_t>(sbs_ptr + max_sbs) + 15u) & ~uintptr_t(15u));
        auto *k1 = reinterpret_cast<byte *>(keys1);
        const size_t batch_span = size_t(tile_count) * fg::max_tile;
        return {
            tile_streams,
            tile_streams + batch_span,
            pos0,
            high ? keys0 : pos0 + size_t(tile_count) * sequence_stride(false),
            k1,
            k1 + batch_span,
            k1 + 2u * batch_span,
            k1 + 3u * batch_span,
            tiles_ptr,
            sbs_ptr,
            grps_ptr,
        };
    }
};

__device__ __forceinline__ void emit_pack_bits(uint32_t *words, unsigned bit_pos,
                                               uint64_t bits, unsigned nbits) {
    if (!nbits) return;
    const unsigned wi = bit_pos >> 5;
    const unsigned sh = bit_pos & 31u;
    const uint32_t w0 = uint32_t(bits << sh);
    if (w0) atomicOr(&words[wi], w0);
    if (sh + nbits > 32u) {
        const uint64_t rem = bits >> (32u - sh);
        const uint32_t w1 = uint32_t(rem);
        if (w1) atomicOr(&words[wi + 1u], w1);
        if (sh + nbits > 64u) {
            const uint32_t w2 = uint32_t(rem >> 32);
            if (w2) atomicOr(&words[wi + 2u], w2);
        }
    }
}

__device__ __forceinline__ byte predict_literal(const byte *p, unsigned predictor) {
    const byte raw = __ldg(p);
    return predictor ? byte(raw - __ldg(p - predictor)) : raw;
}

// Fast zero-reparse SUB-rep0 probe: samples up to 2 stratified tiles per 512 KiB
// group using the already-computed wavefront parse and compares 4-context raw
// vs rep0-predicted residual literal entropy.
__global__ void probe_sub_groups_v19(const byte *input, unsigned size,
                                     const unsigned *choices, unsigned *wf_base,
                                     Workspace work, unsigned tile_count) {
    constexpr unsigned segments = 32u;
    constexpr unsigned step = fg::max_tile / segments;
    constexpr unsigned group_tiles = v16::sb_tiles * v16::group_sbs;
    const unsigned grp = blockIdx.x;
    const unsigned t0 = grp * group_tiles;
    const unsigned t1 = min(tile_count, t0 + group_tiles);
    const unsigned tc = t1 - t0;
    const unsigned tid = threadIdx.x;
    const unsigned warp_id = tid >> 5;
    const unsigned lane = tid & 31u;

    __shared__ uint32_t raw_h[4][256];
    __shared__ uint32_t sub_h[4][256];
    __shared__ uint32_t s_pred_lits, s_overlap_lits;
    __shared__ uint16_t s_match_cnt[segments];
    __shared__ uint16_t s_prev_anchor[segments];
    __shared__ unsigned s_r1[segments];
    __shared__ unsigned s_final_anchor, s_greedy, s_seg_mask;

    for (unsigned i = tid; i < 1024u; i += 128u) {
        raw_h[i >> 8][i & 255u] = 0u;
        sub_h[i >> 8][i & 255u] = 0u;
    }
    if (tid == 0u) {
        s_pred_lits = 0u;
        s_overlap_lits = 0u;
    }
    __syncthreads();

    unsigned sample_tiles[2];
    unsigned nsamples = 0u;
    if (tc <= 2u) {
        for (unsigned k = 0u; k < tc; ++k) sample_tiles[nsamples++] = t0 + k;
    } else {
        sample_tiles[0] = t0 + (tc >> 2);
        sample_tiles[1] = t0 + ((3u * tc) >> 2);
        nsamples = 2u;
    }

    const auto wf = WavefrontScratch::from(wf_base, tile_count);
    for (unsigned si = 0u; si < nsamples; ++si) {
        const unsigned tile = sample_tiles[si];
        const unsigned start = tile * fg::max_tile;
        const unsigned raw = min(fg::max_tile, size - start);
        if (tid == 0u) {
            s_greedy = wf.tile_greedy[tile];
            s_seg_mask = wf.tile_seg_mask[tile];
            s_final_anchor = 0u;
        }
        __syncthreads();
        if (raw < 3u || s_greedy || !s_seg_mask) continue;

        if (warp_id == 0u) {
            const unsigned seg_begin = min(raw, lane * step);
            const unsigned seg_stop = min(raw, seg_begin + step);
            const bool seg_has_dec = (s_seg_mask & (1u << lane)) != 0u;
            const unsigned *const decision = choices + start;
            const unsigned *const masks = wf.choice_masks + start / 32u;
            const unsigned trace_limit = min(seg_stop, raw - 2u);

            unsigned entry = seg_begin, exit_pos = seg_stop, match_count = 0u, last_match_end = 0u;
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
                const unsigned needed_entry = max(seg_begin, lane == 0u ? 0u : prev_max);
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
                            const unsigned packed = __ldg(decision + at);
                            unsigned length = (packed >> distance_bits) + 1u;
                            const unsigned distance = packed & (fg::group_size - 1u);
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
                const unsigned incoming_r1 = __shfl_up_sync(0xffffffffu, acc.first, 1);
                s_match_cnt[lane] = uint16_t(match_count);
                s_prev_anchor[lane] = uint16_t(prev_anchor);
                s_r1[lane] = lane == 0u ? 0u : incoming_r1;
                if (lane == 0u) s_final_anchor = final_anchor;
            }
        }
        __syncthreads();
        const unsigned final_anchor = s_final_anchor;
        if (!final_anchor) continue;

        const byte *const src = input + start;
        unsigned local_pred = 0u, local_overlap = 0u;
        for (unsigned s = warp_id; s < segments; s += 4u) {
            const unsigned m_cnt = s_match_cnt[s];
            const bool has_tail = (s == 31u && final_anchor < raw);
            if (!m_cnt && !has_tail) continue;
            const uint2 *const tr_base = wf.seg_trace + (tile * 32u + s) * WavefrontScratch::seg_trace_cap;
            if (m_cnt > 0u) {
                unsigned chunk_anchor = s_prev_anchor[s];
                unsigned chunk_predictor = s_r1[s];
                for (unsigned chunk = 0u; chunk < m_cnt; chunk += 32u) {
                    const unsigned m = chunk + lane;
                    const bool active = m < m_cnt;
                    const uint2 tr = active ? tr_base[m] : make_uint2(0u, 0u);
                    const unsigned at = tr.x >> 16;
                    const unsigned len = tr.x & 0xffffu;
                    const unsigned end = at + len;
                    const unsigned prev_end = __shfl_up_sync(0xffffffffu, end, 1);
                    const unsigned anchor = lane == 0u ? chunk_anchor : prev_end;
                    const unsigned literals = active ? (at - anchor) : 0u;
                    const unsigned chunk_cnt = min(32u, m_cnt - chunk);
                    chunk_anchor = __shfl_sync(0xffffffffu, end, int(chunk_cnt - 1u));
                    const unsigned preceding = __shfl_up_sync(0xffffffffu, tr.y, 1);
                    const unsigned predictor = lane == 0u ? chunk_predictor : preceding;
                    chunk_predictor = __shfl_sync(0xffffffffu, tr.y, int(chunk_cnt - 1u));
                    if (active && literals) {
                        if (predictor) {
                            local_pred += literals;
                            if (literals > predictor) local_overlap += literals - predictor;
                        }
                        // Cap per-run sampling to 32 bytes to avoid atomicAdd hotspots on huge literal runs.
                        const unsigned step_j = literals > 32u ? (literals >> 5) : 1u;
                        unsigned r_ctx = 2u, s_ctx = 2u;
                        for (unsigned j = 0u; j < literals; j += step_j) {
                            const byte rb = __ldg(src + anchor + j);
                            const byte sb = predictor ? byte(rb - __ldg(src + anchor + j - predictor)) : rb;
                            atomicAdd(&raw_h[r_ctx][rb], step_j);
                            atomicAdd(&sub_h[s_ctx][sb], step_j);
                            r_ctx = rb >> 6;
                            s_ctx = v16::sub_ctx(sb);
                        }
                    }
                }
            }
            if (has_tail) {
                const unsigned tail_lit = raw - final_anchor;
                const unsigned pred = m_cnt ? tr_base[m_cnt - 1u].y : s_r1[31];
                if (lane == 0u) {
                    if (pred) local_pred += tail_lit;
                    unsigned r_ctx = 2u, s_ctx = 2u;
                    for (unsigned j = 0u; j < tail_lit; ++j) {
                        const byte rb = __ldg(src + final_anchor + j);
                        const byte sb = pred ? byte(rb - __ldg(src + final_anchor + j - pred)) : rb;
                        atomicAdd(&raw_h[r_ctx][rb], 1u);
                        atomicAdd(&sub_h[s_ctx][sb], 1u);
                        r_ctx = rb >> 6;
                        s_ctx = v16::sub_ctx(sb);
                    }
                }
            }
        }
        if (local_pred) atomicAdd(&s_pred_lits, local_pred);
        if (local_overlap) atomicAdd(&s_overlap_lits, local_overlap);
        __syncthreads();
    }

    __shared__ float s_raw_bits[4], s_sub_bits[4];
    {
        // Each of the 4 warps reduces one context's total and Shannon entropy + table cost.
        unsigned rt = 0u, st = 0u;
        for (unsigned s = lane; s < 256u; s += 32u) {
            rt += raw_h[warp_id][s];
            st += sub_h[warp_id][s];
        }
        rt = model_sum(rt);
        st = model_sum(st);
        float rb = 0.0f, sb = 0.0f;
        const float r_log = rt ? __log2f(float(rt)) : 0.0f;
        const float s_log = st ? __log2f(float(st)) : 0.0f;
        for (unsigned s = lane; s < 256u; s += 32u) {
            const unsigned rc = raw_h[warp_id][s];
            const unsigned sc = sub_h[warp_id][s];
            if (rc) rb += float(rc) * (r_log - __log2f(float(rc))) + 6.0f;
            if (sc) sb += float(sc) * (s_log - __log2f(float(sc))) + 6.0f;
        }
        for (unsigned d = 16u; d; d >>= 1) {
            rb += __shfl_down_sync(0xffffffffu, rb, d);
            sb += __shfl_down_sync(0xffffffffu, sb, d);
        }
        if (lane == 0u) {
            s_raw_bits[warp_id] = rb;
            s_sub_bits[warp_id] = sb;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        const float raw_bits = s_raw_bits[0] + s_raw_bits[1] + s_raw_bits[2] + s_raw_bits[3];
        const float sub_bits = s_sub_bits[0] + s_sub_bits[1] + s_sub_bits[2] + s_sub_bits[3];
        const float margin = fmaxf(512.0f, 0.015f * raw_bits);
        const bool chain_safe = s_overlap_lits * 8u <= s_pred_lits;
        work.groups[grp].use_sub = (chain_safe && s_pred_lits >= 256u && sub_bits + margin < raw_bits) ? 1u : 0u;
    }
}

// Step 1: Emit per-tile compact literals, fixed-cadence (ll, ml, dist[, align4]) slots, and byte-aligned extra bits.
// Runs directly after price_segments_cover, reading WavefrontScratch + choices!
template<bool IsV18 = false>
// Target ten resident 128-thread blocks on Ada (48 registers/thread).
__global__ void __launch_bounds__(128, 10) emit_tiles_v16(const byte *input, unsigned size,
                               const unsigned *choices, unsigned *wf_base,
                               Workspace work) {
    constexpr unsigned segments = 32u;
    constexpr unsigned step = fg::max_tile / segments;
    constexpr unsigned warps = 4u;
    constexpr unsigned min_ml = IsV18 ? 3u : 4u;

    const unsigned tile = blockIdx.x;
    const unsigned count = gridDim.x;
    const unsigned start = tile * fg::max_tile;
    const unsigned raw = min(fg::max_tile, size - start);
    const unsigned tid = threadIdx.x;
    const unsigned warp_id = tid >> 5;
    const unsigned lane = tid & 31u;
    const bool use_sub = IsV18 && work.groups[tile / (v16::sb_tiles * v16::group_sbs)].use_sub != 0u;

    __shared__ uint16_t s_match_cnt[segments];
    __shared__ uint16_t s_prev_anchor[segments];
    __shared__ unsigned s_r1[segments], s_r2[segments], s_r3[segments];
    __shared__ uint16_t s_seg_lit[segments], s_lit_off[segments];
    __shared__ uint16_t s_seq_off[segments];
    __shared__ unsigned s_seg_extra[segments], s_extra_off[segments];
    __shared__ unsigned s_final_anchor, s_total_lit, s_total_seqs, s_total_extra_bits;
    __shared__ unsigned s_greedy, s_seg_mask;

    if (tid == 0u) {
        const auto wf = WavefrontScratch::from(wf_base, count);
        s_greedy = wf.tile_greedy[tile];
        s_seg_mask = wf.tile_seg_mask[tile];
    }
    __syncthreads();

    byte *const dst_lits = work.tile_lits + start;
    byte *const dst_extra = work.tile_extra + start;
    uint32_t *const dst_seqs = work.tile_seqs + size_t(tile) * Workspace::sequence_stride(IsV18);

    // Fast path: full-tile greedy match.
    if (s_greedy) {
        const unsigned at = (s_greedy >> distance_bits) - 1u;
        const unsigned dist = s_greedy & (fg::group_size - 1u);
        const unsigned len = raw - at;
        for (unsigned i = tid; i < at; i += 128u) dst_lits[i] = __ldg(input + start + i);
        if (tid == 0u) {
            unsigned ll_s, ll_t, ll_b, ml_s, ml_t, ml_b, ds_s, ds_t, ds_b, al_s = 0u;
            v16::encode_ll_ml(at, ll_s, ll_t, ll_b);
            v16::encode_ll_ml(len - min_ml, ml_s, ml_t, ml_b);
            v16::encode_dist(dist + 2u, ds_s, ds_t, ds_b);
            if constexpr (IsV18) {
                if (ds_s >= v16::v18_align_slot_min) {
                    al_s = ds_t & 15u;
                    ds_t >>= 4;
                    ds_b -= 4u;
                }
            }
            dst_seqs[0] = ll_s | (ml_s << 8) | (ds_s << 16) | (al_s << 24);
            const unsigned total_b = ll_b + ml_b + ds_b;
            const unsigned eb = (total_b + 7u) >> 3;
            auto *ew = reinterpret_cast<uint32_t *>(dst_extra);
            for (unsigned w = 0u; w < ((eb + 3u) >> 2) + 1u; ++w) ew[w] = 0u;
            const uint64_t comb = uint64_t(ll_t) | (uint64_t(ml_t) << ll_b) | (uint64_t(ds_t) << (ll_b + ml_b));
            emit_pack_bits(ew, 0u, comb, total_b);
            work.tiles[tile] = {1u, uint16_t(at), eb, raw, 0u};
        }
        return;
    }

    // Fast path: no matches anywhere in the tile -> all literals!
    if (raw < min_ml || !s_seg_mask) {
        for (unsigned i = tid; i < raw; i += 128u) dst_lits[i] = __ldg(input + start + i);
        if (tid == 0u) work.tiles[tile] = {0u, uint16_t(raw), 0u, raw, 0u};
        return;
    }

    // Phase 1: Warp 0 converges segment overlaps & MTF recent distances (identical to emit_tiles).
    if (warp_id == 0u) {
        const auto wf = WavefrontScratch::from(wf_base, count);
        const unsigned seg_begin = min(raw, lane * step);
        const unsigned seg_stop = min(raw, seg_begin + step);
        const bool seg_has_dec = (s_seg_mask & (1u << lane)) != 0u;
        const unsigned *const decision = choices + start;
        const unsigned *const masks = wf.choice_masks + start / 32u;
        const unsigned trace_limit = min(seg_stop, raw - (min_ml - 1u));

        unsigned entry = seg_begin, exit_pos = seg_stop, match_count = 0u, last_match_end = 0u;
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
            const unsigned needed_entry = max(seg_begin, lane == 0u ? 0u : prev_max);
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
                        const unsigned packed = __ldg(decision + at);
                        unsigned length = (packed >> distance_bits) + 1u;
                        const unsigned distance = packed & (fg::group_size - 1u);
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

            unsigned total_seqs = 0u;
            const unsigned seq_off = warp_exclusive_sum(match_count, total_seqs);
            s_match_cnt[lane] = uint16_t(match_count);
            s_prev_anchor[lane] = uint16_t(prev_anchor);
            s_seq_off[lane] = uint16_t(seq_off);
            s_r1[lane] = incoming.first;
            s_r2[lane] = incoming.second;
            s_r3[lane] = incoming.third;
            if (lane == 0u) {
                s_final_anchor = final_anchor;
                s_total_seqs = total_seqs;
            }
        } else if (lane == 0u) {
            s_final_anchor = 0u;
            s_total_seqs = 0u;
        }
    }
    __syncthreads();

    const unsigned final_anchor = s_final_anchor;
    if (final_anchor == 0u) {
        for (unsigned i = tid; i < raw; i += 128u) dst_lits[i] = __ldg(input + start + i);
        if (tid == 0u) work.tiles[tile] = {0u, uint16_t(raw), 0u, raw, 0u};
        return;
    }

    // Phase 2A: All 4 warps compute literal counts and extra-bit counts per segment.
    const auto wf = WavefrontScratch::from(wf_base, count);
    for (unsigned s = warp_id; s < segments; s += warps) {
        const unsigned m_cnt = s_match_cnt[s];
        unsigned seg_lit = 0u, seg_extra = 0u;
        if (m_cnt > 0u) {
            uint2 *const tr_base = wf.seg_trace + (tile * 32u + s) * WavefrontScratch::seg_trace_cap;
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

                // High keeps the actual distances in tr_base for SUB-rep0 literal
                // prediction; store MTF codes temporarily in dst_seqs until phase 2B.
                if (active) {
                    if constexpr (IsV18) dst_seqs[s_seq_off[s] + m] = code;
                    else tr_base[m].y = code;
                }
                unsigned eb = 0u;
                if (active) {
                    unsigned sl, tl, bl, sm, tm, bm, sd, td, bd;
                    v16::encode_ll_ml(literals, sl, tl, bl);
                    v16::encode_ll_ml(len - min_ml, sm, tm, bm);
                    v16::encode_dist(code, sd, td, bd);
                    if constexpr (IsV18) {
                        if (sd >= v16::v18_align_slot_min) bd -= 4u;
                    }
                    eb = bl + bm + bd;
                }
                // Per chunk, literals fit in one tile and at most 32 * 45
                // extra bits accumulate. Neither half can overflow 16 bits.
                static_assert(fg::max_tile < 65536u);
                const unsigned packed = (literals << 16) | eb;
#if __CUDA_ARCH__ >= 800
                const unsigned tot = __reduce_add_sync(0xffffffffu, packed);
#else
                const unsigned tot = unsigned(warp_sum64(packed));
#endif
                if (lane == 0u) {
                    seg_lit += tot >> 16;
                    seg_extra += tot & 0xffffu;
                }
            }
        }
        if (lane == 0u) {
            if (s == 31u && final_anchor < raw) seg_lit += (raw - final_anchor);
            s_seg_lit[s] = uint16_t(seg_lit);
            s_seg_extra[s] = seg_extra;
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        unsigned tot_lit = 0u, tot_ex = 0u;
        s_lit_off[lane] = uint16_t(warp_exclusive_sum(s_seg_lit[lane], tot_lit));
        s_extra_off[lane] = warp_exclusive_sum(s_seg_extra[lane], tot_ex);
        if (lane == 0u) {
            s_total_lit = tot_lit;
            s_total_extra_bits = tot_ex;
        }
    }
    __syncthreads();

    const unsigned total_extra_bits = s_total_extra_bits;
    const unsigned extra_bytes = (total_extra_bits + 7u) >> 3;
    auto *const extra_words = reinterpret_cast<uint32_t *>(dst_extra);
    const unsigned clear_words = ((extra_bytes + 3u) >> 2) + 2u;
    for (unsigned w = tid; w < clear_words; w += 128u) extra_words[w] = 0u;
    __syncthreads();

    // Phase 2B: All 4 warps emit compact literals, packed sequence triples, and packed extra bits.
    const byte *const src = input + start;
    for (unsigned s = warp_id; s < segments; s += warps) {
        const unsigned m_cnt = s_match_cnt[s];
        const bool has_tail = (s == 31u && final_anchor < raw);
        if (!m_cnt && !has_tail) continue;
        unsigned lit_cur = s_lit_off[s];
        unsigned seq_cur = s_seq_off[s];
        unsigned ex_cur = s_extra_off[s];

        if (m_cnt > 0u) {
            const uint2 *const tr_base = wf.seg_trace + (tile * 32u + s) * WavefrontScratch::seg_trace_cap;
            unsigned chunk_anchor = s_prev_anchor[s];
            unsigned chunk_predictor = use_sub ? s_r1[s] : 0u;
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
                const unsigned code = IsV18 ? (active ? dst_seqs[seq_cur + lane] : 0u) : tr.y;
                unsigned predictor = 0u;
                if (use_sub) {
                    const unsigned preceding = __shfl_up_sync(0xffffffffu, tr.y, 1);
                    predictor = lane == 0u ? chunk_predictor : preceding;
                    chunk_predictor = __shfl_sync(0xffffffffu, tr.y, int(chunk_cnt - 1u));
                }

                unsigned ll_s = 0u, ll_t = 0u, ll_b = 0u;
                unsigned ml_s = 0u, ml_t = 0u, ml_b = 0u;
                unsigned ds_s = 0u, ds_t = 0u, ds_b = 0u;
                unsigned al_s = 0u;
                if (active) {
                    v16::encode_ll_ml(literals, ll_s, ll_t, ll_b);
                    v16::encode_ll_ml(len - min_ml, ml_s, ml_t, ml_b);
                    v16::encode_dist(code, ds_s, ds_t, ds_b);
                    if constexpr (IsV18) {
                        if (ds_s >= v16::v18_align_slot_min) {
                            al_s = ds_t & 15u;
                            ds_t >>= 4;
                            ds_b -= 4u;
                        }
                    }
                    dst_seqs[seq_cur + lane] = ll_s | (ml_s << 8) | (ds_s << 16) | (al_s << 24);
                }
                // Same independent 16-bit fields as the phase 2A reduction.
                const unsigned my_bits = ll_b + ml_b + ds_b;
                unsigned sums = 0u;
                const unsigned offsets = warp_exclusive_sum((literals << 16) | my_bits, sums);
                const unsigned loff = offsets >> 16;
                const unsigned boff = offsets & 0xffffu;
                if (active && my_bits) {
                    const uint64_t comb = uint64_t(ll_t) |
                                          (uint64_t(ml_t) << ll_b) |
                                          (uint64_t(ds_t) << (ll_b + ml_b));
                    emit_pack_bits(extra_words, ex_cur + boff, comb, my_bits);
                }
                // Copy literals (cooperative for long runs, direct for short runs).
                unsigned long_mask = __ballot_sync(0xffffffffu, literals >= 16u);
                if (active && literals > 0u && literals < 16u) {
                    for (unsigned j = 0u; j < literals; ++j)
                        dst_lits[lit_cur + loff + j] = use_sub
                            ? predict_literal(src + anchor + j, predictor)
                            : __ldg(src + anchor + j);
                }
                while (long_mask) {
                    const unsigned owner = unsigned(__ffs(long_mask) - 1);
                    long_mask &= long_mask - 1u;
                    const unsigned o_anc = __shfl_sync(0xffffffffu, anchor, int(owner));
                    const unsigned o_len = __shfl_sync(0xffffffffu, literals, int(owner));
                    const unsigned o_off = __shfl_sync(0xffffffffu, loff, int(owner));
                    const unsigned o_pred = use_sub ? __shfl_sync(0xffffffffu, predictor, int(owner)) : 0u;
                    for (unsigned j = lane; j < o_len; j += 32u)
                        dst_lits[lit_cur + o_off + j] = use_sub
                            ? predict_literal(src + o_anc + j, o_pred)
                            : __ldg(src + o_anc + j);
                }
                lit_cur += sums >> 16;
                seq_cur += chunk_cnt;
                ex_cur += sums & 0xffffu;
            }
        }
        if (has_tail) {
            const unsigned tail_lit = raw - final_anchor;
            const unsigned pred = use_sub
                ? (m_cnt ? wf.seg_trace[(tile * 32u + 31u) * WavefrontScratch::seg_trace_cap + m_cnt - 1u].y
                         : s_r1[31])
                : 0u;
            for (unsigned j = lane; j < tail_lit; j += 32u)
                dst_lits[lit_cur + j] = use_sub
                    ? predict_literal(src + final_anchor + j, pred)
                    : __ldg(src + final_anchor + j);
        }
    }

    if (tid == 0u) {
        work.tiles[tile] = {uint16_t(s_total_seqs), uint16_t(s_total_lit), extra_bytes, raw, 0u};
    }
}

struct ResolvedTileTrace {
    uint16_t match_count[32];
    uint16_t previous_anchor[32];
    uint16_t sequence_offset[32];
    unsigned recent_first[32], recent_second[32], recent_third[32];
    unsigned final_anchor, sequence_count;
};

// All CTA threads call this helper. Warp 0 converges segment overlaps and
// publishes the starting literal anchor and recent distances for each segment.
template<unsigned MinMatch>
__device__ __forceinline__ void resolve_tile_trace(
    const byte *input, unsigned start, unsigned raw, unsigned tile,
    const unsigned *choices, const WavefrontScratch &wf, unsigned seg_mask,
    ResolvedTileTrace &trace) {
    constexpr unsigned step = fg::max_tile / 32u;
    if (threadIdx.x < 32u) {
        const unsigned lane = threadIdx.x;
        const unsigned seg_begin = min(raw, lane * step);
        const unsigned seg_stop = min(raw, seg_begin + step);
        const bool seg_has_dec = (seg_mask & (1u << lane)) != 0u;
        const unsigned *const decision = choices + start;
        const unsigned *const masks = wf.choice_masks + start / 32u;
        const unsigned trace_limit = min(seg_stop, raw - (MinMatch - 1u));

        unsigned entry = seg_begin, exit_pos = seg_stop, match_count = 0u, last_match_end = 0u;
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
            const unsigned needed_entry = max(seg_begin, lane == 0u ? 0u : prev_max);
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
                        const unsigned packed = __ldg(decision + at);
                        unsigned length = (packed >> distance_bits) + 1u;
                        const unsigned distance = packed & (fg::group_size - 1u);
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

            unsigned total_seqs = 0u;
            const unsigned seq_off = warp_exclusive_sum(match_count, total_seqs);
            trace.match_count[lane] = uint16_t(match_count);
            trace.previous_anchor[lane] = uint16_t(prev_anchor);
            trace.sequence_offset[lane] = uint16_t(seq_off);
            trace.recent_first[lane] = incoming.first;
            trace.recent_second[lane] = incoming.second;
            trace.recent_third[lane] = incoming.third;
            if (lane == 0u) {
                trace.final_anchor = final_anchor;
                trace.sequence_count = total_seqs;
            }
        } else if (lane == 0u) {
            trace.final_anchor = 0u;
            trace.sequence_count = 0u;
        }
    }
    __syncthreads();
}

using v16_reparse::Pass1Stats;
using v16_reparse::Pass2Prices;

constexpr unsigned pass1_counters = sizeof(Pass1Stats) / sizeof(uint32_t);

__device__ __forceinline__ const uint32_t &pass1_counter(const Pass1Stats &stats, unsigned i) {
    // The layout assertions guarantee that each word starts a counter.
    return *reinterpret_cast<const uint32_t *>(reinterpret_cast<const byte *>(&stats) +
                                               i * sizeof(uint32_t));
}

__device__ __forceinline__ uint32_t &pass1_counter(Pass1Stats &stats, unsigned i) {
    return const_cast<uint32_t &>(pass1_counter(static_cast<const Pass1Stats &>(stats), i));
}

__device__ __forceinline__ void count_pass1_sequence(Pass1Stats &hist, unsigned ll,
                                                     unsigned ml, unsigned code) {
    unsigned ll_slot, ml_slot, ds_slot, ds_tail, unused_tail, unused_bits;
    v16::encode_ll_ml(ll, ll_slot, unused_tail, unused_bits);
    v16::encode_ll_ml(ml - 3u, ml_slot, unused_tail, unused_bits);
    v16::encode_dist(code, ds_slot, ds_tail, unused_bits);
    atomicAdd(&hist.ll[ll_slot], 1u);
    atomicAdd(&hist.ml[ll_slot != 0u][ml_slot], 1u);
    atomicAdd(&hist.dist[min(ml_slot, 3u)][ds_slot], 1u);
    if (ds_slot >= v16::v18_align_slot_min) atomicAdd(&hist.align[ds_tail & 15u], 1u);
}

__global__ void collect_pass1_stats_v18(const byte *input, unsigned size,
                                       const unsigned *choices, unsigned *wf_base,
                                       Pass1Stats *stats, unsigned total_tiles, unsigned pilot_stride) {
    const unsigned pilot = blockIdx.x;
    const unsigned tile = v16_reparse::pilot_tile_for_index(pilot, total_tiles, pilot_stride);
    const unsigned start = tile * fg::max_tile;
    const unsigned raw = min(fg::max_tile, size - start);
    const byte *const src = input + start;
    const auto wf = WavefrontScratch::from(wf_base, total_tiles);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;

    __shared__ Pass1Stats hist;
    __shared__ ResolvedTileTrace trace;
    __shared__ unsigned s_greedy, s_seg_mask;
    for (unsigned i = tid; i < pass1_counters; i += 128u) pass1_counter(hist, i) = 0u;
    if (tid == 0u) {
        s_greedy = wf.tile_greedy[tile];
        s_seg_mask = wf.tile_seg_mask[tile];
    }
    __syncthreads();

    unsigned tail = 0u;
    if (s_greedy) {
        const unsigned at = (s_greedy >> distance_bits) - 1u;
        const unsigned dist = s_greedy & (fg::group_size - 1u);
        for (unsigned i = tid; i < at; i += 128u) atomicAdd(&hist.lit[__ldg(src + i)], 1u);
        if (tid == 0u) count_pass1_sequence(hist, at, raw - at, dist + 2u);
        tail = raw; // The greedy match extends to the tile end.
    } else if (raw >= 3u && s_seg_mask) {
        resolve_tile_trace<3u>(input, start, raw, tile, choices, wf, s_seg_mask, trace);
        tail = trace.final_anchor;
        if (tail) {
            for (unsigned seg = warp; seg < 32u; seg += 4u) {
                const unsigned count = trace.match_count[seg];
                const uint2 *const tr_base = wf.seg_trace + (tile * 32u + seg) * WavefrontScratch::seg_trace_cap;
                recent_distances recent{trace.recent_first[seg], trace.recent_second[seg], trace.recent_third[seg]};
                unsigned chunk_anchor = trace.previous_anchor[seg];
                for (unsigned chunk = 0u; chunk < count; chunk += 32u) {
                    const unsigned m = chunk + lane;
                    const bool active = m < count;
                    const uint2 tr = active ? tr_base[m] : make_uint2(0u, 0u);
                    const unsigned at = tr.x >> 16;
                    const unsigned len = tr.x & 0xffffu;
                    const unsigned end = at + len;
                    const unsigned previous_end = __shfl_up_sync(0xffffffffu, end, 1);
                    const unsigned anchor = lane == 0u ? chunk_anchor : previous_end;
                    const unsigned literals = active ? at - anchor : 0u;
                    const unsigned chunk_count = min(32u, count - chunk);
                    chunk_anchor = __shfl_sync(0xffffffffu, end, int(chunk_count - 1u));
                    const unsigned code = warp_mtf_code(tr.y, active, lane, recent);

                    if (active) count_pass1_sequence(hist, literals, len, code);
                    unsigned long_mask = __ballot_sync(0xffffffffu, literals >= 16u);
                    if (literals < 16u) {
                        for (unsigned i = 0u; i < literals; ++i)
                            atomicAdd(&hist.lit[__ldg(src + anchor + i)], 1u);
                    }
                    while (long_mask) {
                        const int owner = __ffs(long_mask) - 1;
                        long_mask &= long_mask - 1u;
                        const unsigned lo = __shfl_sync(0xffffffffu, anchor, owner);
                        const unsigned length = __shfl_sync(0xffffffffu, literals, owner);
                        for (unsigned i = lane; i < length; i += 32u)
                            atomicAdd(&hist.lit[__ldg(src + lo + i)], 1u);
                    }
                }
            }
        }
    }
    for (unsigned i = tail + tid; i < raw; i += 128u) atomicAdd(&hist.lit[__ldg(src + i)], 1u);
    __syncthreads();
    for (unsigned i = tid; i < pass1_counters; i += 128u)
        pass1_counter(stats[pilot], i) = pass1_counter(hist, i);
}

__device__ __forceinline__ unsigned sum_pass1_model(const uint32_t *counts, unsigned alphabet,
                                                    unsigned lane) {
    unsigned hits = 0u;
    for (unsigned i = lane; i < alphabet; i += 32u) hits += counts[i];
    return model_sum(hits);
}

__global__ void reduce_pass1_prices_v18(unsigned count, unsigned pilot_stride, unsigned *wf_base,
                                       const Pass1Stats *stats, Pass2Prices *prices) {
    using namespace v16_reparse;
    const unsigned group = blockIdx.x;
    const unsigned first = group * v16_reparse::group_tiles;
    const unsigned last = min(count, first + v16_reparse::group_tiles);
    const unsigned pilot_begin = group_pilot_offset(group, count, pilot_stride);
    const unsigned pilot_end = pilot_begin + group_pilot_count(last - first, pilot_stride);
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;

    // A segment with no Pass 2 match will leave its bit clear. Pass 1's
    // decisions can only survive through the collector, which has finished.
    if (first + tid < last) WavefrontScratch::from(wf_base, count).tile_seg_mask[first + tid] = 0u;

    __shared__ Pass1Stats combined;
    __shared__ unsigned total_lit, total_ll, total_ml[2], total_dist[4], total_align;
    for (unsigned i = tid; i < pass1_counters; i += 256u) {
        unsigned hits = 0u;
        for (unsigned pilot = pilot_begin; pilot < pilot_end; ++pilot)
            hits += pass1_counter(stats[pilot], i);
        pass1_counter(combined, i) = hits;
    }
    __syncthreads();

    if (warp == 0u) {
        const unsigned lit_hits = sum_pass1_model(combined.lit, v16::alpha_lit, lane);
        const unsigned align_hits = sum_pass1_model(combined.align, v16::alpha_align, lane);
        if (lane == 0u) {
            total_lit = lit_hits;
            total_align = align_hits;
        }
    } else if (warp == 1u) {
        const unsigned hits = sum_pass1_model(combined.ll, ll_alphabet, lane);
        if (lane == 0u) total_ll = hits;
    } else if (warp < 4u) {
        const unsigned hits = sum_pass1_model(combined.ml[warp - 2u], ml_alphabet, lane);
        if (lane == 0u) total_ml[warp - 2u] = hits;
    } else {
        const unsigned hits = sum_pass1_model(combined.dist[warp - 4u], dist_alphabet, lane);
        if (lane == 0u) total_dist[warp - 4u] = hits;
    }
    __syncthreads();

    __shared__ unsigned ll1_weighted;
    if (warp == 0u) {
        unsigned weighted = 0u;
        for (unsigned slot = lane + 1u; slot < ll_alphabet; slot += 32u) {
            unsigned base, extra;
            v16::decode_ll_ml(slot, base, extra);
            const unsigned hits = combined.ll[slot];
            weighted += hits * (q4_price(hits, total_ll, ll_alphabet) + 16u * extra);
        }
        weighted = model_sum(weighted);
        if (lane == 0u) ll1_weighted = weighted;
    }

    auto &out = prices[group];
    out.lit[tid] = uint16_t(q4_price(combined.lit[tid], total_lit, v16::alpha_lit));
    if (tid < v16::alpha_dist) {
        for (unsigned ctx = 0u; ctx < 4u; ++ctx) {
            out.dist[ctx][tid] = tid < dist_alphabet
                ? uint16_t(q4_price(combined.dist[ctx][tid], total_dist[ctx], dist_alphabet)) : 0u;
        }
    }
    if (tid < v16::alpha_align)
        out.align[tid] = uint16_t(q4_price(combined.align[tid], total_align, v16::alpha_align));

    __syncthreads();
    if (tid < v16::alpha_ml) {
        out.ml_cost[tid] = tid < ml_alphabet
            ? uint16_t(marginalized_ml_cost(combined.ml[0][tid], combined.ml[1][tid],
                                           total_ml[0], total_ml[1],
                                           q4_price(combined.ll[0], total_ll, ll_alphabet),
                                           ll1_weighted)) : 0u;
    }
}

// Step 2: Assemble 256 KiB super-blocks from <= 16 tiles, compute Adler-32, and build 7- or 12-model histograms.
// Grid: num_sb blocks, 512 threads.
__device__ __forceinline__ void copy_stream_bytes(byte *dst, const byte *src, unsigned n,
                                                   unsigned tid, unsigned threads) {
    unsigned i = tid;
    const unsigned step = threads * 4u;
    for (; i + 3u * threads < n; i += step) {
        dst[i] = src[i];
        dst[i + threads] = src[i + threads];
        dst[i + 2u * threads] = src[i + 2u * threads];
        dst[i + 3u * threads] = src[i + 3u * threads];
    }
    for (; i < n; i += threads) dst[i] = src[i];
}

__device__ __forceinline__ void copy_stream_u32(uint32_t *dst, const uint32_t *src, unsigned n,
                                                 unsigned tid, unsigned threads) {
    unsigned i = tid;
    const unsigned step = threads * 4u;
    for (; i + 3u * threads < n; i += step) {
        dst[i] = src[i];
        dst[i + threads] = src[i + threads];
        dst[i + 2u * threads] = src[i + 2u * threads];
        dst[i + 3u * threads] = src[i + 3u * threads];
    }
    for (; i < n; i += threads) dst[i] = src[i];
}

template<bool IsV18 = false>
__global__ void assemble_and_histogram(const byte *input, unsigned size, unsigned tile_count,
                                       Workspace work) {
    constexpr unsigned nmodels = IsV18 ? v16::v18_num_models : v16::num_models;
    const unsigned sb = blockIdx.x;
    const unsigned t0 = sb * v16::sb_tiles;
    const unsigned t1 = min(tile_count, t0 + v16::sb_tiles);
    const unsigned tc = t1 - t0;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;

    __shared__ uint32_t s_lits_off[v16::sb_tiles + 1u];
    __shared__ uint32_t s_seqs_off[v16::sb_tiles + 1u];
    __shared__ uint32_t s_extra_off[v16::sb_tiles + 1u];
    __shared__ uint32_t s_raw_bytes;
    __shared__ unsigned hist[nmodels * 256u];

    for (unsigned i = tid; i < nmodels * 256u; i += 512u) hist[i] = 0u;
    // One warp scans the tile directory. Inactive lanes contribute zero.
    if (tid < 32u) {
        static_assert(v16::sb_tiles <= 32u);
        const TileMeta tm = lane < tc ? work.tiles[t0 + lane] : TileMeta{};
        unsigned ol, os, oe, oraw;
        const unsigned lo = warp_exclusive_sum(tm.lits, ol);
        const unsigned so = warp_exclusive_sum(tm.seqs, os);
        const unsigned eo = warp_exclusive_sum(tm.extra_bytes, oe);
        warp_exclusive_sum(tm.raw, oraw);
        auto &meta = work.sbs[sb];
        if (lane < tc) {
            s_lits_off[lane] = lo;
            s_seqs_off[lane] = so;
            s_extra_off[lane] = eo;
            meta.t_seqs[lane] = tm.seqs;
            meta.t_lits[lane] = tm.lits;
            meta.t_extra_off[lane] = eo;
        }
        if (lane == 0u) {
            s_lits_off[tc] = ol;
            s_seqs_off[tc] = os;
            s_extra_off[tc] = oe;
            s_raw_bytes = oraw;
            meta.num_lits = ol;
            meta.num_seqs = os;
            meta.extra_bytes = oe;
            meta.raw_bytes = oraw;
            meta.tile_count = tc;
            meta.lit_groups = v16::select_lit_groups(ol);
            meta.ctrl_groups = v16::select_ctrl_groups(os);
        }
    }
    __syncthreads();

    const unsigned sb_start = sb * v16::sb_bytes;
    const unsigned sb_raw = s_raw_bytes;
    const unsigned num_lits = s_lits_off[tc];
    const unsigned num_seqs = s_seqs_off[tc];
    const unsigned lit_groups = work.sbs[sb].lit_groups;

    byte *const dst_lits = work.sb_lits + sb_start;
    byte *const dst_extra = work.sb_extra + sb_start;
    uint32_t *const dst_seqs = work.sb_seqs + size_t(t0) * Workspace::sequence_stride(IsV18);

    // Publish exact two-stage group/lane partitions at the Adler barrier below.
    __shared__ unsigned lit_start[32u * v16::max_groups_per_stream + 1u];
    const unsigned total_lanes = lit_groups * 32u;
    if (tid < total_lanes) {
        const unsigned g = tid >> 5;
        const unsigned g0 = (g * num_lits) / lit_groups;
        const unsigned g1 = ((g + 1u) * num_lits) / lit_groups;
        lit_start[tid] = g0 + (lane * (g1 - g0)) / 32u;
    } else if (tid == total_lanes) {
        lit_start[tid] = num_lits;
    }

    // Compact tiles into contiguous SB arrays.
    for (unsigned k = 0u; k < tc; ++k) {
        const unsigned tile = t0 + k;
        const unsigned tl = s_lits_off[k + 1u] - s_lits_off[k];
        const byte *sl = work.tile_lits + tile * fg::max_tile;
        copy_stream_bytes(dst_lits + s_lits_off[k], sl, tl, tid, 512u);

        const unsigned ts = s_seqs_off[k + 1u] - s_seqs_off[k];
        const uint32_t *ss = work.tile_seqs + size_t(tile) * Workspace::sequence_stride(IsV18);
        copy_stream_u32(dst_seqs + s_seqs_off[k], ss, ts, tid, 512u);

        const unsigned te = s_extra_off[k + 1u] - s_extra_off[k];
        const byte *se = work.tile_extra + tile * fg::max_tile;
        copy_stream_bytes(dst_extra + s_extra_off[k], se, te, tid, 512u);
    }

    // Compute Adler-32 of this super-block's raw input in parallel!
    unsigned a = 0u;
    unsigned long long weighted = 0ull;
    const byte *const raw_in = input + sb_start;
    {
        unsigned i = tid;
        for (; i + 3u * 512u < sb_raw; i += 4u * 512u) {
            const unsigned v0 = raw_in[i];
            const unsigned v1 = raw_in[i + 512u];
            const unsigned v2 = raw_in[i + 1024u];
            const unsigned v3 = raw_in[i + 1536u];
            a += v0 + v1 + v2 + v3;
            // Four products fit in 32 bits (4 * 255 * 256 KiB).
            weighted += v0 * (sb_raw - i) + v1 * (sb_raw - i - 512u) +
                        v2 * (sb_raw - i - 1024u) + v3 * (sb_raw - i - 1536u);
        }
        for (; i < sb_raw; i += 512u) {
            const unsigned v = raw_in[i];
            a += v;
            weighted += static_cast<unsigned long long>(v) * (sb_raw - i);
        }
    }
    unsigned b = static_cast<unsigned>(weighted % 65521ull);
    #pragma unroll
    for (unsigned d = 16u; d; d >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, d);
        b += __shfl_down_sync(0xffffffffu, b, d);
    }
    __shared__ unsigned adler_a[16], adler_b[16];
    if (lane == 0u) {
        adler_a[tid >> 5] = a;
        adler_b[tid >> 5] = b;
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned ta = 1u, tb = sb_raw;
        for (unsigned w = 0u; w < 16u; ++w) {
            ta += adler_a[w];
            tb += adler_b[w];
        }
        work.sbs[sb].adler = (ta % 65521u) | ((tb % 65521u) << 16);
    }

    // Each warp counts contiguous runs within one rANS lane at a time.
    const bool use_sub = IsV18 && work.groups[sb / v16::group_sbs].use_sub != 0u;
    for (unsigned lid = tid >> 5; lid < total_lanes; lid += blockDim.x / 32u) {
        const unsigned begin = lit_start[lid];
        const unsigned end = lit_start[lid + 1u];
        for (unsigned i = begin + lane; i < end; i += 32u) {
            const unsigned ctx = i == begin ? 2u : v16::lit_ctx(dst_lits[i - 1u], use_sub);
            atomicAdd(&hist[ctx * 256u + dst_lits[i]], 1u);
        }
    }

    // Histogram control slots.
    for (unsigned base = 0u; base < num_seqs; base += 512u) {
        const unsigned i = base + tid;
        if (i < num_seqs) {
            const uint32_t seq = dst_seqs[i];
            const unsigned ll_s = seq & 255u;
            const unsigned ml_s = (seq >> 8) & 255u;
            const unsigned ds_s = (seq >> 16) & 255u;
            atomicAdd(&hist[v16::model_ll * 256u + ll_s], 1u);
            if constexpr (IsV18) {
                const unsigned ml_m = v16::v18_model_ml0 + (ll_s != 0u ? 1u : 0u);
                const unsigned ds_m = v16::v18_model_dist0 + min(ml_s, 3u);
                atomicAdd(&hist[ml_m * 256u + ml_s], 1u);
                atomicAdd(&hist[ds_m * 256u + ds_s], 1u);
                if (ds_s >= v16::v18_align_slot_min) {
                    atomicAdd(&hist[v16::v18_model_align * 256u + ((seq >> 24) & 15u)], 1u);
                }
            } else {
                atomicAdd(&hist[v16::model_ml * 256u + ml_s], 1u);
                atomicAdd(&hist[v16::model_dist * 256u + ds_s], 1u);
            }
        }
    }
    __syncthreads();

    const unsigned grp = sb / v16::group_sbs;
    const unsigned slot_in_grp = sb % v16::group_sbs;
    uint32_t *const partial = work.groups[grp].partial_hist[slot_in_grp];
    for (unsigned i = tid; i < nmodels * 256u; i += 512u) partial[i] = hist[i];
}

// Step 3: Reduce group partials -> normalize 7 or 12 models -> serialize group table header!
// Grid: num_groups blocks, 7 warps (224 threads) for v16/v17 or 12 warps (384 threads) for v18.
template<bool IsV18 = false>
__global__ void normalize_and_serialize_groups(unsigned num_sb, Workspace work) {
    constexpr unsigned nmodels = IsV18 ? v16::v18_num_models : v16::num_models;
    const unsigned grp = blockIdx.x;
    const unsigned model = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    if (model >= nmodels) return;
    const unsigned sb0 = grp * v16::group_sbs;
    const unsigned parts = min(v16::group_sbs, num_sb - sb0);
    auto &G = work.groups[grp];
    const unsigned alpha = IsV18 ? v16::v18_model_alphabet(model) : v16::model_alphabet(model);
    const unsigned model_base = model * 256u;

    unsigned freqs[8]{};
    unsigned local_hits = 0u, local_used = 0u, local_peak = 0u;
    #pragma unroll
    for (unsigned row = 0u; row < 8u; ++row) {
        const unsigned sym = row * 32u + lane;
        unsigned hits = 0u;
        if (sym < alpha) {
            for (unsigned p = 0u; p < parts; ++p) hits += G.partial_hist[p][model_base + sym];
        }
        freqs[row] = hits;
        local_hits += hits;
        local_used += (hits != 0u);
        local_peak = max(local_peak, hits * 256u + (255u - sym));
    }
    const unsigned total = model_sum(local_hits);
    const unsigned used = model_sum(local_used);
    const unsigned dominant = 255u - (model_max(local_peak) & 255u);
    unsigned local_f = 0u;
    #pragma unroll
    for (unsigned row = 0u; row < 8u; ++row) {
        const unsigned h = freqs[row];
        const unsigned f = (total && h) ? (1u + unsigned((uint64_t(h) * (4096u - used)) / total)) : 0u;
        freqs[row] = f;
        local_f += f;
    }
    const unsigned sum = model_sum(local_f);
    unsigned before_row = 0u;
    #pragma unroll
    for (unsigned row = 0u; row < 8u; ++row) {
        const unsigned sym = row * 32u + lane;
        const unsigned f = freqs[row] + ((total && sym == dominant) ? (4096u - sum) : 0u);
        unsigned row_total = 0u;
        const unsigned start = before_row + warp_exclusive_sum(f, row_total);
        // Saturate 2^32 for f=1. For nonzero state the high product is
        // state-1, exactly one short, handled by the usual remainder fixup.
        const unsigned recip = f > 1u ? unsigned((1ull << 32) / f) : 0xffffffffu;
        G.codes[model_base + sym] = make_uint2(f | (start << 16), recip);
        before_row += row_total;
    }
    __syncthreads();

    // Each model warp serializes its own table in parallel into shared
    // staging, then all warps copy the compact group header out.
    constexpr unsigned model_max_bytes = 544u; // 32-byte bitmap + 2*256 varint bytes
    constexpr unsigned hdr_len = IsV18 ? v16::v18_group_header_bytes : fg::shared_rans_group_header;
    __shared__ byte s_table[nmodels * model_max_bytes];
    __shared__ unsigned s_len[nmodels];
    __shared__ unsigned s_off[nmodels];
    __shared__ byte s_dense[nmodels];

    {
        const uint2 *const tab = G.codes + model_base;
        const unsigned bmp_bytes = (alpha + 7u) / 8u;
        const unsigned rows = (alpha + 31u) / 32u;
        unsigned f_r[8]{};
        unsigned local_u = 0u;
        #pragma unroll
        for (unsigned row = 0u; row < 8u; ++row) {
            const unsigned sym = row * 32u + lane;
            unsigned f = 0u;
            if (sym < alpha) f = tab[sym].x & 0xffffu;
            f_r[row] = f;
            if (f) ++local_u;
        }
        const unsigned u = model_sum(local_u);
        const bool dense = bmp_bytes <= 1u + u;
        if (lane == 0u) {
            s_len[model] = 0u;
            s_dense[model] = dense ? 1u : 0u;
        }
        if (u) {
            byte *const dst = s_table + model * model_max_bytes;
            unsigned pos = 0u;
            if (dense) {
                for (unsigned row = 0u; row < rows; ++row) {
                    const unsigned f = row < 8u ? f_r[row] : 0u;
                    const unsigned mask = __ballot_sync(0xffffffffu, f != 0u);
                    if (lane < 4u) {
                        const unsigned at = row * 4u + lane;
                        if (at < bmp_bytes) dst[at] = byte(mask >> (8u * lane));
                    }
                }
                pos = bmp_bytes;
                for (unsigned row = 0u; row < rows; ++row) {
                    const unsigned f = row < 8u ? f_r[row] : 0u;
                    const unsigned flen = f ? (f < 128u ? 1u : 2u) : 0u;
                    unsigned row_total = 0u;
                    const unsigned off = warp_exclusive_sum(flen, row_total);
                    if (f) {
                        dst[pos + off] = byte((f & 127u) | (f >= 128u ? 128u : 0u));
                        if (f >= 128u) dst[pos + off + 1u] = byte(f >> 7);
                    }
                    pos += row_total;
                }
            } else {
                if (lane == 0u) dst[0] = byte(u - 1u);
                pos = 1u;
                for (unsigned row = 0u; row < rows; ++row) {
                    const unsigned sym = row * 32u + lane;
                    const unsigned f = row < 8u ? f_r[row] : 0u;
                    const unsigned elen = f ? 1u + (f < 128u ? 1u : 2u) : 0u;
                    unsigned row_total = 0u;
                    const unsigned off = warp_exclusive_sum(elen, row_total);
                    if (f) {
                        dst[pos + off] = byte(sym);
                        dst[pos + off + 1u] = byte((f & 127u) | (f >= 128u ? 128u : 0u));
                        if (f >= 128u) dst[pos + off + 2u] = byte(f >> 7);
                    }
                    pos += row_total;
                }
            }
            if (lane == 0u) s_len[model] = pos;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        unsigned present = 0u, bitmaps = 0u, offset = hdr_len;
        for (unsigned m = 0u; m < nmodels; ++m) {
            s_off[m] = offset;
            if (s_len[m]) {
                present |= (1u << m);
                if (s_dense[m]) bitmaps |= (1u << m);
                offset += s_len[m];
            }
        }
        G.present_mask = present;
        G.bitmap_mask = bitmaps;
        G.header[0] = 0u; // filled with span during select
        if constexpr (IsV18) {
            put16(G.header + 1, present);
            put16(G.header + 3, bitmaps);
        } else {
            G.header[1] = byte(present);
            G.header[2] = byte(bitmaps);
        }
        G.header_bytes = offset;
    }
    __syncthreads();
    if (const unsigned len = s_len[model]; len) {
        byte *const dst = G.header + s_off[model];
        const byte *const src = s_table + model * model_max_bytes;
        for (unsigned i = lane; i < len; i += 32u) dst[i] = src[i];
    }
}

__device__ __forceinline__ bool warp_rans16_step(unsigned &state, uint2 code, bool active,
                                                 unsigned lane, uint16_t *&out_w,
                                                 const uint16_t *floor_w) {
    const unsigned freq = active ? (code.x & 0xffffu) : 1u;
    const unsigned start = active ? (code.x >> 16) : 0u;
    // Equivalent to state >= freq * 2^20 even for freq == 4096.
    const bool need = active && (state >> 20) >= freq;
    const unsigned mask = __ballot_sync(0xffffffffu, need);
    if (mask) {
        const unsigned cnt = unsigned(__popc(mask));
        if (out_w - floor_w < int(cnt)) return false;
        out_w -= cnt;
        if (need) {
            const unsigned rank = unsigned(__popc(mask & ((1u << lane) - 1u)));
            out_w[rank] = uint16_t(state & 0xffffu);
            state >>= 16;
        }
    }
    if (active) {
        unsigned q = __umulhi(state, code.y);
        unsigned r = state - q * freq;
        if (r >= freq) { ++q; r -= freq; }
        state = (q << 12) + r + start;
    }
    return true;
}

// Step 4: share one table per pair of groups. With 32 SBs per batch this
// still exposes up to 64 CTAs per stream. Each warp owns its staging slice.
constexpr unsigned stream_warps = 1u;
constexpr unsigned stream_blocks = v16::max_groups_per_stream / stream_warps;
static_assert(stream_blocks * stream_warps == v16::max_groups_per_stream);

template<bool IsV18>
__global__ void encode_streams_kernel(Workspace work) {
    const unsigned sb = blockIdx.z;
    const unsigned first = blockIdx.y * stream_warps;
    const bool control = blockIdx.x != 0u;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned g = first + (tid >> 5);
    auto &meta = work.sbs[sb];
    const unsigned lit_groups = meta.lit_groups;
    const unsigned ctrl_groups = meta.ctrl_groups;
    const unsigned groups = control ? ctrl_groups : lit_groups;
    if (first >= groups) return;

    // Global rows have stride 256. Stage just LL, ML(s), Dist(s), Align
    // for control CTAs (256 entries for v17, 840 for v18).
    constexpr unsigned ml_base = v16::alpha_ll;
    constexpr unsigned dist_base = ml_base + (IsV18 ? 2u : 1u) * v16::alpha_ml;
    constexpr unsigned align_base = dist_base + (IsV18 ? 4u : 1u) * v16::alpha_dist;
    constexpr unsigned capacity = v16::num_lit_models * v16::alpha_lit;
    static_assert(align_base + (IsV18 ? v16::alpha_align : 0u) <= capacity);
    __shared__ uint2 s_codes[capacity];
    const uint2 *const group_codes = work.groups[sb / v16::group_sbs].codes;
    if (control) {
        unsigned base = 0u;
        #pragma unroll
        for (unsigned m = v16::model_ll; m < (IsV18 ? v16::v18_num_models : v16::num_models); ++m) {
            const unsigned alpha = IsV18 ? v16::v18_model_alphabet(m) : v16::model_alphabet(m);
            for (unsigned i = tid; i < alpha; i += stream_warps * 32u)
                s_codes[base + i] = group_codes[m * 256u + i];
            base += alpha;
        }
    } else {
        for (unsigned i = tid; i < capacity; i += stream_warps * 32u)
            s_codes[i] = group_codes[i];
    }
    __syncthreads();
    if (g >= groups) return;

    if (!control) {
        const unsigned num_lits = meta.num_lits;
        const unsigned g0 = (g * num_lits) / lit_groups;
        const unsigned g1 = ((g + 1u) * num_lits) / lit_groups;
        const unsigned gn = g1 - g0;
        const unsigned i0 = g0 + (lane * gn) / 32u;
        const unsigned i1 = g0 + ((lane + 1u) * gn) / 32u;
        const unsigned lane_len = i1 - i0;
        const unsigned common = gn / 32u;

        const byte *const lits = work.sb_lits + size_t(sb) * v16::sb_bytes;

        // Partition this SB's available staging (tile_count * 16 KiB) evenly across lit_groups.
        const unsigned sb_cap = meta.tile_count * fg::max_tile;
        const unsigned group_cap = sb_cap / lit_groups;
        byte *const stage_base = work.lit_stage + size_t(sb) * v16::sb_bytes + size_t(g) * group_cap;
        const uint16_t *const floor_w = reinterpret_cast<const uint16_t *>(stage_base + 128u);
        uint16_t *const end_w = reinterpret_cast<uint16_t *>(stage_base + group_cap);
        uint16_t *out_w = end_w;

        unsigned state = fg::ans16_lower;
        // Lane lengths differ by at most one. Peel the partial ballot so
        // every remaining step has a full warp and a known previous byte.
        const bool use_sub = IsV18 && work.groups[sb / v16::group_sbs].use_sub != 0u;
        bool ok = true;
        unsigned sym = lane_len ? lits[i1 - 1u] : 0u;
        if (gn & 31u) {
            const bool active = lane_len > common;
            const unsigned prev = active && common ? lits[i0 + common - 1u] : 0u;
            const unsigned ctx = common ? v16::lit_ctx(prev, use_sub) : 2u;
            const uint2 code = active ? s_codes[ctx * 256u + sym] : make_uint2(1u, 0u);
            ok = warp_rans16_step(state, code, active, lane, out_w, floor_w);
            if (active) sym = prev;
        }
        #pragma unroll 4
        for (unsigned step = common; ok && step > 1u; --step) {
            const unsigned prev = lits[i0 + step - 2u];
            const uint2 code = s_codes[v16::lit_ctx(prev, use_sub) * 256u + sym];
            ok = warp_rans16_step(state, code, true, lane, out_w, floor_w);
            sym = prev;
        }
        if (ok && common)
            ok = warp_rans16_step(state, s_codes[2u * 256u + sym], true, lane, out_w, floor_w);
        if (ok) {
            byte *const start_ptr = reinterpret_cast<byte *>(out_w) - 128u;
            put32(start_ptr + 4u * lane, state);
            if (lane == 0u) {
                meta.lit_words[g] = unsigned(end_w - out_w);
                meta.lit_stage_off[g] = unsigned(start_ptr - (work.lit_stage + size_t(sb) * v16::sb_bytes));
            }
        } else if (lane == 0u) {
            meta.lit_words[g] = 0xffffffffu;
        }
    } else {
        const unsigned num_seqs = meta.num_seqs;
        const unsigned g0 = (g * num_seqs) / ctrl_groups;
        const unsigned g1 = ((g + 1u) * num_seqs) / ctrl_groups;
        const unsigned gn = g1 - g0;
        const unsigned i0 = g0 + (lane * gn) / 32u;
        const unsigned i1 = g0 + ((lane + 1u) * gn) / 32u;
        const unsigned lane_len = i1 - i0;
        const unsigned max_len = (gn + 31u) / 32u;

        const uint32_t *const seqs = work.sb_seqs +
            size_t(sb) * v16::sb_tiles * Workspace::sequence_stride(IsV18);

        const unsigned sb_cap = meta.tile_count * fg::max_tile;
        const unsigned group_cap = sb_cap / ctrl_groups;
        byte *const stage_base = work.ctrl_stage + size_t(sb) * v16::sb_bytes + size_t(g) * group_cap;
        const uint16_t *const floor_w = reinterpret_cast<const uint16_t *>(stage_base + 128u);
        uint16_t *const end_w = reinterpret_cast<uint16_t *>(stage_base + group_cap);
        uint16_t *out_w = end_w;

        unsigned state = fg::ans16_lower;
        bool ok = true;
        for (int step = int(max_len) - 1; step >= 0; --step) {
            const bool active = unsigned(step) < lane_len;
            const uint32_t seq = active ? seqs[i0 + unsigned(step)] : 0u;
            if constexpr (IsV18) {
                const unsigned ll_s = seq & 255u;
                const unsigned ml_s = (seq >> 8) & 255u;
                const unsigned ds_s = (seq >> 16) & 255u;
                const unsigned al_s = (seq >> 24) & 15u;
                const bool need_al = active && (ds_s >= v16::v18_align_slot_min);
                if (__any_sync(0xffffffffu, need_al)) {
                    if (!warp_rans16_step(
                            state,
                            need_al ? s_codes[align_base + al_s]
                                    : make_uint2(1u, 0u),
                            need_al, lane, out_w, floor_w)) {
                        ok = false;
                        break;
                    }
                }
                const unsigned ds_idx = dist_base + min(ml_s, 3u) * v16::alpha_dist + ds_s;
                const unsigned ml_idx = ml_base + (ll_s != 0u ? v16::alpha_ml : 0u) + ml_s;
                if (!warp_rans16_step(
                        state,
                        active ? s_codes[ds_idx] : make_uint2(1u, 0u),
                        active, lane, out_w, floor_w) ||
                    !warp_rans16_step(
                        state,
                        active ? s_codes[ml_idx] : make_uint2(1u, 0u),
                        active, lane, out_w, floor_w) ||
                    !warp_rans16_step(state, active ? s_codes[ll_s] : make_uint2(1u, 0u),
                                      active, lane, out_w, floor_w)) {
                    ok = false;
                    break;
                }
            } else {
                // LIFO reverse order: Dist -> ML -> LL so forward decode reads LL -> ML -> Dist!
                if (!warp_rans16_step(
                        state,
                        active ? s_codes[dist_base + ((seq >> 16) & 255u)]
                               : make_uint2(1u, 0u),
                        active, lane, out_w, floor_w) ||
                    !warp_rans16_step(
                        state,
                        active ? s_codes[ml_base + ((seq >> 8) & 255u)]
                               : make_uint2(1u, 0u),
                        active, lane, out_w, floor_w) ||
                    !warp_rans16_step(state, active ? s_codes[seq & 255u] : make_uint2(1u, 0u),
                                      active, lane, out_w, floor_w)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            byte *const start_ptr = reinterpret_cast<byte *>(out_w) - 128u;
            put32(start_ptr + 4u * lane, state);
            if (lane == 0u) {
                meta.ctrl_words[g] = unsigned(end_w - out_w);
                meta.ctrl_stage_off[g] = unsigned(start_ptr - (work.ctrl_stage + size_t(sb) * v16::sb_bytes));
            }
        } else if (lane == 0u) {
            meta.ctrl_words[g] = 0xffffffffu;
        }
    }
}

// Step 0 (v17 BCJ): Compute original per-SB Adler-32s and run 64 KiB-parallel exact XZ x86 BCJ forward.
// Works both in-place (src == dst) and out-of-place (device_output: src = d_src, dst = enc.input).
__global__ void prepare_bcj_input_kernel(const byte *src, byte *dst, unsigned size,
                                         unsigned *orig_adler) {
    const unsigned sb = blockIdx.x;
    const unsigned sb_start = sb * v16::sb_bytes;
    if (sb_start >= size) return;
    const unsigned sb_raw = min(v16::sb_bytes, size - sb_start);
    const unsigned tid = threadIdx.x; // 128 threads
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    const byte *s = src + sb_start;

    unsigned a = 0u;
    unsigned long long b = 0ull;
    for (unsigned i = tid; i < sb_raw; i += 128u) {
        const unsigned v = s[i];
        a += v;
        b += static_cast<unsigned long long>(sb_raw - i) * v;
    }
    a = warp_sum(a);
    b = warp_sum(b);
    __shared__ unsigned sa[4];
    __shared__ unsigned long long sb_w[4];
    if (lane == 0u) { sa[warp] = a; sb_w[warp] = b; }
    __syncthreads();
    if (tid == 0u) {
        const unsigned tot_a = (1u + sa[0] + sa[1] + sa[2] + sa[3]) % 65521u;
        const unsigned tot_b = unsigned((static_cast<unsigned long long>(sb_raw) +
                                         sb_w[0] + sb_w[1] + sb_w[2] + sb_w[3]) % 65521ull);
        orig_adler[sb] = (tot_b << 16) | tot_a;
    }

    byte *d = dst + sb_start;
    if (src != dst) {
        for (unsigned i = tid; i < sb_raw; i += 128u) d[i] = s[i];
    }
    __syncthreads();

    if (tid < (v16::sb_bytes / v16::bcj_chunk_bytes)) {
        const unsigned off = tid * v16::bcj_chunk_bytes;
        if (off < sb_raw) {
            const unsigned clen = min(v16::bcj_chunk_bytes, sb_raw - off);
            v16::bcj_x86_chunk(d + off, clen, sb_start + off, true);
        }
    }
}

// Step 5: Decide v16/v18 vs verbatim per super-block and group, write final record lengths!
// Grid: num_groups blocks, 1 thread per block (<= 16 blocks, tiny!).
template<bool IsV18 = false>
__global__ void select_and_size_kernel(unsigned num_sb, Workspace work, unsigned *lengths,
                                       bool use_bcj) {
    const unsigned grp = blockIdx.x;
    const unsigned sb0 = grp * v16::group_sbs;
    const unsigned sb1 = min(num_sb, sb0 + v16::group_sbs);
    auto &G = work.groups[grp];

    auto make_raw_bcj_sb = [&](SBMeta &M) {
        M.use_v16 = 1u;
        M.use_sub = 0u;
        M.num_lits = M.raw_bytes;
        M.num_seqs = 0u;
        M.extra_bytes = 0u;
        M.lit_groups = 0u;
        M.ctrl_groups = 0u;
        for (unsigned t = 0u; t < M.tile_count; ++t) {
            const unsigned traw = min(v16::wire_tile_bytes, M.raw_bytes - t * v16::wire_tile_bytes);
            M.t_seqs[t] = 0u;
            M.t_lits[t] = uint16_t(traw);
            M.t_extra_off[t] = 0u;
        }
        M.payload_bytes = v16::sb_header_bytes + M.tile_count * v16::tile_dir_bytes + M.raw_bytes;
    };

    unsigned saving = 0u;
    unsigned first_sel = 99u, last_sel = 0u;
    for (unsigned sb = sb0; sb < sb1; ++sb) {
        auto &M = work.sbs[sb];
        M.use_v16 = 0u;
        M.install_tables = 0u;
        M.use_sub = IsV18 ? G.use_sub : 0u;

        // The preceding grid has finished every active group. Never inspect
        // inactive slots or use overflow sentinels in size arithmetic.
        bool lit_ok = true, ctrl_valid = true;
        for (unsigned g = 0u; g < M.lit_groups; ++g)
            if (M.lit_words[g] == 0xffffffffu) lit_ok = false;
        for (unsigned g = 0u; g < M.ctrl_groups; ++g)
            if (M.ctrl_words[g] == 0xffffffffu) ctrl_valid = false;

        // Check literal size: allow fallback to raw literals if rANS literals didn't shrink them.
        unsigned lit_bytes = M.num_lits;
        if (M.lit_groups > 0u && lit_ok) {
            unsigned coded = 4u * M.lit_groups;
            for (unsigned g = 0u; g < M.lit_groups; ++g) coded += 128u + 2u * M.lit_words[g];
            if (coded < lit_bytes) {
                lit_bytes = coded;
            } else {
                M.lit_groups = 0u; // verbatim literals cheaper
            }
        } else {
            M.lit_groups = 0u;
        }

        unsigned ctrl_bytes = 0u;
        if (ctrl_valid && M.ctrl_groups > 0u) {
            ctrl_bytes = 4u * M.ctrl_groups;
            for (unsigned g = 0u; g < M.ctrl_groups; ++g) ctrl_bytes += 128u + 2u * M.ctrl_words[g];
        }

        const unsigned body = v16::sb_header_bytes + M.tile_count * v16::tile_dir_bytes +
                              lit_bytes + ctrl_bytes + M.extra_bytes;
        if (ctrl_valid && body < M.raw_bytes) {
            M.payload_bytes = body;
            M.use_v16 = 1u;
            saving += (M.raw_bytes - body);
            if (first_sel == 99u) first_sel = sb;
            last_sel = sb;
        } else if (use_bcj) {
            make_raw_bcj_sb(M);
        } else {
            M.payload_bytes = M.raw_bytes;
        }
    }

    if (use_bcj) {
        const unsigned span = sb1 - sb0;
        if (first_sel != 99u && G.header_bytes < saving) {
            G.header[0] = byte(span);
        } else {
            for (unsigned sb = sb0; sb < sb1; ++sb) make_raw_bcj_sb(work.sbs[sb]);
            // Minimal valid 1-model constant table (keeps raw-literal BCJ SB well under compress bound).
            G.header[0] = byte(span);
            if constexpr (IsV18) {
                G.header[1] = 1u; G.header[2] = 0u; // present = model 0
                G.header[3] = 0u; G.header[4] = 0u; // sparse list
                G.header[5] = 0u;                   // 1 symbol
                G.header[6] = 0u;                   // sym = 0
                G.header[7] = 0x80u;                // varint(4096) low byte
                G.header[8] = 0x20u;                // varint(4096) high byte
                G.header_bytes = 9u;
            } else {
                G.header[1] = 1u;    // present = model 0
                G.header[2] = 0u;    // sparse list
                G.header[3] = 0u;    // 1 symbol
                G.header[4] = 0u;    // sym = 0
                G.header[5] = 0x80u; // varint(4096) low byte (0 | 128)
                G.header[6] = 0x20u; // varint(4096) high byte (32)
                G.header_bytes = 7u;
            }
        }
        work.sbs[sb0].install_tables = 1u;
        work.sbs[sb0].payload_bytes += G.header_bytes;
    } else if (first_sel != 99u && G.header_bytes < saving) {
        const unsigned span = last_sel - first_sel + 1u;
        G.header[0] = byte(span);
        work.sbs[first_sel].install_tables = 1u;
        work.sbs[first_sel].payload_bytes += G.header_bytes;
    } else {
        for (unsigned sb = sb0; sb < sb1; ++sb) {
            work.sbs[sb].use_v16 = 0u;
            work.sbs[sb].payload_bytes = work.sbs[sb].raw_bytes;
        }
    }

    for (unsigned sb = sb0; sb < sb1; ++sb) {
        lengths[sb] = fg::record + work.sbs[sb].payload_bytes;
    }
}

// Step 6: Pack all super-blocks into final archive buffer (1 CTA = 512 threads per super-block)!
template<bool device_output, bool IsV18 = false>
__global__ void pack_v16_kernel(const byte *input, unsigned num_sb, Workspace work,
                                const unsigned *offsets, byte *packed, const size_t *archive_cursor,
                                bool use_bcj, const unsigned *orig_adler) {
    const unsigned sb = blockIdx.x;
    if (sb >= num_sb) return;
    const unsigned tid = threadIdx.x;
    const auto &M = work.sbs[sb];
    const auto &G = work.groups[sb / v16::group_sbs];
    const size_t base = (device_output && archive_cursor ? *archive_cursor : size_t(0)) + offsets[sb];
    byte *out = packed + base;

    const unsigned link_bit = (sb > 0u) ? fg::linked_flag : 0u;
    if (!M.use_v16) {
        // Verbatim super-block preserves linked history across the batch when sb > 0.
        if (tid == 0u) {
            put32(out, M.raw_bytes);
            put32(out + 4, M.raw_bytes | link_bit);
            put32(out + 8, M.adler);
        }
        const byte *src = input + size_t(sb) * v16::sb_bytes;
        copy_stream_bytes(out + fg::record, src, M.raw_bytes, tid, 512u);
        return;
    }

    unsigned flags = fg::shared_rans_flag | link_bit |
                     (M.install_tables ? fg::shared_rans_install_flag : 0u);
    if (tid == 0u) {
        put32(out, M.raw_bytes);
        put32(out + 4, M.payload_bytes | flags);
        put32(out + 8, use_bcj ? orig_adler[sb] : M.adler);
    }
    byte *cur = out + fg::record;
    if (M.install_tables) {
        copy_stream_bytes(cur, G.header, G.header_bytes, tid, 512u);
        cur += G.header_bytes;
    }
    if (tid == 0u) {
        put32(cur, M.num_lits);
        put32(cur + 4, M.num_seqs);
        put32(cur + 8, M.extra_bytes);
        cur[12] = byte(M.tile_count);
        cur[13] = byte(M.lit_groups);
        cur[14] = byte(M.ctrl_groups);
        cur[15] = byte((use_bcj ? v16::sb_flag_bcj_x86 : 0u) |
                       (IsV18 ? (v16::sb_flag_ml3 | v16::sb_flag_v18_seq) : 0u) |
                       (IsV18 && M.use_sub ? v16::sb_flag_sub_rep0 : 0u));
        byte *td = cur + v16::sb_header_bytes;
        for (unsigned t = 0u; t < M.tile_count; ++t) {
            put16(td, M.t_seqs[t]);
            put16(td + 2, M.t_lits[t]);
            put32(td + 4, M.t_extra_off[t]);
            td += v16::tile_dir_bytes;
        }
    }
    cur += v16::sb_header_bytes + M.tile_count * v16::tile_dir_bytes;

    // Copy literal stream.
    if (M.lit_groups == 0u) {
        const byte *sl = (M.num_seqs == 0u && M.num_lits == M.raw_bytes)
            ? (input + size_t(sb) * v16::sb_bytes)
            : (work.sb_lits + size_t(sb) * v16::sb_bytes);
        copy_stream_bytes(cur, sl, M.num_lits, tid, 512u);
        cur += M.num_lits;
    } else {
        if (tid < M.lit_groups) put32(cur + 4u * tid, M.lit_words[tid]);
        cur += 4u * M.lit_groups;
        const byte *st_base = work.lit_stage + size_t(sb) * v16::sb_bytes;
        for (unsigned g = 0u; g < M.lit_groups; ++g) {
            const unsigned g_bytes = 128u + 2u * M.lit_words[g];
            const byte *src_g = st_base + M.lit_stage_off[g];
            copy_stream_bytes(cur, src_g, g_bytes, tid, 512u);
            cur += g_bytes;
        }
    }

    // Copy control stream.
    if (M.ctrl_groups > 0u) {
        if (tid < M.ctrl_groups) put32(cur + 4u * tid, M.ctrl_words[tid]);
        cur += 4u * M.ctrl_groups;
        const byte *st_base = work.ctrl_stage + size_t(sb) * v16::sb_bytes;
        for (unsigned g = 0u; g < M.ctrl_groups; ++g) {
            const unsigned g_bytes = 128u + 2u * M.ctrl_words[g];
            const byte *src_g = st_base + M.ctrl_stage_off[g];
            copy_stream_bytes(cur, src_g, g_bytes, tid, 512u);
            cur += g_bytes;
        }
    }

    // Copy packed extra bytes.
    const byte *se = work.sb_extra + size_t(sb) * v16::sb_bytes;
    copy_stream_bytes(cur, se, M.extra_bytes, tid, 512u);
}

} // namespace v16_enc
