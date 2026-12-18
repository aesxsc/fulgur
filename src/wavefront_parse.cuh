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

#include "cover_parse.cuh"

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
