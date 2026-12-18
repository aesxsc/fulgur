// Select periodic column models or direct rANS, then encode periodic streams
// with warp-parallel rANS and a fused Adler-32 checksum.

namespace sppe {

constexpr unsigned sb_mode_sppe = 3u;
constexpr unsigned max_active_cluster = 24u;
using SppeSBInfo = ae::SppeSBInfo;

__device__ __forceinline__ unsigned make_fast_recip(unsigned d) {
    return (d <= 1u) ? 0u : unsigned(((1ull << 32) + d - 1u) / d);
}

__device__ __forceinline__ void fast_divmod(unsigned idx, unsigned d, unsigned recip,
                                            unsigned &q, unsigned &rem) {
    if (d == 1u) {
        q = idx;
        rem = 0u;
        return;
    }
    q = __umulhi(idx, recip);
    rem = idx - q * d;
    if (rem >= d) {
        ++q;
        rem -= d;
    }
}

__device__ __forceinline__ float chi2_merge_cost(const unsigned *a, const unsigned *b,
                                                 unsigned na, unsigned nb) {
    // Fast log-free weighted symmetric chi-squared divergence (2nd-order equivalent to JS merge cost).
    const float fa = float(na), fb = float(nb);
    const float inv_a = 1.0f / fa, inv_b = 1.0f / fb;
    const float w = (fa * fb) / (fa + fb);
    float sum = 0.0f;
    for (unsigned i = 0u; i < 32u; ++i) {
        const float pa = float(a[i]) * inv_a;
        const float pb = float(b[i]) * inv_b;
        const float s = pa + pb;
        if (s > 0.0f) {
            const float d = pa - pb;
            sum += (d * d) / s;
        }
    }
    return w * sum;
}

enum V8ModelRow {
    raw_all, raw_even, raw_odd, raw_0, raw_1, raw_2, raw_3,
    delta2_even, delta2_odd, delta4_0, delta4_1, delta4_2, delta4_3,
    xor4_0, xor4_1, xor4_2, xor4_3, delta1_all,
    rgb_0, rgb_1, rgb_2, v8_model_rows
};

struct V8WarpEstimate {
    float bits;
    unsigned distinct;
};

__device__ __forceinline__ void write_v8_warp_estimate(unsigned count, unsigned samples,
                                                       V8WarpEstimate *partials) {
    float bits = ae::term_entropy(count, float(samples));
    for (int stride = 16; stride; stride >>= 1)
        bits += __shfl_down_sync(0xffffffffu, bits, stride);
    const unsigned distinct = warp_sum(unsigned(count != 0u));
    if ((threadIdx.x & 31u) == 0u) partials[threadIdx.x >> 5] = {bits, distinct};
}

__device__ __forceinline__ float finish_v8_estimate(const V8WarpEstimate *partials,
                                                     bool sampled, float scale) {
    unsigned distinct = 0u;
    for (unsigned i = 0; i < 8u; ++i) distinct += partials[i].distinct;
    if (!distinct) return 0.0f;
    // Preserve the previous floating-point tree across the eight warp sums.
    const float even = (partials[0].bits + partials[4].bits) +
                       (partials[2].bits + partials[6].bits);
    const float odd = (partials[1].bits + partials[5].bits) +
                      (partials[3].bits + partials[7].bits);
    float bits = even + odd;
    if (sampled && distinct > 1u) bits += float(distinct - 1u) / (2.0f * 0.69314718f);
    bits *= scale;
    const float table_bytes = (distinct <= 1u) ? 2.0f :
                              float(1u + min(260u, 32u + distinct + (distinct >> 3)));
    return bits * 0.125f + table_bytes;
}

__global__ __launch_bounds__(256, 2)
void sppe_prep(const byte *input, unsigned size, unsigned num_tiles,
               const unsigned *tile_m8, const unsigned *tile_hot,
               ae::FastSBInfo *sb_info, SppeSBInfo *sppe_info,
               unsigned *any_direct,
               ae::FastRecordDesc *rec_desc, unsigned *records,
               byte *entropy_out,
               uint16_t *sb_freq, uint16_t *sb_start, unsigned *sb_recip) {
    const unsigned sb = blockIdx.x;
    const unsigned sb_start_off = sb * superblock_size;
    if (sb_start_off >= size) return;
    const unsigned sb_raw = min(superblock_size, size - sb_start_off);
    const unsigned t0 = sb * superblock_tiles;
    const unsigned t1 = min(num_tiles, t0 + superblock_tiles);
    const unsigned t = threadIdx.x; // 256 threads
    const byte *const src = input + sb_start_off;
    const unsigned L = ae::select_par_groups(sb_raw);

    // Each phase reuses the same shared scratch space.
    __shared__ union {
        struct {
            alignas(4) byte win[1284];
            float coinc[256];
            float harm[256];
        } lag;
        struct {
            unsigned d4[4][256];
            unsigned x4[4][256];
            unsigned d2[2][256];
            unsigned d1[256];
            V8WarpEstimate partials[v8_model_rows][8];
            float estimates[v8_model_rows];
        } v8s;
        struct {
            unsigned nib[sppe_max_period][16]; // 16 KiB: packed 2x16-bit counts (R <= 256 << 65535!)
            unsigned eq_cnt[sppe_max_period];  // 1 KiB
            byte is_bypass[sppe_max_period];   // 256 B
            byte act_j[sppe_max_period];       // 256 B
        } sk;
        unsigned rep[8][256];                  // 8 KiB (P=1 & v8 fallback)
        unsigned rep_m[28][256];               // 28 KiB (8 copies for M<=3, 4 copies for M<=7!)
    } sh;

    __shared__ union {
        struct {
            unsigned ch[max_active_cluster][32];                 // 3 KiB
            unsigned ccnt[max_active_cluster];                   // 96 B
            float cost[max_active_cluster * max_active_cluster]; // 2.3 KiB
        } cl;
        unsigned hist[sppe_max_models][256];                     // 7 KiB
    } work;

    __shared__ unsigned s_freq[256], uw[8], s_best_idx;
    __shared__ float sw[8];
    __shared__ unsigned s_mode, s_v8_tr, s_v8_models, s_hot_count, s_hot_m8;
    __shared__ float s_v8_est, s_det_coinc;
    __shared__ unsigned s_det_p, s_best_sppe_p, s_best_sppe_tr, s_best_sppe_m;
    __shared__ float s_best_sppe_est;
    __shared__ byte s_pos_map[sppe_max_period];
    __shared__ byte s_cand_map[sppe_max_period];
    __shared__ byte s_cl_assign[sppe_max_period];
    __shared__ unsigned s_cl_active[max_active_cluster];
    __shared__ unsigned s_cl_count, s_merge_best_idx;
    __shared__ byte s_model_remap[sppe_max_models + 1u];
    __shared__ unsigned s_coded_j[sppe_max_period], s_coded_m[sppe_max_period];

    if (t == 0u) {
        unsigned hc = 0u, hm8 = 0u;
        for (unsigned tile = t0; tile < t1; ++tile) {
            if (tile_hot[tile]) {
                ++hc;
                hm8 += tile_m8[tile];
            }
        }
        s_hot_count = hc;
        s_hot_m8 = hm8;
    }
    __syncthreads();

    if (sb_raw < 128u) {
        if (t == 0u) {
            sb_info[sb] = {ae::sb_mode_verbatim, 0u, 1u, L, 0u, s_hot_count};
            rec_desc[t0] = {sb_start_off, sb_raw, sb_raw, 0u};
            records[t0] = sb_raw + record;
            for (unsigned tile = t0 + 1u; tile < t1; ++tile) {
                rec_desc[tile] = {0u, 0u, 0u, 0u};
                records[tile] = 0u;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 1: 3-us content-agnostic lag-coincidence period detection (P in 1..256).
    // -------------------------------------------------------------------------
    if (sb_raw >= 2048u) {
        constexpr unsigned win_len = 1024u;
        constexpr unsigned span = win_len + sppe_max_period; // 1280
        const unsigned num_w = min(4u, sb_raw / span);
        unsigned my_eq = 0u;
        const unsigned d = t + 1u;
        for (unsigned w = 0u; w < num_w; ++w) {
            const unsigned st = (num_w > 1u) ? ((w * (sb_raw - span)) / (num_w - 1u)) : 0u;
            for (unsigned idx = t; idx < span; idx += 256u) {
                sh.lag.win[idx] = src[st + idx];
            }
            if (t < 4u) sh.lag.win[span + t] = 0u;
            __syncthreads();
            const unsigned d_word = d >> 2;
            const unsigned d_shift = (d & 3u) * 8u;
            const auto *const win32 = reinterpret_cast<const unsigned *>(sh.lag.win);
            unsigned prev_b = win32[d_word];
            for (unsigned iw = 0u; iw < (win_len >> 2); ++iw) {
                const unsigned a = win32[iw];
                const unsigned next_b = win32[iw + d_word + 1u];
                const unsigned b = __funnelshift_r(prev_b, next_b, d_shift);
                prev_b = next_b;
                my_eq += ae::eq_bytes_u32(a, b);
            }
            __syncthreads();
        }
        const float tot_pairs = float(num_w * win_len);
        const float c_val = float(my_eq) / tot_pairs;
        sh.lag.coinc[t] = c_val;
        __syncthreads();

        const float mean0 = ae::block_sum_f(c_val, sw) * (1.0f / 256.0f);
        const float diff0 = c_val - mean0;
        const float var0 = ae::block_sum_f(diff0 * diff0, sw) * (1.0f / 256.0f);
        const float cut = mean0 + 1.5f * sqrtf(var0 + 1e-12f);
        const bool in_base = c_val <= cut;
        const float base_sum = ae::block_sum_f(in_base ? c_val : 0.0f, sw);
        const unsigned base_cnt = ae::block_sum_u(in_base ? 1u : 0u, uw);
        const float base = base_cnt ? (base_sum / float(base_cnt)) : mean0;

        float hsum = 0.0f;
        unsigned hcnt = 0u;
        for (unsigned m = d; m <= sppe_max_period; m += d) {
            hsum += sh.lag.coinc[m - 1u];
            ++hcnt;
        }
        sh.lag.harm[t] = hsum / float(hcnt);
        __syncthreads();

        if (t == 0u) {
            const float eff_b = fmaxf(base, 1.0f / 256.0f);
            const float sigma = sqrtf(eff_b * (1.0f - fminf(eff_b, 0.99f)) / tot_pairs);
            // Cap period to v16::wppe_max_period (64) for 128-lane warp-parallel periodic rANS.
            float max_lcb = sh.lag.harm[0] - 1.5f * sigma * rsqrtf(float(sppe_max_period));
            unsigned best_p = 1u;
            for (unsigned p = 2u; p <= v16::wppe_max_period; ++p) {
                const unsigned hcnt_p = sppe_max_period / p;
                const float lcb = sh.lag.harm[p - 1u] - 1.5f * sigma * rsqrtf(float(hcnt_p));
                if (lcb > max_lcb) {
                    max_lcb = lcb;
                    best_p = p;
                }
            }
            const float max_exc = sh.lag.harm[best_p - 1u] - base;
            if (max_exc < fmaxf(0.0020f, 4.5f * sigma)) {
                s_det_p = 1u;
                s_det_coinc = base;
            } else {
                const float th72 = base + 0.72f * max_exc;
                unsigned fund = best_p;
                for (unsigned p = 2u; p <= v16::wppe_max_period; ++p) {
                    if (sh.lag.harm[p - 1u] >= th72) {
                        fund = p;
                        break;
                    }
                }
                const float th58 = base + 0.58f * max_exc;
                for (unsigned div = 2u; div < fund; ++div) {
                    if ((fund % div) == 0u && sh.lag.harm[div - 1u] >= th58) {
                        fund = div;
                        break;
                    }
                }
                s_det_p = fund;
                s_det_coinc = sh.lag.coinc[fund - 1u];
            }
        }
    } else if (t == 0u) {
        s_det_p = 1u;
        s_det_coinc = 0.0f;
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Phase 2: Fast classic v8 transform sampling (1/16 on >= 64 KiB, 1/4 on 16K).
    // -------------------------------------------------------------------------
    for (unsigned k = 0u; k < 4u; ++k) {
        work.hist[k][t] = 0u;
        sh.v8s.d4[k][t] = 0u;
        sh.v8s.x4[k][t] = 0u;
    }
    work.hist[4][t] = 0u; work.hist[5][t] = 0u; work.hist[6][t] = 0u;
    sh.v8s.d2[0][t] = 0u; sh.v8s.d2[1][t] = 0u; sh.v8s.d1[t] = 0u;
    __syncthreads();

    const unsigned stride_step = (sb_raw >= 65536u) ? 64u : (sb_raw >= 16384u) ? 16u : 4u;
    const bool v8_sampled = stride_step > 4u;
    const auto *const src32 = reinterpret_cast<const unsigned *>(src);
    for (unsigned pos = 4u + t * stride_step; pos + 4u <= sb_raw; pos += 256u * stride_step) {
        const unsigned widx = pos >> 2;
        const unsigned prev = src32[widx - 1u];
        const unsigned cur = src32[widx];
        const byte p0 = byte(prev), p1 = byte(prev >> 8), p2 = byte(prev >> 16), p3 = byte(prev >> 24);
        const byte c0 = byte(cur), c1 = byte(cur >> 8), c2 = byte(cur >> 16), c3 = byte(cur >> 24);
        atomicAdd(&work.hist[0][c0], 1u);
        atomicAdd(&work.hist[1][c1], 1u);
        atomicAdd(&work.hist[2][c2], 1u);
        atomicAdd(&work.hist[3][c3], 1u);
        atomicAdd(&sh.v8s.d4[0][byte(c0 - p0)], 1u);
        atomicAdd(&sh.v8s.d4[1][byte(c1 - p1)], 1u);
        atomicAdd(&sh.v8s.d4[2][byte(c2 - p2)], 1u);
        atomicAdd(&sh.v8s.d4[3][byte(c3 - p3)], 1u);
        atomicAdd(&sh.v8s.x4[0][c0 ^ p0], 1u);
        atomicAdd(&sh.v8s.x4[1][c1 ^ p1], 1u);
        atomicAdd(&sh.v8s.x4[2][c2 ^ p2], 1u);
        atomicAdd(&sh.v8s.x4[3][c3 ^ p3], 1u);
        atomicAdd(&sh.v8s.d2[0][byte(c0 - p2)], 1u);
        atomicAdd(&sh.v8s.d2[1][byte(c1 - p3)], 1u);
        atomicAdd(&sh.v8s.d2[0][byte(c2 - c0)], 1u);
        atomicAdd(&sh.v8s.d2[1][byte(c3 - c1)], 1u);
        atomicAdd(&sh.v8s.d1[byte(c0 - p3)], 1u);
        atomicAdd(&sh.v8s.d1[byte(c1 - c0)], 1u);
        atomicAdd(&sh.v8s.d1[byte(c2 - c1)], 1u);
        atomicAdd(&sh.v8s.d1[byte(c3 - c2)], 1u);
    }
    const unsigned full_rgb = (sb_raw / 3u) * 3u;
    const unsigned rgb_step = (sb_raw >= 65536u) ? 48u : (sb_raw >= 16384u) ? 12u : 3u;
    for (unsigned pos = 3u + t * rgb_step; pos + 3u <= full_rgb; pos += 256u * rgb_step) {
        const unsigned pR = src[pos - 3u], pG = src[pos - 2u], pB = src[pos - 1u];
        const unsigned cR = src[pos],      cG = src[pos + 1u], cB = src[pos + 2u];
        atomicAdd(&work.hist[4][byte((cR - cG) - (pR - pG))], 1u);
        atomicAdd(&work.hist[5][byte(cG - pG)], 1u);
        atomicAdd(&work.hist[6][byte((cB - cG) - (pB - pG))], 1u);
    }
    __syncthreads();

    const float lane_ovh = float(1u + L * 130u);
    const unsigned sample_tuples = (sb_raw >= 8u) ? ((sb_raw - 8u) / stride_step + 1u) : 1u;
    const unsigned rgb_tuples = (full_rgb >= 6u) ? ((full_rgb - 6u) / rgb_step + 1u) : 1u;
    const float scale_1 = float(sb_raw) / float(max(1u, sample_tuples * 4u));
    const float scale_2 = float(sb_raw / 2u) / float(max(1u, sample_tuples * 2u));
    const float scale_3 = float(sb_raw / 3u) / float(max(1u, rgb_tuples));
    const float scale_4 = float(sb_raw / 4u) / float(max(1u, sample_tuples));

    const unsigned r0 = work.hist[0][t], r1 = work.hist[1][t];
    const unsigned r2 = work.hist[2][t], r3 = work.hist[3][t];
    auto &legacy = sh.v8s;
    write_v8_warp_estimate(r0 + r1 + r2 + r3, sample_tuples * 4u, legacy.partials[raw_all]);
    write_v8_warp_estimate(r0 + r2, sample_tuples * 2u, legacy.partials[raw_even]);
    write_v8_warp_estimate(r1 + r3, sample_tuples * 2u, legacy.partials[raw_odd]);
    for (unsigned k = 0; k < 4u; ++k) {
        write_v8_warp_estimate(work.hist[k][t], sample_tuples, legacy.partials[raw_0 + k]);
        write_v8_warp_estimate(legacy.d4[k][t], sample_tuples, legacy.partials[delta4_0 + k]);
        write_v8_warp_estimate(legacy.x4[k][t], sample_tuples, legacy.partials[xor4_0 + k]);
    }
    write_v8_warp_estimate(legacy.d2[0][t], sample_tuples * 2u, legacy.partials[delta2_even]);
    write_v8_warp_estimate(legacy.d2[1][t], sample_tuples * 2u, legacy.partials[delta2_odd]);
    write_v8_warp_estimate(legacy.d1[t], sample_tuples * 4u, legacy.partials[delta1_all]);
    write_v8_warp_estimate(work.hist[4][t], rgb_tuples, legacy.partials[rgb_0]);
    write_v8_warp_estimate(work.hist[5][t], rgb_tuples, legacy.partials[rgb_1]);
    write_v8_warp_estimate(work.hist[6][t], rgb_tuples, legacy.partials[rgb_2]);
    __syncthreads();
    if (t < v8_model_rows) {
        float scale = scale_4;
        if (t == raw_all || t == delta1_all) scale = scale_1;
        else if (t == raw_even || t == raw_odd || t == delta2_even || t == delta2_odd) scale = scale_2;
        else if (t >= rgb_0) scale = scale_3;
        legacy.estimates[t] = finish_v8_estimate(legacy.partials[t], v8_sampled, scale);
    }
    __syncthreads();
    if (t == 0u) {
        const auto &e = legacy.estimates;
        const float est0_body = e[raw_all];
        const float est0 = est0_body + lane_ovh;
        const float ests[] = {
            est0,
            e[raw_even] + e[raw_odd] + lane_ovh,
            e[raw_0] + e[raw_1] + e[raw_2] + e[raw_3] + lane_ovh,
            e[delta2_even] + e[delta2_odd] + lane_ovh,
            e[delta4_0] + e[delta4_1] + e[delta4_2] + e[delta4_3] + lane_ovh,
            e[xor4_0] + e[xor4_1] + e[xor4_2] + e[xor4_3] + lane_ovh,
            e[delta1_all] + lane_ovh,
            e[rgb_0] + e[rgb_1] + e[rgb_2] + lane_ovh
        };
        unsigned best_t = 0u;
        float best_est = est0;
        const unsigned max_tr = (full_rgb >= 6u) ? 8u : 7u;
        for (unsigned k = 1u; k < max_tr; ++k) {
            if (ests[k] + 8.0f < best_est) {
                best_est = ests[k];
                best_t = k;
            }
        }
        s_v8_est = best_est;
        s_v8_tr = best_t;
        s_v8_models = (best_t == 0u || best_t == 6u) ? 1u
                    : (best_t == 1u || best_t == 3u) ? 2u
                    : (best_t == 7u) ? 3u : 4u;

        // Baseline P=1 raw Huffman-11 estimate (accounts for 129B Huff11 table vs ~350B v8 table).
        const float o0_huff_est = est0_body + float(sb_raw) * (0.025f / 8.0f) - 140.0f;
        s_best_sppe_est = o0_huff_est;
        s_best_sppe_p = 1u;
        s_best_sppe_tr = 0u;
        s_best_sppe_m = 1u;
        s_pos_map[0] = 1u;
    }
    __syncthreads();

    // -------------------------------------------------------------------------
    // Phase 3: Coalesced 256-Thread SPPE Sketch + Exact Chi2 Bypass + Warp-Parallel Clustering
    // -------------------------------------------------------------------------
    const unsigned det_p = s_det_p;
    if (det_p > 1u && det_p <= v16::wppe_max_period && sb_raw >= det_p * 32u) {
        const bool try_delta = (det_p <= v16::wppe_max_period && sb_raw >= det_p * 33u && s_det_coinc >= 0.04f);
        const unsigned num_tr_cands = try_delta ? 2u : 1u;
        const unsigned target_k = v16::wppe_max_models;
        const unsigned recip_det_p = make_fast_recip(det_p);
        const unsigned warp = t >> 5;
        const unsigned lane = t & 31u;

        for (unsigned cand_tr = 0u; cand_tr < num_tr_cands; ++cand_tr) {
            const unsigned prefix = cand_tr ? det_p : 0u;
            const unsigned rows_tot = (sb_raw - prefix) / det_p;
            // R <= 256 for P <= 48 (sharp chi^2 power on P=34!), R >= 64 for large P (all coalesced!).
            const unsigned max_samp = min(256u, min(rows_tot, max(64u, 8704u / det_p)));
            const unsigned row_step = max(1u, rows_tot / max_samp);
            const unsigned R = min(max_samp, (rows_tot + row_step - 1u) / row_step);

            for (unsigned idx = t; idx < det_p * 16u; idx += 256u) {
                sh.sk.nib[idx >> 4][idx & 15u] = 0u;
            }
            if (t < det_p) sh.sk.eq_cnt[t] = 0u;
            __syncthreads();

            // Row-major 256-thread coalesced sketch accumulation (adjacent threads hit adjacent bytes!).
            const unsigned tot_sk = R * det_p;
            const unsigned step_bytes = row_step * det_p;
            for (unsigned idx = t; idx < tot_sk; idx += 256u) {
                unsigned ri, j;
                fast_divmod(idx, det_p, recip_det_p, ri, j);
                const unsigned pos = prefix + ri * step_bytes + j;
                byte v = src[pos];
                if (cand_tr == 1u) v = byte(v - src[pos - det_p]);
                const unsigned hi = v >> 4;
                const unsigned lo = v & 15u;
                atomicAdd(&sh.sk.nib[j][hi >> 1], (hi & 1u) ? 0x10000u : 1u);
                atomicAdd(&sh.sk.nib[j][8u + (lo >> 1)], (lo & 1u) ? 0x10000u : 1u);
                if (ri >= 1u) {
                    const unsigned pos_prev = pos - step_bytes;
                    byte vp = src[pos_prev];
                    if (cand_tr == 1u) vp = byte(vp - src[pos_prev - det_p]);
                    if (v == vp) atomicAdd(&sh.sk.eq_cnt[j], 1u);
                }
            }
            __syncthreads();

            // Exact R-independent Pearson chi^2(df=30) + lag-coincidence uniform BYPASS classifier!
            if (t < det_p) {
                const unsigned j = t;
                unsigned sum_sq = 0u;
                for (unsigned k = 0u; k < 16u; ++k) {
                    const unsigned pk = sh.sk.nib[j][k];
                    const unsigned c0 = pk & 0xffffu;
                    const unsigned c1 = pk >> 16;
                    sum_sq += c0 * c0 + c1 * c1;
                }
                const float chi2 = (16.0f / float(R)) * float(sum_sq) - float(2u * R);
                const float rj = (R > 1u) ? (float(sh.sk.eq_cnt[j]) / float(R - 1u)) : 0.0f;
                const float r_lim = (1.0f / 256.0f) +
                                    2.5f * sqrtf((1.0f / 256.0f) / float(max(1u, R - 1u)));
                // Under uniform null: E[chi2]=30, Std=7.75 (97.2% <= 46.5). On P=34 (H=7.68, R=256): E[chi2]=108.
                constexpr float chi2_lim = 46.5f;
                sh.sk.is_bypass[j] = (rj <= r_lim && chi2 <= chi2_lim) ? 1u : 0u;
            }
            __syncthreads();

            if (t == 0u) {
                unsigned na = 0u;
                for (unsigned j = 0u; j < det_p; ++j) {
                    if (sh.sk.is_bypass[j]) {
                        s_cand_map[j] = 0u;
                        s_cl_assign[j] = 255u;
                    } else {
                        sh.sk.act_j[na++] = byte(j);
                    }
                }
                s_best_idx = na;
                s_cl_count = 0u;
            }
            __syncthreads();

            const unsigned n_act_raw = s_best_idx;
            if (n_act_raw == 0u) continue;

            // 8-warp parallel chi2 leader clustering (zero serial bottlenecks even at P=256!).
            // Under identical distribution, chi2_merge_cost ~ 0.5*chi2(df=30) (mean=15, std=3.87).
            constexpr float leader_chi2_lim = 26.0f;
            const float inv_a = 1.0f / float(2u * R);
            const float fa = float(2u * R);

            for (unsigned ai = 0u; ai < n_act_raw; ++ai) {
                const unsigned j = sh.sk.act_j[ai];
                if (ai == 0u) {
                    if (t < 32u) {
                        const unsigned pk = sh.sk.nib[j][t >> 1];
                        work.cl.ch[0][t] = (t & 1u) ? (pk >> 16) : (pk & 0xffffu);
                    }
                    if (t == 0u) {
                        work.cl.ccnt[0] = 2u * R;
                        s_cl_active[0] = 1u;
                        s_cl_assign[j] = 0u;
                        s_cl_count = 1u;
                    }
                    __syncthreads();
                    continue;
                }
                const unsigned cur_n = s_cl_count;

                const unsigned pk = sh.sk.nib[j][lane >> 1];
                const unsigned a_val = (lane & 1u) ? (pk >> 16) : (pk & 0xffffu);
                const float pa = float(a_val) * inv_a;

                float my_best_d = 1e30f;
                unsigned my_best_c = 0u;
                for (unsigned c = warp; c < cur_n; c += 8u) {
                    const float fb = float(work.cl.ccnt[c]);
                    const float pb = float(work.cl.ch[c][lane]) / fb;
                    const float s = pa + pb;
                    const float diff = pa - pb;
                    float term = (s > 0.0f) ? ((diff * diff) / s) : 0.0f;
                    #pragma unroll
                    for (int st = 16; st; st >>= 1)
                        term += __shfl_down_sync(0xffffffffu, term, st);
                    const float dist = ((fa * fb) / (fa + fb)) * term;
                    if (lane == 0u && dist < my_best_d) {
                        my_best_d = dist;
                        my_best_c = c;
                    }
                }
                if (lane == 0u) {
                    sw[warp] = my_best_d;
                    uw[warp] = my_best_c;
                }
                __syncthreads();

                if (t == 0u) {
                    float bd = sw[0];
                    unsigned bc = uw[0];
                    const unsigned nw = min(8u, cur_n);
                    for (unsigned w = 1u; w < nw; ++w) {
                        if (sw[w] < bd || (sw[w] == bd && uw[w] < bc)) {
                            bd = sw[w];
                            bc = uw[w];
                        }
                    }
                    if (bd <= leader_chi2_lim || cur_n >= max_active_cluster) {
                        s_merge_best_idx = bc;
                        s_cl_assign[j] = byte(bc);
                        work.cl.ccnt[bc] += 2u * R;
                    } else {
                        s_merge_best_idx = cur_n | 0x80000000u;
                        s_cl_assign[j] = byte(cur_n);
                        s_cl_active[cur_n] = 1u;
                        work.cl.ccnt[cur_n] = 2u * R;
                        s_cl_count = cur_n + 1u;
                    }
                }
                __syncthreads();

                if (t < 32u) {
                    const unsigned cmd = s_merge_best_idx;
                    const unsigned tc = cmd & 0x7fffffffu;
                    if (cmd & 0x80000000u) work.cl.ch[tc][t] = a_val;
                    else work.cl.ch[tc][t] += a_val;
                }
                __syncthreads();
            }

            const unsigned m0 = s_cl_count;
            if (m0 == 0u) continue;

            // Parallel chi2 agglomerative merging with MDL early-merge down to natural cluster count!
            if (m0 > 1u) {
                const float mdl_thresh =
                    15.0f + fminf(18.0f, 900.0f * float(R) / float(max(1u, rows_tot)));
                const unsigned total_pairs = m0 * m0;
                for (unsigned idx = t; idx < total_pairs; idx += 256u) {
                    const unsigned i = idx / m0;
                    const unsigned j = idx - i * m0;
                    if (i < j) {
                        work.cl.cost[idx] = chi2_merge_cost(work.cl.ch[i], work.cl.ch[j],
                                                            work.cl.ccnt[i], work.cl.ccnt[j]);
                    } else {
                        work.cl.cost[idx] = 1e30f;
                    }
                }
                __syncthreads();

                unsigned alive = m0;
                while (alive > 1u) {
                    float my_best = 1e30f;
                    unsigned my_idx = 0u;
                    for (unsigned idx = t; idx < total_pairs; idx += 256u) {
                        const float v = work.cl.cost[idx];
                        if (v < my_best) { my_best = v; my_idx = idx; }
                    }
                    for (int stride = 16; stride; stride >>= 1) {
                        const float ov = __shfl_down_sync(0xffffffffu, my_best, stride);
                        const unsigned oi = __shfl_down_sync(0xffffffffu, my_idx, stride);
                        if (ov < my_best || (ov == my_best && oi < my_idx)) {
                            my_best = ov; my_idx = oi;
                        }
                    }
                    if ((t & 31u) == 0u) { sw[t >> 5] = my_best; uw[t >> 5] = my_idx; }
                    __syncthreads();
                    if (t == 0u) {
                        float bv = sw[0];
                        unsigned bi = uw[0];
                        for (unsigned w = 1u; w < 8u; ++w) {
                            if (sw[w] < bv || (sw[w] == bv && uw[w] < bi)) { bv = sw[w]; bi = uw[w]; }
                        }
                        // Stop merging once <= target_k AND cheapest merge exceeds MDL overhead budget.
                        if (alive <= target_k && bv > mdl_thresh) {
                            s_merge_best_idx = 0xffffffffu;
                        } else {
                            s_merge_best_idx = bi;
                        }
                    }
                    __syncthreads();

                    if (s_merge_best_idx == 0xffffffffu) break;

                    const unsigned mi = s_merge_best_idx / m0;
                    const unsigned mj = s_merge_best_idx - mi * m0;
                    if (t < 32u) work.cl.ch[mi][t] += work.cl.ch[mj][t];
                    if (t < det_p && s_cl_assign[t] == byte(mj)) s_cl_assign[t] = byte(mi);
                    if (t == 0u) {
                        work.cl.ccnt[mi] += work.cl.ccnt[mj];
                        s_cl_active[mj] = 0u;
                    }
                    __syncthreads();
                    if (t < m0) {
                        work.cl.cost[mj * m0 + t] = 1e30f;
                        work.cl.cost[t * m0 + mj] = 1e30f;
                        if (s_cl_active[t] && t != mi) {
                            const unsigned a = min(t, mi);
                            const unsigned b = max(t, mi);
                            work.cl.cost[a * m0 + b] =
                                chi2_merge_cost(work.cl.ch[a], work.cl.ch[b],
                                                work.cl.ccnt[a], work.cl.ccnt[b]);
                        }
                    }
                    __syncthreads();
                    --alive;
                }
            }

            if (t == 0u) {
                byte remap[max_active_cluster];
                unsigned next_id = 1u;
                for (unsigned i = 0u; i < m0; ++i)
                    remap[i] = s_cl_active[i] ? byte(next_id++) : 0u;
                unsigned nc = 0u, bp = 0u;
                for (unsigned j = 0u; j < det_p; ++j) {
                    const byte cid = s_cl_assign[j];
                    const byte mc = (cid < m0) ? remap[cid] : 0u;
                    s_cand_map[j] = mc;
                    if (mc) { s_coded_j[nc] = j; s_coded_m[nc] = unsigned(mc) - 1u; ++nc; }
                    else ++bp;
                }
                s_cl_count = next_id - 1u;
                s_best_idx = nc; // num active positions
                s_freq[0] = bp;  // bypass cols
            }
            __syncthreads();

            const unsigned m_cand = s_cl_count;
            const unsigned n_act = s_best_idx;
            if (m_cand == 0u || m_cand > v16::wppe_max_models || n_act == 0u) continue;

            for (unsigned m = 0u; m < m_cand; ++m) work.hist[m][t] = 0u;
            __syncthreads();

            // Parallel sampled 256-bin histogram across ALL 256 threads (not just det_p threads)!
            const unsigned tot_s = R * n_act;
            const unsigned recip_na = make_fast_recip(n_act);
            for (unsigned idx = t; idx < tot_s; idx += 256u) {
                unsigned ri, ci;
                fast_divmod(idx, n_act, recip_na, ri, ci);
                const unsigned pos = prefix + (ri * row_step) * det_p + s_coded_j[ci];
                byte v = src[pos];
                if (cand_tr == 1u) v = byte(v - src[pos - det_p]);
                atomicAdd(&work.hist[s_coded_m[ci]][v], 1u);
            }
            __syncthreads();

            const float row_scale = float(rows_tot) / float(R);
            const bool is_samp = rows_tot > R;
            float cand_total = float(prefix + (sb_raw - prefix - rows_tot * det_p) +
                                     s_freq[0] * rows_tot);

            unsigned surviving = 0u;
            for (unsigned m = 0u; m < m_cand; ++m) {
                const unsigned c = work.hist[m][t];
                const unsigned n_samp = ae::block_sum_u(c, uw);
                if (!n_samp) continue;
                const unsigned diff = ae::block_sum_u(c ? 1u : 0u, uw);
                const float raw_n = float(n_samp) * row_scale;
                if (diff == 1u) {
                    cand_total += 2.0f;
                    ++surviving;
                } else {
                    const float est_ent = ae::estimate_model_bytes(c, sw, uw, is_samp, row_scale);
                    const float min_save = fmaxf(64.0f, raw_n * 0.0040f);
                    if (est_ent + min_save >= raw_n) {
                        cand_total += raw_n;
                    } else {
                        cand_total += est_ent;
                        ++surviving;
                    }
                }
            }
            if (t == 0u && surviving > 0u) {
                const bool has_byp_est = (s_freq[0] != 0u);
                const unsigned bits_est = (!has_byp_est && m_cand == 1u) ? 0u
                                        : (has_byp_est && m_cand == 1u) ? 1u
                                        : ((!has_byp_est) || m_cand <= 3u) ? 2u : 4u;
                const float map_ovh = float((bits_est * det_p + 7u) >> 3);
                const unsigned g_est = ae::select_par_groups(rows_tot * n_act);
                cand_total += 2.0f + map_ovh + float(g_est * 130u);
                if (cand_total + 16.0f < s_best_sppe_est) {
                    s_best_sppe_est = cand_total;
                    s_best_sppe_p = det_p;
                    s_best_sppe_tr = cand_tr;
                    s_best_sppe_m = m_cand;
                    for (unsigned j = 0u; j < det_p; ++j) s_pos_map[j] = s_cand_map[j];
                }
            }
            __syncthreads();
        }
    }

    // -------------------------------------------------------------------------
    // Phase 4: Per-superblock route selection (verbatim / local_lz / sppe / v8_rans).
    // -------------------------------------------------------------------------
    if (t == 0u) {
        const float best_v8 = s_v8_est;
        const float best_sp = s_best_sppe_est;
        const float raw_f = float(sb_raw);
        // 128-lane warp-parallel WPPE decodes at ~40-55 GB/s (comparable to direct_rans),
        // so admit WPPE whenever periodic structure beats raw by >= 0.5% and direct_rans by >= 0.4%.
        const bool v8_ok = best_v8 + fmaxf(16.0f, 0.0025f * raw_f) < raw_f;
        const bool sp_ok = (s_best_sppe_p > 1u && s_best_sppe_p <= v16::wppe_max_period) &&
                           best_sp + fmaxf(64.0f, 0.0050f * raw_f) < raw_f &&
                           (!v8_ok || best_sp + 0.0040f * raw_f < best_v8);
        const float best_any = sp_ok ? best_sp : (v8_ok ? best_v8 : raw_f);
        const float savings = raw_f - best_any;
        const bool beats_raw = v8_ok || sp_ok;
        // v7 local LZ splits the superblock into per-tile records. Admit it only
        // when the estimated saving clears the split overhead, a 2% superblock
        // floor, and any competing periodic/direct route by a margin; otherwise
        // mostly-raw batches fragment and lose the GPU host pure-RAW bypass.
        const float local_est = float(s_hot_m8) * 2.0f;
        const float split_ovh = float(t1 - t0 - 1u) * float(record);
        const float local_floor = fmaxf(512.0f, 0.0200f * raw_f);
        const float local_margin = fmaxf(256.0f, 0.0025f * raw_f);
        const bool local_ok = s_hot_count > 0u &&
                              local_est > split_ovh + local_floor &&
                              (!beats_raw || local_est > savings + split_ovh + local_margin);
        if (local_ok) {
            s_mode = ae::sb_mode_local_lz;
        } else if (!beats_raw) {
            s_mode = ae::sb_mode_verbatim;
        } else if (sp_ok) {
            s_mode = sb_mode_sppe;
        } else {
            s_mode = ae::sb_mode_direct_rans;
        }
    }
    __syncthreads();

    if (s_mode == ae::sb_mode_verbatim) {
        if (t == 0u) {
            sb_info[sb] = {ae::sb_mode_verbatim, 0u, 1u, L, 0u, s_hot_count};
            rec_desc[t0] = {sb_start_off, sb_raw, sb_raw, 0u};
            records[t0] = sb_raw + record;
            for (unsigned tile = t0 + 1u; tile < t1; ++tile) {
                rec_desc[tile] = {0u, 0u, 0u, 0u};
                records[tile] = 0u;
            }
        }
        return;
    }
    if (s_mode == ae::sb_mode_local_lz) {
        if (t == 0u) {
            sb_info[sb] = {ae::sb_mode_local_lz, 0u, 1u, L, 0u, s_hot_count};
            for (unsigned tile = t0; tile < t1; ++tile) {
                const unsigned tstart = tile * max_tile;
                const unsigned traw = min(max_tile, size - tstart);
                const bool hot = tile_hot[tile] != 0u;
                rec_desc[tile] = {tstart, traw, traw, hot ? 2u : 0u};
                records[tile] = traw + record;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 5A: Periodic histograms and model selection
    // -------------------------------------------------------------------------
    if (s_mode == sb_mode_sppe) {
        const unsigned P = s_best_sppe_p;
        const unsigned tr = s_best_sppe_tr;
        const unsigned M_init = s_best_sppe_m;
        const unsigned prefix = tr ? P : 0u;
        const unsigned rows = (sb_raw - prefix) / P;
        const unsigned tail = (sb_raw - prefix) - rows * P;

        if (t == 0u) {
            unsigned nc = 0u;
            for (unsigned j = 0u; j < P; ++j) {
                if (s_pos_map[j] != 0u) {
                    s_coded_j[nc] = j;
                    s_coded_m[nc] = unsigned(s_pos_map[j]) - 1u;
                    ++nc;
                }
            }
            s_cl_count = nc;
        }
        for (unsigned m = 0u; m < M_init; ++m) work.hist[m][t] = 0u;
        __syncthreads();

        const unsigned num_active = s_cl_count;
        const unsigned warp = t >> 5;
        const unsigned lane = t & 31u;

        if (P == 1u && tr == 0u) {
            for (unsigned k = 0u; k < 8u; ++k) sh.rep[k][t] = 0u;
            __syncthreads();
            unsigned *const h0 = sh.rep[warp];
            const unsigned words = sb_raw >> 2;
            const unsigned padded_words = (words + 255u) & ~255u;
            for (unsigned w = t; w < padded_words; w += 256u) {
                const bool valid = w < words;
                const unsigned mask = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const unsigned out4 = src32[w];
                    const unsigned leader = unsigned(__ffs(mask) - 1);
                    const unsigned ref = __shfl_sync(mask, out4, leader);
                    if (__all_sync(mask, out4 == ref)) {
                        if (lane == leader) {
                            const unsigned cnt = unsigned(__popc(mask));
                            atomicAdd(&h0[out4 & 255u], cnt);
                            atomicAdd(&h0[(out4 >> 8) & 255u], cnt);
                            atomicAdd(&h0[(out4 >> 16) & 255u], cnt);
                            atomicAdd(&h0[out4 >> 24], cnt);
                        }
                    } else {
                        atomicAdd(&h0[out4 & 255u], 1u);
                        atomicAdd(&h0[(out4 >> 8) & 255u], 1u);
                        atomicAdd(&h0[(out4 >> 16) & 255u], 1u);
                        atomicAdd(&h0[out4 >> 24], 1u);
                    }
                }
            }
            __syncthreads();
            work.hist[0][t] = sh.rep[0][t] + sh.rep[1][t] + sh.rep[2][t] + sh.rep[3][t] +
                              sh.rep[4][t] + sh.rep[5][t] + sh.rep[6][t] + sh.rep[7][t];
            __syncthreads();
            if (t == 0u) {
                for (unsigned pos = words << 2; pos < sb_raw; ++pos) ++work.hist[0][src[pos]];
            }
        } else if (num_active * 4u >= P * 3u && tr == 0u) {
            // Dense coalesced uint32 exact histogram with full 32-bit warp replication:
            // For up to three models, eight warp-private copies avoid cross-warp contention.
            // M <= 7: 4 warp-pair copies (28 * 1 KiB = 28 KiB, zero overflow!).
            const unsigned body_len = rows * P;
            const unsigned body_words = body_len >> 2;
            const unsigned recip_p = make_fast_recip(P);
            const unsigned n_copies = (M_init <= 3u) ? 8u : 4u;
            const unsigned tot_h = n_copies * M_init;
            for (unsigned k = 0u; k < tot_h; ++k) sh.rep_m[k][t] = 0u;
            __syncthreads();

            const unsigned my_copy = (n_copies == 8u) ? warp : (warp >> 1);
            unsigned *const hm_base = sh.rep_m[my_copy * M_init];
            for (unsigned w = t; w < body_words; w += 256u) {
                const unsigned base_pos = w << 2;
                unsigned q, j;
                fast_divmod(base_pos, P, recip_p, q, j);
                const unsigned v = src32[w];
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    const byte cid = s_pos_map[j];
                    if (cid) atomicAdd(&hm_base[(unsigned(cid) - 1u) * 256u + ((v >> (k * 8u)) & 255u)], 1u);
                    if (++j == P) j = 0u;
                }
            }
            __syncthreads();
            for (unsigned m = 0u; m < M_init; ++m) {
                unsigned acc = 0u;
                for (unsigned c = 0u; c < n_copies; ++c) acc += sh.rep_m[c * M_init + m][t];
                work.hist[m][t] = acc;
            }
            __syncthreads();
            if (t == 0u) {
                for (unsigned pos = body_words << 2; pos < body_len; ++pos) {
                    const byte cid = s_pos_map[pos % P];
                    if (cid) ++work.hist[cid - 1u][src[pos]];
                }
            }
        } else {
            // Sparse exact histogram with warp-replicated 32-bit counters (eliminates hot-symbol atomic stalls!).
            const unsigned n_copies = (M_init <= 3u) ? 8u : 4u;
            const unsigned tot_h = n_copies * M_init;
            for (unsigned k = 0u; k < tot_h; ++k) sh.rep_m[k][t] = 0u;
            __syncthreads();

            const unsigned my_copy = (n_copies == 8u) ? warp : (warp >> 1);
            unsigned *const hm_base = sh.rep_m[my_copy * M_init];
            const unsigned tot_active = rows * num_active;
            const unsigned recip_na = make_fast_recip(num_active);
            for (unsigned idx = t; idx < tot_active; idx += 256u) {
                unsigned r, ci;
                fast_divmod(idx, num_active, recip_na, r, ci);
                const unsigned pos = prefix + r * P + s_coded_j[ci];
                byte sym = src[pos];
                if (tr == 1u) sym = byte(sym - src[pos - P]);
                atomicAdd(&hm_base[s_coded_m[ci] * 256u + sym], 1u);
            }
            __syncthreads();
            for (unsigned m = 0u; m < M_init; ++m) {
                unsigned acc = 0u;
                for (unsigned c = 0u; c < n_copies; ++c) acc += sh.rep_m[c * M_init + m][t];
                work.hist[m][t] = acc;
            }
        }
        __syncthreads();

        // Stage 1: Evaluate exact rANS cost per model and demote non-compressing models to bypass.
        if (t == 0u) s_model_remap[0] = 0u;
        __syncthreads();
        unsigned final_m_acc = 0u;
        for (unsigned m = 0u; m < M_init; ++m) {
            const unsigned c = work.hist[m][t];
            const unsigned tot_n = ae::block_sum_u(c, uw);
            const unsigned diff = ae::block_sum_u(c ? 1u : 0u, uw);
            const float est_m = (tot_n && diff > 1u)
                ? ae::estimate_model_bytes(c, sw, uw, false, 1.0f) : 2.0f;
            if (t == 0u) {
                const bool keep = (tot_n > 0u) &&
                    ((diff == 1u && tot_n > 2u) ||
                     (diff > 1u && est_m + fmaxf(64.0f, float(tot_n) * 0.0040f) < float(tot_n)));
                s_model_remap[m + 1u] = keep ? byte(++final_m_acc) : 0u;
            }
            __syncthreads();
        }
        if (t == 0u) s_cl_count = final_m_acc;
        __syncthreads();

        const unsigned final_m = s_cl_count;
        if (final_m == 0u || final_m > v16::wppe_max_models) {
            if (t == 0u) {
                sb_info[sb] = {ae::sb_mode_verbatim, 0u, 1u, L, 0u, s_hot_count};
                rec_desc[t0] = {sb_start_off, sb_raw, sb_raw, 0u};
                records[t0] = sb_raw + record;
                for (unsigned tile = t0 + 1u; tile < t1; ++tile) {
                    rec_desc[tile] = {0u, 0u, 0u, 0u};
                    records[tile] = 0u;
                }
            }
            return;
        }

        // Stage 2: Normalize surviving models into 12-bit rANS tables (sb_freq/sb_start/sb_recip).
        for (unsigned m = 0u; m < M_init; ++m) {
            const byte nc = s_model_remap[m + 1u];
            if (nc) {
                const unsigned base_off = (sb * 4u + unsigned(nc - 1u)) * 256u;
                ae::normalize_model_12bit(work.hist[m], sb_freq + base_off, sb_start + base_off,
                                          sb_recip + base_off, uw, s_freq, &s_best_idx);
            }
        }

        // Stage 3: Serialize WPPE header (mode|0x80, P-1, column map, 12-bit rANS tables).
        if (t == 0u) {
            SppeSBInfo &si = sppe_info[sb];
            si.period = P;
            si.transform = tr;
            si.num_models = final_m;
            unsigned bp_cols = 0u, cd_cols = 0u;
            for (unsigned j = 0u; j < P; ++j) {
                const byte old_c = s_pos_map[j];
                const byte new_c = old_c ? s_model_remap[old_c] : 0u;
                si.pos_map[j] = new_c;
                if (new_c == 0u) ++bp_cols;
                else ++cd_cols;
            }
            si.has_bypass = bp_cols ? 1u : 0u;
            si.bypass_cols = bp_cols;
            si.coded_cols = cd_cols;
            si.raw_sec_bytes = prefix + rows * bp_cols + tail;
            const unsigned total_coded = rows * cd_cols;
            const unsigned G = ae::select_par_groups(total_coded);
            const unsigned g_log = (G == 1u) ? 0u : (G == 2u) ? 1u : 2u;
            si.stream_log = g_log;

            unsigned model_tag[4]{}, model_dom[4]{};
            unsigned tables_len = 0u;
            for (unsigned m = 0u; m < final_m; ++m) {
                const uint16_t *fq = sb_freq + (sb * 4u + m) * 256u;
                unsigned diff = 0u, dom = 0u, dense = 0u, sparse = 32u;
                for (unsigned i = 0u; i < 256u; ++i) {
                    const unsigned f = fq[i];
                    const unsigned vs = varsize(f);
                    dense += vs;
                    if (f) { ++diff; dom = i; sparse += vs; }
                }
                if (diff == 1u) { model_tag[m] = 0u; model_dom[m] = dom; tables_len += 2u; }
                else if (sparse < dense) { model_tag[m] = 2u; tables_len += 1u + sparse; }
                else { model_tag[m] = 1u; tables_len += 1u + dense; }
            }

            const unsigned bits = (!si.has_bypass && final_m == 1u) ? 0u
                                : (si.has_bypass && final_m == 1u) ? 1u
                                : ((!si.has_bypass) || final_m <= 3u) ? 2u : 4u;
            const unsigned map_bytes = (bits * P + 7u) >> 3;
            const unsigned hdr_bytes = 2u + map_bytes + tables_len;

            if (cd_cols == 0u || hdr_bytes + G * 130u + si.raw_sec_bytes >= sb_raw) {
                sb_info[sb] = {ae::sb_mode_verbatim, 0u, 1u, L, 0u, s_hot_count};
                rec_desc[t0] = {sb_start_off, sb_raw, sb_raw, 0u};
                records[t0] = sb_raw + record;
                for (unsigned tile = t0 + 1u; tile < t1; ++tile) {
                    rec_desc[tile] = {0u, 0u, 0u, 0u};
                    records[tile] = 0u;
                }
            } else {
                byte *dst_hdr = entropy_out + sb_start_off;
                byte *p = dst_hdr;
                *p++ = byte(tr | ((final_m - 1u) << 2) | (g_log << 4) |
                            (si.has_bypass << 6) | v16::wppe_flag);
                *p++ = byte(P - 1u);
                if (bits) {
                    for (unsigned b = 0u; b < map_bytes; ++b) p[b] = 0u;
                    for (unsigned j = 0u; j < P; ++j) {
                        const unsigned val = si.has_bypass ? unsigned(si.pos_map[j])
                                                           : (unsigned(si.pos_map[j]) - 1u);
                        p[(j * bits) >> 3] |= byte(val << ((j * bits) & 7u));
                    }
                    p += map_bytes;
                }
                for (unsigned m = 0u; m < final_m; ++m) {
                    const uint16_t *fq = sb_freq + (sb * 4u + m) * 256u;
                    *p++ = byte(model_tag[m]);
                    if (model_tag[m] == 0u) {
                        *p++ = byte(model_dom[m]);
                    } else if (model_tag[m] == 1u) {
                        for (unsigned i = 0u; i < 256u; ++i) putvar(p, fq[i]);
                    } else {
                        byte *bitmap = p;
                        for (unsigned b = 0u; b < 32u; ++b) *p++ = 0u;
                        for (unsigned i = 0u; i < 256u; ++i) {
                            const unsigned f = fq[i];
                            if (f) {
                                bitmap[i >> 3] |= byte(1u << (i & 7u));
                                putvar(p, f);
                            }
                        }
                    }
                }
                si.header_bytes = unsigned(p - dst_hdr);
                sb_info[sb] = {sb_mode_sppe, tr, final_m, G, si.header_bytes, s_hot_count};
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 5B: Fallback to FULG v8 direct 12-bit rANS preparation
    // -------------------------------------------------------------------------
    if (t == 0u) atomicOr(any_direct, 1u);
    const unsigned tr = s_v8_tr;
    const unsigned models = s_v8_models;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    for (unsigned k = 0u; k < 8u; ++k) sh.rep[k][t] = 0u;
    __syncthreads();

    const unsigned words = sb_raw >> 2;
    const unsigned padded_words = (words + 255u) & ~255u;
    if (models == 1u) {
        unsigned *const h0 = sh.rep[warp];
        for (unsigned w = t; w < padded_words; w += 256u) {
            const bool valid = w < words;
            const unsigned mask = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                unsigned out4 = src32[w];
                if (tr == 6u) {
                    const unsigned prev = w ? src32[w - 1u] : 0u;
                    out4 = ae::sub4_u8(out4, __funnelshift_r(prev, out4, 24u));
                }
                const unsigned leader = unsigned(__ffs(mask) - 1);
                const unsigned ref = __shfl_sync(mask, out4, leader);
                if (__all_sync(mask, out4 == ref)) {
                    if (lane == leader) {
                        const unsigned cnt = unsigned(__popc(mask));
                        atomicAdd(&h0[out4 & 255u], cnt);
                        atomicAdd(&h0[(out4 >> 8) & 255u], cnt);
                        atomicAdd(&h0[(out4 >> 16) & 255u], cnt);
                        atomicAdd(&h0[out4 >> 24], cnt);
                    }
                } else {
                    atomicAdd(&h0[out4 & 255u], 1u);
                    atomicAdd(&h0[(out4 >> 8) & 255u], 1u);
                    atomicAdd(&h0[(out4 >> 16) & 255u], 1u);
                    atomicAdd(&h0[out4 >> 24], 1u);
                }
            }
        }
    } else if (models == 2u) {
        unsigned *const hp = sh.rep[warp];
        for (unsigned w = t; w < padded_words; w += 256u) {
            const bool valid = w < words;
            const unsigned mask = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                unsigned out4 = src32[w];
                if (tr == 3u) {
                    const unsigned prev = w ? src32[w - 1u] : 0u;
                    out4 = ae::sub4_u8(out4, __funnelshift_r(prev, out4, 16u));
                }
                const unsigned leader = unsigned(__ffs(mask) - 1);
                const unsigned ref = __shfl_sync(mask, out4, leader);
                if (__all_sync(mask, out4 == ref)) {
                    if (lane == leader) {
                        const unsigned cnt = unsigned(__popc(mask));
                        atomicAdd(&hp[out4 & 255u], cnt);
                        atomicAdd(&hp[(out4 >> 8) & 255u], cnt << 16);
                        atomicAdd(&hp[(out4 >> 16) & 255u], cnt);
                        atomicAdd(&hp[out4 >> 24], cnt << 16);
                    }
                } else {
                    atomicAdd(&hp[out4 & 255u], 1u);
                    atomicAdd(&hp[(out4 >> 8) & 255u], 1u << 16);
                    atomicAdd(&hp[(out4 >> 16) & 255u], 1u);
                    atomicAdd(&hp[out4 >> 24], 1u << 16);
                }
            }
        }
    } else if (models == 3u) {
        const unsigned full_rgb_ex = (sb_raw / 3u) * 3u;
        auto rgb_c = [&](unsigned p) -> unsigned {
            if (p >= full_rgb_ex) return src[p];
            const unsigned r = p % 3u;
            if (r == 0u) return (unsigned(src[p]) - unsigned(src[p + 1u])) & 255u;
            if (r == 1u) return src[p];
            return (unsigned(src[p]) - unsigned(src[p - 1u])) & 255u;
        };
        for (unsigned pos = t; pos < sb_raw; pos += 256u) {
            const unsigned c = rgb_c(pos);
            const unsigned p = (pos >= 3u) ? rgb_c(pos - 3u) : 0u;
            atomicAdd(&sh.rep[pos % 3u][(c - p) & 255u], 1u);
        }
    } else {
        unsigned *const hp01 = sh.rep[(warp >> 1) * 2u];
        unsigned *const hp23 = sh.rep[(warp >> 1) * 2u + 1u];
        for (unsigned w = t; w < padded_words; w += 256u) {
            const bool valid = w < words;
            const unsigned mask = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                unsigned out4 = src32[w];
                if (tr >= 4u) {
                    const unsigned prev = w ? src32[w - 1u] : 0u;
                    out4 = (tr == 4u) ? ae::sub4_u8(out4, prev) : (out4 ^ prev);
                }
                const unsigned leader = unsigned(__ffs(mask) - 1);
                const unsigned ref = __shfl_sync(mask, out4, leader);
                if (__all_sync(mask, out4 == ref)) {
                    if (lane == leader) {
                        const unsigned cnt = unsigned(__popc(mask));
                        atomicAdd(&hp01[out4 & 255u], cnt);
                        atomicAdd(&hp01[(out4 >> 8) & 255u], cnt << 16);
                        atomicAdd(&hp23[(out4 >> 16) & 255u], cnt);
                        atomicAdd(&hp23[out4 >> 24], cnt << 16);
                    }
                } else {
                    atomicAdd(&hp01[out4 & 255u], 1u);
                    atomicAdd(&hp01[(out4 >> 8) & 255u], 1u << 16);
                    atomicAdd(&hp23[(out4 >> 16) & 255u], 1u);
                    atomicAdd(&hp23[out4 >> 24], 1u << 16);
                }
            }
        }
    }
    __syncthreads();

    if (models == 1u) {
        work.hist[0][t] = sh.rep[0][t] + sh.rep[1][t] + sh.rep[2][t] + sh.rep[3][t] +
                          sh.rep[4][t] + sh.rep[5][t] + sh.rep[6][t] + sh.rep[7][t];
    } else if (models == 2u) {
        unsigned s0 = 0u, s1 = 0u;
        for (unsigned w = 0u; w < 8u; ++w) {
            const unsigned p = sh.rep[w][t];
            s0 += p & 0xffffu;
            s1 += p >> 16;
        }
        work.hist[0][t] = s0;
        work.hist[1][t] = s1;
    } else if (models == 3u) {
        work.hist[0][t] = sh.rep[0][t];
        work.hist[1][t] = sh.rep[1][t];
        work.hist[2][t] = sh.rep[2][t];
    } else {
        unsigned s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        for (unsigned p = 0u; p < 4u; ++p) {
            const unsigned p01 = sh.rep[p * 2u][t];
            const unsigned p23 = sh.rep[p * 2u + 1u][t];
            s0 += p01 & 0xffffu;
            s1 += p01 >> 16;
            s2 += p23 & 0xffffu;
            s3 += p23 >> 16;
        }
        work.hist[0][t] = s0;
        work.hist[1][t] = s1;
        work.hist[2][t] = s2;
        work.hist[3][t] = s3;
    }
    __syncthreads();

    if (t == 0u && models != 3u) {
        for (unsigned pos = words << 2; pos < sb_raw; ++pos) {
            byte sym = src[pos];
            if (tr == 6u) { if (pos >= 1u) sym = byte(sym - src[pos - 1u]); }
            else if (tr == 3u) { if (pos >= 2u) sym = byte(sym - src[pos - 2u]); }
            else if (tr == 4u) { if (pos >= 4u) sym = byte(sym - src[pos - 4u]); }
            else if (tr == 5u) { if (pos >= 4u) sym ^= src[pos - 4u]; }
            const unsigned m = (models == 1u) ? 0u : (models == 2u) ? (pos & 1u) : (pos & 3u);
            ++work.hist[m][sym];
        }
    }
    __syncthreads();

    for (unsigned m = 0u; m < models; ++m) {
        const unsigned base_off = (sb * 4u + m) * 256u;
        ae::normalize_model_12bit(work.hist[m], sb_freq + base_off, sb_start + base_off,
                                  sb_recip + base_off, uw, s_freq, &s_best_idx);
    }

    if (t == 0u) {
        unsigned header_len = 1u;
        unsigned model_tag[4]{};
        unsigned model_dom[4]{};
        for (unsigned m = 0u; m < models; ++m) {
            const uint16_t *fq = sb_freq + (sb * 4u + m) * 256u;
            unsigned diff = 0u, dom = 0u, dense = 0u, sparse = 32u;
            for (unsigned i = 0u; i < 256u; ++i) {
                const unsigned f = fq[i];
                const unsigned vs = varsize(f);
                dense += vs;
                if (f) { ++diff; dom = i; sparse += vs; }
            }
            if (diff == 1u) { model_tag[m] = 0u; model_dom[m] = dom; header_len += 2u; }
            else if (sparse < dense) { model_tag[m] = 2u; header_len += 1u + sparse; }
            else { model_tag[m] = 1u; header_len += 1u + dense; }
        }
        const unsigned min_streams_bytes = L * 130u;
        if (header_len + min_streams_bytes >= sb_raw) {
            sb_info[sb] = {ae::sb_mode_verbatim, 0u, 1u, L, 0u, s_hot_count};
            rec_desc[t0] = {sb_start_off, sb_raw, sb_raw, 0u};
            records[t0] = sb_raw + record;
            for (unsigned tile = t0 + 1u; tile < t1; ++tile) {
                rec_desc[tile] = {0u, 0u, 0u, 0u};
                records[tile] = 0u;
            }
        } else {
            byte *dst = entropy_out + sb_start_off;
            byte *p = dst;
            const unsigned group_log = (L == 1u) ? 0u : (L == 2u) ? 1u : (L == 4u) ? 2u : 3u;
            *p++ = byte(tr | (group_log << 3) | direct_rans_interleaved_flag);
            for (unsigned m = 0u; m < models; ++m) {
                const uint16_t *fq = sb_freq + (sb * 4u + m) * 256u;
                *p++ = byte(model_tag[m]);
                if (model_tag[m] == 0u) {
                    *p++ = byte(model_dom[m]);
                } else if (model_tag[m] == 1u) {
                    for (unsigned i = 0u; i < 256u; ++i) putvar(p, fq[i]);
                } else {
                    byte *bitmap = p;
                    for (unsigned b = 0u; b < 32u; ++b) *p++ = 0u;
                    for (unsigned i = 0u; i < 256u; ++i) {
                        const unsigned f = fq[i];
                        if (f) {
                            bitmap[i >> 3] |= byte(1u << (i & 7u));
                            putvar(p, f);
                        }
                    }
                }
            }
            sb_info[sb] = {ae::sb_mode_direct_rans, tr, models, L, unsigned(p - dst), s_hot_count};
        }
    }
}

// 128-lane Warp-Parallel Periodic rANS (WPPE) encoder + fused Adler-32 for FULG v17.
__global__ __launch_bounds__(ae::par_warps_per_cta * 32, 8)
void wppe_encode_parallel(const byte *input, unsigned size,
                          const ae::FastSBInfo *sb_info, const SppeSBInfo *sppe_info,
                          const uint16_t *sb_freq, const uint16_t *sb_start,
                          const unsigned *sb_recip, byte *sppe_stage, byte *stage_base,
                          unsigned *group_words, unsigned *group_states,
                          unsigned *group_adler_a, unsigned *group_adler_b) {
    const unsigned sb = blockIdx.x / ae::par_ctas_per_sb;
    const unsigned cta_in_sb = blockIdx.x % ae::par_ctas_per_sb;
    const unsigned sb_start_off = sb * superblock_size;
    if (sb_start_off >= size) return;

    const ae::FastSBInfo f_info = sb_info[sb];
    if (f_info.mode != sb_mode_sppe && f_info.mode != ae::sb_mode_verbatim) return;

    const unsigned sb_raw = min(superblock_size, size - sb_start_off);
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = cta_in_sb * ae::par_warps_per_cta + warp;
    const byte *const src = input + sb_start_off;

    auto compute_adler_slice = [&](unsigned first_b, unsigned last_b, unsigned gidx) {
        unsigned my_a = 0u;
        unsigned long long my_b = 0ull;
        const unsigned as = (first_b + 3u) & ~3u;
        const unsigned ae_pos = last_b & ~3u;
        if (as < ae_pos) {
            for (unsigned pos = first_b + lane; pos < as; pos += 32u) {
                const unsigned v = src[pos];
                my_a += v;
                my_b += static_cast<unsigned long long>(sb_raw - pos) * v;
            }
            const auto *const src32 = reinterpret_cast<const unsigned *>(src);
            for (unsigned w = (as >> 2) + lane; w < (ae_pos >> 2); w += 32u) {
                const unsigned val = src32[w];
                const unsigned b0 = val & 255u, b1 = (val >> 8) & 255u;
                const unsigned b2 = (val >> 16) & 255u, b3 = val >> 24;
                const unsigned s4 = b0 + b1 + b2 + b3;
                my_a += s4;
                my_b += static_cast<unsigned long long>(sb_raw - (w << 2)) * s4 -
                        (b1 + 2u * b2 + 3u * b3);
            }
            for (unsigned pos = ae_pos + lane; pos < last_b; pos += 32u) {
                const unsigned v = src[pos];
                my_a += v;
                my_b += static_cast<unsigned long long>(sb_raw - pos) * v;
            }
        } else {
            for (unsigned pos = first_b + lane; pos < last_b; pos += 32u) {
                const unsigned v = src[pos];
                my_a += v;
                my_b += static_cast<unsigned long long>(sb_raw - pos) * v;
            }
        }
        const unsigned wa = warp_sum(my_a);
        const unsigned wb = warp_sum(unsigned(my_b % 65521ull));
        if (lane == 0u) {
            group_adler_a[gidx] = wa % 65521u;
            group_adler_b[gidx] = wb % 65521u;
        }
    };

    if (f_info.mode == ae::sb_mode_verbatim) {
        if (g >= ae::par_max_groups) return;
        const unsigned first_b = (g * sb_raw) / ae::par_max_groups;
        const unsigned last_b = ((g + 1u) * sb_raw) / ae::par_max_groups;
        compute_adler_slice(first_b, last_b, sb * ae::par_max_groups + g);
        return;
    }

    __shared__ unsigned tab_fs[4][256];
    __shared__ unsigned tab_rc[4][256];
    alignas(16) __shared__ uint16_t sbuf[ae::par_warps_per_cta][256];
    __shared__ byte s_cd_j[v16::wppe_max_period];
    __shared__ byte s_cd_m[v16::wppe_max_period];
    __shared__ byte s_bp_j[v16::wppe_max_period];

    const SppeSBInfo &info = sppe_info[sb];
    const unsigned P = info.period;
    const unsigned tr = info.transform;
    const unsigned models = info.num_models;
    const unsigned G = 1u << info.stream_log;
    const unsigned prefix = tr ? P : 0u;
    const unsigned rows = (sb_raw - prefix) / P;
    const unsigned tail = (sb_raw - prefix) - rows * P;
    const unsigned bp_cols = info.bypass_cols;
    const unsigned cd_cols = info.coded_cols;

    const unsigned total_entries = models * 256u;
    const unsigned sb_tab_base = sb * 4u * 256u;
    for (unsigned idx = tid; idx < total_entries; idx += ae::par_warps_per_cta * 32u) {
        const unsigned m = idx >> 8;
        const unsigned s = idx & 255u;
        const unsigned goff = sb_tab_base + idx;
        tab_fs[m][s] = (unsigned(sb_freq[goff]) << 16) | unsigned(sb_start[goff]);
        tab_rc[m][s] = sb_recip[goff];
    }
    if (tid == 0u) {
        unsigned nc = 0u, nb = 0u;
        for (unsigned j = 0u; j < P; ++j) {
            const byte c = info.pos_map[j];
            if (c == 0u) s_bp_j[nb++] = byte(j);
            else { s_cd_j[nc] = byte(j); s_cd_m[nc] = byte(c - 1u); ++nc; }
        }
    }
    __syncthreads();

    if (g >= G) return;
    const unsigned gidx = sb * ae::par_max_groups + g;

    // 1. Fused Adler-32 over original raw bytes of this group's slice.
    compute_adler_slice((g * sb_raw) / G, ((g + 1u) * sb_raw) / G, gidx);

    // 2. Stage plain bytes (prefix, ORIGINAL raw bypass bytes, tail) into sppe_stage.
    byte *const sb_plain = sppe_stage + size_t(sb) * superblock_size;
    if (g == 0u && prefix) {
        for (unsigned i = lane; i < prefix; i += 32u) sb_plain[i] = src[i];
    }
    if (g + 1u == G && tail) {
        const unsigned tail_src = prefix + rows * P;
        const unsigned tail_dst = prefix + rows * bp_cols;
        for (unsigned i = lane; i < tail; i += 32u) sb_plain[tail_dst + i] = src[tail_src + i];
    }
    if (bp_cols) {
        const unsigned r0 = (g * rows) / G;
        const unsigned r1 = ((g + 1u) * rows) / G;
        const unsigned chunk_bp = (r1 - r0) * bp_cols;
        byte *const bp_dst = sb_plain + prefix + size_t(r0) * bp_cols;
        const unsigned recip_bp = make_fast_recip(bp_cols);
        for (unsigned k = lane; k < chunk_bp; k += 32u) {
            unsigned dr, bi;
            fast_divmod(k, bp_cols, recip_bp, dr, bi);
            bp_dst[k] = src[prefix + (r0 + dr) * P + unsigned(s_bp_j[bi])];
        }
    }

    // 3. Encode coded columns backward with 32-lane warp-interleaved 16-bit rANS into stage_base.
    const unsigned total_coded = rows * cd_cols;
    const unsigned blocks32 = total_coded >> 5;
    const unsigned first = (g * blocks32 / G) * 32u;
    const unsigned last = (g + 1u == G) ? total_coded : ((g + 1u) * blocks32 / G) * 32u;
    const unsigned chunk_len = last - first;
    const unsigned full_stripes = chunk_len >> 5;
    const unsigned tail32 = chunk_len & 31u;
    const unsigned aligned_end = first + (full_stripes << 5);
    const unsigned recip_cd = make_fast_recip(cd_cols);

    const size_t end_off = ae::group_stage_end_off(sb, sb_start_off, g, last);
    auto *const stage_end_u16 = reinterpret_cast<uint16_t *>(stage_base + end_off);
    uint16_t *g_out = stage_end_u16;
    uint16_t *const wbuf = sbuf[warp];
    unsigned s_pos = 256u;
    unsigned state = ans16_lower;

    auto step_pos = [&](unsigned k, bool active) {
        bool emit = false;
        uint16_t word = 0u;
        bool non_const = false;
        unsigned f = 0u, st = 0u, rc = 0u;
        if (active) {
            unsigned r, ci;
            fast_divmod(k, cd_cols, recip_cd, r, ci);
            const unsigned pos = prefix + r * P + unsigned(s_cd_j[ci]);
            unsigned sym = src[pos];
            if (tr == 1u) sym = (sym - unsigned(src[pos - P])) & 255u;
            else if (tr == 2u) sym ^= unsigned(src[pos - P]);
            const unsigned m = unsigned(s_cd_m[ci]);
            const unsigned fs = tab_fs[m][sym];
            f = fs >> 16;
            st = fs & 0xffffu;
            rc = tab_rc[m][sym];
            non_const = (f != ans12_scale);
            emit = non_const && (state >= (f << 20));
            word = uint16_t(state);
            if (emit) state >>= 16;
        }
        const unsigned emit_mask = __ballot_sync(0xffffffffu, emit);
        const unsigned emit_cnt = __popc(emit_mask);
        if (emit_cnt) {
            s_pos -= emit_cnt;
            if (emit) {
                const unsigned rank = __popc(emit_mask & ((1u << lane) - 1u));
                wbuf[s_pos + rank] = word;
            }
            if (s_pos <= 128u) {
                __syncwarp();
                g_out -= 128u;
                reinterpret_cast<uint2 *>(g_out)[lane] =
                    reinterpret_cast<const uint2 *>(wbuf + 128u)[lane];
                __syncwarp();
                const unsigned rem_w = 128u - s_pos;
                if (lane < rem_w) wbuf[256u - rem_w + lane] = wbuf[s_pos + lane];
                __syncwarp();
                s_pos += 128u;
            }
        }
        if (non_const) {
            unsigned q = (f == 1u) ? state : __umulhi(state, rc);
            unsigned rem = state - q * f;
            if (rem >= f) { ++q; rem -= f; }
            state = (q << ans12_bits) + rem + st;
        }
    };

    if (tail32) step_pos(aligned_end + lane, lane < tail32);
    for (int step = int(full_stripes) - 1; step >= 0; --step) {
        step_pos(first + unsigned(step) * 32u + lane, true);
    }

    const unsigned rem_w = 256u - s_pos;
    if (rem_w) {
        __syncwarp();
        g_out -= rem_w;
        for (unsigned i = lane; i < rem_w; i += 32u) g_out[i] = wbuf[s_pos + i];
    }
    group_states[gidx * 32u + lane] = state;
    if (lane == 0u) group_words[gidx] = unsigned(stage_end_u16 - g_out);
}

__global__ void wppe_finalize(unsigned size, unsigned num_tiles,
                              const ae::FastSBInfo *sb_info, const SppeSBInfo *sppe_info,
                              const unsigned *group_words,
                              const unsigned *group_adler_a, const unsigned *group_adler_b,
                              unsigned *group_dst_off, unsigned *sb_adler,
                              byte *entropy_out, ae::FastRecordDesc *rec_desc,
                              unsigned *records) {
    const unsigned sb = blockIdx.x;
    const unsigned sb_start_off = sb * superblock_size;
    if (sb_start_off >= size) return;
    const ae::FastSBInfo f_info = sb_info[sb];
    if (f_info.mode != sb_mode_sppe && f_info.mode != ae::sb_mode_verbatim) return;

    const unsigned sb_raw = min(superblock_size, size - sb_start_off);
    const unsigned t0 = sb * superblock_tiles;
    const unsigned t1 = min(num_tiles, t0 + superblock_tiles);
    const unsigned lane = threadIdx.x;
    const bool structured = (f_info.mode == sb_mode_sppe);
    const SppeSBInfo &si = sppe_info[sb];
    const unsigned G = structured ? (1u << si.stream_log) : ae::par_max_groups;
    const unsigned gbase = sb * ae::par_max_groups;

    const unsigned ga = (lane < G) ? group_adler_a[gbase + lane] : 0u;
    const unsigned gb = (lane < G) ? group_adler_b[gbase + lane] : 0u;
    const unsigned sum_a = warp_sum(ga);
    const unsigned sum_b = warp_sum(gb);
    if (lane == 0u) {
        sb_adler[sb] = (((sb_raw + sum_b) % 65521u) << 16) | ((1u + sum_a) % 65521u);
    }

    if (!structured) return;

    const unsigned gw = (lane < G) ? group_words[gbase + lane] : 0u;
    const bool ok_u16 = __all_sync(0xffffffffu, gw <= 65535u);
    const unsigned g_bytes = (lane < G) ? (128u + gw * 2u) : 0u;
    unsigned total_group_bytes = 0u;
    const unsigned rel_off = ae::warp_exclusive_sum(g_bytes, total_group_bytes);
    const unsigned payload_base = si.header_bytes + G * 2u + si.raw_sec_bytes;
    const unsigned total_packed = payload_base + total_group_bytes;
    const bool accept = ok_u16 && (total_packed < sb_raw);

    if (accept) {
        if (lane < G) {
            group_dst_off[gbase + lane] = payload_base + rel_off;
            put16(entropy_out + sb_start_off + si.header_bytes + lane * 2u, gw);
        }
        if (lane == 0u) {
            rec_desc[t0] = {sb_start_off, sb_raw, total_packed | direct_rans_flag, 3u};
            records[t0] = total_packed + record;
            for (unsigned tile = t0 + 1u; tile < t1; ++tile) {
                rec_desc[tile] = {0u, 0u, 0u, 0u};
                records[tile] = 0u;
            }
        }
    } else if (lane == 0u) {
        rec_desc[t0] = {sb_start_off, sb_raw, sb_raw, 0u};
        records[t0] = sb_raw + record;
        for (unsigned tile = t0 + 1u; tile < t1; ++tile) {
            rec_desc[tile] = {0u, 0u, 0u, 0u};
            records[tile] = 0u;
        }
    }
}

} // namespace sppe
