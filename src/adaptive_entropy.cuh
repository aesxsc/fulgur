// Route batches using match and stride statistics. Direct rANS and local LZ
// can bypass global ranking.
namespace ae {

constexpr unsigned route_ranked = 0u;
constexpr unsigned route_fast = 1u;
constexpr unsigned route_verbatim = 2u;
constexpr unsigned route_mode_mask = 3u;
constexpr unsigned route_has_hot_flag = 1u << 2;
constexpr unsigned route_dense_hot_flag = 1u << 3;
constexpr unsigned route_bcj_flag = 1u << 4;

constexpr unsigned sb_mode_verbatim = 0u;
constexpr unsigned sb_mode_direct_rans = 1u;
constexpr unsigned sb_mode_local_lz = 2u;

constexpr unsigned max_sbs = batch / superblock_size; // 32
constexpr unsigned max_tiles_per_batch = batch / max_tile; // 512
constexpr unsigned coinc_transforms = 5u; // raw/s4, d1, d2, d4, x4

constexpr unsigned par_max_groups = 4u;
constexpr unsigned par_warps_per_cta = 2u;
constexpr unsigned par_ctas_per_sb = par_max_groups / par_warps_per_cta;

__device__ __forceinline__ unsigned select_par_groups(unsigned sb_raw) {
    if (sb_raw < 32768u) return 1u;
    if (sb_raw < 98304u) return 2u;
    return 4u;
}

__device__ __forceinline__ size_t group_stage_end_off(unsigned sb, unsigned sb_start_off,
                                                      unsigned g, unsigned g_last) {
    return (size_t(2u) * sb_start_off + size_t(sb) * 2048u +
            size_t(2u) * g_last + size_t(128u) * (g + 1u)) & ~size_t(15u);
}

constexpr unsigned bcj_scan_blocks = 64u;
constexpr unsigned bcj_slices_per_block = 256u / bcj_scan_blocks;

struct BatchProbeStats {
    unsigned total_m8;
    unsigned total_samples;
    unsigned hot_tiles;
    unsigned any_m12_cnt;
    unsigned nonlocal_m12_cnt;
    unsigned anchor_count;
    unsigned ranked_early;
    unsigned verbatim_candidate;
    float fast_advantage_bytes;
    unsigned route_decision;
    // Part of FastWorkspace's zeroed prefix, reset before each batch.
    unsigned bcj_hits, bcj_scanned;
    unsigned rel_bits[1024], abs_bits[1024];
};

struct FastSBInfo {
    unsigned mode;
    unsigned transform;
    unsigned num_models;
    unsigned lanes_count;
    unsigned header_bytes;
    unsigned hot_count;
};

struct FastRecordDesc {
    unsigned src_offset;
    unsigned raw_len;
    unsigned packed_flags;
    unsigned payload_kind; // 0 = input, 1 = entropy (direct_rans or v7 rANS), 2 = scratch (local LZ), 3 = SPPE
};

struct SppeSBInfo {
    unsigned period;
    unsigned transform;     // 0=raw, 1=delta-P, 2=xor-P
    unsigned num_models;    // 1..4
    unsigned has_bypass;    // 0 or 1
    unsigned stream_log;    // 0..2 -> G = 1..4
    unsigned bypass_cols;
    unsigned coded_cols;
    unsigned header_bytes;  // mode + period + map + M tables (before group lengths)
    unsigned raw_sec_bytes; // prefix + rows*bypass_cols + tail
    byte pos_map[sppe_max_period];
};

struct FastWorkspace {
    BatchProbeStats *stats;
    unsigned *tile_m8;
    unsigned *tile_hot;
    unsigned *batch_hist;  // [4 * 256] sampled 4-lane batch histogram (4 KiB)
    unsigned *sb_coinc;    // [num_sb * coinc_transforms] per-SB Rényi-H2 coincidence counts
    unsigned *sb_pairs;    // [num_sb] per-SB byte pairs tested for coincidence
    unsigned *any_direct;
    FastSBInfo *sb_info;
    FastRecordDesc *rec_desc;
    uint16_t *sb_freq;     // [num_sb * 4 * 256]
    uint16_t *sb_start;    // [num_sb * 4 * 256]
    unsigned *sb_recip;    // [num_sb * 4 * 256]
    unsigned *group_words;   // [num_sb * par_max_groups]
    unsigned *group_dst_off; // [num_sb * par_max_groups]
    unsigned *group_states;  // [num_sb * par_max_groups * 32]
    unsigned *group_adler_a; // [num_sb * par_max_groups]
    unsigned *group_adler_b; // [num_sb * par_max_groups]
    unsigned *sb_adler;      // [num_sb]
    SppeSBInfo *sppe_info;           // [num_sb]
    size_t zero_bytes;
    size_t bytes;
};

static inline FastWorkspace make_workspace(unsigned *base, unsigned tiles, unsigned num_sb) {
    auto *bytes = reinterpret_cast<byte *>(base);
    size_t used = 0;
    auto alloc = [&](size_t sz) -> void * {
        void *p = bytes ? bytes + used : nullptr;
        used += (sz + 15u) & ~size_t(15u);
        return p;
    };
    FastWorkspace ws{};
    ws.stats = static_cast<BatchProbeStats *>(alloc(sizeof(BatchProbeStats)));
    ws.tile_m8 = static_cast<unsigned *>(alloc(tiles * sizeof(unsigned)));
    ws.tile_hot = static_cast<unsigned *>(alloc(tiles * sizeof(unsigned)));
    ws.batch_hist = static_cast<unsigned *>(alloc(4u * 256u * sizeof(unsigned)));
    ws.sb_coinc = static_cast<unsigned *>(alloc(num_sb * coinc_transforms * sizeof(unsigned)));
    ws.sb_pairs = static_cast<unsigned *>(alloc(num_sb * sizeof(unsigned)));
    ws.any_direct = static_cast<unsigned *>(alloc(sizeof(unsigned)));
    ws.zero_bytes = used;
    ws.sb_info = static_cast<FastSBInfo *>(alloc(max_sbs * sizeof(FastSBInfo)));
    ws.rec_desc = static_cast<FastRecordDesc *>(alloc(max_tiles_per_batch * sizeof(FastRecordDesc)));
    ws.sb_freq = static_cast<uint16_t *>(alloc(size_t(num_sb) * 4u * 256u * sizeof(uint16_t)));
    ws.sb_start = static_cast<uint16_t *>(alloc(size_t(num_sb) * 4u * 256u * sizeof(uint16_t)));
    ws.sb_recip = static_cast<unsigned *>(alloc(size_t(num_sb) * 4u * 256u * sizeof(unsigned)));
    ws.group_words = static_cast<unsigned *>(alloc(size_t(num_sb) * par_max_groups * sizeof(unsigned)));
    ws.group_dst_off = static_cast<unsigned *>(alloc(size_t(num_sb) * par_max_groups * sizeof(unsigned)));
    ws.group_states = static_cast<unsigned *>(alloc(size_t(num_sb) * par_max_groups * 32u * sizeof(unsigned)));
    ws.group_adler_a = static_cast<unsigned *>(alloc(size_t(num_sb) * par_max_groups * sizeof(unsigned)));
    ws.group_adler_b = static_cast<unsigned *>(alloc(size_t(num_sb) * par_max_groups * sizeof(unsigned)));
    ws.sb_adler = static_cast<unsigned *>(alloc(size_t(num_sb) * sizeof(unsigned)));
    ws.sppe_info = static_cast<SppeSBInfo *>(alloc(size_t(num_sb) * sizeof(SppeSBInfo)));
    ws.bytes = used;
    return ws;
}

__device__ __forceinline__ unsigned load4_safe_word(const byte *input, unsigned word_idx, unsigned size) {
    const unsigned byte_off = word_idx << 2;
    if (byte_off + 4u <= size) {
        return reinterpret_cast<const unsigned *>(input)[word_idx];
    }
    unsigned v = 0u;
    for (unsigned k = 0u; k < 4u && byte_off + k < size; ++k)
        v |= unsigned(input[byte_off + k]) << (k * 8u);
    return v;
}

__device__ __forceinline__ unsigned sub4_u8(unsigned a, unsigned b) {
    const unsigned lo = ((a & 0x00ff00ffu) + 0x01000100u - (b & 0x00ff00ffu)) & 0x00ff00ffu;
    const unsigned hi = (((a >> 8) & 0x00ff00ffu) + 0x01000100u - ((b >> 8) & 0x00ff00ffu)) & 0x00ff00ffu;
    return lo | (hi << 8);
}

__device__ __forceinline__ unsigned eq_bytes_u32(unsigned a, unsigned b) {
    const unsigned x = a ^ b;
    const unsigned nz = (((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) & 0x80808080u;
    return 4u - __popc(nz);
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

// Single-pass coalesced Stage 0A probe (lockstep 512-byte epochs across 4 warps):
// - 100% coalesced 32-bit word loads with register-only warp-shuffle sliding window.
// - Shift-invariant radius-3 local-minimum (open-syncmer, ~1-in-7, <=1 hit per 4-byte lane)
//   eliminating any second pass per epoch, plus unbiased 1-in-8 period-1..4 fallback.
// - Full 16 KiB tile-wide 1024-slot tagged hash table (17-bit tag + 10-bit slot = 27-bit
//   fingerprint) with a true 4 KiB sliding window across warp boundaries (zero global
//   verification loads, zero __match_any_sync).
// - Exact per-tile 12-byte anchor deduplication via 2048-slot tile_cd_min (8 KiB) with
//   1-in-4 long-anchor sub-selection (~1-in-28 overall spacing).
// - Packed 2 KiB sampled 4-lane batch histogram (1/8 epochs for >=64 KiB, 100% for <64 KiB).
// - Per-superblock register-only Rényi-H2 coincidence counters (1/4 epochs) across 5 transforms.
// One lane owns each four-byte interval and can append at most one anchor.
// A partial interval at the end cannot start the required eight-byte key.
constexpr unsigned route_anchor_capacity(unsigned capacity) {
    return capacity / 4u;
}

__global__ void probe_tiles_fast(const byte *input, unsigned size,
                                 unsigned *anchor_table, unsigned anchor_log,
                                 uint2 *anchor_list, unsigned anchor_cap,
                                 BatchProbeStats *stats, unsigned *tile_m8,
                                 unsigned *tile_hot, unsigned *batch_hist,
                                 unsigned *sb_coinc, unsigned *sb_pairs) {
    const unsigned tile = blockIdx.x;
    const unsigned tile_start = tile * max_tile;
    if (tile_start >= size) return;
    const unsigned tile_raw = min(max_tile, size - tile_start);
    const unsigned sb = tile / superblock_tiles;
    const unsigned t = threadIdx.x; // 128 threads = 4 warps
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;
    const unsigned anchor_shift = 64u - anchor_log;
    const unsigned hist_stride_mask = (size >= 65536u) ? 7u : 0u;

    // 14 KiB total shared memory (4 KiB tile_tab + 8 KiB tile_cd_min + 2 KiB packed hist).
    __shared__ unsigned tile_tab[1024];
    __shared__ unsigned tile_cd_min[2048];
    __shared__ unsigned hp[2][256]; // hp[0]: (lane0 | lane1<<16), hp[1]: (lane2 | lane3<<16)
    __shared__ unsigned warp_m8[4], warp_samp[4], warp_in12[4];
    __shared__ unsigned warp_coinc[4][coinc_transforms], warp_pairs[4];

    for (unsigned i = t; i < 1024u; i += 128u) tile_tab[i] = 0u;
    for (unsigned i = t; i < 2048u; i += 128u) tile_cd_min[i] = 0xffffffffu;
    for (unsigned i = t; i < 512u; i += 128u) hp[i >> 8][i & 255u] = 0u;
    __syncthreads();

    const unsigned num_epochs = (tile_raw + 511u) >> 9;
    unsigned my_m8 = 0u, my_samp = 0u, my_in12 = 0u;
    unsigned c_raw = 0u, c_d1 = 0u, c_d2 = 0u, c_d4 = 0u, c_x4 = 0u, my_pairs = 0u;

    for (unsigned epoch = 0u; epoch < num_epochs; ++epoch) {
        const unsigned chunk_base = (epoch << 9) + (warp << 7);
        const bool warp_valid = chunk_base < tile_raw;
        const unsigned byte_off = chunk_base + (lane << 2);
        const unsigned chunk_word = (tile_start + chunk_base) >> 2;

        unsigned w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        bool active = false;
        unsigned sel_b = 0u;

        if (warp_valid) {
            const unsigned cur_w = load4_safe_word(input, chunk_word + lane, size);
            unsigned halo_val = 0u;
            if (lane < 3u) {
                halo_val = load4_safe_word(input, chunk_word + 32u + lane, size);
            } else if (lane == 3u && (tile_start + chunk_base) >= 4u) {
                halo_val = load4_safe_word(input, chunk_word - 1u, size);
            }

            w0 = cur_w;
            const unsigned c_p1 = __shfl_down_sync(0xffffffffu, cur_w, 1);
            const unsigned c_p2 = __shfl_down_sync(0xffffffffu, cur_w, 2);
            const unsigned c_p3 = __shfl_down_sync(0xffffffffu, cur_w, 3);
            const unsigned n_0  = __shfl_sync(0xffffffffu, halo_val, 0);
            const unsigned n_01 = __shfl_sync(0xffffffffu, halo_val, (lane + 2u) & 31u);
            const unsigned n_012 = __shfl_sync(0xffffffffu, halo_val, (lane + 3u) & 31u);
            w1 = (lane < 31u) ? c_p1 : n_0;
            w2 = (lane < 30u) ? c_p2 : n_01;
            w3 = (lane < 29u) ? c_p3 : n_012;

            const unsigned c_m1 = __shfl_up_sync(0xffffffffu, cur_w, 1);
            const unsigned p_last = __shfl_sync(0xffffffffu, halo_val, 3);
            const unsigned w_prev = (lane > 0u) ? c_m1 : p_last;

            // 1. Register-only Rényi-H2 coincidence counters (1/4 of full 128B chunks, unordered pairs).
            if ((epoch & 3u) == 0u && (chunk_base + 128u <= tile_raw) && (tile_start + chunk_base > 0u)) {
                const unsigned peer_lane = lane ^ ((epoch & 4u) ? 12u : 16u);
                const unsigned x4 = w0 ^ w_prev;
                const unsigned d4 = sub4_u8(w0, w_prev);
                const unsigned d2 = sub4_u8(w0, __funnelshift_r(w_prev, w0, 16u));
                const unsigned d1 = sub4_u8(w0, __funnelshift_r(w_prev, w0, 24u));
                const unsigned p_raw = __shfl_sync(0xffffffffu, w0, peer_lane);
                const unsigned p_d1  = __shfl_sync(0xffffffffu, d1, peer_lane);
                const unsigned p_d2  = __shfl_sync(0xffffffffu, d2, peer_lane);
                const unsigned p_d4  = __shfl_sync(0xffffffffu, d4, peer_lane);
                const unsigned p_x4  = __shfl_sync(0xffffffffu, x4, peer_lane);
                if (lane < peer_lane) {
                    c_raw += eq_bytes_u32(w0, p_raw);
                    c_d1  += eq_bytes_u32(d1, p_d1);
                    c_d2  += eq_bytes_u32(d2, p_d2);
                    c_d4  += eq_bytes_u32(d4, p_d4);
                    c_x4  += eq_bytes_u32(x4, p_x4);
                    my_pairs += 4u;
                }
            }

            // 2. Sampled 4-lane batch histogram (1/8 epochs for >=64 KiB, packed 16-bit pairs).
            if ((epoch & hist_stride_mask) == 0u) {
                const bool full_word = (byte_off + 4u <= tile_raw);
                const unsigned word_mask = __ballot_sync(0xffffffffu, full_word);
                if (full_word) {
                    const unsigned leader = unsigned(__ffs(word_mask) - 1);
                    const unsigned w_ref = __shfl_sync(word_mask, w0, leader);
                    if (__all_sync(word_mask, w0 == w_ref)) {
                        if (lane == leader) {
                            const unsigned cnt = unsigned(__popc(word_mask));
                            atomicAdd(&hp[0][w0 & 255u], cnt);
                            atomicAdd(&hp[0][(w0 >> 8) & 255u], cnt << 16);
                            atomicAdd(&hp[1][(w0 >> 16) & 255u], cnt);
                            atomicAdd(&hp[1][w0 >> 24], cnt << 16);
                        }
                    } else {
                        atomicAdd(&hp[0][w0 & 255u], 1u);
                        atomicAdd(&hp[0][(w0 >> 8) & 255u], 1u << 16);
                        atomicAdd(&hp[1][(w0 >> 16) & 255u], 1u);
                        atomicAdd(&hp[1][w0 >> 24], 1u << 16);
                    }
                } else if (byte_off < tile_raw) {
                    for (unsigned k = 0u; k < 4u && byte_off + k < tile_raw; ++k) {
                        const unsigned sym = (w0 >> (k * 8u)) & 255u;
                        atomicAdd(&hp[k >> 1][sym], (k & 1u) ? (1u << 16) : 1u);
                    }
                }
            }

            // 3. Radius-3 local-minimum selection (strictly <= 1 hit per 4-byte lane).
            const unsigned k0_0 = w0;
            const unsigned k0_1 = __funnelshift_r(w0, w1, 8u);
            const unsigned k0_2 = __funnelshift_r(w0, w1, 16u);
            const unsigned k0_3 = __funnelshift_r(w0, w1, 24u);
            const unsigned h0 = k0_0 * 2654435761u;
            const unsigned h1 = k0_1 * 2654435761u;
            const unsigned h2 = k0_2 * 2654435761u;
            const unsigned h3 = k0_3 * 2654435761u;

            const unsigned c_first = __shfl_sync(0xffffffffu, cur_w, 0);
            const bool has_left = (tile_start + chunk_base) >= 4u;
            const unsigned prev_h1 = has_left ? (__funnelshift_r(p_last, c_first, 8u) * 2654435761u) : 0xffffffffu;
            const unsigned prev_h2 = has_left ? (__funnelshift_r(p_last, c_first, 16u) * 2654435761u) : 0xffffffffu;
            const unsigned prev_h3 = has_left ? (__funnelshift_r(p_last, c_first, 24u) * 2654435761u) : 0xffffffffu;

            const unsigned h1_m1 = __shfl_up_sync(0xffffffffu, h1, 1);
            const unsigned h2_m1 = __shfl_up_sync(0xffffffffu, h2, 1);
            const unsigned h3_m1 = __shfl_up_sync(0xffffffffu, h3, 1);
            const unsigned hm3 = (lane > 0u) ? h1_m1 : prev_h1;
            const unsigned hm2 = (lane > 0u) ? h2_m1 : prev_h2;
            const unsigned hm1 = (lane > 0u) ? h3_m1 : prev_h3;

            const unsigned h0_p1 = __shfl_down_sync(0xffffffffu, h0, 1);
            const unsigned h1_p1 = __shfl_down_sync(0xffffffffu, h1, 1);
            const unsigned h2_p1 = __shfl_down_sync(0xffffffffu, h2, 1);
            const unsigned hp0 = (lane < 31u) ? h0_p1 : (w1 * 2654435761u);
            const unsigned hp1 = (lane < 31u) ? h1_p1 : (__funnelshift_r(w1, w2, 8u) * 2654435761u);
            const unsigned hp2 = (lane < 31u) ? h2_p1 : (__funnelshift_r(w1, w2, 16u) * 2654435761u);

            const bool m0 = (h0 < hm3) & (h0 < hm2) & (h0 < hm1) & (h0 <= h1) & (h0 <= h2) & (h0 <= h3);
            const bool m1 = (h1 < hm2) & (h1 < hm1) & (h1 < h0)  & (h1 <= h2) & (h1 <= h3) & (h1 <= hp0);
            const bool m2 = (h2 < hm1) & (h2 < h0)  & (h2 < h1)  & (h2 <= h3) & (h2 <= hp0) & (h2 <= hp1);
            const bool m3 = (h3 < h0)  & (h3 < h1)  & (h3 < h2)  & (h3 <= hp0) & (h3 <= hp1) & (h3 <= hp2);
            const bool rep = ((w0 == w1) || (k0_0 == k0_3)) && ((lane & 1u) == 0u);
            if (m0) { active = true; sel_b = 0u; }
            else if (m1) { active = true; sel_b = 1u; }
            else if (m2) { active = true; sel_b = 2u; }
            else if (m3) { active = true; sel_b = 3u; }
            else if (rep) { active = true; sel_b = 0u; }
        }

        // Single lockstep pass per 512-byte epoch (2 barriers total, zero pass-2 loop).
        unsigned lslot = 0u, ltag = 0u, lpos = 0u, entry = 0u;
        bool matched_before = false;
        bool is_long = false, long_in_tile = false;
        unsigned k0 = 0u, k1 = 0u, k2 = 0u;
        unsigned gpos = 0u, aslot = 0u, atag9 = 0u, tslot = 0u, tentry = 0u;

        if (active) {
            lpos = byte_off + sel_b;
            if (lpos + 8u <= tile_raw) {
                ++my_samp;
                k0 = (sel_b == 0u) ? w0 : __funnelshift_r(w0, w1, sel_b * 8u);
                k1 = (sel_b == 0u) ? w1 : __funnelshift_r(w1, w2, sel_b * 8u);
                const unsigned long long key8 =
                    static_cast<unsigned long long>(k0) |
                    (static_cast<unsigned long long>(k1) << 32);
                const unsigned long long mix8 = key8 * 0x9E3779B97F4A7C15ull;
                lslot = unsigned(mix8 >> 54); // 10-bit slot in [0..1023]
                ltag = unsigned(mix8 >> 37) & 0x1ffffu; // 17-bit tag (27-bit total)
                entry = ((lpos + 1u) << 17) | ltag;

                // True 4 KiB sliding window across the full 16 KiB tile (no 4 KiB warp walls).
                const unsigned prev = tile_tab[lslot];
                const unsigned prev_p1 = prev >> 17;
                if (prev && (prev & 0x1ffffu) == ltag && prev_p1 <= lpos &&
                    (lpos + 1u - prev_p1) <= 4096u) {
                    matched_before = true;
                    ++my_m8;
                }

                // 1-in-4 content-defined sub-selection of radius-3 minima (~1-in-28 spacing).
                gpos = tile_start + lpos;
                if (k0 != k1 && gpos + 12u <= size && ((unsigned(mix8 >> 32)) & 3u) == 0u) {
                    is_long = true;
                    k2 = (sel_b == 0u) ? w2 : __funnelshift_r(w2, w3, sel_b * 8u);
                    const unsigned long long h12 =
                        (mix8 ^ (static_cast<unsigned long long>(k2) * 0xBF58476D1CE4E5B9ull)) *
                        0x94D049BB133111EBull;
                    aslot = unsigned(h12 >> anchor_shift);
                    atag9 = unsigned(h12 >> (anchor_shift - 9u)) & 511u;
                    tslot = aslot & 2047u;
                    tentry = (lpos << 9) | atag9;

                    const unsigned tprev = tile_cd_min[tslot];
                    if (tprev != 0xffffffffu && (tprev & 511u) == atag9 && (tprev >> 9) < lpos) {
                        const unsigned tp = tile_start + (tprev >> 9);
                        if (load4(input + tp) == k0 &&
                            load4(input + tp + 4u) == k1 &&
                            load4(input + tp + 8u) == k2) {
                            long_in_tile = true;
                            ++my_in12;
                        }
                    }
                }
            } else {
                active = false;
            }
        }

        __syncthreads();
        if (active) atomicMax(&tile_tab[lslot], entry);
        if (is_long && !long_in_tile) atomicMin(&tile_cd_min[tslot], tentry);
        __syncthreads();

        if (active && !matched_before) {
            const unsigned after = tile_tab[lslot];
            if ((after & 0x1ffffu) == ltag && (after >> 17) > lpos + 1u) ++my_m8;
        }
        bool emit_global = false;
        if (is_long && !long_in_tile) {
            const unsigned tafter = tile_cd_min[tslot];
            if ((tafter & 511u) == atag9 && (tafter >> 9) < lpos) {
                const unsigned tp = tile_start + (tafter >> 9);
                if (load4(input + tp) == k0 &&
                    load4(input + tp + 4u) == k1 &&
                    load4(input + tp + 8u) == k2) {
                    long_in_tile = true;
                    ++my_in12;
                }
            }
            if (!long_in_tile) {
                const unsigned aentry = (gpos << 9) | atag9;
                if (anchor_table[aslot] > aentry)
                    atomicMin(&anchor_table[aslot], aentry);
                emit_global = true;
            }
        }

        // Warp-aggregated append of first-in-tile anchors to compact global anchor_list.
        const unsigned amask = __ballot_sync(0xffffffffu, emit_global);
        if (amask) {
            const unsigned leader = unsigned(__ffs(amask) - 1);
            const unsigned acnt = unsigned(__popc(amask));
            unsigned base_idx = 0u;
            if (lane == leader)
                base_idx = atomicAdd(&stats->anchor_count, acnt);
            base_idx = __shfl_sync(0xffffffffu, base_idx, leader);
            if (emit_global) {
                const unsigned rank = unsigned(__popc(amask & ((1u << lane) - 1u)));
                const unsigned dst_idx = base_idx + rank;
                if (dst_idx < anchor_cap)
                    anchor_list[dst_idx] = make_uint2(gpos, (aslot << 9) | atag9);
            }
        }
    }

    my_m8 = warp_sum(my_m8);
    my_samp = warp_sum(my_samp);
    my_in12 = warp_sum(my_in12);
    c_raw = warp_sum(c_raw);
    c_d1 = warp_sum(c_d1);
    c_d2 = warp_sum(c_d2);
    c_d4 = warp_sum(c_d4);
    c_x4 = warp_sum(c_x4);
    my_pairs = warp_sum(my_pairs);
    if (lane == 0u) {
        warp_m8[warp] = my_m8;
        warp_samp[warp] = my_samp;
        warp_in12[warp] = my_in12;
        warp_coinc[warp][0] = c_raw;
        warp_coinc[warp][1] = c_d1;
        warp_coinc[warp][2] = c_d2;
        warp_coinc[warp][3] = c_d4;
        warp_coinc[warp][4] = c_x4;
        warp_pairs[warp] = my_pairs;
    }
    __syncthreads();

    // Unpack 2 KiB packed histogram into 4 KiB global batch_hist.
    for (unsigned idx = t; idx < 256u; idx += 128u) {
        const unsigned p01 = hp[0][idx];
        const unsigned p23 = hp[1][idx];
        if (p01 & 0xffffu) atomicAdd(&batch_hist[0 * 256u + idx], p01 & 0xffffu);
        if (p01 >> 16)     atomicAdd(&batch_hist[1 * 256u + idx], p01 >> 16);
        if (p23 & 0xffffu) atomicAdd(&batch_hist[2 * 256u + idx], p23 & 0xffffu);
        if (p23 >> 16)     atomicAdd(&batch_hist[3 * 256u + idx], p23 >> 16);
    }

    if (t == 0u) {
        const unsigned tm8_s = warp_m8[0] + warp_m8[1] + warp_m8[2] + warp_m8[3];
        const unsigned tsamp = warp_samp[0] + warp_samp[1] + warp_samp[2] + warp_samp[3];
        const unsigned tin12 = warp_in12[0] + warp_in12[1] + warp_in12[2] + warp_in12[3];
        const unsigned tm8_est = tsamp ? ((tm8_s * tile_raw) / tsamp) : 0u;
        tile_m8[tile] = tm8_est;
        const unsigned hot = ((tsamp >= 10u && tm8_s >= 2u) || tin12 >= 1u) ? 1u : 0u;
        tile_hot[tile] = hot;
        atomicAdd(&stats->total_m8, tm8_s);
        atomicAdd(&stats->total_samples, tsamp);
        if (tin12) atomicAdd(&stats->any_m12_cnt, tin12);
        if (hot) atomicAdd(&stats->hot_tiles, 1u);

        const unsigned tp = warp_pairs[0] + warp_pairs[1] + warp_pairs[2] + warp_pairs[3];
        if (tp) {
            atomicAdd(&sb_pairs[sb], tp);
            for (unsigned k = 0u; k < coinc_transforms; ++k) {
                const unsigned ck = warp_coinc[0][k] + warp_coinc[1][k] +
                                    warp_coinc[2][k] + warp_coinc[3][k];
                if (ck) atomicAdd(&sb_coinc[sb * coinc_transforms + k], ck);
            }
        }
    }
}

// Stage 0B: Compact-list long-anchor verification with 9-bit tag guard and early-ranked exit.
__global__ void probe_long_anchors_fast(const byte *input, unsigned size,
                                        const unsigned *anchor_table,
                                        const uint2 *anchor_list, unsigned anchor_cap,
                                        unsigned *tile_hot, BatchProbeStats *stats) {
    if (stats->ranked_early) return;
    const unsigned n = min(stats->anchor_count, anchor_cap);
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    unsigned my_any12 = 0u, my_nl12 = 0u;
    for (unsigned i = tid; i < n; i += stride) {
        const uint2 item = anchor_list[i];
        const unsigned gpos = item.x;
        const unsigned slot = item.y >> 9;
        const unsigned tag9 = item.y & 511u;
        const unsigned prev_entry = anchor_table[slot];
        if ((prev_entry & 511u) != tag9) continue;
        const unsigned prev = prev_entry >> 9;
        if (prev >= gpos) continue;
        if (load4(input + prev) == load4(input + gpos) &&
            load4(input + prev + 4u) == load4(input + gpos + 4u) &&
            load4(input + prev + 8u) == load4(input + gpos + 8u)) {
            ++my_any12;
            const unsigned cur_tile = gpos >> 14;
            if ((prev >> 14) == cur_tile) {
                if (!tile_hot[cur_tile]) {
                    if (atomicExch(&tile_hot[cur_tile], 1u) == 0u)
                        atomicAdd(&stats->hot_tiles, 1u);
                }
            } else {
                ++my_nl12;
            }
        }
    }
    my_any12 = warp_sum(my_any12);
    my_nl12 = warp_sum(my_nl12);
    if ((threadIdx.x & 31u) == 0u) {
        if (my_any12) atomicAdd(&stats->any_m12_cnt, my_any12);
        if (my_nl12) atomicAdd(&stats->nonlocal_m12_cnt, my_nl12);
    }
}

__device__ __forceinline__ float term_entropy(unsigned c, float total) {
    if (!c) return 0.0f;
    const float fc = float(c);
    return fc * __log2f(total / fc);
}

__device__ __forceinline__ float block_sum_f(float val, float *smem_warps) {
    for (int stride = 16; stride; stride >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, stride);
    if ((threadIdx.x & 31u) == 0u) smem_warps[threadIdx.x >> 5] = val;
    __syncthreads();
    if (threadIdx.x < 8u) {
        float total = smem_warps[threadIdx.x];
        for (int stride = 4; stride; stride >>= 1)
            total += __shfl_down_sync(0xffu, total, stride);
        if (threadIdx.x == 0u) smem_warps[0] = total;
    }
    __syncthreads();
    const float result = smem_warps[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ unsigned block_sum_u(unsigned val, unsigned *smem_warps) {
    val = warp_sum(val);
    if ((threadIdx.x & 31u) == 0u) smem_warps[threadIdx.x >> 5] = val;
    __syncthreads();
    if (threadIdx.x < 8u) {
        unsigned total = smem_warps[threadIdx.x];
        for (int stride = 4; stride; stride >>= 1)
            total += __shfl_down_sync(0xffu, total, stride);
        if (threadIdx.x == 0u) smem_warps[0] = total;
    }
    __syncthreads();
    const unsigned result = smem_warps[0];
    __syncthreads();
    return result;
}

__global__ void decide_batch_route_early(unsigned size, unsigned num_sb,
                                         const unsigned *batch_hist,
                                         const unsigned *sb_coinc, const unsigned *sb_pairs,
                                         BatchProbeStats *stats) {
    const unsigned t = threadIdx.x; // 256 threads, 1 per byte symbol
    const unsigned c0 = batch_hist[0 * 256u + t];
    const unsigned c1 = batch_hist[1 * 256u + t];
    const unsigned c2 = batch_hist[2 * 256u + t];
    const unsigned c3 = batch_hist[3 * 256u + t];
    const unsigned c_even = c0 + c2;
    const unsigned c_odd = c1 + c3;
    const unsigned c_all = c_even + c_odd;

    __shared__ float sw[8];
    __shared__ unsigned uw[8];
    const unsigned n0 = block_sum_u(c0, uw);
    const unsigned n1 = block_sum_u(c1, uw);
    const unsigned n2 = block_sum_u(c2, uw);
    const unsigned n3 = block_sum_u(c3, uw);
    const unsigned n_even = n0 + n2;
    const unsigned n_odd = n1 + n3;
    const unsigned n_all = n_even + n_odd;

    const unsigned d_all = block_sum_u(c_all ? 1u : 0u, uw);
    const unsigned d_e = block_sum_u(c_even ? 1u : 0u, uw);
    const unsigned d_o = block_sum_u(c_odd ? 1u : 0u, uw);
    const unsigned d0 = block_sum_u(c0 ? 1u : 0u, uw);
    const unsigned d1 = block_sum_u(c1 ? 1u : 0u, uw);
    const unsigned d2 = block_sum_u(c2 ? 1u : 0u, uw);
    const unsigned d3 = block_sum_u(c3 ? 1u : 0u, uw);

    const float b0 = block_sum_f(term_entropy(c_all, float(max(1u, n_all))), sw);
    const float bs2 =
        block_sum_f(term_entropy(c_even, float(max(1u, n_even))) +
                    term_entropy(c_odd, float(max(1u, n_odd))), sw);
    const float bs4 =
        block_sum_f(term_entropy(c0, float(max(1u, n0))) +
                    term_entropy(c1, float(max(1u, n1))) +
                    term_entropy(c2, float(max(1u, n2))) +
                    term_entropy(c3, float(max(1u, n3))), sw);

    if (t == 0u) {
        const bool sampled = size >= 65536u;
        const float mm_coeff = sampled ? (1.0f / (2.0f * 0.69314718f)) : 0.0f;
        const auto mm_bits = [&](unsigned diff) -> float {
            return (diff > 1u) ? (float(diff - 1u) * mm_coeff) : 0.0f;
        };
        const float inv_n = 1.0f / float(max(1u, n_all));
        const float h0 = min(8.0f, (b0 + mm_bits(d_all)) * inv_n);
        const float hs2 = min(8.0f, (bs2 + mm_bits(d_e) + mm_bits(d_o)) * inv_n);
        const float hs4 = min(8.0f, (bs4 + mm_bits(d0) + mm_bits(d1) + mm_bits(d2) + mm_bits(d3)) * inv_n);
        const float stride_gain = max(0.0f, h0 - min(hs2, hs4));
        const float stride_gain_bytes = (stride_gain * 0.125f) * float(size);

        // In FULG v16, ranked LZ already uses 256 KiB super-blocks and 512 KiB shared
        // table groups, so only stride-entropy gain plus ~1 KiB/SB framing separates routes.
        const float fast_advantage_bytes = 1.25f * stride_gain_bytes + float(num_sb) * 1024.0f;

        const float m8_rate = float(stats->total_m8) / float(max(1u, stats->total_samples));
        const bool ranked_early = (m8_rate >= 0.045f) &&
                                  (m8_rate * float(size) > fast_advantage_bytes);
        stats->fast_advantage_bytes = fast_advantage_bytes;
        stats->ranked_early = ranked_early ? 1u : 0u;

        // Conservative pre-check for pure-verbatim incompressible exit:
        // requires zero local hot tiles, negligible m8 collisions (17-bit tag allows ~4.5/8 MiB),
        // high raw/s2/s4 entropy, and Rényi-H2 coincidence consistency across all 5 transforms.
        const unsigned m8_noise_lim = max(4u, size >> 17);
        bool verb_ok = (!ranked_early) && (size >= 65536u) &&
                       (stats->hot_tiles == 0u) && (stats->total_m8 <= m8_noise_lim) &&
                       (min(h0, min(hs2, hs4)) >= 7.975f);
        if (verb_ok) {
            unsigned tot_pairs = 0u;
            unsigned tot_coinc[coinc_transforms] = {};
            for (unsigned sb = 0u; sb < num_sb; ++sb) {
                const unsigned sb_start_off = sb * superblock_size;
                const unsigned sb_raw = min(superblock_size, size - sb_start_off);
                if (sb_raw >= 128u && sb_raw < 16384u) { verb_ok = false; break; }
                if (sb_raw < 128u) continue;
                const unsigned np = sb_pairs[sb];
                if (np < 1024u) { verb_ok = false; break; }
                tot_pairs += np;
                const float exp_sb = float(np) * (1.0f / 256.0f);
                const float lim_sb = exp_sb + 4.0f * sqrtf(exp_sb);
                for (unsigned k = 0u; k < coinc_transforms; ++k) {
                    const unsigned ck = sb_coinc[sb * coinc_transforms + k];
                    tot_coinc[k] += ck;
                    if (float(ck) > lim_sb) verb_ok = false;
                }
                if (!verb_ok) break;
            }
            if (verb_ok && tot_pairs > 0u) {
                const float exp_tot = float(tot_pairs) * (1.0f / 256.0f);
                const float lim_tot = exp_tot + 3.5f * sqrtf(exp_tot);
                for (unsigned k = 0u; k < coinc_transforms; ++k) {
                    if (float(tot_coinc[k]) > lim_tot) verb_ok = false;
                }
            } else {
                verb_ok = false;
            }
        }
        stats->verbatim_candidate = verb_ok ? 1u : 0u;
    }
}

template<bool device_output>
__global__ void scan_batch_bcj(const byte *input, unsigned size, BatchProbeStats *stats) {
    // Replicate the cheap gate from immutable probe counts so every CTA can
    // start independently. Only CTA zero publishes the preliminary route.
    const unsigned tid = threadIdx.x;
    __shared__ unsigned s_dec;
    if (tid == 0u) {
        if (stats->ranked_early) {
            s_dec = route_ranked;
        } else {
            const float fast_advantage_bytes = stats->fast_advantage_bytes;
            const float m8_rate = float(stats->total_m8) / float(max(1u, stats->total_samples));
            const unsigned any12 = stats->any_m12_cnt;
            const unsigned nl12 = stats->nonlocal_m12_cnt;
            const float any_m12_bytes = float(any12) * 28.0f;
            const float nonlocal_m12_bytes = float(nl12) * 28.0f;

            const bool pure_long_copy = (nonlocal_m12_bytes >= max(4096.0f, 0.002f * float(size))) &&
                                        (nl12 * 4u >= any12 * 3u) &&
                                        (nonlocal_m12_bytes > 0.8f * fast_advantage_bytes);
            const float dense_bytes = max(any_m12_bytes, m8_rate * float(size));
            const bool rich_lz = (nonlocal_m12_bytes >= max(8192.0f, 0.012f * float(size)) ||
                                  any_m12_bytes >= 0.035f * float(size) || m8_rate >= 0.045f) &&
                                 (dense_bytes > fast_advantage_bytes);
            const bool mixed_copies = nonlocal_m12_bytes >= 0.03125f * float(size) &&
                                      m8_rate >= 0.0625f && dense_bytes > 0.75f * fast_advantage_bytes;
            const bool use_ranked = pure_long_copy || rich_lz || mixed_copies;

            if (use_ranked) {
                s_dec = route_ranked;
            } else if (stats->verbatim_candidate && any12 == 0u && stats->hot_tiles == 0u) {
                s_dec = route_verbatim;
            } else {
                unsigned dec = route_fast | (stats->hot_tiles ? route_has_hot_flag : 0u);
                if constexpr (device_output) {
                    if (stats->hot_tiles >= max_tiles_per_batch / 2u) dec |= route_dense_hot_flag;
                }
                s_dec = dec;
            }
        }
        if (blockIdx.x == 0u) stats->route_decision = s_dec;
    }
    __syncwarp();

    if (s_dec == route_ranked && size >= 262144u && tid < bcj_slices_per_block) {
        const unsigned slice = blockIdx.x * bcj_slices_per_block + tid;
        const unsigned s = unsigned((size_t(slice) * size) >> 8);
        const unsigned slice_end = unsigned((size_t(slice + 1u) * size) >> 8);
        const unsigned lim = min(min(s + 1024u, slice_end), size - 4u);
        unsigned i = s;
        unsigned thits = 0u;
        auto has_zero_b = [](unsigned v) -> bool {
            return ((v - 0x01010101u) & ~v & 0x80808080u) != 0u;
        };
        while (i < lim && thits < 32u) {
            if ((i & 3u) == 0u && i + 8u <= size && i + 4u <= lim) {
                const unsigned w = *reinterpret_cast<const unsigned *>(input + i);
                if (!has_zero_b(w ^ 0xe8e8e8e8u) && !has_zero_b(w ^ 0xe9e9e9e9u)) {
                    i += 4u;
                    continue;
                }
            }
            const byte b = input[i];
            if (b == 0xe8u || b == 0xe9u) {
                const byte b4 = input[i + 4u];
                if (b4 == 0x00u || b4 == 0xffu) {
                    const unsigned rel = unsigned(input[i + 1u]) | (unsigned(input[i + 2u]) << 8) |
                                         (unsigned(input[i + 3u]) << 16) | (unsigned(b4) << 24);
                    const unsigned ab = rel + i + 5u;
                    const unsigned hr = (rel * 2654435761u) >> 17;
                    const unsigned ha = (ab * 2654435761u) >> 17;
                    atomicOr(&stats->rel_bits[hr >> 5], 1u << (hr & 31u));
                    atomicOr(&stats->abs_bits[ha >> 5], 1u << (ha & 31u));
                    ++thits;
                    i += 5u;
                    continue;
                }
            }
            ++i;
        }
        atomicAdd(&stats->bcj_hits, thits);
        atomicAdd(&stats->bcj_scanned, i - s);
    }
}

// Same-stream kernel boundary completes the global Bloom union before popcount.
__global__ void decide_batch_route_final(unsigned size, BatchProbeStats *stats, unsigned *out_route) {
    const unsigned tid = threadIdx.x;
    __shared__ unsigned s_dec;
    __shared__ unsigned uw[8];
    if (tid == 0u) s_dec = stats->route_decision;
    __syncthreads();
    if (s_dec == route_ranked && size >= 262144u) {
        unsigned pr = 0u, pa = 0u;
        for (unsigned k = tid; k < 1024u; k += 256u) {
            pr += unsigned(__popc(stats->rel_bits[k]));
            pa += unsigned(__popc(stats->abs_bits[k]));
        }
        const unsigned ur = block_sum_u(pr, uw);
        const unsigned ua = block_sum_u(pa, uw);
        if (tid == 0u) {
            const unsigned tot_hits = stats->bcj_hits;
            const unsigned tot_scanned = stats->bcj_scanned;
            if (tot_hits >= 512u && tot_hits * 512u >= tot_scanned && ua * 100u < ur * 68u) {
                s_dec |= route_bcj_flag;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        stats->route_decision = s_dec;
        *out_route = s_dec;
    }
}

// Single-kernel verbatim superblock packer for route_verbatim (fused coalesced copy + Adler-32).
template<bool device_output>
__global__ void pack_verbatim_sb(const byte *input, unsigned size, byte *packed,
                                const size_t *archive_cursor) {
    if constexpr (device_output) {
        if (archive_cursor) packed += *archive_cursor;
    }
    const unsigned sb = blockIdx.x;
    const unsigned sb_start_off = sb * superblock_size;
    if (sb_start_off >= size) return;
    const unsigned sb_raw = min(superblock_size, size - sb_start_off);
    const byte *const src = input + sb_start_off;
    byte *const rec_dst = packed + size_t(sb) * (superblock_size + record);
    byte *const body_dst = rec_dst + record;
    const unsigned tid = threadIdx.x; // 256 threads

    const unsigned words = sb_raw >> 2;
    const auto *const src32 = reinterpret_cast<const unsigned *>(src);
    auto *const dst32 = reinterpret_cast<unsigned *>(body_dst);
    const bool aligned = !device_output || (reinterpret_cast<uintptr_t>(body_dst) & 3u) == 0u;
    unsigned my_a = 0u;
    unsigned long long my_b = 0ull;
    for (unsigned w = tid; w < words; w += 256u) {
        const unsigned val = src32[w];
        if (aligned) dst32[w] = val;
        else put32(body_dst + (w << 2), val);
        const unsigned b0 = val & 255u;
        const unsigned b1 = (val >> 8) & 255u;
        const unsigned b2 = (val >> 16) & 255u;
        const unsigned b3 = val >> 24;
        const unsigned s4 = b0 + b1 + b2 + b3;
        my_a += s4;
        const unsigned rem = sb_raw - (w << 2);
        my_b += static_cast<unsigned long long>(rem) * s4 - (b1 + 2u * b2 + 3u * b3);
    }
    if (tid == 0u) {
        for (unsigned p = words << 2; p < sb_raw; ++p) {
            const unsigned v = src[p];
            body_dst[p] = byte(v);
            my_a += v;
            my_b += static_cast<unsigned long long>(sb_raw - p) * v;
        }
    }

    my_a = warp_sum(my_a);
    const unsigned wb = warp_sum(unsigned(my_b % 65521ull));
    __shared__ unsigned sa[8], sb_w[8];
    if ((tid & 31u) == 0u) {
        sa[tid >> 5] = my_a;
        sb_w[tid >> 5] = wb % 65521u;
    }
    __syncthreads();
    if (tid == 0u) {
        unsigned tot_a = 1u;
        unsigned tot_b = sb_raw % 65521u;
        for (unsigned i = 0u; i < 8u; ++i) {
            tot_a += sa[i];
            tot_b += sb_w[i];
        }
        put32(rec_dst, sb_raw);
        put32(rec_dst + 4u, sb_raw);
        put32(rec_dst + 8u, ((tot_b % 65521u) << 16) | (tot_a % 65521u));
    }
}

__device__ __forceinline__ float estimate_model_bytes(unsigned count, float *sw, unsigned *uw,
                                                      bool miller_madow, float scale_factor) {
    const unsigned n = block_sum_u(count, uw);
    if (!n) return 0.0f;
    const unsigned diff = block_sum_u(count ? 1u : 0u, uw);
    const float raw_bits = block_sum_f(term_entropy(count, float(n)), sw);
    float bits = raw_bits;
    if (miller_madow && diff > 1u)
        bits += float(diff - 1u) / (2.0f * 0.69314718f);
    bits *= scale_factor;
    const float table_bytes = (diff <= 1u) ? 2.0f : float(1u + min(260u, 32u + diff + (diff >> 3)));
    return bits * 0.125f + table_bytes;
}

__device__ void normalize_model_12bit(const unsigned *hist, uint16_t *out_freq,
                                      uint16_t *out_start, unsigned *out_recip,
                                      unsigned *uw, unsigned *s_freq, unsigned *s_best_idx) {
    const unsigned t = threadIdx.x; // 256 threads
    const unsigned c = hist[t];
    const unsigned total = block_sum_u(c, uw);
    const unsigned diff = block_sum_u(c ? 1u : 0u, uw);

    unsigned f = 0u;
    if (diff == 1u) {
        f = c ? ans12_scale : 0u;
    } else if (total > 0u) {
        if (c) {
            const unsigned long long num =
                static_cast<unsigned long long>(c) * ans12_scale + (total >> 1);
            f = unsigned(num / total);
            if (!f) f = 1u;
        }
        unsigned sum_f = block_sum_u(f, uw);
        if (sum_f > ans12_scale + 32u) {
            const unsigned ones = block_sum_u(f == 1u ? 1u : 0u, uw);
            const unsigned large_c = block_sum_u(f > 1u ? c : 0u, uw);
            if (large_c > 0u && ans12_scale > ones) {
                if (f > 1u) {
                    const unsigned long long num =
                        static_cast<unsigned long long>(c) * (ans12_scale - ones) + (large_c >> 1);
                    f = unsigned(num / large_c);
                    if (!f) f = 1u;
                }
                sum_f = block_sum_u(f, uw);
            }
        }
        s_freq[t] = f;
        __syncthreads();

        // Deterministic integer KL-greedy adjustment until sum == 4096.
        __shared__ unsigned long long warp_score[8];
        __shared__ unsigned warp_sym[8];
        int delta = int(ans12_scale) - int(sum_f);
        while (delta != 0) {
            const unsigned cur_f = s_freq[t];
            unsigned long long score;
            if (delta > 0) {
                score = c ? ((static_cast<unsigned long long>(c) << 24) / (2u * cur_f + 1u)) : 0ull;
            } else {
                score = (cur_f > 1u)
                            ? ((static_cast<unsigned long long>(c) << 24) / (2u * cur_f - 1u))
                            : ~0ull;
            }
            unsigned best_sym = t;
            unsigned long long best_score = score;
            const unsigned lane = t & 31u;
            for (int stride = 16; stride; stride >>= 1) {
                const unsigned long long os = __shfl_down_sync(0xffffffffu, best_score, stride);
                const unsigned oi = __shfl_down_sync(0xffffffffu, best_sym, stride);
                const bool take = delta > 0
                    ? (os > best_score || (os == best_score && oi < best_sym))
                    : (os < best_score || (os == best_score && oi > best_sym));
                if (take) { best_score = os; best_sym = oi; }
            }
            if (lane == 0u) {
                warp_score[t >> 5] = best_score;
                warp_sym[t >> 5] = best_sym;
            }
            __syncthreads();
            if (t == 0u) {
                unsigned winner = warp_sym[0];
                unsigned long long wscore = warp_score[0];
                for (unsigned w = 1u; w < 8u; ++w) {
                    const unsigned long long os = warp_score[w];
                    const unsigned oi = warp_sym[w];
                    const bool take = delta > 0
                        ? (os > wscore || (os == wscore && oi < winner))
                        : (os < wscore || (os == wscore && oi > winner));
                    if (take) { wscore = os; winner = oi; }
                }
                s_freq[winner] = delta > 0 ? (s_freq[winner] + 1u) : (s_freq[winner] - 1u);
                *s_best_idx = winner;
            }
            __syncthreads();
            delta += (delta > 0) ? -1 : 1;
        }
        f = s_freq[t];
    }

    s_freq[t] = f;
    __syncthreads();
    // Exclusive prefix sum for start[0..255] across 8 warps.
    unsigned warp_tot = 0u;
    const unsigned lane_off = warp_exclusive_sum(f, warp_tot);
    if ((t & 31u) == 0u) uw[t >> 5] = warp_tot;
    __syncthreads();
    if (t == 0u) {
        unsigned acc = 0u;
        for (unsigned w = 0u; w < 8u; ++w) {
            const unsigned tmp = uw[w];
            uw[w] = acc;
            acc += tmp;
        }
    }
    __syncthreads();
    const unsigned st = uw[t >> 5] + lane_off;
    out_freq[t] = uint16_t(f);
    out_start[t] = uint16_t(st);
    out_recip[t] = (f > 1u && f < ans12_scale) ? unsigned((1ull << 32) / f) : 0u;
    __syncthreads();
}

} // namespace ae
#include "structured_entropy.cuh"
namespace ae {

__device__ __forceinline__ void copy_bytes_fast(byte *dst, const byte *src, unsigned n,
                                                unsigned tid, unsigned stride) {
    if (n < 16u) {
        for (unsigned i = tid; i < n; i += stride) dst[i] = src[i];
        return;
    }
    const unsigned dst_mis = unsigned(reinterpret_cast<uintptr_t>(dst) & 3u);
    const unsigned head = dst_mis ? (4u - dst_mis) : 0u;
    if (tid < head) dst[tid] = src[tid];
    dst += head;
    src += head;
    n -= head;

    const unsigned words = n >> 2;
    const unsigned tail_off = words << 2;
    const unsigned src_mis = unsigned(reinterpret_cast<uintptr_t>(src) & 3u);
    auto *const dst32 = reinterpret_cast<unsigned *>(dst);
    if (src_mis == 0u) {
        const auto *const src32 = reinterpret_cast<const unsigned *>(src);
        for (unsigned i = tid; i < words; i += stride) dst32[i] = src32[i];
        for (unsigned i = tail_off + tid; i < n; i += stride) dst[i] = src[i];
    } else {
        // Keep every 4-byte aligned load strictly inside [src, src + n).
        if (tid < 4u) dst[tid] = src[tid];
        const unsigned safe_words = (n - tail_off >= 4u - src_mis) ? words : (words - 1u);
        const auto *const src32 = reinterpret_cast<const unsigned *>(src - src_mis);
        const unsigned shift = src_mis * 8u;
        for (unsigned i = 1u + tid; i < safe_words; i += stride)
            dst32[i] = __funnelshift_r(src32[i], src32[i + 1u], shift);
        const unsigned rem_start = safe_words << 2;
        for (unsigned i = rem_start + tid; i < n; i += stride) dst[i] = src[i];
    }
}

template<int Transform>
__device__ __forceinline__ void encode_group_warp(
    const byte *src, unsigned sb_raw, unsigned first, unsigned last,
    const unsigned *my_fs, const unsigned *my_rc,
    uint16_t *sbuf, uint16_t *stage_end_u16,
    unsigned *out_states, unsigned *out_words,
    unsigned *out_adler_a, unsigned *out_adler_b) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned chunk_len = last - first;
    const unsigned full_stripes = chunk_len >> 5;
    const unsigned tail = chunk_len & 31u;
    const unsigned aligned_end = first + (full_stripes << 5);

    uint16_t *g_out = stage_end_u16;
    unsigned s_pos = 256u;
    unsigned state = ans16_lower;
    unsigned adler_sum = 0u;
    unsigned adler_idx_sum = 0u;

    // 1. Optional partial trailing stripe (only on last group when sb_raw % 32 != 0).
    if (tail) {
        bool emit = false;
        uint16_t word = 0u;
        bool non_const = false;
        unsigned f = 0u, st = 0u, rc = 0u;
        if (lane < tail) {
            const unsigned pos = aligned_end + lane;
            const unsigned cur = src[pos];
            adler_sum += cur;
            adler_idx_sum += cur * full_stripes;
            unsigned sym = cur;
            if constexpr (Transform == 6) {
                if (pos >= 1u) sym = (cur - src[pos - 1u]) & 0xffu;
            } else if constexpr (Transform == 3) {
                if (pos >= 2u) sym = (cur - src[pos - 2u]) & 0xffu;
            } else if constexpr (Transform == 4) {
                if (pos >= 4u) sym = (cur - src[pos - 4u]) & 0xffu;
            } else if constexpr (Transform == 5) {
                if (pos >= 4u) sym = cur ^ src[pos - 4u];
            }
            const unsigned fs = my_fs[sym];
            f = fs >> 16;
            st = fs & 0xffffu;
            rc = my_rc[sym];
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
                sbuf[s_pos + rank] = word;
            }
        }
        if (non_const) {
            unsigned q = (f == 1u) ? state : __umulhi(state, rc);
            unsigned rem = state - q * f;
            if (rem >= f) { ++q; rem -= f; }
            state = (q << ans12_bits) + rem + st;
        }
    }

    // 2. Main loop over complete 32-byte stripes in reverse order, 100% coalesced.
    if (full_stripes) {
        const unsigned last_base = first + (full_stripes - 1u) * 32u;
        unsigned cur = src[last_base + lane];
        unsigned next_lo = 0u;
        if (full_stripes > 1u) {
            next_lo = src[last_base - 32u + lane];
        } else if constexpr (Transform != 0) {
            if (first > 0u) next_lo = src[last_base - 32u + lane];
        }

        for (int step = int(full_stripes) - 1; step >= 0; --step) {
            const unsigned base = first + unsigned(step) * 32u;
            unsigned prefetch = 0u;
            if (step > 1) {
                prefetch = src[base - 64u + lane];
            } else if constexpr (Transform != 0) {
                if (step == 1 && first > 0u) prefetch = src[base - 64u + lane];
            }

            adler_sum += cur;
            adler_idx_sum += cur * unsigned(step);

            unsigned sym = cur;
            if constexpr (Transform == 6) {
                const unsigned p_in = __shfl_up_sync(0xffffffffu, cur, 1);
                const unsigned p_lo = __shfl_sync(0xffffffffu, next_lo, 31);
                const unsigned p = (lane >= 1u) ? p_in : p_lo;
                if (base + lane >= 1u) sym = (cur - p) & 0xffu;
            } else if constexpr (Transform == 3) {
                const unsigned p_in = __shfl_up_sync(0xffffffffu, cur, 2);
                const unsigned p_lo = __shfl_sync(0xffffffffu, next_lo, (lane + 30u) & 31u);
                const unsigned p = (lane >= 2u) ? p_in : p_lo;
                if (base + lane >= 2u) sym = (cur - p) & 0xffu;
            } else if constexpr (Transform == 4 || Transform == 5) {
                const unsigned p_in = __shfl_up_sync(0xffffffffu, cur, 4);
                const unsigned p_lo = __shfl_sync(0xffffffffu, next_lo, (lane + 28u) & 31u);
                const unsigned p = (lane >= 4u) ? p_in : p_lo;
                if (base + lane >= 4u) {
                    if constexpr (Transform == 4) sym = (cur - p) & 0xffu;
                    else sym = cur ^ p;
                }
            }

            cur = next_lo;
            next_lo = prefetch;

            const unsigned fs = my_fs[sym];
            const unsigned f = fs >> 16;
            const unsigned st = fs & 0xffffu;
            const unsigned rc = my_rc[sym];

            const bool non_const = (f != ans12_scale);
            const bool emit = non_const && (state >= (f << 20));
            const uint16_t word = uint16_t(state);
            if (emit) state >>= 16;

            if (non_const) {
                unsigned q = (f == 1u) ? state : __umulhi(state, rc);
                unsigned rem = state - q * f;
                if (rem >= f) { ++q; rem -= f; }
                state = (q << ans12_bits) + rem + st;
            }

            const unsigned emit_mask = __ballot_sync(0xffffffffu, emit);
            const unsigned emit_cnt = __popc(emit_mask);
            if (emit_cnt) {
                s_pos -= emit_cnt;
                if (emit) {
                    const unsigned rank = __popc(emit_mask & ((1u << lane) - 1u));
                    sbuf[s_pos + rank] = word;
                }
                if (s_pos <= 128u) {
                    __syncwarp();
                    g_out -= 128u;
                    reinterpret_cast<uint2 *>(g_out)[lane] =
                        reinterpret_cast<const uint2 *>(sbuf + 128u)[lane];
                    __syncwarp();
                    const unsigned rem_w = 128u - s_pos;
                    if (lane < rem_w) sbuf[256u - rem_w + lane] = sbuf[s_pos + lane];
                    __syncwarp();
                    s_pos += 128u;
                }
            }
        }
    }

    // 3. Flush remaining buffered 16-bit words and publish states + Adler-32 partial sums.
    const unsigned rem_w = 256u - s_pos;
    if (rem_w) {
        __syncwarp();
        g_out -= rem_w;
        for (unsigned i = lane; i < rem_w; i += 32u) g_out[i] = sbuf[s_pos + i];
    }
    out_states[lane] = state;

    const unsigned long long my_b = adler_sum
        ? (static_cast<unsigned long long>(sb_raw - first - lane) * adler_sum -
           32ull * static_cast<unsigned long long>(adler_idx_sum))
        : 0ull;
    const unsigned wa = warp_sum(adler_sum);
    const unsigned wb = warp_sum(unsigned(my_b % 65521ull));
    if (lane == 0u) {
        *out_words = unsigned(stage_end_u16 - g_out);
        *out_adler_a = wa % 65521u;
        *out_adler_b = wb % 65521u;
    }
}

__device__ __forceinline__ void encode_group_warp_rgb(
    const byte *src, unsigned sb_raw, unsigned first, unsigned last,
    const unsigned (&tab_fs)[4][256], const unsigned (&tab_rc)[4][256],
    uint16_t *sbuf, uint16_t *stage_end_u16,
    unsigned *out_states, unsigned *out_words,
    unsigned *out_adler_a, unsigned *out_adler_b) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned chunk_len = last - first;
    const unsigned full_stripes = chunk_len >> 5;
    const unsigned tail = chunk_len & 31u;
    const unsigned aligned_end = first + (full_stripes << 5);
    const unsigned full_rgb = (sb_raw / 3u) * 3u;

    auto rgb_c = [&](unsigned p) -> unsigned {
        if (p >= full_rgb) return src[p];
        const unsigned r = p % 3u;
        if (r == 0u) return (unsigned(src[p]) - unsigned(src[p + 1u])) & 255u;
        if (r == 1u) return src[p];
        return (unsigned(src[p]) - unsigned(src[p - 1u])) & 255u;
    };

    uint16_t *g_out = stage_end_u16;
    unsigned s_pos = 256u;
    unsigned state = ans16_lower;
    unsigned adler_sum = 0u;
    unsigned adler_idx_sum = 0u;

    auto step_pos = [&](unsigned pos, unsigned step_idx, bool active) {
        bool emit = false;
        uint16_t word = 0u;
        bool non_const = false;
        unsigned f = 0u, st = 0u, rc = 0u;
        if (active) {
            const unsigned cur = src[pos];
            adler_sum += cur;
            adler_idx_sum += cur * step_idx;
            const unsigned c = rgb_c(pos);
            const unsigned p = (pos >= 3u) ? rgb_c(pos - 3u) : 0u;
            const unsigned sym = (c - p) & 255u;
            const unsigned m = pos % 3u;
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
                sbuf[s_pos + rank] = word;
            }
            if (s_pos <= 128u) {
                __syncwarp();
                g_out -= 128u;
                reinterpret_cast<uint2 *>(g_out)[lane] =
                    reinterpret_cast<const uint2 *>(sbuf + 128u)[lane];
                __syncwarp();
                const unsigned rem_w = 128u - s_pos;
                if (lane < rem_w) sbuf[256u - rem_w + lane] = sbuf[s_pos + lane];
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

    if (tail) step_pos(aligned_end + lane, full_stripes, lane < tail);
    for (int step = int(full_stripes) - 1; step >= 0; --step) {
        step_pos(first + unsigned(step) * 32u + lane, unsigned(step), true);
    }

    const unsigned rem_w = 256u - s_pos;
    if (rem_w) {
        __syncwarp();
        g_out -= rem_w;
        for (unsigned i = lane; i < rem_w; i += 32u) g_out[i] = sbuf[s_pos + i];
    }
    out_states[lane] = state;

    const unsigned long long my_b = adler_sum
        ? (static_cast<unsigned long long>(sb_raw - first - lane) * adler_sum -
           32ull * static_cast<unsigned long long>(adler_idx_sum))
        : 0ull;
    const unsigned wa = warp_sum(adler_sum);
    const unsigned wb = warp_sum(unsigned(my_b % 65521ull));
    if (lane == 0u) {
        *out_words = unsigned(stage_end_u16 - g_out);
        *out_adler_a = wa % 65521u;
        *out_adler_b = wb % 65521u;
    }
}

__global__ __launch_bounds__(par_warps_per_cta * 32, 8)
void direct_rans_encode_parallel(const byte *input, unsigned size,
                                 const FastSBInfo *sb_info, const uint16_t *sb_freq,
                                 const uint16_t *sb_start, const unsigned *sb_recip,
                                 byte *stage_base, unsigned *group_words,
                                 unsigned *group_states, unsigned *group_adler_a,
                                 unsigned *group_adler_b, const unsigned *any_direct) {
    if (!*any_direct) return;
    const unsigned sb = blockIdx.x / par_ctas_per_sb;
    const unsigned cta_in_sb = blockIdx.x % par_ctas_per_sb;
    const unsigned sb_start_off = sb * superblock_size;
    if (sb_start_off >= size) return;

    const FastSBInfo info = sb_info[sb];
    if (info.mode != sb_mode_direct_rans) return;

    const unsigned sb_raw = min(superblock_size, size - sb_start_off);
    const unsigned G = info.lanes_count;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned g = cta_in_sb * par_warps_per_cta + warp;
    const byte *const src = input + sb_start_off;
    const unsigned blocks32 = sb_raw >> 5;

    if (info.mode == sb_mode_verbatim) {
        if (g >= G) return;
        const unsigned first = (g * blocks32 / G) * 32u;
        const unsigned last = (g + 1u == G) ? sb_raw : ((g + 1u) * blocks32 / G) * 32u;
        const unsigned chunk_len = last - first;
        const unsigned full_stripes = chunk_len >> 5;
        const unsigned aligned_end = first + (full_stripes << 5);
        unsigned adler_sum = 0u, adler_idx_sum = 0u;
        for (unsigned step = 0u; step < full_stripes; ++step) {
            const unsigned cur = src[first + step * 32u + lane];
            adler_sum += cur;
            adler_idx_sum += cur * step;
        }
        if (aligned_end + lane < last) {
            const unsigned cur = src[aligned_end + lane];
            adler_sum += cur;
            adler_idx_sum += cur * full_stripes;
        }
        const unsigned long long my_b = adler_sum
            ? (static_cast<unsigned long long>(sb_raw - first - lane) * adler_sum -
               32ull * static_cast<unsigned long long>(adler_idx_sum))
            : 0ull;
        const unsigned wa = warp_sum(adler_sum);
        const unsigned wb = warp_sum(unsigned(my_b % 65521ull));
        if (lane == 0u) {
            const unsigned gidx = sb * par_max_groups + g;
            group_adler_a[gidx] = wa % 65521u;
            group_adler_b[gidx] = wb % 65521u;
        }
        return;
    }

    __shared__ unsigned tab_fs[4][256];
    __shared__ unsigned tab_rc[4][256];
    alignas(16) __shared__ uint16_t sbuf[par_warps_per_cta][256];

    const unsigned models = info.num_models;
    const unsigned total_entries = models * 256u;
    const unsigned sb_tab_base = sb * 4u * 256u;
    for (unsigned idx = tid; idx < total_entries; idx += par_warps_per_cta * 32u) {
        const unsigned m = idx >> 8;
        const unsigned s = idx & 255u;
        const unsigned goff = sb_tab_base + idx;
        tab_fs[m][s] = (unsigned(sb_freq[goff]) << 16) | unsigned(sb_start[goff]);
        tab_rc[m][s] = sb_recip[goff];
    }
    __syncthreads();

    if (g >= G) return;

    const unsigned first = (g * blocks32 / G) * 32u;
    const unsigned last = (g + 1u == G) ? sb_raw : ((g + 1u) * blocks32 / G) * 32u;
    const unsigned my_model = (models == 1u) ? 0u : (models == 2u) ? (lane & 1u) : (lane & 3u);
    const unsigned *const my_fs = tab_fs[my_model];
    const unsigned *const my_rc = tab_rc[my_model];
    const size_t end_off = group_stage_end_off(sb, sb_start_off, g, last);
    auto *const stage_end_u16 = reinterpret_cast<uint16_t *>(stage_base + end_off);
    const unsigned gidx = sb * par_max_groups + g;
    unsigned *const out_st = group_states + gidx * 32u;

    const unsigned tr = info.transform;
    if (tr <= 2u) {
        encode_group_warp<0>(src, sb_raw, first, last, my_fs, my_rc, sbuf[warp], stage_end_u16,
                             out_st, &group_words[gidx], &group_adler_a[gidx], &group_adler_b[gidx]);
    } else if (tr == 3u) {
        encode_group_warp<3>(src, sb_raw, first, last, my_fs, my_rc, sbuf[warp], stage_end_u16,
                             out_st, &group_words[gidx], &group_adler_a[gidx], &group_adler_b[gidx]);
    } else if (tr == 4u) {
        encode_group_warp<4>(src, sb_raw, first, last, my_fs, my_rc, sbuf[warp], stage_end_u16,
                             out_st, &group_words[gidx], &group_adler_a[gidx], &group_adler_b[gidx]);
    } else if (tr == 5u) {
        encode_group_warp<5>(src, sb_raw, first, last, my_fs, my_rc, sbuf[warp], stage_end_u16,
                             out_st, &group_words[gidx], &group_adler_a[gidx], &group_adler_b[gidx]);
    } else if (tr == 6u) {
        encode_group_warp<6>(src, sb_raw, first, last, my_fs, my_rc, sbuf[warp], stage_end_u16,
                             out_st, &group_words[gidx], &group_adler_a[gidx], &group_adler_b[gidx]);
    } else {
        encode_group_warp_rgb(src, sb_raw, first, last, tab_fs, tab_rc, sbuf[warp], stage_end_u16,
                              out_st, &group_words[gidx], &group_adler_a[gidx], &group_adler_b[gidx]);
    }
}

__global__ void direct_rans_finalize(unsigned size, unsigned num_tiles,
                                     const FastSBInfo *sb_info,
                                     const unsigned *group_words,
                                     const unsigned *group_adler_a,
                                     const unsigned *group_adler_b,
                                     unsigned *group_dst_off, unsigned *sb_adler,
                                     byte *entropy_out, FastRecordDesc *rec_desc,
                                     unsigned *records, const unsigned *any_direct) {
    if (!*any_direct) return;
    const unsigned sb = blockIdx.x;
    const unsigned sb_start_off = sb * superblock_size;
    if (sb_start_off >= size) return;
    const FastSBInfo info = sb_info[sb];
    if (info.mode != sb_mode_direct_rans) return;

    const unsigned sb_raw = min(superblock_size, size - sb_start_off);
    const unsigned t0 = sb * superblock_tiles;
    const unsigned t1 = min(num_tiles, t0 + superblock_tiles);
    const unsigned G = info.lanes_count;
    const unsigned lane = threadIdx.x;
    const unsigned gbase = sb * par_max_groups;

    const unsigned ga = (lane < G) ? group_adler_a[gbase + lane] : 0u;
    const unsigned gb = (lane < G) ? group_adler_b[gbase + lane] : 0u;
    const unsigned sum_a = warp_sum(ga);
    const unsigned sum_b = warp_sum(gb);
    if (lane == 0u) {
        sb_adler[sb] = (((sb_raw + sum_b) % 65521u) << 16) | ((1u + sum_a) % 65521u);
    }

    if (info.mode == sb_mode_verbatim) return;

    const unsigned gw = (lane < G) ? group_words[gbase + lane] : 0u;
    const bool ok_u16 = __all_sync(0xffffffffu, gw <= 65535u);
    const unsigned g_bytes = (lane < G) ? (128u + gw * 2u) : 0u;
    unsigned total_group_bytes = 0u;
    const unsigned rel_off = warp_exclusive_sum(g_bytes, total_group_bytes);
    const unsigned payload_base = info.header_bytes + G * 2u;
    const unsigned total_packed = payload_base + total_group_bytes;
    const bool accept = ok_u16 && (total_packed < sb_raw);

    if (accept) {
        if (lane < G) {
            group_dst_off[gbase + lane] = payload_base + rel_off;
            put16(entropy_out + sb_start_off + info.header_bytes + lane * 2u, gw);
        }
        if (lane == 0u) {
            rec_desc[t0] = {sb_start_off, sb_raw, total_packed | direct_rans_flag, 1u};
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


template<bool sharded>
__device__ void emit_local_warp(const byte *src, unsigned raw, byte *dst,
                                const uint16_t *candidates, const unsigned *hits,
                                unsigned &record_bytes) {
    const unsigned lane = sharded ? threadIdx.x & 31u : threadIdx.x;
    if (lane == 0u) record_bytes = raw + record;
    unsigned anchor = 0u, at = 0u, out = 0u;
    while (at + 4u <= raw) {
        const unsigned base = at & ~31u;
        const unsigned mask = hits[base >> 5u] & (0xffffffffu << (at & 31u));
        if (!mask) {
            at = base + 32u;
            continue;
        }
        const unsigned mpos = base + unsigned(__ffs(mask) - 1);
        unsigned len = 0u, dist = 0u;
        if (lane == 0u) {
            const unsigned prev = unsigned(candidates[mpos]) - 1u;
            dist = mpos - prev;
            len = 4u + match(src, mpos + 4u, prev + 4u, raw);
        }
        len = __shfl_sync(0xffffffffu, len, 0);
        dist = __shfl_sync(0xffffffffu, dist, 0);
        const unsigned lits = mpos - anchor;
        const unsigned lit_sz = varsize(lits);
        const unsigned cost = lit_sz + lits + varsize(len - 4u) + varsize(dist);
        if (out + cost >= raw) return;
        if (lane == 0u) {
            byte *f = dst + out;
            putvar(f, lits);
        }
        for (unsigned i = lane; i < lits; i += 32u) dst[out + lit_sz + i] = src[anchor + i];
        if (lane == 0u) {
            byte *f = dst + out + lit_sz + lits;
            putvar(f, len - 4u);
            putvar(f, dist);
        }
        out += cost;
        at = mpos + len;
        anchor = at;
    }
    if (anchor != raw) {
        const unsigned lits = raw - anchor;
        const unsigned lit_sz = varsize(lits);
        if (out + lit_sz + lits >= raw) return;
        if (lane == 0u) {
            byte *f = dst + out;
            putvar(f, lits);
        }
        for (unsigned i = lane; i < lits; i += 32u) dst[out + lit_sz + i] = src[anchor + i];
        out += lit_sz + lits;
    }
    __syncwarp();
    if (lane == 0u) record_bytes = out + record;
}

constexpr unsigned hot_match_threads = 128u;
constexpr unsigned hot_match_shards = 4u;
constexpr unsigned hot_match_masks = max_tile / 32u;
constexpr unsigned hot_dictionary_log = 12u;
constexpr unsigned hot_dictionary_slots = 1u << hot_dictionary_log;

template<bool sharded>
__device__ __forceinline__ void find_hot_local_matches(const byte *src, unsigned raw,
                                                       unsigned first, unsigned end,
                                                       uint16_t *candidates, unsigned *hits,
                                                       unsigned *table) {
    constexpr unsigned position_bits = 15u;
    constexpr unsigned position_mask = (1u << position_bits) - 1u;
    static_assert(max_tile <= position_mask);
    const unsigned threads = sharded ? hot_match_threads : blockDim.x;
    for (unsigned i = threadIdx.x; i < hot_dictionary_slots; i += threads) table[i] = 0u;
    __syncthreads();

    if constexpr (sharded) {
        if (first) {
            // Each slot's latest prior position is a publisher. An earlier
            // suppressed peer has the same hash and cannot win the maximum.
            for (unsigned pos = threadIdx.x; pos < first; pos += hot_match_threads) {
                const unsigned word = load4(src + pos);
                const unsigned hash = (word * 2654435761u) >> (32u - hot_dictionary_log);
                atomicMax(table + hash, (pos + 1u) << position_bits);
            }
            __syncthreads();
        }
    }

    const unsigned lane = threadIdx.x & 31u;
    for (unsigned epoch = first; (!sharded || epoch < end) && epoch + 4u <= raw; epoch += threads) {
        const unsigned pos = epoch + threadIdx.x;
        const bool valid = pos + 4u <= raw;
        const unsigned mask = __ballot_sync(0xffffffffu, valid);
        bool hit = false;
        if (valid) {
            const unsigned word = load4(src + pos);
            const unsigned hash = (word * 2654435761u) >> (32u - hot_dictionary_log);
            const unsigned peers = __match_any_sync(mask, word);
            const unsigned earlier = peers & ((1u << lane) - 1u);
            const bool publish = lane == 31u - unsigned(__clz(peers));
            unsigned previous = 0u;
            if (!earlier || publish) {
                const cuda::atomic_ref<unsigned, cuda::thread_scope_block> slot(table[hash]);
                const unsigned entry = slot.load(cuda::memory_order_relaxed);
                const unsigned latest = entry >> position_bits;
                // All writers in this epoch carry the same prior position. The
                // high field orders updates by position, and the low field lets
                // peers still see the prior epoch after any of those updates.
                previous = latest > epoch ? entry & position_mask : latest;
                if (publish) slot.fetch_max(((pos + 1u) << position_bits) | previous,
                                            cuda::memory_order_relaxed);
            }
            const unsigned candidate = earlier ? pos - lane + 32u - unsigned(__clz(earlier)) : previous;
            if (candidate) {
                const unsigned prev = candidate - 1u;
                hit = word == load4(src + prev) &&
                      (pos - prev < 128u || (pos + 5u <= raw && src[pos + 4u] == src[prev + 4u]));
                if (hit) candidates[pos] = uint16_t(candidate);
            }
        }
        // The greedy scan can jump to the next verified position without
        // loading the candidates it skips.
        const unsigned hit_mask = __ballot_sync(0xffffffffu, hit);
        if (lane == 0u) hits[pos >> 5u] = hit_mask;
        __syncthreads();
    }
}

template<bool sharded>
__device__ __forceinline__ void finish_hot_local(unsigned tile, const byte *input, byte *scratch,
                                                 unsigned *records, FastRecordDesc *rec_desc,
                                                 const FastRecordDesc &desc,
                                                 const uint16_t *candidates, const unsigned *hits) {
    const unsigned start = desc.src_offset, raw = desc.raw_len;
    unsigned rec_bytes = raw + record;
    emit_local_warp<sharded>(input + start, raw, scratch + start, candidates, hits, rec_bytes);
    const unsigned lane = sharded ? threadIdx.x & 31u : threadIdx.x;
    if (lane == 0u) {
        const unsigned payload = rec_bytes - record;
        records[tile] = rec_bytes;
        if (payload < raw) {
            rec_desc[tile] = {start, raw, payload, 2u};
        } else {
            rec_desc[tile] = {start, raw, raw, 0u};
        }
    }
}

// The fused path keeps sparse work local to each tile's block.
__global__ void encode_hot_local(const byte *input, unsigned size, byte *scratch, unsigned *records,
                                 FastRecordDesc *rec_desc, uint16_t *candidate_storage) {
    const unsigned tile = blockIdx.x;
    const FastRecordDesc desc = rec_desc[tile];
    if (desc.raw_len == 0u || desc.payload_kind != 2u) return;

    __shared__ unsigned table[hot_dictionary_slots];
    __shared__ unsigned hits[hot_match_masks];
    uint16_t *const candidates = candidate_storage + desc.src_offset;
    find_hot_local_matches<false>(input + desc.src_offset, desc.raw_len, 0u, desc.raw_len,
                                  candidates, hits, table);
    if (threadIdx.x < 32u)
        finish_hot_local<false>(tile, input, scratch, records, rec_desc, desc, candidates, hits);
}

__global__ void find_hot_local_shard(const byte *input, const FastRecordDesc *rec_desc,
                                     uint16_t *candidate_storage, unsigned *hit_storage) {
    constexpr unsigned shard_bytes = max_tile / hot_match_shards;
    static_assert(shard_bytes % hot_match_threads == 0u);
    const unsigned tile = blockIdx.x / hot_match_shards;
    const unsigned first = (blockIdx.x % hot_match_shards) * shard_bytes;
    const FastRecordDesc desc = rec_desc[tile];
    if (first + 4u > desc.raw_len || desc.payload_kind != 2u) return;
    __shared__ unsigned table[hot_dictionary_slots];
    find_hot_local_matches<true>(input + desc.src_offset, desc.raw_len, first,
                                 min(desc.raw_len, first + shard_bytes),
                                 candidate_storage + desc.src_offset, hit_storage + tile * hot_match_masks,
                                 table);
}

__global__ void emit_hot_local(unsigned tiles, const byte *input, byte *scratch,
                               unsigned *records, FastRecordDesc *rec_desc,
                               const uint16_t *candidate_storage, const unsigned *hit_storage) {
    const unsigned warps = blockDim.x / 32u;
    const unsigned tile = blockIdx.x * warps + threadIdx.x / 32u;
    if (tile >= tiles) return;
    const FastRecordDesc desc = rec_desc[tile];
    if (desc.raw_len == 0u || desc.payload_kind != 2u) return;
    finish_hot_local<true>(tile, input, scratch, records, rec_desc, desc,
                          candidate_storage + desc.src_offset, hit_storage + tile * hot_match_masks);
}

__device__ __forceinline__ unsigned hot_local_frequency(unsigned count, unsigned range,
                                                        unsigned payload, unsigned divisor_recip) {
    if (!count) return 0u;
    const unsigned scaled = count * range;
    const unsigned q = __umulhi(scaled, divisor_recip);
    // The floor reciprocal can underestimate the quotient by one.
    return 1u + q + (scaled - q * payload >= payload);
}

// Each symbol emits at most two bytes, with a four-byte state per lane.
constexpr unsigned hot_local_lane_capacity = 2u * ((max_tile + ans_lanes - 1u) / ans_lanes) + 4u;
constexpr unsigned hot_local_stream_bytes = ans_lanes * hot_local_lane_capacity;

constexpr unsigned hot_log_scale = 4096u;
// Entry i is ceil(4096 * log2((32 + i) / 32)).
__device__ __constant__ uint16_t hot_log2_upper[33] = {
       0,  182,  359,  530,  697,  858, 1016, 1170,
    1319, 1465, 1607, 1746, 1882, 2015, 2145, 2272,
    2397, 2518, 2638, 2755, 2870, 2982, 3093, 3201,
    3307, 3412, 3515, 3616, 3715, 3813, 3909, 4003,
    4096,
};

__device__ __forceinline__ unsigned hot_local_log_cost(unsigned count, unsigned frequency) {
    if (!count) return 0u;
    const unsigned exponent = 31u - unsigned(__clz(frequency));
    const unsigned unit = 1u << exponent;
    const unsigned mantissa = ((frequency << 5u) + unit - 1u) >> exponent;
    return count * ((ans_bits - exponent) * hot_log_scale - hot_log2_upper[mantissa - 32u]);
}

// Gated v7 byte-rANS pass that runs ONLY on hot local-LZ tiles (0 cost on cold/direct tiles).
__global__ void entropy_hot_local(const byte *scratch, unsigned *records,
                                  byte *entropy_out, FastRecordDesc *rec_desc, byte *staged) {
    const unsigned tile = blockIdx.x;
    const FastRecordDesc desc = rec_desc[tile];
    if (desc.raw_len == 0u || desc.payload_kind != 2u) return;

    constexpr unsigned threads = 128u;
    const unsigned t = threadIdx.x;
    const unsigned base = desc.src_offset;
    const unsigned payload = records[tile] - record;
    if (payload <= 2u + 256u + ans_lanes * 6u) return;

    const byte *const src = scratch + base;
    auto *const streams = reinterpret_cast<byte (*)[hot_local_lane_capacity]>(
        staged + size_t(tile) * hot_local_stream_bytes);
    using TableScan = cub::BlockScan<unsigned, threads, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ unsigned hist[4][256], start[256], freq[256], reciprocal[256];
    __shared__ unsigned lengths[ans_lanes], offsets[ans_lanes];
    __shared__ unsigned warp_distinct[4], warp_peak[4], warp_costs[4], divisor_recip, total;
    __shared__ TableScan::TempStorage scan_storage;

    for (unsigned i = t; i < 256u; i += threads)
        for (unsigned w = 0u; w < 4u; ++w) hist[w][i] = 0u;
    __syncthreads();

    const unsigned lane = t & 31u;
    for (unsigned at = t; at < ((payload + 127u) & ~127u); at += threads) {
        const bool valid = at < payload;
        const unsigned mask = __ballot_sync(0xffffffffu, valid);
        if (valid) {
            const unsigned symbol = src[at];
            const unsigned peers = __match_any_sync(mask, symbol);
            if (lane == unsigned(__ffs(peers) - 1))
                atomicAdd(&hist[t >> 5][symbol], unsigned(__popc(peers)));
        }
    }
    __syncthreads();

    const unsigned symbol = 2u * t;
    unsigned counts[2];
    #pragma unroll
    for (unsigned i = 0u; i < 2u; ++i) {
        const unsigned s = symbol + i;
        counts[i] = hist[0][s] + hist[1][s] + hist[2][s] + hist[3][s];
    }
    const unsigned distinct = warp_sum(unsigned(counts[0] != 0u) + unsigned(counts[1] != 0u));
    // Rank by count first and favor the lowest symbol on ties.
    unsigned peak = max((counts[0] << 8u) | (255u - symbol),
                        (counts[1] << 8u) | (254u - symbol));
    for (int stride = 16; stride != 0; stride >>= 1)
        peak = max(peak, __shfl_down_sync(0xffffffffu, peak, stride));
    if (lane == 0u) {
        warp_distinct[t >> 5u] = distinct;
        warp_peak[t >> 5u] = peak;
    }
    if (t == 0u) divisor_recip = unsigned((1ull << 32u) / payload);
    __syncthreads();

    const unsigned range = ans_scale - (warp_distinct[0] + warp_distinct[1] +
                                        warp_distinct[2] + warp_distinct[3]);
    peak = max(max(warp_peak[0], warp_peak[1]), max(warp_peak[2], warp_peak[3]));
    const unsigned dominant = 255u - (peak & 255u);
    unsigned f0 = hot_local_frequency(counts[0], range, payload, divisor_recip);
    unsigned f1 = hot_local_frequency(counts[1], range, payload, divisor_recip);
    const unsigned dominant_freq = hot_local_frequency(peak >> 8u, range, payload, divisor_recip);

    // The frequency sum fits below bit 16, so the scan can also count varint bytes above it.
    static_assert(ans_scale < (1u << 16));
    const unsigned pair = (f0 + f1) | ((varsize(f0) + varsize(f1)) << 16u);
    unsigned prefix, aggregate;
    TableScan(scan_storage).ExclusiveSum(pair, prefix, aggregate);
    const unsigned excess = ans_scale - (aggregate & 0xffffu);
    const unsigned extra_bytes = varsize(dominant_freq + excess) - varsize(dominant_freq);
    const unsigned fields_offset = 2u + (aggregate >> 16u) + extra_bytes;
    const bool after_dominant = symbol > dominant;
    const unsigned symbol_offset = 2u + (prefix >> 16u) + (after_dominant ? extra_bytes : 0u);
    const unsigned cumulative = (prefix & 0xffffu) + (after_dominant ? excess : 0u);
    if (symbol == dominant) f0 += excess;
    if (symbol + 1u == dominant) f1 += excess;

    const unsigned header_bytes = fields_offset + ans_lanes * (2u + 4u);
    if (header_bytes >= payload) return;
    // Spend the reduction on diffuse models or payloads with a large header.
    if ((peak >> 8u) <= payload / 16u || payload <= 3u * header_bytes) {
        const unsigned cost = warp_sum(hot_local_log_cost(counts[0], f0) +
                                       hot_local_log_cost(counts[1], f1));
        if (lane == 0u) warp_costs[t >> 5u] = cost;
        __syncthreads();
        const unsigned cost_sum = warp_costs[0] + warp_costs[1] + warp_costs[2] + warp_costs[3];
        // Removing k bytes from state x gives floor(x/256^k) = f*q+r with q >= 8192.
        // The next state is at least ans_scale*q, so the log gain plus 8*k exceeds
        // log2(ans_scale/f) - log2(8193/8192). Charge 1/4096 bit for that last term.
        // Each final state adds strictly less than 8 bits over its initial state.
        // If the bound reaches one byte below break-even, the emitted byte count
        // must reach break-even. header_bytes includes the four-byte lane states.
        static_assert(ans_lower / ans_scale >= 2u * hot_log_scale);
        const unsigned threshold = (payload - header_bytes + ans_lanes - 1u) *
                                   (8u * hot_log_scale) + payload;
        if (cost_sum >= threshold) return;
    }

    start[symbol] = cumulative;
    start[symbol + 1u] = cumulative + f0;
    freq[symbol] = f0;
    freq[symbol + 1u] = f1;
    reciprocal[symbol] = f0 > 1u ? unsigned((1ull << 32) / f0) : 0u;
    reciprocal[symbol + 1u] = f1 > 1u ? unsigned((1ull << 32) / f1) : 0u;
    __syncthreads();

    if (t < ans_lanes) {
        byte *const endp = streams[t] + hot_local_lane_capacity;
        byte *out = endp;
        unsigned state = ans_lower;
        const unsigned first = t * payload / ans_lanes;
        for (unsigned j = (t + 1u) * payload / ans_lanes; j > first;) {
            --j;
            const unsigned sym = src[j];
            const unsigned f = freq[sym];
            const unsigned limit = ((ans_lower >> ans_bits) << 8) * f;
            while (state >= limit) {
                *--out = byte(state);
                state >>= 8;
            }
            unsigned q = f == 1u ? state : __umulhi(state, reciprocal[sym]);
            unsigned remainder = state - q * f;
            if (remainder >= f) { ++q; remainder -= f; }
            state = (q << ans_bits) + remainder + start[sym];
        }
        out -= 4u;
        put32(out, state);
        lengths[t] = unsigned(endp - out);
    }
    __syncthreads();

    byte *const dst = entropy_out + base;
    if (t == 0u) {
        total = fields_offset + ans_lanes * 2u;
        for (unsigned i = 0u; i < ans_lanes; ++i) {
            offsets[i] = total;
            total += lengths[i];
        }
        if (total < payload) {
            put16(dst, payload);
            records[tile] = total + record;
            rec_desc[tile] = {base, desc.raw_len, total | entropy_flag, 1u};
        }
    }
    __syncthreads();

    if (total < payload) {
        byte *fields = dst + symbol_offset;
        putvar(fields, freq[symbol]);
        putvar(fields, freq[symbol + 1u]);
        if (t < ans_lanes) put16(dst + fields_offset + 2u * t, lengths[t]);

        const unsigned stream = t / (threads / ans_lanes);
        const unsigned stream_bytes = lengths[stream];
        for (unsigned i = t % (threads / ans_lanes); i < stream_bytes; i += threads / ans_lanes)
            dst[offsets[stream] + i] = streams[stream][hot_local_lane_capacity - stream_bytes + i];
    }
}

template<bool device_output>
__global__ void pack_fast_parallel(const byte *input, unsigned size, unsigned num_tiles,
                                   const byte *scratch, const byte *entropy,
                                   const byte *stage_base, const FastSBInfo *sb_info,
                                   const unsigned *group_words, const unsigned *group_dst_off,
                                   const unsigned *group_states, const unsigned *sb_adler,
                                   const unsigned *records, const unsigned *offsets,
                                   const FastRecordDesc *rec_desc, byte *packed,
                                   const size_t *archive_cursor,
                                   const byte *sppe_stage, const SppeSBInfo *sppe_info) {
    if constexpr (device_output) {
        if (archive_cursor) packed += *archive_cursor;
    }
    const unsigned tile = blockIdx.x;
    if (tile >= num_tiles) return;
    const unsigned sb = tile / superblock_tiles;
    const unsigned t0 = sb * superblock_tiles;
    const unsigned t1 = min(num_tiles, t0 + superblock_tiles);
    const unsigned nt = t1 - t0;
    const unsigned local_tile = tile - t0;
    const unsigned tid = threadIdx.x;
    const FastSBInfo info = sb_info[sb];

    if (info.mode == sb_mode_local_lz) {
        const FastRecordDesc desc = rec_desc[tile];
        if (desc.raw_len == 0u) return;
        const unsigned raw = desc.raw_len;
        const unsigned payload = records[tile] - record;
        const byte *const src = input + desc.src_offset;
        const byte *const body = (desc.payload_kind == 1u) ? (entropy + desc.src_offset)
                               : (desc.payload_kind == 2u) ? (scratch + desc.src_offset) : src;
        byte *const dst = packed + offsets[tile];

        unsigned a = 0u, b = 0u;
        for (unsigned i = tid; i < raw; i += blockDim.x) {
            const unsigned value = src[i];
            a += value;
            b += value * (raw - i);
        }
        a = warp_sum(a);
        const unsigned long long wide = warp_sum(static_cast<unsigned long long>(b));
        __shared__ unsigned sums[4], weights[4];
        if ((tid & 31u) == 0u) {
            sums[tid >> 5] = a;
            weights[tid >> 5] = unsigned(wide % 65521ull);
        }
        copy_bytes_fast(dst + record, body, payload, tid, blockDim.x);
        __syncthreads();
        if (tid == 0u) {
            unsigned sa = 1u;
            unsigned long long sb_sum = raw;
            for (unsigned i = 0u; i < 4u; ++i) {
                sa += sums[i];
                sb_sum += weights[i];
            }
            put32(dst, raw);
            put32(dst + 4u, desc.packed_flags);
            put32(dst + 8u, (unsigned(sb_sum % 65521ull) << 16) | (sa % 65521u));
        }
        return;
    }

    const FastRecordDesc sb_desc = rec_desc[t0];
    const unsigned sb_start_off = sb * superblock_size;
    const unsigned sb_raw = sb_desc.raw_len;
    byte *const dst = packed + offsets[t0];

    if (sb_desc.payload_kind == 0u) {
        if (local_tile == 0u && tid == 0u) {
            put32(dst, sb_raw);
            put32(dst + 4u, sb_desc.packed_flags);
            put32(dst + 8u, sb_adler[sb]);
        }
        const unsigned tile_off = local_tile * max_tile;
        if (tile_off < sb_raw) {
            const unsigned tile_len = min(max_tile, sb_raw - tile_off);
            copy_bytes_fast(dst + record + tile_off, input + sb_start_off + tile_off,
                            tile_len, tid, blockDim.x);
        }
        return;
    }

    if (sb_desc.payload_kind == 3u) {
        const SppeSBInfo si = sppe_info[sb];
        const unsigned G = 1u << si.stream_log;
        const unsigned hdr_total = si.header_bytes + G * 2u;
        if (local_tile == 0u) {
            if (tid == 0u) {
                put32(dst, sb_raw);
                put32(dst + 4u, sb_desc.packed_flags);
                put32(dst + 8u, sb_adler[sb]);
            }
            copy_bytes_fast(dst + record, entropy + sb_start_off, hdr_total, tid, blockDim.x);
        }
        const byte *const sb_plain = sppe_stage + size_t(sb) * superblock_size;
        if (si.raw_sec_bytes) {
            const unsigned r_beg = (local_tile * si.raw_sec_bytes) / nt;
            const unsigned r_end = ((local_tile + 1u) * si.raw_sec_bytes) / nt;
            if (r_end > r_beg) {
                copy_bytes_fast(dst + record + hdr_total + r_beg,
                                sb_plain + r_beg, r_end - r_beg, tid, blockDim.x);
            }
        }
        const unsigned prefix = si.transform ? si.period : 0u;
        const unsigned rows = (sb_raw - prefix) / si.period;
        const unsigned total_coded = rows * si.coded_cols;
        const unsigned blocks32 = total_coded >> 5;
        const unsigned gbase = sb * par_max_groups;
        if (nt >= G) {
            const unsigned g = local_tile % G;
            const unsigned slice = local_tile / G;
            const unsigned slices = (nt - 1u - g) / G + 1u;
            const unsigned gidx = gbase + g;
            const unsigned g_off = group_dst_off[gidx];
            const unsigned g_bytes = group_words[gidx] * 2u;
            const unsigned g_last = (g + 1u == G) ? total_coded : ((g + 1u) * blocks32 / G) * 32u;
            const byte *const g_src = stage_base + group_stage_end_off(sb, sb_start_off, g, g_last) - g_bytes;
            byte *const g_dst = dst + record + g_off;
            if (slice == 0u && tid < 32u) {
                put32(g_dst + tid * 4u, group_states[gidx * 32u + tid]);
            }
            const unsigned s_begin = (slice * g_bytes) / slices;
            const unsigned s_end = ((slice + 1u) * g_bytes) / slices;
            if (s_end > s_begin) {
                copy_bytes_fast(g_dst + 128u + s_begin, g_src + s_begin, s_end - s_begin,
                                tid, blockDim.x);
            }
        } else {
            for (unsigned g = local_tile; g < G; g += nt) {
                const unsigned gidx = gbase + g;
                const unsigned g_off = group_dst_off[gidx];
                const unsigned g_bytes = group_words[gidx] * 2u;
                const unsigned g_last = (g + 1u == G) ? total_coded : ((g + 1u) * blocks32 / G) * 32u;
                const byte *const g_src = stage_base + group_stage_end_off(sb, sb_start_off, g, g_last) - g_bytes;
                byte *const g_dst = dst + record + g_off;
                if (tid < 32u) put32(g_dst + tid * 4u, group_states[gidx * 32u + tid]);
                if (g_bytes) copy_bytes_fast(g_dst + 128u, g_src, g_bytes, tid, blockDim.x);
            }
        }
        return;
    }

    // Accepted direct_rans superblock: write header and copy groups directly from stage_base.
    const unsigned G = info.lanes_count;
    if (local_tile == 0u) {
        if (tid == 0u) {
            put32(dst, sb_raw);
            put32(dst + 4u, sb_desc.packed_flags);
            put32(dst + 8u, sb_adler[sb]);
        }
        const unsigned hdr_total = info.header_bytes + G * 2u;
        copy_bytes_fast(dst + record, entropy + sb_start_off, hdr_total, tid, blockDim.x);
    }

    const unsigned blocks32 = sb_raw >> 5;
    const unsigned gbase = sb * par_max_groups;
    if (nt >= G) {
        const unsigned g = local_tile % G;
        const unsigned slice = local_tile / G;
        const unsigned slices = (nt - 1u - g) / G + 1u;
        const unsigned gidx = gbase + g;
        const unsigned g_off = group_dst_off[gidx];
        const unsigned g_bytes = group_words[gidx] * 2u;
        const unsigned g_last = (g + 1u == G) ? sb_raw : ((g + 1u) * blocks32 / G) * 32u;
        const byte *const g_src = stage_base + group_stage_end_off(sb, sb_start_off, g, g_last) - g_bytes;
        byte *const g_dst = dst + record + g_off;
        if (slice == 0u && tid < 32u) {
            put32(g_dst + tid * 4u, group_states[gidx * 32u + tid]);
        }
        const unsigned s_begin = (slice * g_bytes) / slices;
        const unsigned s_end = ((slice + 1u) * g_bytes) / slices;
        if (s_end > s_begin) {
            copy_bytes_fast(g_dst + 128u + s_begin, g_src + s_begin, s_end - s_begin,
                            tid, blockDim.x);
        }
    } else {
        for (unsigned g = local_tile; g < G; g += nt) {
            const unsigned gidx = gbase + g;
            const unsigned g_off = group_dst_off[gidx];
            const unsigned g_bytes = group_words[gidx] * 2u;
            const unsigned g_last = (g + 1u == G) ? sb_raw : ((g + 1u) * blocks32 / G) * 32u;
            const byte *const g_src = stage_base + group_stage_end_off(sb, sb_start_off, g, g_last) - g_bytes;
            byte *const g_dst = dst + record + g_off;
            if (tid < 32u) put32(g_dst + tid * 4u, group_states[gidx * 32u + tid]);
            if (g_bytes) copy_bytes_fast(g_dst + 128u, g_src, g_bytes, tid, blockDim.x);
        }
    }
}


} // namespace ae
