#pragma once
#include "internal.h"
#include "parallelism.h"
#include "fulgur_cuda.h"
#include "v16_format.h"
#include "adler32.h"
#include "stream_checksum.h"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace fg::high_decode {

constexpr unsigned batch_bytes = fg::batch; // 8 MiB
constexpr unsigned data_stride = batch_bytes + (1u << 20); // 9 MiB per batch
constexpr unsigned max_stripes = 2048u;
constexpr unsigned max_v16_sbs = 256u;
constexpr unsigned max_seqs_per_batch = batch_bytes / 3u + 1u;
constexpr unsigned max_groups = 32u;
constexpr unsigned max_v7_recs = 2048u;
constexpr unsigned max_raw_recs = 2048u;
constexpr unsigned max_direct_recs = 256u;
constexpr unsigned max_struct_recs = 256u;
constexpr unsigned max_verify_recs = 2048u;
constexpr unsigned table_models = v16::v18_num_models; // 12 (v16/v17 use 0..6, v18 uses 0..11)
// Legacy rANS uses one word per slot. The v16+ byte symbols and per-symbol
// frequency/start pairs fit in that same group allocation across decoder reuse.
constexpr unsigned table_words = fg::shared_rans_models * 4096u;
constexpr unsigned compact_symbol_words = 4096u / sizeof(unsigned);
constexpr unsigned compact_model_words = compact_symbol_words + 256u;
static_assert(table_models * compact_model_words <= table_words);
constexpr unsigned warps_per_batch = batch_bytes / 32u;
constexpr unsigned jump_rounds = 8u;
static_assert(batch_bytes <= (1u << (3u * jump_rounds)));
static_assert(batch_bytes <= EdgeCodec<true>::terminal_ref);

using EdgeAtomic = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;

struct Stripe {
    unsigned start, raw, aux, pos, end, restart, checksum;
};

struct Group {
    unsigned offset, end, body, present;
};

struct VerifySpan {
    unsigned start, raw, checksum;
};

struct BatchCounts {
    unsigned stripes, groups, v7, raw_recs, direct, structured, verify_cnt, raw_bytes;
    unsigned independent_only; // 1 iff no LZ edges / no jump needed
    unsigned legacy_v12;       // 1 iff version == 12 shared_rans
    unsigned is_v16;           // 1 iff version >= 16 (warp-parallel slot-rANS)
    unsigned is_v17;           // 1 iff version >= 17 (WPPE + optional BCJ)
    unsigned is_v18;           // 1 iff version >= 18 (ML=3 + 12-model conditional sequence entropy)
    unsigned is_v19;           // 1 iff version == 19 (affine copy graph + optional SUB4)
    size_t source_offset;      // Batch start relative to the compressed source buffer.
};

__device__ __forceinline__ const byte *batch_data(
    const byte *data, const BatchCounts *counts, unsigned y) {
    return data + counts[y].source_offset;
};

struct V16SBInfo {
    unsigned num_lits, num_seqs, extra_bytes, tile_count;
    unsigned lit_groups, ctrl_groups;
    unsigned lit_base, extra_base;
    unsigned lit_g_off[4], lit_g_words[4];
    unsigned ctrl_g_off[4], ctrl_g_words[4];
    unsigned sb_start, sb_raw, sb_restart, group_idx;
    unsigned t_seq_off[16], t_lit_off[16];
    uint16_t t_seqs[16], t_lits[16];
    unsigned t_extra_off[17];
    unsigned valid;
    unsigned bcj_flag;
    unsigned sb_flags;
};

__host__ __device__ __forceinline__ unsigned rd16(const byte *p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8);
}

__host__ __device__ __forceinline__ unsigned rd32(const byte *p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
}

__device__ __forceinline__ unsigned warp_scan_inc(unsigned x, unsigned lane) {
    #pragma unroll
    for (unsigned d = 1u; d < 32u; d <<= 1) {
        const unsigned y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    return x;
}

// ============================================================================
// 1. Shared rANS table installation (1 CTA / group, 256 threads)
// ============================================================================
__device__ bool unpack_group_tables(const byte *src, Group &g, uint16_t cdf[table_models][257],
                                    bool is_v16, bool is_v18) {
    unsigned p = g.offset, end = g.end;
    const unsigned hdr_bytes = is_v18 ? v16::v18_group_header_bytes : 3u;
    if (end - p < hdr_bytes) return false;
    const unsigned span = src[p];
    const unsigned mask = is_v18 ? rd16(src + p + 1u) : unsigned(src[p + 1u]);
    const unsigned bitmap = is_v18 ? rd16(src + p + 3u) : unsigned(src[p + 2u]);
    p += hdr_bytes;
    const unsigned nmodels = is_v18 ? v16::v18_num_models : fg::shared_rans_models;
    if (!span || span > 32u || !mask || (mask & ~((1u << nmodels) - 1u)) || (bitmap & ~mask))
        return false;
    for (unsigned m = 0u; m < nmodels; ++m) {
        if (!(mask & (1u << m))) continue;
        const unsigned alpha = is_v18 ? v16::v18_model_alphabet(m) : (is_v16 ? v16::model_alphabet(m) : 256u);
        const unsigned bmp_bytes = (alpha + 7u) / 8u;
        const bool dense = (bitmap & (1u << m)) != 0u;
        if (end - p < (dense ? bmp_bytes : 1u)) return false;
        const unsigned flags = p;
        const unsigned count = dense ? alpha : 1u + unsigned(src[p]);
        p += dense ? bmp_bytes : 1u;
        if (dense && (alpha & 7u) && (src[flags + bmp_bytes - 1u] >> (alpha & 7u))) return false;
        if (!dense && count > alpha) return false;
        unsigned total = 0u, prev = 0u;
        cdf[m][0] = 0u;
        unsigned next_sym = 0u;
        for (unsigned i = 0u; i < count; ++i) {
            if (dense && !(src[flags + (i >> 3)] & (1u << (i & 7u)))) continue;
            if (p == end) return false;
            const unsigned sym = dense ? i : unsigned(src[p++]);
            if (sym >= alpha || (!dense && i && sym <= prev) || p == end) return false;
            prev = sym;
            unsigned freq = src[p++];
            if (freq >= 128u) {
                if (p == end || !src[p] || src[p] > 32u) return false;
                freq = (freq & 127u) + 128u * unsigned(src[p++]);
            }
            if (!freq || freq > 4096u - total) return false;
            while (next_sym < sym) cdf[m][++next_sym] = uint16_t(total);
            total += freq;
            cdf[m][++next_sym] = uint16_t(total);
        }
        if (total != 4096u) return false;
        while (next_sym < 256u) cdf[m][++next_sym] = 4096u;
    }
    g.body = p;
    g.present = mask;
    return true;
}

__global__ void install_tables_kernel(const byte *data, Group *groups, unsigned *tables,
                                      const BatchCounts *counts, unsigned *error) {
    const unsigned y = blockIdx.y, k = blockIdx.x, lane = threadIdx.x;
    if (k >= counts[y].groups) return;
    Group &g = groups[y * max_groups + k];
    __shared__ uint16_t cdf[table_models][257];
    __shared__ unsigned present;
    __shared__ bool valid;
    if (!lane) {
        valid = unpack_group_tables(batch_data(data, counts, y), g, cdf,
                                    counts[y].is_v16 != 0u, counts[y].is_v18 != 0u);
        present = valid ? g.present : 0u;
        if (!valid) atomicExch(error, 1u);
    }
    __syncthreads();
    if (!valid) return;
    unsigned *dst = tables + (size_t(y) * max_groups + k) * table_words;
    const bool compact = counts[y].is_v16 != 0u;
    for (unsigned m = 0u; m < table_models; ++m) {
        if (!(present & (1u << m))) continue;
        const uint16_t *mcdf = cdf[m];
        const uint16_t *ends = mcdf + 1;
        unsigned *mdst = dst + (compact ? compact_model_words : 4096u) * m;
        // In v16+ each superblock stages these two planes in shared memory.
        // Emit frequency and start once per symbol, then one byte per slot.
        if (compact) {
            mdst[compact_symbol_words + lane] = (ends[lane] - mcdf[lane]) | (unsigned(mcdf[lane]) << 16);
            for (unsigned w = lane; w < 1024u; w += 256u) {
                const unsigned base_slot = w << 2;
                unsigned s0 = 0u;
                #pragma unroll
                for (unsigned d = 128u; d; d >>= 1)
                    if (ends[s0 + d - 1u] <= base_slot) s0 += d;
                unsigned packed;
                if (base_slot + 3u < ends[s0]) {
                    packed = s0 * 0x01010101u;
                } else {
                    unsigned s1 = s0;
                    if (ends[s1] <= base_slot + 1u) {
                        s1 = 0u;
                        #pragma unroll
                        for (unsigned d = 128u; d; d >>= 1)
                            if (ends[s1 + d - 1u] <= base_slot + 1u) s1 += d;
                    }
                    unsigned s2 = s1;
                    if (ends[s2] <= base_slot + 2u) {
                        s2 = 0u;
                        #pragma unroll
                        for (unsigned d = 128u; d; d >>= 1)
                            if (ends[s2 + d - 1u] <= base_slot + 2u) s2 += d;
                    }
                    unsigned s3 = s2;
                    if (ends[s3] <= base_slot + 3u) {
                        s3 = 0u;
                        #pragma unroll
                        for (unsigned d = 128u; d; d >>= 1)
                            if (ends[s3 + d - 1u] <= base_slot + 3u) s3 += d;
                    }
                    packed = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
                mdst[w] = packed;
            }
            continue;
        }
        for (unsigned slot = lane; slot < 4096u; slot += 256u) {
            unsigned sym = 0u;
            #pragma unroll
            for (unsigned d = 128u; d; d >>= 1)
                if (ends[sym + d - 1u] <= slot) sym += d;
            const unsigned base = mcdf[sym];
            const unsigned freq = unsigned(ends[sym]) - base;
            mdst[slot] = sym | ((freq - 1u) << 8) | ((slot - base) << 20);
        }
    }
}

// ============================================================================
// 2. Shared rANS v64 (parallel) & v12 (compatibility serial) decoders
// ============================================================================
struct RansStripe {
    unsigned state, p, end;
    __device__ __forceinline__ bool pop(const byte *data, const unsigned *model, unsigned &sym) {
        const unsigned e = model[state & 4095u];
        sym = e & 255u;
        state = (((e >> 8) & 4095u) + 1u) * (state >> 12) + (e >> 20);
        while (state < fg::ans12_lower) {
            if (p == end) return false;
            state = (state << 8) | data[p++];
        }
        return true;
    }
};

template<bool LegacyV12>
__device__ bool decode_shared_tile(const Stripe s, const unsigned *tables, const byte *data,
                                   const Group g, unsigned *edges) {
    const unsigned begin = (s.pos == g.offset) ? g.body : s.pos;
    if (begin > s.end || s.end - begin < 22u) return false;
    auto half = [&](unsigned i) { return rd16(data + begin + 2u * i); };
    unsigned p = begin + 6u;
    RansStripe a, b, c, d;
    auto load = [&](unsigned k, RansStripe &lane) -> bool {
        if (p > s.end) return false;
        const unsigned sz = (k == 3u) ? (s.end - p) : half(k);
        if (sz < 4u || sz > s.end - p) return false;
        const unsigned x = rd32(data + p);
        if (x < fg::ans12_lower || x >= (fg::ans12_lower << 8)) return false;
        lane = {x, p + 4u, p + sz};
        p += sz;
        return true;
    };
    if (!load(0u, a) || !load(1u, b) || !load(2u, c) || !load(3u, d)) return false;

    auto pop = [&](unsigned model, unsigned &v) -> bool {
        if (!(g.present & (1u << model)) || !a.pop(data, tables + model * 4096u, v)) return false;
        const RansStripe tmp = a;
        a = b; b = c; c = d; d = tmp;
        return true;
    };
    auto field = [&](unsigned model, unsigned &v) -> bool {
        v = 0u;
        for (unsigned shift = 0u; shift <= 21u; shift += 7u) {
            unsigned sym;
            if (!pop(model, sym)) return false;
            v |= (sym & 127u) << shift;
            if (sym < 128u) return !shift || sym != 0u;
        }
        return false;
    };

    fg::recent_distances recent;
    unsigned pos = s.start;
    const unsigned stop = pos + s.raw;
    while (pos < stop) {
        unsigned n;
        if (!field(4u, n) || n > stop - pos) return false;
        unsigned model = LegacyV12 ? 0u : 2u;
        if constexpr (LegacyV12) {
            if (n && pos != s.start) {
                unsigned i = pos - 1u;
                while (!EdgeCodec<false>::terminal(edges[i])) {
                    if (edges[i] >= i) return false;
                    i = edges[i];
                }
                model = EdgeCodec<false>::value(edges[i]) >> 6;
            }
        }
        for (unsigned j = 0u; j < n; ++j) {
            unsigned sym;
            if (!pop(model, sym)) return false;
            edges[pos++] = EdgeCodec<false>::literal(sym);
            model = sym >> 6;
        }
        if (pos == stop) break;
        unsigned len, code;
        if (!field(5u, len) || !field(6u, code) || len + 4u > stop - pos) return false;
        const unsigned distance = recent.resolve(code);
        if (!distance || distance > pos - s.restart) return false;
        recent.use(distance);
        unsigned src = pos - distance;
        const unsigned total = len + 4u;
        // Intra-tile path compression: entries in [s.start, pos) are exclusively
        // written by this thread, so copying their already-compressed edge value
        // resolves intra-tile literals and chains in zero jump passes.
        if (src >= s.start) {
            for (unsigned j = 0u; j < total; ++j) {
                edges[pos + j] = edges[src++];
                if (src == pos) src = pos - distance;
            }
        } else {
            for (unsigned j = 0u; j < total; ++j) {
                const unsigned cur = src++;
                edges[pos + j] = (cur >= s.start) ? edges[cur] : cur;
                if (src == pos) src = pos - distance;
            }
        }
        pos += total;
    }
    auto done = [](const RansStripe &l) { return l.p == l.end && l.state == fg::ans12_lower; };
    return done(a) && done(b) && done(c) && done(d);
}

__global__ void entropy_v64_kernel(const Stripe *stripes, const BatchCounts *counts,
                                   const unsigned *tables, const byte *data,
                                   const Group *groups, unsigned *edges, unsigned *error) {
    const unsigned y = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (counts[y].legacy_v12 || counts[y].is_v16 || i >= counts[y].stripes) return;
    if (EdgeAtomic(*error).load(cuda::memory_order_relaxed)) return;
    const Stripe s = stripes[y * max_stripes + i];
    const Group g = groups[y * max_groups + s.aux];
    if (!g.present || !decode_shared_tile<false>(
            s, tables + (size_t(y) * max_groups + s.aux) * table_words,
            batch_data(data, counts, y), g, edges + size_t(y) * batch_bytes)) {
        atomicExch(error, 1u);
    }
}

__global__ void entropy_v12_serial_kernel(const Stripe *stripes, const BatchCounts *counts,
                                          const unsigned *tables, const byte *data,
                                          const Group *groups, unsigned *edges, unsigned *error) {
    const unsigned y = blockIdx.x;
    if (!counts[y].legacy_v12 || !counts[y].stripes) return;
    if (EdgeAtomic(*error).load(cuda::memory_order_relaxed)) return;
    for (unsigned i = 0u; i < counts[y].stripes; ++i) {
        const Stripe s = stripes[y * max_stripes + i];
        const Group g = groups[y * max_groups + s.aux];
        if (!g.present || !decode_shared_tile<true>(
                s, tables + (size_t(y) * max_groups + s.aux) * table_words,
                batch_data(data, counts, y), g, edges + size_t(y) * batch_bytes)) {
            atomicExch(error, 1u);
            return;
        }
    }
}

// ============================================================================
// 2B. FULG v16 Warp-Parallel Super-Block Slot-rANS GPU Decoder
// ============================================================================
__global__ void v16_parse_sb_headers_kernel(const Stripe *stripes, const BatchCounts *counts,
                                            const Group *groups, const byte *data,
                                            V16SBInfo *sb_infos, unsigned *error) {
    const unsigned y = blockIdx.y;
    const unsigned sb = blockIdx.x;
    if (!counts[y].is_v16 || sb >= counts[y].stripes || threadIdx.x != 0u) return;
    auto &info = sb_infos[y * max_v16_sbs + sb];
    info.valid = 0u;
    if (EdgeAtomic(*error).load(cuda::memory_order_relaxed)) return;

    const Stripe s = stripes[y * max_stripes + sb];
    const Group g = groups[y * max_groups + s.aux];
    const byte *const base = batch_data(data, counts, y);
    unsigned p = (s.pos == g.offset) ? g.body : s.pos;
    const unsigned end = s.end;
    if (!g.present || p > end || end - p < v16::sb_header_bytes) {
        atomicExch(error, 1u);
        return;
    }

    const unsigned num_lits = rd32(base + p);
    const unsigned num_seqs = rd32(base + p + 4u);
    const unsigned extra_bytes = rd32(base + p + 8u);
    const unsigned tile_count = base[p + 12u];
    const unsigned lit_groups = base[p + 13u];
    const unsigned ctrl_groups = base[p + 14u];
    const unsigned reserved = base[p + 15u];
    p += v16::sb_header_bytes;

    const unsigned allowed_flags = (counts[y].is_v18
        ? (v16::sb_flag_bcj_x86 | v16::sb_flag_ml3 | v16::sb_flag_v18_seq)
        : (counts[y].is_v17 ? v16::sb_flag_bcj_x86 : 0u))
        | (counts[y].is_v19 ? v16::sb_flag_sub_rep0 : 0u);
    const unsigned min_ml = (reserved & v16::sb_flag_ml3) ? 3u : 4u;
    const bool has_v18_seq = (reserved & v16::sb_flag_v18_seq) != 0u;
    const unsigned expected_tiles = (s.raw + fg::max_tile - 1u) / fg::max_tile;
    if ((reserved & ~allowed_flags) != 0u || tile_count != expected_tiles || tile_count == 0u ||
        tile_count > v16::sb_tiles ||
        num_lits > s.raw || num_seqs > s.raw / min_ml ||
        (lit_groups != 0u && lit_groups != 1u && lit_groups != 2u && lit_groups != 4u) ||
        (ctrl_groups != 0u && ctrl_groups != 1u && ctrl_groups != 2u && ctrl_groups != 4u) ||
        (num_seqs == 0u) != (ctrl_groups == 0u) ||
        end - p < tile_count * v16::tile_dir_bytes) {
        atomicExch(error, 1u);
        return;
    }

    unsigned sum_seqs = 0u, sum_lits = 0u, prev_extra = 0u;
    for (unsigned t = 0u; t < tile_count; ++t) {
        const unsigned tile_raw = min(v16::wire_tile_bytes, s.raw - t * v16::wire_tile_bytes);
        const unsigned ts = rd16(base + p);
        const unsigned tl = rd16(base + p + 2u);
        const unsigned te = rd32(base + p + 4u);
        p += v16::tile_dir_bytes;
        if ((t == 0u && te != 0u) || te < prev_extra || te > extra_bytes ||
            ts > tile_raw / min_ml || tl > tile_raw - min_ml * ts) {
            atomicExch(error, 1u);
            return;
        }
        prev_extra = te;
        info.t_seq_off[t] = sum_seqs;
        info.t_lit_off[t] = sum_lits;
        info.t_seqs[t] = uint16_t(ts);
        info.t_lits[t] = uint16_t(tl);
        info.t_extra_off[t] = te;
        sum_seqs += ts;
        sum_lits += tl;
    }
    info.t_extra_off[tile_count] = extra_bytes;
    if (sum_seqs != num_seqs || sum_lits != num_lits) {
        atomicExch(error, 1u);
        return;
    }

    info.lit_base = p;
    if (lit_groups == 0u) {
        if (end - p < num_lits) { atomicExch(error, 1u); return; }
        p += num_lits;
    } else {
        if (end - p < lit_groups * 4u) { atomicExch(error, 1u); return; }
        for (unsigned k = 0u; k < lit_groups; ++k) {
            info.lit_g_words[k] = rd32(base + p);
            p += 4u;
        }
        for (unsigned k = 0u; k < lit_groups; ++k) {
            const unsigned gb = 128u + info.lit_g_words[k] * 2u;
            if (info.lit_g_words[k] > (end - p) / 2u || end - p < gb) {
                atomicExch(error, 1u);
                return;
            }
            info.lit_g_off[k] = p;
            p += gb;
        }
    }

    if (ctrl_groups > 0u) {
        const unsigned ctrl_req = has_v18_seq
            ? (1u << v16::model_ll)
            : ((1u << v16::model_ll) | (1u << v16::model_ml) | (1u << v16::model_dist));
        if ((g.present & ctrl_req) != ctrl_req || end - p < ctrl_groups * 4u) {
            atomicExch(error, 1u);
            return;
        }
        for (unsigned k = 0u; k < ctrl_groups; ++k) {
            info.ctrl_g_words[k] = rd32(base + p);
            p += 4u;
        }
        for (unsigned k = 0u; k < ctrl_groups; ++k) {
            const unsigned gb = 128u + info.ctrl_g_words[k] * 2u;
            if (info.ctrl_g_words[k] > (end - p) / 2u || end - p < gb) {
                atomicExch(error, 1u);
                return;
            }
            info.ctrl_g_off[k] = p;
            p += gb;
        }
    }

    if (end - p != extra_bytes) {
        atomicExch(error, 1u);
        return;
    }

    info.num_lits = num_lits;
    info.num_seqs = num_seqs;
    info.extra_bytes = extra_bytes;
    info.tile_count = tile_count;
    info.lit_groups = lit_groups;
    info.ctrl_groups = ctrl_groups;
    info.extra_base = p;
    info.sb_start = s.start;
    info.sb_raw = s.raw;
    info.sb_restart = s.restart;
    info.group_idx = s.aux;
    info.valid = 1u;
    info.bcj_flag = reserved & v16::sb_flag_bcj_x86;
    info.sb_flags = reserved;
}

template<unsigned Models, unsigned Alphabet>
struct ModelTables {
    static constexpr unsigned models = Models;
    alignas(16) uint8_t sym[Models][4096];
    uint32_t fs[Models][Alphabet];
};
using LiteralTables = ModelTables<4, 256>;
using HighControls = ModelTables<8, 176>;
using BalancedControls = ModelTables<3, 256>;

template<unsigned Alphabet>
__device__ __forceinline__ void stage_model(uint8_t (&sym)[4096], uint32_t (&fs)[Alphabet],
                                            const unsigned *model) {
    #pragma unroll
    for (unsigned i = threadIdx.x; i < 256u; i += 128u) {
        const uint4 v = reinterpret_cast<const uint4 *>(model)[i];
        memcpy(sym + i * sizeof(v), &v, sizeof(v));
    }
    for (unsigned i = threadIdx.x; i < Alphabet; i += 128u)
        fs[i] = model[compact_symbol_words + i];
}

template<bool Affine>
__device__ __forceinline__ void v16_decode_lits(unsigned sb, LiteralTables &scratch,
                                       const V16SBInfo *sb_infos, const BatchCounts *counts,
                                       const Group *groups,
                                       const byte *data, byte *output_scratch, unsigned *error) {
    const unsigned y = blockIdx.y;
    if (!counts[y].is_v16 || sb >= counts[y].stripes) return;
    const auto &info = sb_infos[y * max_v16_sbs + sb];
    if (!info.valid) return;
    const unsigned tid = threadIdx.x & 127u;
    const bool sub = Affine && (info.sb_flags & v16::sb_flag_sub_rep0) != 0u;
    const byte *const src_base = batch_data(data, counts, y);
    byte *const dst_lits = output_scratch + size_t(y) * batch_bytes + info.sb_start;

    if (info.lit_groups == 0u) {
        const byte *const src = src_base + info.lit_base;
        for (unsigned i = tid; i < info.num_lits; i += 128u) dst_lits[i] = src[i];
        return;
    }

    const unsigned present = groups[y * max_groups + info.group_idx].present;

    // 20 KiB static SMEM: 4 literal models * (4096B sym + 1024B freq/start).
    auto &s_sym = scratch.sym;
    auto &s_fs = scratch.fs;

    const unsigned g = tid >> 5;
    const unsigned lane = tid & 31u;
    if (g >= info.lit_groups) return;

    const byte *const g_ptr = src_base + info.lit_g_off[g];
    const byte *q = g_ptr + 128u;
    const byte *const g_end = q + size_t(info.lit_g_words[g]) * 2u;

    unsigned state = rd32(g_ptr + 4u * lane);
    if (__any_sync(0xffffffffu, state < fg::ans16_lower)) {
        if (!lane) atomicExch(error, 1u);
        return;
    }

    const unsigned num_lits = info.num_lits;
    const unsigned g0 = (g * num_lits) / info.lit_groups;
    const unsigned g1 = ((g + 1u) * num_lits) / info.lit_groups;
    const unsigned gn = g1 - g0;
    const unsigned i0 = g0 + (lane * gn) / 32u;
    const unsigned i1 = g0 + ((lane + 1u) * gn) / 32u;
    const unsigned lane_len = i1 - i0;
    const unsigned max_len = (gn + 31u) >> 5;

    unsigned ctx = 2u;
    auto run_loop = [&](auto ctx_fn) {
        for (unsigned step = 0u; step < max_len; ++step) {
            const bool active = step < lane_len;
            bool bad_model = false;
            unsigned sym = 0u;
            if (active) {
                if (!(present & (1u << ctx))) {
                    bad_model = true;
                } else {
                    const unsigned slot = state & 4095u;
                    sym = s_sym[ctx][slot];
                    const unsigned fs = s_fs[ctx][sym];
                    state = (fs & 0xffffu) * (state >> 12) + (slot - (fs >> 16));
                    ctx = ctx_fn(sym);
                }
            }
            if (__any_sync(0xffffffffu, bad_model)) {
                if (!lane) atomicExch(error, 1u);
                return false;
            }
            const bool need = active && (state < fg::ans16_lower);
            const unsigned mask = __ballot_sync(0xffffffffu, need);
            if (mask) {
                const unsigned cnt = unsigned(__popc(mask));
                if (size_t(g_end - q) < size_t(cnt) * 2u) {
                    if (!lane) atomicExch(error, 1u);
                    return false;
                }
                if (need) {
                    const unsigned rank = unsigned(__popc(mask & ((1u << lane) - 1u)));
                    state = (state << 16) | rd16(q + 2u * rank);
                }
                q += 2u * cnt;
            }
            if (active) dst_lits[i0 + step] = byte(sym);
        }
        return true;
    };
    if constexpr (Affine) {
        if (sub) {
            if (!run_loop([](unsigned s) { return v16::sub_ctx(s); })) return;
        } else {
            if (!run_loop([](unsigned s) { return s >> 6; })) return;
        }
    } else {
        if (!run_loop([](unsigned s) { return s >> 6; })) return;
    }

    if (q != g_end || !__all_sync(0xffffffffu, state == fg::ans16_lower)) {
        if (!lane) atomicExch(error, 1u);
    }
}

__device__ __forceinline__ void v16_decode_ctrls(unsigned sb, BalancedControls &scratch,
                                                const V16SBInfo *sb_infos, const byte *src_base,
                                                uint32_t *seqs_out, unsigned *error) {
    const unsigned y = blockIdx.y;
    const auto &info = sb_infos[y * max_v16_sbs + sb];
    const auto &s_sym = scratch.sym;
    const auto &s_fs = scratch.fs;
    const unsigned tid = threadIdx.x & 127u;
    const unsigned g = tid >> 5;
    const unsigned lane = tid & 31u;
    if (g >= info.ctrl_groups) return;

    const byte *const g_ptr = src_base + info.ctrl_g_off[g];
    const byte *q = g_ptr + 128u;
    const byte *const g_end = q + size_t(info.ctrl_g_words[g]) * 2u;

    unsigned state = rd32(g_ptr + 4u * lane);
    if (__any_sync(0xffffffffu, state < fg::ans16_lower)) {
        if (!lane) atomicExch(error, 1u);
        return;
    }

    const unsigned num_seqs = info.num_seqs;
    const unsigned g0 = (g * num_seqs) / info.ctrl_groups;
    const unsigned g1 = ((g + 1u) * num_seqs) / info.ctrl_groups;
    const unsigned gn = g1 - g0;
    const unsigned i0 = g0 + (lane * gn) / 32u;
    const unsigned i1 = g0 + ((lane + 1u) * gn) / 32u;
    const unsigned lane_len = i1 - i0;
    const unsigned max_len = (gn + 31u) >> 5;

    uint32_t *const dst_seqs = seqs_out + size_t(y) * max_seqs_per_batch + (info.sb_start / 3u);

    auto pop_model = [&](unsigned m, bool active, unsigned &sym_out) -> bool {
        if (active) {
            const unsigned slot = state & 4095u;
            sym_out = s_sym[m][slot];
            const unsigned fs = s_fs[m][sym_out];
            state = (fs & 0xffffu) * (state >> 12) + (slot - (fs >> 16));
        }
        const bool need = active && (state < fg::ans16_lower);
        const unsigned mask = __ballot_sync(0xffffffffu, need);
        if (mask) {
            const unsigned cnt = unsigned(__popc(mask));
            if (size_t(g_end - q) < size_t(cnt) * 2u) return false;
            if (need) {
                const unsigned rank = unsigned(__popc(mask & ((1u << lane) - 1u)));
                state = (state << 16) | rd16(q + 2u * rank);
            }
            q += 2u * cnt;
        }
        return true;
    };

    for (unsigned step = 0u; step < max_len; ++step) {
        const bool active = step < lane_len;
        unsigned s_ll = 0u, s_ml = 0u, s_ds = 0u;
        if (!pop_model(0u, active, s_ll) ||
            !pop_model(1u, active, s_ml) ||
            !pop_model(2u, active, s_ds)) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        if (active) {
            dst_seqs[i0 + step] = s_ll | (s_ml << 8) | (s_ds << 16);
        }
    }

    if (q != g_end || !__all_sync(0xffffffffu, state == fg::ans16_lower)) {
        if (!lane) atomicExch(error, 1u);
    }
}

__device__ __forceinline__ void v18_decode_ctrls(unsigned sb, HighControls &scratch,
                                       const V16SBInfo *sb_infos, const BatchCounts *counts,
                                        const Group *groups,
                                        const byte *data, uint32_t *seqs_out, unsigned *error) {
    const unsigned y = blockIdx.y;
    if (!counts[y].is_v16 || sb >= counts[y].stripes) return;
    const auto &info = sb_infos[y * max_v16_sbs + sb];
    if (!info.valid || info.ctrl_groups == 0u) return;

    const unsigned present = groups[y * max_groups + info.group_idx].present;
    const bool has_v18_seq = (info.sb_flags & v16::sb_flag_v18_seq) != 0u;

    // 37.5 KiB static SMEM: 8 control models (4..11: ll, ml0..1, dist0..3, align4).
    auto &s_sym = scratch.sym;
    auto &s_fs = scratch.fs;
    const unsigned tid = threadIdx.x & 127u;

    const unsigned g = tid >> 5;
    const unsigned lane = tid & 31u;
    if (g >= info.ctrl_groups) return;

    const byte *const src_base = batch_data(data, counts, y);
    const byte *const g_ptr = src_base + info.ctrl_g_off[g];
    const byte *q = g_ptr + 128u;
    const byte *const g_end = q + size_t(info.ctrl_g_words[g]) * 2u;

    unsigned state = rd32(g_ptr + 4u * lane);
    if (__any_sync(0xffffffffu, state < fg::ans16_lower)) {
        if (!lane) atomicExch(error, 1u);
        return;
    }

    const unsigned num_seqs = info.num_seqs;
    const unsigned g0 = (g * num_seqs) / info.ctrl_groups;
    const unsigned g1 = ((g + 1u) * num_seqs) / info.ctrl_groups;
    const unsigned gn = g1 - g0;
    const unsigned i0 = g0 + (lane * gn) / 32u;
    const unsigned i1 = g0 + ((lane + 1u) * gn) / 32u;
    const unsigned lane_len = i1 - i0;
    const unsigned max_len = (gn + 31u) >> 5;

    uint32_t *const dst_seqs = seqs_out + size_t(y) * max_seqs_per_batch + (info.sb_start / 3u);

    bool failed = false;
    auto pop_model = [&](unsigned m, bool active, unsigned &sym_out) -> void {
        const bool present_model = active && (present & (1u << (v16::model_ll + m))) != 0u;
        if (active && !present_model) failed = true;
        if (present_model) {
            const unsigned slot = state & 4095u;
            sym_out = s_sym[m][slot];
            const unsigned fs = s_fs[m][sym_out];
            state = (fs & 0xffffu) * (state >> 12) + (slot - (fs >> 16));
        }
        const bool need = present_model && (state < fg::ans16_lower);
        const unsigned mask = __ballot_sync(0xffffffffu, need);
        if (mask) {
            const unsigned cnt = unsigned(__popc(mask));
            if (size_t(g_end - q) < size_t(cnt) * 2u) {
                failed = true;
                return;
            }
            if (need) {
                const unsigned rank = unsigned(__popc(mask & ((1u << lane) - 1u)));
                state = (state << 16) | rd16(q + 2u * rank);
            }
            q += 2u * cnt;
        }
    };
    auto fail_check = [&]() -> bool {
        if (!__any_sync(0xffffffffu, failed)) return false;
        if (!lane) atomicExch(error, 1u);
        return true;
    };

    for (unsigned step = 0u; step < max_len; ++step) {
        const bool active = step < lane_len;
        unsigned s_ll = 0u, s_ml = 0u, s_ds = 0u, s_al = 0u;
        if (!has_v18_seq) {
            pop_model(0u, active, s_ll);
            pop_model(1u, active, s_ml);
            pop_model(2u, active, s_ds);
            if (fail_check()) return;
        } else {
            pop_model(0u, active, s_ll);
            if (fail_check()) return;
            const unsigned ml_m = 1u + (s_ll != 0u ? 1u : 0u);
            pop_model(ml_m, active, s_ml);
            if (fail_check()) return;
            const unsigned ds_m = 3u + min(s_ml, 3u);
            pop_model(ds_m, active, s_ds);
            if (fail_check()) return;
            const bool need_al = active && (s_ds >= v16::v18_align_slot_min);
            if (__any_sync(0xffffffffu, need_al)) {
                pop_model(7u, need_al, s_al);
                if (fail_check()) return;
            }
        }
        if (active) {
            dst_seqs[i0 + step] = s_ll | (s_ml << 8) | (s_ds << 16) | (s_al << 24);
        }
    }

    if (q != g_end || !__all_sync(0xffffffffu, state == fg::ans16_lower)) {
        if (!lane) atomicExch(error, 1u);
    }
}

// Schedule independent literal and control streams together.
template<class ControlTables, bool Affine>
__global__ void decode_models_kernel(const V16SBInfo *sb_infos, const BatchCounts *counts,
                                     const Group *groups, const unsigned *tables, const byte *data,
                                     byte *lits, uint32_t *seqs, unsigned *error) {
    // Each block handles one stream, sharing the model tables between a pair
    // of superblocks when their group is the same.
    union Scratch {
        LiteralTables literal;
        ControlTables control;
    };
    __shared__ Scratch scratch;
    const unsigned y = blockIdx.y;
    const unsigned sb = blockIdx.x >> 1;
    const unsigned ns = counts[y].stripes;
    if (!counts[y].is_v16 || sb >= ns) return;
    const auto *infos = sb_infos + y * max_v16_sbs;
    const auto &first = infos[sb];
    if (!first.valid) return;
    const bool literals = (blockIdx.x & 1u) != 0u;
    const auto same_group = [&](unsigned other) {
        return infos[other].valid && infos[other].group_idx == first.group_idx;
    };
    // The even launch owns the pair. A singleton keeps its own launch.
    if ((sb & 1u) && same_group(sb - 1u)) return;
    const bool pair = !(sb & 1u) && sb + 1u < ns && same_group(sb + 1u);
    const bool needs_tables = literals
        ? first.lit_groups || (pair && infos[sb + 1u].lit_groups)
        : first.ctrl_groups || (pair && infos[sb + 1u].ctrl_groups);
    if (!literals && !needs_tables) return;
    if (needs_tables) {
        const unsigned present = groups[y * max_groups + first.group_idx].present;
        const unsigned *const tab = tables + (size_t(y) * max_groups + first.group_idx) * table_words;
        if (threadIdx.x < 128u) {
            if (literals) {
                for (unsigned m = 0u; m < 4u; ++m) {
                    if (present & (1u << m))
                        stage_model(scratch.literal.sym[m], scratch.literal.fs[m], tab + m * compact_model_words);
                }
            } else {
                const unsigned flags = first.sb_flags | (pair ? infos[sb + 1u].sb_flags : 0u);
                const unsigned nctrl = (flags & v16::sb_flag_v18_seq) ? ControlTables::models : 3u;
                for (unsigned m = 0u; m < nctrl; ++m) {
                    const unsigned model = v16::model_ll + m;
                    if (present & (1u << model))
                        stage_model(scratch.control.sym[m], scratch.control.fs[m], tab + model * compact_model_words);
                }
            }
        }
        __syncthreads();
    }
    const unsigned stream_sb = sb + (threadIdx.x >> 7);
    if (stream_sb != sb && !pair) return;
    if (literals)
        v16_decode_lits<Affine>(stream_sb, scratch.literal, sb_infos, counts, groups, data, lits, error);
    else if constexpr (ControlTables::models == 8u)
        v18_decode_ctrls(stream_sb, scratch.control, sb_infos, counts, groups, data, seqs, error);
    else
        v16_decode_ctrls(stream_sb, scratch.control, sb_infos, batch_data(data, counts, y), seqs, error);
}

constexpr unsigned expand_warps = 4u;
static_assert(v16::sb_tiles % expand_warps == 0u);

__device__ __forceinline__ fg::recent_distances compose_recent(fg::recent_distances a,
                                                              fg::recent_distances b) {
    if (b.third) a.use(b.third);
    if (b.second) a.use(b.second);
    if (b.first) a.use(b.first);
    return a;
}

template<bool Affine>
__global__ void v16_expand_tiles_kernel(const V16SBInfo *sb_infos, const BatchCounts *counts,
                                        const byte *data, const byte *lits_scratch,
                                        const uint32_t *seqs_in, unsigned *edges_all,
                                        unsigned *error) {
    const unsigned y = blockIdx.y;
    if (!counts[y].is_v16) return;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned tile = blockIdx.x * expand_warps + warp;
    const unsigned sb = tile / v16::sb_tiles;
    const unsigned t = tile % v16::sb_tiles;
    if (sb >= counts[y].stripes) return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned failed = !lane ? EdgeAtomic(*error).load(cuda::memory_order_relaxed) : 0u;
    if (__shfl_sync(0xffffffffu, failed, 0)) return;
    const auto &info = sb_infos[y * max_v16_sbs + sb];
    if (!info.valid || t >= info.tile_count) return;
    const unsigned tile_start = info.sb_start + t * fg::max_tile;
    const unsigned tile_raw = min(fg::max_tile, info.sb_raw - t * fg::max_tile);
    const unsigned ns = info.t_seqs[t];
    const unsigned nl = info.t_lits[t];
    const byte *const tlits = lits_scratch + size_t(y) * batch_bytes + info.sb_start + info.t_lit_off[t];
    const uint32_t *const tseqs = seqs_in + size_t(y) * max_seqs_per_batch +
                                  (info.sb_start / 3u) + info.t_seq_off[t];
    const byte *const ep = batch_data(data, counts, y) + info.extra_base + info.t_extra_off[t];
    const unsigned ebytes = info.t_extra_off[t + 1u] - info.t_extra_off[t];
    const unsigned min_ml = (info.sb_flags & v16::sb_flag_ml3) ? 3u : 4u;
    const bool has_v18_seq = (info.sb_flags & v16::sb_flag_v18_seq) != 0u;
    const bool sub = Affine && (info.sb_flags & v16::sb_flag_sub_rep0) != 0u;
    unsigned *const edges = edges_all + size_t(y) * batch_bytes;
    using Codec = EdgeCodec<Affine>;
    const auto literal_edge = [&](unsigned p, unsigned predictor, byte sym) {
        return sub && predictor ? Codec::ref(p - predictor, sym) : Codec::literal(sym);
    };

    // Each warp owns one tile. Lane 0 replaces each code with its distance.
    __shared__ unsigned scratch[expand_warps][32];
    unsigned *const distances = scratch[warp];

    fg::recent_distances recent;
    unsigned pos = 0u, lit_used = 0u, cur_bit = 0u;
    const unsigned max_bits = ebytes * 8u;

    for (unsigned base = 0u; base < ns; base += 32u) {
        const unsigned chunk_cnt = min(32u, ns - base);
        const bool active = lane < chunk_cnt;
        unsigned ll_base = 0u, ll_nb = 0u, ml_base = 0u, ml_nb = 0u, ds_base = 0u, ds_nb = 0u;
        unsigned al_val = 0u;
        bool use_al = false;
        bool slot_ok = true;
        if (active) {
            const uint32_t seq = tseqs[base + lane];
            const unsigned ds_slot = (seq >> 16) & 255u;
            slot_ok = v16::decode_ll_ml(seq & 255u, ll_base, ll_nb) &&
                      v16::decode_ll_ml((seq >> 8) & 255u, ml_base, ml_nb) &&
                      v16::decode_dist(ds_slot, ds_base, ds_nb);
            if (has_v18_seq && ds_slot >= v16::v18_align_slot_min) {
                use_al = true;
                al_val = (seq >> 24) & 15u;
                ds_nb -= 4u;
            }
        }
        if (__any_sync(0xffffffffu, !slot_ok)) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        const unsigned my_bits = ll_nb + ml_nb + ds_nb; // inactive lanes initialized to zero
        const unsigned inc_bits = warp_scan_inc(my_bits, lane);
        const unsigned total_chunk_bits = __shfl_sync(0xffffffffu, inc_bits, 31);
        if (total_chunk_bits > max_bits - cur_bit) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        const unsigned my_bit_off = cur_bit + inc_bits - my_bits;
        cur_bit += total_chunk_bits;

        unsigned ll = 0u, ml = 0u, code = 0u;
        if (active) {
            ll = ll_base;
            ml = ml_base + min_ml;
            code = ds_base;
            unsigned ds_ex = 0u;
            if (my_bits) {
                const unsigned b0 = my_bit_off >> 3;
                const unsigned sh = my_bit_off & 7u;
                uint64_t v = 0ull;
                if (b0 + 8u <= ebytes) {
                    v = uint64_t(ep[b0]) | (uint64_t(ep[b0 + 1u]) << 8) |
                        (uint64_t(ep[b0 + 2u]) << 16) | (uint64_t(ep[b0 + 3u]) << 24) |
                        (uint64_t(ep[b0 + 4u]) << 32) | (uint64_t(ep[b0 + 5u]) << 40) |
                        (uint64_t(ep[b0 + 6u]) << 48) | (uint64_t(ep[b0 + 7u]) << 56);
                } else {
                    const unsigned nbytes = (sh + my_bits + 7u) >> 3;
                    for (unsigned k = 0u; k < nbytes; ++k) v |= uint64_t(ep[b0 + k]) << (8u * k);
                }
                v >>= sh;
                if (ll_nb) { ll += unsigned(v & ((1ull << ll_nb) - 1ull)); v >>= ll_nb; }
                if (ml_nb) { ml += unsigned(v & ((1ull << ml_nb) - 1ull)); v >>= ml_nb; }
                if (ds_nb) { ds_ex = unsigned(v & ((1ull << ds_nb) - 1ull)); }
            }
            code += use_al ? ((ds_ex << 4) | al_val) : ds_ex;
        }
        const unsigned inc_ll = warp_scan_inc(ll, lane);
        const unsigned chunk_ll = __shfl_sync(0xffffffffu, inc_ll, 31);
        const unsigned inc_span = warp_scan_inc(ll + ml, lane);
        const unsigned chunk_span = __shfl_sync(0xffffffffu, inc_span, 31);
        if (chunk_ll > nl - lit_used || chunk_span > tile_raw - pos) {
            if (!lane) atomicExch(error, 1u);
            return;
        }

        const unsigned my_lit = lit_used + inc_ll - ll;
        const unsigned my_pos = tile_start + pos + inc_span - (ll + ml);
        const unsigned my_match_pos = my_pos + ll;

        const unsigned chunk_incoming_rep0 = recent.first;
        unsigned dist = 1u;
        if (__all_sync(0xffffffffu, !active || code >= 3u)) {
            if (active) dist = code - 2u;
            fg::recent_distances suffix{active ? dist : 0u, 0u, 0u};
            #pragma unroll
            for (unsigned d = 1u; d < 32u; d <<= 1) {
                const fg::recent_distances left{
                    __shfl_up_sync(0xffffffffu, suffix.first, d),
                    __shfl_up_sync(0xffffffffu, suffix.second, d),
                    __shfl_up_sync(0xffffffffu, suffix.third, d)
                };
                if ((lane & (2u * d - 1u)) == 2u * d - 1u)
                    suffix = compose_recent(left, suffix);
            }
            const fg::recent_distances chunk{
                __shfl_sync(0xffffffffu, suffix.first, 31),
                __shfl_sync(0xffffffffu, suffix.second, 31),
                __shfl_sync(0xffffffffu, suffix.third, 31)
            };
            if (!lane) recent = compose_recent(recent, chunk);
        } else {
            distances[lane] = code;
            __syncwarp();
            if (!lane) {
                for (unsigned i = 0u; i < chunk_cnt; ++i) {
                    const unsigned d = recent.resolve(distances[i]);
                    distances[i] = d;
                    recent.use(d);
                }
            }
            __syncwarp();
            dist = active ? distances[lane] : 1u;
        }
        if (__any_sync(0xffffffffu, active && (!dist || dist > my_match_pos - info.sb_restart))) {
            if (!lane) atomicExch(error, 1u);
            return;
        }

        // The preceding match's validated distance stays valid throughout
        // this literal run, including overlap and sources in earlier tiles.
        unsigned predictor = 0u;
        if constexpr (Affine) {
            if (sub) {
                const unsigned preceding = __shfl_up_sync(0xffffffffu, dist, 1);
                predictor = lane == 0u ? chunk_incoming_rep0 : preceding;
            }
        }
        // Write literal or residual edges (short direct, long cooperative).
        unsigned long_lits = __ballot_sync(0xffffffffu, ll >= 16u);
        if (ll > 0u && ll < 16u) {
            for (unsigned j = 0u; j < ll; ++j) edges[my_pos + j] = literal_edge(my_pos + j, predictor, tlits[my_lit + j]);
        }
        while (long_lits) {
            const unsigned owner = unsigned(__ffs(long_lits) - 1);
            long_lits &= long_lits - 1u;
            const unsigned o_pos = __shfl_sync(0xffffffffu, my_pos, int(owner));
            const unsigned o_lit = __shfl_sync(0xffffffffu, my_lit, int(owner));
            const unsigned o_len = __shfl_sync(0xffffffffu, ll, int(owner));
            const unsigned o_predictor = (Affine && sub) ? __shfl_sync(0xffffffffu, predictor, int(owner)) : 0u;
            for (unsigned j = lane; j < o_len; j += 32u)
                edges[o_pos + j] = literal_edge(o_pos + j, o_predictor, tlits[o_lit + j]);
        }

        // Write match edges directly (short direct, long cooperative).
        unsigned long_matches = __ballot_sync(0xffffffffu, ml >= 16u);
        const bool short_lane = active && ml < 16u;
        if (__all_sync(0xffffffffu, !short_lane || ml <= dist)) {
            if (short_lane) {
                const unsigned msrc = my_match_pos - dist;
                for (unsigned j = 0u; j < ml; ++j) edges[my_match_pos + j] = msrc + j;
            }
        } else if (short_lane) {
            const unsigned msrc = my_match_pos - dist;
            // Cycle within the original source span even for overlapping copies.
            unsigned ref = msrc;
            for (unsigned j = 0u; j < ml; ++j) {
                edges[my_match_pos + j] = ref;
                ref = ref + 1u == my_match_pos ? msrc : ref + 1u;
            }
        }
        while (long_matches) {
            const unsigned owner = unsigned(__ffs(long_matches) - 1);
            long_matches &= long_matches - 1u;
            const unsigned o_mp = __shfl_sync(0xffffffffu, my_match_pos, int(owner));
            const unsigned o_ml = __shfl_sync(0xffffffffu, ml, int(owner));
            const unsigned o_d = __shfl_sync(0xffffffffu, dist, int(owner));
            const unsigned o_src = o_mp - o_d;
            if (o_ml >= 128u && (o_ml <= o_d || o_d == 1u)) {
                // Peel at most three edges on each side of the aligned body.
                // Distance one repeats a single source, otherwise refs advance.
                const unsigned head = (0u - o_mp) & 3u;
                const unsigned end = o_ml - ((o_ml - head) & 3u);
                const unsigned stride = unsigned(o_d != 1u);
                if (lane < head) edges[o_mp + lane] = o_src + stride * lane;
                for (unsigned j = head + 4u * lane; j < end; j += 128u) {
                    const unsigned ref = o_src + stride * j;
                    *reinterpret_cast<uint4 *>(edges + o_mp + j) =
                        make_uint4(ref, ref + stride, ref + 2u * stride, ref + 3u * stride);
                }
                if (end + lane < o_ml) edges[o_mp + end + lane] = o_src + stride * (end + lane);
            } else if (o_ml <= o_d) {
                for (unsigned j = lane; j < o_ml; j += 32u) edges[o_mp + j] = o_src + j;
            } else if (o_d == 1u) {
                for (unsigned j = lane; j < o_ml; j += 32u) edges[o_mp + j] = o_src;
            } else {
                for (unsigned j = lane; j < o_ml; j += 32u)
                    edges[o_mp + j] = o_src + (j < o_d ? j : (j % o_d));
            }
        }

        lit_used += chunk_ll;
        pos += chunk_span;
    }

    // Verify exact extra-bit consumption and zero padding bits.
    if (((cur_bit + 7u) >> 3) != ebytes ||
        ((cur_bit & 7u) && ebytes && (ep[ebytes - 1u] >> (cur_bit & 7u)) != 0u)) {
        if (!lane) atomicExch(error, 1u);
        return;
    }

    // Emit tail literals.
    const unsigned tail_lits = tile_raw - pos;
    if (tail_lits != nl - lit_used) {
        if (!lane) atomicExch(error, 1u);
        return;
    }
    const unsigned tail_predictor = (Affine && sub) ? __shfl_sync(0xffffffffu, recent.first, 0) : 0u;
    for (unsigned j = lane; j < tail_lits; j += 32u)
        edges[tile_start + pos + j] = literal_edge(tile_start + pos + j, tail_predictor, tlits[lit_used + j]);
}

// ============================================================================
// 3. Verbatim records (direct to output with optional fused Adler-32, or edges)
// ============================================================================
template<bool DirectOutput, bool Affine = false, bool FusedVerify = false>
__global__ void verbatim_kernel(const Stripe *raw_recs, const BatchCounts *counts,
                                const byte *data, unsigned *edges, byte *output,
                                unsigned *error = nullptr) {
    const unsigned y = blockIdx.y;
    if (bool(counts[y].independent_only) != DirectOutput) return;
    if (blockIdx.x >= counts[y].raw_recs) return;
    const Stripe s = raw_recs[y * max_raw_recs + blockIdx.x];
    const byte *src = batch_data(data, counts, y) + s.pos;
    if constexpr (DirectOutput) {
        byte *dst = output + size_t(y) * batch_bytes + s.start;
        const unsigned n = s.raw;
        const unsigned tid = threadIdx.x;
        unsigned a = 0u;
        unsigned long long weighted = 0ull;
        auto acc_word = [&](unsigned word, unsigned w0) {
            if constexpr (FusedVerify) {
                const unsigned b0 = word & 255u;
                const unsigned b1 = (word >> 8) & 255u;
                const unsigned b2 = (word >> 16) & 255u;
                const unsigned b3 = word >> 24;
                a += b0 + b1 + b2 + b3;
                weighted += static_cast<unsigned long long>(b0) * w0 +
                            static_cast<unsigned long long>(b1) * (w0 - 1u) +
                            static_cast<unsigned long long>(b2) * (w0 - 2u) +
                            static_cast<unsigned long long>(b3) * (w0 - 3u);
            }
        };
        if (((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && n >= 32u) {
            const unsigned src_align = static_cast<unsigned>(reinterpret_cast<uintptr_t>(src) & 3u);
            const unsigned vec_n = n >> 4;
            auto *dv = reinterpret_cast<uint4 *>(dst);
            if (src_align == 0u) {
                const auto *sv = reinterpret_cast<const unsigned *>(src);
                for (unsigned vi = tid; vi < vec_n; vi += blockDim.x) {
                    const unsigned off = vi << 2;
                    const uint4 q = make_uint4(__ldg(sv + off), __ldg(sv + off + 1u),
                                               __ldg(sv + off + 2u), __ldg(sv + off + 3u));
                    dv[vi] = q;
                    const unsigned bw = n - (vi << 4);
                    acc_word(q.x, bw);
                    acc_word(q.y, bw - 4u);
                    acc_word(q.z, bw - 8u);
                    acc_word(q.w, bw - 12u);
                }
            } else {
                // Safe aligned 4-byte reads strictly inside [src, src + n).
                // Stop 1 vector early so aligned_base + off + 4 stays within src + n.
                const unsigned safe_vecs = vec_n > 0u ? vec_n - 1u : 0u;
                const unsigned *sv = reinterpret_cast<const unsigned *>(src - src_align);
                const unsigned shift = src_align << 3;
                for (unsigned vi = tid; vi < safe_vecs; vi += blockDim.x) {
                    const unsigned off = vi << 2;
                    const unsigned w0 = __ldg(sv + off);
                    const unsigned w1 = __ldg(sv + off + 1u);
                    const unsigned w2 = __ldg(sv + off + 2u);
                    const unsigned w3 = __ldg(sv + off + 3u);
                    const unsigned w4 = __ldg(sv + off + 4u);
                    const uint4 q = make_uint4(__funnelshift_r(w0, w1, shift),
                                               __funnelshift_r(w1, w2, shift),
                                               __funnelshift_r(w2, w3, shift),
                                               __funnelshift_r(w3, w4, shift));
                    dv[vi] = q;
                    const unsigned bw = n - (vi << 4);
                    acc_word(q.x, bw);
                    acc_word(q.y, bw - 4u);
                    acc_word(q.z, bw - 8u);
                    acc_word(q.w, bw - 12u);
                }
                const unsigned tail0 = safe_vecs << 4;
                for (unsigned i = tail0 + tid; i < n; i += blockDim.x) {
                    const byte v = __ldg(src + i);
                    dst[i] = v;
                    if constexpr (FusedVerify) {
                        a += v;
                        weighted += static_cast<unsigned long long>(v) * (n - i);
                    }
                }
            }
            if (src_align == 0u) {
                const unsigned tail0 = vec_n << 4;
                for (unsigned i = tail0 + tid; i < n; i += blockDim.x) {
                    const byte v = __ldg(src + i);
                    dst[i] = v;
                    if constexpr (FusedVerify) {
                        a += v;
                        weighted += static_cast<unsigned long long>(v) * (n - i);
                    }
                }
            }
        } else {
            for (unsigned i = tid; i < n; i += blockDim.x) {
                const byte v = __ldg(src + i);
                dst[i] = v;
                if constexpr (FusedVerify) {
                    a += v;
                    weighted += static_cast<unsigned long long>(v) * (n - i);
                }
            }
        }
        if constexpr (FusedVerify) {
            unsigned b = static_cast<unsigned>(weighted % 65521ull);
            const unsigned lane = tid & 31u;
            const unsigned warp = tid >> 5;
            #pragma unroll
            for (unsigned d = 16u; d; d >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, d);
                b += __shfl_down_sync(0xffffffffu, b, d);
            }
            __shared__ unsigned sa[8], sb[8];
            if (!lane) { sa[warp] = a; sb[warp] = b; }
            __syncthreads();
            if (!tid) {
                const unsigned nwarps = blockDim.x >> 5;
                unsigned ta = 1u, tb = n;
                for (unsigned w = 0u; w < nwarps; ++w) { ta += sa[w]; tb += sb[w]; }
                if (((ta % 65521u) | ((tb % 65521u) << 16)) != s.checksum)
                    atomicCAS(error, 0u, 3u);
            }
        }
    } else {
        unsigned *dst = edges + size_t(y) * batch_bytes + s.start;
        for (unsigned i = threadIdx.x; i < s.raw; i += blockDim.x) dst[i] = EdgeCodec<Affine>::literal(src[i]);
    }
}

// ============================================================================
// 4. Parallel Direct rANS & FULG v17 WPPE (1 CTA = 4 warps = 128 threads)
// ============================================================================
struct DirectHeader {
    unsigned tr, groups, models;
    unsigned is_wppe, period, rows, prefix, tail, coded_cols, byp_cols, plain_off;
    unsigned group_off[fg::direct_rans_max_groups + 1u];
    byte coded_col[fg::v16::wppe_max_period];
    byte coded_model[fg::v16::wppe_max_period];
    byte byp_col[fg::v16::wppe_max_period];
};

__device__ bool parse_direct_tables(const byte *&p, const byte *end, unsigned models,
                                    uint16_t cdf[4][257]) {
    for (unsigned m = 0u; m < models; ++m) {
        if (end - p < 2) return false;
        const unsigned tag = *p++;
        cdf[m][0] = 0u;
        if (tag == 0u) {
            const unsigned sym = *p++;
            for (unsigned j = 0u; j < 256u; ++j)
                cdf[m][j + 1u] = uint16_t(j < sym ? 0u : fg::ans12_scale);
            continue;
        }
        if (tag > 2u || (tag == 2u && end - p < 32)) return false;
        const byte *bitmap = p;
        if (tag == 2u) p += 32;
        unsigned total = 0u;
        for (unsigned j = 0u; j < 256u; ++j) {
            if (tag == 1u || (bitmap[j >> 3] & (1u << (j & 7u)))) {
                if (p == end) return false;
                unsigned f = *p++;
                if (f >= 128u) {
                    if (p == end || !*p || *p >= 128u) return false;
                    f = (f & 127u) + 128u * unsigned(*p++);
                }
                if ((!f && tag == 2u) || f > fg::ans12_scale - total) return false;
                total += f;
            }
            cdf[m][j + 1u] = uint16_t(total);
        }
        if (total != fg::ans12_scale) return false;
    }
    return true;
}

__device__ bool parse_direct_header(const byte *src, const byte *end, unsigned raw,
                                    DirectHeader &h, uint16_t cdf[4][257],
                                    bool is_v16, bool is_v17) {
    if (src >= end) return false;
    const unsigned mode = *src;
    if (is_v17 && (mode & fg::v16::wppe_flag)) {
        if (end - src < 4) return false;
        h.is_wppe = 1u;
        h.tr = mode & 3u;
        h.models = 1u + ((mode >> 2) & 3u);
        h.groups = 1u << ((mode >> 4) & 3u);
        const bool has_bypass = (mode & 0x40u) != 0u;
        h.period = unsigned(src[1]) + 1u;
        if (h.tr == 3u || h.period < 2u || h.period > fg::v16::wppe_max_period ||
            h.groups > fg::direct_rans_max_groups)
            return false;
        h.prefix = h.tr ? h.period : 0u;
        if (raw < h.prefix + h.period) return false;
        h.rows = (raw - h.prefix) / h.period;
        h.tail = (raw - h.prefix) % h.period;

        const byte *p = src + 2;
        const unsigned bits = (!has_bypass && h.models == 1u) ? 0u
                            : (has_bypass && h.models == 1u) ? 1u
                            : ((!has_bypass) || h.models <= 3u) ? 2u : 4u;
        const unsigned map_bytes = (bits * h.period + 7u) / 8u;
        const unsigned rem_bits = (bits * h.period) % 8u;
        if (size_t(end - p) < map_bytes) return false;
        if (rem_bits && (p[map_bytes - 1u] >> rem_bits) != 0u) return false;

        unsigned coded_cols = 0u, byp_cols = 0u, used_mask = 0u;
        for (unsigned c = 0u; c < h.period; ++c) {
            unsigned id = 1u;
            if (bits) {
                const unsigned val = (p[(c * bits) >> 3] >> ((c * bits) & 7u)) & ((1u << bits) - 1u);
                id = has_bypass ? val : (val + 1u);
            }
            if (id > h.models) return false;
            if (id == 0u) {
                h.byp_col[byp_cols++] = byte(c);
            } else {
                h.coded_col[coded_cols] = byte(c);
                h.coded_model[coded_cols] = byte(id - 1u);
                ++coded_cols;
                used_mask |= 1u << (id - 1u);
            }
        }
        if ((byp_cols != 0u) != has_bypass || coded_cols == 0u ||
            used_mask != ((1u << h.models) - 1u))
            return false;
        h.coded_cols = coded_cols;
        h.byp_cols = byp_cols;
        p += map_bytes;

        if (!parse_direct_tables(p, end, h.models, cdf)) return false;
        if (size_t(end - p) < 2u * h.groups) return false;
        const byte *counts_ptr = p;
        p += 2u * h.groups;
        const size_t plain_bytes = size_t(h.prefix) + size_t(h.rows) * byp_cols + size_t(h.tail);
        if (size_t(end - p) < plain_bytes) return false;
        h.plain_off = unsigned(p - src);
        p += plain_bytes;

        unsigned off = unsigned(p - src);
        const unsigned total_sz = unsigned(end - src);
        for (unsigned g = 0u; g < h.groups; ++g) {
            h.group_off[g] = off;
            const unsigned bytes = 128u + 2u * rd16(counts_ptr + 2u * g);
            if (bytes > total_sz - off) return false;
            off += bytes;
        }
        h.group_off[h.groups] = off;
        return off == total_sz;
    }

    h.is_wppe = 0u;
    h.tr = mode & 7u;
    h.groups = 1u << ((mode >> 3) & 3u);
    h.models = (h.tr == 0u || h.tr == 6u) ? 1u
             : (h.tr == 1u || h.tr == 3u) ? 2u
             : (h.tr == 7u) ? 3u : 4u;
    if ((mode & 0xe0u) != fg::direct_rans_interleaved_flag || h.tr > (is_v16 ? 7u : 6u) ||
        h.groups > fg::direct_rans_max_groups || raw < h.models)
        return false;
    const byte *p = src + 1;
    if (!parse_direct_tables(p, end, h.models, cdf)) return false;
    if (size_t(end - p) < 2u * h.groups) return false;
    const byte *counts_ptr = p;
    p += 2u * h.groups;
    unsigned off = unsigned(p - src);
    const unsigned total_sz = unsigned(end - src);
    for (unsigned g = 0u; g < h.groups; ++g) {
        h.group_off[g] = off;
        const unsigned bytes = 128u + 2u * rd16(counts_ptr + 2u * g);
        if (bytes > total_sz - off) return false;
        off += bytes;
    }
    h.group_off[h.groups] = off;
    return off == total_sz;
}

template<bool DirectOutput, bool Affine = false>
__global__ void direct_rans_kernel(const Stripe *direct_recs, const BatchCounts *counts,
                                   const byte *data, unsigned *edges, byte *output,
                                   unsigned *error) {
    const unsigned y = blockIdx.y;
    if (bool(counts[y].independent_only) != DirectOutput) return;
    if (blockIdx.x >= counts[y].direct) return;
    const Stripe s = direct_recs[y * max_direct_recs + blockIdx.x];
    const byte *base = batch_data(data, counts, y);
    const byte *src = base + s.pos;
    const byte *end = base + s.end;

    __shared__ DirectHeader h;
    __shared__ uint16_t cdf[4][257];
    __shared__ byte sym_lut[4][4096];
    __shared__ byte group_carry[fg::direct_rans_max_groups][4];
    __shared__ byte wppe_chunk_tot[128];
    __shared__ bool valid;

    const unsigned tid = threadIdx.x;
    const unsigned warp_id = tid >> 5;
    const unsigned lane = tid & 31u;

    if (!tid)
        valid = parse_direct_header(src, end, s.raw, h, cdf,
                                    counts[y].is_v16 != 0u, counts[y].is_v17 != 0u);
    __syncthreads();
    if (!valid) {
        if (!tid) atomicExch(error, 1u);
        return;
    }

    // Cooperatively build O(1) 4096-entry symbol lookup tables (16 KiB smem total).
    // Uniform 32 binary-search steps per thread guarantees O(1) even for peaked tables.
    for (unsigned m = 0u; m < h.models; ++m) {
        const uint16_t *ends = cdf[m] + 1;
        for (unsigned slot = tid; slot < 4096u; slot += 128u) {
            unsigned x = 0u;
            #pragma unroll
            for (unsigned d = 128u; d; d >>= 1)
                if (ends[x + d - 1u] <= slot) x += d;
            sym_lut[m][slot] = byte(x);
        }
    }
    __syncthreads();

    byte *out_b = DirectOutput ? (output + size_t(y) * batch_bytes + s.start) : nullptr;
    unsigned *out_e = DirectOutput ? nullptr : (edges + size_t(y) * batch_bytes + s.start);

    if (h.is_wppe) {
        const unsigned P = h.period;
        const unsigned rows = h.rows;
        const unsigned prefix = h.prefix;
        const unsigned tail = h.tail;
        const unsigned coded_cols = h.coded_cols;
        const unsigned byp_cols = h.byp_cols;
        const byte *plain = src + h.plain_off;

        // 1. Copy prefix, tail, and bypass columns in parallel across 128 threads.
        if (prefix && tid < prefix) {
            if constexpr (DirectOutput) out_b[tid] = plain[tid];
            else out_e[tid] = EdgeCodec<Affine>::literal(plain[tid]);
        }
        if (tail && tid < tail) {
            const byte v = plain[prefix + rows * byp_cols + tid];
            if constexpr (DirectOutput) out_b[prefix + rows * P + tid] = v;
            else out_e[prefix + rows * P + tid] = EdgeCodec<Affine>::literal(v);
        }
        if (byp_cols) {
            const byte *byp_src = plain + prefix;
            const unsigned total_byp = rows * byp_cols;
            for (unsigned idx = tid; idx < total_byp; idx += 128u) {
                const unsigned r = idx / byp_cols;
                const unsigned bi = idx - r * byp_cols;
                const unsigned pos = prefix + r * P + unsigned(h.byp_col[bi]);
                const byte v = byp_src[idx];
                if constexpr (DirectOutput) out_b[pos] = v;
                else out_e[pos] = EdgeCodec<Affine>::literal(v);
            }
        }

        // 2. Decode G warp-interleaved 32-lane 16-bit rANS groups.
        const unsigned total_coded = rows * coded_cols;
        const unsigned blocks32 = total_coded >> 5;
        const unsigned groups = h.groups;
        const unsigned step_rows = 32u / coded_cols;
        const unsigned step_rem = 32u % coded_cols;
        bool ok = true;

        for (unsigned g = warp_id; g < groups; g += 4u) {
            const byte *p = src + h.group_off[g];
            const byte *g_end = src + h.group_off[g + 1u];
            unsigned state = rd32(p + 4u * lane);
            if (!__all_sync(0xffffffffu, state >= fg::ans16_lower)) {
                ok = false;
                continue;
            }
            const byte *q = p + 128;
            const unsigned first = (g * blocks32 / groups) * 32u;
            const unsigned last = (g + 1u == groups) ? total_coded : ((g + 1u) * blocks32 / groups) * 32u;
            unsigned k0 = first + lane;
            unsigned row = k0 / coded_cols;
            unsigned ci = k0 - row * coded_cols;

            if (byp_cols == 0u) {
                for (unsigned i = first; i < last; i += 32u) {
                    const bool active = (i + lane) < last;
                    const unsigned m = unsigned(h.coded_model[ci]);
                    const unsigned slot = state & 4095u;
                    const unsigned x0 = sym_lut[m][slot];
                    const unsigned base = cdf[m][x0];
                    const unsigned freq = unsigned(cdf[m][x0 + 1u]) - base;
                    if (active) state = freq * (state >> 12) + (slot - base);
                    const bool refill = active && state < fg::ans16_lower;
                    const unsigned mask = __ballot_sync(0xffffffffu, refill);
                    const unsigned used = 2u * unsigned(__popc(mask));
                    if (unsigned(g_end - q) < used) {
                        ok = false;
                        break;
                    }
                    if (refill)
                        state = (state << 16) | rd16(q + 2u * unsigned(__popc(mask & ((1u << lane) - 1u))));
                    q += used;
                    if (active) {
                        if constexpr (DirectOutput) out_b[prefix + i + lane] = byte(x0);
                        else out_e[prefix + i + lane] = EdgeCodec<Affine>::literal(byte(x0));
                    }
                    ci += step_rem;
                    if (ci >= coded_cols) ci -= coded_cols;
                }
            } else {
                for (unsigned i = first; i < last; i += 32u) {
                    const bool active = (i + lane) < last;
                    const unsigned m = unsigned(h.coded_model[ci]);
                    const unsigned slot = state & 4095u;
                    const unsigned x0 = sym_lut[m][slot];
                    const unsigned base = cdf[m][x0];
                    const unsigned freq = unsigned(cdf[m][x0 + 1u]) - base;
                    if (active) state = freq * (state >> 12) + (slot - base);
                    const bool refill = active && state < fg::ans16_lower;
                    const unsigned mask = __ballot_sync(0xffffffffu, refill);
                    const unsigned used = 2u * unsigned(__popc(mask));
                    if (unsigned(g_end - q) < used) {
                        ok = false;
                        break;
                    }
                    if (refill)
                        state = (state << 16) | rd16(q + 2u * unsigned(__popc(mask & ((1u << lane) - 1u))));
                    q += used;
                    if (active) {
                        const unsigned out_pos = prefix + row * P + unsigned(h.coded_col[ci]);
                        if constexpr (DirectOutput) out_b[out_pos] = byte(x0);
                        else out_e[out_pos] = EdgeCodec<Affine>::literal(byte(x0));
                    }
                    row += step_rows;
                    ci += step_rem;
                    if (ci >= coded_cols) { ci -= coded_cols; ++row; }
                }
            }
            if (q != g_end || !__all_sync(0xffffffffu, state == fg::ans16_lower)) ok = false;
        }

        if (!__syncthreads_and(ok)) {
            if (!tid) atomicExch(error, 1u);
            return;
        }

        // 3. 128-thread blocked column scan for delta-P (tr==1) / xor-P (tr==2) on coded columns.
        if (h.tr != 0u) {
            const unsigned chunks = min(rows, 128u / coded_cols);
            const unsigned active_threads = chunks * coded_cols;
            if (tid < active_threads) {
                const unsigned chunk = tid / coded_cols;
                const unsigned ci = tid - chunk * coded_cols;
                const unsigned col = unsigned(h.coded_col[ci]);
                const unsigned r0 = (chunk * rows) / chunks;
                const unsigned r1 = ((chunk + 1u) * rows) / chunks;
                unsigned acc = 0u;
                for (unsigned r = r0; r < r1; ++r) {
                    const unsigned idx = prefix + r * P + col;
                    if constexpr (DirectOutput) {
                        const unsigned v = out_b[idx];
                        acc = (h.tr == 1u) ? ((acc + v) & 255u) : (acc ^ v);
                        out_b[idx] = byte(acc);
                    } else {
                        const unsigned v = EdgeCodec<Affine>::value(out_e[idx]);
                        acc = (h.tr == 1u) ? ((acc + v) & 255u) : (acc ^ v);
                        out_e[idx] = EdgeCodec<Affine>::literal(byte(acc));
                    }
                }
                wppe_chunk_tot[tid] = byte(acc);
            }
            __syncthreads();
            if (tid < coded_cols) {
                const unsigned col = unsigned(h.coded_col[tid]);
                unsigned base = plain[col];
                for (unsigned c = 0u; c < chunks; ++c) {
                    const unsigned d = wppe_chunk_tot[c * coded_cols + tid];
                    wppe_chunk_tot[c * coded_cols + tid] = byte(base);
                    base = (h.tr == 1u) ? ((base + d) & 255u) : (base ^ d);
                }
            }
            __syncthreads();
            if (tid < active_threads) {
                const unsigned chunk = tid / coded_cols;
                const unsigned ci = tid - chunk * coded_cols;
                const unsigned col = unsigned(h.coded_col[ci]);
                const unsigned base = wppe_chunk_tot[tid];
                const unsigned r0 = (chunk * rows) / chunks;
                const unsigned r1 = ((chunk + 1u) * rows) / chunks;
                for (unsigned r = r0; r < r1; ++r) {
                    const unsigned idx = prefix + r * P + col;
                    if constexpr (DirectOutput) {
                        const unsigned v = out_b[idx];
                        out_b[idx] = byte((h.tr == 1u) ? (v + base) : (v ^ base));
                    } else {
                        const unsigned v = EdgeCodec<Affine>::value(out_e[idx]);
                        out_e[idx] = EdgeCodec<Affine>::literal(byte((h.tr == 1u) ? (v + base) : (v ^ base)));
                    }
                }
            }
        }
        return;
    }

    const unsigned model = lane % h.models;
    const byte *lut = sym_lut[model];
    const uint16_t *mcdf = cdf[model];
    const unsigned tr = h.tr;
    const unsigned groups = h.groups;
    const unsigned models = h.models;
    bool ok = true;

    for (unsigned g = warp_id; g < groups; g += 4u) {
        const byte *p = src + h.group_off[g];
        const byte *g_end = src + h.group_off[g + 1u];
        unsigned state = rd32(p + 4u * lane);
        if (!__all_sync(0xffffffffu, state >= fg::ans16_lower)) {
            ok = false;
            continue;
        }
        const byte *q = p + 128;
        const unsigned first = (g * (s.raw / 32u) / groups) * 32u;
        const unsigned last = (g + 1u == groups) ? s.raw : ((g + 1u) * (s.raw / 32u) / groups) * 32u;
        unsigned carry = 0u;
        if (tr <= 2u) {
            for (unsigned i = first; i < last; i += 32u) {
                const bool active = (i + lane) < last;
                const unsigned slot = state & 4095u;
                const unsigned x0 = lut[slot];
                const unsigned base = mcdf[x0];
                const unsigned freq = unsigned(mcdf[x0 + 1u]) - base;
                if (active) state = freq * (state >> 12) + (slot - base);
                const bool refill = active && state < fg::ans16_lower;
                const unsigned mask = __ballot_sync(0xffffffffu, refill);
                const unsigned used = 2u * unsigned(__popc(mask));
                if (unsigned(g_end - q) < used) {
                    ok = false;
                    break;
                }
                if (refill) state = (state << 16) | rd16(q + 2u * unsigned(__popc(mask & ((1u << lane) - 1u))));
                q += used;
                if (active) {
                    if constexpr (DirectOutput) out_b[i + lane] = byte(x0);
                    else out_e[i + lane] = EdgeCodec<Affine>::literal(byte(x0));
                }
            }
        } else {
            for (unsigned i = first; i < last; i += 32u) {
                const bool active = (i + lane) < last;
                const unsigned cur_m = (tr == 7u) ? ((i + lane) % 3u) : model;
                const unsigned slot = state & 4095u;
                const unsigned x0 = (tr == 7u) ? sym_lut[cur_m][slot] : lut[slot];
                const unsigned base = (tr == 7u) ? cdf[cur_m][x0] : mcdf[x0];
                const unsigned freq = unsigned((tr == 7u) ? cdf[cur_m][x0 + 1u] : mcdf[x0 + 1u]) - base;
                if (active) state = freq * (state >> 12) + (slot - base);
                const bool refill = active && state < fg::ans16_lower;
                const unsigned mask = __ballot_sync(0xffffffffu, refill);
                const unsigned used = 2u * unsigned(__popc(mask));
                if (unsigned(g_end - q) < used) {
                    ok = false;
                    break;
                }
                if (refill) state = (state << 16) | rd16(q + 2u * unsigned(__popc(mask & ((1u << lane) - 1u))));
                q += used;
                unsigned x = x0;
                for (unsigned d = models; d < 32u; d <<= 1) {
                    const unsigned prev = __shfl_up_sync(0xffffffffu, x, d);
                    if (lane >= d) x = (tr == 5u) ? (x ^ prev) : (x + prev);
                }
                x = (tr == 5u) ? (x ^ carry) : (x + carry);
                carry = __shfl_sync(0xffffffffu, x, 32u - models + model);
                if (active) {
                    if constexpr (DirectOutput) out_b[i + lane] = byte(x);
                    else out_e[i + lane] = EdgeCodec<Affine>::literal(byte(x));
                }
            }
        }
        if (q != g_end || !__all_sync(0xffffffffu, state == fg::ans16_lower)) ok = false;
        if (tr >= 3u && lane < models) {
            const unsigned cslot = (tr == 7u) ? ((last + lane) % 3u) : lane;
            group_carry[g][cslot] = byte(carry);
        }
    }

    if (!__syncthreads_and(ok)) {
        if (!tid) atomicExch(error, 1u);
        return;
    }

    // Parallel carry-prefix repair across groups for delta/xor transforms.
    if (tr >= 3u && groups > 1u) {
        if (tid < models) {
            unsigned acc = 0u;
            for (unsigned g = 0u; g < groups; ++g) {
                const unsigned delta = group_carry[g][tid];
                group_carry[g][tid] = byte(acc);
                acc = (tr == 5u) ? (acc ^ delta) : ((acc + delta) & 255u);
            }
        }
        __syncthreads();
        for (unsigned g = 1u; g < groups; ++g) {
            const unsigned first = (g * (s.raw / 32u) / groups) * 32u;
            const unsigned last = (g + 1u == groups) ? s.raw : ((g + 1u) * (s.raw / 32u) / groups) * 32u;
            for (unsigned i = first + tid; i < last; i += 128u) {
                const unsigned inc = group_carry[g][i % models];
                if constexpr (DirectOutput) {
                    const unsigned v = out_b[i];
                    out_b[i] = byte(tr == 5u ? (v ^ inc) : (v + inc));
                } else {
                    const unsigned v = EdgeCodec<Affine>::value(out_e[i]);
                    out_e[i] = EdgeCodec<Affine>::literal(byte(tr == 5u ? (v ^ inc) : (v + inc)));
                }
            }
        }
    }

    // Parallel inverse RGB channel decorrelation: R += G, B += G.
    if (tr == 7u) {
        __syncthreads();
        const unsigned pixels = s.raw / 3u;
        for (unsigned p = tid; p < pixels; p += 128u) {
            const unsigned idx = p * 3u;
            if constexpr (DirectOutput) {
                const unsigned gv = out_b[idx + 1u];
                out_b[idx] = byte(out_b[idx] + gv);
                out_b[idx + 2u] = byte(out_b[idx + 2u] + gv);
            } else {
                const unsigned gv = EdgeCodec<Affine>::value(out_e[idx + 1u]);
                out_e[idx] = EdgeCodec<Affine>::literal(byte(EdgeCodec<Affine>::value(out_e[idx]) + gv));
                out_e[idx + 2u] = EdgeCodec<Affine>::literal(byte(EdgeCodec<Affine>::value(out_e[idx + 2u]) + gv));
            }
        }
    }
}

// ============================================================================
// 5. Structured Entropy (SPPE) — templated on DirectOutput
// ============================================================================
namespace sppe_dec {
constexpr unsigned scale = fg::sppe_lut_size;
struct Header {
    unsigned period, transform, groups, rows, bypass, coded, prefix, tail, plain;
    unsigned offset[fg::sppe_max_streams + 1u];
    unsigned column[fg::sppe_max_period];
    unsigned model[fg::sppe_max_models];
    unsigned short code[fg::sppe_max_models][256];
    byte len[fg::sppe_max_models][256];
};

__device__ bool parse_model(Header &h, unsigned m, const byte *&p, const byte *end) {
    if (end - p < 2) return false;
    const unsigned tag = *p++;
    if (!tag) { h.model[m] = *p++; return true; }
    const byte *bitmap = nullptr, *list = nullptr;
    unsigned count = 256u;
    if (tag == 2u) {
        if (end - p < 32) return false;
        bitmap = p;
        count = 0u;
        for (unsigned i = 0u; i < 32u; ++i) count += unsigned(__popc(*p++));
    } else if (tag == 3u) {
        count = unsigned(*p++) + 1u;
        if (count > 64u || unsigned(end - p) < count) return false;
        list = p;
        p += count;
        for (unsigned i = 1u; i < count; ++i)
            if (list[i] <= list[i - 1u]) return false;
    } else if (tag != 1u) return false;
    if (count < 2u || unsigned(end - p) < (count + 1u) / 2u || ((count & 1u) && (p[count / 2u] >> 4)))
        return false;
    unsigned hist[fg::sppe_max_code_bits + 1u]{};
    unsigned k = 0u;
    for (unsigned s = 0u; s < 256u; ++s) {
        unsigned l = 0u;
        if ((!bitmap || (bitmap[s >> 3] & (1u << (s & 7u)))) && (!list || (k < count && list[k] == s))) {
            l = (p[k >> 1] >> (4u * (k & 1u))) & 15u;
            if (l > fg::sppe_max_code_bits || (!l && tag != 1u)) return false;
            if (l) ++hist[l];
            ++k;
        }
        h.len[m][s] = byte(l);
    }
    p += (count + 1u) / 2u;
    unsigned next = 0u;
    for (unsigned l = 1u; l <= fg::sppe_max_code_bits; ++l) {
        const unsigned n = hist[l];
        hist[l] = next;
        next += n;
        if (l < fg::sppe_max_code_bits) next *= 2u;
    }
    if (next != scale) return false;
    for (unsigned s = 0u; s < 256u; ++s) {
        const unsigned l = h.len[m][s];
        if (l) h.code[m][s] = static_cast<unsigned short>(__brev(hist[l]++) >> (32u - l));
    }
    h.model[m] = (m + 1u) * scale;
    return true;
}

__device__ bool parse_header(Header &h, const byte *src, const byte *end, unsigned raw) {
    if (end - src < 2) return false;
    const unsigned mode = src[0], models = 1u + ((mode >> 2) & 7u);
    h.period = unsigned(src[1]) + 1u;
    h.transform = mode & 3u;
    h.groups = 1u << ((mode >> 5) & 3u);
    h.prefix = h.transform ? h.period : 0u;
    if (models > fg::sppe_max_models || h.transform == 3u || raw < h.prefix + h.period) return false;
    h.rows = (raw - h.prefix) / h.period;
    h.tail = (raw - h.prefix) % h.period;
    const byte *p = src + 2;
    const unsigned bits = (models == 1u) ? (mode >> 7) : (models <= 3u ? 2u : 4u);
    const unsigned map = (bits * h.period + 7u) / 8u, rem = (bits * h.period) % 8u;
    if (unsigned(end - p) < map || (rem && (p[map - 1u] >> rem))) return false;
    unsigned used = 0u;
    h.bypass = h.coded = 0u;
    for (unsigned j = 0u; j < h.period; ++j) {
        const unsigned id = bits ? ((p[(j * bits) >> 3] >> ((j * bits) & 7u)) & ((1u << bits) - 1u)) : 1u;
        if (id > models) return false;
        h.column[j] = id;
        if (id) used |= 1u << (id - 1u);
        else ++h.bypass;
    }
    if (used != ((1u << models) - 1u) || bool(mode & 128u) != bool(h.bypass)) return false;
    p += map;
    for (unsigned m = 0u; m < models; ++m)
        if (!parse_model(h, m, p, end)) return false;
    for (unsigned j = 0u; j < h.period; ++j) {
        const unsigned id = h.column[j];
        h.column[j] = id ? h.model[id - 1u] : 256u;
        if (h.column[j] >= scale) ++h.coded;
    }
    if (!h.coded && h.groups != 1u) return false;
    const unsigned directory = h.coded ? 4u * h.groups : 0u;
    const unsigned plain = h.prefix + h.rows * h.bypass + h.tail;
    if (unsigned(end - p) < directory + plain) return false;
    h.plain = unsigned(p - src) + directory;
    unsigned at = h.plain + plain;
    const unsigned total = unsigned(end - src);
    for (unsigned g = 0u; g < h.groups; ++g) {
        h.offset[g] = at;
        const unsigned sz = h.coded ? rd32(p + 4u * g) : 0u;
        if (sz > total - at) return false;
        at += sz;
    }
    h.offset[h.groups] = at;
    return at == total;
}

template<bool DirectOutput, bool Uniform, bool Affine>
__device__ __forceinline__ bool decode_stream(const Header &h, const unsigned short *lut,
                                              const byte *src, byte *out_b, unsigned *out_e,
                                              unsigned g, unsigned *acc) {
    const unsigned first = g * h.rows / h.groups;
    const unsigned last = (g + 1u) * h.rows / h.groups;
    const byte *p = src + h.offset[g];
    const byte *end = src + h.offset[g + 1u];
    const byte *plain = src + h.plain + h.prefix + first * h.bypass;
    unsigned long long bits = 0ull;
    unsigned left = 0u;
    for (unsigned j = 0u; j < h.prefix; ++j) acc[j] = 0u;
    const unsigned base_off = h.prefix + first * h.period;
    const unsigned count = (last - first) * h.period;
    unsigned j = 0u;
    for (unsigned i = 0u; i < count; ++i) {
        const unsigned col = Uniform ? scale : h.column[j];
        unsigned sym = col;
        if (col == 256u) {
            sym = *plain++;
        } else if (col >= scale) {
            if (left < fg::sppe_max_code_bits) {
                if (end - p >= 4) {
                    bits |= static_cast<unsigned long long>(rd32(p)) << left;
                    p += 4;
                    left += 32u;
                } else {
                    while (p < end) {
                        bits |= static_cast<unsigned long long>(*p++) << left;
                        left += 8u;
                    }
                }
            }
            const unsigned entry = lut[col - scale + (bits & (scale - 1u))];
            const unsigned l = entry >> 8;
            if (l > left) return false;
            bits >>= l;
            left -= l;
            sym = entry & 255u;
        }
        if (h.transform) {
            sym = (h.transform == 1u) ? (acc[j] + sym) : (acc[j] ^ sym);
            acc[j] = sym;
        }
        if constexpr (DirectOutput) out_b[base_off + i] = byte(sym);
        else out_e[base_off + i] = EdgeCodec<Affine>::literal(byte(sym));
        if ((!Uniform || h.transform) && ++j == h.period) j = 0u;
    }
    return p == end && left < 8u && !bits;
}

template<bool DirectOutput, bool Affine = false>
__global__ void decode_kernel(const Stripe *struct_recs, const BatchCounts *counts,
                              const byte *data, unsigned *edges, byte *output, unsigned *error) {
    const unsigned y = blockIdx.y, lane = threadIdx.x;
    if (bool(counts[y].independent_only) != DirectOutput) return;
    if (blockIdx.x >= counts[y].structured) return;
    const Stripe s = struct_recs[y * max_struct_recs + blockIdx.x];
    const byte *src = batch_data(data, counts, y) + s.pos;
    byte *out_b = DirectOutput ? (output + size_t(y) * batch_bytes + s.start) : nullptr;
    unsigned *out_e = DirectOutput ? nullptr : (edges + size_t(y) * batch_bytes + s.start);

    __shared__ Header h;
    __shared__ unsigned short lut[fg::sppe_max_models * scale];
    __shared__ unsigned sums[fg::sppe_max_streams][fg::sppe_max_period + 1u];
    __shared__ bool valid;
    if (!lane) valid = parse_header(h, src, src + (s.end - s.pos), s.raw);
    __syncthreads();
    bool ok = valid;
    if (ok) {
        const unsigned models = 1u + ((src[0] >> 2) & 7u);
        for (unsigned m = 0u; m < models; ++m) {
            if (h.model[m] < scale) continue;
            for (unsigned sym = lane; sym < 256u; sym += blockDim.x) {
                const unsigned l = h.len[m][sym];
                if (l) {
                    for (unsigned k = h.code[m][sym]; k < scale; k += (1u << l))
                        lut[m * scale + k] = static_cast<unsigned short>((l << 8) | sym);
                }
            }
        }
        __syncthreads();
        for (unsigned i = lane; i < h.prefix; i += blockDim.x) {
            if constexpr (DirectOutput) out_b[i] = src[h.plain + i];
            else out_e[i] = EdgeCodec<Affine>::literal(src[h.plain + i]);
        }
        for (unsigned i = lane; i < h.tail; i += blockDim.x) {
            const byte v = src[h.plain + h.prefix + h.rows * h.bypass + i];
            if constexpr (DirectOutput) out_b[s.raw - h.tail + i] = v;
            else out_e[s.raw - h.tail + i] = EdgeCodec<Affine>::literal(v);
        }
        if (lane < h.groups) {
            ok = (h.coded == h.period && models == 1u)
                ? decode_stream<DirectOutput, true, Affine>(h, lut, src, out_b, out_e, lane, sums[lane])
                : decode_stream<DirectOutput, false, Affine>(h, lut, src, out_b, out_e, lane, sums[lane]);
        }
    }
    if (!__syncthreads_and(ok)) {
        if (!lane) atomicExch(error, 1u);
        return;
    }
    if (!h.transform) return;
    if (lane < h.period) {
        unsigned base = src[h.plain + lane];
        for (unsigned g = 0u; g < h.groups; ++g) {
            const unsigned delta = sums[g][lane];
            sums[g][lane] = base;
            base = (h.transform == 1u) ? (base + delta) : (base ^ delta);
        }
    }
    __syncthreads();
    for (unsigned g = 0u; g < h.groups; ++g) {
        const unsigned first = (g * h.rows / h.groups + 1u) * h.period;
        const unsigned last = ((g + 1u) * h.rows / h.groups + 1u) * h.period;
        for (unsigned i = first + lane; i < last; i += blockDim.x) {
            const unsigned base = sums[g][i % h.period];
            if constexpr (DirectOutput) {
                const unsigned x = out_b[i];
                out_b[i] = byte(h.transform == 1u ? (x + base) : (x ^ base));
            } else {
                const unsigned x = EdgeCodec<Affine>::value(out_e[i]);
                out_e[i] = EdgeCodec<Affine>::literal(byte(h.transform == 1u ? (x + base) : (x ^ base)));
            }
        }
    }
}
} // namespace sppe_dec

// ============================================================================
// 6. v7 / fallback LZ & entropy records (1 warp per record)
// ============================================================================
__device__ unsigned parse_v7_tables(const byte *src, const byte *end, bool slots, unsigned lits,
                                    unsigned table[][fg::ans_scale]) {
    const byte *p = src;
    for (unsigned m = 0u; m < (slots ? 4u : 1u); ++m) {
        const unsigned alphabet = m ? 64u : 256u;
        unsigned total = 0u;
        const byte *bitmap = p;
        if (slots) {
            if (unsigned(end - p) < alphabet / 8u) return 0u;
            p += alphabet / 8u;
        }
        for (unsigned sym = 0u; sym < alphabet; ++sym) {
            if (slots && !(bitmap[sym >> 3] & (1u << (sym & 7u)))) continue;
            if (p == end) return 0u;
            unsigned freq = *p++;
            if (freq >= 128u) {
                if (p == end || !*p || *p >= 128u) return 0u;
                freq = (freq & 127u) + 128u * unsigned(*p++);
            }
            if ((slots && !freq) || freq > fg::ans_scale - total) return 0u;
            for (unsigned i = 0u; i < freq; ++i)
                table[m][total + i] = sym | (freq << 8) | (i << 19);
            total += freq;
        }
        if (total != ((m || lits) ? fg::ans_scale : 0u)) return 0u;
    }
    return unsigned(p - src);
}

struct V7Tokens {
    const byte *p, *end, *side, *control_floor;
    unsigned bits, used;

    __device__ unsigned field() {
        if (side) {
            if (end == control_floor) return ~0u;
            const unsigned slot = *--end;
            if (slot < 16u) return slot;
            const unsigned tail = 3u + (slot - 16u) / 2u;
            if (tail > bits - used || tail > 26u) return ~0u;
            unsigned long long v = 0ull;
            for (unsigned j = used / 8u; j < (used + tail + 7u) / 8u; ++j)
                v |= static_cast<unsigned long long>(side[j]) << (8u * (j - used / 8u));
            const unsigned result = ((2u + (slot & 1u)) << tail) |
                                    (static_cast<unsigned>(v >> (used & 7u)) & ((1u << tail) - 1u));
            used += tail;
            return result;
        }
        unsigned x = 0u;
        for (unsigned i = 0u; i < 28u && p < end; i += 7u) {
            const unsigned b = *p++;
            x |= (b & 127u) << i;
            if (b < 128u) return (i && !b) ? ~0u : x;
        }
        return ~0u;
    }
};

__device__ __forceinline__ unsigned rd_varint_plain(const byte *&p, const byte *end) {
    if (p >= end) return ~0u;
    const unsigned b0 = __ldg(p++);
    if (b0 < 128u) return b0;
    if (p >= end) return ~0u;
    const unsigned b1 = __ldg(p++);
    if (b1 < 128u) return b1 ? ((b0 & 127u) | (b1 << 7)) : ~0u;
    unsigned x = (b0 & 127u) | ((b1 & 127u) << 7);
    for (unsigned i = 14u; i < 28u && p < end; i += 7u) {
        const unsigned b = __ldg(p++);
        x |= (b & 127u) << i;
        if (b < 128u) return b ? x : ~0u;
    }
    return ~0u;
}

// Vectorized 32-lane warp copy of n bytes from arbitrary src to arbitrary dst
// (non-overlapping). Uses aligned 32-bit loads + funnel-shift for n >= 32.
__device__ __forceinline__ void warp_copy_bytes(byte *dst, const byte *src, unsigned n, unsigned lane) {
    if (n < 32u) {
        if (lane < n) dst[lane] = __ldg(src + lane);
        return;
    }
    const unsigned head = (4u - (unsigned(reinterpret_cast<uintptr_t>(dst)) & 3u)) & 3u;
    if (lane < head) dst[lane] = __ldg(src + lane);
    const unsigned rem = n - head;
    const unsigned words = rem >> 2;
    const byte *sp = src + head;
    uint32_t *dp = reinterpret_cast<uint32_t *>(dst + head);
    const unsigned salign = unsigned(reinterpret_cast<uintptr_t>(sp)) & 3u;
    if (salign == 0u) {
        const uint32_t *sw = reinterpret_cast<const uint32_t *>(sp);
        for (unsigned w = lane; w < words; w += 32u) dp[w] = __ldg(sw + w);
    } else {
        const uint32_t *sw = reinterpret_cast<const uint32_t *>(sp - salign);
        const unsigned shift = salign * 8u;
        for (unsigned w = lane; w < words; w += 32u) {
            const uint32_t lo = __ldg(sw + w);
            const uint32_t hi = __ldg(sw + w + 1u);
            dp[w] = __funnelshift_r(lo, hi, shift);
        }
    }
    const unsigned done = head + (words << 2);
    if (done + lane < n) dst[done + lane] = __ldg(src + done + lane);
}

// High-occupancy zero-SMEM v7 plain-LZ expander (4 warps/CTA, 1 warp per record).
template<bool DirectOutput, bool Affine = false>
__global__ void expand_v7_plain_kernel(const Stripe *v7_recs, const BatchCounts *counts,
                                       const byte *data, unsigned *edges, byte *output, unsigned *error) {
    const unsigned y = blockIdx.y;
    if (bool(counts[y].independent_only) != DirectOutput) return;
    const unsigned rec = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (rec >= counts[y].v7) return;
    const Stripe s = v7_recs[y * max_v7_recs + rec];
    const byte *base = batch_data(data, counts, y);
    const byte *p = base + s.pos;
    const byte *end = base + s.end;
    unsigned *bedges = DirectOutput ? nullptr : edges + size_t(y) * batch_bytes;
    byte *bout = output + size_t(y) * batch_bytes;
    const unsigned lane = threadIdx.x & 31u;
    const bool use_repeat = (s.aux & fg::repeat_flag) != 0u;

    unsigned pos = s.start;
    const unsigned stop = pos + s.raw;
    fg::recent_distances recent;
    while (pos < stop) {
        const unsigned n = rd_varint_plain(p, end);
        if (n > stop - pos || n > unsigned(end - p)) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        if constexpr (DirectOutput) {
            if (n < 32u) {
                if (lane < n) bout[pos + lane] = __ldg(p + lane);
            } else {
                warp_copy_bytes(bout + pos, p, n, lane);
            }
        } else {
            for (unsigned j = lane; j < n; j += 32u) bedges[pos + j] = EdgeCodec<Affine>::literal(__ldg(p + j));
        }
        pos += n;
        p += n;
        if (pos == stop) break;
        const unsigned length = rd_varint_plain(p, end);
        const unsigned code = rd_varint_plain(p, end);
        if (length == ~0u || code == ~0u) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        const unsigned d = use_repeat ? recent.resolve(code) : code;
        if (!d || d > pos - s.restart || stop - pos < 4u || length > stop - pos - 4u) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        if (use_repeat) recent.use(d);
        const unsigned mlen = length + 4u;
        const unsigned msrc = pos - d;
        __syncwarp();
        if constexpr (DirectOutput) {
            if (mlen <= d) {
                if (mlen < 32u) {
                    if (lane < mlen) bout[pos + lane] = bout[msrc + lane];
                } else {
                    for (unsigned j = lane; j < mlen; j += 32u) bout[pos + j] = bout[msrc + j];
                }
            } else if (d == 1u) {
                const byte fill = bout[msrc];
                for (unsigned j = lane; j < mlen; j += 32u) bout[pos + j] = fill;
            } else if (d >= 32u) {
                for (unsigned off = 0u; off < mlen; off += d) {
                    const unsigned step = min(d, mlen - off);
                    for (unsigned j = lane; j < step; j += 32u) bout[pos + off + j] = bout[msrc + j];
                    __syncwarp();
                }
            } else {
                const byte period_byte = bout[msrc + (lane < d ? lane : 0u)];
                unsigned cur = 0u;
                while (cur < mlen) {
                    const unsigned step = min(d, mlen - cur);
                    if (lane < step) bout[pos + cur + lane] = period_byte;
                    cur += d;
                }
            }
        } else {
            if (mlen <= d) {
                for (unsigned j = lane; j < mlen; j += 32u) {
                    const unsigned ref = msrc + j;
                    bedges[pos + j] = (ref >= s.start) ? bedges[ref] : ref;
                }
            } else if (d == 1u) {
                const unsigned fill = (msrc >= s.start) ? bedges[msrc] : msrc;
                for (unsigned j = lane; j < mlen; j += 32u) bedges[pos + j] = fill;
            } else {
                for (unsigned j = lane; j < mlen; j += 32u) {
                    const unsigned ref = msrc + (j < d ? j : (j % d));
                    bedges[pos + j] = (ref >= s.start) ? bedges[ref] : ref;
                }
            }
        }
        pos += mlen;
    }
    if (p != end)
        if (!lane) atomicExch(error, 1u);
}

template<bool DirectOutput, bool Affine = false>
__global__ void expand_v7_kernel(const Stripe *v7_recs, const BatchCounts *counts,
                                 const byte *data, unsigned *edges, byte *output, unsigned *error) {
    const unsigned y = blockIdx.y;
    if (bool(counts[y].independent_only) != DirectOutput) return;
    if (blockIdx.x >= counts[y].v7) return;
    const Stripe s = v7_recs[y * max_v7_recs + blockIdx.x];
    const byte *base = batch_data(data, counts, y);
    const byte *p = base + s.pos;
    const byte *end = base + s.end;
    unsigned *bedges = DirectOutput ? nullptr : edges + size_t(y) * batch_bytes;
    byte *bout = output + size_t(y) * batch_bytes;
    const unsigned lane = threadIdx.x;
    const unsigned sz = s.end - s.pos;
    const bool slots = (s.aux & fg::slot_flag) != 0u;

    __shared__ byte tmp[fg::max_tile];
    __shared__ unsigned table[4][fg::ans_scale], cursor;

    V7Tokens t{p, end, nullptr, nullptr, 0u, 0u};
    const byte *limit = end;
    if (s.aux & fg::entropy_flag) {
        if (s.raw > fg::max_tile || sz < (slots ? 64u : 258u) + 16u * 6u) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        const unsigned expected = rd16(p);
        const unsigned lits = slots ? rd16(p + 2) : expected;
        const unsigned controls = expected - lits;
        if (expected > s.raw || (!slots && expected <= sz) ||
            (slots && (expected == s.raw || lits >= expected || controls < 3u || controls % 3u == 2u))) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        if (slots) {
            t.bits = rd32(p + 4);
            if (t.bits > fg::max_tile * 7u || (t.bits + 7u) / 8u > sz - 8u ||
                ((t.bits & 7u) && (end[-1] >> (t.bits & 7u)))) {
                if (!lane) atomicExch(error, 1u);
                return;
            }
            end -= (t.bits + 7u) / 8u;
            t.side = end;
            t.control_floor = tmp + lits;
        }
        p += slots ? 8 : 2;
        if (!lane) cursor = parse_v7_tables(p, end, slots, lits, table);
        __syncwarp();
        if (!cursor || unsigned(end - p) < cursor + 32u) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        p += cursor;
        const unsigned cnt = lane < 16u ? rd16(p + 2u * lane) : 0u;
        unsigned offset = cnt;
        for (unsigned d = 1u; d < 16u; d <<= 1) {
            const unsigned a = __shfl_up_sync(0xffffffffu, offset, d);
            if (lane >= d) offset += a;
        }
        if (__any_sync(0xffffffffu, lane < 16u && cnt < 4u) ||
            __shfl_sync(0xffffffffu, offset, 15) != unsigned(end - p) - 32u) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        bool valid = true;
        if (lane < 16u) {
            const byte *last = p + 32 + offset, *q = last - cnt;
            unsigned state = rd32(q);
            valid = state >= fg::ans_lower && state < (fg::ans_lower << 8);
            q += 4;
            const unsigned i0 = lane * expected / 16u;
            const unsigned i1 = (lane + 1u) * expected / 16u;
            for (unsigned i = i0; i < i1; ++i) {
                const unsigned m = (i < lits) ? 0u : (1u + (expected - 1u - i) % 3u);
                const unsigned e = table[m][state & 1023u];
                tmp[i] = byte(e);
                state = ((e >> 8) & 2047u) * (state >> 10) + (e >> 19);
                while (state < fg::ans_lower && q < last) state = (state << 8) | *q++;
            }
            valid = valid && q == last && state == fg::ans_lower;
        }
        if (!__all_sync(0xffffffffu, valid)) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        __syncwarp();
        t.p = tmp;
        t.end = tmp + expected;
        limit = tmp + lits;
        if (expected == s.raw) {
            if constexpr (DirectOutput) {
                for (unsigned i = lane; i < s.raw; i += 32u) bout[s.start + i] = tmp[i];
            } else {
                for (unsigned i = lane; i < s.raw; i += 32u) bedges[s.start + i] = EdgeCodec<Affine>::literal(tmp[i]);
            }
            return;
        }
    }
    unsigned pos = s.start;
    const unsigned stop = pos + s.raw;
    fg::recent_distances recent;
    while (pos < stop) {
        if (t.p >= t.end) { if (!lane) atomicExch(error, 1u); return; }
        const unsigned n = t.field();
        if (!slots) limit = t.end;
        if (n > stop - pos || t.p > limit || n > unsigned(limit - t.p)) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        if constexpr (DirectOutput) {
            for (unsigned j = lane; j < n; j += 32u) bout[pos + j] = t.p[j];
        } else {
            for (unsigned j = lane; j < n; j += 32u) bedges[pos + j] = EdgeCodec<Affine>::literal(t.p[j]);
        }
        pos += n;
        t.p += n;
        if (pos == stop) break;
        if (t.end - t.p < 2) { if (!lane) atomicExch(error, 1u); return; }
        const unsigned length = t.field(), code = t.field();
        const unsigned d = (s.aux & fg::repeat_flag) ? recent.resolve(code) : code;
        if (!d || d > pos - s.restart || stop - pos < 4u || length > stop - pos - 4u) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        recent.use(d);
        const unsigned mlen = length + 4u;
        const unsigned msrc = pos - d;
        __syncwarp();
        if constexpr (DirectOutput) {
            if (mlen <= d) {
                for (unsigned j = lane; j < mlen; j += 32u) bout[pos + j] = bout[msrc + j];
            } else if (d == 1u) {
                const byte fill = bout[msrc];
                for (unsigned j = lane; j < mlen; j += 32u) bout[pos + j] = fill;
            } else {
                for (unsigned j = lane; j < mlen; j += 32u)
                    bout[pos + j] = bout[msrc + (j < d ? j : (j % d))];
            }
        } else {
            if (mlen <= d) {
                for (unsigned j = lane; j < mlen; j += 32u) {
                    const unsigned ref = msrc + j;
                    bedges[pos + j] = (ref >= s.start) ? bedges[ref] : ref;
                }
            } else {
                for (unsigned j = lane; j < mlen; j += 32u) {
                    const unsigned ref = msrc + (j < d ? j : (j % d));
                    bedges[pos + j] = (ref >= s.start) ? bedges[ref] : ref;
                }
            }
        }
        pos += mlen;
    }
    if (t.p != t.end || (slots && t.end != limit) || t.used != t.bits)
        if (!lane) atomicExch(error, 1u);
}

// ============================================================================
// 7. Bounded Atomic Copy-Graph Shortcutting:
//    - Pass 1: single dense pass (up to 12 hops), compacts surviving warps into active_list
//    - Passes 2..8: grid-stride sparse over ONLY surviving warps (zero host sync!)
// ============================================================================
constexpr unsigned dense_jump_threads = 256u;
constexpr unsigned dense_jump_stripes = 4u;
constexpr unsigned dense_jump_span = dense_jump_threads * dense_jump_stripes;

template<bool Affine>
__global__ void jump_dense_pass1_kernel(unsigned *edges_all, const BatchCounts *counts,
                                        byte *output_all,
                                        unsigned *active_out, unsigned *active_count_out,
                                        unsigned *error) {
    using Codec = EdgeCodec<Affine>;
    const unsigned y = blockIdx.y;
    if (counts[y].independent_only) return;
    const unsigned n = counts[y].raw_bytes;
    const unsigned t = blockIdx.x * dense_jump_span + threadIdx.x;
    const unsigned lane = t & 31u;
    if (t - lane >= n) return;

    const unsigned failed = !lane ? EdgeAtomic(*error).load(cuda::memory_order_relaxed) : 0u;
    if (__shfl_sync(0xffffffffu, failed, 0)) return;

    unsigned *src = edges_all + size_t(y) * batch_bytes;
    byte *out = output_all + size_t(y) * batch_bytes;
    // Adjacent lanes read contiguous edges. Interleaving four independent
    // chains per lane hides part of the latency of each dependent load.
    unsigned values[dense_jump_stripes], positions[dense_jump_stripes];
    unsigned deltas[dense_jump_stripes];
    unsigned dirty = 0u;
    bool invalid = false;
    #pragma unroll
    for (unsigned j = 0; j < dense_jump_stripes; ++j) {
        const unsigned i = t + j * dense_jump_threads;
        positions[j] = i;
        values[j] = i < n ? EdgeAtomic(src[i]).load(cuda::memory_order_relaxed) : Codec::literal(0u);
        deltas[j] = 0u;
        if (!Codec::terminal(values[j])) dirty |= 1u << j;
    }
    static_assert(dense_jump_stripes == 4u);
    for (unsigned depth = 0; depth < 12u; ++depth) {
        if (Codec::all4_terminal(values[0], values[1], values[2], values[3])) break;
        #pragma unroll
        for (unsigned j = 0; j < dense_jump_stripes; ++j) {
            const unsigned v = values[j];
            if (!Codec::terminal(v)) {
                const unsigned ref = Codec::reference(v);
                if (ref >= positions[j]) {
                    invalid = true;
                } else {
                    positions[j] = ref;
                    if constexpr (Affine) deltas[j] += v & Codec::delta_mask;
                    values[j] = EdgeAtomic(src[ref]).load(cuda::memory_order_relaxed);
                }
            }
        }
        // Publish intermediate shortcuts at hops 2 and 6 so concurrently running
        // downstream CTAs cascade exponentially through long SUB-rep0 chains.
        // Clear dirty bit once a terminal value is published so we never store twice.
        if ((depth == 1u || depth == 5u) && !invalid) {
            #pragma unroll
            for (unsigned j = 0; j < dense_jump_stripes; ++j) {
                if (dirty & (1u << j)) {
                    const unsigned i = t + j * dense_jump_threads;
                    if (i < n) {
                        const unsigned mid_v = Affine ? (values[j] + deltas[j]) : values[j];
                        EdgeAtomic(src[i]).store(mid_v, cuda::memory_order_relaxed);
                        if (Codec::terminal(mid_v)) dirty &= ~(1u << j);
                    }
                }
            }
        }
    }
    const bool warp_invalid = __any_sync(0xffffffffu, invalid);
    if (warp_invalid) {
        if (!lane) atomicExch(error, 1u);
        return;
    }
    unsigned pending = 0u;
    #pragma unroll
    for (unsigned j = 0; j < dense_jump_stripes; ++j) {
        const unsigned i = t + j * dense_jump_threads;
        if (i - lane >= n) break;
        const unsigned v = Affine ? (values[j] + deltas[j]) : values[j];
        const bool terminal = __all_sync(0xffffffffu, Codec::terminal(v));
        if (i < n) {
            if (dirty & (1u << j)) EdgeAtomic(src[i]).store(v, cuda::memory_order_relaxed);
            if (terminal) out[i] = byte(Codec::value(v));
        }
        if (!terminal) pending |= 1u << j;
    }
    // Reserve all surviving stripes of this warp with one counter update.
    if (!lane && pending) {
        unsigned idx = atomicAdd(active_count_out, __popc(pending));
        do {
            const unsigned j = unsigned(__ffs(pending) - 1);
            active_out[idx++] = (y << 20) | ((t + j * dense_jump_threads) >> 5);
            pending &= pending - 1u;
        } while (pending);
    }
}

template<bool Affine>
__global__ void jump_sparse_kernel(unsigned *edges_all, const BatchCounts *counts,
                                   byte *output_all,
                                   const unsigned *active_in, const unsigned *active_count_in,
                                   unsigned *active_out, unsigned *active_count_out,
                                   unsigned *error, unsigned pass) {
    using Codec = EdgeCodec<Affine>;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned total_warps = (gridDim.x * blockDim.x) >> 5;
    const unsigned n_active = *active_count_in;
    if (global_warp >= n_active) return;

    const unsigned failed = !lane ? EdgeAtomic(*error).load(cuda::memory_order_relaxed) : 0u;
    if (__shfl_sync(0xffffffffu, failed, 0)) return;

    for (unsigned idx = global_warp; idx < n_active; idx += total_warps) {
        const unsigned packed = active_in[idx];
        const unsigned y = packed >> 20;
        const unsigned w = packed & 0xfffffu;
        const unsigned n = counts[y].raw_bytes;
        const unsigned i = (w << 5) | lane;
        unsigned *src = edges_all + size_t(y) * batch_bytes;
        byte *out = output_all + size_t(y) * batch_bytes;

        unsigned v = (i < n) ? EdgeAtomic(src[i]).load(cuda::memory_order_relaxed) : Codec::literal(0u);
        const unsigned initial = v;
        unsigned delta = 0u;
        unsigned depth = 0u, pos = i;
        while (!Codec::terminal(v) && depth < 12u) {
            const unsigned ref = Codec::reference(v);
            if (ref >= pos) { atomicExch(error, 1u); break; }
            pos = ref;
            if constexpr (Affine) delta += v & Codec::delta_mask;
            v = EdgeAtomic(src[pos]).load(cuda::memory_order_relaxed);
            ++depth;
        }
        if constexpr (Affine) v += delta;
        const bool terminal = __all_sync(0xffffffffu, Codec::terminal(v));
        if (i < n) {
            if (initial != v && pass != jump_rounds)
                EdgeAtomic(src[i]).store(v, cuda::memory_order_relaxed);
            if (pass == jump_rounds) {
                if (!Codec::terminal(v)) atomicExch(error, 1u);
                out[i] = byte(Codec::value(v));
            } else if (terminal) {
                out[i] = byte(Codec::value(v));
            }
        }
        if (!terminal && pass != jump_rounds && !lane) {
            const unsigned out_idx = atomicAdd(active_count_out, 1u);
            active_out[out_idx] = packed;
        }
    }
}

// ============================================================================
// 7B. FULG v17 4 KiB-Parallel Exact XZ x86 BCJ Inverse Filter (64 threads/SB across all SMs)
// ============================================================================
__global__ void v17_bcj_inverse_kernel(const V16SBInfo *sb_infos, const BatchCounts *counts,
                                       const Stripe *raw_recs, const Stripe *v7_recs,
                                       const Stripe *direct_recs, const Stripe *struct_recs,
                                       byte *output_all, unsigned *error) {
    const unsigned y = blockIdx.y;
    const unsigned sb = blockIdx.x;
    const BatchCounts c = counts[y];
    if (!c.is_v17 || sb >= c.stripes) return;
    const unsigned chunk = threadIdx.x; // 64 threads = 64 x 4 KiB chunks per 256 KiB SB
    if (sb == 0u && chunk == 0u && !EdgeAtomic(*error).load(cuda::memory_order_relaxed)) {
        const V16SBInfo *sbs = sb_infos + y * max_v16_sbs;
        bool ok = true;
        unsigned bcj_count = 0u;
        for (unsigned i = 0u; i < c.stripes; ++i) {
            if (!sbs[i].valid) { ok = false; break; }
            if (!i || sbs[i].sb_restart != sbs[i - 1u].sb_restart) bcj_count = 0u;
            if (sbs[i].bcj_flag && ++bcj_count > v16::max_sbs_per_batch) {
                ok = false;
                break;
            }
            if (i > 0u && sbs[i].sb_restart == sbs[i - 1u].sb_restart &&
                sbs[i].bcj_flag != sbs[i - 1u].bcj_flag) {
                ok = false;
                break;
            }
        }
        if (ok && (c.raw_recs || c.v7 || c.direct || c.structured)) {
            for (unsigned i = 0u; i < c.stripes && ok; ++i) {
                if (!sbs[i].bcj_flag || (i && sbs[i].sb_restart == sbs[i - 1u].sb_restart)) continue;
                const unsigned rst = sbs[i].sb_restart;
                for (unsigned r = 0u; r < c.raw_recs; ++r)
                    if (raw_recs[y * max_raw_recs + r].restart == rst) { ok = false; break; }
                for (unsigned v = 0u; v < c.v7 && ok; ++v)
                    if (v7_recs[y * max_v7_recs + v].restart == rst) { ok = false; break; }
                for (unsigned d = 0u; d < c.direct && ok; ++d)
                    if (direct_recs[y * max_direct_recs + d].restart == rst) { ok = false; break; }
                for (unsigned s = 0u; s < c.structured && ok; ++s)
                    if (struct_recs[y * max_struct_recs + s].restart == rst) { ok = false; break; }
            }
        }
        if (!ok) atomicExch(error, 1u);
    }

    const auto &info = sb_infos[y * max_v16_sbs + sb];
    if (!info.valid || !info.bcj_flag) return;
    const unsigned off = chunk * v16::bcj_chunk_bytes;
    if (off >= info.sb_raw) return;
    const unsigned clen = min(v16::bcj_chunk_bytes, info.sb_raw - off);
    const unsigned base = (info.sb_start - info.sb_restart) + off;
    v16::bcj_x86_chunk(output_all + size_t(y) * batch_bytes + info.sb_start + off, clen, base, false);
}

// ============================================================================
// 8. Vectorized Adler-32 verification over every record in the batch
// ============================================================================
__global__ void verify_large_kernel(const VerifySpan *spans, const BatchCounts *counts,
                                    const byte *output, unsigned *error) {
    const unsigned y = blockIdx.y;
    const unsigned i = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5;
    if (i >= counts[y].verify_cnt) return;
    __shared__ unsigned s_abort;
    if (!tid) s_abort = EdgeAtomic(*error).load(cuda::memory_order_relaxed);
    __syncthreads();
    if (s_abort) return;

    const VerifySpan s = spans[y * max_verify_recs + i];
    const byte *p = output + size_t(y) * batch_bytes + s.start;
    const unsigned n = s.raw;

    unsigned a = 0u;
    unsigned long long weighted = 0ull;
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        const unsigned vec_n = n >> 4;
        const auto *vp = reinterpret_cast<const uint4 *>(p);
        for (unsigned vi = tid; vi < vec_n; vi += 256u) {
            const uint4 q = vp[vi];
            const unsigned base_w = n - (vi << 4);
            auto acc4 = [&](unsigned word, unsigned w0) {
                const unsigned b0 = word & 255u;
                const unsigned b1 = (word >> 8) & 255u;
                const unsigned b2 = (word >> 16) & 255u;
                const unsigned b3 = word >> 24;
                a += b0 + b1 + b2 + b3;
                weighted += static_cast<unsigned long long>(b0) * w0 +
                            static_cast<unsigned long long>(b1) * (w0 - 1u) +
                            static_cast<unsigned long long>(b2) * (w0 - 2u) +
                            static_cast<unsigned long long>(b3) * (w0 - 3u);
            };
            acc4(q.x, base_w);
            acc4(q.y, base_w - 4u);
            acc4(q.z, base_w - 8u);
            acc4(q.w, base_w - 12u);
        }
        const unsigned tail0 = vec_n << 4;
        if (tail0 + tid < n) {
            const unsigned j = tail0 + tid;
            const unsigned v = p[j];
            a += v;
            weighted += static_cast<unsigned long long>(v) * (n - j);
        }
    } else {
        for (unsigned j = tid; j < n; j += 256u) {
            const unsigned v = p[j];
            a += v;
            weighted += static_cast<unsigned long long>(v) * (n - j);
        }
    }
    unsigned b = static_cast<unsigned>(weighted % 65521ull);
    #pragma unroll
    for (unsigned d = 16u; d; d >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, d);
        b += __shfl_down_sync(0xffffffffu, b, d);
    }
    __shared__ unsigned sa[8], sb[8];
    if (!lane) { sa[warp] = a; sb[warp] = b; }
    __syncthreads();
    if (!tid) {
        unsigned ta = 1u, tb = n;
        for (unsigned w = 0u; w < 8u; ++w) { ta += sa[w]; tb += sb[w]; }
        if (((ta % 65521u) | ((tb % 65521u) << 16)) != s.checksum)
            atomicCAS(error, 0u, 3u);
    }
}

__global__ void verify_kernel(const VerifySpan *spans, const BatchCounts *counts,
                              const byte *output, unsigned *error) {
    const unsigned y = blockIdx.y;
    const unsigned i = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (__shfl_sync(0xffffffffu, EdgeAtomic(*error).load(cuda::memory_order_relaxed), 0)) return;
    if (i >= counts[y].verify_cnt) return;
    const VerifySpan s = spans[y * max_verify_recs + i];
    const byte *p = output + size_t(y) * batch_bytes + s.start;
    const unsigned n = s.raw;
    const unsigned lane = threadIdx.x & 31u;
    unsigned a = 0u;
    unsigned long long weighted = 0ull;
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        const unsigned w_n = n >> 2;
        const auto *wp = reinterpret_cast<const unsigned *>(p);
        for (unsigned wi = lane; wi < w_n; wi += 32u) {
            const unsigned word = wp[wi];
            const unsigned w0 = n - (wi << 2);
            const unsigned b0 = word & 255u;
            const unsigned b1 = (word >> 8) & 255u;
            const unsigned b2 = (word >> 16) & 255u;
            const unsigned b3 = word >> 24;
            a += b0 + b1 + b2 + b3;
            weighted += static_cast<unsigned long long>(b0) * w0 +
                        static_cast<unsigned long long>(b1) * (w0 - 1u) +
                        static_cast<unsigned long long>(b2) * (w0 - 2u) +
                        static_cast<unsigned long long>(b3) * (w0 - 3u);
        }
        const unsigned tail0 = w_n << 2;
        for (unsigned j = tail0 + lane; j < n; j += 32u) {
            const unsigned v = p[j];
            a += v;
            weighted += static_cast<unsigned long long>(v) * (n - j);
        }
    } else {
        for (unsigned j = lane; j < n; j += 32u) {
            const unsigned v = p[j];
            a += v;
            weighted += static_cast<unsigned long long>(v) * (n - j);
        }
    }
    unsigned b = static_cast<unsigned>(weighted % 65521ull);
    #pragma unroll
    for (unsigned d = 16u; d; d >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, d);
        b += __shfl_down_sync(0xffffffffu, b, d);
    }
    if (!lane && (((a + 1u) % 65521u) | (((b + s.raw) % 65521u) << 16)) != s.checksum)
        atomicCAS(error, 0u, 3u);
}

// ============================================================================
// 9. Untrusted-Input Structural Framing & Group Validator (ZERO CPU decode!)
// ============================================================================
enum class IndexResult { Ok, Fallback, BadData, NoSpace, Unsupported };

// Probe whether a v19 superblock record sets sb_flag_sub_rep0 so non-SUB waves
// can stay on the faster 1-bit-tag EdgeCodec<false> shortcutting path.
// Conservatively returns true on any malformed/truncated header so the full
// decoder validates and reports FG_BAD_DATA with exact error precedence.
__host__ __device__ inline bool v19_record_uses_sub(const byte *rec, unsigned packed,
                                                    bool shared_install) {
    if (!shared_install) {
        if (packed < v16::sb_header_bytes) return true;
        return (rec[15] & v16::sb_flag_sub_rep0) != 0u;
    }
    if (packed < v16::v18_group_header_bytes + v16::sb_header_bytes) return true;
    const unsigned present = unsigned(rec[1]) | (unsigned(rec[2]) << 8);
    const unsigned bitmap = unsigned(rec[3]) | (unsigned(rec[4]) << 8);
    unsigned off = v16::v18_group_header_bytes;
    for (unsigned m = 0u; m < v16::v18_num_models; ++m) {
        const unsigned bit = 1u << m;
        if (!(present & bit)) continue;
        const unsigned alpha = v16::v18_model_alphabet(m);
        unsigned count = 0u;
        if (bitmap & bit) {
            const unsigned bmp_bytes = (alpha + 7u) >> 3;
            if (off + bmp_bytes > packed) return true;
            if ((alpha & 7u) && (rec[off + bmp_bytes - 1u] >> (alpha & 7u))) return true;
            for (unsigned b = 0u; b < bmp_bytes; ++b) {
                unsigned v = rec[off + b];
#ifdef __CUDA_ARCH__
                count += unsigned(__popc(v));
#else
                while (v) { v &= v - 1u; ++count; }
#endif
            }
            off += bmp_bytes;
            for (unsigned i = 0u; i < count; ++i) {
                if (off >= packed) return true;
                const unsigned f = rec[off++];
                if (f >= 128u) {
                    if (off >= packed) return true;
                    ++off;
                }
            }
        } else {
            if (off >= packed) return true;
            count = unsigned(rec[off++]) + 1u;
            for (unsigned i = 0u; i < count; ++i) {
                if (off + 2u > packed) return true;
                ++off; // symbol
                const unsigned f = rec[off++];
                if (f >= 128u) {
                    if (off >= packed) return true;
                    ++off;
                }
            }
        }
    }
    if (off + v16::sb_header_bytes > packed) return true;
    return (rec[off + 15u] & v16::sb_flag_sub_rep0) != 0u;
}

struct IndexedBatch {
    size_t out_offset = 0;
    unsigned raw_bytes = 0;
    unsigned data_bytes = 0;
    const byte *data_base = nullptr;
    bool independent_only = true;
    bool legacy_v12 = false;
    bool is_v16 = false;
    bool is_v17 = false;
    bool is_v18 = false;
    bool is_v19 = false;
    bool has_sub = false;
    bool has_v7_entropy = false;
    std::vector<Stripe> stripes, v7_recs, raw_recs, direct_recs, struct_recs;
    std::vector<Group> groups;
    std::vector<VerifySpan> verify;
};

struct IndexedArchive {
    unsigned version = 0;
    size_t total_raw = 0;
    std::vector<IndexedBatch> batches;
};

inline IndexResult index_archive(const byte *src, size_t size, size_t capacity,
                                 IndexedArchive &out, bool allow_v12_serial = false) {
    out.batches.clear();
    out.total_raw = 0;
    out.version = 0;

    // Handle optional FGIC checked-stream envelope.
    if (fg_checksum::has_magic(src, size)) {
        if (size < sizeof(fg_checksum::header) + fg_checksum::footer_size)
            return IndexResult::BadData;
        if (std::memcmp(src, fg_checksum::header, sizeof(fg_checksum::header)) != 0)
            return IndexResult::Unsupported;
        const size_t body_len = size - fg_checksum::footer_size;
        const auto expected = fg_checksum::canonical(XXH3_128bits(src, body_len));
        if (std::memcmp(src + body_len, expected.digest, fg_checksum::footer_size) != 0)
            return IndexResult::BadData;
        src += sizeof(fg_checksum::header);
        size = body_len - sizeof(fg_checksum::header);
    }

    if (size < sizeof(fg::magic) + fg::record) return IndexResult::Fallback;
    if (std::memcmp(src, fg::magic, 4) != 0) return IndexResult::Fallback;
    const unsigned version = rd32(src + 4);
    if (version != 7u && version != fg::striped_rans_version && version != fg::run_version &&
        !v16::is_v16_like(version))
        return IndexResult::Fallback;
    out.version = version;

    const bool is_v16 = v16::is_v16_like(version);
    const bool is_v17 = v16::is_v17(version);
    const bool is_v18 = v16::is_v18(version);
    const bool is_v19 = v16::is_v19(version);
    const bool striped_ver = (version == fg::striped_rans_version || version == fg::run_version || is_v16);
    constexpr unsigned flags_v7 = fg::entropy_flag | fg::linked_flag | fg::repeat_flag |
                                  fg::split_flag | fg::slot_flag | fg::short_repeat_flag |
                                  fg::adaptive_flag | fg::rep0_literal_flag;
    constexpr unsigned flags_v7_nonlink = flags_v7 & ~fg::linked_flag;

    size_t pos = sizeof(fg::magic);
    size_t total_raw = 0;
    unsigned history = 0;
    unsigned group_remaining = 0;
    unsigned restart = 0;
    bool found_end = false;

    while (pos <= size - fg::record) {
        const unsigned raw = rd32(src + pos);
        const unsigned field = rd32(src + pos + 4);
        const unsigned checksum = rd32(src + pos + 8);
        pos += fg::record;

        const bool entropy = (field & fg::entropy_flag) != 0u;
        const bool linked = (field & fg::linked_flag) != 0u;
        const bool split = (field & fg::split_flag) != 0u;
        const bool slots = (field & fg::slot_flag) != 0u;
        const bool repeats = (field & fg::repeat_flag) != 0u;
        const bool direct_rans = striped_ver && ((field & fg::direct_rans_flag) != 0u);
        const bool struct_ent = striped_ver && ((field & fg::structured_entropy_flag) != 0u);
        const bool shared_rans = striped_ver && ((field & fg::shared_rans_flag) != 0u);
        const bool shared_install = striped_ver && ((field & fg::shared_rans_install_flag) != 0u);

        unsigned packed = field;
        if (entropy) packed &= ~fg::entropy_flag;
        if (linked) packed &= ~fg::linked_flag;
        if (split) packed &= ~fg::split_flag;
        if (slots) packed &= ~fg::slot_flag;
        if (repeats) packed &= ~fg::repeat_flag;
        if (direct_rans) packed &= ~fg::direct_rans_flag;
        if (struct_ent) packed &= ~fg::structured_entropy_flag;
        if (shared_rans) packed &= ~fg::shared_rans_flag;
        if (shared_install) packed &= ~fg::shared_rans_install_flag;

        // Reject any unrecognized high flag bits.
        if (packed & 0xfff00000u) return IndexResult::BadData;

        // Terminator record check.
        if (raw == 0u) {
            if (field != 0u || checksum != 0u || group_remaining != 0u || pos != size)
                return IndexResult::BadData;
            found_end = true;
            break;
        }

        // Exact mirror of codec.cpp Record::valid(history) & SharedRansGroup::valid().
        bool ok = false;
        if (shared_rans || shared_install) {
            if (is_v16) {
                ok = shared_rans && raw != 0u && raw <= v16::sb_bytes && packed >= v16::sb_header_bytes &&
                     (shared_install
                         ? packed <= raw + (is_v18 ? v16::v18_max_table_bytes : v16::max_table_bytes)
                         : (is_v17 ? packed <= raw + v16::sb_header_bytes + v16::sb_tiles * v16::tile_dir_bytes
                                   : packed < raw)) &&
                     !entropy && !split && !slots && !repeats && !direct_rans && !struct_ent &&
                     (!linked || (history != 0u && raw <= fg::group_size - history));
            } else {
                ok = shared_rans && raw <= fg::max_tile && raw > 4u && packed >= 4u &&
                     (shared_install ? packed <= raw + fg::shared_rans_max_tables : packed < raw) &&
                     !entropy && !split && !slots && !repeats && !direct_rans && !struct_ent &&
                     (!linked || (history != 0u && raw <= fg::group_size - history));
            }
        } else if (direct_rans || struct_ent) {
            ok = (direct_rans != struct_ent) && raw <= fg::largest_record && packed != 0u &&
                 packed < raw && !entropy && !linked && !split && !slots && !repeats;
        } else if (striped_ver && raw > fg::max_tile) {
            ok = raw <= fg::largest_record && packed == raw &&
                 (is_v16 ? (!(field & flags_v7_nonlink) &&
                            (!linked || (history != 0u && raw <= fg::group_size - history)))
                         : !(field & flags_v7));
        } else {
            ok = raw <= fg::max_tile && packed != 0u && packed <= raw &&
                 (!entropy || packed < raw) && (!split || entropy) && (!slots || split) &&
                 (!linked || (history != 0u && raw <= fg::group_size - history));
        }
        if (!ok || packed > size - pos) return IndexResult::BadData;

        // Group span validation (exact mirror of SharedRansGroup::valid & finish_record).
        if (group_remaining != 0u) {
            if (!linked || shared_install) return IndexResult::BadData;
            --group_remaining;
        } else if (shared_rans) {
            if (!shared_install || packed < 3u) return IndexResult::BadData;
            const unsigned span = src[pos];
            if (!span || span > fg::shared_rans_group_records) return IndexResult::BadData;
            group_remaining = span - 1u;
        }

        // Capacity check.
        if (raw > capacity - total_raw) return IndexResult::NoSpace;

        // Reject v12 serial shared_rans on GPU if caller prefers CPU fallback.
        if (shared_rans && version == fg::striped_rans_version && !allow_v12_serial)
            return IndexResult::Fallback;

        // Start a new batch if empty or if unlinked record won't fit in current batch.
        const bool need_new_batch =
            out.batches.empty() ||
            (!linked && (out.batches.back().raw_bytes + raw > batch_bytes ||
                         size_t(src + pos + packed - out.batches.back().data_base) > data_stride ||
                         out.batches.back().verify.size() >= max_verify_recs));
        if (need_new_batch) {
            if (linked) return IndexResult::Fallback; // Linked record exceeded workspace bounds
            IndexedBatch b;
            b.out_offset = total_raw;
            b.data_base = src + pos;
            b.legacy_v12 = (version == fg::striped_rans_version);
            b.is_v16 = is_v16;
            b.is_v17 = is_v17;
            b.is_v18 = is_v18;
            b.is_v19 = is_v19;
            out.batches.push_back(std::move(b));
            restart = 0u;
        }

        auto &b = out.batches.back();
        const unsigned local = b.raw_bytes;
        if (!linked) {
            history = 0u;
            restart = local;
        }
        if (raw > batch_bytes - local) return IndexResult::Fallback;
        const size_t rel_off = size_t(src + pos - b.data_base);
        if (rel_off + packed > data_stride) return IndexResult::Fallback;
        b.data_bytes = unsigned(rel_off + packed);

        if (b.verify.size() >= max_verify_recs) return IndexResult::Fallback;
        b.verify.push_back({local, raw, checksum});

        if (shared_rans) {
            b.independent_only = false;
            if (shared_install) {
                if (b.groups.size() >= max_groups) return IndexResult::Fallback;
                b.groups.push_back({unsigned(rel_off), unsigned(rel_off + packed), 0u, 0u});
            }
            const unsigned stripe_cap = is_v16 ? max_v16_sbs : max_stripes;
            if (b.groups.empty() || b.stripes.size() >= stripe_cap) return IndexResult::Fallback;
            if (is_v19 && !b.has_sub && v19_record_uses_sub(src + pos, packed, shared_install))
                b.has_sub = true;
            b.stripes.push_back({local, raw, unsigned(b.groups.size() - 1u),
                                 unsigned(rel_off), unsigned(rel_off + packed), restart, checksum});
        } else if (direct_rans) {
            // Only interleaved warp-parallel direct rANS and v17 WPPE are decoded on GPU.
            if (!packed || (!(src[pos] & fg::direct_rans_interleaved_flag) &&
                            !(is_v17 && (src[pos] & v16::wppe_flag))))
                return IndexResult::Fallback;
            if (b.direct_recs.size() >= max_direct_recs) return IndexResult::Fallback;
            b.direct_recs.push_back({local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum});
        } else if (struct_ent) {
            if (b.struct_recs.size() >= max_struct_recs) return IndexResult::Fallback;
            b.struct_recs.push_back({local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum});
        } else if (packed == raw && !entropy) {
            if (b.raw_recs.size() >= max_raw_recs) return IndexResult::Fallback;
            b.raw_recs.push_back({local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum});
        } else {
            // v7 plain LZ, repeat LZ, entropy, or split+slots (reject non-slot split v4/v6).
            if (split && !slots) return IndexResult::Fallback;
            if (linked) b.independent_only = false;
            if (b.v7_recs.size() >= max_v7_recs) return IndexResult::Fallback;
            if (entropy) b.has_v7_entropy = true;
            b.v7_recs.push_back({local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum});
        }

        b.raw_bytes += raw;
        history += raw;
        total_raw += raw;
        pos += packed;
    }

    if (!found_end) return IndexResult::BadData;
    out.total_raw = total_raw;
    return IndexResult::Ok;
}

// Index a single unlinked stream range (no 8-byte file magic, no terminal zero record).
inline IndexResult index_stream_range(unsigned version, const byte *src, size_t size,
                                      size_t expected_raw, IndexedBatch &b) {
    if (version != 7u && version != fg::run_version && !v16::is_v16_like(version))
        return IndexResult::Fallback;
    if (expected_raw == 0 || expected_raw > batch_bytes || size > data_stride)
        return IndexResult::Fallback;
    const bool is_v16 = v16::is_v16_like(version);
    const bool is_v17 = v16::is_v17(version);
    const bool is_v18 = v16::is_v18(version);
    const bool is_v19 = v16::is_v19(version);
    const bool striped_ver = (version == fg::run_version || is_v16);
    constexpr unsigned flags_v7 = fg::entropy_flag | fg::linked_flag | fg::repeat_flag |
                                  fg::split_flag | fg::slot_flag | fg::short_repeat_flag |
                                  fg::adaptive_flag | fg::rep0_literal_flag;
    constexpr unsigned flags_v7_nonlink = flags_v7 & ~fg::linked_flag;

    b = IndexedBatch{};
    b.data_base = src;
    b.is_v16 = is_v16;
    b.is_v17 = is_v17;
    b.is_v18 = is_v18;
    b.is_v19 = is_v19;
    size_t pos = 0;
    unsigned history = 0, group_remaining = 0, restart = 0;
    while (pos < size) {
        if (size - pos < fg::record) return IndexResult::BadData;
        const unsigned raw = rd32(src + pos);
        const unsigned field = rd32(src + pos + 4);
        const unsigned checksum = rd32(src + pos + 8);
        pos += fg::record;
        if (raw == 0u) return IndexResult::BadData;

        const bool entropy = (field & fg::entropy_flag) != 0u;
        const bool linked = (field & fg::linked_flag) != 0u;
        const bool split = (field & fg::split_flag) != 0u;
        const bool slots = (field & fg::slot_flag) != 0u;
        const bool repeats = (field & fg::repeat_flag) != 0u;
        const bool direct_rans = striped_ver && ((field & fg::direct_rans_flag) != 0u);
        const bool struct_ent = striped_ver && ((field & fg::structured_entropy_flag) != 0u);
        const bool shared_rans = striped_ver && ((field & fg::shared_rans_flag) != 0u);
        const bool shared_install = striped_ver && ((field & fg::shared_rans_install_flag) != 0u);
        unsigned packed = field;
        if (entropy) packed &= ~fg::entropy_flag;
        if (linked) packed &= ~fg::linked_flag;
        if (split) packed &= ~fg::split_flag;
        if (slots) packed &= ~fg::slot_flag;
        if (repeats) packed &= ~fg::repeat_flag;
        if (direct_rans) packed &= ~fg::direct_rans_flag;
        if (struct_ent) packed &= ~fg::structured_entropy_flag;
        if (shared_rans) packed &= ~fg::shared_rans_flag;
        if (shared_install) packed &= ~fg::shared_rans_install_flag;
        if (packed & 0xfff00000u) return IndexResult::BadData;

        bool ok = false;
        if (shared_rans || shared_install) {
            if (is_v16) {
                ok = shared_rans && raw <= v16::sb_bytes && packed >= v16::sb_header_bytes &&
                     (shared_install
                         ? packed <= raw + (is_v18 ? v16::v18_max_table_bytes : v16::max_table_bytes)
                         : (is_v17 ? packed <= raw + v16::sb_header_bytes + v16::sb_tiles * v16::tile_dir_bytes
                                   : packed < raw)) &&
                     !entropy && !split && !slots && !repeats && !direct_rans && !struct_ent &&
                     (!linked || (history != 0u && raw <= fg::group_size - history));
            } else {
                ok = shared_rans && raw <= fg::max_tile && raw > 4u && packed >= 4u &&
                     (shared_install ? packed <= raw + fg::shared_rans_max_tables : packed < raw) &&
                     !entropy && !split && !slots && !repeats && !direct_rans && !struct_ent &&
                     (!linked || (history != 0u && raw <= fg::group_size - history));
            }
        } else if (direct_rans || struct_ent) {
            ok = (direct_rans != struct_ent) && raw <= fg::largest_record && packed != 0u &&
                 packed < raw && !entropy && !linked && !split && !slots && !repeats;
        } else if (striped_ver && raw > fg::max_tile) {
            ok = raw <= fg::largest_record && packed == raw &&
                 (is_v16 ? (!(field & flags_v7_nonlink) &&
                            (!linked || (history != 0u && raw <= fg::group_size - history)))
                         : !(field & flags_v7));
        } else {
            ok = raw <= fg::max_tile && packed != 0u && packed <= raw &&
                 (!entropy || packed < raw) && (!split || entropy) && (!slots || split) &&
                 (!linked || (history != 0u && raw <= fg::group_size - history));
        }
        if (!ok || packed > size - pos) return IndexResult::BadData;

        if (group_remaining != 0u) {
            if (!linked || shared_install) return IndexResult::BadData;
            --group_remaining;
        } else if (shared_rans) {
            if (!shared_install || packed < 3u) return IndexResult::BadData;
            const unsigned span = src[pos];
            if (!span || span > fg::shared_rans_group_records) return IndexResult::BadData;
            group_remaining = span - 1u;
        }

        const unsigned local = b.raw_bytes;
        if (!linked) { history = 0u; restart = local; }
        if (raw > expected_raw - local) return IndexResult::BadData;
        if (b.verify.size() >= max_verify_recs) return IndexResult::Fallback;
        b.verify.push_back({local, raw, checksum});
        const unsigned rel = unsigned(pos);
        if (shared_rans) {
            b.independent_only = false;
            if (shared_install) {
                if (b.groups.size() >= max_groups) return IndexResult::Fallback;
                b.groups.push_back({rel, rel + packed, 0u, 0u});
            }
            const unsigned cap = is_v16 ? max_v16_sbs : max_stripes;
            if (b.groups.empty() || b.stripes.size() >= cap) return IndexResult::Fallback;
            if (is_v19 && !b.has_sub && v19_record_uses_sub(src + pos, packed, shared_install))
                b.has_sub = true;
            b.stripes.push_back({local, raw, unsigned(b.groups.size() - 1u), rel, rel + packed, restart, checksum});
        } else if (direct_rans) {
            if (!packed || (!(src[pos] & fg::direct_rans_interleaved_flag) &&
                            !(is_v17 && (src[pos] & v16::wppe_flag)))) return IndexResult::Fallback;
            if (b.direct_recs.size() >= max_direct_recs) return IndexResult::Fallback;
            b.direct_recs.push_back({local, raw, field, rel, rel + packed, restart, checksum});
        } else if (struct_ent) {
            if (b.struct_recs.size() >= max_struct_recs) return IndexResult::Fallback;
            b.struct_recs.push_back({local, raw, field, rel, rel + packed, restart, checksum});
        } else if (packed == raw && !entropy) {
            if (b.raw_recs.size() >= max_raw_recs) return IndexResult::Fallback;
            b.raw_recs.push_back({local, raw, field, rel, rel + packed, restart, checksum});
        } else {
            if (split && !slots) return IndexResult::Fallback;
            if (linked) b.independent_only = false;
            if (b.v7_recs.size() >= max_v7_recs) return IndexResult::Fallback;
            if (entropy) b.has_v7_entropy = true;
            b.v7_recs.push_back({local, raw, field, rel, rel + packed, restart, checksum});
        }
        b.raw_bytes += raw;
        history += raw;
        pos += packed;
    }
    if (group_remaining != 0u || b.raw_bytes != expected_raw) return IndexResult::BadData;
    b.data_bytes = unsigned(size);
    return IndexResult::Ok;
}

// ============================================================================
// 9B. Zero-Host-Payload Device Archive Scanner & Conditional D2D Publisher
// ============================================================================
struct DeviceScanPlan {
    unsigned height, finished, scan_status, version;
    unsigned max_ns, max_ng, max_nv7, max_nraw, max_ndir, max_nstr, max_nver, max_raw_bytes;
    unsigned any_indep, any_dep, any_v16, any_v18, any_v7_entropy, any_sub;
    size_t next_src_pos, next_raw_pos;
    size_t out_off[16];
    unsigned raw_bytes[16];
};

// Records are byte packed and even the supplied device pointer may be unaligned.
// Use two adjacent aligned loads only when both lie inside the source allocation.
__device__ __forceinline__ uint3 record_header(const byte *src, size_t pos, size_t size) {
    const byte *p = src + pos;
    const unsigned offset = reinterpret_cast<uintptr_t>(p) & 7u;
    if (offset <= 4u && pos >= offset && size - pos >= 16u - offset) {
        const auto *q = reinterpret_cast<const uint2 *>(p - offset);
        const uint2 a = __ldg(q), b = __ldg(q + 1);
        const unsigned shift = offset * 8u;
        return make_uint3(__funnelshift_rc(a.x, a.y, shift), __funnelshift_rc(a.y, b.x, shift),
                          __funnelshift_rc(b.x, b.y, shift));
    }
    // At offsets 5..7 the header spans three 64-bit words.
    const unsigned skip = reinterpret_cast<uintptr_t>(p) & 15u;
    if (pos >= skip && size - pos >= 32u - skip) {
        const auto *q = reinterpret_cast<const uint4 *>(p - skip);
        const uint4 a = __ldg(q), b = __ldg(q + 1);
        const uint4 w = skip < 8u ? make_uint4(a.y, a.z, a.w, b.x) : make_uint4(a.w, b.x, b.y, b.z);
        const unsigned shift = (skip & 3u) * 8u;
        return make_uint3(__funnelshift_r(w.x, w.y, shift), __funnelshift_r(w.y, w.z, shift),
                          __funnelshift_r(w.z, w.w, shift));
    }
    return make_uint3(rd32(p), rd32(p + 4u), rd32(p + 8u));
}

template<class T>
__device__ __forceinline__ void flush_records(T *dst, const T *buffer, unsigned count) {
    static_assert(sizeof(T) % sizeof(unsigned) == 0);
    for (unsigned i = threadIdx.x * 4u; i < count * sizeof(T); i += 32u * 4u)
        memcpy(reinterpret_cast<byte *>(dst) + i, reinterpret_cast<const byte *>(buffer) + i, 4u);
}

constexpr unsigned v7_par_segs = 64u;
constexpr unsigned v7_par_seg_cap = 256u;
struct V7ParRec {
    uint32_t rel_src;
    uint32_t field;
    uint32_t checksum;
};
struct V7ParSeg {
    size_t anchor;
    size_t exit_pos;
    uint32_t count;
    uint32_t valid;
};

__device__ __forceinline__ bool is_v7_fast_header(const byte *src, size_t size, size_t pos,
                                                  unsigned &field_out, unsigned &plain_out,
                                                  unsigned &csum_out) {
    if (pos + fg::record > size) return false;
    const uint3 hdr = record_header(src, pos, size);
    if (hdr.x != fg::max_tile) return false;
    const unsigned plain = hdr.y & ~fg::repeat_flag;
    if (!plain || plain > fg::max_tile || plain > size - (pos + fg::record)) return false;
    field_out = hdr.y;
    plain_out = plain;
    csum_out = hdr.z;
    return true;
}

__device__ __forceinline__ bool verify_v7_chain4(const byte *src, size_t size, size_t p) {
    unsigned field = 0u, plain = 0u, csum = 0u;
    for (unsigned hop = 0u; hop < 4u; ++hop) {
        if (!is_v7_fast_header(src, size, p, field, plain, csum)) return false;
        p += fg::record + plain;
    }
    return true;
}

__global__ void v7_parallel_scan_segments_kernel(
    const byte *src, size_t size, size_t start_src_pos, size_t window_end,
    unsigned num_segs, V7ParSeg *d_segs, V7ParRec *d_recs) {
    const unsigned k = blockIdx.x;
    const unsigned tid = threadIdx.x;
    if (k >= num_segs) return;

    size_t eff_start = start_src_pos;
    if (eff_start == 0u) {
        if (size < sizeof(fg::magic) + fg::record ||
            src[0] != 'F' || src[1] != 'U' || src[2] != 'L' || src[3] != 'G' ||
            rd32(src + 4u) != 7u) {
            if (tid == 0u) d_segs[k] = {0u, 0u, 0u, 0u};
            return;
        }
        eff_start = sizeof(fg::magic);
    }
    if (eff_start >= window_end) {
        if (tid == 0u) d_segs[k] = {0u, 0u, 0u, 0u};
        return;
    }
    const size_t span = window_end - eff_start;
    const size_t seg_bytes = (span + num_segs - 1u) / num_segs;
    const size_t seg_lo = eff_start + size_t(k) * seg_bytes;
    const size_t seg_hi = min(window_end, seg_lo + seg_bytes);
    if (seg_lo >= window_end) {
        if (tid == 0u) d_segs[k] = {0u, 0u, 0u, 0u};
        return;
    }

    __shared__ size_t s_best[64];
    size_t anchor = ~size_t(0);
    if (k == 0u) {
        anchor = eff_start;
    } else {
        constexpr size_t max_stride = fg::record + fg::max_tile;
        // Fast O(1) probe for verbatim-strided streams before scanning.
        const size_t voff = eff_start + ((seg_lo - eff_start + max_stride - 1u) / max_stride) * max_stride;
        __shared__ unsigned s_fast_hit;
        if (tid == 0u) {
            s_fast_hit = (voff < seg_hi && verify_v7_chain4(src, size, voff)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_fast_hit) {
            anchor = voff;
        } else {
            const size_t search_end = min(seg_hi, seg_lo + max_stride);
            size_t my_best = ~size_t(0);
            for (size_t p = seg_lo + tid; p < search_end; p += 64u) {
                if (p + fg::record <= size &&
                    src[p + 1u] == 0x40u && src[p] == 0x00u &&
                    src[p + 2u] == 0x00u && src[p + 3u] == 0x00u) {
                    if (verify_v7_chain4(src, size, p)) {
                        my_best = p;
                        break;
                    }
                }
            }
            s_best[tid] = my_best;
            __syncthreads();
            for (unsigned step = 32u; step > 0u; step >>= 1) {
                if (tid < step) {
                    if (s_best[tid + step] < s_best[tid]) s_best[tid] = s_best[tid + step];
                }
                __syncthreads();
            }
            anchor = s_best[0];
        }
    }

    if (tid != 0u) return;
    if (anchor == ~size_t(0)) {
        d_segs[k] = {0u, 0u, 0u, 0u};
        return;
    }
    V7ParRec *out = d_recs + size_t(k) * v7_par_seg_cap;
    size_t p = anchor;
    unsigned count = 0u;
    unsigned field = 0u, plain = 0u, csum = 0u;
    while (p < seg_hi && count < v7_par_seg_cap) {
        if (!is_v7_fast_header(src, size, p, field, plain, csum)) break;
        out[count++] = {uint32_t(p - eff_start), field, csum};
        p += fg::record + plain;
    }
    d_segs[k] = {anchor, p, count, count > 0u ? 1u : 0u};
}

__device__ __forceinline__ void scan_device_batches_impl(
    const byte *src, size_t size, size_t capacity,
    size_t start_src_pos, size_t start_raw_pos, unsigned version_in, unsigned max_width,
    Stripe *d_stripes, Group *d_groups, Stripe *d_v7, Stripe *d_raw,
    Stripe *d_direct, Stripe *d_struct, VerifySpan *d_verify, BatchCounts *d_counts,
    DeviceScanPlan *plan) {
    const unsigned lane = threadIdx.x;
    // Lane zero owns the plan, including all early error and empty scans.
    static_assert(FG_OK == 0);
    if (!lane) memset(plan, 0, sizeof(*plan));
    size_t pos = start_src_pos;
    size_t total_raw = start_raw_pos;
    unsigned version = version_in;

    if (pos == 0u) {
        if (size < sizeof(fg::magic) + fg::record) {
            if (!lane) plan->scan_status = FG_BAD_DATA;
            return;
        }
        if (src[0] != 'F' || src[1] != 'U' || src[2] != 'L' || src[3] != 'G') {
            if (!lane) plan->scan_status = (src[0] == 'F' && src[1] == 'G' && src[2] == 'I' && src[3] == 'C')
                                    ? FG_UNSUPPORTED : FG_BAD_DATA;
            return;
        }
        version = rd32(src + 4u);
        if (version != 7u && version != fg::run_version && !v16::is_v16_like(version)) {
            if (!lane) plan->scan_status = FG_UNSUPPORTED;
            return;
        }
        pos = sizeof(fg::magic);
    }
    if (!lane) plan->version = version;
    // Start expansion after one v7 batch. Subsequent full waves scan on
    // alternating nonblocking slot streams while the preceding wave decodes.
    if (!start_src_pos && version == 7u) max_width = 1u;

    const bool is_v16 = v16::is_v16_like(version);
    const bool is_v17 = v16::is_v17(version);
    const bool is_v18 = v16::is_v18(version);
    const bool is_v19 = v16::is_v19(version);
    const bool striped_ver = (version == fg::run_version || is_v16);
    constexpr unsigned flags_v7 = fg::entropy_flag | fg::linked_flag | fg::repeat_flag |
                                  fg::split_flag | fg::slot_flag | fg::short_repeat_flag |
                                  fg::adaptive_flag | fg::rep0_literal_flag;
    constexpr unsigned flags_v7_nonlink = flags_v7 & ~fg::linked_flag;

    unsigned y = 0u;
    bool open_batch = false;
    size_t batch_base = 0u;
    unsigned history = 0u, group_remaining = 0u, restart = 0u;
    unsigned sc = 0u, gc = 0u, v7c = 0u, rc = 0u, dc = 0u, stc = 0u, vc = 0u;
    unsigned b_raw = 0u;
    bool b_indep = true;

    auto close_batch = [&]() {
        if (!open_batch) return;
        d_counts[y] = {sc, gc, v7c, rc, dc, stc, vc, b_raw, b_indep ? 1u : 0u, 0u,
                       is_v16 ? 1u : 0u, is_v17 ? 1u : 0u, is_v18 ? 1u : 0u,
                       is_v19 ? 1u : 0u, batch_base};
        plan->raw_bytes[y] = b_raw;
        if (b_indep) plan->any_indep = 1u; else plan->any_dep = 1u;
        if (is_v16 && sc) plan->any_v16 = 1u;
        if (is_v18 && sc) plan->any_v18 = 1u;
        if (is_v19 && sc) plan->any_sub = 1u;
        if (sc > plan->max_ns) plan->max_ns = sc;
        if (gc > plan->max_ng) plan->max_ng = gc;
        if (v7c > plan->max_nv7) plan->max_nv7 = v7c;
        if (rc > plan->max_nraw) plan->max_nraw = rc;
        if (dc > plan->max_ndir) plan->max_ndir = dc;
        if (stc > plan->max_nstr) plan->max_nstr = stc;
        if (vc > plan->max_nver) plan->max_nver = vc;
        if (b_raw > plan->max_raw_bytes) plan->max_raw_bytes = b_raw;
        ++y;
        open_batch = false;
    };

    constexpr unsigned flush_capacity = 256u;
    static_assert(flush_capacity * (2 * sizeof(Stripe) + sizeof(VerifySpan)) <= 48u * 1024u);
    __shared__ Stripe stripes[flush_capacity], raw_stripes[flush_capacity];
    __shared__ VerifySpan spans[flush_capacity];
    unsigned pending = 0u, pending_raw = 0u;
    bool spec_verbatim = false;
    // Lane zero owns the cursor. Yield before any change of batch so the
    // warp can derive all three destination ranges from the current counts.
    auto scan = [&]() {
        spec_verbatim = false;
        while (pos <= size - fg::record) {
            const size_t rec_pos = pos;
            const uint3 header = record_header(src, pos, size);
            const unsigned raw = header.x, field = header.y, checksum = header.z;
            const size_t payload = pos + fg::record;
            // Admit only proven in-batch records. On any exception, leave pos
            // untouched for the full parser, including its error precedence.
            // All other flag bits exceed max_tile and fail the length test.
            const unsigned plain = field & ~fg::repeat_flag;
            const bool stored = plain == raw;
            if (version == 7u && open_batch && !group_remaining &&
                raw <= fg::max_tile && plain && plain <= raw &&
                plain <= size - payload && raw <= capacity - total_raw &&
                raw <= batch_bytes - b_raw && payload + plain - batch_base <= data_stride &&
                vc < max_verify_recs && (stored ? rc < max_raw_recs : v7c < max_v7_recs)) {
                // Trigger 32-lane speculative parallel scan on full-tile verbatim runs.
                if (stored && raw == fg::max_tile && field == fg::max_tile && pending == 0u) {
                    spec_verbatim = true;
                    return;
                }
                const unsigned rel = unsigned(payload - batch_base);
                const Stripe stripe{b_raw, raw, field, rel, rel + plain, b_raw, checksum};
                if (stored) {
                    raw_stripes[pending_raw++] = stripe;
                    ++rc;
                } else {
                    stripes[pending - pending_raw] = stripe;
                    ++v7c;
                }
                spans[pending] = {b_raw, raw, checksum};
                restart = b_raw;
                history = raw;
                b_raw += raw;
                total_raw += raw;
                pos = payload + plain;
                ++vc;
                if (++pending == flush_capacity) return;
                continue;
            }
            if (pending) return;
            pos = payload;

            const bool entropy = (field & fg::entropy_flag) != 0u;
            const bool linked = (field & fg::linked_flag) != 0u;
            const bool split = (field & fg::split_flag) != 0u;
            const bool slots = (field & fg::slot_flag) != 0u;
            const bool repeats = (field & fg::repeat_flag) != 0u;
            const bool direct_rans = striped_ver && ((field & fg::direct_rans_flag) != 0u);
            const bool struct_ent = striped_ver && ((field & fg::structured_entropy_flag) != 0u);
            const bool shared_rans = striped_ver && ((field & fg::shared_rans_flag) != 0u);
            const bool shared_install = striped_ver && ((field & fg::shared_rans_install_flag) != 0u);
            unsigned packed = field;
            if (entropy) packed &= ~fg::entropy_flag;
            if (linked) packed &= ~fg::linked_flag;
            if (split) packed &= ~fg::split_flag;
            if (slots) packed &= ~fg::slot_flag;
            if (repeats) packed &= ~fg::repeat_flag;
            if (direct_rans) packed &= ~fg::direct_rans_flag;
            if (struct_ent) packed &= ~fg::structured_entropy_flag;
            if (shared_rans) packed &= ~fg::shared_rans_flag;
            if (shared_install) packed &= ~fg::shared_rans_install_flag;
            if (packed & 0xfff00000u) { plan->scan_status = FG_BAD_DATA; return; }

            if (raw == 0u) {
                if (field != 0u || checksum != 0u || group_remaining != 0u || pos != size) {
                    plan->scan_status = FG_BAD_DATA;
                    return;
                }
                close_batch();
                plan->height = y;
                plan->finished = 1u;
                plan->next_src_pos = pos;
                plan->next_raw_pos = total_raw;
                return;
            }

            bool ok = false;
            if (shared_rans || shared_install) {
                if (is_v16) {
                    ok = shared_rans && raw <= v16::sb_bytes && packed >= v16::sb_header_bytes &&
                         (shared_install
                             ? packed <= raw + (is_v18 ? v16::v18_max_table_bytes : v16::max_table_bytes)
                             : (is_v17 ? packed <= raw + v16::sb_header_bytes + v16::sb_tiles * v16::tile_dir_bytes
                                       : packed < raw)) &&
                         !entropy && !split && !slots && !repeats && !direct_rans && !struct_ent &&
                         (!linked || (history != 0u && raw <= fg::group_size - history));
                } else {
                    ok = shared_rans && raw <= fg::max_tile && raw > 4u && packed >= 4u &&
                         (shared_install ? packed <= raw + fg::shared_rans_max_tables : packed < raw) &&
                         !entropy && !split && !slots && !repeats && !direct_rans && !struct_ent &&
                         (!linked || (history != 0u && raw <= fg::group_size - history));
                }
            } else if (direct_rans || struct_ent) {
                ok = (direct_rans != struct_ent) && raw <= fg::largest_record && packed != 0u &&
                     packed < raw && !entropy && !linked && !split && !slots && !repeats;
            } else if (striped_ver && raw > fg::max_tile) {
                ok = raw <= fg::largest_record && packed == raw &&
                     (is_v16 ? (!(field & flags_v7_nonlink) &&
                                (!linked || (history != 0u && raw <= fg::group_size - history)))
                             : !(field & flags_v7));
            } else {
                ok = raw <= fg::max_tile && packed != 0u && packed <= raw &&
                     (!entropy || packed < raw) && (!split || entropy) && (!slots || split) &&
                     (!linked || (history != 0u && raw <= fg::group_size - history));
            }
            if (!ok || packed > size - pos) { plan->scan_status = FG_BAD_DATA; return; }

            if (group_remaining != 0u) {
                if (!linked || shared_install) { plan->scan_status = FG_BAD_DATA; return; }
                --group_remaining;
            } else if (shared_rans) {
                if (!shared_install || packed < 3u) { plan->scan_status = FG_BAD_DATA; return; }
                const unsigned span = src[pos];
                if (!span || span > fg::shared_rans_group_records) { plan->scan_status = FG_BAD_DATA; return; }
                group_remaining = span - 1u;
            }
            if (raw > capacity - total_raw) { plan->scan_status = FG_NO_SPACE; return; }

            const bool need_new =
                !open_batch ||
                (!linked && (b_raw + raw > batch_bytes ||
                             (pos + packed - batch_base) > data_stride ||
                             vc >= max_verify_recs));
            if (need_new) {
                if (linked) { plan->scan_status = FG_UNSUPPORTED; return; }
                if (open_batch) {
                    close_batch();
                    if (y == max_width) {
                        // Pause cleanly before this unlinked record for next GPU window!
                        plan->height = y;
                        plan->finished = 0u;
                        plan->next_src_pos = rec_pos;
                        plan->next_raw_pos = total_raw;
                        return;
                    }
                }
                open_batch = true;
                batch_base = pos;
                plan->out_off[y] = total_raw;
                b_raw = 0u; b_indep = true;
                sc = gc = v7c = rc = dc = stc = vc = 0u;
                restart = 0u;
            }

            const unsigned local = b_raw;
            if (!linked) { history = 0u; restart = local; }
            if (raw > batch_bytes - local) { plan->scan_status = FG_UNSUPPORTED; return; }
            const size_t rel_off = pos - batch_base;
            if (rel_off + packed > data_stride) { plan->scan_status = FG_UNSUPPORTED; return; }
            if (vc >= max_verify_recs) { plan->scan_status = FG_UNSUPPORTED; return; }
            d_verify[y * max_verify_recs + vc++] = {local, raw, checksum};

            if (shared_rans) {
                b_indep = false;
                if (shared_install) {
                    if (gc >= max_groups) { plan->scan_status = FG_UNSUPPORTED; return; }
                    d_groups[y * max_groups + gc++] = {unsigned(rel_off), unsigned(rel_off + packed), 0u, 0u};
                }
                const unsigned cap = is_v16 ? max_v16_sbs : max_stripes;
                if (!gc || sc >= cap) { plan->scan_status = FG_UNSUPPORTED; return; }
                d_stripes[y * max_stripes + sc++] = {local, raw, gc - 1u,
                                                     unsigned(rel_off), unsigned(rel_off + packed), restart, checksum};
            } else if (direct_rans) {
                if (!packed || (!(src[pos] & fg::direct_rans_interleaved_flag) &&
                                !(is_v17 && (src[pos] & v16::wppe_flag))) || dc >= max_direct_recs) {
                    plan->scan_status = FG_UNSUPPORTED; return;
                }
                d_direct[y * max_direct_recs + dc++] = {local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum};
            } else if (struct_ent) {
                if (stc >= max_struct_recs) { plan->scan_status = FG_UNSUPPORTED; return; }
                d_struct[y * max_struct_recs + stc++] = {local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum};
            } else if (packed == raw && !entropy) {
                if (rc >= max_raw_recs) { plan->scan_status = FG_UNSUPPORTED; return; }
                d_raw[y * max_raw_recs + rc++] = {local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum};
            } else {
                if ((split && !slots) || v7c >= max_v7_recs) { plan->scan_status = FG_UNSUPPORTED; return; }
                if (linked) b_indep = false;
                if (entropy) plan->any_v7_entropy = 1u;
                d_v7[y * max_v7_recs + v7c++] = {local, raw, field, unsigned(rel_off), unsigned(rel_off + packed), restart, checksum};
            }
            b_raw += raw;
            history += raw;
            total_raw += raw;
            pos += packed;
        }
        plan->scan_status = FG_BAD_DATA;
    };
    for (;;) {
        pending = pending_raw = 0u;
        spec_verbatim = false;
        if (!lane) scan();
        const unsigned do_spec = __shfl_sync(0xffffffffu, spec_verbatim ? 1u : 0u, 0);
        if (do_spec) {
            constexpr size_t step = fg::record + fg::max_tile;
            const size_t p0 = __shfl_sync(0xffffffffu, pos, 0);
            const size_t bb0 = __shfl_sync(0xffffffffu, batch_base, 0);
            const size_t tr0 = __shfl_sync(0xffffffffu, total_raw, 0);
            const unsigned br0 = __shfl_sync(0xffffffffu, b_raw, 0);
            const unsigned y0 = __shfl_sync(0xffffffffu, y, 0);
            const unsigned rc0 = __shfl_sync(0xffffffffu, rc, 0);
            const unsigned vc0 = __shfl_sync(0xffffffffu, vc, 0);
            const size_t lp = p0 + size_t(lane) * step;
            const size_t lraw_end = size_t(lane + 1u) * fg::max_tile;
            const bool in_bounds =
                lp + step <= size &&
                lraw_end <= capacity - tr0 &&
                br0 + lraw_end <= batch_bytes &&
                (lp + step - bb0) <= data_stride &&
                rc0 + lane < max_raw_recs &&
                vc0 + lane < max_verify_recs;
            uint3 hdr{0u, 0u, 0u};
            bool match = false;
            if (in_bounds) {
                hdr = record_header(src, lp, size);
                match = (hdr.x == fg::max_tile && hdr.y == fg::max_tile);
            }
            const unsigned miss = __ballot_sync(0xffffffffu, !match);
            const unsigned run = miss ? unsigned(__ffs(miss) - 1) : 32u;
            if (lane < run) {
                const unsigned rel = unsigned(lp + fg::record - bb0);
                const unsigned local = br0 + lane * fg::max_tile;
                d_raw[y0 * max_raw_recs + rc0 + lane] = {
                    local, fg::max_tile, fg::max_tile, rel, rel + fg::max_tile, local, hdr.z};
                d_verify[y0 * max_verify_recs + vc0 + lane] = {local, fg::max_tile, hdr.z};
            }
            if (!lane) {
                restart = br0 + (run - 1u) * fg::max_tile;
                history = fg::max_tile;
                b_raw += run * fg::max_tile;
                total_raw += size_t(run) * fg::max_tile;
                pos += size_t(run) * step;
                rc += run;
                vc += run;
            }
            __syncwarp();
            continue;
        }
        const unsigned n = __shfl_sync(0xffffffffu, pending, 0);
        if (!n) return;
        const unsigned stored = __shfl_sync(0xffffffffu, pending_raw, 0);
        const unsigned first = __shfl_sync(0xffffffffu, y * max_v7_recs + v7c - (n - stored), 0);
        const unsigned raw_first = __shfl_sync(0xffffffffu, y * max_raw_recs + rc - stored, 0);
        const unsigned verify = __shfl_sync(0xffffffffu, y * max_verify_recs + vc - n, 0);
        __syncwarp();
        if (n > stored) flush_records(d_v7 + first, stripes, n - stored);
        if (stored) flush_records(d_raw + raw_first, raw_stripes, stored);
        flush_records(d_verify + verify, spans, n);
        __syncwarp();
    }
}

__global__ void scan_device_batches_kernel(
    const byte *src, size_t size, size_t capacity,
    size_t start_src_pos, size_t start_raw_pos, unsigned version_in, unsigned max_width,
    Stripe *d_stripes, Group *d_groups, Stripe *d_v7, Stripe *d_raw,
    Stripe *d_direct, Stripe *d_struct, VerifySpan *d_verify, BatchCounts *d_counts,
    DeviceScanPlan *plan) {
    scan_device_batches_impl(src, size, capacity, start_src_pos, start_raw_pos, version_in,
                             max_width, d_stripes, d_groups, d_v7, d_raw, d_direct, d_struct,
                             d_verify, d_counts, plan);
}

__global__ void v7_stitch_plan_kernel(
    const byte *src, size_t size, size_t capacity,
    size_t start_src_pos, size_t start_raw_pos, unsigned version_in, unsigned max_width,
    unsigned num_segs, const V7ParSeg *d_segs, const V7ParRec *d_recs,
    Stripe *d_stripes, Group *d_groups, Stripe *d_v7, Stripe *d_raw,
    Stripe *d_direct, Stripe *d_struct, VerifySpan *d_verify, BatchCounts *d_counts,
    DeviceScanPlan *plan) {
    const unsigned lane = threadIdx.x;
    __shared__ uint32_t s_seg_base[v7_par_segs + 1u];
    __shared__ uint32_t s_good_segs;
    __shared__ uint32_t s_complete_batches;
    __shared__ size_t s_eff_start;

    if (!lane) {
        const size_t eff_start = (start_src_pos == 0u) ? sizeof(fg::magic) : start_src_pos;
        s_eff_start = eff_start;
        uint32_t good = 0u, total_recs = 0u;
        size_t expected = eff_start;
        const unsigned max_recs = max_width * 512u;
        for (unsigned k = 0u; k < num_segs; ++k) {
            const V7ParSeg seg = d_segs[k];
            if (!seg.valid || seg.anchor != expected) break;
            s_seg_base[good] = total_recs;
            total_recs += seg.count;
            expected = seg.exit_pos;
            ++good;
            if (total_recs >= max_recs) break;
        }
        s_seg_base[good] = total_recs;
        s_good_segs = good;
        const size_t cap_recs = (capacity - start_raw_pos) / fg::max_tile;
        unsigned usable = total_recs;
        if (usable > max_recs) usable = max_recs;
        if (size_t(usable) > cap_recs) usable = unsigned(cap_recs);
        s_complete_batches = usable / 512u;
    }
    __syncwarp();

    const unsigned complete_batches = s_complete_batches;
    if (complete_batches == 0u) {
        scan_device_batches_impl(src, size, capacity, start_src_pos, start_raw_pos, version_in,
                                 max_width, d_stripes, d_groups, d_v7, d_raw, d_direct, d_struct,
                                 d_verify, d_counts, plan);
        return;
    }

    const unsigned good_segs = s_good_segs;
    const size_t eff_start = s_eff_start;
    auto fetch_rec = [&](unsigned global_r) -> V7ParRec {
        unsigned lo = 0u, hi = good_segs;
        while (lo + 1u < hi) {
            const unsigned mid = (lo + hi) >> 1;
            if (s_seg_base[mid] <= global_r) lo = mid; else hi = mid;
        }
        return d_recs[size_t(lo) * v7_par_seg_cap + (global_r - s_seg_base[lo])];
    };

    if (!lane) {
        memset(plan, 0, sizeof(*plan));
        plan->version = 7u;
        plan->height = complete_batches;
        plan->any_indep = 1u;
        plan->max_nver = 512u;
        plan->max_raw_bytes = batch_bytes;
        const V7ParRec last = fetch_rec(complete_batches * 512u - 1u);
        plan->next_src_pos = eff_start + size_t(last.rel_src) + fg::record + (last.field & ~fg::repeat_flag);
        plan->next_raw_pos = start_raw_pos + size_t(complete_batches) * batch_bytes;
    }
    __syncwarp();

    for (unsigned y = 0u; y < complete_batches; ++y) {
        const unsigned base_r = y * 512u;
        size_t batch_base = 0u;
        if (!lane) {
            const V7ParRec first = fetch_rec(base_r);
            batch_base = eff_start + size_t(first.rel_src) + fg::record;
            plan->out_off[y] = start_raw_pos + size_t(y) * batch_bytes;
            plan->raw_bytes[y] = batch_bytes;
        }
        batch_base = __shfl_sync(0xffffffffu, batch_base, 0);
        unsigned rc = 0u, v7c = 0u;
        for (unsigned r0 = 0u; r0 < 512u; r0 += 32u) {
            const unsigned r = r0 + lane;
            const V7ParRec rec = fetch_rec(base_r + r);
            const unsigned plain = rec.field & ~fg::repeat_flag;
            const bool is_raw = (plain == fg::max_tile);
            const unsigned raw_mask = __ballot_sync(0xffffffffu, is_raw);
            const unsigned v7_mask = ~raw_mask;
            const unsigned low_mask = (1u << lane) - 1u;
            const unsigned rel = unsigned((eff_start + size_t(rec.rel_src) + fg::record) - batch_base);
            const unsigned local = r * fg::max_tile;
            const Stripe st{local, fg::max_tile, rec.field, rel, rel + plain, local, rec.checksum};
            if (is_raw) {
                d_raw[y * max_raw_recs + rc + __popc(raw_mask & low_mask)] = st;
            } else {
                d_v7[y * max_v7_recs + v7c + __popc(v7_mask & low_mask)] = st;
            }
            d_verify[y * max_verify_recs + r] = {local, fg::max_tile, rec.checksum};
            rc += __popc(raw_mask);
            v7c += __popc(v7_mask);
        }
        if (!lane) {
            d_counts[y] = {0u, 0u, v7c, rc, 0u, 0u, 512u, batch_bytes, 1u, 0u, 0u, 0u, 0u, 0u, batch_base};
            if (v7c > plan->max_nv7) plan->max_nv7 = v7c;
            if (rc > plan->max_nraw) plan->max_nraw = rc;
        }
        __syncwarp();
    }
}

__global__ void copy_if_ok_kernel(const byte *src, byte *dst, unsigned n,
                                  const unsigned *error, unsigned *sticky_error) {
    if (*error) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) atomicExch(sticky_error, 1u);
        return;
    }
    if (*sticky_error) return;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        const unsigned vec_n = n >> 4;
        const auto *sv = reinterpret_cast<const uint4 *>(src);
        auto *dv = reinterpret_cast<uint4 *>(dst);
        for (unsigned i = tid; i < vec_n; i += stride) dv[i] = sv[i];
        const unsigned tail = vec_n << 4;
        for (unsigned i = tail + tid; i < n; i += stride) dst[i] = src[i];
    } else {
        for (unsigned i = tid; i < n; i += stride) dst[i] = src[i];
    }
}

__global__ void write_decode_result_kernel(fg_cuda_decode_result *out,
                                           unsigned *sticky0, const unsigned *sticky1,
                                           size_t total_raw, int32_t override_status) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const unsigned err = ((sticky0 && *sticky0) || (sticky1 && *sticky1)) ? 1u : 0u;
    if (err && sticky0) *sticky0 = 1u;
    if (!out) return;
    if (override_status != FG_OK) {
        out->written = 0;
        out->status = override_status;
        out->reserved = 0u;
    } else if (err) {
        out->written = 0;
        out->status = FG_BAD_DATA;
        out->reserved = 0u;
    } else {
        out->written = total_raw;
        out->status = FG_OK;
        out->reserved = 0u;
    }
}

// ============================================================================
// 10. CUDA status helper and batched v7 decompressor
// ============================================================================
inline fg_status from_cuda(cudaError_t e) {
    if (e == cudaSuccess) return FG_OK;
    const fg_status res = e == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
    if (e == cudaErrorMemoryAllocation && std::strstr(fg_last_error(), "VRAM limit") != nullptr)
        return FG_NO_MEMORY;
    if (e == cudaErrorNoKernelImageForDevice) {
        int dev = -1, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            fg::set_last_error_detail(
                res, 0, int(e),
                "CUDA error %d (%s): no kernel image for sm_%d%d — "
                "use the portable CUDA release or rebuild with -DCMAKE_CUDA_ARCHITECTURES=%d%d",
                int(e), cudaGetErrorName(e), major, minor, major, minor);
            return res;
        }
        cudaGetLastError();
    } else if (e == cudaErrorMemoryAllocation) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            fg::set_last_error_detail(
                res, 0, int(e),
                "CUDA error %d (%s): out of GPU memory (%.0f MiB free / %.0f MiB total)",
                int(e), cudaGetErrorName(e),
                double(free_b) / (1024.0 * 1024.0), double(total_b) / (1024.0 * 1024.0));
            return res;
        }
        cudaGetLastError();
    }
    fg::set_last_error_detail(res, 0, int(e), "CUDA error %d (%s): %s", int(e),
                              cudaGetErrorName(e), cudaGetErrorString(e));
    return res;
}

// ============================================================================
// 10B. GPU-Native Batched Device-Pointer-Array FULG v7 Decompressor
// ============================================================================
__device__ __forceinline__ unsigned warp_adler32_verify(const byte *p, unsigned n) {
    const unsigned lane = threadIdx.x & 31u;
    unsigned a = 0u;
    unsigned long long weighted = 0ull;
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        const unsigned wn = n >> 2;
        const auto *wp = reinterpret_cast<const unsigned *>(p);
        for (unsigned wi = lane; wi < wn; wi += 32u) {
            const unsigned word = wp[wi];
            const unsigned w0 = n - (wi << 2);
            const unsigned b0 = word & 255u;
            const unsigned b1 = (word >> 8) & 255u;
            const unsigned b2 = (word >> 16) & 255u;
            const unsigned b3 = word >> 24;
            a += b0 + b1 + b2 + b3;
            weighted += static_cast<unsigned long long>(b0) * w0 +
                        static_cast<unsigned long long>(b1) * (w0 - 1u) +
                        static_cast<unsigned long long>(b2) * (w0 - 2u) +
                        static_cast<unsigned long long>(b3) * (w0 - 3u);
        }
        const unsigned tail0 = wn << 2;
        for (unsigned j = tail0 + lane; j < n; j += 32u) {
            const unsigned v = p[j];
            a += v;
            weighted += static_cast<unsigned long long>(v) * (n - j);
        }
    } else {
        for (unsigned j = lane; j < n; j += 32u) {
            const unsigned v = p[j];
            a += v;
            weighted += static_cast<unsigned long long>(v) * (n - j);
        }
    }
    unsigned b = static_cast<unsigned>(weighted % 65521ull);
    #pragma unroll
    for (unsigned d = 16u; d; d >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, d);
        b += __shfl_down_sync(0xffffffffu, b, d);
    }
    const unsigned sum = ((a + 1u) % 65521u) | (((b + n) % 65521u) << 16);
    return __shfl_sync(0xffffffffu, sum, 0);
}

__device__ __forceinline__ bool warp_decode_v7_record(
    const byte *src, unsigned plain, bool use_repeat, unsigned raw, unsigned checksum, byte *dst) {
    const unsigned lane = threadIdx.x & 31u;
    if (plain == raw) {
        // Fused copy + Adler-32 verification in a single pass.
        unsigned a = 0u;
        unsigned long long weighted = 0ull;
        if (((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u)) {
            const unsigned wn = raw >> 2;
            const auto *sv = reinterpret_cast<const unsigned *>(src);
            auto *dv = reinterpret_cast<unsigned *>(dst);
            for (unsigned wi = lane; wi < wn; wi += 32u) {
                const unsigned word = __ldg(sv + wi);
                dv[wi] = word;
                const unsigned w0 = raw - (wi << 2);
                const unsigned b0 = word & 255u;
                const unsigned b1 = (word >> 8) & 255u;
                const unsigned b2 = (word >> 16) & 255u;
                const unsigned b3 = word >> 24;
                a += b0 + b1 + b2 + b3;
                weighted += static_cast<unsigned long long>(b0) * w0 +
                            static_cast<unsigned long long>(b1) * (w0 - 1u) +
                            static_cast<unsigned long long>(b2) * (w0 - 2u) +
                            static_cast<unsigned long long>(b3) * (w0 - 3u);
            }
            const unsigned tail0 = wn << 2;
            for (unsigned j = tail0 + lane; j < raw; j += 32u) {
                const byte v = __ldg(src + j);
                dst[j] = v;
                a += v;
                weighted += static_cast<unsigned long long>(v) * (raw - j);
            }
        } else {
            for (unsigned j = lane; j < raw; j += 32u) {
                const byte v = __ldg(src + j);
                dst[j] = v;
                a += v;
                weighted += static_cast<unsigned long long>(v) * (raw - j);
            }
        }
        unsigned b = static_cast<unsigned>(weighted % 65521ull);
        #pragma unroll
        for (unsigned d = 16u; d; d >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, d);
            b += __shfl_down_sync(0xffffffffu, b, d);
        }
        const unsigned sum = ((a + 1u) % 65521u) | (((b + raw) % 65521u) << 16);
        return __shfl_sync(0xffffffffu, sum, 0) == checksum;
    }

    const byte *p = src;
    const byte *end = src + plain;
    unsigned pos = 0u;
    fg::recent_distances recent;
    while (pos < raw) {
        const unsigned n = rd_varint_plain(p, end);
        if (n > raw - pos || n > unsigned(end - p)) return false;
        for (unsigned j = lane; j < n; j += 32u) dst[pos + j] = __ldg(p + j);
        pos += n;
        p += n;
        if (pos == raw) break;
        const unsigned length = rd_varint_plain(p, end);
        const unsigned code = rd_varint_plain(p, end);
        if (length == ~0u || code == ~0u) return false;
        const unsigned d = use_repeat ? recent.resolve(code) : code;
        if (!d || d > pos || raw - pos < 4u || length > raw - pos - 4u) return false;
        if (use_repeat) recent.use(d);
        const unsigned mlen = length + 4u;
        const unsigned msrc = pos - d;
        __syncwarp();
        if (mlen <= d) {
            for (unsigned j = lane; j < mlen; j += 32u) dst[pos + j] = dst[msrc + j];
        } else if (d == 1u) {
            const byte fill = dst[msrc];
            for (unsigned j = lane; j < mlen; j += 32u) dst[pos + j] = fill;
        } else if (d >= 32u) {
            for (unsigned off = 0u; off < mlen; off += d) {
                const unsigned step = min(d, mlen - off);
                for (unsigned j = lane; j < step; j += 32u) dst[pos + off + j] = dst[msrc + j];
            }
        } else {
            const byte period_byte = dst[msrc + (lane < d ? lane : 0u)];
            unsigned cur = 0u;
            while (cur < mlen) {
                const unsigned step = min(d, mlen - cur);
                if (lane < step) dst[pos + cur + lane] = period_byte;
                cur += d;
            }
        }
        pos += mlen;
    }
    if (p != end) return false;
    __syncwarp();
    return warp_adler32_verify(dst, raw) == checksum;
}

// Single-warp-per-chunk GPU-native batched FULG v7 decompressor (zero SMEM,
// 48 warps/SM occupancy, direct to d_dsts[idx]).
__global__ void batch_decompress_v7_1warp_kernel(
    const void *const *d_srcs, const size_t *d_src_sizes,
    void *const *d_dsts, const size_t *d_dst_capacities,
    size_t *d_written, int32_t *d_statuses, size_t count,
    unsigned *d_any_complex) {
    const size_t idx = size_t(blockIdx.x) + size_t(blockIdx.y) * size_t(gridDim.x);
    if (idx >= count) return;
    const unsigned lane = threadIdx.x;
    const byte *src = static_cast<const byte *>(d_srcs[idx]);
    const size_t sz = d_src_sizes[idx];
    byte *dst = static_cast<byte *>(d_dsts[idx]);
    const size_t cap = d_dst_capacities[idx];

    auto finish = [&](size_t w, fg_status st) {
        if (!lane) {
            d_written[idx] = w;
            if (d_statuses) d_statuses[idx] = int32_t(st);
        }
    };
    if ((!src && sz) || (!dst && cap)) { finish(0u, FG_INVALID_ARGUMENT); return; }
    if (sz < sizeof(fg::magic) + fg::record) { finish(0u, FG_BAD_DATA); return; }
    if (src[0] != 'F' || src[1] != 'U' || src[2] != 'L' || src[3] != 'G') {
        finish(0u, (src[0] == 'F' && src[1] == 'G' && src[2] == 'I' && src[3] == 'C')
                   ? FG_UNSUPPORTED : FG_BAD_DATA);
        return;
    }
    const unsigned version = rd32(src + 4u);
    if (version != 7u) {
        if (version == fg::run_version || v16::is_v16_like(version)) {
            if (!lane && d_any_complex) atomicExch(d_any_complex, 1u);
            finish(0u, FG_UNSUPPORTED);
        } else {
            finish(0u, FG_UNSUPPORTED);
        }
        return;
    }

    size_t pos = sizeof(fg::magic);
    size_t out_pos = 0u;
    while (pos <= sz - fg::record) {
        const unsigned raw = rd32(src + pos);
        const unsigned field = rd32(src + pos + 4u);
        const unsigned checksum = rd32(src + pos + 8u);
        pos += fg::record;
        if (raw == 0u) {
            if (field != 0u || checksum != 0u || pos != sz) { finish(0u, FG_BAD_DATA); return; }
            finish(out_pos, FG_OK);
            return;
        }
        const unsigned plain = field & ~fg::repeat_flag;
        if (raw > fg::max_tile || !plain || plain > raw) {
            // Entropy/linked/split v7 record: hand off to complex path if enabled.
            if (field & (fg::entropy_flag | fg::linked_flag | fg::split_flag)) {
                if (!lane && d_any_complex) atomicExch(d_any_complex, 1u);
                finish(0u, FG_UNSUPPORTED);
            } else {
                finish(0u, FG_BAD_DATA);
            }
            return;
        }
        if (plain > sz - pos) { finish(0u, FG_BAD_DATA); return; }
        if (raw > cap - out_pos) { finish(0u, FG_NO_SPACE); return; }
        const bool use_repeat = (field & fg::repeat_flag) != 0u;
        if (!warp_decode_v7_record(src + pos, plain, use_repeat, raw, checksum, dst + out_pos)) {
            finish(0u, FG_BAD_DATA);
            return;
        }
        pos += plain;
        out_pos += raw;
    }
    finish(0u, FG_BAD_DATA);
}

// Multi-warp-per-chunk GPU-native batched FULG v7 decompressor for multi-tile
// chunks (64 KiB -> 4 warps, 128 KiB -> 8 warps, >=256 KiB -> 16 warps).
// Decodes Warps records/wave in parallel directly into d_dsts[idx] with fused
// Adler-32 and zero workspace VRAM.
template<unsigned Warps>
__global__ void batch_decompress_v7_nwarp_kernel(
    const void *const *d_srcs, const size_t *d_src_sizes,
    void *const *d_dsts, const size_t *d_dst_capacities,
    size_t *d_written, int32_t *d_statuses, size_t count,
    unsigned *d_any_complex) {
    const size_t idx = size_t(blockIdx.x) + size_t(blockIdx.y) * size_t(gridDim.x);
    if (idx >= count) return;
    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;

    const byte *src = static_cast<const byte *>(d_srcs[idx]);
    const size_t sz = d_src_sizes[idx];
    byte *dst = static_cast<byte *>(d_dsts[idx]);
    const size_t cap = d_dst_capacities[idx];

    struct WaveRec {
        size_t src_off;
        size_t dst_off;
        unsigned raw, plain, checksum, use_repeat;
    };
    __shared__ WaveRec recs[Warps];
    __shared__ unsigned s_wave_n;
    __shared__ unsigned s_wave_stop;
    __shared__ int32_t s_init_status;
    __shared__ int32_t s_parse_status;
    __shared__ int32_t s_warp_status[Warps];
    __shared__ size_t s_pos, s_out;

    if (!tid) {
        s_init_status = int32_t(FG_OK);
        s_parse_status = int32_t(FG_OK);
        s_wave_stop = 0u;
        s_wave_n = 0u;
        s_pos = sizeof(fg::magic);
        s_out = 0u;
        for (unsigned w = 0u; w < Warps; ++w) s_warp_status[w] = int32_t(FG_OK);
        if ((!src && sz) || (!dst && cap)) {
            s_init_status = int32_t(FG_INVALID_ARGUMENT);
            s_wave_stop = 1u;
        } else if (sz < sizeof(fg::magic) + fg::record) {
            s_init_status = int32_t(FG_BAD_DATA);
            s_wave_stop = 1u;
        } else if (src[0] != 'F' || src[1] != 'U' || src[2] != 'L' || src[3] != 'G') {
            s_init_status = int32_t((src[0] == 'F' && src[1] == 'G' && src[2] == 'I' && src[3] == 'C')
                                    ? FG_UNSUPPORTED : FG_BAD_DATA);
            s_wave_stop = 1u;
        } else {
            const unsigned version = rd32(src + 4u);
            if (version != 7u) {
                if ((version == fg::run_version || v16::is_v16_like(version)) && d_any_complex)
                    atomicExch(d_any_complex, 1u);
                s_init_status = int32_t(FG_UNSUPPORTED);
                s_wave_stop = 1u;
            }
        }
        s_parse_status = s_init_status;
    }
    __syncthreads();

    if (s_init_status == int32_t(FG_OK)) {
        for (;;) {
            if (!tid) {
                unsigned wn = 0u;
                size_t pos = s_pos;
                size_t out_pos = s_out;
                s_wave_stop = 0u;
                for (unsigned w = 0u; w < Warps; ++w) s_warp_status[w] = int32_t(FG_OK);
                while (wn < Warps) {
                    if (pos > sz - fg::record) {
                        s_parse_status = int32_t(FG_BAD_DATA);
                        s_wave_stop = 1u;
                        break;
                    }
                    const unsigned raw = rd32(src + pos);
                    const unsigned field = rd32(src + pos + 4u);
                    const unsigned checksum = rd32(src + pos + 8u);
                    pos += fg::record;
                    if (raw == 0u) {
                        if (field != 0u || checksum != 0u || pos != sz)
                            s_parse_status = int32_t(FG_BAD_DATA);
                        s_wave_stop = 1u;
                        break;
                    }
                    const unsigned plain = field & ~fg::repeat_flag;
                    if (raw > fg::max_tile || !plain || plain > raw) {
                        if (field & (fg::entropy_flag | fg::linked_flag | fg::split_flag)) {
                            if (d_any_complex) atomicExch(d_any_complex, 1u);
                            s_parse_status = int32_t(FG_UNSUPPORTED);
                        } else {
                            s_parse_status = int32_t(FG_BAD_DATA);
                        }
                        s_wave_stop = 1u;
                        break;
                    }
                    if (plain > sz - pos) {
                        s_parse_status = int32_t(FG_BAD_DATA);
                        s_wave_stop = 1u;
                        break;
                    }
                    if (raw > cap - out_pos) {
                        s_parse_status = int32_t(FG_NO_SPACE);
                        s_wave_stop = 1u;
                        break;
                    }
                    recs[wn++] = {pos, out_pos, raw, plain, checksum, (field & fg::repeat_flag) ? 1u : 0u};
                    pos += plain;
                    out_pos += raw;
                }
                s_wave_n = wn;
                s_pos = pos;
                s_out = out_pos;
            }
            __syncthreads();

            const unsigned wn = s_wave_n;
            const unsigned stop = s_wave_stop;
            const int32_t pst = s_parse_status;
            if (warp < wn && pst == int32_t(FG_OK)) {
                const WaveRec r = recs[warp];
                if (!warp_decode_v7_record(src + r.src_off, r.plain, r.use_repeat != 0u,
                                           r.raw, r.checksum, dst + r.dst_off)) {
                    if (!lane) s_warp_status[warp] = int32_t(FG_BAD_DATA);
                }
            }
            __syncthreads();

            int any_err = (pst != int32_t(FG_OK)) || (stop != 0u);
            if (!any_err && warp < Warps && s_warp_status[warp] != int32_t(FG_OK))
                any_err = 1;
            if (__syncthreads_or(any_err)) break;
        }
    }

    if (!tid) {
        fg_status final_st = fg_status(s_parse_status);
        if (final_st == FG_OK) {
            for (unsigned w = 0u; w < Warps; ++w) {
                if (s_warp_status[w] != int32_t(FG_OK)) {
                    final_st = fg_status(s_warp_status[w]);
                    break;
                }
            }
        }
        d_written[idx] = final_st == FG_OK ? s_out : 0u;
        if (d_statuses) d_statuses[idx] = int32_t(final_st);
    }
}

__global__ void store_batch_result_kernel(const fg_cuda_decode_result *d_res,
                                          size_t *d_written, int32_t *d_statuses, size_t idx) {
    if (!threadIdx.x && !blockIdx.x) {
        d_written[idx] = d_res->status == int32_t(FG_OK) ? d_res->written : 0u;
        if (d_statuses) d_statuses[idx] = d_res->status;
    }
}

__global__ void store_batch_status_kernel(size_t *d_written, int32_t *d_statuses,
                                          size_t idx, size_t written, int32_t st) {
    if (!threadIdx.x && !blockIdx.x) {
        d_written[idx] = written;
        if (d_statuses) d_statuses[idx] = st;
    }
}

// Lightweight persistent host copy pool (3 workers + caller = 4 parallel memcpy threads).
// Eliminates the single-threaded DRAM memcpy bottleneck when staging pinned H2D/D2H buffers.
class HostCopyPool {
public:
    struct Job {
        byte *dst;
        const byte *src;
        size_t len;
        unsigned checksum = 0u;
        bool verify = false;
    };

private:
    static constexpr unsigned max_workers = 3u;

    static void copy_chunk(byte *dst, const byte *src, size_t len, bool non_temporal) {
        if (!len) return;
#if defined(__x86_64__) || defined(_M_X64)
        if (non_temporal && len >= (256u << 10)) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
            const size_t head = (16u - (addr & 15u)) & 15u;
            if (head) {
                std::memcpy(dst, src, head);
                dst += head;
                src += head;
                len -= head;
            }
            size_t i = 0u;
            for (; i + 64u <= len; i += 64u) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i + 16u));
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i + 32u));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i + 48u));
                _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i), v0);
                _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i + 16u), v1);
                _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i + 32u), v2);
                _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i + 48u), v3);
            }
            for (; i + 16u <= len; i += 16u) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
                _mm_stream_si128(reinterpret_cast<__m128i *>(dst + i), v0);
            }
            _mm_sfence();
            if (i < len) std::memcpy(dst + i, src + i, len - i);
            return;
        }
#endif
        std::memcpy(dst, src, len);
    }
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const Job *jobs_ = nullptr;
    unsigned job_count_ = 0u;
    std::atomic<unsigned> next_job_{0u};
    std::atomic<bool> *error_flag_ = nullptr;
    bool use_nt_ = false;
    unsigned pending_workers_ = 0u;
    uint64_t epoch_ = 0u;
    bool stopping_ = false;
    bool started_ = false;

    static void exec_job(const Job &j, std::atomic<bool> *err, bool non_temporal) {
        if (!j.len) {
            if (j.verify && err && fg::adler32(j.src, 0u) != j.checksum)
                err->store(true, std::memory_order_relaxed);
            return;
        }
        if (j.verify) {
            if (err && err->load(std::memory_order_relaxed)) return;
            if (fg::adler32(j.src, j.len) != j.checksum) {
                if (err) err->store(true, std::memory_order_relaxed);
                return;
            }
        }
        copy_chunk(j.dst, j.src, j.len, non_temporal);
    }

    void worker_loop() {
        uint64_t seen = 0u;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_start_.wait(lk, [&] { return stopping_ || epoch_ != seen; });
            if (stopping_) return;
            seen = epoch_;
            const Job *jobs = jobs_;
            const unsigned count = job_count_;
            std::atomic<bool> *err = error_flag_;
            const bool nt = use_nt_;
            lk.unlock();

            for (;;) {
                const unsigned idx = next_job_.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= count) break;
                exec_job(jobs[idx], err, nt);
            }

            lk.lock();
            if (--pending_workers_ == 0u) cv_done_.notify_one();
        }
    }

    void ensure_started() {
        if (started_) return;
        started_ = true;
        const unsigned hw = fg::available_threads();
        const unsigned n = (hw >= 2u) ? std::min(max_workers, hw - 1u) : 0u;
        try {
            workers_.reserve(n);
            for (unsigned i = 0u; i < n; ++i)
                workers_.emplace_back(&HostCopyPool::worker_loop, this);
        } catch (...) {
            // Keep any workers already created; caller handles remaining work inline.
        }
    }

public:
    HostCopyPool() = default;
    HostCopyPool(const HostCopyPool &) = delete;
    HostCopyPool &operator=(const HostCopyPool &) = delete;
    ~HostCopyPool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stopping_ = true;
            }
            cv_start_.notify_all();
            for (auto &t : workers_)
                if (t.joinable()) t.join();
        }
    }

    void run(const Job *jobs, unsigned count, size_t total_bytes, bool force_nt = false) {
        if (count == 0u) return;
        const bool nt = force_nt || total_bytes >= (4u << 20);
        if (total_bytes < (4u << 20)) {
            for (unsigned i = 0u; i < count; ++i)
                if (jobs[i].len) copy_chunk(jobs[i].dst, jobs[i].src, jobs[i].len, nt);
            return;
        }
        ensure_started();
        if (workers_.empty()) {
            for (unsigned i = 0u; i < count; ++i)
                if (jobs[i].len) copy_chunk(jobs[i].dst, jobs[i].src, jobs[i].len, nt);
            return;
        }
        Job slices[64];
        unsigned sc = 0u;
        const unsigned threads = unsigned(workers_.size()) + 1u;
        const size_t target_chunk = std::max<size_t>(256u << 10, ((total_bytes + threads - 1u) / threads + 63u) & ~size_t(63u));
        for (unsigned i = 0u; i < count && sc < 64u; ++i) {
            const size_t n = jobs[i].len;
            if (!n) continue;
            if (n <= target_chunk) {
                slices[sc++] = jobs[i];
            } else {
                for (size_t off = 0u; off < n && sc < 64u; off += target_chunk) {
                    const size_t len = (sc + 1u == 64u) ? (n - off) : std::min(target_chunk, n - off);
                    slices[sc++] = {jobs[i].dst + off, jobs[i].src + off, len};
                }
            }
        }
        if (sc <= 1u) {
            if (sc == 1u) copy_chunk(slices[0].dst, slices[0].src, slices[0].len, nt);
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_ = slices;
            job_count_ = sc;
            next_job_.store(0u, std::memory_order_relaxed);
            error_flag_ = nullptr;
            use_nt_ = nt;
            pending_workers_ = unsigned(workers_.size());
            ++epoch_;
        }
        cv_start_.notify_all();

        for (;;) {
            const unsigned idx = next_job_.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= sc) break;
            copy_chunk(slices[idx].dst, slices[idx].src, slices[idx].len, nt);
        }

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return pending_workers_ == 0u; });
    }

    bool run_verified(const Job *jobs, unsigned count, size_t total_bytes) {
        if (count == 0u) return true;
        std::atomic<bool> had_error{false};
        const bool nt = total_bytes >= (8u << 20);
        if (count == 1u || total_bytes < (2u << 20)) {
            for (unsigned i = 0u; i < count; ++i) {
                exec_job(jobs[i], &had_error, nt);
                if (had_error.load(std::memory_order_relaxed)) return false;
            }
            return true;
        }
        ensure_started();
        if (workers_.empty()) {
            for (unsigned i = 0u; i < count; ++i) {
                exec_job(jobs[i], &had_error, nt);
                if (had_error.load(std::memory_order_relaxed)) return false;
            }
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_ = jobs;
            job_count_ = count;
            next_job_.store(0u, std::memory_order_relaxed);
            error_flag_ = &had_error;
            use_nt_ = nt;
            pending_workers_ = unsigned(workers_.size());
            ++epoch_;
        }
        cv_start_.notify_all();

        for (;;) {
            const unsigned idx = next_job_.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= count) break;
            exec_job(jobs[idx], &had_error, nt);
        }

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return pending_workers_ == 0u; });
        return !had_error.load(std::memory_order_relaxed);
    }
};

class HighDecoder {
public:
    static constexpr unsigned default_width = 4u;

    enum class Workspace { Direct, Linked, Shared, Superblock };

    static Workspace workspace(bool linked, bool shared, bool superblock) {
        if (superblock) return Workspace::Superblock;
        if (shared) return Workspace::Shared;
        return linked ? Workspace::Linked : Workspace::Direct;
    }

    static Workspace workspace(const IndexedBatch &batch) {
        return workspace(!batch.independent_only, !batch.groups.empty(),
                         batch.is_v16 && !batch.stripes.empty());
    }

    struct ArenaBuilder {
        size_t bytes = 0;

        static size_t align_up(size_t value, size_t alignment) {
            return (value + alignment - 1u) & ~(alignment - 1u);
        }

        template<class T>
        bool add(size_t count, size_t &offset, size_t alignment = 256u) {
            const size_t align = std::max(alignment, alignof(T));
            if (count > SIZE_MAX / sizeof(T)) return false;
            const size_t span = count * sizeof(T);
            const size_t start = align_up(bytes, align);
            if (start < bytes || span > SIZE_MAX - start) return false;
            offset = start;
            bytes = start + span;
            return true;
        }
    };

    static byte *alloc_host_pages(size_t bytes) {
        return static_cast<byte *>(fg::alloc_page_aligned(bytes));
    }

    static void free_host_arena(byte *&ptr, size_t &cap, bool &pinned, bool &registered) {
        if (!ptr) return;
        if (registered) {
            if (cudaHostUnregister(ptr) == cudaSuccess) fg::free_page_aligned(ptr);
            else cudaGetLastError();
        } else if (pinned) {
            cudaFreeHost(ptr);
        } else {
            fg::free_page_aligned(ptr);
        }
        ptr = nullptr;
        cap = 0;
        pinned = false;
        registered = false;
    }

    static bool try_pin_host_arena(byte *&ptr, size_t cap, bool &pinned, bool &registered,
                                   bool allow_relocate) {
        if (!ptr || pinned || registered) return true;
        if (cudaHostRegister(ptr, cap, cudaHostRegisterDefault) == cudaSuccess) {
            registered = true;
            return true;
        }
        cudaGetLastError();
#ifdef _WIN32
        if (!allow_relocate) return false;
        byte *fresh = nullptr;
        if (cudaMallocHost(&fresh, cap) == cudaSuccess) {
            fg::free_page_aligned(ptr);
            ptr = fresh;
            pinned = true;
            return true;
        }
        cudaGetLastError();
#else
        (void)allow_relocate;
#endif
        return false;
    }

    struct Slot {
        unsigned width = 0;
        cudaStream_t stream{};
        byte *d_meta_arena{};
        size_t d_meta_bytes = 0;
        byte *d_data{}, *d_output{};
        unsigned *d_edges{}, *d_tables{}, *d_active[2]{}, *d_active_cnt{}, *d_error{}, *d_sticky_error{};
        DeviceScanPlan *d_plan{};
        V7ParSeg *d_v7_par_segs{};
        V7ParRec *d_v7_par_recs{};
        uint32_t *d_seqs{};
        V16SBInfo *d_v16_sbs{};
        Stripe *d_stripes{}, *d_v7{}, *d_raw{}, *d_direct{}, *d_struct{};
        Group *d_groups{};
        VerifySpan *d_verify{};
        BatchCounts *d_counts{};

        // Host metadata and payload arenas: pageable initially to avoid cold
        // page-locking overhead, promoted lazily to pinned on sustained work.
        byte *h_meta_arena{};
        size_t h_meta_bytes = 0;
        bool h_meta_pinned = false;
        bool h_meta_registered = false;
        byte *h_payload_arena{};
        size_t h_payload_bytes = 0;
        bool h_payload_pinned = false;
        bool h_payload_registered = false;
        byte *h_data{}, *h_output{};
        Stripe *h_stripes{}, *h_v7{}, *h_raw{}, *h_direct{}, *h_struct{};
        Group *h_groups{};
        VerifySpan *h_verify{};
        BatchCounts *h_counts{};
        unsigned *h_error{};
        DeviceScanPlan *h_plan{};
        bool h_plan_pinned = false;
        cudaEvent_t ev_sync{};

        size_t out_offsets[16]{};
        unsigned raw_sizes[16]{};
        unsigned active_height = 0;
        bool pending = false;
        bool failed = false;

        cudaError_t drain() {
            const auto e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess) {
                failed = true;
                cudaGetLastError();
            }
            return e;
        }

        ~Slot() { release(); }

        void release(bool keep_stream = false) {
            if (stream) drain();
            cudaFree(d_meta_arena); d_meta_arena = nullptr; d_meta_bytes = 0;
            cudaFree(d_data); d_data = nullptr;
            cudaFree(d_output); d_output = nullptr;
            cudaFree(d_edges); d_edges = nullptr;
            cudaFree(d_tables); d_tables = nullptr;
            cudaFree(d_active[0]); d_active[0] = nullptr;
            cudaFree(d_active[1]); d_active[1] = nullptr;
            cudaFree(d_active_cnt); d_active_cnt = nullptr;
            d_error = nullptr;
            d_sticky_error = nullptr;
            d_plan = nullptr;
            d_v7_par_segs = nullptr;
            d_v7_par_recs = nullptr;
            cudaFree(d_seqs); d_seqs = nullptr;
            cudaFree(d_v16_sbs); d_v16_sbs = nullptr;
            d_stripes = nullptr;
            d_v7 = nullptr;
            d_raw = nullptr;
            d_direct = nullptr;
            d_struct = nullptr;
            d_groups = nullptr;
            d_verify = nullptr;
            d_counts = nullptr;
            free_host_arena(h_meta_arena, h_meta_bytes, h_meta_pinned, h_meta_registered);
            free_host_arena(h_payload_arena, h_payload_bytes, h_payload_pinned, h_payload_registered);
            h_data = nullptr;
            h_output = nullptr;
            h_stripes = nullptr;
            h_v7 = nullptr;
            h_raw = nullptr;
            h_direct = nullptr;
            h_struct = nullptr;
            h_groups = nullptr;
            h_verify = nullptr;
            h_counts = nullptr;
            h_error = nullptr;
            if (h_plan_pinned && h_plan) {
                cudaFreeHost(h_plan);
                h_plan_pinned = false;
            }
            h_plan = nullptr;
            if (!keep_stream && ev_sync) { cudaEventDestroy(ev_sync); ev_sync = nullptr; }
            if (!keep_stream && stream) { cudaStreamDestroy(stream); stream = nullptr; }
            width = 0;
            pending = false;
        }

        size_t device_bytes() const {
            if (!width) return 0;
            const size_t w = width;
            return d_meta_bytes + (d_data ? w * data_stride : 0u) +
                   (d_output ? w * batch_bytes : 0u) +
                   (d_edges ? w * batch_bytes * sizeof(unsigned) : 0u) +
                   (d_tables ? w * max_groups * table_words * sizeof(unsigned) : 0u) +
                   (d_seqs ? w * max_seqs_per_batch * sizeof(uint32_t) : 0u) +
                   (d_v16_sbs ? w * max_v16_sbs * sizeof(V16SBInfo) : 0u) +
                   (d_active[0] ? w * warps_per_batch * sizeof(unsigned) : 0u) +
                   (d_active[1] ? w * warps_per_batch * sizeof(unsigned) : 0u) +
                   (d_active_cnt ? 2u * sizeof(unsigned) : 0u);
        }

        struct MetaLayout {
            size_t err{}, sticky{}, plan{}, v7_segs{}, v7_recs{}, counts{}, stripes{}, v7{}, raw{}, direct{},
                   struct_off{}, groups{}, verify{}, total{};
        };

        static bool compute_meta_layout(unsigned w, MetaLayout &out, size_t align) {
            ArenaBuilder b;
            const size_t ws = w;
            if (!b.add<unsigned>(1u, out.err, align) ||
                !b.add<unsigned>(1u, out.sticky, align) ||
                !b.add<DeviceScanPlan>(1u, out.plan, align) ||
                !b.add<V7ParSeg>(v7_par_segs, out.v7_segs, align) ||
                !b.add<V7ParRec>(size_t(v7_par_segs) * v7_par_seg_cap, out.v7_recs, align) ||
                !b.add<BatchCounts>(ws, out.counts, align) ||
                !b.add<Stripe>(ws * max_stripes, out.stripes, align) ||
                !b.add<Stripe>(ws * max_v7_recs, out.v7, align) ||
                !b.add<Stripe>(ws * max_raw_recs, out.raw, align) ||
                !b.add<Stripe>(ws * max_direct_recs, out.direct, align) ||
                !b.add<Stripe>(ws * max_struct_recs, out.struct_off, align) ||
                !b.add<Group>(ws * max_groups, out.groups, align) ||
                !b.add<VerifySpan>(ws * max_verify_recs, out.verify, align))
                return false;
            out.total = b.bytes;
            return true;
        }

        void bind_host_meta(const MetaLayout &hl) {
            h_error = reinterpret_cast<unsigned *>(h_meta_arena + hl.err);
            if (!h_plan_pinned)
                h_plan = reinterpret_cast<DeviceScanPlan *>(h_meta_arena + hl.plan);
            h_counts = reinterpret_cast<BatchCounts *>(h_meta_arena + hl.counts);
            h_stripes = reinterpret_cast<Stripe *>(h_meta_arena + hl.stripes);
            h_v7 = reinterpret_cast<Stripe *>(h_meta_arena + hl.v7);
            h_raw = reinterpret_cast<Stripe *>(h_meta_arena + hl.raw);
            h_direct = reinterpret_cast<Stripe *>(h_meta_arena + hl.direct);
            h_struct = reinterpret_cast<Stripe *>(h_meta_arena + hl.struct_off);
            h_groups = reinterpret_cast<Group *>(h_meta_arena + hl.groups);
            h_verify = reinterpret_cast<VerifySpan *>(h_meta_arena + hl.verify);
        }

        const Slot *slots_base = nullptr;
        unsigned slots_count = 0u;

        size_t total_decoder_vram() const {
            if (!slots_base) return device_bytes();
            size_t total = 0u;
            for (unsigned i = 0u; i < slots_count; ++i) total += slots_base[i].device_bytes();
            return total;
        }

        static bool check_vram_budget(size_t current, size_t add) {
            const uint64_t cap = fg_get_vram_limit();
            if (cap == 0u || add == 0u || current + add <= cap) return true;
            fg::set_last_error_detail(
                FG_NO_MEMORY, 0, 0,
                "CUDA decoder workspace requires ~%llu MiB VRAM, exceeding VRAM limit of %llu MiB",
                static_cast<unsigned long long>((current + add + (1ULL << 20) - 1) >> 20),
                static_cast<unsigned long long>((cap + (1ULL << 20) - 1) >> 20));
            return false;
        }

        cudaError_t init(unsigned w) {
            release(true);
            if (failed) return cudaErrorUnknown;
            MetaLayout dl{}, hl{};
            if (!compute_meta_layout(w, dl, 256u) || !compute_meta_layout(w, hl, 64u))
                return cudaErrorMemoryAllocation;
            if (!check_vram_budget(total_decoder_vram(), dl.total))
                return cudaErrorMemoryAllocation;
            width = w;
            cudaError_t e;
            if ((!stream && (e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) != cudaSuccess) ||
                (e = cudaMalloc(&d_meta_arena, dl.total)) != cudaSuccess ||
                (!ev_sync && (e = cudaEventCreateWithFlags(&ev_sync, cudaEventDisableTiming)) != cudaSuccess)) {
                release();
                return e;
            }
            h_meta_arena = alloc_host_pages(hl.total);
            if (!h_meta_arena) {
                release();
                return cudaErrorMemoryAllocation;
            }
            d_meta_bytes = dl.total;
            h_meta_bytes = hl.total;
            d_error = reinterpret_cast<unsigned *>(d_meta_arena + dl.err);
            d_sticky_error = reinterpret_cast<unsigned *>(d_meta_arena + dl.sticky);
            d_plan = reinterpret_cast<DeviceScanPlan *>(d_meta_arena + dl.plan);
            d_v7_par_segs = reinterpret_cast<V7ParSeg *>(d_meta_arena + dl.v7_segs);
            d_v7_par_recs = reinterpret_cast<V7ParRec *>(d_meta_arena + dl.v7_recs);
            d_counts = reinterpret_cast<BatchCounts *>(d_meta_arena + dl.counts);
            d_stripes = reinterpret_cast<Stripe *>(d_meta_arena + dl.stripes);
            d_v7 = reinterpret_cast<Stripe *>(d_meta_arena + dl.v7);
            d_raw = reinterpret_cast<Stripe *>(d_meta_arena + dl.raw);
            d_direct = reinterpret_cast<Stripe *>(d_meta_arena + dl.direct);
            d_struct = reinterpret_cast<Stripe *>(d_meta_arena + dl.struct_off);
            d_groups = reinterpret_cast<Group *>(d_meta_arena + dl.groups);
            d_verify = reinterpret_cast<VerifySpan *>(d_meta_arena + dl.verify);
            bind_host_meta(hl);
            DeviceScanPlan *pinned_plan = nullptr;
            if (cudaHostAlloc(&pinned_plan, sizeof(DeviceScanPlan), cudaHostAllocDefault) == cudaSuccess) {
                h_plan = pinned_plan;
                h_plan_pinned = true;
            } else {
                cudaGetLastError();
            }
            return cudaSuccess;
        }

        // Reserve output for slots with work. Direct records need no
        // dependency graph.
        cudaError_t ensure_workspace(Workspace needs) {
            const size_t w = width;
            size_t add = 0u;
            if (!d_output) add += w * batch_bytes;
            if (needs >= Workspace::Linked) {
                if (!d_edges) add += w * batch_bytes * sizeof(unsigned);
                if (!d_active_cnt) add += 2u * sizeof(unsigned);
            }
            if (needs >= Workspace::Linked && needs != Workspace::Superblock && !d_seqs) {
                if (!d_active[0]) add += w * warps_per_batch * sizeof(unsigned);
                if (!d_active[1]) add += w * warps_per_batch * sizeof(unsigned);
            }
            if (needs >= Workspace::Shared && !d_tables)
                add += w * max_groups * table_words * sizeof(unsigned);
            if (needs == Workspace::Superblock) {
                if (!d_seqs) add += w * max_seqs_per_batch * sizeof(uint32_t);
                if (!d_v16_sbs) add += w * max_v16_sbs * sizeof(V16SBInfo);
            }
            if (!check_vram_budget(total_decoder_vram(), add))
                return cudaErrorMemoryAllocation;
            cudaError_t e = allocate(d_output, w * batch_bytes);
            if (e != cudaSuccess) return e;
            if (needs >= Workspace::Linked &&
                ((e = allocate(d_edges, w * batch_bytes)) != cudaSuccess ||
                 (e = allocate(d_active_cnt, 2u)) != cudaSuccess)) return e;
            if (needs >= Workspace::Linked && needs != Workspace::Superblock && !d_seqs &&
                ((e = allocate(d_active[0], w * warps_per_batch)) != cudaSuccess ||
                 (e = allocate(d_active[1], w * warps_per_batch)) != cudaSuccess)) return e;
            if (needs >= Workspace::Shared &&
                (e = allocate(d_tables, w * max_groups * table_words)) != cudaSuccess) return e;
            if (needs == Workspace::Superblock &&
                ((e = allocate(d_seqs, w * max_seqs_per_batch)) != cudaSuccess ||
                 (e = allocate(d_v16_sbs, w * max_v16_sbs)) != cudaSuccess)) return e;
            return cudaSuccess;
        }

        template<class T>
        static cudaError_t allocate(T *&ptr, size_t count) {
            if (ptr) return cudaSuccess;
            T *fresh = nullptr;
            const auto e = cudaMalloc(&fresh, count * sizeof(T));
            if (e == cudaSuccess) ptr = fresh;
            return e;
        }

        // Metadata host arena is already allocated in init(); optionally promote to pinned.
        cudaError_t ensure_index_staging(bool want_pinned = false) {
            if (want_pinned && h_meta_arena && !h_meta_pinned && !h_meta_registered) {
                MetaLayout hl{};
                if (compute_meta_layout(width, hl, 64u) &&
                    try_pin_host_arena(h_meta_arena, h_meta_bytes, h_meta_pinned, h_meta_registered, true)) {
                    bind_host_meta(hl);
                }
            }
            return h_meta_arena ? cudaSuccess : cudaErrorMemoryAllocation;
        }

        // Allocate upload and download staging on the first host submission.
        cudaError_t ensure_staging(bool want_pinned = false, bool allow_relocate = true) {
            auto e = ensure_index_staging(want_pinned);
            if (e != cudaSuccess) return e;
            const size_t payload_in = size_t(width) * data_stride;
            const size_t payload_out = size_t(width) * batch_bytes;
            const size_t total_host = payload_in + payload_out;
            if (!d_data) {
                if (!check_vram_budget(total_decoder_vram(), payload_in))
                    return cudaErrorMemoryAllocation;
                e = cudaMalloc(&d_data, payload_in);
                if (e != cudaSuccess) return e;
            }
            if (!h_payload_arena) {
                h_payload_arena = alloc_host_pages(total_host);
                if (!h_payload_arena) return cudaErrorMemoryAllocation;
                h_payload_bytes = total_host;
                h_data = h_payload_arena;
                h_output = h_payload_arena + payload_in;
            }
            if (want_pinned && !h_payload_pinned && !h_payload_registered) {
                if (try_pin_host_arena(h_payload_arena, h_payload_bytes, h_payload_pinned,
                                       h_payload_registered, allow_relocate)) {
                    h_data = h_payload_arena;
                    h_output = h_payload_arena + payload_in;
                }
            }
            return cudaSuccess;
        }

        // Enqueue GPU kernels for batches with metadata already on the device.
        template<bool Affine>
        cudaError_t launch_kernels_impl(const byte *data, unsigned height, unsigned max_ns, unsigned max_ng,
                                        unsigned max_nv7, unsigned max_nraw, unsigned max_ndir,
                                        unsigned max_nstr, unsigned max_nver, unsigned max_raw_bytes,
                                        bool any_indep, bool any_dep, bool any_v12, bool any_v16,
                                        bool any_v7_entropy, bool any_v18,
                                        byte *custom_output) {
            cudaError_t e;
            byte *out_buf = custom_output ? custom_output : d_output;
            if ((e = cudaMemsetAsync(d_error, 0, sizeof(unsigned), stream)) != cudaSuccess) return e;
            if (any_dep) {
                if ((e = cudaMemsetAsync(d_active_cnt, 0, 2u * sizeof(unsigned), stream)) != cudaSuccess)
                    return e;
            }
            if (max_ng) {
                install_tables_kernel<<<dim3(max_ng, height), 256, 0, stream>>>(
                    data, d_groups, d_tables, d_counts, d_error);
                if ((e = cudaGetLastError()) != cudaSuccess) return e;
            }
            const bool fused_verbatim_only =
                any_indep && !any_dep && !max_ndir && !max_nstr && !max_ns && !max_nv7;
            if (max_nraw) {
                if (any_indep) {
                    if (fused_verbatim_only) {
                        verbatim_kernel<true, false, true><<<dim3(max_nraw, height), 128, 0, stream>>>(
                            d_raw, d_counts, data, d_edges, out_buf, d_error);
                    } else {
                        verbatim_kernel<true, false, false><<<dim3(max_nraw, height), 128, 0, stream>>>(
                            d_raw, d_counts, data, d_edges, out_buf, d_error);
                    }
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
                if (any_dep) {
                    verbatim_kernel<false, Affine, false><<<dim3(max_nraw, height), 128, 0, stream>>>(
                        d_raw, d_counts, data, d_edges, out_buf, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
            }
            if (max_ndir) {
                if (any_indep) {
                    direct_rans_kernel<true><<<dim3(max_ndir, height), 128, 0, stream>>>(
                        d_direct, d_counts, data, d_edges, out_buf, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
                if (any_dep) {
                    direct_rans_kernel<false, Affine><<<dim3(max_ndir, height), 128, 0, stream>>>(
                        d_direct, d_counts, data, d_edges, out_buf, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
            }
            if (max_nstr) {
                if (any_indep) {
                    sppe_dec::decode_kernel<true><<<dim3(max_nstr, height), 256, 0, stream>>>(
                        d_struct, d_counts, data, d_edges, out_buf, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
                if (any_dep) {
                    sppe_dec::decode_kernel<false, Affine><<<dim3(max_nstr, height), 256, 0, stream>>>(
                        d_struct, d_counts, data, d_edges, out_buf, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
            }
            if (max_nv7) {
                if (!any_v7_entropy) {
                    const unsigned v7_blocks = (max_nv7 + 3u) / 4u;
                    if (any_indep) {
                        expand_v7_plain_kernel<true><<<dim3(v7_blocks, height), 128, 0, stream>>>(
                            d_v7, d_counts, data, d_edges, out_buf, d_error);
                        if ((e = cudaGetLastError()) != cudaSuccess) return e;
                    }
                    if (any_dep) {
                        expand_v7_plain_kernel<false, Affine><<<dim3(v7_blocks, height), 128, 0, stream>>>(
                            d_v7, d_counts, data, d_edges, out_buf, d_error);
                        if ((e = cudaGetLastError()) != cudaSuccess) return e;
                    }
                } else {
                    if (any_indep) {
                        expand_v7_kernel<true><<<dim3(max_nv7, height), 32, 0, stream>>>(
                            d_v7, d_counts, data, d_edges, out_buf, d_error);
                        if ((e = cudaGetLastError()) != cudaSuccess) return e;
                    }
                    if (any_dep) {
                        expand_v7_kernel<false, Affine><<<dim3(max_nv7, height), 32, 0, stream>>>(
                            d_v7, d_counts, data, d_edges, out_buf, d_error);
                        if ((e = cudaGetLastError()) != cudaSuccess) return e;
                    }
                }
            }
            if (max_ns) {
                if (any_v16) {
                    v16_parse_sb_headers_kernel<<<dim3(max_ns, height), 32, 0, stream>>>(
                        d_stripes, d_counts, d_groups, data, d_v16_sbs, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                    if (Affine || any_v18) {
                        decode_models_kernel<HighControls, Affine><<<dim3(2u * max_ns, height), 256, 0, stream>>>(
                            d_v16_sbs, d_counts, d_groups, d_tables, data, out_buf, d_seqs, d_error);
                    } else {
                        decode_models_kernel<BalancedControls, false><<<dim3(2u * max_ns, height), 256, 0, stream>>>(
                            d_v16_sbs, d_counts, d_groups, d_tables, data, out_buf, d_seqs, d_error);
                    }
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                    v16_expand_tiles_kernel<Affine><<<dim3(max_ns * (v16::sb_tiles / expand_warps), height),
                                              32u * expand_warps, 0, stream>>>(
                        d_v16_sbs, d_counts, data, out_buf, d_seqs, d_edges, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                } else if (!any_v12) {
                    entropy_v64_kernel<<<dim3((max_ns + 31u) / 32u, height), 32, 0, stream>>>(
                        d_stripes, d_counts, d_tables, data, d_groups, d_edges, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                } else {
                    entropy_v12_serial_kernel<<<height, 1, 0, stream>>>(
                        d_stripes, d_counts, d_tables, data, d_groups, d_edges, d_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
            }
            if (any_dep) {
                // Tile expansion finishes reading sequences before dependency
                // resolution on this stream. Older formats may use the same
                // space once the slot has decoded a superblock archive.
                static_assert(max_seqs_per_batch >= 2u * warps_per_batch);
                unsigned *active[2] = {d_active[0], d_active[1]};
                if (d_seqs) {
                    active[0] = d_seqs;
                    active[1] = d_seqs + size_t(width) * warps_per_batch;
                }
                const dim3 jgrid((max_raw_bytes + dense_jump_span - 1u) / dense_jump_span, height);
                jump_dense_pass1_kernel<Affine><<<jgrid, dense_jump_threads, 0, stream>>>(
                    d_edges, d_counts, out_buf, active[0], d_active_cnt, d_error);
                if ((e = cudaGetLastError()) != cudaSuccess) return e;
                for (unsigned pass = 2u; pass <= jump_rounds; ++pass) {
                    const unsigned in_buf = (pass - 2u) & 1u;
                    const unsigned out_buf_idx = in_buf ^ 1u;
                    if (pass < jump_rounds) {
                        if ((e = cudaMemsetAsync(d_active_cnt + out_buf_idx, 0, sizeof(unsigned), stream)) != cudaSuccess)
                            return e;
                    }
                    jump_sparse_kernel<Affine><<<256, 256, 0, stream>>>(
                        d_edges, d_counts, out_buf,
                        active[in_buf], d_active_cnt + in_buf,
                        active[out_buf_idx], d_active_cnt + out_buf_idx,
                        d_error, pass);
                    if ((e = cudaGetLastError()) != cudaSuccess) return e;
                }
            }
            if (any_v16 && max_ns) {
                v17_bcj_inverse_kernel<<<dim3(max_ns, height), 64, 0, stream>>>(
                    d_v16_sbs, d_counts, d_raw, d_v7, d_direct, d_struct, out_buf, d_error);
                if ((e = cudaGetLastError()) != cudaSuccess) return e;
            }
            if (max_nver && !fused_verbatim_only) {
                if (max_nver <= 64u) {
                    verify_large_kernel<<<dim3(max_nver, height), 256, 0, stream>>>(
                        d_verify, d_counts, out_buf, d_error);
                } else {
                    verify_kernel<<<dim3((max_nver + 7u) / 8u, height), 256, 0, stream>>>(
                        d_verify, d_counts, out_buf, d_error);
                }
                if ((e = cudaGetLastError()) != cudaSuccess) return e;
            }
            return cudaSuccess;
        }

        cudaError_t launch_kernels(const byte *data, unsigned height, unsigned max_ns, unsigned max_ng,
                                   unsigned max_nv7, unsigned max_nraw, unsigned max_ndir,
                                   unsigned max_nstr, unsigned max_nver, unsigned max_raw_bytes,
                                   bool any_indep, bool any_dep, bool any_v12, bool any_v16,
                                   bool any_v7_entropy, bool any_v18, bool any_sub,
                                   byte *custom_output = nullptr) {
            // Only waves that actually carry sb_flag_sub_rep0 need the affine
            // edge codec; non-SUB v19 waves keep the faster 1-bit-tag codec.
            if (any_sub)
                return launch_kernels_impl<true>(data, height, max_ns, max_ng, max_nv7, max_nraw,
                    max_ndir, max_nstr, max_nver, max_raw_bytes, any_indep, any_dep, any_v12,
                    any_v16, any_v7_entropy, any_v18, custom_output);
            return launch_kernels_impl<false>(data, height, max_ns, max_ng, max_nv7, max_nraw,
                max_ndir, max_nstr, max_nver, max_raw_bytes, any_indep, any_dep, any_v12,
                any_v16, any_v7_entropy, any_v18, custom_output);
        }

        fg_status submit_host(const std::vector<IndexedBatch> &batches, const size_t *batch_indices,
                              size_t start_idx, unsigned height, HostCopyPool *pool = nullptr,
                              bool want_pinned = false, bool allow_direct_src = false) {
            if (failed || pending) return FG_GPU_ERROR;
            bool aliases_h_data = false;
            if (h_data) {
                for (unsigned y = 0u; y < height; ++y) {
                    const size_t bi = batch_indices ? batch_indices[start_idx + y] : (start_idx + y);
                    if (batches[bi].data_base == h_data + size_t(y) * data_stride) {
                        aliases_h_data = true;
                        break;
                    }
                }
            }
            const auto staging = ensure_staging(want_pinned, !aliases_h_data);
            if (staging != cudaSuccess) return from_cuda(staging);
            active_height = height;
            unsigned max_ns = 0, max_ng = 0, max_nv7 = 0, max_nraw = 0;
            unsigned max_ndir = 0, max_nstr = 0, max_nver = 0, max_raw_bytes = 0;
            bool any_indep = false, any_dep = false, any_v12 = false, any_v16 = false, any_v18 = false, any_sub = false, any_v7_ent = false;

            const bool use_direct_src = allow_direct_src && !(h_payload_pinned || h_payload_registered);
            // Stage compressed payloads into pinned h_data in parallel across CPU threads.
            HostCopyPool::Job copy_jobs[16];
            unsigned copy_cnt = 0u;
            size_t total_in_bytes = 0u;
            auto needs = Workspace::Direct;
            for (unsigned y = 0u; y < height; ++y) {
                const size_t bi = batch_indices ? batch_indices[start_idx + y] : (start_idx + y);
                const auto &b = batches[bi];
                needs = std::max(needs, workspace(b));
                if (!use_direct_src && b.data_bytes && b.data_base != h_data + size_t(y) * data_stride) {
                    copy_jobs[copy_cnt++] = {h_data + size_t(y) * data_stride, b.data_base, b.data_bytes};
                    total_in_bytes += b.data_bytes;
                }
            }
            auto e = ensure_workspace(needs);
            if (e != cudaSuccess) return from_cuda(e);
            if (copy_cnt) {
                if (pool) {
                    pool->run(copy_jobs, copy_cnt, total_in_bytes, true);
                } else {
                    for (unsigned i = 0u; i < copy_cnt; ++i)
                        std::memcpy(copy_jobs[i].dst, copy_jobs[i].src, copy_jobs[i].len);
                }
            }

            // finish_host owns the drain only after every enqueue succeeds.
            struct SubmissionGuard {
                Slot &slot;
                ~SubmissionGuard() {
                    if (!slot.pending) {
                        slot.drain();
                        cudaGetLastError();
                    }
                }
            } guard{*this};
            for (unsigned y = 0u; y < height; ++y) {
                const size_t bi = batch_indices ? batch_indices[start_idx + y] : (start_idx + y);
                const auto &b = batches[bi];
                out_offsets[y] = b.out_offset;
                raw_sizes[y] = b.raw_bytes;
                const unsigned sc = unsigned(b.stripes.size());
                const unsigned gc = unsigned(b.groups.size());
                const unsigned v7c = unsigned(b.v7_recs.size());
                const unsigned rc = unsigned(b.raw_recs.size());
                const unsigned dc = unsigned(b.direct_recs.size());
                const unsigned stc = unsigned(b.struct_recs.size());
                const unsigned vc = unsigned(b.verify.size());

                h_counts[y] = {sc, gc, v7c, rc, dc, stc, vc, b.raw_bytes,
                               b.independent_only ? 1u : 0u, b.legacy_v12 ? 1u : 0u,
                               b.is_v16 ? 1u : 0u, b.is_v17 ? 1u : 0u, b.is_v18 ? 1u : 0u,
                               b.is_v19 ? 1u : 0u, size_t(y) * data_stride};
                if (b.independent_only) any_indep = true; else any_dep = true;
                if (b.legacy_v12 && sc) any_v12 = true;
                if (b.is_v16 && sc) any_v16 = true;
                if (b.is_v18 && sc) any_v18 = true;
                if (b.has_sub) any_sub = true;
                if (b.has_v7_entropy) any_v7_ent = true;

                if (sc) {
                    std::memcpy(h_stripes + y * max_stripes, b.stripes.data(), sc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(d_stripes + y * max_stripes, h_stripes + y * max_stripes,
                                             sc * sizeof(Stripe), cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                if (gc) {
                    std::memcpy(h_groups + y * max_groups, b.groups.data(), gc * sizeof(Group));
                    if ((e = cudaMemcpyAsync(d_groups + y * max_groups, h_groups + y * max_groups,
                                             gc * sizeof(Group), cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                if (v7c) {
                    std::memcpy(h_v7 + y * max_v7_recs, b.v7_recs.data(), v7c * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(d_v7 + y * max_v7_recs, h_v7 + y * max_v7_recs,
                                             v7c * sizeof(Stripe), cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                if (rc) {
                    std::memcpy(h_raw + y * max_raw_recs, b.raw_recs.data(), rc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(d_raw + y * max_raw_recs, h_raw + y * max_raw_recs,
                                             rc * sizeof(Stripe), cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                if (dc) {
                    std::memcpy(h_direct + y * max_direct_recs, b.direct_recs.data(), dc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(d_direct + y * max_direct_recs, h_direct + y * max_direct_recs,
                                             dc * sizeof(Stripe), cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                if (stc) {
                    std::memcpy(h_struct + y * max_struct_recs, b.struct_recs.data(), stc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(d_struct + y * max_struct_recs, h_struct + y * max_struct_recs,
                                             stc * sizeof(Stripe), cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                if (vc) {
                    std::memcpy(h_verify + y * max_verify_recs, b.verify.data(), vc * sizeof(VerifySpan));
                    if ((e = cudaMemcpyAsync(d_verify + y * max_verify_recs, h_verify + y * max_verify_recs,
                                             vc * sizeof(VerifySpan), cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                if (b.data_bytes) {
                    const byte *src_ptr = use_direct_src ? b.data_base : (h_data + size_t(y) * data_stride);
                    if ((e = cudaMemcpyAsync(d_data + size_t(y) * data_stride,
                                             src_ptr,
                                             b.data_bytes, cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
                max_ns = std::max(max_ns, sc);
                max_ng = std::max(max_ng, gc);
                max_nv7 = std::max(max_nv7, v7c);
                max_nraw = std::max(max_nraw, rc);
                max_ndir = std::max(max_ndir, dc);
                max_nstr = std::max(max_nstr, stc);
                max_nver = std::max(max_nver, vc);
                max_raw_bytes = std::max(max_raw_bytes, b.raw_bytes);
            }
            if ((e = cudaMemcpyAsync(d_counts, h_counts, height * sizeof(BatchCounts),
                                     cudaMemcpyHostToDevice, stream)) != cudaSuccess)
                return from_cuda(e);

            if ((e = launch_kernels(d_data, height, max_ns, max_ng, max_nv7, max_nraw, max_ndir,
                                    max_nstr, max_nver, max_raw_bytes, any_indep, any_dep, any_v12, any_v16,
                                    any_v7_ent, any_v18, any_sub)) != cudaSuccess)
                return from_cuda(e);
            if ((e = cudaMemcpyAsync(h_error, d_error, sizeof(unsigned), cudaMemcpyDeviceToHost, stream)) != cudaSuccess)
                return from_cuda(e);
            bool contiguous_out = (height > 1u);
            size_t total_out = 0u;
            for (unsigned y = 0u; y < height; ++y) {
                if (y + 1u < height && raw_sizes[y] != batch_bytes) contiguous_out = false;
                total_out += raw_sizes[y];
            }
            if (contiguous_out && total_out) {
                if ((e = cudaMemcpyAsync(h_output, d_output, total_out, cudaMemcpyDeviceToHost, stream)) != cudaSuccess)
                    return from_cuda(e);
            } else {
                for (unsigned y = 0u; y < height; ++y) {
                    if ((e = cudaMemcpyAsync(h_output + size_t(y) * batch_bytes,
                                             d_output + size_t(y) * batch_bytes,
                                             raw_sizes[y], cudaMemcpyDeviceToHost, stream)) != cudaSuccess)
                        return from_cuda(e);
                }
            }
            pending = true;
            return FG_OK;
        }

        fg_status finish_host(byte *dst, HostCopyPool *pool, const byte **view = nullptr) {
            if (failed) return FG_GPU_ERROR;
            if (!pending) return FG_OK;
            if (drain() != cudaSuccess) return FG_GPU_ERROR;
            pending = false;
            if (!dst) return FG_OK;
            if (*h_error) return FG_BAD_DATA;
            if (view && active_height == 1 && out_offsets[0] == 0) {
                *view = h_output;
                return FG_OK;
            }
            HostCopyPool::Job copy_jobs[16];
            size_t total_out = 0u;
            for (unsigned y = 0u; y < active_height; ++y) {
                copy_jobs[y] = {dst + out_offsets[y], h_output + size_t(y) * batch_bytes, raw_sizes[y]};
                total_out += raw_sizes[y];
            }
            if (pool) {
                pool->run(copy_jobs, active_height, total_out);
            } else {
                for (unsigned y = 0u; y < active_height; ++y)
                    std::memcpy(copy_jobs[y].dst, copy_jobs[y].src, copy_jobs[y].len);
            }
            return FG_OK;
        }
    };

    static constexpr unsigned num_slots = 2u;
    // Host buffers overlap upload, decode and download. Only allocate the
    // third slot for buffers large enough to keep all three stages busy.
    static constexpr unsigned host_width = 2u;
    static constexpr size_t host_pin_promote_bytes = 16u << 20;
    Slot slots[num_slots + 1u];
    HostCopyPool copy_pool;
    int device = -1;
    unsigned slot_width = default_width;
    unsigned initialized_slots = 0u;
    size_t completed_host_bytes = 0u;
    unsigned completed_host_calls = 0u;
    bool initialized = false;
    bool smem_configured = false;
    unsigned *d_batch_flag = nullptr;
    unsigned *h_batch_flag = nullptr;
    fg_cuda_decode_result *d_batch_res = nullptr;
    int32_t *d_tmp_statuses = nullptr;
    size_t d_tmp_statuses_cap = 0u;

    HighDecoder() {
        for (auto &s : slots) {
            s.slots_base = slots;
            s.slots_count = num_slots + 1u;
        }
        if (cudaGetDevice(&device) != cudaSuccess) device = -1;
    }
    ~HighDecoder() { release_batch_scratch(); }
    HighDecoder(const HighDecoder &) = delete;
    HighDecoder &operator=(const HighDecoder &) = delete;

    void release_batch_scratch() {
        if (d_batch_flag) { cudaFree(d_batch_flag); d_batch_flag = nullptr; }
        if (h_batch_flag) { cudaFreeHost(h_batch_flag); h_batch_flag = nullptr; }
        if (d_batch_res) { cudaFree(d_batch_res); d_batch_res = nullptr; }
        if (d_tmp_statuses) { cudaFree(d_tmp_statuses); d_tmp_statuses = nullptr; d_tmp_statuses_cap = 0u; }
    }

    size_t device_bytes() const noexcept {
        size_t total = slots[0].total_decoder_vram();
        if (d_batch_flag) total += sizeof(unsigned);
        if (d_batch_res) total += sizeof(fg_cuda_decode_result);
        if (d_tmp_statuses) total += d_tmp_statuses_cap * sizeof(int32_t);
        return total;
    }

    fg_status trim() {
        initialized = false;
        initialized_slots = 0u;
        completed_host_bytes = 0u;
        completed_host_calls = 0u;
        release_batch_scratch();
        for (auto &slot : slots) {
            slot.release(true);
            if (slot.failed) return FG_GPU_ERROR;
        }
        return FG_OK;
    }

    bool on_device() const {
        int current = -1;
        return cudaGetDevice(&current) == cudaSuccess && current == device;
    }

    fg_status ensure_init(unsigned width = default_width, bool reuse_wider = false,
                          unsigned needed_slots = num_slots) {
        // Streams and host buffers can reuse wider resident slots without
        // changing the configured device-to-device launch width.
        if (!on_device()) return FG_GPU_ERROR;
        for (const auto &slot : slots)
            if (slot.failed) return FG_GPU_ERROR;
        const unsigned req_slots = std::min(needed_slots, num_slots);
        if (initialized && initialized_slots >= req_slots) {
            if (slots[0].width == width || (reuse_wider && slots[0].width > width)) return FG_OK;
        }
        const bool compatible_width = initialized &&
            (slots[0].width == width || (reuse_wider && slots[0].width > width));
        const unsigned target_width = compatible_width ? slots[0].width : width;
        if (!reuse_wider) slot_width = target_width;
        const unsigned start_slot = compatible_width ? initialized_slots : 0u;
        if (!compatible_width) {
            for (unsigned i = req_slots; i < num_slots + 1u; ++i) slots[i].release(true);
        }
        for (unsigned i = start_slot; i < req_slots; ++i) {
            const auto e = slots[i].init(target_width);
            if (e != cudaSuccess) {
                for (auto &s : slots) s.release();
                initialized = false;
                initialized_slots = 0u;
                return from_cuda(e);
            }
        }
        if (!smem_configured) {
            const auto prefer_smem = [](const void *kernel) {
                if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                    cudaGetLastError();
            };
            prefer_smem(reinterpret_cast<const void *>(decode_models_kernel<HighControls, false>));
            prefer_smem(reinterpret_cast<const void *>(decode_models_kernel<HighControls, true>));
            prefer_smem(reinterpret_cast<const void *>(decode_models_kernel<BalancedControls, false>));
            smem_configured = true;
        }
        initialized = true;
        initialized_slots = compatible_width ? std::max(initialized_slots, req_slots) : req_slots;
        return FG_OK;
    }

    size_t tracked_device_bytes() const {
        size_t total = 0u;
        for (const auto &s : slots) total += s.device_bytes();
        return total;
    }

    fg_status decode_host(const byte *src, size_t size, byte *dst, size_t capacity,
                          size_t *written, bool &used_gpu, bool allow_v12_serial = false) {
        used_gpu = false;
        *written = 0;
        IndexedArchive idx;
        try {
            const auto res = index_archive(src, size, capacity, idx, allow_v12_serial);
            if (res == IndexResult::BadData) return FG_BAD_DATA;
            if (res == IndexResult::NoSpace) return FG_NO_SPACE;
            if (res == IndexResult::Unsupported) return FG_UNSUPPORTED;
            if (res == IndexResult::Fallback) return FG_UNSUPPORTED; // Caller falls back to CPU
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        }

        if (idx.total_raw == 0) {
            *written = 0;
            return FG_OK;
        }
        // Small payloads (< 512 KiB) are faster on CPU unless caller explicitly tests GPU.
        if (idx.total_raw < (512u << 10) && !allow_v12_serial) return FG_UNSUPPORTED;

        // Partition into GPU-decoded batches and pure verbatim RAW batches.
        // Pure-RAW batches bypass PCIe completely: verified via SSE2 Adler-32 and
        // copied directly to dst using parallel non-temporal stores on host RAM,
        // overlapped with GPU execution when mixed with compressed batches.
        std::vector<size_t> gpu_indices, raw_indices;
        try {
            gpu_indices.reserve(idx.batches.size());
            raw_indices.reserve(idx.batches.size());
            for (size_t i = 0u; i < idx.batches.size(); ++i) {
                const auto &b = idx.batches[i];
                bool pure_raw = b.stripes.empty() && b.v7_recs.empty() &&
                                b.direct_recs.empty() && b.struct_recs.empty() &&
                                !b.raw_recs.empty() && b.raw_recs.size() == b.verify.size();
                if (pure_raw) {
                    for (size_t j = 0u; j < b.raw_recs.size(); ++j) {
                        if (b.raw_recs[j].start != b.verify[j].start ||
                            b.raw_recs[j].raw != b.verify[j].raw ||
                            b.raw_recs[j].end - b.raw_recs[j].pos != b.raw_recs[j].raw) {
                            pure_raw = false;
                            break;
                        }
                    }
                }
                if (pure_raw) raw_indices.push_back(i);
                else gpu_indices.push_back(i);
            }
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        }

        std::vector<HostCopyPool::Job> raw_jobs;
        auto run_raw_slice = [&](size_t r_begin, size_t r_end) -> fg_status {
            if (r_begin >= r_end) return FG_OK;
            raw_jobs.clear();
            size_t total_raw_slice = 0u;
            try {
                for (size_t ri = r_begin; ri < r_end; ++ri) {
                    const auto &b = idx.batches[raw_indices[ri]];
                    for (size_t j = 0u; j < b.raw_recs.size(); ++j) {
                        const auto &r = b.raw_recs[j];
                        raw_jobs.push_back({dst + b.out_offset + r.start, b.data_base + r.pos,
                                            r.raw, b.verify[j].checksum, true});
                        total_raw_slice += r.raw;
                    }
                }
            } catch (const std::bad_alloc &) {
                return FG_NO_MEMORY;
            }
            return copy_pool.run_verified(raw_jobs.data(), unsigned(raw_jobs.size()), total_raw_slice)
                       ? FG_OK
                       : FG_BAD_DATA;
        };

        if (gpu_indices.empty()) {
            const auto st = run_raw_slice(0u, raw_indices.size());
            if (st == FG_OK) *written = idx.total_raw;
            return st;
        }

        const size_t total_gpu = gpu_indices.size();
        const unsigned width = total_gpu == 1 ? 1u : host_width;
        const unsigned needed_slots = total_gpu <= width ? 1u : num_slots;
        const bool want_pinned = completed_host_bytes >= host_pin_promote_bytes ||
                                 completed_host_calls >= 1u ||
                                 idx.total_raw > (64u << 20);
        auto st = ensure_init(width, true, needed_slots);
        if (st != FG_OK) return st;

        unsigned depth = needed_slots;
        if (total_gpu > num_slots * width) {
            // Reserve the required staging before trying the optional slot.
            for (unsigned i = 0; i < num_slots; ++i) {
                const auto e = slots[i].ensure_staging(want_pinned);
                if (e != cudaSuccess) return from_cuda(e);
            }
            Workspace needs = Workspace::Direct;
            for (auto i : gpu_indices) {
                needs = std::max(needs, workspace(idx.batches[i]));
                if (needs == Workspace::Superblock) break;
            }
            for (unsigned i = 0; i < num_slots; ++i) {
                const auto e = slots[i].ensure_workspace(needs);
                if (e != cudaSuccess) return from_cuda(e);
            }
            auto &extra = slots[num_slots];
            auto e = extra.width ? cudaSuccess : extra.init(width);
            if (e == cudaSuccess) e = extra.ensure_staging(want_pinned);
            if (e == cudaSuccess) e = extra.ensure_workspace(needs);
            if (e != cudaSuccess) {
                extra.release();
                if (e != cudaErrorMemoryAllocation) return from_cuda(e);
                // The third stage is optional under memory pressure.
                const auto last = cudaGetLastError();
                if (last != cudaSuccess && last != e) return from_cuda(last);
            }
            if (extra.width) ++depth;
        }
        used_gpu = true;
        size_t raw_cursor = 0u;
        unsigned next_slot = 0u;
        fg_status result = FG_OK;
        for (size_t start = 0u; start < total_gpu; start += width) {
            const unsigned h = unsigned(std::min<size_t>(width, total_gpu - start));
            auto &slot = slots[next_slot % depth];
            ++next_slot;
            if (result == FG_OK && slot.pending && raw_cursor < raw_indices.size()) {
                const size_t chunk = std::min<size_t>(4u, raw_indices.size() - raw_cursor);
                result = run_raw_slice(raw_cursor, raw_cursor + chunk);
                raw_cursor += chunk;
            }
            if (result == FG_OK) result = slot.finish_host(dst, &copy_pool);
            if (result != FG_OK) break;
            result = slot.submit_host(idx.batches, gpu_indices.data(), start, h, &copy_pool,
                                      want_pinned, true);
            if (result != FG_OK) break;
        }
        if (result == FG_OK && raw_cursor < raw_indices.size()) {
            const size_t chunk = std::min<size_t>(4u, raw_indices.size() - raw_cursor);
            result = run_raw_slice(raw_cursor, raw_cursor + chunk);
            raw_cursor += chunk;
        }
        // Drain the oldest pending submission first, even on a short final wave.
        for (unsigned i = 0; i < depth; ++i) {
            auto &slot = slots[(next_slot + i) % depth];
            const auto fin = slot.finish_host(result == FG_OK ? dst : nullptr, &copy_pool);
            if (result == FG_OK && fin != FG_OK) result = fin;
        }
        if (result == FG_OK && raw_cursor < raw_indices.size()) {
            result = run_raw_slice(raw_cursor, raw_indices.size());
        }
        if (result == FG_OK) {
            completed_host_bytes += idx.total_raw;
            if (idx.total_raw >= (1u << 20)) ++completed_host_calls;
            *written = idx.total_raw;
        }
        return result;
    }

    // Two-slot async streaming range accelerator (supports v7, v16, v64!).
    fg_status submit_stream_range(unsigned slot_idx, unsigned version,
                                  const byte *src, size_t size, size_t raw, bool &accepted) {
        accepted = false;
        if (slot_idx >= 2u || raw < (512u << 10)) return FG_OK;
        std::vector<IndexedBatch> single;
        try {
            single.resize(1);
            const auto res = index_stream_range(version, src, size, raw, single[0]);
            if (res == IndexResult::BadData) return FG_BAD_DATA;
            if (res != IndexResult::Ok) return FG_OK;
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        }
        auto st = ensure_init(1u, true, slot_idx + 1u);
        if (st != FG_OK) return st;
        const bool want_pinned = completed_host_bytes >= host_pin_promote_bytes ||
                                 completed_host_calls >= 1u;
        st = slots[slot_idx].submit_host(single, nullptr, 0u, 1u, &copy_pool, want_pinned, false);
        if (st == FG_OK) {
            accepted = true;
            completed_host_bytes += raw;
            if (raw >= (1u << 20)) ++completed_host_calls;
        }
        return st;
    }

    byte *finished_stream_input(unsigned slot_idx) {
        static_assert(data_stride >= group_size + (group_size >> 4));
        if (slot_idx >= num_slots || slots[slot_idx].failed || slots[slot_idx].pending) return nullptr;
        return slots[slot_idx].h_data;
    }

    fg_status finish_stream_range(unsigned slot_idx, byte *dst, const byte **view) {
        if (slot_idx >= 2u) return FG_INVALID_ARGUMENT;
        return slots[slot_idx].finish_host(dst, &copy_pool, view);
    }

    // Symmetric device-to-device decode (d_src -> d_dst, zero host payload copy!).
    fg_status decode_device(const byte *d_src, size_t size, byte *d_dst, size_t capacity,
                            fg_cuda_decode_result *d_result, cudaStream_t caller_stream) {
        auto st = ensure_init(slot_width);
        if (st != FG_OK) return st;
        cudaError_t e;
        // Internal slot streams are cudaStreamNonBlocking, so order against
        // caller_stream even when it is the default stream (NULL).
        if ((e = cudaEventRecord(slots[0].ev_sync, caller_stream)) != cudaSuccess)
            return from_cuda(e);
        for (unsigned s = 0u; s < num_slots; ++s) {
            if ((e = cudaStreamWaitEvent(slots[s].stream, slots[0].ev_sync, 0)) != cudaSuccess)
                return from_cuda(e);
        }
        for (unsigned s = 0u; s < num_slots; ++s) {
            if ((e = cudaMemsetAsync(slots[s].d_sticky_error, 0, sizeof(unsigned),
                                     slots[s].stream)) != cudaSuccess)
                return from_cuda(e);
        }

        size_t src_pos = 0, raw_pos = 0;
        size_t last_wave_src = 0;
        unsigned last_wave_height = 0;
        unsigned version = 0;
        int32_t override_status = FG_OK;
        fg_status err_status = FG_OK;
        bool has_prev_copy = false;
        unsigned prev_copy_slot = 0u;

        auto launch_scan = [&](unsigned si, size_t sp, size_t rp, unsigned ver,
                               size_t prev_src, unsigned prev_h) -> cudaError_t {
            auto &slot = slots[si];
            const size_t rem = size > sp ? size - sp : 0u;
            const bool try_par = (ver == 0u || ver == 7u) && rem >= (256u << 10) &&
                                 (capacity - rp) >= batch_bytes;
            if (try_par) {
                const size_t max_win = size_t(slot_width) * (batch_bytes + 512u * fg::record);
                size_t win = std::min(rem, max_win);
                if (prev_src && prev_h) {
                    const size_t per_b = (prev_src + prev_h - 1u) / prev_h;
                    const size_t est = size_t(slot_width) * per_b;
                    win = std::min(rem, std::min(max_win, std::max(size_t(512u << 10), est + (est >> 3) + 65536u)));
                }
                const unsigned num_segs = std::min<unsigned>(v7_par_segs, std::max<unsigned>(1u, unsigned(win / (32u << 10))));
                v7_parallel_scan_segments_kernel<<<num_segs, 64, 0, slot.stream>>>(
                    d_src, size, sp, sp + win, num_segs, slot.d_v7_par_segs, slot.d_v7_par_recs);
                cudaError_t le = cudaGetLastError();
                if (le != cudaSuccess) return le;
                v7_stitch_plan_kernel<<<1, 32, 0, slot.stream>>>(
                    d_src, size, capacity, sp, rp, ver, slot_width,
                    num_segs, slot.d_v7_par_segs, slot.d_v7_par_recs,
                    slot.d_stripes, slot.d_groups, slot.d_v7, slot.d_raw,
                    slot.d_direct, slot.d_struct, slot.d_verify, slot.d_counts, slot.d_plan);
                le = cudaGetLastError();
                if (le != cudaSuccess) return le;
            } else {
                scan_device_batches_kernel<<<1, 32, 0, slot.stream>>>(
                    d_src, size, capacity, sp, rp, ver, slot_width,
                    slot.d_stripes, slot.d_groups, slot.d_v7, slot.d_raw,
                    slot.d_direct, slot.d_struct, slot.d_verify, slot.d_counts, slot.d_plan);
                cudaError_t le = cudaGetLastError();
                if (le != cudaSuccess) return le;
            }
            if (!slot.h_plan_pinned) return cudaSuccess;
            return cudaMemcpyAsync(slot.h_plan, slot.d_plan, sizeof(DeviceScanPlan),
                                   cudaMemcpyDeviceToHost, slot.stream);
        };

        if ((e = launch_scan(0u, src_pos, raw_pos, version, 0u, 0u)) != cudaSuccess)
            err_status = from_cuda(e);

        for (unsigned wave = 0u; err_status == FG_OK; ++wave) {
            const unsigned si = wave % num_slots;
            auto &slot = slots[si];
            if (!slot.h_plan_pinned) {
                if ((e = cudaMemcpyAsync(slot.h_plan, slot.d_plan, sizeof(DeviceScanPlan),
                                         cudaMemcpyDeviceToHost, slot.stream)) != cudaSuccess)
                    { err_status = from_cuda(e); break; }
            }
            if ((e = slot.drain()) != cudaSuccess)
                { err_status = from_cuda(e); break; }

            const DeviceScanPlan plan = *slot.h_plan;
            if (plan.scan_status != FG_OK) {
                override_status = int32_t(plan.scan_status);
                break;
            }
            const size_t wave_src = plan.next_src_pos > src_pos ? plan.next_src_pos - src_pos : 0u;
            if (plan.height > 0u && wave_src > 0u) {
                last_wave_src = wave_src;
                last_wave_height = plan.height;
            }
            version = plan.version;
            src_pos = plan.next_src_pos;
            raw_pos = plan.next_raw_pos;

            // Pre-launch the next wave's scanner BEFORE submitting the
            // current wave's GPU-wide decode kernels so the scanner overlaps
            // immediately instead of stalling behind full-GPU wave saturation.
            if (!plan.finished) {
                const unsigned ni = (wave + 1u) % num_slots;
                if ((e = launch_scan(ni, src_pos, raw_pos, version, last_wave_src, last_wave_height)) != cudaSuccess)
                    { err_status = from_cuda(e); break; }
            }

            if (plan.height > 0u) {
                const auto needs = workspace(plan.any_dep != 0u, plan.max_ng != 0u, plan.any_v16 != 0u);
                if ((e = slot.ensure_workspace(needs)) != cudaSuccess)
                    { err_status = from_cuda(e); break; }
                bool contiguous_out = (plan.height > 1u);
                size_t total_out = 0u;
                const size_t base_out = plan.out_off[0];
                for (unsigned y = 0u; y < plan.height; ++y) {
                    if (plan.out_off[y] != base_out + size_t(y) * batch_bytes ||
                        (y + 1u < plan.height && plan.raw_bytes[y] != batch_bytes))
                        contiguous_out = false;
                    total_out += plan.raw_bytes[y];
                }
                if ((e = slot.launch_kernels(d_src, plan.height, plan.max_ns, plan.max_ng, plan.max_nv7,
                                             plan.max_nraw, plan.max_ndir, plan.max_nstr,
                                             plan.max_nver, plan.max_raw_bytes,
                                             plan.any_indep != 0u, plan.any_dep != 0u,
                                             false, plan.any_v16 != 0u,
                                             plan.any_v7_entropy != 0u, plan.any_v18 != 0u, plan.any_sub != 0u)) != cudaSuccess)
                    { err_status = from_cuda(e); break; }
                if (has_prev_copy && prev_copy_slot != si) {
                    if ((e = cudaStreamWaitEvent(slot.stream, slots[prev_copy_slot].ev_sync, 0)) != cudaSuccess)
                        { err_status = from_cuda(e); break; }
                }
                if (contiguous_out && total_out && total_out <= 0xffffffffu) {
                    copy_if_ok_kernel<<<256, 256, 0, slot.stream>>>(
                        slot.d_output, d_dst + base_out, unsigned(total_out),
                        slot.d_error, slots[0].d_sticky_error);
                    if ((e = cudaGetLastError()) != cudaSuccess) { err_status = from_cuda(e); break; }
                } else {
                    for (unsigned y = 0u; y < plan.height; ++y) {
                        if (plan.raw_bytes[y]) {
                            copy_if_ok_kernel<<<256, 256, 0, slot.stream>>>(
                                slot.d_output + size_t(y) * batch_bytes, d_dst + plan.out_off[y],
                                plan.raw_bytes[y], slot.d_error, slots[0].d_sticky_error);
                            if ((e = cudaGetLastError()) != cudaSuccess) { err_status = from_cuda(e); break; }
                        }
                    }
                    if (err_status != FG_OK) break;
                }
                if ((e = cudaEventRecord(slot.ev_sync, slot.stream)) != cudaSuccess)
                    { err_status = from_cuda(e); break; }
                has_prev_copy = true;
                prev_copy_slot = si;
            }
            if (plan.finished) break;
        }
        // Keep the caller's device buffers alive until all queued work stops
        // if we cannot install the completion dependency on the caller stream.
        const auto drain = [&](fg_status status) {
            for (unsigned s = 0u; s < num_slots; ++s)
                slots[s].drain();
            return status;
        };
        if (err_status != FG_OK) return drain(err_status);

        for (unsigned s = 1u; s < num_slots; ++s) {
            if ((e = cudaEventRecord(slots[s].ev_sync, slots[s].stream)) != cudaSuccess ||
                (e = cudaStreamWaitEvent(slots[0].stream, slots[s].ev_sync, 0)) != cudaSuccess)
                return drain(from_cuda(e));
        }
        write_decode_result_kernel<<<1, 1, 0, slots[0].stream>>>(
            d_result, slots[0].d_sticky_error, num_slots > 1u ? slots[1].d_sticky_error : nullptr,
            raw_pos, override_status);
        if ((e = cudaGetLastError()) != cudaSuccess) return drain(from_cuda(e));

        if (caller_stream) {
            if ((e = cudaEventRecord(slots[0].ev_sync, slots[0].stream)) != cudaSuccess ||
                (e = cudaStreamWaitEvent(caller_stream, slots[0].ev_sync, 0)) != cudaSuccess)
                return drain(from_cuda(e));
            return FG_OK;
        }
        if ((e = cudaMemcpyAsync(slots[0].h_error, slots[0].d_sticky_error, sizeof(unsigned),
                                 cudaMemcpyDeviceToHost, slots[0].stream)) != cudaSuccess ||
            (e = slots[0].drain()) != cudaSuccess)
            return drain(from_cuda(e));
        if (override_status != FG_OK) return fg_status(override_status);
        return *slots[0].h_error ? FG_BAD_DATA : FG_OK;
    }

    // GPU-native batched device-pointer-array decompression.
    fg_status decode_device_batch(const void *const *d_srcs, const size_t *d_src_sizes,
                                  void *const *d_dsts, const size_t *d_dst_capacities,
                                  size_t *d_written, int32_t *d_statuses, size_t count,
                                  const fg_cuda_batch_options *options, cudaStream_t caller_stream) {
        if (options && (options->struct_size < sizeof(fg_cuda_batch_options) ||
                        (options->flags & ~FG_CUDA_BATCH_LZ_ONLY) != 0u))
            return FG_INVALID_ARGUMENT;
        if (count == 0u) return FG_OK;
        constexpr size_t max_batch_count = 65535ull * 65535ull;
        if (count > max_batch_count || count > SIZE_MAX / sizeof(size_t))
            return FG_INVALID_ARGUMENT;
        if (!d_srcs || !d_src_sizes || !d_dsts || !d_dst_capacities || !d_written)
            return FG_INVALID_ARGUMENT;
        if (!on_device()) return FG_GPU_ERROR;

        const bool lz_only = options && (options->flags & FG_CUDA_BATCH_LZ_ONLY) != 0u;
        const size_t max_chunk = options ? options->max_chunk_bytes : 0u;
        cudaError_t e = cudaSuccess;

        int32_t *status_dst = d_statuses;
        unsigned *flag_ptr = nullptr;
        if (!lz_only) {
            if (!d_batch_flag && (e = cudaMalloc(&d_batch_flag, sizeof(unsigned))) != cudaSuccess)
                return from_cuda(e);
            if (!h_batch_flag && (e = cudaHostAlloc(&h_batch_flag, sizeof(unsigned), cudaHostAllocDefault)) != cudaSuccess)
                return from_cuda(e);
            if (!d_batch_res && (e = cudaMalloc(&d_batch_res, sizeof(fg_cuda_decode_result))) != cudaSuccess)
                return from_cuda(e);
            if (!status_dst) {
                if (count > d_tmp_statuses_cap) {
                    if (count > SIZE_MAX / sizeof(int32_t)) return FG_INVALID_ARGUMENT;
                    if (d_tmp_statuses) { cudaFree(d_tmp_statuses); d_tmp_statuses = nullptr; d_tmp_statuses_cap = 0u; }
                    if ((e = cudaMalloc(&d_tmp_statuses, count * sizeof(int32_t))) != cudaSuccess)
                        return from_cuda(e);
                    d_tmp_statuses_cap = count;
                }
                status_dst = d_tmp_statuses;
            }
            if ((e = cudaMemsetAsync(d_batch_flag, 0, sizeof(unsigned), caller_stream)) != cudaSuccess)
                return from_cuda(e);
            flag_ptr = d_batch_flag;
        }

        const unsigned gx = count <= 65535u ? unsigned(count) : 65535u;
        const unsigned gy = unsigned((count - 1u) / gx + 1u);
        if (max_chunk > 0u && max_chunk <= fg::max_tile) {
            batch_decompress_v7_1warp_kernel<<<dim3(gx, gy), 32, 0, caller_stream>>>(
                d_srcs, d_src_sizes, d_dsts, d_dst_capacities, d_written, status_dst, count, flag_ptr);
        } else if (max_chunk > 4u * fg::max_tile && max_chunk <= 8u * fg::max_tile) {
            batch_decompress_v7_nwarp_kernel<8><<<dim3(gx, gy), 256, 0, caller_stream>>>(
                d_srcs, d_src_sizes, d_dsts, d_dst_capacities, d_written, status_dst, count, flag_ptr);
        } else if (max_chunk > 8u * fg::max_tile || (max_chunk == 0u && count <= 512u)) {
            batch_decompress_v7_nwarp_kernel<16><<<dim3(gx, gy), 512, 0, caller_stream>>>(
                d_srcs, d_src_sizes, d_dsts, d_dst_capacities, d_written, status_dst, count, flag_ptr);
        } else {
            batch_decompress_v7_nwarp_kernel<4><<<dim3(gx, gy), 128, 0, caller_stream>>>(
                d_srcs, d_src_sizes, d_dsts, d_dst_capacities, d_written, status_dst, count, flag_ptr);
        }
        if ((e = cudaGetLastError()) != cudaSuccess) return from_cuda(e);

        if (lz_only) {
            if (!caller_stream && (e = cudaStreamSynchronize(nullptr)) != cudaSuccess)
                return from_cuda(e);
            return FG_OK;
        }

        if ((e = cudaMemcpyAsync(h_batch_flag, d_batch_flag, sizeof(unsigned),
                                 cudaMemcpyDeviceToHost, caller_stream)) != cudaSuccess ||
            (e = cudaStreamSynchronize(caller_stream)) != cudaSuccess)
            return from_cuda(e);

        if (*h_batch_flag == 0u) return FG_OK;

        // Some chunks are non-v7 (e.g. FULG v16-v19 / v64 Balanced/High):
        // dispatch only those chunks through the GPU High decoder.
        std::vector<int32_t> h_statuses;
        std::vector<const void *> h_srcs;
        std::vector<size_t> h_src_sizes;
        std::vector<void *> h_dsts;
        std::vector<size_t> h_dst_caps;
        if (count > h_statuses.max_size() || count > h_srcs.max_size() ||
            count > h_src_sizes.max_size() || count > h_dsts.max_size() ||
            count > h_dst_caps.max_size())
            return FG_INVALID_ARGUMENT;
        try {
            h_statuses.resize(count);
            h_srcs.resize(count);
            h_src_sizes.resize(count);
            h_dsts.resize(count);
            h_dst_caps.resize(count);
        } catch (const std::length_error &) {
            return FG_INVALID_ARGUMENT;
        } catch (const std::bad_alloc &) {
            return FG_NO_MEMORY;
        }
        e = cudaMemcpyAsync(h_statuses.data(), status_dst, count * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, caller_stream);
        bool queued_d2h = (e == cudaSuccess);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(h_srcs.data(), d_srcs, count * sizeof(void *),
                                cudaMemcpyDeviceToHost, caller_stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(h_src_sizes.data(), d_src_sizes, count * sizeof(size_t),
                                cudaMemcpyDeviceToHost, caller_stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(h_dsts.data(), d_dsts, count * sizeof(void *),
                                cudaMemcpyDeviceToHost, caller_stream);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(h_dst_caps.data(), d_dst_capacities, count * sizeof(size_t),
                                cudaMemcpyDeviceToHost, caller_stream);
        if (e == cudaSuccess) {
            e = cudaStreamSynchronize(caller_stream);
            queued_d2h = false;
        }
        if (e != cudaSuccess) {
            if (queued_d2h) (void)cudaStreamSynchronize(caller_stream);
            return from_cuda(e);
        }

        for (size_t i = 0u; i < count; ++i) {
            if (h_statuses[i] != int32_t(FG_UNSUPPORTED)) continue;
            if ((reinterpret_cast<uintptr_t>(h_dsts[i]) & 3u) != 0u) {
                store_batch_status_kernel<<<1, 1, 0, caller_stream>>>(
                    d_written, d_statuses, i, 0u, int32_t(FG_INVALID_ARGUMENT));
                if ((e = cudaGetLastError()) != cudaSuccess) return from_cuda(e);
                continue;
            }
            const auto st = decode_device(static_cast<const byte *>(h_srcs[i]), h_src_sizes[i],
                                          static_cast<byte *>(h_dsts[i]), h_dst_caps[i],
                                          d_batch_res, caller_stream);
            if (st == FG_GPU_ERROR || st == FG_NO_MEMORY) return st;
            if (st != FG_OK && caller_stream) return st;
            store_batch_result_kernel<<<1, 1, 0, caller_stream>>>(d_batch_res, d_written, d_statuses, i);
            if ((e = cudaGetLastError()) != cudaSuccess) return from_cuda(e);
        }
        if (!caller_stream && (e = cudaStreamSynchronize(nullptr)) != cudaSuccess)
            return from_cuda(e);
        return FG_OK;
    }

    // Decode a resident archive with a precomputed host index. Both source
    // bases refer to copies of the same complete archive.
    fg_status decode_device_indexed(const IndexedArchive &idx, const byte *d_src_base,
                                    const byte *h_src_base, byte *d_dst,
                                    cudaEvent_t *ev_begin = nullptr, cudaEvent_t *ev_end = nullptr) {
        auto st = ensure_init(slot_width);
        if (st != FG_OK) return st;
        const unsigned total_batches = unsigned(idx.batches.size());
        cudaError_t e;
        for (unsigned s = 0u; s < num_slots; ++s) {
            if ((e = cudaMemsetAsync(slots[s].d_sticky_error, 0, sizeof(unsigned),
                                     slots[s].stream)) != cudaSuccess)
                return from_cuda(e);
        }
        if (ev_begin) {
            if ((e = cudaEventRecord(*ev_begin, slots[0].stream)) != cudaSuccess)
                return from_cuda(e);
            for (unsigned s = 1u; s < num_slots; ++s) {
                if ((e = cudaStreamWaitEvent(slots[s].stream, *ev_begin, 0)) != cudaSuccess)
                    return from_cuda(e);
            }
        }
        bool slot_pending[num_slots]{};
        fg_status result = FG_OK;
        unsigned wave = 0u;
        for (unsigned start = 0u; start < total_batches; start += slot_width, ++wave) {
            const unsigned si = wave % num_slots;
            auto &slot = slots[si];
            if (slot_pending[si]) {
                if ((e = slot.drain()) != cudaSuccess) {
                    result = from_cuda(e);
                    break;
                }
                slot_pending[si] = false;
                if (*slot.h_error) {
                    result = FG_BAD_DATA;
                    break;
                }
            }
            const unsigned height = std::min(slot_width, total_batches - start);
            auto needs = Workspace::Direct;
            for (unsigned y = 0u; y < height; ++y)
                needs = std::max(needs, workspace(idx.batches[start + y]));
            if ((e = slot.ensure_index_staging()) != cudaSuccess ||
                (e = slot.ensure_workspace(needs)) != cudaSuccess) {
                result = from_cuda(e);
                break;
            }
            unsigned max_ns = 0, max_ng = 0, max_nv7 = 0, max_nraw = 0;
            unsigned max_ndir = 0, max_nstr = 0, max_nver = 0, max_raw_bytes = 0;
            bool any_indep = false, any_dep = false, any_v12 = false, any_v16 = false, any_v18 = false, any_sub = false, any_v7_ent = false;
            bool contiguous_out = (height > 1u);
            size_t total_out = 0u;
            const size_t base_out = idx.batches[start].out_offset;
            for (unsigned y = 0u; y < height; ++y) {
                const auto &b = idx.batches[start + y];
                if (b.out_offset != base_out + size_t(y) * batch_bytes ||
                    (y + 1u < height && b.raw_bytes != batch_bytes))
                    contiguous_out = false;
                total_out += b.raw_bytes;
                const unsigned sc = unsigned(b.stripes.size());
                const unsigned gc = unsigned(b.groups.size());
                const unsigned v7c = unsigned(b.v7_recs.size());
                const unsigned rc = unsigned(b.raw_recs.size());
                const unsigned dc = unsigned(b.direct_recs.size());
                const unsigned stc = unsigned(b.struct_recs.size());
                const unsigned vc = unsigned(b.verify.size());
                slot.h_counts[y] = {sc, gc, v7c, rc, dc, stc, vc, b.raw_bytes,
                                    b.independent_only ? 1u : 0u, b.legacy_v12 ? 1u : 0u,
                                    b.is_v16 ? 1u : 0u, b.is_v17 ? 1u : 0u, b.is_v18 ? 1u : 0u,
                                    b.is_v19 ? 1u : 0u, size_t(b.data_base - h_src_base)};
                if (b.independent_only) any_indep = true; else any_dep = true;
                if (b.legacy_v12 && sc) any_v12 = true;
                if (b.is_v16 && sc) any_v16 = true;
                if (b.is_v18 && sc) any_v18 = true;
                if (b.has_sub) any_sub = true;
                if (b.has_v7_entropy) any_v7_ent = true;
                if (sc) {
                    std::memcpy(slot.h_stripes + y * max_stripes, b.stripes.data(), sc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(slot.d_stripes + y * max_stripes, slot.h_stripes + y * max_stripes,
                                             sc * sizeof(Stripe), cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                        { result = from_cuda(e); break; }
                }
                if (gc) {
                    std::memcpy(slot.h_groups + y * max_groups, b.groups.data(), gc * sizeof(Group));
                    if ((e = cudaMemcpyAsync(slot.d_groups + y * max_groups, slot.h_groups + y * max_groups,
                                             gc * sizeof(Group), cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                        { result = from_cuda(e); break; }
                }
                if (v7c) {
                    std::memcpy(slot.h_v7 + y * max_v7_recs, b.v7_recs.data(), v7c * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(slot.d_v7 + y * max_v7_recs, slot.h_v7 + y * max_v7_recs,
                                             v7c * sizeof(Stripe), cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                        { result = from_cuda(e); break; }
                }
                if (rc) {
                    std::memcpy(slot.h_raw + y * max_raw_recs, b.raw_recs.data(), rc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(slot.d_raw + y * max_raw_recs, slot.h_raw + y * max_raw_recs,
                                             rc * sizeof(Stripe), cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                        { result = from_cuda(e); break; }
                }
                if (dc) {
                    std::memcpy(slot.h_direct + y * max_direct_recs, b.direct_recs.data(), dc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(slot.d_direct + y * max_direct_recs, slot.h_direct + y * max_direct_recs,
                                             dc * sizeof(Stripe), cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                        { result = from_cuda(e); break; }
                }
                if (stc) {
                    std::memcpy(slot.h_struct + y * max_struct_recs, b.struct_recs.data(), stc * sizeof(Stripe));
                    if ((e = cudaMemcpyAsync(slot.d_struct + y * max_struct_recs, slot.h_struct + y * max_struct_recs,
                                             stc * sizeof(Stripe), cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                        { result = from_cuda(e); break; }
                }
                if (vc) {
                    std::memcpy(slot.h_verify + y * max_verify_recs, b.verify.data(), vc * sizeof(VerifySpan));
                    if ((e = cudaMemcpyAsync(slot.d_verify + y * max_verify_recs, slot.h_verify + y * max_verify_recs,
                                             vc * sizeof(VerifySpan), cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                        { result = from_cuda(e); break; }
                }
                max_ns = std::max(max_ns, sc);
                max_ng = std::max(max_ng, gc);
                max_nv7 = std::max(max_nv7, v7c);
                max_nraw = std::max(max_nraw, rc);
                max_ndir = std::max(max_ndir, dc);
                max_nstr = std::max(max_nstr, stc);
                max_nver = std::max(max_nver, vc);
                max_raw_bytes = std::max(max_raw_bytes, b.raw_bytes);
            }
            if (result != FG_OK) break;
            if ((e = cudaMemcpyAsync(slot.d_counts, slot.h_counts, height * sizeof(BatchCounts),
                                     cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
                { result = from_cuda(e); break; }
            if ((e = slot.launch_kernels(d_src_base, height, max_ns, max_ng, max_nv7, max_nraw, max_ndir,
                                         max_nstr, max_nver, max_raw_bytes, any_indep, any_dep, any_v12, any_v16,
                                         any_v7_ent, any_v18, any_sub)) != cudaSuccess)
                { result = from_cuda(e); break; }
            if (contiguous_out && total_out) {
                copy_if_ok_kernel<<<256, 256, 0, slot.stream>>>(
                    slot.d_output, d_dst + base_out, unsigned(total_out),
                    slot.d_error, slot.d_sticky_error);
                if ((e = cudaGetLastError()) != cudaSuccess) { result = from_cuda(e); break; }
            } else {
                for (unsigned y = 0u; y < height; ++y) {
                    const auto &b = idx.batches[start + y];
                    if (b.raw_bytes) {
                        copy_if_ok_kernel<<<256, 256, 0, slot.stream>>>(
                            slot.d_output + size_t(y) * batch_bytes, d_dst + b.out_offset,
                            b.raw_bytes, slot.d_error, slot.d_sticky_error);
                        if ((e = cudaGetLastError()) != cudaSuccess) { result = from_cuda(e); break; }
                    }
                }
                if (result != FG_OK) break;
            }
            if ((e = cudaMemcpyAsync(slot.h_error, slot.d_error, sizeof(unsigned),
                                     cudaMemcpyDeviceToHost, slot.stream)) != cudaSuccess)
                { result = from_cuda(e); break; }
            slot_pending[si] = true;
        }
        if (ev_end && result == FG_OK) {
            for (unsigned s = 1u; s < num_slots; ++s) {
                if (slot_pending[s]) {
                    if ((e = cudaEventRecord(slots[s].ev_sync, slots[s].stream)) != cudaSuccess ||
                        (e = cudaStreamWaitEvent(slots[0].stream, slots[s].ev_sync, 0)) != cudaSuccess) {
                        result = from_cuda(e);
                        break;
                    }
                }
            }
            if (result == FG_OK) {
                if ((e = cudaEventRecord(*ev_end, slots[0].stream)) != cudaSuccess)
                    result = from_cuda(e);
            }
        }
        for (unsigned s = 0u; s < num_slots; ++s) {
            if (!slot_pending[s]) continue;
            const auto se = slots[s].drain();
            if (result == FG_OK && se != cudaSuccess) result = from_cuda(se);
            if (result == FG_OK && *slots[s].h_error) result = FG_BAD_DATA;
        }
        if (ev_end && result == FG_OK) {
            if ((e = cudaEventSynchronize(*ev_end)) != cudaSuccess)
                result = from_cuda(e);
        }
        return result;
    }
};

} // namespace fg::high_decode
