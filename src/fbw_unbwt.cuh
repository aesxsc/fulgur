#pragma once
// Cycle-safe, checkpoint-verifying GPU inverse BWT for FBW archives.
// Requires SM 75+ (__match_any_sync). Uses ~6.2 * n bytes VRAM (respecting
// fg_get_vram_limit()), bounds segment walks to prevent GPU hangs on
// malformed inputs, verifies single-cycle completeness, and checks every
// auxiliary FBW checkpoint for 100% validation parity with CPU restore.

#include "internal.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace fg::fbw_decode {

constexpr uint32_t kBlockElems = 32768u;
constexpr uint32_t kWarpElems = 4096u; // 8 warps * 4096 = 32768
constexpr uint32_t kNumSegments = 16384u;

__global__ void hist_blocks_kernel(const uint8_t *__restrict__ d_L,
                                   uint32_t total,
                                   uint32_t primary,
                                   uint32_t *__restrict__ d_block_hist) {
    __shared__ uint32_t smem[256];
    const uint32_t tid = threadIdx.x;
    smem[tid] = 0u;
    __syncthreads();

    const uint32_t start = blockIdx.x * kBlockElems;
    const uint32_t end = min(total, start + kBlockElems);
    for (uint32_t idx = start + tid; idx < end; idx += 256u) {
        if (idx != primary) atomicAdd(&smem[d_L[idx]], 1u);
    }
    __syncthreads();
    d_block_hist[blockIdx.x * 256u + tid] = smem[tid];
}

// 1 block of 256 threads: scan across all blocks per symbol and compute C[0..255].
__global__ void scan_hist_kernel(uint32_t *__restrict__ d_block_hist,
                                 uint32_t num_blocks,
                                 uint32_t *__restrict__ d_C) {
    __shared__ uint32_t totals[256];
    const uint32_t sym = threadIdx.x;
    uint32_t sum = 0u;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        const uint32_t idx = b * 256u + sym;
        const uint32_t c = d_block_hist[idx];
        d_block_hist[idx] = sum;
        sum += c;
    }
    totals[sym] = sum;
    __syncthreads();
    if (sym == 0u) {
        uint32_t acc = 1u; // row 0 is the sentinel '$'
        for (uint32_t s = 0u; s < 256u; ++s) {
            d_C[s] = acc;
            acc += totals[s];
        }
        d_C[256] = acc;
    }
    __syncthreads();
    const uint32_t base = d_C[sym];
    for (uint32_t b = 0u; b < num_blocks; ++b) {
        d_block_hist[b * 256u + sym] += base;
    }
}

// Coalesced warp-ordered LF construction using __match_any_sync (zero atomics).
__global__ void build_lf_kernel(const uint8_t *__restrict__ d_L,
                                uint32_t total,
                                uint32_t primary,
                                const uint32_t *__restrict__ d_block_base,
                                uint32_t *__restrict__ d_LF) {
    __shared__ uint32_t warp_off[8][256];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (uint32_t w = 0u; w < 8u; ++w) warp_off[w][tid] = 0u;
    __syncthreads();

    const uint32_t blk_start = blockIdx.x * kBlockElems;
    const uint32_t w_start = blk_start + warp * kWarpElems;
    const uint32_t w_end = min(total, w_start + kWarpElems);

    // Pass 1: per-warp symbol counts (warp-private smem row, zero contention).
    for (uint32_t pos = w_start + lane; pos < w_end; pos += 32u) {
        const bool is_prim = (pos == primary);
        const uint32_t sym = is_prim ? 256u : uint32_t(d_L[pos]);
        const uint32_t mask = __match_any_sync(__activemask(), sym);
        if (!is_prim && (mask & lane_mask) == 0u) {
            warp_off[warp][sym] += uint32_t(__popc(mask));
        }
    }
    __syncthreads();

    // Exclusive prefix sum across the 8 warps + global block base.
    {
        uint32_t acc = d_block_base[blockIdx.x * 256u + tid];
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t c = warp_off[w][tid];
            warp_off[w][tid] = acc;
            acc += c;
        }
    }
    __syncthreads();

    // Pass 2: emit exact LF[pos] in coalesced 32-element waves.
    for (uint32_t pos = w_start + lane; pos < w_end; pos += 32u) {
        const uint32_t active = __activemask();
        const bool is_prim = (pos == primary);
        const uint32_t sym = is_prim ? 256u : uint32_t(d_L[pos]);
        const uint32_t mask = __match_any_sync(active, sym);
        uint32_t base = 0u, before = 0u;
        if (is_prim) {
            d_LF[pos] = 0u;
        } else {
            before = uint32_t(__popc(mask & lane_mask));
            base = warp_off[warp][sym];
            d_LF[pos] = base + before;
        }
        __syncwarp(active);
        if (!is_prim && before == 0u) {
            warp_off[warp][sym] = base + uint32_t(__popc(mask));
        }
        __syncwarp(active);
    }
}

__global__ void mark_segments_kernel(uint32_t *__restrict__ d_LF,
                                     uint32_t step,
                                     uint32_t num_segments) {
    const uint32_t seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg < num_segments) {
        d_LF[seg * step] |= 0x80000000u;
    }
}

__global__ void survey_segments_kernel(const uint32_t *__restrict__ d_LF,
                                       uint32_t step,
                                       uint32_t num_segments,
                                       uint32_t max_steps,
                                       uint2 *__restrict__ d_surveys,
                                       uint32_t *__restrict__ d_abort) {
    const uint32_t seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= num_segments) return;
    uint32_t cur = seg * step;
    uint32_t count = 0u;
    while (count < max_steps) {
        cur = __ldcg(d_LF + cur) & 0x7fffffffu;
        ++count;
        const uint32_t nxt = __ldcg(d_LF + cur);
        if (nxt & 0x80000000u) {
            d_surveys[seg] = make_uint2(cur / step, count);
            return;
        }
    }
    atomicOr(d_abort, 1u);
}

__device__ __forceinline__ uint8_t find_symbol_smem(const uint32_t *__restrict__ C, uint32_t row) {
    uint32_t sym = (row >= C[128]) ? 128u : 0u;
    if (row >= C[sym + 64u]) sym += 64u;
    if (row >= C[sym + 32u]) sym += 32u;
    if (row >= C[sym + 16u]) sym += 16u;
    if (row >= C[sym + 8u]) sym += 8u;
    if (row >= C[sym + 4u]) sym += 4u;
    if (row >= C[sym + 2u]) sym += 2u;
    if (row >= C[sym + 1u]) sym += 1u;
    return uint8_t(sym);
}

__global__ void decode_segments_kernel(const uint32_t *__restrict__ d_LF,
                                       const uint32_t *__restrict__ d_C,
                                       const uint2 *__restrict__ d_plan, // (end_off, steps)
                                       const uint32_t *__restrict__ d_indexes,
                                       uint32_t step,
                                       uint32_t num_segments,
                                       uint32_t stride_mask,
                                       uint32_t stride_log,
                                       uint8_t *__restrict__ d_out,
                                       uint32_t *__restrict__ d_bad_ckpt) {
    __shared__ uint32_t smem_C[256];
    for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) smem_C[i] = d_C[i];
    __syncthreads();

    const uint32_t seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= num_segments) return;

    const uint2 plan = d_plan[seg];
    uint32_t out_idx = plan.x - 1u; // counts down; 0 before sentinel step
    const uint32_t steps = plan.y;
    uint32_t cur = seg * step;

    // Buffer 16-byte aligned runs in registers for coalesced uint4 stores.
    alignas(16) uint8_t buf[16];
    uint32_t buffered = 0u;
    for (uint32_t s = 0u; s < steps; ++s) {
        cur = __ldcg(d_LF + cur) & 0x7fffffffu;
        if (out_idx > 0u) {
            --out_idx;
            const uint8_t sym = find_symbol_smem(smem_C, cur);
            if ((out_idx & stride_mask) == 0u) {
                if (cur != d_indexes[out_idx >> stride_log])
                    atomicOr(d_bad_ckpt, 1u);
            }
            const uint32_t lane = out_idx & 15u;
            if (buffered == 0u && lane != 15u) {
                // Unaligned head edge at top of segment: store byte directly.
                d_out[out_idx] = sym;
            } else {
                buf[lane] = sym;
                ++buffered;
                if (lane == 0u) {
                    *reinterpret_cast<uint4 *>(d_out + out_idx) =
                        *reinterpret_cast<const uint4 *>(buf);
                    buffered = 0u;
                }
            }
        } else {
            if (cur != 0u) atomicOr(d_bad_ckpt, 1u);
        }
    }
    // Flush any remaining tail edge (< 16 bytes) at bottom of segment.
    for (uint32_t k = 0u; k < buffered; ++k) {
        const uint32_t pos = out_idx + k;
        d_out[pos] = buf[pos & 15u];
    }
}

struct UnbwtDecoder {
    cudaStream_t stream = nullptr;
    uint8_t *d_L = nullptr;
    uint32_t *d_LF = nullptr;
    uint8_t *d_out = nullptr;
    uint32_t *d_block_hist = nullptr;
    uint32_t *d_C = nullptr;
    uint2 *d_surveys = nullptr;
    uint2 *d_plan = nullptr;
    uint32_t *d_indexes = nullptr;
    uint32_t *d_flags = nullptr; // [0]=abort, [1]=bad_ckpt
    uint2 *h_surveys = nullptr;
    uint2 *h_plan = nullptr;
    uint32_t *h_flags = nullptr;
    size_t cap_n = 0;
    size_t cap_blocks = 0;
    bool meta_ready = false;

    ~UnbwtDecoder() { release(); }

    void release() noexcept {
        if (d_L) { cudaFree(d_L); d_L = nullptr; }
        if (d_LF) { cudaFree(d_LF); d_LF = nullptr; }
        if (d_out) { cudaFree(d_out); d_out = nullptr; }
        if (d_block_hist) { cudaFree(d_block_hist); d_block_hist = nullptr; }
        if (d_C) { cudaFree(d_C); d_C = nullptr; }
        if (d_surveys) { cudaFree(d_surveys); d_surveys = nullptr; }
        if (d_plan) { cudaFree(d_plan); d_plan = nullptr; }
        if (d_indexes) { cudaFree(d_indexes); d_indexes = nullptr; }
        if (d_flags) { cudaFree(d_flags); d_flags = nullptr; }
        if (h_surveys) { cudaFreeHost(h_surveys); h_surveys = nullptr; }
        if (h_plan) { cudaFreeHost(h_plan); h_plan = nullptr; }
        if (h_flags) { cudaFreeHost(h_flags); h_flags = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        cap_n = 0;
        cap_blocks = 0;
        meta_ready = false;
    }

    fg_status trim() noexcept {
        release();
        return FG_OK;
    }

    bool ensure(size_t n) {
        const size_t total = n + 1u;
        const size_t aligned_out = (n + 15u) & ~size_t(15u);
        const size_t blocks = (total + kBlockElems - 1u) / kBlockElems;
        const uint64_t need_vram = uint64_t(total) + uint64_t(total) * 4ULL +
                                   uint64_t(aligned_out) + uint64_t(blocks) * 256ULL * 4ULL +
                                   (1ULL << 20);
        if (const uint64_t lim = fg_get_vram_limit(); lim > 0u && need_vram > lim)
            return false;
        size_t free_b = 0, total_b = 0;
        if (n > cap_n) {
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            const uint64_t cur_vram = uint64_t(cap_n + 1u) * 6ULL + uint64_t(cap_blocks) * 1024ULL;
            if (free_b + cur_vram < need_vram + (256ULL << 20)) return false;
        }
        if (!stream) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        if (!meta_ready) {
            if (cudaMalloc(&d_C, 257u * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_surveys, kNumSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMalloc(&d_plan, kNumSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMalloc(&d_indexes, 256u * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_flags, 2u * sizeof(uint32_t)) != cudaSuccess ||
                cudaMallocHost(&h_surveys, kNumSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMallocHost(&h_plan, kNumSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMallocHost(&h_flags, 2u * sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                release();
                return false;
            }
            meta_ready = true;
        }
        if (n > cap_n) {
            if (d_L) { cudaFree(d_L); d_L = nullptr; }
            if (d_LF) { cudaFree(d_LF); d_LF = nullptr; }
            if (d_out) { cudaFree(d_out); d_out = nullptr; }
            if (d_block_hist) { cudaFree(d_block_hist); d_block_hist = nullptr; }
            cap_n = 0;
            cap_blocks = 0;
            if (cudaMalloc(&d_L, total) != cudaSuccess ||
                cudaMalloc(&d_LF, total * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_out, aligned_out) != cudaSuccess ||
                cudaMalloc(&d_block_hist, blocks * 256u * sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                release();
                return false;
            }
            cap_n = n;
            cap_blocks = blocks;
        }
        return true;
    }

    // Returns FG_OK on verified GPU restore, FG_BAD_DATA if archive checkpoints
    // failed verification, or FG_UNSUPPORTED to fall back cleanly to CPU.
    fg_status inverse_bwt(const byte *transformed, byte *output, unsigned size,
                          const unsigned *indexes, unsigned stride) {
        if (size < (8u << 20) || !stride || (stride & (stride - 1u)) != 0u)
            return FG_UNSUPPORTED;
        const unsigned count = 1u + (size - 1u) / stride;
        if (count > 255u) return FG_UNSUPPORTED;
        for (unsigned i = 0; i < count; ++i)
            if (indexes[i] == 0u || indexes[i] > size) return FG_BAD_DATA;
        const uint32_t primary = indexes[0];
        if (!ensure(size)) return FG_UNSUPPORTED;

        const uint32_t total = size + 1u;
        const uint32_t num_blocks = (total + kBlockElems - 1u) / kBlockElems;
        const uint32_t num_seg = kNumSegments;
        const uint32_t step = total / num_seg;
        if (step < 64u) return FG_UNSUPPORTED;

        // 1. Upload T split around sentinel at primary + zero flags + upload checkpoints.
        cudaError_t err = cudaMemcpyAsync(d_L, transformed, primary, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess)
            err = cudaMemsetAsync(d_L + primary, 0, 1, stream);
        if (err == cudaSuccess && primary < size)
            err = cudaMemcpyAsync(d_L + primary + 1u, transformed + primary,
                                  size - primary, cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess)
            err = cudaMemsetAsync(d_flags, 0, 2u * sizeof(uint32_t), stream);
        if (err == cudaSuccess)
            err = cudaMemcpyAsync(d_indexes, indexes, count * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            cudaGetLastError();
            return FG_UNSUPPORTED;
        }

        // 2. Build exact LF mapping in VRAM.
        hist_blocks_kernel<<<num_blocks, 256, 0, stream>>>(d_L, total, primary, d_block_hist);
        scan_hist_kernel<<<1, 256, 0, stream>>>(d_block_hist, num_blocks, d_C);
        build_lf_kernel<<<num_blocks, 256, 0, stream>>>(d_L, total, primary, d_block_hist, d_LF);

        // 3. Mark segments and run cycle-bounded survey.
        const uint32_t max_steps = std::min(total, 16u * step + 65536u);
        mark_segments_kernel<<<(num_seg + 255u) / 256u, 256, 0, stream>>>(d_LF, step, num_seg);
        survey_segments_kernel<<<(num_seg + 127u) / 128u, 128, 0, stream>>>(
            d_LF, step, num_seg, max_steps, d_surveys, d_flags);

        err = cudaMemcpyAsync(h_surveys, d_surveys, num_seg * sizeof(uint2),
                              cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess)
            err = cudaMemcpyAsync(h_flags, d_flags, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            cudaGetLastError();
            return FG_UNSUPPORTED;
        }
        if (h_flags[0] != 0u) {
            // Bounded walk exceeded max_steps (disconnected cycle or rare long gap).
            // Fall back to CPU which cleanly resolves valid gaps or returns FG_BAD_DATA.
            return FG_UNSUPPORTED;
        }

        // 4. Rank segments on host and verify exact single-cycle completeness.
        uint32_t seg = 0u;
        uint32_t rem = total;
        for (uint32_t i = 0u; i < num_seg; ++i) {
            if (seg >= num_seg) return FG_UNSUPPORTED;
            const uint32_t next_seg = h_surveys[seg].x;
            const uint32_t len = h_surveys[seg].y;
            if (!len || len > rem) return FG_UNSUPPORTED;
            h_plan[seg] = make_uint2(rem, len);
            rem -= len;
            seg = next_seg;
        }
        if (seg != 0u || rem != 0u) {
            // Multiple cycles or malformed permutation: let CPU return exact FG_BAD_DATA.
            return FG_UNSUPPORTED;
        }

        // 5. Decode all segments in parallel with exact checkpoint verification.
        uint32_t stride_log = 0u;
        while ((1u << stride_log) < stride) ++stride_log;
        err = cudaMemcpyAsync(d_plan, h_plan, num_seg * sizeof(uint2),
                              cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            cudaGetLastError();
            return FG_UNSUPPORTED;
        }
        decode_segments_kernel<<<(num_seg + 127u) / 128u, 128, 0, stream>>>(
            d_LF, d_C, d_plan, d_indexes, step, num_seg, stride - 1u, stride_log,
            d_out, d_flags + 1);
        err = cudaMemcpyAsync(output, d_out, size, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess)
            err = cudaMemcpyAsync(h_flags + 1, d_flags + 1, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            cudaGetLastError();
            return FG_UNSUPPORTED;
        }
        return h_flags[1] == 0u ? FG_OK : FG_BAD_DATA;
    }
};

} // namespace fg::fbw_decode
