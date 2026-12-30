#pragma once
// Cycle-safe, checkpoint-verifying GPU inverse BWT for FBW archives.
// Requires SM 75+ (__match_any_sync). Uses ~6.2 * n bytes VRAM (respecting
// fg_get_vram_limit() across retained decoder workspaces), bounds segment
// walks to prevent GPU hangs on malformed inputs, verifies single-cycle
// completeness with per-segment visitation tracking, and checks every
// auxiliary FBW checkpoint for 100% validation parity with CPU restore.

#include "internal.h"
#include "parallelism.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace fg::fbw_decode {

constexpr uint32_t kBlockElems = 32768u;
constexpr uint32_t kWarpElems = 4096u; // 8 warps * 4096 = 32768
constexpr uint32_t kMaxSegments = 262144u;
constexpr uint32_t kHintEntries = 4096u;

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
// Uses uniform full-warp iterations (0xffffffffu mask) and explicit __syncwarp
// barriers before/after shared counter updates for strict SM 75-120 ITS safety.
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

    // Pass 1: per-warp symbol counts (uniform warp loop).
    for (uint32_t w_pos = w_start; w_pos < w_end; w_pos += 32u) {
        const uint32_t pos = w_pos + lane;
        const bool is_sym = (pos < w_end) && (pos != primary);
        // Inactive/primary lanes use unique keys >= 256 so they never collide.
        const uint32_t key = is_sym ? uint32_t(d_L[pos]) : (256u + lane);
        const uint32_t mask = __match_any_sync(0xffffffffu, key);
        const uint32_t base = is_sym ? warp_off[warp][key] : 0u;
        __syncwarp(0xffffffffu);
        if (is_sym && (mask & lane_mask) == 0u) {
            warp_off[warp][key] = base + uint32_t(__popc(mask));
        }
        __syncwarp(0xffffffffu);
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

    // Pass 2: emit exact LF[pos] in coalesced 32-element waves (uniform warp loop).
    for (uint32_t w_pos = w_start; w_pos < w_end; w_pos += 32u) {
        const uint32_t pos = w_pos + lane;
        const bool valid = (pos < w_end);
        const bool is_prim = valid && (pos == primary);
        const bool is_sym = valid && !is_prim;
        const uint32_t key = is_sym ? uint32_t(d_L[pos]) : (256u + lane);
        const uint32_t mask = __match_any_sync(0xffffffffu, key);
        uint32_t base = 0u, before = 0u;
        if (is_prim) {
            d_LF[pos] = 0u;
        } else if (is_sym) {
            before = uint32_t(__popc(mask & lane_mask));
            base = warp_off[warp][key];
            d_LF[pos] = base + before;
        }
        __syncwarp(0xffffffffu);
        if (is_sym && before == 0u) {
            warp_off[warp][key] = base + uint32_t(__popc(mask));
        }
        __syncwarp(0xffffffffu);
    }
}

__global__ void survey_segments_kernel(const uint32_t *__restrict__ d_LF,
                                       uint32_t total,
                                       uint32_t step_log,
                                       uint32_t step_mask,
                                       uint32_t num_segments,
                                       uint32_t max_steps,
                                       uint2 *__restrict__ d_surveys,
                                       uint32_t *__restrict__ d_abort) {
    const uint32_t seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= num_segments) return;
    uint32_t cur = seg << step_log;
    uint32_t count = 0u;
    while (count < max_steps) {
        cur = __ldcg(d_LF + cur);
        if (cur >= total) {
            atomicOr(d_abort, 1u);
            return;
        }
        ++count;
        if ((cur & step_mask) == 0u) {
            const uint32_t next_seg = cur >> step_log;
            if (next_seg >= num_segments) {
                atomicOr(d_abort, 1u);
                return;
            }
            d_surveys[seg] = make_uint2(next_seg, count);
            return;
        }
    }
    atomicOr(d_abort, 1u);
}

__device__ __forceinline__ uint8_t find_symbol_hint(const uint32_t *__restrict__ C,
                                                    const uint16_t *__restrict__ hints,
                                                    uint32_t shift, uint32_t row) {
    const uint32_t h = hints[row >> shift];
    uint32_t sym = h & 255u;
    if (h >= 256u) {
        while (row >= C[sym + 1u]) ++sym;
    }
    return uint8_t(sym);
}

__device__ __forceinline__ uint32_t pack_le4(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__global__ void decode_segments_kernel(const uint32_t *__restrict__ d_LF,
                                       const uint32_t *__restrict__ d_C,
                                       const uint2 *__restrict__ d_plan, // (end_off, steps)
                                       const uint32_t *__restrict__ d_indexes,
                                       uint32_t total,
                                       uint32_t out_size,
                                       uint32_t num_cp,
                                       uint32_t step_log,
                                       uint32_t num_segments,
                                       uint32_t stride_mask,
                                       uint32_t stride_log,
                                       uint32_t hint_shift,
                                       uint8_t *__restrict__ d_out,
                                       uint32_t *__restrict__ d_bad_ckpt) {
    __shared__ uint32_t smem_C[257];
    __shared__ uint16_t smem_hints[kHintEntries + 1u];
    for (uint32_t i = threadIdx.x; i < 257u; i += blockDim.x) smem_C[i] = d_C[i];
    __syncthreads();
    const uint32_t max_h = total >> hint_shift;
    for (uint32_t i = threadIdx.x; i <= max_h; i += blockDim.x) {
        const uint32_t start = i << hint_shift;
        const uint32_t first = start > 1u ? start : 1u;
        const uint32_t last_raw = start + ((1u << hint_shift) - 1u);
        const uint32_t last = last_raw < out_size ? last_raw : out_size;
        uint32_t sym = (first >= smem_C[128]) ? 128u : 0u;
        if (first >= smem_C[sym + 64u]) sym += 64u;
        if (first >= smem_C[sym + 32u]) sym += 32u;
        if (first >= smem_C[sym + 16u]) sym += 16u;
        if (first >= smem_C[sym + 8u]) sym += 8u;
        if (first >= smem_C[sym + 4u]) sym += 4u;
        if (first >= smem_C[sym + 2u]) sym += 2u;
        if (first >= smem_C[sym + 1u]) sym += 1u;
        smem_hints[i] = uint16_t(sym | (last >= smem_C[sym + 1u] ? 256u : 0u));
    }
    __syncthreads();

    const uint32_t seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= num_segments) return;

    const uint2 plan = d_plan[seg];
    if (plan.x == 0u || plan.x > total || plan.y == 0u || plan.y > plan.x) {
        atomicOr(d_bad_ckpt, 1u);
        return;
    }
    uint32_t out_idx = plan.x - 1u; // counts down; 0 before sentinel step
    const uint32_t steps = plan.y;
    uint32_t cur = seg << step_log;

    // Buffer 16-byte aligned runs in registers for coalesced uint4 stores.
    uint8_t buf[16];
    uint32_t buffered = 0u;
    for (uint32_t s = 0u; s < steps; ++s) {
        cur = __ldcg(d_LF + cur);
        if (cur >= total) {
            atomicOr(d_bad_ckpt, 1u);
            return;
        }
        if (out_idx > 0u) {
            --out_idx;
            if (out_idx >= out_size) {
                atomicOr(d_bad_ckpt, 1u);
                return;
            }
            const uint8_t sym = find_symbol_hint(smem_C, smem_hints, hint_shift, cur);
            if ((out_idx & stride_mask) == 0u) {
                const uint32_t cp_idx = out_idx >> stride_log;
                if (cp_idx >= num_cp || cur != d_indexes[cp_idx])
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
                    const uint4 word = make_uint4(pack_le4(buf + 0), pack_le4(buf + 4),
                                                  pack_le4(buf + 8), pack_le4(buf + 12));
                    *reinterpret_cast<uint4 *>(d_out + out_idx) = word;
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
        if (pos < out_size) d_out[pos] = buf[pos & 15u];
    }
}

struct UnbwtDecoder {
    cudaStream_t stream = nullptr;
    uint8_t *d_L = nullptr; // also reused as d_out after build_lf_kernel completes
    uint32_t *d_LF = nullptr;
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
    size_t retained_vram = 0;
    bool meta_ready = false;

    ~UnbwtDecoder() { release(); }

    size_t device_bytes() const noexcept { return retained_vram; }

    void release() noexcept {
        if (stream) (void)cudaStreamSynchronize(stream);
        if (d_L) { cudaFree(d_L); d_L = nullptr; }
        if (d_LF) { cudaFree(d_LF); d_LF = nullptr; }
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
        retained_vram = 0;
        meta_ready = false;
    }

    fg_status trim() noexcept {
        release();
        return FG_OK;
    }

    // Quiesce the stream before returning on any asynchronous error so CPU
    // fallback can never race an in-flight kernel or D2H write into output.
    fg_status fail_after_async(bool wrote_caller_output) noexcept {
        cudaGetLastError();
        if (stream) {
            const cudaError_t sync_err = cudaStreamSynchronize(stream);
            if (sync_err != cudaSuccess) {
                cudaGetLastError();
                return FG_GPU_ERROR;
            }
        }
        return wrote_caller_output ? FG_GPU_ERROR : FG_UNSUPPORTED;
    }

    bool ensure(size_t n, size_t other_vram_bytes) {
        const size_t total = n + 1u;
        const size_t aligned_out = (n + 15u) & ~size_t(15u);
        const size_t io_bytes = std::max(total, aligned_out);
        const size_t blocks = (total + kBlockElems - 1u) / kBlockElems;
        const size_t meta_vram = 257u * sizeof(uint32_t) +
                                 2u * kMaxSegments * sizeof(uint2) +
                                 256u * sizeof(uint32_t) + 2u * sizeof(uint32_t);
        const uint64_t need_vram = uint64_t(io_bytes) + uint64_t(total) * 4ULL +
                                   uint64_t(blocks) * 256ULL * 4ULL +
                                   uint64_t(meta_vram);
        const uint64_t lim = fg_get_vram_limit();
        // If caller lowered fg_set_vram_limit() below an oversized retained
        // workspace, release the oversized buffers before checking the budget.
        if (lim > 0u && retained_vram > 0u && uint64_t(other_vram_bytes) + uint64_t(retained_vram) > lim) {
            release();
        }
        if (lim > 0u && (uint64_t(other_vram_bytes) > lim || need_vram > lim - uint64_t(other_vram_bytes)))
            return false;
        size_t free_b = 0, total_b = 0;
        if (n > cap_n) {
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (free_b + retained_vram < need_vram + (256ULL << 20)) return false;
        }
        if (!stream) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        if (!meta_ready) {
            if (cudaMalloc(&d_C, 257u * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_surveys, kMaxSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMalloc(&d_plan, kMaxSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMalloc(&d_indexes, 256u * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_flags, 2u * sizeof(uint32_t)) != cudaSuccess ||
                cudaMallocHost(&h_surveys, kMaxSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMallocHost(&h_plan, kMaxSegments * sizeof(uint2)) != cudaSuccess ||
                cudaMallocHost(&h_flags, 2u * sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                release();
                return false;
            }
            meta_ready = true;
            retained_vram = meta_vram;
        }
        if (n > cap_n) {
            if (d_L) { cudaFree(d_L); d_L = nullptr; }
            if (d_LF) { cudaFree(d_LF); d_LF = nullptr; }
            if (d_block_hist) { cudaFree(d_block_hist); d_block_hist = nullptr; }
            cap_n = 0;
            cap_blocks = 0;
            retained_vram = meta_vram;
            if (cudaMalloc(&d_L, io_bytes) != cudaSuccess ||
                cudaMalloc(&d_LF, total * sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_block_hist, blocks * 256u * sizeof(uint32_t)) != cudaSuccess) {
                cudaGetLastError();
                release();
                return false;
            }
            cap_n = n;
            cap_blocks = blocks;
            retained_vram = size_t(need_vram);
        }
        return true;
    }

    // Returns FG_OK on verified GPU restore, FG_BAD_DATA if archive cycle or
    // checkpoints failed verification, FG_GPU_ERROR if device quiescence failed,
    // or FG_UNSUPPORTED to fall back cleanly to CPU.
    fg_status inverse_bwt(const byte *transformed, byte *output, unsigned size,
                          const unsigned *indexes, unsigned stride,
                          size_t other_vram_bytes = 0) {
        if (size < (8u << 20) || !stride || (stride & (stride - 1u)) != 0u)
            return FG_UNSUPPORTED;
        const unsigned count = 1u + (size - 1u) / stride;
        if (count > 255u) return FG_UNSUPPORTED;
        for (unsigned i = 0; i < count; ++i)
            if (indexes[i] == 0u || indexes[i] > size) return FG_BAD_DATA;
        const uint32_t primary = indexes[0];
        const bool prof = std::getenv("FG_UNBWT_PROFILE") != nullptr;
        const auto t_start = std::chrono::steady_clock::now();
        if (!ensure(size, other_vram_bytes)) return FG_UNSUPPORTED;
        const auto t_ens = std::chrono::steady_clock::now();

        const uint32_t total = size + 1u;
        const uint32_t num_blocks = (total + kBlockElems - 1u) / kBlockElems;
        uint32_t step_log = 6u;
        while ((((total - 1u) >> step_log) + 1u) > kMaxSegments) ++step_log;
        const uint32_t step = 1u << step_log;
        const uint32_t step_mask = step - 1u;
        const uint32_t num_seg = ((total - 1u) >> step_log) + 1u;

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
        if (err != cudaSuccess) return fail_after_async(false);
        std::chrono::steady_clock::time_point t_h2d{}, t_lf{}, t_surv{}, t_rank{}, t_dec{};
        if (prof) { cudaStreamSynchronize(stream); t_h2d = std::chrono::steady_clock::now(); }

        // 2. Build exact LF mapping in VRAM.
        hist_blocks_kernel<<<num_blocks, 256, 0, stream>>>(d_L, total, primary, d_block_hist);
        if (cudaGetLastError() != cudaSuccess) return fail_after_async(false);
        scan_hist_kernel<<<1, 256, 0, stream>>>(d_block_hist, num_blocks, d_C);
        if (cudaGetLastError() != cudaSuccess) return fail_after_async(false);
        build_lf_kernel<<<num_blocks, 256, 0, stream>>>(d_L, total, primary, d_block_hist, d_LF);
        if (cudaGetLastError() != cudaSuccess) return fail_after_async(false);
        if (prof) { cudaStreamSynchronize(stream); t_lf = std::chrono::steady_clock::now(); }

        // 3. Cycle-bounded survey using power-of-two segment boundaries.
        const uint32_t max_steps = std::min(total, 64u * step + 65536u);
        survey_segments_kernel<<<(num_seg + 255u) / 256u, 256, 0, stream>>>(
            d_LF, total, step_log, step_mask, num_seg, max_steps, d_surveys, d_flags);
        if (cudaGetLastError() != cudaSuccess) return fail_after_async(false);

        err = cudaMemcpyAsync(h_surveys, d_surveys, num_seg * sizeof(uint2),
                              cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess)
            err = cudaMemcpyAsync(h_flags, d_flags, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_after_async(false);
        if (prof) t_surv = std::chrono::steady_clock::now();
        if (h_flags[0] != 0u) {
            // Bounded walk exceeded max_steps (disconnected cycle or rare long gap).
            // Fall back to CPU which cleanly resolves valid gaps or returns FG_BAD_DATA.
            return FG_UNSUPPORTED;
        }

        // 4. Rank segments on host and prove exact single-cycle completeness:
        //    every segment [0, num_seg) must be visited exactly once, returning
        //    to segment 0 after consuming exactly `total` rows.
        std::vector<uint8_t> visited(num_seg, 0u);
        uint32_t seg = 0u;
        uint32_t rem = total;
        for (uint32_t i = 0u; i < num_seg; ++i) {
            if (seg >= num_seg || visited[seg]) return FG_BAD_DATA;
            visited[seg] = 1u;
            const uint32_t next_seg = h_surveys[seg].x;
            const uint32_t len = h_surveys[seg].y;
            if (!len || len > rem) return FG_BAD_DATA;
            h_plan[seg] = make_uint2(rem, len);
            rem -= len;
            seg = next_seg;
        }
        if (seg != 0u || rem != 0u) return FG_BAD_DATA;
        if (prof) t_rank = std::chrono::steady_clock::now();

        // 5. Decode all segments in parallel directly into d_L (reused as d_out)
        //    with exact checkpoint verification.
        uint32_t stride_log = 0u;
        while ((1u << stride_log) < stride) ++stride_log;
        uint32_t hint_shift = 0u;
        while ((total >> hint_shift) >= kHintEntries) ++hint_shift;
        err = cudaMemcpyAsync(d_plan, h_plan, num_seg * sizeof(uint2),
                              cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return fail_after_async(false);
        decode_segments_kernel<<<(num_seg + 255u) / 256u, 256, 0, stream>>>(
            d_LF, d_C, d_plan, d_indexes, total, size, count, step_log, num_seg,
            stride - 1u, stride_log, hint_shift, d_L, d_flags + 1);
        if (cudaGetLastError() != cudaSuccess) return fail_after_async(false);
        if (prof) { cudaStreamSynchronize(stream); t_dec = std::chrono::steady_clock::now(); }
        err = cudaMemcpyAsync(output, d_L, size, cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess)
            err = cudaMemcpyAsync(h_flags + 1, d_flags + 1, sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return fail_after_async(true);
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_after_async(true);
        if (prof) {
            const auto t_d2h = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                "[unbwt] n=%u seg=%u ensure=%.1f h2d=%.1f lf=%.1f survey=%.1f rank=%.1f dec=%.1f d2h=%.1f total=%.1f ms\n",
                size, num_seg, ms(t_start, t_ens), ms(t_ens, t_h2d), ms(t_h2d, t_lf),
                ms(t_lf, t_surv), ms(t_surv, t_rank), ms(t_rank, t_dec), ms(t_dec, t_d2h),
                ms(t_start, t_d2h));
        }
        return h_flags[1] == 0u ? FG_OK : FG_BAD_DATA;
    }
};

} // namespace fg::fbw_decode
