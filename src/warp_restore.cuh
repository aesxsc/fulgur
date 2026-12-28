#pragma once
#include "internal.h"
#include "adler32.h"
#include <cuda_runtime.h>
#include <cstring>

namespace fg::warp_decode {
constexpr unsigned mask = ~0u;
struct Span {
    unsigned offset, packed, start, raw, checksum;
};

__host__ __device__ unsigned word(const byte *p) {
    return unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16 | unsigned(p[3]) << 24;
}

__device__ unsigned scan(unsigned x, unsigned lane) {
    for (unsigned i = 1; i < 32; i *= 2) {
        unsigned y = __shfl_up_sync(mask, x, i);
        if (lane >= i) x += y;
    }
    return x;
}

// Frequency varints fit in two bytes. Consume a warp of bytes at a time,
// consuming the extra byte when lane 31 starts a two-byte value.
__device__ bool entropy(const byte *p, unsigned size, byte *out, unsigned raw, unsigned *table) {
    const unsigned lane = threadIdx.x % 32;
    if (size < 354) return false;
    const byte *endp = p + size;
    unsigned expected = p[0] + p[1] * 256u;
    if (expected <= size || expected > raw) return false;
    p += 2;
    unsigned symbol = 0, total = 0;
    while (symbol < 256) {
        if (endp - p < 33) return false;
        unsigned v = p[lane], next = p[lane + 1];
        unsigned starts = ~(__ballot_sync(mask, v >= 128) << 1);
        unsigned index = symbol + __popc(starts & ((1u << lane) - 1));
        bool active = index < 256 && (starts >> lane & 1);
        unsigned f = v < 128 ? v : (v & 127) + (next << 7);
        if (__any_sync(mask, active && v >= 128 && (!next || next >= 128))) return false;
        if (!active) f = 0;
        unsigned high = total + scan(f, lane);
        total = __shfl_sync(mask, high, 31);
        if (total > ans_scale) return false;
        for (unsigned i = 0; i < f; ++i)
            table[high - f + i] = index | (f << 8) | (i << 19);
        unsigned used = __ballot_sync(mask, active);
        unsigned last = 31 - __clz(used);
        p += last + 1 + (__shfl_sync(mask, v, last) >= 128);
        symbol += __popc(used);
    }
    __syncwarp();
    if (total != ans_scale || endp - p < 32) return false;
    unsigned count = lane < 16 ? p[2 * lane] + p[2 * lane + 1] * 256u : 0;
    unsigned high = scan(count, lane);
    p += 32;
    if (__shfl_sync(mask, high, 31) != unsigned(endp - p) ||
        __any_sync(mask, lane < 16 && count < 4)) return false;
    if (lane >= 16) return true;
    endp = p + high;
    p = endp - count;
    unsigned state = word(p);
    if (state < ans_lower || state >= (ans_lower << 8)) return false;
    p += 4;
    for (unsigned i = lane * expected / 16; i < (lane + 1) * expected / 16; ++i) {
        unsigned e = table[state & (ans_scale - 1)];
        out[i] = byte(e);
        state = ((e >> 8) & 2047) * (state >> ans_bits) + (e >> 19);
        while (state < ans_lower) {
            if (p == endp) return false;
            state = (state << 8) | *p++;
        }
    }
    return p == endp && state == ans_lower;
}

__device__ unsigned field(const byte *&p, const byte *limit) {
    if (p == limit) return ~0u;
    unsigned v = *p++;
    if (v < 128) return v;
    if (p == limit || !*p || *p >= 128) return ~0u;
    return (v & 127) + 128u * *p++;
}

__device__ bool expand(const byte *p, unsigned size, byte *out, unsigned raw) {
    unsigned lane = threadIdx.x % 32;
    if (size == raw) {
        for (unsigned i = lane; i < size; i += 32) out[i] = p[i];
        return true;
    }
    const byte *limit = p + size;
    unsigned pos = 0;
    while (pos < raw) {
        unsigned lit = field(p, limit);
        if (lit > raw - pos || lit > unsigned(limit - p)) return false;
        for (unsigned i = lane; i < lit; i += 32) out[pos + i] = p[i];
        pos += lit;
        p += lit;
        if (pos == raw) break;
        unsigned length = field(p, limit);
        unsigned distance = field(p, limit);
        if (!distance || distance > pos || length > raw - pos || length + 4 > raw - pos) return false;
        length += 4;
        __syncwarp();
        for (unsigned i = lane; i < length; i += 32)
            out[pos + i] = out[pos - distance + (length <= distance ? i : i % distance)];
        pos += length;
    }
    return p == limit;
}

__global__ void restore(const byte *archive, const Span *spans, unsigned rows,
                        byte *scratch, byte *output, unsigned *error) {
    unsigned id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (id >= rows) return;
    unsigned lane = threadIdx.x % 32;
    Span s = spans[id];
    const byte *p = archive + s.offset;
    unsigned n = s.packed;
    __shared__ unsigned tables[4][ans_scale];
    if (n & entropy_flag) {
        byte *tmp = scratch + s.start;
        bool ok = entropy(p, n ^ entropy_flag, tmp, s.raw, tables[threadIdx.x / 32]);
        if (!__all_sync(mask, ok)) {
            if (!lane) atomicExch(error, 1u);
            return;
        }
        __syncwarp();
        n = p[0] + 256u * p[1];
        p = tmp;
    }
    byte *out = output + s.start;
    if (!expand(p, n, out, s.raw)) {
        if (!lane) atomicExch(error, 2u);
        return;
    }
    __syncwarp();
    unsigned a = 0, b = 0;
    for (unsigned i = lane; i < s.raw; i += 32) {
        unsigned v = out[i];
        a += v;
        b += (s.raw - i) * v;
    }
    a = scan(a, lane);
    b = scan(b % 65521, lane);
    if (lane == 31 && (((a + 1) % 65521) | (((b + s.raw) % 65521) << 16)) != s.checksum)
        atomicExch(error, 3u);
}

inline fg_status gpu_status(cudaError_t e) {
    if (e == cudaSuccess) return FG_OK;
    const fg_status res = e == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
    fg::set_last_error_detail(res, 0, int(e), "CUDA error %d (%s): %s", int(e),
                              cudaGetErrorName(e), cudaGetErrorString(e));
    return res;
}

// Only independent v7 records with no flags other than entropy. Everything
// else, including ambiguous errors, goes through the portable parser.
inline bool eligible_records(const byte *data, size_t size, size_t capacity, size_t &total) {
    size_t coded = 0;
    total = 0;
    while (size > record) {
        unsigned raw = word(data), field = word(data + 4), packed = field & ~entropy_flag;
        if (!raw || raw > max_tile || raw > capacity - total || !packed ||
            packed > raw || packed > size - record) return false;
        if (field & entropy_flag) {
            if (packed == raw) return false;
            coded += raw;
        }
        total += raw;
        data += record + packed;
        size -= record + packed;
    }
    return size == 0 &&
           total >= (512u << 10) && coded >= total / 4;
}

inline bool eligible(const byte *data, size_t size, size_t capacity, size_t &total) {
    return size >= sizeof(magic) + record && !std::memcmp(data, magic, sizeof(magic)) &&
           !std::memcmp(data + size - record, fg::end, record) &&
           eligible_records(data + sizeof(magic), size - sizeof(magic) - record, capacity, total);
}

class Decoder : public StreamAccelerator {
    struct Slot {
        static constexpr unsigned records = 1024;
        static constexpr size_t align256(size_t x) { return (x + 255u) & ~size_t(255u); }
        cudaStream_t stream{};
        byte *d_arena{};
        byte *input{}, *output{}, *scratch{};
        Span *meta{};
        unsigned *error{};
        byte *h_meta{};
        Span *rows{};
        unsigned *status{};
        byte *h_staging{};
        size_t h_staging_bytes = 0;
        bool h_staging_pinned = false;
        bool h_staging_registered = false;
        byte *host{}, *restored{};
        size_t positions[records];
        unsigned count = 0;
        bool pending = false;

        ~Slot() {
            if (stream) cudaStreamSynchronize(stream);
            trim();
            if (stream) cudaStreamDestroy(stream);
        }

        void trim() {
            if (d_arena) cudaFree(d_arena);
            if (h_meta) std::free(h_meta);
            if (h_staging) {
                if (h_staging_registered) {
                    if (cudaHostUnregister(h_staging) == cudaSuccess) fg::free_page_aligned(h_staging);
                    else cudaGetLastError();
                } else if (h_staging_pinned) {
                    cudaFreeHost(h_staging);
                } else {
                    fg::free_page_aligned(h_staging);
                }
            }
            d_arena = input = output = scratch = nullptr;
            meta = nullptr;
            error = nullptr;
            h_meta = h_staging = host = restored = nullptr;
            h_staging_bytes = 0;
            h_staging_pinned = h_staging_registered = false;
            rows = nullptr;
            status = nullptr;
            pending = false;
            count = 0;
        }

        cudaError_t init_device() {
            if (d_arena) return cudaSuccess;
            cudaError_t e;
            if (!stream && (e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) != cudaSuccess)
                return e;
            const size_t off_in = 0;
            const size_t off_out = align256(off_in + batch);
            const size_t off_scr = align256(off_out + batch);
            const size_t off_meta = align256(off_scr + batch);
            const size_t off_err = align256(off_meta + records * sizeof(Span));
            const size_t total = off_err + sizeof(unsigned);
            if ((e = cudaMalloc(&d_arena, total)) != cudaSuccess) return e;
            const size_t h_off_err = align256(records * sizeof(Span));
            const size_t h_total = h_off_err + sizeof(unsigned);
            h_meta = static_cast<byte *>(std::malloc(h_total));
            if (!h_meta) {
                cudaFree(d_arena);
                d_arena = nullptr;
                return cudaErrorMemoryAllocation;
            }
            input = d_arena + off_in;
            output = d_arena + off_out;
            scratch = d_arena + off_scr;
            meta = reinterpret_cast<Span *>(d_arena + off_meta);
            error = reinterpret_cast<unsigned *>(d_arena + off_err);
            rows = reinterpret_cast<Span *>(h_meta);
            status = reinterpret_cast<unsigned *>(h_meta + h_off_err);
            return cudaSuccess;
        }

        cudaError_t ensure_staging(bool want_pinned) {
            if (!h_staging) {
                const size_t total = 2u * size_t(batch);
                h_staging = static_cast<byte *>(fg::alloc_page_aligned(total));
                if (!h_staging) return cudaErrorMemoryAllocation;
                h_staging_bytes = total;
                host = h_staging;
                restored = h_staging + batch;
            }
            if (want_pinned && !h_staging_pinned && !h_staging_registered) {
                if (cudaHostRegister(h_staging, h_staging_bytes, cudaHostRegisterDefault) == cudaSuccess) {
                    h_staging_registered = true;
                } else {
                    cudaGetLastError();
#ifdef _WIN32
                    byte *pinned = nullptr;
                    if (cudaMallocHost(&pinned, h_staging_bytes) == cudaSuccess) {
                        fg::free_page_aligned(h_staging);
                        h_staging = pinned;
                        h_staging_pinned = true;
                        host = h_staging;
                        restored = h_staging + batch;
                    } else {
                        cudaGetLastError();
                    }
#endif
                }
            }
            return cudaSuccess;
        }

        fg_status submit(unsigned packed, unsigned bytes, const byte *src = nullptr, byte *dst = nullptr) {
            if (!count) return FG_OK;
            pending = true;
            cudaError_t e;
            if ((e = cudaMemcpyAsync(input, src ? src : host, packed, cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
                (e = cudaMemcpyAsync(meta, rows, count * sizeof(Span), cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
                (e = cudaMemsetAsync(error, 0, sizeof(unsigned), stream)) != cudaSuccess) return gpu_status(e);
            restore<<<(count+3)/4, 128, 0, stream>>>(input, meta, count, scratch, output, error);
            if ((e = cudaGetLastError()) != cudaSuccess ||
                (e = cudaMemcpyAsync(status, error, sizeof(unsigned), cudaMemcpyDeviceToHost, stream)) != cudaSuccess)
                return gpu_status(e);
            if (dst) {
                // Never expose incomplete device output on malformed input.
                if (cudaStreamSynchronize(stream) != cudaSuccess) return FG_GPU_ERROR;
                if (*status) return FG_BAD_DATA;
            }
            e = cudaMemcpyAsync(dst ? dst : restored, output, bytes, cudaMemcpyDeviceToHost, stream);
            if (dst) count = 0; // finish() still drains the transfer, without a second copy.
            return gpu_status(e);
        }

        fg_status finish(byte *dst) {
            if (!pending) return FG_OK;
            pending = false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return FG_GPU_ERROR;
            if (!dst) return FG_OK;
            if (*status) return FG_BAD_DATA;
            for (unsigned i = 0; i < count;) {
                unsigned first = i++;
                while (i < count && positions[i] == positions[i-1] + rows[i-1].raw) ++i;
                unsigned length = rows[i-1].start + rows[i-1].raw - rows[first].start;
                std::memcpy(dst + positions[first], restored + rows[first].start, length);
            }
            return FG_OK;
        }
    } slots[2];

    static constexpr size_t host_pin_promote_bytes = 32u << 20;
    int device = -1;
    bool ready = false;
    size_t completed_bytes = 0;

    // Non-v7 streams and device buffers never need this workspace.
    fg_status ensure_slots(unsigned count = 2u, bool need_staging = true) {
        int current;
        if (!ready || cudaGetDevice(&current) != cudaSuccess || current != device) return FG_GPU_ERROR;
        const bool want_pinned = completed_bytes >= host_pin_promote_bytes;
        for (unsigned i = 0; i < count && i < 2u; ++i) {
            auto e = slots[i].init_device();
            if (e == cudaSuccess && need_staging) e = slots[i].ensure_staging(want_pinned);
            if (e != cudaSuccess) {
                ready = false;
                return gpu_status(e);
            }
        }
        return FG_OK;
    }

    fg_status run(const byte *p, size_t size, byte *dst, size_t total) {
        // A single batch cannot overlap transfer with the next batch.
        // Send the validated records intact, including headers and raw tiles.
        if (total <= batch && size <= batch && size >= total / 4) {
            const auto st = ensure_slots(1u, false);
            if (st != FG_OK) return st;
            auto &slot = slots[0];
            slot.count = 0;
            unsigned pos = 0, off = 0;
            while (pos < total && slot.count < Slot::records) {
                unsigned raw = word(p + off), field = word(p + off + 4);
                slot.rows[slot.count++] = {off + unsigned(record), field, pos, raw, word(p + off + 8)};
                pos += raw;
                off += record + (field & ~entropy_flag);
            }
            if (pos == total) return slot.submit(off, pos, p, dst);
        }
        const auto st = ensure_slots(total <= batch ? 1u : 2u, true);
        if (st != FG_OK) return st;
        unsigned next = 0;
        size_t offset = 0;
        while (offset < total) {
            Slot &slot = slots[next++ % (total <= batch ? 1u : 2u)];
            auto result = slot.finish(dst);
            if (result != FG_OK) return result;
            result = enqueue(slot, p, dst, total, offset);
            if (result != FG_OK) return result;
        }
        return FG_OK;
    }

    static fg_status enqueue(Slot &slot, const byte *&p, byte *dst, size_t total, size_t &offset) {
        unsigned bytes = 0, packed = 0;
        slot.count = 0;
        while (offset < total && slot.count < Slot::records) {
            unsigned raw = word(p), field = word(p + 4), checksum = word(p + 8);
            if (raw > batch - bytes) break;
            unsigned n = field & ~entropy_flag;
            p += record;
            if (field == raw) {
                if (adler32(p, raw) != checksum) return FG_BAD_DATA;
                std::memcpy(dst + offset, p, raw);
            } else {
                std::memcpy(slot.host + packed, p, n);
                slot.positions[slot.count] = offset;
                slot.rows[slot.count++] = {packed, field, bytes, raw, checksum};
                packed += n;
                bytes += raw;
            }
            offset += raw;
            p += n;
        }
        return slot.submit(packed, bytes);
    }

public:
    bool used = false;

    fg_status submit(unsigned index, const byte *src, size_t size, byte *dst,
                     size_t raw, bool &accepted) override {
        size_t total;
        accepted = false;
        if (raw > batch || !eligible_records(src, size, raw, total) || total != raw)
            return FG_OK;
        // Guard the metadata array even for archives with unusually small tiles.
        unsigned count = 0;
        for (auto p = src; p < src + size; p += record + (word(p + 4) & ~entropy_flag))
            if (++count > Slot::records) return FG_OK;
        const auto status = ensure_slots(index + 1u, true);
        if (status != FG_OK) return status;
        accepted = used = true;
        size_t offset = 0;
        auto result = enqueue(slots[index], src, dst, raw, offset);
        if (result == FG_OK) completed_bytes += raw;
        if (result == FG_GPU_ERROR || result == FG_NO_MEMORY) ready = false;
        return result;
    }

    fg_status finish(unsigned index, byte *dst, const byte **) override {
        auto status = slots[index].finish(dst);
        if (status == FG_GPU_ERROR || status == FG_NO_MEMORY) ready = false;
        return status;
    }

    size_t device_bytes() const noexcept {
        size_t total = 0;
        const size_t per_slot =
            Slot::align256(Slot::align256(Slot::align256(Slot::align256(batch) + batch) + batch) +
                           Slot::records * sizeof(Span)) + sizeof(unsigned);
        for (const auto &slot : slots)
            if (slot.d_arena) total += per_slot;
        return total;
    }

    fg_status trim() {
        completed_bytes = 0;
        for (auto &slot : slots) {
            if (slot.stream && cudaStreamSynchronize(slot.stream) != cudaSuccess) return FG_GPU_ERROR;
            slot.trim();
        }
        return FG_OK;
    }

    Decoder() = default;
    Decoder(const Decoder &) = delete;
    Decoder &operator=(const Decoder &) = delete;

    // Single owner. Initialize, use and destroy on the same CUDA device.
    fg_status init() {
        if (device != -1) return FG_INVALID_ARGUMENT;
        if (cudaGetDevice(&device) != cudaSuccess) return FG_GPU_ERROR;
        ready = true;
        return FG_OK;
    }

    fg_status decode(const byte *src, size_t size, byte *dst, size_t capacity,
                     size_t *written, bool &used) {
        used = false;
        if (!written) return FG_INVALID_ARGUMENT;
        *written = 0;
        if ((!src && size) || (!dst && capacity)) return FG_INVALID_ARGUMENT;
        size_t total;
        if (!eligible(src, size, capacity, total))
            return fg_decompress(src, size, dst, capacity, written);
        used = true;
        auto result = run(src + sizeof(magic), size - sizeof(magic) - record, dst, total);
        // Drain both streams even on partial submission. Never read stale
        // status/output or retain an application pointer after an error.
        for (auto &slot : slots) {
            auto e = slot.finish(result == FG_OK ? dst : nullptr);
            if (e != FG_OK) result = e;
        }
        if (result == FG_GPU_ERROR || result == FG_NO_MEMORY) ready = false;
        if (result == FG_OK) {
            completed_bytes += total;
            *written = total;
        }
        return result;
    }
};
} // namespace fg::warp_decode
