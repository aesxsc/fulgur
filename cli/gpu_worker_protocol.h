#pragma once

#include "../src/internal.h"
#include "fulgur.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace fg_worker::detail {

constexpr uint32_t kReqMagic = 0x31574746u;  // "FGW1"
constexpr uint32_t kRespMagic = 0x31524746u; // "FGR1"
constexpr uint16_t kProtoVersion = 3u;

constexpr uint16_t kOpStatus = 1u;
constexpr uint16_t kOpStop = 2u;
constexpr uint16_t kOpEncode = 3u;
constexpr uint16_t kOpDecode = 4u;
constexpr uint16_t kOpTest = 5u;
constexpr uint16_t kOpShmEncode = 6u;

constexpr uint16_t kRespOk = 0u;
constexpr uint16_t kRespBusy = 1u;
constexpr uint16_t kRespRejected = 2u;
constexpr uint16_t kRespError = 3u;

constexpr uint32_t kFlagChecked = 1u << 0;
constexpr uint32_t kFlagPipelined = 1u << 1;
constexpr uint32_t kFlagTestOnly = 1u << 2;

constexpr uint32_t kIoReadErr = 1u << 0;
constexpr uint32_t kIoWriteErr = 1u << 1;

constexpr size_t kReqWireSize = 64u;
constexpr size_t kRespWireSize = 48u;
constexpr size_t kMaxStatusPayload = 2048u;

constexpr unsigned kShmSlots = 3u;
constexpr size_t kShmInBytes = fg::batch; // 8 MiB
// Worst-case single 8 MiB batch records + header headroom, 4 KiB aligned.
constexpr size_t kShmOutCap = ((fg::batch + (fg::batch / fg::min_tile + 8u) * fg::record + 4095u) & ~size_t(4095u));
constexpr size_t kShmSlotStride = kShmInBytes + kShmOutCap;
constexpr size_t kShmTotalBytes = kShmSlots * kShmSlotStride;

struct ShmBatchMsg {
    uint32_t slot = 0;
    uint32_t bytes = 0;
    uint32_t status = 0;
    uint32_t seq = 0;
};
static_assert(sizeof(ShmBatchMsg) == 16u);

inline void put_u16(uint8_t *p, uint16_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}
inline void put_u32(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}
inline void put_u64(uint8_t *p, uint64_t v) {
    put_u32(p, uint32_t(v));
    put_u32(p + 4, uint32_t(v >> 32));
}
inline uint16_t get_u16(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
inline uint32_t get_u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint64_t get_u64(const uint8_t *p) {
    return uint64_t(get_u32(p)) | (uint64_t(get_u32(p + 4)) << 32);
}

struct WireRequest {
    uint16_t op = 0;
    uint32_t preset = 0;
    uint32_t flags = 0;
    int32_t device = 0;
    uint64_t input_offset = 0;
    uint64_t input_size = 0;
    std::array<uint8_t, 16> digest{};
};

struct WireResponse {
    uint16_t code = kRespError;
    uint32_t fg_st = FG_GPU_ERROR;
    uint32_t backend = FG_BACKEND_NONE;
    int32_t sys_errno = 0;
    uint32_t io_flags = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint32_t payload_len = 0;
};

inline void encode_req(const WireRequest &r, uint8_t out[kReqWireSize]) {
    std::memset(out, 0, kReqWireSize);
    put_u32(out + 0, kReqMagic);
    put_u16(out + 4, kProtoVersion);
    put_u16(out + 6, r.op);
    put_u32(out + 8, r.preset);
    put_u32(out + 12, r.flags);
    put_u32(out + 16, static_cast<uint32_t>(r.device));
    put_u64(out + 24, r.input_offset);
    put_u64(out + 32, r.input_size);
    std::memcpy(out + 40, r.digest.data(), 16);
}

inline bool decode_req(const uint8_t in[kReqWireSize], WireRequest &r) {
    if (get_u32(in + 0) != kReqMagic || get_u16(in + 4) != kProtoVersion) return false;
    r.op = get_u16(in + 6);
    r.preset = get_u32(in + 8);
    r.flags = get_u32(in + 12);
    r.device = static_cast<int32_t>(get_u32(in + 16));
    r.input_offset = get_u64(in + 24);
    r.input_size = get_u64(in + 32);
    std::memcpy(r.digest.data(), in + 40, 16);
    return true;
}

inline void encode_resp(const WireResponse &r, uint8_t out[kRespWireSize]) {
    std::memset(out, 0, kRespWireSize);
    put_u32(out + 0, kRespMagic);
    put_u16(out + 4, kProtoVersion);
    put_u16(out + 6, r.code);
    put_u32(out + 8, r.fg_st);
    put_u32(out + 12, r.backend);
    put_u32(out + 16, static_cast<uint32_t>(r.sys_errno));
    put_u32(out + 20, r.io_flags);
    put_u64(out + 24, r.input_bytes);
    put_u64(out + 32, r.output_bytes);
    put_u32(out + 40, r.payload_len);
}

inline bool decode_resp(const uint8_t in[kRespWireSize], WireResponse &r) {
    if (get_u32(in + 0) != kRespMagic || get_u16(in + 4) != kProtoVersion) return false;
    r.code = get_u16(in + 6);
    r.fg_st = get_u32(in + 8);
    r.backend = get_u32(in + 12);
    r.sys_errno = static_cast<int32_t>(get_u32(in + 16));
    r.io_flags = get_u32(in + 20);
    r.input_bytes = get_u64(in + 24);
    r.output_bytes = get_u64(in + 32);
    r.payload_len = get_u32(in + 40);
    return r.payload_len <= kMaxStatusPayload;
}

} // namespace fg_worker::detail
