#pragma once
#include "internal.h"

namespace fg {
struct CpuEncoder;
fg_status cpu_create(CpuEncoder **encoder, fg_preset preset);
void cpu_destroy(CpuEncoder *encoder);
// Write complete records, excluding the frame header and terminator. Each call
// starts a new history. The context is exclusive to its caller during the call.
fg_status cpu_compress(CpuEncoder *encoder, const byte *src, unsigned size, byte *dst,
                       size_t capacity, unsigned *written, bool reset_history,
                       unsigned max_threads = 0);
fg_status cpu_compress_v10(const byte *src, unsigned size, byte *dst, size_t capacity,
                           unsigned *written, bool reset_history, unsigned max_threads = 0);
// Fast periodic / column structured path shared with v19 CPU encoding.
bool cpu_try_structured_compress(const byte *src, unsigned size, byte *dst, size_t capacity,
                                 unsigned *written, fg_status &status_out,
                                 unsigned max_threads = 0);
// Native CPU FULG v19 superblock encoder for seamless hybrid CPU/GPU streams.
struct CpuV19Encoder;
fg_status cpu_v19_create(CpuV19Encoder **encoder, unsigned max_threads = 0);
void cpu_v19_destroy(CpuV19Encoder *encoder);
fg_status cpu_v19_compress(CpuV19Encoder *encoder, const byte *src, unsigned size, byte *dst,
                           size_t capacity, unsigned *written, unsigned active_threads = 0);
fg_status cpu_compress_v19(const byte *src, unsigned size, byte *dst, size_t capacity,
                           unsigned *written, unsigned max_threads = 0);
}
