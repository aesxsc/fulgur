#pragma once
#include "internal.h"

namespace fg {
struct CpuEncoder;
fg_status cpu_create(CpuEncoder **encoder, fg_preset preset);
void cpu_destroy(CpuEncoder *encoder);
// Write complete records, excluding the frame header and terminator. Each call
// starts a new history. The context is exclusive to its caller during the call.
fg_status cpu_compress(CpuEncoder *encoder, const byte *src, unsigned size, byte *dst,
                       size_t capacity, unsigned *written, bool use_v10, bool reset_history);
#ifdef FG_CPU_V10
fg_status cpu_compress_v10(const byte *src, unsigned size, byte *dst, size_t capacity,
                           unsigned *written, bool reset_history);
#endif
}
