#pragma once

#include "fulgur.h"
#include <cstdint>

namespace fg {

#ifdef FG_CUDA
struct HybridOptions {
    fg_preset preset = FG_HIGH;
    int device = -1;
    bool checked = true;
    uint64_t known_size = 0;         // exact stream byte length if known, else 0
    uint64_t remaining_hint = 0;     // optional aggregate remaining bytes across folder/batch
    bool force_no_gpu = false;       // explicit software-only override (e.g. FULGUR_AUTO_LIMIT_MIB)
};

struct HybridReport {
    uint64_t cpu_bytes = 0;
    uint64_t gpu_bytes = 0;
    bool gpu_attempted = false;
    bool gpu_used = false;
    bool gpu_init_failed = false;
    bool gpu_session_warm = false;
};

using HybridCpuBatchFn = fg_status (*)(void *ctx, const unsigned char *in, unsigned size,
                                       unsigned char *out, size_t capacity, unsigned *packed);

// Optional out-of-process GPU session backend plugged underneath HybridSession.
// Foreground retains full ownership of framing, checksums, progress, staging,
// verification, and mid-stream fallback.
struct HybridRemoteProvider {
    void *user = nullptr;
    void (*start_async)(void *user) = nullptr;
    bool (*is_ready)(void *user) = nullptr;
    bool (*has_failed)(void *user) = nullptr;
    bool (*wait_ready)(void *user) = nullptr;
    // Streams remaining batches starting from (first_buf, first_size) via the
    // remote GPU session. Returns FG_UNSUPPORTED only if rejected BEFORE any
    // bytes were written (safe fallback to local hybrid/CPU). If the remote
    // worker fails mid-stream after writing >= 1 batch, uses cpu_batch to
    // finish remaining batches seamlessly on CPU.
    fg_status (*stream_remainder)(void *user, fg_preset preset,
                                  const unsigned char *first_buf, size_t first_size,
                                  fg_read_fn reader, fg_write_fn writer, void *io_user,
                                  HybridCpuBatchFn cpu_batch, void *cpu_ctx,
                                  uint64_t *gpu_bytes, uint64_t *cpu_fallback_bytes) = nullptr;
};

// Invocation-wide asynchronous CUDA session.
// Guarantees CUDA initialization is attempted at most once per CLI invocation
// and allows background initialization and teardown overlap.
struct HybridSession;

HybridSession *hybrid_session_create(fg_preset preset, int device);
void hybrid_session_set_remote(HybridSession *session, const HybridRemoteProvider *provider);
void hybrid_session_start_gpu(HybridSession *session);
bool hybrid_session_gpu_attempted(const HybridSession *session);
bool hybrid_session_gpu_ready(const HybridSession *session);
bool hybrid_session_gpu_failed(const HybridSession *session);
// Marks the session's GPU retired after an execution failure so subsequent jobs stay on CPU.
void hybrid_session_retire_gpu(HybridSession *session);
// Returns the shared CUDA fg_encoder once ready (nullptr while initializing or failed).
fg_encoder *hybrid_session_gpu_encoder(HybridSession *session);
// Waits for any in-flight async GPU init and returns the encoder (or nullptr on failure).
fg_encoder *hybrid_session_wait_gpu(HybridSession *session);
// Begins asynchronous destruction of GPU resources (+ optional cudaDeviceReset for CLI exit).
void hybrid_session_begin_teardown(HybridSession *session, bool device_reset);
// Joins any active init or teardown thread and frees session state.
void hybrid_session_destroy(HybridSession *session);

// Hardware-aware predictive routing model (no arbitrary fixed MiB cutoff).
// Pass live_cpu_mbps <= 0 to evaluate from hardware-thread priors before Batch 0.
// When warm is true (e.g. an already-initialized GPU session), init latency is zero.
bool hybrid_should_start_gpu(fg_preset preset, uint64_t remaining_bytes,
                             double live_cpu_mbps = 0.0, bool warm = false);

// Adaptive daemonless hybrid stream compressor:
// starts compressing immediately on CPU, launches async CUDA when profitable,
// hands off seamlessly mid-stream using compatible wire records (v19/v17/v7),
// and overlaps GPU teardown with tail compression when permitted.
fg_status hybrid_compress_stream(HybridSession *session, const HybridOptions &opt,
                                 fg_read_fn reader, fg_write_fn writer, void *user,
                                 HybridReport *report = nullptr);
#endif

} // namespace fg
