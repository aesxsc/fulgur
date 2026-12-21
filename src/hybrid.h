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
    bool allow_device_reset = false; // true only on the final job of a standalone CLI process
};

struct HybridReport {
    uint64_t cpu_bytes = 0;
    uint64_t gpu_bytes = 0;
    bool gpu_attempted = false;
    bool gpu_used = false;
    bool gpu_init_failed = false;
};

// Invocation-wide asynchronous CUDA session.
// Guarantees CUDA initialization is attempted at most once per CLI invocation
// and allows background initialization and teardown overlap.
struct HybridSession;

HybridSession *hybrid_session_create(fg_preset preset, int device);
void hybrid_session_start_gpu(HybridSession *session);
bool hybrid_session_gpu_attempted(const HybridSession *session);
bool hybrid_session_gpu_ready(const HybridSession *session);
bool hybrid_session_gpu_failed(const HybridSession *session);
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
bool hybrid_should_start_gpu(fg_preset preset, uint64_t remaining_bytes, double live_cpu_mbps = 0.0);

// Adaptive daemonless hybrid stream compressor:
// starts compressing immediately on CPU, launches async CUDA when profitable,
// hands off seamlessly mid-stream using compatible wire records (v19/v17/v7),
// and overlaps GPU teardown with tail compression when permitted.
fg_status hybrid_compress_stream(HybridSession *session, const HybridOptions &opt,
                                 fg_read_fn reader, fg_write_fn writer, void *user,
                                 HybridReport *report = nullptr);
#endif

} // namespace fg
