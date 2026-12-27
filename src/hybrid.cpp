#include "hybrid.h"
#include "cpu_encoder.h"
#include "internal.h"
#include "parallelism.h"
#include "v16_format.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

#ifdef FG_CUDA
namespace fg {

struct HybridSession {
    fg_preset preset = FG_HIGH;
    int device = -1;
    std::atomic<bool> attempted{false};
    std::atomic<bool> ready{false};
    std::atomic<bool> failed{false};
    std::atomic<bool> tearing_down{false};
    fg_encoder *gpu_enc = nullptr;
    CpuV19Encoder *cpu_v19 = nullptr;
    HybridRemoteProvider remote{};
    bool has_remote = false;
    std::thread init_thread;
    std::thread teardown_thread;
    std::mutex mu;

    HybridSession(fg_preset p, int d) : preset(p), device(d) {}

    void destroy_gpu_handles() noexcept {
        if (gpu_enc) {
            fg_encoder_destroy(gpu_enc);
            gpu_enc = nullptr;
        }
    }

    ~HybridSession() {
        // Join teardown_thread first: when started, it owns joining init_thread.
        if (teardown_thread.joinable()) teardown_thread.join();
        if (init_thread.joinable()) init_thread.join();
        destroy_gpu_handles();
        if (cpu_v19) {
            cpu_v19_destroy(cpu_v19);
            cpu_v19 = nullptr;
        }
    }
};

HybridSession *hybrid_session_create(fg_preset preset, int device) {
    return new (std::nothrow) HybridSession(preset, device);
}

void hybrid_session_set_remote(HybridSession *session, const HybridRemoteProvider *provider) {
    if (!session) return;
    std::lock_guard<std::mutex> lock(session->mu);
    if (provider && provider->start_async && provider->is_ready &&
        provider->has_failed && provider->wait_ready && provider->stream_remainder) {
        session->remote = *provider;
        session->has_remote = true;
    } else {
        session->remote = {};
        session->has_remote = false;
    }
}

void hybrid_session_start_gpu(HybridSession *session) {
    if (!session || is_fbw(session->preset)) return;
    bool expected = false;
    if (!session->attempted.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        return;
    std::lock_guard<std::mutex> lock(session->mu);
    if (session->tearing_down.load(std::memory_order_relaxed)) {
        session->failed.store(true, std::memory_order_release);
        return;
    }
    if (session->has_remote) {
        session->remote.start_async(session->remote.user);
        return;
    }
    try {
        session->init_thread = std::thread([session]() {
            fg_encoder *enc = nullptr;
            const auto st = fg_encoder_create_with_backend(&enc, session->preset, FG_BACKEND_CUDA,
                                                           session->device);
            if (st == FG_OK && hybrid_detail::encoder_gpu(enc)) {
                session->gpu_enc = enc;
                session->ready.store(true, std::memory_order_release);
            } else {
                if (enc) fg_encoder_destroy(enc);
                session->failed.store(true, std::memory_order_release);
            }
        });
    } catch (...) {
        session->failed.store(true, std::memory_order_release);
    }
}

bool hybrid_session_gpu_attempted(const HybridSession *session) {
    return session && session->attempted.load(std::memory_order_acquire);
}

bool hybrid_session_gpu_ready(const HybridSession *session) {
    if (!session || session->failed.load(std::memory_order_acquire) ||
        session->tearing_down.load(std::memory_order_acquire))
        return false;
    if (session->has_remote) return session->remote.is_ready(session->remote.user);
    return session->ready.load(std::memory_order_acquire);
}

bool hybrid_session_gpu_failed(const HybridSession *session) {
    if (!session) return false;
    if (session->failed.load(std::memory_order_acquire)) return true;
    if (session->has_remote) return session->remote.has_failed(session->remote.user);
    return false;
}

GpuProfile hybrid_session_gpu_profile(const HybridSession *session) {
    GpuProfile out{};
    if (!session || session->failed.load(std::memory_order_acquire) ||
        session->tearing_down.load(std::memory_order_acquire))
        return out;
    if (session->has_remote) {
        if (session->remote.gpu_profile) (void)session->remote.gpu_profile(session->remote.user, &out);
        return out;
    }
    if (session->ready.load(std::memory_order_acquire) && hybrid_detail::encoder_gpu(session->gpu_enc)) {
        gpu_device_profile(*hybrid_detail::encoder_gpu(session->gpu_enc), out.sm_count, out.bus_bits, out.mem_clock_khz);
    }
    return out;
}

void hybrid_session_retire_gpu(HybridSession *session) {
    if (!session) return;
    session->failed.store(true, std::memory_order_release);
    session->ready.store(false, std::memory_order_release);
}

fg_encoder *hybrid_session_gpu_encoder(HybridSession *session) {
    if (!hybrid_session_gpu_ready(session)) return nullptr;
    return session->gpu_enc;
}

fg_encoder *hybrid_session_wait_gpu(HybridSession *session) {
    if (!session) return nullptr;
    if (!session->attempted.load(std::memory_order_acquire))
        hybrid_session_start_gpu(session);
    if (session->has_remote) {
        if (!session->failed.load(std::memory_order_acquire) &&
            !session->tearing_down.load(std::memory_order_acquire))
            session->remote.wait_ready(session->remote.user);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(session->mu);
        if (session->tearing_down.load(std::memory_order_acquire)) return nullptr;
        if (session->init_thread.joinable()) session->init_thread.join();
    }
    return hybrid_session_gpu_encoder(session);
}

void hybrid_session_begin_teardown(HybridSession *session, bool device_reset) {
    if (!session) return;
    bool expected = false;
    if (!session->tearing_down.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        return;
    session->ready.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(session->mu);
    if (!session->attempted.load(std::memory_order_acquire)) return;
    const int dev = session->device;
    // Keep init_thread owned by session until teardown_thread is constructed;
    // if thread creation throws, tear down synchronously with zero unwinding risk.
    try {
        session->teardown_thread = std::thread([session, dev, device_reset]() {
            if (session->init_thread.joinable()) session->init_thread.join();
            const bool had_gpu = session->gpu_enc != nullptr;
            session->destroy_gpu_handles();
            if (device_reset && had_gpu) gpu_device_reset(dev);
        });
    } catch (...) {
        if (session->init_thread.joinable()) session->init_thread.join();
        const bool had_gpu = session->gpu_enc != nullptr;
        session->destroy_gpu_handles();
        if (device_reset && had_gpu) gpu_device_reset(dev);
    }
}

void hybrid_session_destroy(HybridSession *session) {
    delete session;
}

namespace {
unsigned init_cpu_thread_cap() {
    const unsigned avail = std::max<unsigned>(1u, available_threads());
    // Empirically measured on Linux NVRM: <= 4 concurrent CPU threads keep cuInit
    // within ~10 ms of idle (~140 ms vs 235-360 ms at 16-24 threads).
    return avail >= 8u ? 4u : std::max<unsigned>(1u, avail / 2u);
}

double cpu_rate_prior_mbps(fg_preset preset, unsigned threads = 0) {
    const unsigned avail = std::max<unsigned>(1u, available_threads());
    const unsigned t = threads ? std::min(threads, avail) : avail;
    const double eff_threads = double(std::min<unsigned>(16u, t));
    if (preset == FG_LZ) return std::min(2200.0, 145.0 * eff_threads);
    if (preset == FG_FAST) return std::min(1400.0, 90.0 * eff_threads);
    return std::min(900.0, 58.0 * eff_threads);
}

struct StreamPlan {
    const byte *magic_header = magic;
    bool gpu_handoff_allowed = false;
    bool use_v19_cpu = false;
    bool wait_for_gpu_first = false;
    unsigned init_cpu_budget = 4u;
};

struct ThreadJoinGuard {
    std::thread thread;
    ~ThreadJoinGuard() {
        if (thread.joinable()) thread.join();
    }
};
} // namespace

double hybrid_gpu_rate_estimate_mbps(fg_preset preset, const GpuProfile &gpu) {
    const double cap = preset == FG_LZ ? 5000.0 : (preset == FG_FAST ? 3800.0 : 3000.0);
    if (!gpu.known()) return cap;
    const double k_sm = preset == FG_LZ ? 100.0 : (preset == FG_FAST ? 60.0 : 45.0);
    double est = double(gpu.sm_count) * k_sm;
    if (gpu.bus_bits > 0 && gpu.mem_clock_khz > 0) {
        const double bw_gbps = 2.0 * double(gpu.mem_clock_khz) * 1e3 *
                               (double(gpu.bus_bits) / 8.0) / 1e9;
        const double k_bw = preset == FG_LZ ? 18.0 : (preset == FG_FAST ? 5.8 : 3.8);
        est = std::min(est, bw_gbps * k_bw);
    } else if (gpu.bus_bits > 0 && gpu.bus_bits < 128u) {
        est *= double(gpu.bus_bits) / 128.0;
    }
    return std::min(cap, std::max(50.0, est));
}

bool hybrid_should_start_gpu(fg_preset preset, uint64_t remaining_bytes,
                             double live_cpu_mbps, bool warm, const GpuProfile &gpu) {
    if (is_fbw(preset) || remaining_bytes == 0) return false;
    const double r_gpu = hybrid_gpu_rate_estimate_mbps(preset, gpu);
    const double c_full = live_cpu_mbps > 1.0 ? live_cpu_mbps : cpu_rate_prior_mbps(preset);
    if (c_full >= r_gpu * 0.85) return false;
    const double b_mb = double(remaining_bytes) / 1e6;
    const double t_cpu = b_mb / c_full;
    constexpr double factor = 0.98;
    if (warm) {
        // Warm GPU session has zero CUDA init overhead and lower fixed per-job
        // startup (~0.5 ms IPC + kernel launch) than fresh-process CPU encoder
        // setup (~1.5 ms hash-table + worker init). Keep tiny inputs on CPU.
        const double min_warm_mb = (preset == FG_LZ) ? 1.0 : 0.25;
        if (b_mb < min_warm_mb) return false;
        constexpr double ipc_sec = 0.0005;
        constexpr double cpu_setup_sec = 0.0015;
        const double t_warm = b_mb / r_gpu + ipc_sec;
        return t_warm <= (t_cpu + cpu_setup_sec) * factor;
    }
    // With 4-thread init cap, cold NVRM primary context + prewarm completes in ~145 ms.
    constexpr double init_sec = 0.145;
    constexpr double tear_sec = 0.015;
    if (t_cpu <= init_sec) return false;
    const double c_capped = std::min(c_full, cpu_rate_prior_mbps(preset, init_cpu_thread_cap()));
    const double prefix_mb = (preset == FG_FAST && remaining_bytes >= (192ULL << 20))
        ? 0.0 : c_capped * init_sec;
    const double after_init = std::max(0.0, b_mb - prefix_mb);
    if (after_init < 24.0) return false;
    const double t_hybrid = init_sec + after_init / r_gpu + tear_sec;
    return t_hybrid <= t_cpu * factor;
}

static fg_status hybrid_compress_stream_inner(HybridSession *session, const HybridOptions &opt,
                                              fg_read_fn reader, fg_write_fn writer, void *user,
                                              HybridReport *report) {
    HybridReport local_report{};
    if (!report) report = &local_report;
    *report = {};
    if (!session || !reader || !writer || is_fbw(opt.preset)) return FG_INVALID_ARGUMENT;

    const unsigned chunk_size = batch; // 8 MiB
    const size_t out_cap = fg_compress_bound(chunk_size);

    std::unique_ptr<byte[]> buf_in0(new (std::nothrow) byte[chunk_size]);
    std::unique_ptr<byte[]> buf_out0;
    if (!buf_in0) return FG_NO_MEMORY;

    // Early predictive GPU launch from known size or folder hint BEFORE reading Batch 0.
    const bool warm_at_entry = hybrid_session_gpu_ready(session);
    const GpuProfile entry_gpu = hybrid_session_gpu_profile(session);
    report->gpu_session_warm = warm_at_entry;
    const uint64_t early_est = opt.known_size ? opt.known_size : opt.remaining_hint;
    if (!hybrid_session_gpu_attempted(session) && early_est > 0 &&
        hybrid_should_start_gpu(opt.preset, early_est, 0.0, warm_at_entry, entry_gpu)) {
        hybrid_session_start_gpu(session);
    }

    size_t cur_size = 0;
    auto status = hybrid_detail::stream_fill(reader, user, buf_in0.get(), chunk_size, cur_size);
    if (status != FG_OK) return status;

    const bool eof_after_first = (cur_size < chunk_size);
    const bool gpu_ready_now = hybrid_session_gpu_ready(session);
    const bool gpu_failed_now = hybrid_session_gpu_failed(session);
    const GpuProfile gpu_now = hybrid_session_gpu_profile(session);
    const uint64_t effective_est = early_est ? early_est : (eof_after_first ? cur_size : 0);

    // Authoritative immutable StreamPlan: every subsequent launch, handoff, fallback,
    // and tail decision strictly obeys this committed wire-format contract.
    StreamPlan plan{};
    plan.init_cpu_budget = init_cpu_thread_cap();
    const bool known_unprofitable = gpu_now.known() &&
        !hybrid_should_start_gpu(opt.preset, effective_est ? effective_est : (64ULL << 20),
                                 0.0, true, gpu_now);
    const bool warm_worth_gpu = gpu_ready_now && !known_unprofitable &&
        (effective_est == 0 || hybrid_should_start_gpu(opt.preset, effective_est, 0.0, true, gpu_now));
    const bool can_use_gpu = !gpu_failed_now && !known_unprofitable &&
        (warm_worth_gpu || hybrid_session_gpu_attempted(session) ||
         (!eof_after_first && opt.known_size == 0));
    plan.gpu_handoff_allowed = can_use_gpu;
    if (opt.preset == FG_HIGH) {
        plan.use_v19_cpu = can_use_gpu;
        plan.magic_header = can_use_gpu ? v16::magic_v19 : magic_v10;
    } else if (opt.preset == FG_FAST) {
        plan.magic_header = can_use_gpu ? v16::magic_v17 : magic;
        // For large known-size Fast files (>= 192 MiB), wait for uncontended GPU init
        // after prefetching Batch 0 so 100% of the stream achieves GPU v17 density
        // (profitability is re-verified with actual GPU capabilities before handoff).
        plan.wait_for_gpu_first = can_use_gpu && !gpu_ready_now &&
            opt.known_size >= (192ULL << 20) && hybrid_session_gpu_attempted(session);
    } else {
        plan.magic_header = magic;
    }

    status = writer(user, plan.magic_header, sizeof(magic));
    if (status != FG_OK) return status;
    if (cur_size == 0) return writer(user, end, record);

    if (plan.wait_for_gpu_first) {
        (void)hybrid_session_wait_gpu(session);
        report->gpu_init_failed = hybrid_session_gpu_failed(session);
    }

    // Determine active per-batch CPU concurrency budget: cap to <= 4 threads ONLY while
    // async CUDA init is actively in flight; restore full threads otherwise.
    auto active_cpu_threads = [&]() -> unsigned {
        if (hybrid_session_gpu_attempted(session) &&
            !hybrid_session_gpu_ready(session) &&
            !hybrid_session_gpu_failed(session) &&
            !session->tearing_down.load(std::memory_order_acquire)) {
            return plan.init_cpu_budget;
        }
        return 0u; // Full available threads.
    };

    // Lazy CPU encoder handle (reused across batches & files in session).
    std::unique_ptr<CpuEncoder, decltype(&cpu_destroy)> cpu_enc(nullptr, cpu_destroy);
    auto encode_cpu_batch = [&](const byte *in, unsigned sz, byte *out, size_t cap,
                                unsigned &packed, bool reset_hist, unsigned thread_cap) -> fg_status {
        if (opt.preset == FG_HIGH && plan.use_v19_cpu) {
            if (!session->cpu_v19) {
                const auto cs = cpu_v19_create(&session->cpu_v19);
                if (cs != FG_OK) return cs;
            }
            return cpu_v19_compress(session->cpu_v19, in, sz, out, cap, &packed, thread_cap);
        }
        if (!cpu_enc) {
            CpuEncoder *raw = nullptr;
            const auto cs = cpu_create(&raw, opt.preset);
            if (cs != FG_OK) return cs;
            cpu_enc.reset(raw);
        }
        return cpu_compress(cpu_enc.get(), in, sz, out, cap, &packed, reset_hist, thread_cap);
    };

    double live_cpu_mbps = 0.0;
    double cpu_busy_ms = 0.0;
    uint64_t committed_bytes = 0;
    bool gpu_disabled_midstream = !plan.gpu_handoff_allowed;
    bool reset_hist = false;

    auto record_cpu_batch = [&](size_t bytes, double cpu_ms, unsigned thread_cap) {
        reset_hist = true;
        if (thread_cap == 0u && cpu_ms > 0.05) {
            const double inst_mbps = (double(bytes) / 1e6) / (cpu_ms / 1e3);
            live_cpu_mbps = live_cpu_mbps > 0.0 ? (0.5 * live_cpu_mbps + 0.5 * inst_mbps) : inst_mbps;
        }
        cpu_busy_ms += cpu_ms;
        committed_bytes += bytes;
    };

    // Optional second CPU input/output buffer for overlapped I/O + encoding on multi-batch streams.
    std::unique_ptr<byte[]> buf_in1;
    std::unique_ptr<byte[]> buf_out1;
    bool prev_valid = false;
    size_t prev_packed = 0;

    while (cur_size > 0) {
        // Poll readiness ONCE per iteration so CUDA init cannot complete between
        // the profitability check and the handoff branch.
        const bool gpu_ready_iter = !gpu_disabled_midstream && plan.gpu_handoff_allowed &&
                                    hybrid_session_gpu_ready(session);
        if (gpu_ready_iter) {
            const GpuProfile ready_gpu = hybrid_session_gpu_profile(session);
            const uint64_t rem_est = opt.known_size > committed_bytes
                ? (opt.known_size - committed_bytes)
                : (opt.remaining_hint > committed_bytes ? (opt.remaining_hint - committed_bytes)
                                                        : std::max<uint64_t>(cur_size, 64ULL << 20));
            if (ready_gpu.known() &&
                !hybrid_should_start_gpu(opt.preset, rem_est, live_cpu_mbps, true, ready_gpu)) {
                gpu_disabled_midstream = true;
            }
        }
        if (gpu_ready_iter && !gpu_disabled_midstream) {
            if (prev_valid) {
                status = writer(user, buf_out1.get(), prev_packed);
                if (status != FG_OK) return status;
                prev_valid = false;
            }
            if (session->has_remote) {
                struct CpuFallbackCtx {
                    decltype(encode_cpu_batch) *encode_fn;
                    bool reset_hist;
                } fctx{&encode_cpu_batch, reset_hist};
                auto cpu_cb = [](void *opaque, const byte *in, unsigned sz, byte *out,
                                 size_t cap, unsigned *packed) -> fg_status {
                    auto &c = *static_cast<CpuFallbackCtx *>(opaque);
                    const auto st = (*c.encode_fn)(in, sz, out, cap, *packed, c.reset_hist, 0u);
                    c.reset_hist = true;
                    return st;
                };
                uint64_t rem_gpu = 0, rem_cpu = 0;
                const auto rs = session->remote.stream_remainder(
                    session->remote.user, opt.preset, buf_in0.get(), cur_size,
                    reader, writer, user, cpu_cb, &fctx, &rem_gpu, &rem_cpu);
                if (rs == FG_OK) {
                    status = writer(user, end, record);
                    if (status != FG_OK) return status;
                    report->gpu_used = rem_gpu > 0;
                    report->gpu_init_failed = (rem_gpu == 0);
                    return FG_OK;
                }
                if (rs == FG_UNSUPPORTED) {
                    // Remote helper was busy or unavailable before writing any bytes:
                    // fall back cleanly to local in-process hybrid CUDA (if still profitable) or CPU.
                    const GpuProfile known_prof = hybrid_session_gpu_profile(session);
                    session->has_remote = false;
                    session->attempted.store(false, std::memory_order_release);
                    session->ready.store(false, std::memory_order_release);
                    session->failed.store(false, std::memory_order_release);
                    const uint64_t left = opt.known_size > committed_bytes
                        ? (opt.known_size - committed_bytes)
                        : (opt.remaining_hint > committed_bytes ? (opt.remaining_hint - committed_bytes) : 0);
                    const uint64_t check_bytes = left ? left : (64ULL << 20);
                    if (hybrid_should_start_gpu(opt.preset, check_bytes, live_cpu_mbps, false, known_prof)) {
                        hybrid_session_start_gpu(session);
                    } else {
                        gpu_disabled_midstream = true;
                    }
                    continue;
                }
                report->gpu_init_failed = true;
                return rs;
            }
            fg_encoder *genc = hybrid_session_gpu_encoder(session);
            if (hybrid_detail::encoder_gpu(genc)) {
                // Delegate to compress_gpu_stream (reusing its lazy peer + 3-slot pinned
                // promotion overlapped with GPU Batch 0/1/2, zero duplicated GPU loop!).
                const bool extra_ra = (cur_size == chunk_size);
                const auto gs = hybrid_detail::stream_compress_gpu(*genc, reader, writer, user, extra_ra,
                                                       &buf_in0, cur_size);
                if (gs != FG_OK) {
                    if (gs == FG_GPU_ERROR || gs == FG_NO_MEMORY)
                        hybrid_session_retire_gpu(session);
                    report->gpu_init_failed = hybrid_session_gpu_failed(session);
                    return gs;
                }
                report->gpu_used = true;
                report->gpu_init_failed = false;
                return FG_OK; // compress_gpu_stream already emitted the stream terminator.
            }
        }

        // Overlap writing the previous batch and reading the next with the current CPU encode.
        if (!buf_out0) {
            buf_out0.reset(new (std::nothrow) byte[out_cap]);
            if (!buf_out0) return FG_NO_MEMORY;
        }
        const unsigned thread_cap = active_cpu_threads();
        const bool want_overlap = (cur_size == chunk_size);
        if (want_overlap && (!buf_in1 || !buf_out1)) {
            buf_in1.reset(new (std::nothrow) byte[chunk_size]);
            buf_out1.reset(new (std::nothrow) byte[out_cap]);
        }

        const auto t_cpu0 = std::chrono::steady_clock::now();
        unsigned packed = 0;
        fg_status enc_status = FG_OK;
        size_t next_size = 0;
        fg_status io_status = FG_OK;

        if (want_overlap && buf_in1 && buf_out1) {
            auto run_io = [&]() {
                if (prev_valid) {
                    io_status = writer(user, buf_out1.get(), prev_packed);
                    if (io_status != FG_OK) return;
                }
                io_status = hybrid_detail::stream_fill(reader, user, buf_in1.get(), chunk_size, next_size);
            };
            ThreadJoinGuard io_guard;
            bool io_spawned = false;
            try {
                io_guard.thread = std::thread(run_io);
                io_spawned = true;
            } catch (...) {
                io_spawned = false;
            }
            enc_status = encode_cpu_batch(buf_in0.get(), unsigned(cur_size),
                                          buf_out0.get(), out_cap, packed, reset_hist, thread_cap);
            // Measure pure CPU encode latency before joining the overlapped I/O thread
            // so slow pipes or storage stalls cannot distort live_cpu_mbps.
            const double cpu_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_cpu0).count();
            if (io_spawned) {
                io_guard.thread.join();
            } else {
                run_io();
                prev_valid = false;
            }
            if (io_status != FG_OK) return io_status;
            if (enc_status != FG_OK) return enc_status;
            record_cpu_batch(cur_size, cpu_ms, thread_cap);

            std::swap(buf_out0, buf_out1);
            prev_packed = packed;
            prev_valid = true;
            std::swap(buf_in0, buf_in1);
            cur_size = next_size;
        } else {
            if (prev_valid) {
                status = writer(user, buf_out1.get(), prev_packed);
                if (status != FG_OK) return status;
                prev_valid = false;
            }
            enc_status = encode_cpu_batch(buf_in0.get(), unsigned(cur_size),
                                          buf_out0.get(), out_cap, packed, reset_hist, thread_cap);
            const double batch_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_cpu0).count();
            if (enc_status != FG_OK) return enc_status;
            record_cpu_batch(cur_size, batch_ms, thread_cap);

            status = writer(user, buf_out0.get(), packed);
            if (status != FG_OK) return status;
            if (cur_size < chunk_size) {
                cur_size = 0;
                break;
            }
            status = hybrid_detail::stream_fill(reader, user, buf_in0.get(), chunk_size, cur_size);
            if (status != FG_OK) return status;
        }

        if (cur_size == 0) break;

        // Live hardware-aware predictive router: recalibrate after each uncapped CPU batch
        // if GPU handoff is permitted by the committed StreamPlan and not yet launched.
        if (!gpu_disabled_midstream && plan.gpu_handoff_allowed &&
            !hybrid_session_gpu_attempted(session)) {
            const GpuProfile cur_gpu = hybrid_session_gpu_profile(session);
            bool trigger = false;
            if (opt.known_size > 0) {
                if (opt.known_size > committed_bytes)
                    trigger = hybrid_should_start_gpu(opt.preset, opt.known_size - committed_bytes,
                                                      live_cpu_mbps, false, cur_gpu);
            } else if (opt.remaining_hint > 0) {
                if (opt.remaining_hint > committed_bytes)
                    trigger = hybrid_should_start_gpu(opt.preset, opt.remaining_hint - committed_bytes,
                                                      live_cpu_mbps, false, cur_gpu);
            } else if (committed_bytes >= (32ULL << 20) && cpu_busy_ms >= 35.0 &&
                       live_cpu_mbps < hybrid_gpu_rate_estimate_mbps(opt.preset, cur_gpu) * 0.65) {
                trigger = true;
            }
            if (trigger) hybrid_session_start_gpu(session);
        }
    }

    if (prev_valid) {
        status = writer(user, buf_out1.get(), prev_packed);
        if (status != FG_OK) return status;
        prev_valid = false;
    }

    report->gpu_init_failed = hybrid_session_gpu_failed(session);
    return writer(user, end, record);
}

fg_status hybrid_compress_stream(HybridSession *session, const HybridOptions &opt,
                                 fg_read_fn reader, fg_write_fn writer, void *user,
                                 HybridReport *report) {
    if (!opt.checked) {
        return hybrid_compress_stream_inner(session, opt, reader, writer, user, report);
    }
    struct Ctx { HybridSession *s; const HybridOptions *o; HybridReport *r; } ctx{session, &opt, report};
    return hybrid_detail::stream_run_checked(
        reader, writer, user,
        [](void *opaque, fg_read_fn r, fg_write_fn w, void *u) -> fg_status {
            auto &c = *static_cast<Ctx *>(opaque);
            return hybrid_compress_stream_inner(c.s, *c.o, r, w, u, c.r);
        },
        &ctx);
}

} // namespace fg
#endif
