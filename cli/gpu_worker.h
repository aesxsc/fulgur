#pragma once

#include "fulgur.h"
#include "../src/hybrid.h"
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace fg_worker {

enum class DaemonPolicy : uint8_t {
    Auto = 0,     // Transparently use or spawn per-user GPU session when CUDA is chosen
    Disabled = 1  // Never connect to or spawn a GPU session (explicit opt-out)
};

enum class Outcome : uint8_t {
    NotAccepted = 0,   // No worker I/O occurred (unavailable, busy, or pre-I/O reject); safe direct fallback
    Completed = 1,     // Worker accepted and finished (check fg_status & io_error)
    Indeterminate = 2  // Connection broke after sending FDs; worker may have written output
};

struct JobRequest {
    bool decode = false;
    bool test_only = false;
    bool checked = true;
    bool pipelined = false;
    fg_preset preset = FG_HIGH;
    int device = -1;
    int in_fd = -1;
    int out_fd = -1;
    uint64_t input_offset = 0;
    uint64_t input_size = 0;
};

struct JobResult {
    Outcome outcome = Outcome::NotAccepted;
    fg_status status = FG_OK;
    fg_backend backend = FG_BACKEND_CUDA;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    std::error_code io_error;
    bool read_error = false;
    bool write_error = false;
};

struct StatusInfo {
    bool running = false;
    bool busy = false;
    bool trimmed = false;
    bool context_ready = false;
    int device_ordinal = 0;
    uint32_t pid = 0;
    uint64_t jobs_completed = 0;
    uint64_t idle_elapsed_sec = 0;
    uint64_t trim_sec = 0;
    uint64_t idle_limit_sec = 0;
    std::string device_name;
    std::string socket_path;
};

#if (defined(__linux__) || defined(_WIN32)) && defined(FG_CUDA)
constexpr bool supported = true;
#else
constexpr bool supported = false;
#endif

// Fast (~5 us) check for whether a compatible GPU session is currently listening.
bool is_running(const std::filesystem::path &exe_path, int device);

#if defined(FG_CUDA)
// Fast (~10 us) read of the warm worker's cached GPU hardware profile (no CUDA init).
fg::GpuProfile warm_gpu_profile(const std::filesystem::path &exe_path, int device);
#endif

// Execute a single regular-file encode/decode/test job via the per-user GPU session.
// If allow_spawn is false, only connects to an already-warm session.
JobResult run_job(const std::filesystem::path &exe_path, DaemonPolicy policy,
                  const JobRequest &req, const std::atomic<int> &interrupted,
                  bool allow_spawn = true);

#if defined(FG_CUDA)
// Invocation-scoped client that plugs the per-user GPU session underneath
// fg::HybridSession via a reusable three-slot shared-memory (memfd) transport
// with two concurrent CUDA lanes.
class RemoteHybridClient {
public:
    RemoteHybridClient(const std::filesystem::path &exe_path, int device,
                       const std::atomic<int> &interrupted);
    ~RemoteHybridClient();
    RemoteHybridClient(const RemoteHybridClient &) = delete;
    RemoteHybridClient &operator=(const RemoteHybridClient &) = delete;

    bool valid() const noexcept;
    bool warm_at_start() const noexcept;
    fg::HybridRemoteProvider provider() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif

// Handle `fulgur gpu <status|stop|warm>` and backward-compatible `fulgur daemon <start|status|stop>`.
int run_daemon_command(const std::filesystem::path &exe_path,
                       const std::vector<std::string> &args,
                       bool gpu_noun = false);

// Internal hidden entrypoint: `fulgur --internal-gpu-worker ...`.
int run_worker_main(const std::vector<std::string> &args);

} // namespace fg_worker
