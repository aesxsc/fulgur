#pragma once

#include "fulgur.h"
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace fg_worker {

enum class DaemonPolicy : uint8_t {
    DiscoverOnly = 0, // Use an already-running compatible worker; never auto-spawn
    AutoSpawn = 1,    // Connect to existing worker or auto-spawn on demand
    Disabled = 2      // Never connect to or spawn a worker
};

enum class Outcome : uint8_t {
    Fallback = 0,     // No worker used (unavailable, busy, or pre-I/O reject); safe to run direct
    Completed = 1     // Worker accepted and finished (check fg_status & io_error)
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
    Outcome outcome = Outcome::Fallback;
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
    uint64_t device_bytes = 0;
    std::string device_name;
    std::string socket_path;
};

#if defined(__linux__) && defined(FG_CUDA)
constexpr bool supported = true;
#else
constexpr bool supported = false;
#endif

// Fast (~5 us) check for whether a compatible worker is currently listening.
bool is_running(const std::filesystem::path &exe_path, int device);

// Execute a single regular-file encode/decode/test job via the per-user GPU worker.
JobResult run_job(const std::filesystem::path &exe_path, DaemonPolicy policy,
                  const JobRequest &req, const std::atomic<int> &interrupted);

// Handle `fulgur daemon <start|status|stop>`.
int run_daemon_command(const std::filesystem::path &exe_path,
                       const std::vector<std::string> &args);

// Internal hidden entrypoint: `fulgur --internal-gpu-worker ...`.
int run_worker_main(const std::vector<std::string> &args);

} // namespace fg_worker
