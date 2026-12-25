#include "internal.h"
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

namespace {
std::atomic<unsigned> g_thread_limit{0};       // 0 = auto (env + cgroup + affinity)
std::atomic<uint64_t> g_decode_memlimit{0};    // 0 = unlimited
std::atomic<uint64_t> g_vram_limit{0};         // 0 = unlimited
thread_local char g_last_error[256]{};

unsigned parse_positive_env_uint(const char *name, unsigned cap) noexcept {
    const char *raw = std::getenv(name);
    if (!raw || !*raw) return 0u;
    char *end = nullptr;
    const unsigned long val = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' || val == 0ul) return 0u;
    return val > cap ? cap : static_cast<unsigned>(val);
}

#if defined(__linux__)
unsigned read_cpu_max_file(const char *path) noexcept {
    FILE *f = std::fopen(path, "r");
    if (!f) return 0u;
    char buf[128]{};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    if (!n) return 0u;
    if (std::strncmp(buf, "max", 3) == 0) return 0u;
    char *end = nullptr;
    const long long quota = std::strtoll(buf, &end, 10);
    if (end == buf || quota <= 0) return 0u;
    while (*end == ' ' || *end == '\t') ++end;
    char *end2 = nullptr;
    const long long period = std::strtoll(end, &end2, 10);
    if (end2 == end || period <= 0) return 0u;
    const long long cpus = (quota + period - 1) / period;
    return cpus < 1 ? 1u : (cpus > 1024 ? 1024u : static_cast<unsigned>(cpus));
}

unsigned read_v1_quota(const char *quota_path, const char *period_path) noexcept {
    FILE *fq = std::fopen(quota_path, "r");
    if (!fq) return 0u;
    long long quota = -1, period = 0;
    const int ok_q = std::fscanf(fq, "%lld", &quota);
    std::fclose(fq);
    if (ok_q != 1 || quota <= 0) return 0u;
    FILE *fp = std::fopen(period_path, "r");
    if (!fp) return 0u;
    const int ok_p = std::fscanf(fp, "%lld", &period);
    std::fclose(fp);
    if (ok_p != 1 || period <= 0) return 0u;
    const long long cpus = (quota + period - 1) / period;
    return cpus < 1 ? 1u : (cpus > 1024 ? 1024u : static_cast<unsigned>(cpus));
}

unsigned detect_cgroup_cpu_quota() noexcept {
    unsigned limit = 0u;
    auto adopt = [&](unsigned v) {
        if (v > 0u && (limit == 0u || v < limit)) limit = v;
    };
    adopt(read_cpu_max_file("/sys/fs/cgroup/cpu.max"));
    if (FILE *f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "0::", 3) == 0) {
                char *p = line + 3;
                if (char *nl = std::strchr(p, '\n')) *nl = '\0';
                std::string rel = (p[0] == '/') ? std::string(p) : std::string();
                while (!rel.empty() && rel != "/") {
                    std::string path = "/sys/fs/cgroup" + rel + "/cpu.max";
                    adopt(read_cpu_max_file(path.c_str()));
                    const size_t slash = rel.rfind('/');
                    if (slash == std::string::npos || slash == 0) break;
                    rel.resize(slash);
                }
            }
        }
        std::fclose(f);
    }
    if (limit == 0u) {
        adopt(read_v1_quota("/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                            "/sys/fs/cgroup/cpu/cpu.cfs_period_us"));
        adopt(read_v1_quota("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us",
                            "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us"));
    }
    return limit;
}

unsigned cached_cgroup_quota() noexcept {
    static const unsigned cached = detect_cgroup_cpu_quota();
    return cached;
}
#endif
} // namespace

namespace fg {
void clear_last_error() noexcept {
    g_last_error[0] = '\0';
}

void set_last_error(const char *message) noexcept {
    if (!message || !*message) {
        g_last_error[0] = '\0';
        return;
    }
    std::snprintf(g_last_error, sizeof(g_last_error), "%s", message);
}

void set_last_error_fmt(const char *fmt, ...) noexcept {
    if (!fmt) {
        g_last_error[0] = '\0';
        return;
    }
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(g_last_error, sizeof(g_last_error), fmt, args);
    va_end(args);
}
} // namespace fg

extern "C" {

const char *fg_last_error(void) {
    return g_last_error;
}

fg_status fg_set_thread_limit(unsigned threads) {
    if (threads > 256u) {
        fg::set_last_error("thread limit exceeds maximum of 256");
        return FG_INVALID_ARGUMENT;
    }
    g_thread_limit.store(threads, std::memory_order_relaxed);
    return FG_OK;
}

unsigned fg_get_thread_limit(void) {
    const unsigned explicit_limit = g_thread_limit.load(std::memory_order_relaxed);
    if (explicit_limit > 0u) return explicit_limit;
    if (const unsigned env_limit = parse_positive_env_uint("FULGUR_THREADS", 256u))
        return env_limit;
    unsigned n = 0u;
#if defined(__linux__)
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
        n = static_cast<unsigned>(CPU_COUNT(&mask));
#endif
    if (n == 0u) n = std::thread::hardware_concurrency();
    if (n == 0u) n = 1u;
#if defined(__linux__)
    if (const unsigned quota = cached_cgroup_quota()) n = std::min(n, quota);
#endif
    return std::max(1u, n);
}

fg_status fg_set_decode_memory_limit(uint64_t bytes) {
    g_decode_memlimit.store(bytes, std::memory_order_relaxed);
    return FG_OK;
}

uint64_t fg_get_decode_memory_limit(void) {
    return g_decode_memlimit.load(std::memory_order_relaxed);
}

fg_status fg_set_vram_limit(uint64_t bytes) {
    g_vram_limit.store(bytes, std::memory_order_relaxed);
    return FG_OK;
}

uint64_t fg_get_vram_limit(void) {
    const uint64_t explicit_lim = g_vram_limit.load(std::memory_order_relaxed);
    if (explicit_lim > 0u) return explicit_lim;
    const unsigned env_mib = parse_positive_env_uint("FULGUR_MAX_VRAM_MIB", 1u << 20);
    return uint64_t(env_mib) << 20;
}

} // extern "C"
