#include "internal.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
std::atomic<unsigned> g_thread_limit{0};       // 0 = auto (env + cgroup + affinity)
std::atomic<uint64_t> g_decode_memlimit{0};    // 0 = unlimited
std::atomic<uint64_t> g_vram_limit{0};         // 0 = unlimited
struct ThreadErrorState {
    int32_t status = FG_OK;
    int32_t os_error = 0;
    int32_t gpu_error = 0;
    char message[256]{};
};
thread_local ThreadErrorState g_last_error_state{};

unsigned parse_positive_env_uint(const char *name, unsigned cap) noexcept {
    const char *raw = std::getenv(name);
    if (!raw || !*raw) return 0u;
    // strtoul accepts a minus sign and turns -1 into the maximum limit.
    unsigned value = 0;
    const char *end = raw + std::strlen(raw);
    const auto result = std::from_chars(raw, end, value);
    if (result.ec != std::errc{} || result.ptr != end) return 0u;
    return std::min(value, cap);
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
    const long long cpus = 1 + (quota - 1) / period;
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
    const long long cpus = 1 + (quota - 1) / period;
    return cpus < 1 ? 1u : (cpus > 1024 ? 1024u : static_cast<unsigned>(cpus));
}

bool has_cpu_controller(const char *controllers) noexcept {
    const char *p = controllers;
    while (*p) {
        const char *comma = std::strchr(p, ',');
        const size_t len = comma ? static_cast<size_t>(comma - p) : std::strlen(p);
        if (len == 3 && std::memcmp(p, "cpu", 3) == 0) return true;
        if (!comma) break;
        p = comma + 1;
    }
    return false;
}

unsigned detect_cgroup_cpu_quota() noexcept {
    unsigned limit = 0u;
    auto adopt = [&](unsigned v) noexcept {
        if (v > 0u && (limit == 0u || v < limit)) limit = v;
    };
    adopt(read_cpu_max_file("/sys/fs/cgroup/cpu.max"));
    if (FILE *f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f)) {
            if (char *nl = std::strchr(line, '\n')) *nl = '\0';
            if (std::strncmp(line, "0::", 3) == 0) {
                const char *p = line + 3;
                if (p[0] != '/') continue;
                char rel[512];
                const int n = std::snprintf(rel, sizeof(rel), "%s", p);
                if (n <= 0 || static_cast<size_t>(n) >= sizeof(rel)) continue;
                size_t len = static_cast<size_t>(n);
                while (len > 1u) {
                    char path[640];
                    const int pn = std::snprintf(path, sizeof(path), "/sys/fs/cgroup%s/cpu.max", rel);
                    if (pn > 0 && static_cast<size_t>(pn) < sizeof(path))
                        adopt(read_cpu_max_file(path));
                    char *slash = std::strrchr(rel, '/');
                    if (!slash || slash == rel) break;
                    *slash = '\0';
                    len = static_cast<size_t>(slash - rel);
                }
                continue;
            }
            // cgroup v1 format: hierarchy-ID:controller-list:cgroup-path
            char *c1 = std::strchr(line, ':');
            if (!c1) continue;
            char *c2 = std::strchr(c1 + 1, ':');
            if (!c2) continue;
            *c2 = '\0';
            const char *controllers = c1 + 1;
            const char *cgpath = c2 + 1;
            if (!has_cpu_controller(controllers) || cgpath[0] != '/') continue;
            const char *roots[3] = {controllers, "cpu", "cpu,cpuacct"};
            for (const char *root : roots) {
                char rel[512];
                const int n = std::snprintf(rel, sizeof(rel), "%s", cgpath);
                if (n <= 0 || static_cast<size_t>(n) >= sizeof(rel)) continue;
                for (;;) {
                    const char *suffix = (rel[0] == '/' && rel[1] == '\0') ? "" : rel;
                    char qpath[640], ppath[640];
                    const int qn = std::snprintf(qpath, sizeof(qpath),
                                                 "/sys/fs/cgroup/%s%s/cpu.cfs_quota_us", root, suffix);
                    const int pn = std::snprintf(ppath, sizeof(ppath),
                                                 "/sys/fs/cgroup/%s%s/cpu.cfs_period_us", root, suffix);
                    if (qn > 0 && static_cast<size_t>(qn) < sizeof(qpath) &&
                        pn > 0 && static_cast<size_t>(pn) < sizeof(ppath))
                        adopt(read_v1_quota(qpath, ppath));
                    if (rel[0] == '/' && rel[1] == '\0') break;
                    char *slash = std::strrchr(rel, '/');
                    if (!slash) break;
                    if (slash == rel) rel[1] = '\0';
                    else *slash = '\0';
                }
            }
        }
        std::fclose(f);
    }
    adopt(read_v1_quota("/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                        "/sys/fs/cgroup/cpu/cpu.cfs_period_us"));
    adopt(read_v1_quota("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us",
                        "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us"));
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
    g_last_error_state.status = FG_OK;
    g_last_error_state.os_error = 0;
    g_last_error_state.gpu_error = 0;
    g_last_error_state.message[0] = '\0';
}

void set_last_error(const char *message) noexcept {
    if (!message || !*message) {
        clear_last_error();
        return;
    }
    g_last_error_state.status = FG_INVALID_ARGUMENT;
    g_last_error_state.os_error = 0;
    g_last_error_state.gpu_error = 0;
    std::snprintf(g_last_error_state.message, sizeof(g_last_error_state.message), "%s", message);
}

void set_last_error_detail(fg_status status, int os_error, int gpu_error,
                           const char *fmt, ...) noexcept {
    g_last_error_state.status = static_cast<int32_t>(status);
    g_last_error_state.os_error = os_error;
    g_last_error_state.gpu_error = gpu_error;
    if (!fmt) {
        g_last_error_state.message[0] = '\0';
        return;
    }
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(g_last_error_state.message, sizeof(g_last_error_state.message), fmt, args);
    va_end(args);
}
} // namespace fg

extern "C" {

const char *fg_last_error(void) {
    return g_last_error_state.message;
}

fg_status fg_get_last_error(fg_error_info *info) {
    if (!info || info->struct_size < sizeof(fg_error_info)) return FG_INVALID_ARGUMENT;
    const uint32_t caller_size = info->struct_size;
    std::memset(info, 0, sizeof(fg_error_info));
    info->struct_size = caller_size;
    info->status = g_last_error_state.status;
    info->os_error = g_last_error_state.os_error;
    info->gpu_error = g_last_error_state.gpu_error;
    std::memcpy(info->message, g_last_error_state.message, sizeof(info->message));
    return FG_OK;
}

void fg_clear_last_error(void) {
    fg::clear_last_error();
}

fg_status fg_set_thread_limit(unsigned threads) {
    fg::clear_last_error();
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
#elif defined(_WIN32)
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    if (GetActiveProcessorGroupCount() == 1 &&
        GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
        for (; proc_mask; proc_mask &= proc_mask - 1) ++n;
    } else {
        n = static_cast<unsigned>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    }
#endif
    if (n == 0u) n = std::thread::hardware_concurrency();
    if (n == 0u) n = 1u;
#if defined(__linux__)
    if (const unsigned quota = cached_cgroup_quota()) n = std::min(n, quota);
#endif
    return std::max(1u, n);
}

fg_status fg_set_decode_memory_limit(uint64_t bytes) {
    fg::clear_last_error();
    g_decode_memlimit.store(bytes, std::memory_order_relaxed);
    return FG_OK;
}

uint64_t fg_get_decode_memory_limit(void) {
    return g_decode_memlimit.load(std::memory_order_relaxed);
}

fg_status fg_set_vram_limit(uint64_t bytes) {
    fg::clear_last_error();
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

namespace fg {
void *alloc_page_aligned(size_t bytes) noexcept {
    if (!bytes) return nullptr;
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void *pages = nullptr;
    return posix_memalign(&pages, 4096, bytes) == 0 ? pages : nullptr;
#endif
}

void free_page_aligned(void *ptr) noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    std::free(ptr);
#endif
}
} // namespace fg

#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT >= 0x0600)
namespace fg {
namespace {
struct WinPool {
    PTP_POOL pool = nullptr;
    std::atomic<unsigned> min_workers{0u};

    WinPool() noexcept {
        pool = CreateThreadpool(nullptr);
        if (pool) SetThreadpoolThreadMaximum(pool, 64u);
    }

    void ensure_min(unsigned needed) noexcept {
        if (!pool) return;
        const unsigned capped = std::min(needed, 64u);
        unsigned cur = min_workers.load(std::memory_order_relaxed);
        while (cur < capped) {
            if (min_workers.compare_exchange_weak(cur, capped, std::memory_order_relaxed)) {
                (void)SetThreadpoolThreadMinimum(pool, capped);
                break;
            }
        }
    }
};

WinPool *win_pool() noexcept {
    // Intentionally immortal: NTDLL threadpool workers never execute user code
    // while idle, avoiding static-destructor / DLL Loader Lock teardown hazards.
    static WinPool *const instance = new (std::nothrow) WinPool();
    return instance;
}
} // namespace

void parallel_dispatch_win(unsigned workers, void (*fn)(unsigned, void *) noexcept,
                           void *user) noexcept {
    if (workers <= 1u) {
        if (workers == 1u) fn(0u, user);
        return;
    }
    auto *wp = win_pool();
    if (!wp) {
        for (unsigned i = 0u; i < workers; ++i) fn(i, user);
        return;
    }
    struct PoolCtx {
        void (*fn)(unsigned, void *) noexcept;
        void *user;
        std::atomic<unsigned> next{1u};
        unsigned limit;
    } ctx{fn, user, {1u}, workers};
    const auto cb = [](PTP_CALLBACK_INSTANCE, PVOID p, PTP_WORK) noexcept {
        auto &c = *static_cast<PoolCtx *>(p);
        const unsigned id = c.next.fetch_add(1u, std::memory_order_relaxed);
        if (id < c.limit) c.fn(id, c.user);
    };
    const unsigned min_need = workers >= 8u ? std::min(fg_get_thread_limit(), 32u) : (workers - 1u);
    wp->ensure_min(min_need);
    TP_CALLBACK_ENVIRON cbe;
    InitializeThreadpoolEnvironment(&cbe);
    if (wp->pool) SetThreadpoolCallbackPool(&cbe, wp->pool);
    PTP_WORK work = CreateThreadpoolWork(cb, &ctx, &cbe);
    if (work) {
        for (unsigned i = 1u; i < workers; ++i) SubmitThreadpoolWork(work);
        fn(0u, user);
        WaitForThreadpoolWorkCallbacks(work, FALSE);
        CloseThreadpoolWork(work);
        DestroyThreadpoolEnvironment(&cbe);
        return;
    }
    DestroyThreadpoolEnvironment(&cbe);
    for (unsigned i = 0u; i < workers; ++i) fn(i, user);
}
} // namespace fg
#endif
