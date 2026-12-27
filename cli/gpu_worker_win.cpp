#include "gpu_worker.h"
#include "gpu_worker_protocol.h"
#include "json_text.h"
#include "../src/internal.h"
#include "../src/parallelism.h"

#if defined(_WIN32) && defined(FG_CUDA)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <sddl.h>

#ifdef FG_CUDA_DEVICE_API
#include "fulgur_cuda.h"
#endif
#include <cuda_runtime_api.h>

#define XXH_INLINE_ALL
#include "../third_party/xxhash/xxhash.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace fg_worker {
namespace {
using namespace detail;

constexpr uint64_t kDefaultAutoIdleSec = 60u;
constexpr uint64_t kDefaultManualIdleSec = 300u;
constexpr uint64_t kDefaultTrimSec = 5u;

struct UniqueHandle {
    HANDLE h = nullptr;
    UniqueHandle() = default;
    explicit UniqueHandle(HANDLE handle) : h(handle == INVALID_HANDLE_VALUE ? nullptr : handle) {}
    ~UniqueHandle() { reset(); }
    UniqueHandle(const UniqueHandle &) = delete;
    UniqueHandle &operator=(const UniqueHandle &) = delete;
    UniqueHandle(UniqueHandle &&o) noexcept : h(o.h) { o.h = nullptr; }
    UniqueHandle &operator=(UniqueHandle &&o) noexcept {
        if (this != &o) {
            reset();
            h = o.h;
            o.h = nullptr;
        }
        return *this;
    }
    void reset(HANDLE next = nullptr) noexcept {
        if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = (next == INVALID_HANDLE_VALUE) ? nullptr : next;
    }
    HANDLE release() noexcept {
        HANDLE out = h;
        h = nullptr;
        return out;
    }
    explicit operator bool() const noexcept { return h != nullptr && h != INVALID_HANDLE_VALUE; }
};

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), out.data(), n);
    return out;
}

std::string wide_to_utf8(std::wstring_view s) {
    if (s.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.data(), int(s.size()), out.data(), n, nullptr, nullptr);
    return out;
}

uint64_t env_u64_pair(const char *primary, const char *legacy, uint64_t fallback) {
    const char *v = std::getenv(primary);
    if (!v || !*v) v = std::getenv(legacy);
    if (!v || !*v) return fallback;
    uint64_t out = 0;
    const auto res = std::from_chars(v, v + std::strlen(v), out);
    return (res.ec == std::errc() && *res.ptr == '\0') ? out : fallback;
}

std::string hex16(const std::array<uint8_t, 16> &digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (size_t i = 0; i < 8; ++i) {
        out[2 * i] = kHex[digest[i] >> 4];
        out[2 * i + 1] = kHex[digest[i] & 0xf];
    }
    return out;
}

std::string hex32(const std::array<uint8_t, 16> &digest) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (size_t i = 0; i < 16; ++i) {
        out[2 * i] = kHex[digest[i] >> 4];
        out[2 * i + 1] = kHex[digest[i] & 0xf];
    }
    return out;
}

bool parse_hex32(std::string_view text, std::array<uint8_t, 16> &digest) {
    if (text.size() != 32) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 16; ++i) {
        const int hi = nib(text[2 * i]);
        const int lo = nib(text[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        digest[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

struct UserSecurity {
    std::vector<unsigned char> sid_buf;
    std::wstring sid_str;
    PSECURITY_DESCRIPTOR sd = nullptr;
    SECURITY_ATTRIBUTES sa{};
    bool valid = false;

    UserSecurity() {
        HANDLE raw_tok = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &raw_tok)) return;
        UniqueHandle tok(raw_tok);
        DWORD needed = 0;
        GetTokenInformation(tok.h, TokenUser, nullptr, 0, &needed);
        if (!needed) return;
        std::vector<unsigned char> buf(needed);
        if (!GetTokenInformation(tok.h, TokenUser, buf.data(), needed, &needed)) return;
        auto *tu = reinterpret_cast<TOKEN_USER *>(buf.data());
        const DWORD sid_len = GetLengthSid(tu->User.Sid);
        if (!sid_len) return;
        sid_buf.resize(sid_len);
        if (!CopySid(sid_len, sid_buf.data(), tu->User.Sid)) return;
        LPWSTR s = nullptr;
        if (!ConvertSidToStringSidW(sid_buf.data(), &s) || !s) return;
        sid_str = s;
        LocalFree(s);
        // Restrict access strictly to the current user SID (protected DACL).
        const std::wstring sddl = L"D:P(A;;GA;;;" + sid_str + L")";
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.c_str(), SDDL_REVISION_1, &sd, nullptr)) {
            sd = nullptr;
            return;
        }
        sa.nLength = sizeof(sa);
        sa.lpSecurityDescriptor = sd;
        sa.bInheritHandle = FALSE;
        valid = true;
    }

    ~UserSecurity() {
        if (sd) LocalFree(sd);
    }
    UserSecurity(const UserSecurity &) = delete;
    UserSecurity &operator=(const UserSecurity &) = delete;

    bool matches_process(HANDLE proc) const {
        if (!valid || !proc) return false;
        HANDLE raw_tok = nullptr;
        if (!OpenProcessToken(proc, TOKEN_QUERY, &raw_tok)) return false;
        UniqueHandle tok(raw_tok);
        DWORD needed = 0;
        GetTokenInformation(tok.h, TokenUser, nullptr, 0, &needed);
        if (!needed) return false;
        std::vector<unsigned char> buf(needed);
        if (!GetTokenInformation(tok.h, TokenUser, buf.data(), needed, &needed)) return false;
        auto *tu = reinterpret_cast<TOKEN_USER *>(buf.data());
        return EqualSid(tu->User.Sid, const_cast<unsigned char *>(sid_buf.data())) != 0;
    }
};

const UserSecurity &current_user_security() {
    static const UserSecurity sec;
    return sec;
}

std::wstring get_env_wide(const wchar_t *name) {
    const DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
    if (!n) return {};
    std::wstring out(n, L'\0');
    const DWORD got = GetEnvironmentVariableW(name, out.data(), n);
    if (!got || got >= n) return {};
    out.resize(got);
    return out;
}

fs::path resolve_runtime_dir() {
    if (auto custom = get_env_wide(L"FULGUR_GPU_SESSION_DIR"); !custom.empty())
        return fs::path(custom) / L"fulgur";
    if (auto xdg = get_env_wide(L"XDG_RUNTIME_DIR"); !xdg.empty())
        return fs::path(xdg) / L"fulgur";
    if (auto local_app = get_env_wide(L"LOCALAPPDATA"); !local_app.empty())
        return fs::path(local_app) / L"Fulgur" / L"gpu";
    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec);
    if (!ec && !tmp.empty()) return tmp / L"fulgur-gpu";
    return {};
}

struct WorkerConfig {
    int device = 0;
    std::array<uint8_t, 16> digest{};
    fs::path dir_path;
    std::wstring pipe_name;
    std::wstring lock_name;
    fs::path caps_path;
    bool valid = false;
};

bool read_caps_file(const fs::path &path, fg::GpuProfile &out) {
    out = {};
    UniqueHandle h(CreateFileW(path.c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (!h) return false;
    FILE_BASIC_INFO binfo{};
    LARGE_INTEGER sz{};
    if (!GetFileInformationByHandleEx(h.h, FileBasicInfo, &binfo, sizeof(binfo)) ||
        (binfo.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
        !GetFileSizeEx(h.h, &sz) || sz.QuadPart <= 0 || sz.QuadPart > 256)
        return false;
    char buf[257]{};
    DWORD got = 0;
    if (!ReadFile(h.h, buf, sizeof(buf) - 1, &got, nullptr) || got == 0) return false;
    unsigned sm = 0, bus = 0, clk = 0;
    const int n = std::sscanf(buf, "%u %u %u", &sm, &bus, &clk);
    if (n < 1 || sm == 0) return false;
    out.sm_count = sm;
    out.bus_bits = n >= 2 ? bus : 0u;
    out.mem_clock_khz = n >= 3 ? clk : 0u;
    return true;
}

void write_caps_file(const fs::path &path, const fg::GpuProfile &prof) {
    if (path.empty()) return;
    std::error_code ec;
    if (!prof.known()) {
        fs::remove(path, ec);
        return;
    }
    fs::create_directories(path.parent_path(), ec);
    const fs::path tmp = path.parent_path() /
        (path.filename().wstring() + L".tmp." + std::to_wstring(GetCurrentProcessId()));
    UniqueHandle h(CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!h) {
        fs::remove(path, ec);
        return;
    }
    char buf[96];
    const int len = std::snprintf(buf, sizeof(buf), "%u %u %u\n",
                                  prof.sm_count, prof.bus_bits, prof.mem_clock_khz);
    DWORD written = 0;
    const bool ok = len > 0 && WriteFile(h.h, buf, DWORD(len), &written, nullptr) && written == DWORD(len);
    h.reset();
    if (ok && MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) return;
    fs::remove(tmp, ec);
    fs::remove(path, ec);
}

WorkerConfig resolve_config(const fs::path &exe_path, int device_arg) {
    WorkerConfig cfg;
    const auto &sec = current_user_security();
    if (!sec.valid) return cfg;
    cfg.dir_path = resolve_runtime_dir();
    if (cfg.dir_path.empty()) return cfg;
    cfg.device = device_arg < 0 ? 0 : device_arg;

    XXH3_state_t h;
    XXH3_128bits_reset(&h);
    auto add_str = [&](std::string_view s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        XXH3_128bits_update(&h, &len, sizeof(len));
        if (len) XXH3_128bits_update(&h, s.data(), len);
    };
    auto add_env = [&](const char *name) {
        add_str(name);
        const char *v = std::getenv(name);
        const uint8_t present = v ? 1u : 0u;
        XXH3_128bits_update(&h, &present, sizeof(present));
        if (v) add_str(std::string_view(v));
    };
    add_str("FGW2-WIN");
    add_str(fg_version_string());
    const uint32_t features = fg_build_features();
    XXH3_128bits_update(&h, &features, sizeof(features));
    XXH3_128bits_update(&h, &cfg.device, sizeof(cfg.device));
    add_str(wide_to_utf8(sec.sid_str));
    add_str(wide_to_utf8(cfg.dir_path.lexically_normal().wstring()));

    UniqueHandle eh(CreateFileW(exe_path.c_str(), FILE_READ_ATTRIBUTES,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    BY_HANDLE_FILE_INFORMATION fi{};
    if (eh && GetFileInformationByHandle(eh.h, &fi)) {
        const uint64_t meta[5] = {
            fi.dwVolumeSerialNumber,
            (uint64_t(fi.nFileIndexHigh) << 32) | fi.nFileIndexLow,
            (uint64_t(fi.nFileSizeHigh) << 32) | fi.nFileSizeLow,
            fi.ftLastWriteTime.dwLowDateTime,
            fi.ftLastWriteTime.dwHighDateTime,
        };
        XXH3_128bits_update(&h, meta, sizeof(meta));
    } else {
        add_str(wide_to_utf8(exe_path.wstring()));
    }
    add_env("CUDA_VISIBLE_DEVICES");
    add_env("CUDA_DEVICE_ORDER");
    add_env("CUDA_MODULE_LOADING");
    add_env("FULGUR_MAX_VRAM_MIB");
    add_env("FULGUR_THREADS");
    add_str("CUDA_DEVICE_MAX_CONNECTIONS");
    const char *mc = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    add_str(mc && *mc ? std::string_view(mc) : std::string_view("2"));

    const XXH128_hash_t hash = XXH3_128bits_digest(&h);
    put_u64(cfg.digest.data(), hash.low64);
    put_u64(cfg.digest.data() + 8, hash.high64);

    const std::string tag = hex16(cfg.digest);
    const std::wstring wtag = utf8_to_wide(tag);
    cfg.pipe_name = L"\\\\.\\pipe\\fulgur-gpu-" + wtag;
    cfg.lock_name = L"Local\\FulgurGpuLock-" + wtag;
    cfg.caps_path = cfg.dir_path / (L"w-" + wtag + L".caps");
    cfg.valid = true;
    return cfg;
}

bool wait_overlapped(HANDLE pipe, OVERLAPPED &ov, DWORD &transferred,
                     int timeout_ms, const std::atomic<int> *interrupted,
                     const std::atomic<bool> *cancel) {
    auto deadline = timeout_ms >= 0
        ? std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms)
        : std::chrono::steady_clock::time_point::max();
    for (;;) {
        if ((interrupted && interrupted->load(std::memory_order_relaxed)) ||
            (cancel && cancel->load(std::memory_order_relaxed))) {
            CancelIoEx(pipe, &ov);
            GetOverlappedResult(pipe, &ov, &transferred, TRUE);
            return false;
        }
        DWORD slice = 25;
        if (timeout_ms >= 0) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                CancelIoEx(pipe, &ov);
                GetOverlappedResult(pipe, &ov, &transferred, TRUE);
                return false;
            }
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            slice = static_cast<DWORD>(std::min<long long>(25, std::max<long long>(1, rem)));
        }
        const DWORD wr = WaitForSingleObject(ov.hEvent, slice);
        if (wr == WAIT_OBJECT_0) {
            return GetOverlappedResult(pipe, &ov, &transferred, FALSE) != 0;
        }
        if (wr != WAIT_TIMEOUT) {
            CancelIoEx(pipe, &ov);
            GetOverlappedResult(pipe, &ov, &transferred, TRUE);
            return false;
        }
    }
}

HANDLE tls_io_event() noexcept {
    thread_local UniqueHandle ev;
    if (!ev) ev.reset(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    return ev.h;
}

bool pipe_write_all(HANDLE pipe, const void *buf, size_t len,
                    const std::atomic<int> *interrupted = nullptr,
                    const std::atomic<bool> *cancel = nullptr,
                    int timeout_ms = 5000) {
    const auto *p = static_cast<const uint8_t *>(buf);
    HANDLE ev = tls_io_event();
    if (!ev) return false;
    size_t sent = 0;
    while (sent < len) {
        ResetEvent(ev);
        OVERLAPPED ov{};
        ov.hEvent = ev;
        DWORD n = 0;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - sent, 1u << 20));
        if (!WriteFile(pipe, p + sent, chunk, &n, &ov)) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) return false;
            if (!wait_overlapped(pipe, ov, n, timeout_ms, interrupted, cancel)) return false;
        }
        if (n == 0) return false;
        sent += n;
    }
    return true;
}

bool pipe_read_all(HANDLE pipe, void *buf, size_t len,
                   const std::atomic<int> *interrupted = nullptr,
                   const std::atomic<bool> *cancel = nullptr,
                   int timeout_ms = -1) {
    auto *p = static_cast<uint8_t *>(buf);
    HANDLE ev = tls_io_event();
    if (!ev) return false;
    size_t got = 0;
    while (got < len) {
        ResetEvent(ev);
        OVERLAPPED ov{};
        ov.hEvent = ev;
        DWORD n = 0;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - got, 1u << 20));
        if (!ReadFile(pipe, p + got, chunk, &n, &ov)) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) return false;
            if (!wait_overlapped(pipe, ov, n, timeout_ms, interrupted, cancel)) return false;
        }
        if (n == 0) return false;
        got += n;
    }
    return true;
}

HANDLE connect_pipe(const std::wstring &pipe_name, int busy_wait_ms = 250) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(busy_wait_ms);
    for (;;) {
        HANDLE h = CreateFileW(pipe_name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                               OPEN_EXISTING, FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                               nullptr);
        if (h != INVALID_HANDLE_VALUE) return h;
        const DWORD err = GetLastError();
        if (err != ERROR_PIPE_BUSY) return INVALID_HANDLE_VALUE;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return INVALID_HANDLE_VALUE;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        if (!WaitNamedPipeW(pipe_name.c_str(), static_cast<DWORD>(std::max<long long>(1, rem)))) {
            if (GetLastError() != ERROR_SEM_TIMEOUT) return INVALID_HANDLE_VALUE;
        }
    }
}

void append_arg(std::wstring &cmd, const std::wstring &arg) {
    if (!cmd.empty()) cmd.push_back(L' ');
    const bool quote = arg.empty() || arg.find_first_of(L" \t\n\v\"") != std::wstring::npos;
    if (!quote) {
        cmd += arg;
        return;
    }
    cmd.push_back(L'"');
    size_t bs = 0;
    for (wchar_t ch : arg) {
        if (ch == L'\\') {
            ++bs;
        } else if (ch == L'"') {
            cmd.append(bs * 2 + 1, L'\\');
            cmd.push_back(L'"');
            bs = 0;
        } else {
            if (bs) cmd.append(bs, L'\\');
            bs = 0;
            cmd.push_back(ch);
        }
    }
    if (bs) cmd.append(bs * 2, L'\\');
    cmd.push_back(L'"');
}

struct SpawnHandle {
    UniqueHandle ready_event;
    UniqueHandle proc_handle;
    UniqueHandle lock_mutex;
    bool owns_lock = false;
    bool already_running = false;
    bool contested = false;
    bool started = false;

    void release_lock() noexcept {
        if (owns_lock && lock_mutex) {
            ReleaseMutex(lock_mutex.h);
            owns_lock = false;
        }
        lock_mutex.reset();
    }
    ~SpawnHandle() { release_lock(); }
    SpawnHandle() = default;
    SpawnHandle(const SpawnHandle &) = delete;
    SpawnHandle &operator=(const SpawnHandle &) = delete;
    SpawnHandle(SpawnHandle &&o) noexcept
        : ready_event(std::move(o.ready_event)), proc_handle(std::move(o.proc_handle)),
          lock_mutex(std::move(o.lock_mutex)), owns_lock(o.owns_lock),
          already_running(o.already_running), contested(o.contested), started(o.started) {
        o.owns_lock = false;
    }
    SpawnHandle &operator=(SpawnHandle &&o) noexcept {
        if (this != &o) {
            release_lock();
            ready_event = std::move(o.ready_event);
            proc_handle = std::move(o.proc_handle);
            lock_mutex = std::move(o.lock_mutex);
            owns_lock = o.owns_lock;
            already_running = o.already_running;
            contested = o.contested;
            started = o.started;
            o.owns_lock = false;
        }
        return *this;
    }
};

SpawnHandle start_worker_async(const fs::path &exe_path, const WorkerConfig &cfg,
                               uint64_t idle_sec, uint64_t trim_sec, bool blocking_lock) {
    SpawnHandle handle;
    const auto &sec = current_user_security();
    if (!sec.valid) return handle;
    std::error_code ec;
    fs::create_directories(cfg.dir_path, ec);

    SECURITY_ATTRIBUTES sa = sec.sa;
    handle.lock_mutex.reset(CreateMutexW(&sa, FALSE, cfg.lock_name.c_str()));
    if (!handle.lock_mutex) return handle;
    const DWORD wr = WaitForSingleObject(handle.lock_mutex.h, blocking_lock ? 5000u : 0u);
    if (wr == WAIT_TIMEOUT) {
        if (!blocking_lock) {
            handle.contested = true;
            handle.started = true;
        }
        handle.lock_mutex.reset();
        return handle;
    }
    if (wr != WAIT_OBJECT_0 && wr != WAIT_ABANDONED) {
        handle.lock_mutex.reset();
        return handle;
    }
    handle.owns_lock = true;

    // Another client may have finished spawning while we waited on the mutex.
    {
        UniqueHandle probe(connect_pipe(cfg.pipe_name, 50));
        if (probe) {
            handle.already_running = true;
            handle.started = true;
            handle.release_lock();
            return handle;
        }
    }

    static std::atomic<uint64_t> ready_seq{0};
    const std::wstring event_name = L"Local\\FulgurGpuReady-" + utf8_to_wide(hex16(cfg.digest)) +
        L"-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
        std::to_wstring(ready_seq.fetch_add(1, std::memory_order_relaxed));
    handle.ready_event.reset(CreateEventW(&sa, TRUE, FALSE, event_name.c_str()));
    if (!handle.ready_event) {
        handle.release_lock();
        return handle;
    }

    const std::wstring exe_w = exe_path.wstring();
    std::wstring cmdline;
    append_arg(cmdline, exe_w);
    append_arg(cmdline, L"--internal-gpu-worker");
    append_arg(cmdline, cfg.pipe_name);
    append_arg(cmdline, std::to_wstring(cfg.device));
    append_arg(cmdline, std::to_wstring(idle_sec));
    append_arg(cmdline, std::to_wstring(trim_sec));
    append_arg(cmdline, utf8_to_wide(hex32(cfg.digest)));
    append_arg(cmdline, L"--ready-event");
    append_arg(cmdline, event_name);
    append_arg(cmdline, L"--caps-path");
    append_arg(cmdline, cfg.caps_path.wstring());

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    const DWORD base_flags = CREATE_NO_WINDOW | DETACHED_PROCESS;
    // Try breaking away from caller's Job Object first; fall back if caller's job forbids breakaway.
    BOOL created = CreateProcessW(exe_w.c_str(), cmdline.data(), nullptr, nullptr, FALSE,
                                  base_flags | CREATE_BREAKAWAY_FROM_JOB, nullptr, nullptr, &si, &pi);
    if (!created && GetLastError() == ERROR_ACCESS_DENIED) {
        std::wstring cmdline2 = cmdline;
        created = CreateProcessW(exe_w.c_str(), cmdline2.data(), nullptr, nullptr, FALSE,
                                 base_flags, nullptr, nullptr, &si, &pi);
    }
    if (!created) {
        handle.ready_event.reset();
        handle.release_lock();
        return handle;
    }
    CloseHandle(pi.hThread);
    handle.proc_handle.reset(pi.hProcess);
    handle.started = true;
    return handle;
}

bool spawn_worker(const fs::path &exe_path, const WorkerConfig &cfg,
                  uint64_t idle_sec, uint64_t trim_sec) {
    SpawnHandle h = start_worker_async(exe_path, cfg, idle_sec, trim_sec, true);
    if (!h.started) return false;
    if (h.already_running) return true;
    if (!h.ready_event || !h.proc_handle) return false;

    HANDLE waits[2] = {h.ready_event.h, h.proc_handle.h};
    const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, 5000);
    h.release_lock();
    if (wr == WAIT_OBJECT_0) {
        UniqueHandle probe(connect_pipe(cfg.pipe_name, 250));
        return bool(probe);
    }
    return false;
}

bool query_status(const WorkerConfig &cfg, StatusInfo &info) {
    info = {};
    info.device_ordinal = cfg.device;
    info.socket_path = wide_to_utf8(cfg.pipe_name);
    UniqueHandle pipe(connect_pipe(cfg.pipe_name, 100));
    if (!pipe) return false;
    WireRequest req{};
    req.op = kOpStatus;
    req.device = cfg.device;
    req.digest = cfg.digest;
    uint8_t raw_req[kReqWireSize];
    encode_req(req, raw_req);
    if (!pipe_write_all(pipe.h, raw_req, sizeof(raw_req))) return false;

    uint8_t raw_resp[kRespWireSize];
    if (!pipe_read_all(pipe.h, raw_resp, sizeof(raw_resp), nullptr, nullptr, 1000)) return false;
    WireResponse resp{};
    if (!decode_resp(raw_resp, resp) || resp.code != kRespOk) return false;
    std::string payload(resp.payload_len, '\0');
    if (resp.payload_len) {
        if (!pipe_read_all(pipe.h, payload.data(), payload.size(), nullptr, nullptr, 1000))
            return false;
    }
    info.running = true;
    info.busy = (resp.io_flags & 1u) != 0;
    info.trimmed = (resp.io_flags & 2u) != 0;
    info.context_ready = (resp.io_flags & 4u) != 0;
    info.pid = resp.fg_st;
    info.jobs_completed = resp.input_bytes;
    size_t pos = 0;
    auto next_line = [&]() -> std::string {
        if (pos >= payload.size()) return {};
        const size_t nl = payload.find('\n', pos);
        std::string line = nl == std::string::npos ? payload.substr(pos)
                                                   : payload.substr(pos, nl - pos);
        pos = nl == std::string::npos ? payload.size() : nl + 1;
        return line;
    };
    auto parse_u64 = [](const std::string &s) -> uint64_t {
        uint64_t v = 0;
        std::from_chars(s.data(), s.data() + s.size(), v);
        return v;
    };
    info.idle_elapsed_sec = parse_u64(next_line());
    info.trim_sec = parse_u64(next_line());
    info.idle_limit_sec = parse_u64(next_line());
    info.device_name = next_line();
    return true;
}

bool send_stop(const WorkerConfig &cfg) {
    UniqueHandle pipe(connect_pipe(cfg.pipe_name, 100));
    if (!pipe) return false;
    WireRequest req{};
    req.op = kOpStop;
    req.device = cfg.device;
    req.digest = cfg.digest;
    uint8_t raw_req[kReqWireSize];
    encode_req(req, raw_req);
    if (!pipe_write_all(pipe.h, raw_req, sizeof(raw_req))) return false;
    uint8_t raw_resp[kRespWireSize];
    (void)pipe_read_all(pipe.h, raw_resp, sizeof(raw_resp), nullptr, nullptr, 5000);
    pipe.reset();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (std::chrono::steady_clock::now() < deadline) {
        UniqueHandle probe(connect_pipe(cfg.pipe_name, 20));
        if (!probe) return true;
        Sleep(5);
    }
    return true;
}

struct WorkerStreamIO {
    HANDLE in_handle = INVALID_HANDLE_VALUE;
    HANDLE out_handle = INVALID_HANDLE_VALUE;
    bool test_only = false;
    uint64_t read_offset = 0;
    uint64_t read_limit = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    int sys_errno = 0;
    bool read_error = false;
    bool write_error = false;
    std::atomic<bool> *cancel = nullptr;
    std::vector<uint8_t> out_buf;
    size_t out_used = 0;

    bool flush_output() {
        if (test_only || out_used == 0) return true;
        size_t off = 0;
        while (off < out_used) {
            if (cancel && cancel->load(std::memory_order_relaxed)) return false;
            DWORD n = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(out_used - off, 1u << 24));
            if (!WriteFile(out_handle, out_buf.data() + off, chunk, &n, nullptr)) {
                sys_errno = int(GetLastError());
                write_error = true;
                return false;
            }
            if (n == 0) {
                sys_errno = ERROR_WRITE_FAULT;
                write_error = true;
                return false;
            }
            off += n;
        }
        out_used = 0;
        return true;
    }

    static fg_status read_cb(void *user, void *dst, size_t capacity, size_t *got) {
        auto &io = *static_cast<WorkerStreamIO *>(user);
        *got = 0;
        if (io.cancel && io.cancel->load(std::memory_order_relaxed)) return FG_IO_ERROR;
        if (io.input_bytes >= io.read_limit) return FG_OK;
        const DWORD want = static_cast<DWORD>(
            std::min<uint64_t>(std::min<size_t>(capacity, 1u << 24), io.read_limit - io.input_bytes));
        DWORD n = 0;
        if (!ReadFile(io.in_handle, dst, want, &n, nullptr)) {
            io.sys_errno = int(GetLastError());
            io.read_error = true;
            return FG_IO_ERROR;
        }
        io.input_bytes += n;
        *got = n;
        return FG_OK;
    }

    static fg_status write_cb(void *user, const void *src, size_t size) {
        auto &io = *static_cast<WorkerStreamIO *>(user);
        if (io.cancel && io.cancel->load(std::memory_order_relaxed)) return FG_IO_ERROR;
        io.output_bytes += size;
        if (io.test_only || size == 0) return FG_OK;
        const auto *bytes = static_cast<const uint8_t *>(src);
        if (size >= io.out_buf.size()) {
            if (!io.flush_output()) return FG_IO_ERROR;
            size_t off = 0;
            while (off < size) {
                if (io.cancel && io.cancel->load(std::memory_order_relaxed)) return FG_IO_ERROR;
                DWORD n = 0;
                const DWORD chunk = static_cast<DWORD>(std::min<size_t>(size - off, 1u << 24));
                if (!WriteFile(io.out_handle, bytes + off, chunk, &n, nullptr)) {
                    io.sys_errno = int(GetLastError());
                    io.write_error = true;
                    return FG_IO_ERROR;
                }
                if (n == 0) {
                    io.sys_errno = ERROR_WRITE_FAULT;
                    io.write_error = true;
                    return FG_IO_ERROR;
                }
                off += n;
            }
            return FG_OK;
        }
        if (io.out_used + size > io.out_buf.size()) {
            if (!io.flush_output()) return FG_IO_ERROR;
        }
        std::memcpy(io.out_buf.data() + io.out_used, bytes, size);
        io.out_used += size;
        return FG_OK;
    }
};

struct WorkerRuntime {
    int device = 0;
    std::string device_name;
    fg::GpuProfile gpu_profile{};
    bool context_ready = false;
    fg_encoder *encoders[3]{};
#ifdef FG_CUDA_DEVICE_API
    fg_cuda_decoder *decoder = nullptr;
#endif
    UniqueHandle shm_map;
    fg::byte *shm_base = nullptr;
    uint64_t shm_gen = 0;
    bool shm_pinned = false;
    std::atomic<bool> trimmed{false};
    bool fatal_gpu_error = false;

    void release_shm() noexcept {
        if (shm_base) {
            if (shm_pinned) {
                cudaHostUnregister(shm_base);
                cudaGetLastError();
                shm_pinned = false;
            }
            UnmapViewOfFile(shm_base);
            shm_base = nullptr;
        }
        shm_map.reset();
    }

    bool ensure_shm() {
        if (shm_map && shm_base) return true;
        const DWORD hi = static_cast<DWORD>(uint64_t(kShmTotalBytes) >> 32);
        const DWORD lo = static_cast<DWORD>(kShmTotalBytes & 0xffffffffu);
        UniqueHandle map(CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, hi, lo, nullptr));
        if (!map) return false;
        void *p = MapViewOfFile(map.h, FILE_MAP_ALL_ACCESS, 0, 0, kShmTotalBytes);
        if (!p) return false;
        shm_map = std::move(map);
        shm_base = static_cast<fg::byte *>(p);
        ++shm_gen;
        if (cudaHostRegister(shm_base, kShmTotalBytes, cudaHostRegisterDefault) == cudaSuccess) {
            shm_pinned = true;
        } else {
            cudaGetLastError();
            shm_pinned = false;
        }
        return true;
    }

    void shutdown() noexcept {
        release_shm();
#ifdef FG_CUDA_DEVICE_API
        if (decoder) {
            fg_cuda_decoder_destroy(decoder);
            decoder = nullptr;
        }
#endif
        for (auto &enc : encoders) {
            if (enc) {
                fg_encoder_destroy(enc);
                enc = nullptr;
            }
        }
        if (context_ready) {
            cudaDeviceReset();
            cudaGetLastError();
            context_ready = false;
        }
    }

    ~WorkerRuntime() { shutdown(); }

    static int preset_slot(fg_preset p) {
        if (p == FG_LZ) return 0;
        if (p == FG_FAST) return 1;
        if (p == FG_HIGH) return 2;
        return -1;
    }

    bool init_cuda(int dev) {
        device = dev;
        if (GetEnvironmentVariableW(L"CUDA_DEVICE_MAX_CONNECTIONS", nullptr, 0) == 0 &&
            GetLastError() == ERROR_ENVVAR_NOT_FOUND)
            _putenv_s("CUDA_DEVICE_MAX_CONNECTIONS", "2");
        if (cudaSetDevice(device) != cudaSuccess) return false;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            device_name = prop.name;
        } else {
            cudaGetLastError();
            device_name = "CUDA device " + std::to_string(device);
        }
        int sm = 0, bus = 0, clk = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && sm > 0)
            gpu_profile.sm_count = static_cast<unsigned>(sm);
        else
            cudaGetLastError();
        if (cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, device) == cudaSuccess && bus > 0)
            gpu_profile.bus_bits = static_cast<unsigned>(bus);
        else
            cudaGetLastError();
        if (cudaDeviceGetAttribute(&clk, cudaDevAttrMemoryClockRate, device) == cudaSuccess && clk > 0)
            gpu_profile.mem_clock_khz = static_cast<unsigned>(clk);
        else
            cudaGetLastError();
        fg_encoder *enc = nullptr;
        if (fg_encoder_create_with_backend(&enc, FG_HIGH, FG_BACKEND_CUDA, device) != FG_OK)
            return false;
        encoders[2] = enc;
        context_ready = true;
        return true;
    }

    fg_status acquire_encoder(fg_preset preset, fg_encoder *&out, bool &temporary) {
        out = nullptr;
        temporary = false;
        const int slot = preset_slot(preset);
        if (slot >= 0) {
            if (!encoders[slot]) {
                const auto st = fg_encoder_create_with_backend(&encoders[slot], preset,
                                                               FG_BACKEND_CUDA, device);
                if (st != FG_OK) {
                    if (st == FG_GPU_ERROR) fatal_gpu_error = true;
                    return st;
                }
            }
            out = encoders[slot];
            return FG_OK;
        }
        const auto st = fg_encoder_create_with_backend(&out, preset, FG_BACKEND_CUDA, device);
        if (st != FG_OK) {
            if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            return st;
        }
        temporary = true;
        return FG_OK;
    }

    void trim() {
        release_shm();
        bool all_ok = true;
        for (auto &enc : encoders) {
            if (!enc) continue;
            const auto st = fg_encoder_trim(enc);
            if (st != FG_OK) {
                all_ok = false;
                fg_encoder_destroy(enc);
                enc = nullptr;
                if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            }
        }
#ifdef FG_CUDA_DEVICE_API
        if (decoder) {
            const auto st = fg_cuda_decoder_trim(decoder);
            if (st != FG_OK) {
                all_ok = false;
                fg_cuda_decoder_destroy(decoder);
                decoder = nullptr;
                if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            }
        }
#endif
        trimmed.store(all_ok, std::memory_order_release);
    }

    void execute_shm_encode(HANDLE client_pipe, HANDLE client_proc, const WireRequest &req,
                            std::atomic<bool> &cancel) noexcept try {
        auto send_reject = [&](uint16_t code, fg_status st) {
            WireResponse resp{};
            resp.code = code;
            resp.fg_st = static_cast<uint32_t>(st);
            uint8_t raw_resp[kRespWireSize];
            encode_resp(resp, raw_resp);
            pipe_write_all(client_pipe, raw_resp, sizeof(raw_resp));
        };

        const auto preset = static_cast<fg_preset>(req.preset);
        if (preset_slot(preset) < 0 || req.input_size != kShmTotalBytes || !client_proc) {
            send_reject(kRespRejected, FG_INVALID_ARGUMENT);
            return;
        }
        if (cudaSetDevice(device) != cudaSuccess) {
            fatal_gpu_error = true;
            send_reject(kRespError, FG_GPU_ERROR);
            return;
        }
        trimmed.store(false, std::memory_order_release);

        fg_encoder *enc = nullptr;
        bool temporary = false;
        const auto est = acquire_encoder(preset, enc, temporary);
        if (est != FG_OK || !enc) {
            send_reject(kRespError, est);
            return;
        }
        if (!ensure_shm()) {
            send_reject(kRespError, FG_NO_MEMORY);
            return;
        }
        HANDLE dup_shm = nullptr;
        if (!DuplicateHandle(GetCurrentProcess(), shm_map.h, client_proc, &dup_shm,
                             FILE_MAP_READ | FILE_MAP_WRITE, FALSE, 0)) {
            send_reject(kRespError, FG_NO_MEMORY);
            return;
        }
        const bool two_lanes = (fg::encoder_prepare_lane(enc, 1u) == FG_OK);

        WireResponse ok{};
        ok.code = kRespOk;
        ok.fg_st = FG_OK;
        ok.backend = FG_BACKEND_CUDA;
        ok.input_bytes = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dup_shm));
        ok.output_bytes = shm_gen;
        uint8_t raw_ok[kRespWireSize];
        encode_resp(ok, raw_ok);
        if (!pipe_write_all(client_pipe, raw_ok, sizeof(raw_ok))) return;

        UniqueHandle done_ev(CreateEventW(nullptr, FALSE, FALSE, nullptr));
        UniqueHandle read_ev(CreateEventW(nullptr, TRUE, FALSE, nullptr));
        if (!done_ev || !read_ev) return;

        const bool pinned_shm = shm_pinned;
        struct LaneJob {
            fg_encoder *enc = nullptr;
            unsigned lane = 0;
            const fg::byte *in = nullptr;
            unsigned raw = 0;
            fg::byte *out = nullptr;
            unsigned packed = 0;
            fg_status status = FG_OK;
            uint32_t slot = 0;
            uint32_t seq = 0;
            bool pinned = false;
            HANDLE notify_ev = nullptr;
            std::atomic<bool> finished{false};
        };
        auto run_lane = [](LaneJob &j) {
            j.status = fg::encoder_compress_batch_records(
                j.enc, j.lane, j.in, j.raw, j.out, kShmOutCap, &j.packed, j.pinned);
            j.finished.store(true, std::memory_order_release);
            if (j.notify_ev) SetEvent(j.notify_ev);
        };
        using LaneWorker = fg::StreamJobWorker<LaneJob, decltype(run_lane)>;
        std::optional<LaneWorker> workers[2];
        LaneJob jobs[2];
        bool lane_busy[2]{false, false};
        unsigned active_lanes = 1u;
        fg::start_stream_worker(workers[0], run_lane);
        if (two_lanes && workers[0] && fg::start_stream_worker(workers[1], run_lane))
            active_lanes = 2u;

        unsigned order[2]{};
        unsigned q_head = 0, q_count = 0;
        bool eof = false;
        ShmBatchMsg eof_msg{};

        // Keep an async ReadFile armed for the next 16-byte ShmBatchMsg so
        // WaitForMultipleObjects wakes immediately on either client message or lane done!
        uint8_t msg_buf[sizeof(ShmBatchMsg)]{};
        size_t msg_got = 0;
        bool read_pending = false;
        OVERLAPPED read_ov{};

        auto cancel_pending_read = [&]() {
            if (read_pending) {
                CancelIoEx(client_pipe, &read_ov);
                DWORD tr = 0;
                GetOverlappedResult(client_pipe, &read_ov, &tr, TRUE);
                read_pending = false;
            }
        };

        auto arm_read = [&]() -> bool {
            while (msg_got < sizeof(ShmBatchMsg) && !read_pending) {
                ResetEvent(read_ev.h);
                read_ov = {};
                read_ov.hEvent = read_ev.h;
                DWORD n = 0;
                if (ReadFile(client_pipe, msg_buf + msg_got,
                             DWORD(sizeof(ShmBatchMsg) - msg_got), &n, &read_ov)) {
                    if (n == 0) return false;
                    msg_got += n;
                } else {
                    const DWORD err = GetLastError();
                    if (err == ERROR_IO_PENDING) {
                        read_pending = true;
                        return true;
                    }
                    return false;
                }
            }
            return true;
        };

        auto drain_oldest = [&]() -> bool {
            const unsigned l = order[q_head];
            q_head = (q_head + 1u) & 1u;
            --q_count;
            if (workers[l]) workers[l]->wait();
            lane_busy[l] = false;
            const auto &j = jobs[l];
            if (j.status == FG_GPU_ERROR) fatal_gpu_error = true;
            if (j.status != FG_OK) {
                for (unsigned i = 0; i < 2; ++i) {
                    if (lane_busy[i]) {
                        if (workers[i]) workers[i]->wait();
                        lane_busy[i] = false;
                    }
                }
                q_count = 0;
            }
            ShmBatchMsg reply{j.slot, j.packed, static_cast<uint32_t>(j.status), j.seq};
            if (!pipe_write_all(client_pipe, &reply, sizeof(reply), nullptr, &cancel)) return false;
            return j.status == FG_OK;
        };

        bool ok_loop = true;
        while (ok_loop && !cancel.load(std::memory_order_relaxed)) {
            while (q_count > 0 && jobs[order[q_head]].finished.load(std::memory_order_acquire)) {
                if (!drain_oldest()) { ok_loop = false; break; }
            }
            if (!ok_loop) break;
            if (eof) {
                if (q_count > 0) {
                    if (!drain_oldest()) break;
                    continue;
                }
                ShmBatchMsg ack{eof_msg.slot, 0u, FG_OK, eof_msg.seq};
                pipe_write_all(client_pipe, &ack, sizeof(ack), nullptr, &cancel);
                break;
            }
            if (q_count == active_lanes) {
                if (!drain_oldest()) break;
                continue;
            }

            if (!arm_read()) break;
            if (msg_got < sizeof(ShmBatchMsg)) {
                HANDLE waits[2] = {read_ev.h, done_ev.h};
                const DWORD nwait = q_count > 0 ? 2u : 1u;
                const DWORD wr = WaitForMultipleObjects(nwait, waits, FALSE, 50);
                if (wr == WAIT_OBJECT_0) {
                    DWORD tr = 0;
                    read_pending = false;
                    if (!GetOverlappedResult(client_pipe, &read_ov, &tr, FALSE) || tr == 0) break;
                    msg_got += tr;
                    if (msg_got < sizeof(ShmBatchMsg)) continue;
                } else {
                    continue;
                }
            }

            ShmBatchMsg msg{};
            std::memcpy(&msg, msg_buf, sizeof(msg));
            msg_got = 0;
            if (msg.bytes == 0u) {
                eof = true;
                eof_msg = msg;
                continue;
            }
            if (msg.slot >= kShmSlots || msg.bytes > kShmInBytes) {
                ShmBatchMsg err{msg.slot, 0u, FG_INVALID_ARGUMENT, msg.seq};
                pipe_write_all(client_pipe, &err, sizeof(err));
                break;
            }
            const unsigned l = lane_busy[0] ? 1u : 0u;
            auto &j = jobs[l];
            j.enc = enc;
            j.lane = l;
            j.in = shm_base + size_t(msg.slot) * kShmSlotStride;
            j.raw = msg.bytes;
            j.out = shm_base + size_t(msg.slot) * kShmSlotStride + kShmInBytes;
            j.packed = 0;
            j.status = FG_OK;
            j.slot = msg.slot;
            j.seq = msg.seq;
            j.pinned = pinned_shm;
            j.notify_ev = done_ev.h;
            j.finished.store(false, std::memory_order_relaxed);
            lane_busy[l] = true;
            order[(q_head + q_count) & 1u] = l;
            ++q_count;
            if (workers[l]) workers[l]->submit(j);
            else run_lane(j);
        }
        cancel_pending_read();
        for (unsigned i = 0; i < 2; ++i)
            if (workers[i]) workers[i]->wait();
    } catch (...) {
        fatal_gpu_error = true;
    }

    WireResponse execute(const WireRequest &req, HANDLE in_h, HANDLE out_h,
                         std::atomic<bool> &cancel) noexcept try {
        WireResponse resp{};
        resp.code = kRespOk;
        WorkerStreamIO io;
        io.in_handle = in_h;
        io.out_handle = out_h;
        io.test_only = (req.op == kOpTest) || ((req.flags & kFlagTestOnly) != 0);
        io.read_offset = req.input_offset;
        io.read_limit = req.input_size;
        io.cancel = &cancel;
        if (!io.test_only) io.out_buf.resize(256u << 10);

        LARGE_INTEGER off_li{};
        off_li.QuadPart = static_cast<LONGLONG>(req.input_offset);
        if (!SetFilePointerEx(in_h, off_li, nullptr, FILE_BEGIN)) {
            resp.fg_st = FG_IO_ERROR;
            resp.sys_errno = int(GetLastError());
            resp.io_flags = kIoReadErr;
            return resp;
        }
        if (cudaSetDevice(device) != cudaSuccess) {
            resp.fg_st = FG_GPU_ERROR;
            fatal_gpu_error = true;
            return resp;
        }
        trimmed.store(false, std::memory_order_release);

        if (req.op == kOpEncode) {
            const auto preset = static_cast<fg_preset>(req.preset);
            fg_encoder *enc = nullptr;
            bool temporary = false;
            const auto est = acquire_encoder(preset, enc, temporary);
            if (est != FG_OK) {
                resp.fg_st = static_cast<uint32_t>(est);
                return resp;
            }
            const bool checked = (req.flags & kFlagChecked) != 0;
            const bool pipelined = (req.flags & kFlagPipelined) != 0;
            fg_status st = FG_OK;
            if (checked) {
                st = fg_compress_stream_checked(enc, WorkerStreamIO::read_cb,
                                                WorkerStreamIO::write_cb, &io, pipelined ? 1 : 0);
            } else if (pipelined) {
                st = fg_compress_stream_pipelined(enc, WorkerStreamIO::read_cb,
                                                  WorkerStreamIO::write_cb, &io);
            } else {
                st = fg_compress_stream(enc, WorkerStreamIO::read_cb,
                                        WorkerStreamIO::write_cb, &io);
            }
            if (st == FG_OK && !io.flush_output()) st = FG_IO_ERROR;
            if (temporary && enc) fg_encoder_destroy(enc);
            if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            resp.fg_st = static_cast<uint32_t>(st);
            resp.backend = static_cast<uint32_t>(FG_BACKEND_CUDA);
            resp.input_bytes = io.input_bytes;
            resp.output_bytes = io.output_bytes;
            resp.sys_errno = io.sys_errno;
            resp.io_flags = (io.read_error ? kIoReadErr : 0u) | (io.write_error ? kIoWriteErr : 0u);
            return resp;
        }

        if (req.op == kOpDecode || req.op == kOpTest) {
#ifdef FG_CUDA_DEVICE_API
            if (!decoder) {
                const auto st = fg_cuda_decoder_create(&decoder);
                if (st != FG_OK) {
                    resp.fg_st = static_cast<uint32_t>(st);
                    if (st == FG_GPU_ERROR) fatal_gpu_error = true;
                    return resp;
                }
            }
            fg_backend used = FG_BACKEND_NONE;
            fg_status st = fg_cuda_decompress_stream(decoder, WorkerStreamIO::read_cb,
                                                     WorkerStreamIO::write_cb, &io, &used);
            if (st == FG_OK && !io.flush_output()) st = FG_IO_ERROR;
            if (st == FG_GPU_ERROR || st == FG_NO_MEMORY) {
                fg_cuda_decoder_destroy(decoder);
                decoder = nullptr;
            }
            if (st == FG_GPU_ERROR) fatal_gpu_error = true;
            resp.fg_st = static_cast<uint32_t>(st);
            resp.backend = static_cast<uint32_t>(used == FG_BACKEND_NONE ? FG_BACKEND_CPU : used);
            resp.input_bytes = io.input_bytes;
            resp.output_bytes = io.output_bytes;
            resp.sys_errno = io.sys_errno;
            resp.io_flags = (io.read_error ? kIoReadErr : 0u) | (io.write_error ? kIoWriteErr : 0u);
            return resp;
#else
            resp.code = kRespRejected;
            resp.fg_st = FG_UNSUPPORTED;
            return resp;
#endif
        }

        resp.code = kRespRejected;
        resp.fg_st = FG_INVALID_ARGUMENT;
        return resp;
    } catch (const std::bad_alloc &) {
        WireResponse resp{};
        resp.code = kRespOk;
        resp.fg_st = FG_NO_MEMORY;
        return resp;
    } catch (...) {
        WireResponse resp{};
        resp.code = kRespOk;
        resp.fg_st = FG_GPU_ERROR;
        fatal_gpu_error = true;
        return resp;
    }
};

fg_status fill_from_reader(fg_read_fn reader, void *user, fg::byte *dst, size_t cap, size_t &total) {
    total = 0;
    while (total < cap) {
        size_t got = 0;
        const auto st = reader(user, dst + total, cap - total, &got);
        if (st != FG_OK) return st;
        if (got > cap - total) return FG_IO_ERROR;
        if (got == 0) break;
        total += got;
    }
    return FG_OK;
}

} // namespace

bool is_running(const fs::path &exe_path, int device) {
    const auto cfg = resolve_config(exe_path, device);
    if (!cfg.valid) return false;
    UniqueHandle h(connect_pipe(cfg.pipe_name, 0));
    return bool(h);
}

fg::GpuProfile warm_gpu_profile(const fs::path &exe_path, int device) {
    fg::GpuProfile prof{};
    const auto cfg = resolve_config(exe_path, device);
    if (!cfg.valid) return prof;
    (void)read_caps_file(cfg.caps_path, prof);
    return prof;
}

JobResult run_job(const fs::path &exe_path, DaemonPolicy policy,
                  const JobRequest &req, const std::atomic<int> &interrupted,
                  bool allow_spawn) {
    JobResult res{};
    if (policy == DaemonPolicy::Disabled) return res;
    if (req.in_fd < 0 || (!req.test_only && req.out_fd < 0)) return res;

    const auto in_h = reinterpret_cast<HANDLE>(_get_osfhandle(req.in_fd));
    const auto out_h = req.test_only ? INVALID_HANDLE_VALUE
                                     : reinterpret_cast<HANDLE>(_get_osfhandle(req.out_fd));
    if (in_h == INVALID_HANDLE_VALUE || (!req.test_only && out_h == INVALID_HANDLE_VALUE))
        return res;

    const auto cfg = resolve_config(exe_path, req.device);
    if (!cfg.valid) return res;

    UniqueHandle pipe(connect_pipe(cfg.pipe_name, 50));
    if (!pipe && allow_spawn) {
        const uint64_t idle_sec = env_u64_pair("FULGUR_GPU_IDLE_SECONDS", "FULGUR_DAEMON_IDLE_SECONDS",
                                               kDefaultAutoIdleSec);
        const uint64_t trim_sec = env_u64_pair("FULGUR_GPU_TRIM_SECONDS", "FULGUR_DAEMON_TRIM_SECONDS",
                                               kDefaultTrimSec);
        if (spawn_worker(exe_path, cfg, idle_sec, trim_sec)) {
            pipe.reset(connect_pipe(cfg.pipe_name, 250));
        }
    }
    if (!pipe) return res;

    WireRequest wreq{};
    wreq.op = req.decode ? (req.test_only ? kOpTest : kOpDecode) : kOpEncode;
    wreq.preset = static_cast<uint32_t>(req.preset);
    wreq.flags = (req.checked ? kFlagChecked : 0u) |
                 (req.pipelined ? kFlagPipelined : 0u) |
                 (req.test_only ? kFlagTestOnly : 0u);
    wreq.device = cfg.device;
    wreq.input_offset = req.input_offset;
    wreq.input_size = req.input_size;
    wreq.digest = cfg.digest;

    uint8_t packet[kReqWireSize + 16u]{};
    encode_req(wreq, packet);
    put_u64(packet + kReqWireSize, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(in_h)));
    put_u64(packet + kReqWireSize + 8u, req.test_only ? 0u
            : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out_h)));
    if (!pipe_write_all(pipe.h, packet, sizeof(packet), &interrupted)) return res;

    uint8_t raw_resp[kRespWireSize];
    if (!pipe_read_all(pipe.h, raw_resp, sizeof(raw_resp), &interrupted, nullptr, -1)) {
        if (interrupted.load(std::memory_order_relaxed)) {
            // Notify the worker immediately via the 1-byte cancel probe and wait briefly
            // for it to abort and close its duplicated file handles before ~Staging() unlinks.
            const uint8_t cancel_byte = 1u;
            (void)pipe_write_all(pipe.h, &cancel_byte, 1u, nullptr, nullptr, 100);
            uint8_t drain[kRespWireSize];
            (void)pipe_read_all(pipe.h, drain, sizeof(drain), nullptr, nullptr, 1500);
            res.outcome = Outcome::Completed;
            res.status = FG_IO_ERROR;
            return res;
        }
        res.outcome = Outcome::Indeterminate;
        return res;
    }
    WireResponse wresp{};
    if (!decode_resp(raw_resp, wresp)) {
        res.outcome = Outcome::Indeterminate;
        return res;
    }
    if (wresp.code == kRespBusy || wresp.code == kRespRejected) return res;
    res.outcome = Outcome::Completed;
    res.status = static_cast<fg_status>(wresp.fg_st);
    res.backend = static_cast<fg_backend>(wresp.backend);
    res.input_bytes = wresp.input_bytes;
    res.output_bytes = wresp.output_bytes;
    res.read_error = (wresp.io_flags & kIoReadErr) != 0;
    res.write_error = (wresp.io_flags & kIoWriteErr) != 0;
    if (wresp.sys_errno) res.io_error = std::error_code(wresp.sys_errno, std::system_category());
    return res;
}

struct RemoteHybridClient::Impl {
    fs::path exe_path;
    WorkerConfig cfg;
    const std::atomic<int> &interrupted;
    bool warm_initial = false;
    bool ready = false;
    bool failed = false;
    bool spawn_attempted = false;
    fg::GpuProfile cached_profile{};
    SpawnHandle spawn;
    std::chrono::steady_clock::time_point spawn_deadline{};
    UniqueHandle shm_map;
    fg::byte *shm_base = nullptr;
    uint64_t shm_gen = 0;

    Impl(const fs::path &exe, int device, const std::atomic<int> &intr)
        : exe_path(exe), cfg(resolve_config(exe, device)), interrupted(intr) {
        if (cfg.valid) {
            UniqueHandle probe(connect_pipe(cfg.pipe_name, 0));
            if (probe) {
                warm_initial = true;
                ready = true;
                (void)read_caps_file(cfg.caps_path, cached_profile);
            }
        }
    }

    ~Impl() {
        if (shm_base) {
            UnmapViewOfFile(shm_base);
            shm_base = nullptr;
        }
    }

    bool gpu_profile(fg::GpuProfile *out) {
        if (!out) return false;
        if (!cached_profile.known() && ready && cfg.valid)
            (void)read_caps_file(cfg.caps_path, cached_profile);
        *out = cached_profile;
        return cached_profile.known();
    }

    bool attach_worker_shm(HANDLE h, uint64_t gen) {
        if (!h || h == INVALID_HANDLE_VALUE) return false;
        if (shm_base && shm_gen == gen && gen != 0) {
            CloseHandle(h);
            return true;
        }
        void *p = MapViewOfFile(h, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, kShmTotalBytes);
        if (!p) {
            CloseHandle(h);
            return false;
        }
        if (shm_base) UnmapViewOfFile(shm_base);
        shm_map.reset(h);
        shm_base = static_cast<fg::byte *>(p);
        shm_gen = gen;
        return true;
    }

    void start_async() {
        if (ready || failed || spawn_attempted || !cfg.valid) return;
        spawn_attempted = true;
        UniqueHandle probe(connect_pipe(cfg.pipe_name, 0));
        if (probe) {
            ready = true;
            return;
        }
        const uint64_t idle_sec = env_u64_pair("FULGUR_GPU_IDLE_SECONDS", "FULGUR_DAEMON_IDLE_SECONDS",
                                               kDefaultAutoIdleSec);
        const uint64_t trim_sec = env_u64_pair("FULGUR_GPU_TRIM_SECONDS", "FULGUR_DAEMON_TRIM_SECONDS",
                                               kDefaultTrimSec);
        spawn = start_worker_async(exe_path, cfg, idle_sec, trim_sec, false);
        spawn_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
        if (!spawn.started) {
            failed = true;
        } else if (spawn.already_running) {
            ready = true;
        }
    }

    bool poll_ready() {
        if (ready) return true;
        if (failed || !cfg.valid) return false;
        if (!spawn_attempted) {
            UniqueHandle probe(connect_pipe(cfg.pipe_name, 0));
            if (probe) {
                ready = true;
                return true;
            }
            return false;
        }
        if (spawn.ready_event && spawn.proc_handle) {
            HANDLE waits[2] = {spawn.ready_event.h, spawn.proc_handle.h};
            const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, 0);
            if (wr == WAIT_OBJECT_0) {
                spawn.ready_event.reset();
                spawn.proc_handle.reset();
                spawn.release_lock();
                ready = true;
                return true;
            }
            if (wr == WAIT_OBJECT_0 + 1 || std::chrono::steady_clock::now() >= spawn_deadline) {
                spawn.ready_event.reset();
                spawn.proc_handle.reset();
                spawn.release_lock();
                failed = true;
            }
            return false;
        }
        if (spawn.contested) {
            UniqueHandle probe(connect_pipe(cfg.pipe_name, 0));
            if (probe) {
                ready = true;
                return true;
            }
            if (std::chrono::steady_clock::now() >= spawn_deadline) failed = true;
            return false;
        }
        return false;
    }

    bool wait_ready() {
        if (!spawn_attempted && !ready) start_async();
        while (!ready && !failed) {
            if (interrupted.load(std::memory_order_relaxed)) {
                failed = true;
                return false;
            }
            if (poll_ready()) return true;
            if (failed) return false;
            if (spawn.ready_event && spawn.proc_handle) {
                HANDLE waits[2] = {spawn.ready_event.h, spawn.proc_handle.h};
                WaitForMultipleObjects(2, waits, FALSE, 50);
            } else {
                Sleep(5);
            }
        }
        return ready;
    }

    fg_status stream_remainder(fg_preset preset, const fg::byte *first_buf, size_t first_size,
                               fg_read_fn reader, fg_write_fn writer, void *io_user,
                               fg::HybridCpuBatchFn cpu_batch, void *cpu_ctx,
                               uint64_t *gpu_bytes, uint64_t *cpu_fallback_bytes) {
        if (gpu_bytes) *gpu_bytes = 0;
        if (cpu_fallback_bytes) *cpu_fallback_bytes = 0;
        if (!cfg.valid) return FG_UNSUPPORTED;

        UniqueHandle pipe(connect_pipe(cfg.pipe_name, 50));
        if (!pipe) {
            ready = false;
            return FG_UNSUPPORTED;
        }

        WireRequest wreq{};
        wreq.op = kOpShmEncode;
        wreq.preset = static_cast<uint32_t>(preset);
        wreq.device = cfg.device;
        wreq.input_size = kShmTotalBytes;
        wreq.digest = cfg.digest;
        uint8_t raw_req[kReqWireSize];
        encode_req(wreq, raw_req);
        if (!pipe_write_all(pipe.h, raw_req, sizeof(raw_req), &interrupted)) {
            ready = false;
            return FG_UNSUPPORTED;
        }

        uint8_t raw_resp[kRespWireSize];
        if (!pipe_read_all(pipe.h, raw_resp, sizeof(raw_resp), &interrupted, nullptr, 2000)) {
            if (interrupted.load(std::memory_order_relaxed)) return FG_IO_ERROR;
            ready = false;
            return FG_UNSUPPORTED;
        }
        WireResponse wresp{};
        if (!decode_resp(raw_resp, wresp) || wresp.code != kRespOk || !wresp.input_bytes) {
            return FG_UNSUPPORTED;
        }
        const auto dup_h = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(wresp.input_bytes));
        if (!attach_worker_shm(dup_h, wresp.output_bytes)) return FG_UNSUPPORTED;

        struct Pending {
            uint32_t slot = 0;
            uint32_t raw = 0;
            uint32_t seq = 0;
        };
        Pending queue[kShmSlots];
        unsigned q_head = 0, q_count = 0;
        uint32_t next_seq = 0;
        bool eof = (first_size < kShmInBytes);
        uint64_t batches_written = 0;

        auto slot_in = [&](uint32_t s) -> fg::byte * { return shm_base + size_t(s) * kShmSlotStride; };
        auto slot_out = [&](uint32_t s) -> fg::byte * { return shm_base + size_t(s) * kShmSlotStride + kShmInBytes; };

        auto submit_slot = [&](uint32_t slot, uint32_t raw) -> bool {
            const uint32_t seq = next_seq++;
            ShmBatchMsg msg{slot, raw, 0u, seq};
            if (!pipe_write_all(pipe.h, &msg, sizeof(msg), &interrupted)) return false;
            queue[(q_head + q_count) % kShmSlots] = {slot, raw, seq};
            ++q_count;
            return true;
        };

        auto finish_on_cpu = [&]() -> fg_status {
            if (!cpu_batch) return FG_GPU_ERROR;
            std::unique_ptr<fg::byte[]> cpu_out(new (std::nothrow) fg::byte[kShmOutCap]);
            if (!cpu_out) return FG_NO_MEMORY;
            while (q_count > 0) {
                const Pending p = queue[q_head];
                q_head = (q_head + 1u) % kShmSlots;
                --q_count;
                unsigned packed = 0;
                const auto cs = cpu_batch(cpu_ctx, slot_in(p.slot), p.raw,
                                          cpu_out.get(), kShmOutCap, &packed);
                if (cs != FG_OK) return cs;
                const auto ws = writer(io_user, cpu_out.get(), packed);
                if (ws != FG_OK) return ws;
                if (cpu_fallback_bytes) *cpu_fallback_bytes += p.raw;
            }
            if (!eof) {
                std::unique_ptr<fg::byte[]> cpu_in(new (std::nothrow) fg::byte[kShmInBytes]);
                if (!cpu_in) return FG_NO_MEMORY;
                while (!eof) {
                    size_t got = 0;
                    const auto rs = fill_from_reader(reader, io_user, cpu_in.get(), kShmInBytes, got);
                    if (rs != FG_OK) return rs;
                    if (got < kShmInBytes) eof = true;
                    if (got == 0) break;
                    unsigned packed = 0;
                    const auto cs = cpu_batch(cpu_ctx, cpu_in.get(), unsigned(got),
                                              cpu_out.get(), kShmOutCap, &packed);
                    if (cs != FG_OK) return cs;
                    const auto ws = writer(io_user, cpu_out.get(), packed);
                    if (ws != FG_OK) return ws;
                    if (cpu_fallback_bytes) *cpu_fallback_bytes += got;
                }
            }
            return FG_OK;
        };

        uint32_t next_slot = 0u;
        if (first_size > 0) {
            std::memcpy(slot_in(0), first_buf, first_size);
            if (!submit_slot(0, static_cast<uint32_t>(first_size))) {
                ready = false;
                return batches_written == 0 ? FG_UNSUPPORTED : finish_on_cpu();
            }
            next_slot = 1u;
        }

        while (q_count > 0 || !eof) {
            while (!eof && q_count < kShmSlots) {
                if (q_count >= 2u) {
                    DWORD avail = 0;
                    if (PeekNamedPipe(pipe.h, nullptr, 0, nullptr, &avail, nullptr) &&
                        avail >= sizeof(ShmBatchMsg))
                        break;
                }
                size_t got = 0;
                const auto rs = fill_from_reader(reader, io_user, slot_in(next_slot), kShmInBytes, got);
                if (rs != FG_OK) return rs;
                if (got < kShmInBytes) eof = true;
                if (got > 0) {
                    if (!submit_slot(next_slot, static_cast<uint32_t>(got))) {
                        ready = false;
                        queue[(q_head + q_count) % kShmSlots] = {next_slot, static_cast<uint32_t>(got), next_seq++};
                        ++q_count;
                        return finish_on_cpu();
                    }
                    next_slot = (next_slot + 1u) % kShmSlots;
                }
            }
            if (q_count == 0) break;

            const Pending oldest = queue[q_head];
            ShmBatchMsg reply{};
            if (!pipe_read_all(pipe.h, &reply, sizeof(reply), &interrupted)) {
                if (interrupted.load(std::memory_order_relaxed)) return FG_IO_ERROR;
                ready = false;
                return (batches_written == 0 && !cpu_batch) ? FG_UNSUPPORTED : finish_on_cpu();
            }
            if (reply.slot != oldest.slot || reply.seq != oldest.seq ||
                reply.status != FG_OK || reply.bytes > kShmOutCap) {
                ready = false;
                return (batches_written == 0 && !cpu_batch) ? FG_UNSUPPORTED : finish_on_cpu();
            }
            q_head = (q_head + 1u) % kShmSlots;
            --q_count;
            const auto ws = writer(io_user, slot_out(oldest.slot), reply.bytes);
            if (ws != FG_OK) return ws;
            ++batches_written;
            if (gpu_bytes) *gpu_bytes += oldest.raw;
        }

        ShmBatchMsg fin{0u, 0u, 0u, next_seq++};
        if (pipe_write_all(pipe.h, &fin, sizeof(fin))) {
            ShmBatchMsg ack{};
            (void)pipe_read_all(pipe.h, &ack, sizeof(ack), nullptr, nullptr, 500);
        }
        return FG_OK;
    }
};

RemoteHybridClient::RemoteHybridClient(const fs::path &exe_path, int device,
                                       const std::atomic<int> &interrupted)
    : impl_(std::make_unique<Impl>(exe_path, device, interrupted)) {}

RemoteHybridClient::~RemoteHybridClient() = default;
bool RemoteHybridClient::valid() const noexcept { return impl_ && impl_->cfg.valid; }
bool RemoteHybridClient::warm_at_start() const noexcept { return impl_ && impl_->warm_initial; }

fg::HybridRemoteProvider RemoteHybridClient::provider() noexcept {
    fg::HybridRemoteProvider p{};
    p.user = impl_.get();
    p.start_async = [](void *u) { static_cast<Impl *>(u)->start_async(); };
    p.is_ready = [](void *u) { return static_cast<Impl *>(u)->poll_ready(); };
    p.has_failed = [](void *u) { return static_cast<Impl *>(u)->failed; };
    p.wait_ready = [](void *u) { return static_cast<Impl *>(u)->wait_ready(); };
    p.gpu_profile = [](void *u, fg::GpuProfile *out) { return static_cast<Impl *>(u)->gpu_profile(out); };
    p.stream_remainder = [](void *u, fg_preset preset, const unsigned char *first_buf,
                            size_t first_size, fg_read_fn reader, fg_write_fn writer,
                            void *io_user, fg::HybridCpuBatchFn cpu_batch, void *cpu_ctx,
                            uint64_t *gpu_bytes, uint64_t *cpu_fallback_bytes) {
        return static_cast<Impl *>(u)->stream_remainder(
            preset, first_buf, first_size, reader, writer, io_user,
            cpu_batch, cpu_ctx, gpu_bytes, cpu_fallback_bytes);
    };
    return p;
}

int run_daemon_command(const fs::path &exe_path, const std::vector<std::string> &args, bool gpu_noun) {
    const char *prog = gpu_noun ? "fulgur gpu" : "fulgur daemon";
    if (args.size() < 3 || args[2] == "-h" || args[2] == "--help") {
        if (gpu_noun) {
            std::puts("Usage: fulgur gpu <status|stop|warm> [options]\n\n"
                      "Inspect or control Fulgur's automatic per-user GPU session.\n"
                      "Fulgur manages this session transparently on demand, trims idle\n"
                      "workspaces after 5 s, and exits automatically after 60 s idle.\n\n"
                      "Commands:\n"
                      "  status               Show active GPU session state, device, and timeouts\n"
                      "  stop                 Stop the active GPU session and release VRAM\n"
                      "  warm                 Pre-initialize the GPU session for immediate reuse\n\n"
                      "Options:\n"
                      "  --device INDEX       CUDA device ordinal (default 0)\n"
                      "  --idle SECONDS       Idle exit timeout for warm (default 300; 0 disables)\n"
                      "  --trim SECONDS       Idle workspace trim delay for warm (default 5)\n"
                      "  --json               Emit machine-readable status\n"
                      "  -h, --help           Show this help");
        } else {
            std::puts("Usage: fulgur daemon <start|status|stop> [options]\n\n"
                      "Alias for 'fulgur gpu <warm|status|stop>'. Manage the per-user\n"
                      "CUDA session (managed automatically by default).\n\n"
                      "Commands:\n"
                      "  start                Start/warm the per-user CUDA session\n"
                      "  status               Show session state, device, and idle timeouts\n"
                      "  stop                 Stop the running CUDA session\n\n"
                      "Options:\n"
                      "  --device INDEX       CUDA device ordinal (default 0)\n"
                      "  --idle SECONDS       Idle exit timeout for start (default 300; 0 disables)\n"
                      "  --trim SECONDS       Idle workspace trim delay for start (default 5)\n"
                      "  --json               Emit machine-readable status\n"
                      "  -h, --help           Show this help");
        }
        return 0;
    }
    const std::string &cmd = args[2];
    const bool is_start = (cmd == "start" || cmd == "warm");
    const bool is_status = (cmd == "status");
    const bool is_stop = (cmd == "stop");
    if (!is_start && !is_status && !is_stop) {
        std::fprintf(stderr, "%s: unknown command '%s' (expected %s)\n",
                     prog, cmd.c_str(), gpu_noun ? "status, stop, or warm" : "start, status, or stop");
        return 2;
    }
    int device = 0;
    uint64_t idle_sec = env_u64_pair("FULGUR_GPU_IDLE_SECONDS", "FULGUR_DAEMON_IDLE_SECONDS",
                                     kDefaultManualIdleSec);
    uint64_t trim_sec = env_u64_pair("FULGUR_GPU_TRIM_SECONDS", "FULGUR_DAEMON_TRIM_SECONDS",
                                     kDefaultTrimSec);
    bool json = false;
    bool set_idle = false, set_trim = false;
    for (size_t i = 3; i < args.size(); ++i) {
        const std::string_view a = args[i];
        auto read_val = [&](std::string_view &val) {
            const auto eq = a.find('=');
            if (eq != std::string_view::npos) { val = a.substr(eq + 1); return !val.empty(); }
            if (i + 1 < args.size()) { val = args[++i]; return !val.empty(); }
            return false;
        };
        std::string_view val;
        if (a == "--json") json = true;
        else if (a == "--device" || a.rfind("--device=", 0) == 0) {
            if (!read_val(val) || std::from_chars(val.data(), val.data() + val.size(), device).ec != std::errc() || device < 0) {
                std::fprintf(stderr, "%s: invalid --device index\n", prog);
                return 2;
            }
        } else if (a == "--idle" || a.rfind("--idle=", 0) == 0) {
            if (!read_val(val) || std::from_chars(val.data(), val.data() + val.size(), idle_sec).ec != std::errc()) {
                std::fprintf(stderr, "%s: invalid --idle seconds\n", prog);
                return 2;
            }
            set_idle = true;
        } else if (a == "--trim" || a.rfind("--trim=", 0) == 0) {
            if (!read_val(val) || std::from_chars(val.data(), val.data() + val.size(), trim_sec).ec != std::errc()) {
                std::fprintf(stderr, "%s: invalid --trim seconds\n", prog);
                return 2;
            }
            set_trim = true;
        } else {
            std::fprintf(stderr, "%s: unknown option: %s\n", prog, args[i].c_str());
            return 2;
        }
    }
    if (!is_start && (set_idle || set_trim)) {
        std::fprintf(stderr, "%s %s: --idle and --trim apply only to %s\n",
                     prog, cmd.c_str(), gpu_noun ? "warm" : "start");
        return 2;
    }

    const auto cfg = resolve_config(exe_path, device);
    if (!cfg.valid) {
        std::fprintf(stderr, "%s: no private runtime directory available\n", prog);
        return 1;
    }

    if (is_start) {
        StatusInfo st{};
        if (!query_status(cfg, st)) {
            if (!spawn_worker(exe_path, cfg, idle_sec, trim_sec) || !query_status(cfg, st)) {
                std::fprintf(stderr, "%s: failed to initialize CUDA session\n", prog);
                return 1;
            }
        }
        if (json) {
            const std::string esc_name = fg_cli::json_escape(st.device_name);
            std::printf("{\"running\":true,\"pid\":%u,\"device\":%d,\"device_name\":\"%s\","
                        "\"idle_limit_sec\":%llu,\"trim_sec\":%llu}\n",
                        st.pid, st.device_ordinal, esc_name.c_str(),
                        static_cast<unsigned long long>(st.idle_limit_sec),
                        static_cast<unsigned long long>(st.trim_sec));
        } else {
            std::printf("Fulgur GPU session ready (pid %u, %s, trim %llus, idle exit %llus)\n",
                        st.pid, st.device_name.c_str(),
                        static_cast<unsigned long long>(st.trim_sec),
                        static_cast<unsigned long long>(st.idle_limit_sec));
        }
        return 0;
    }
    if (is_status) {
        StatusInfo st{};
        const bool ok = query_status(cfg, st);
        if (json) {
            if (!ok) {
                std::printf("{\"running\":false,\"device\":%d}\n", cfg.device);
                return 1;
            }
            const std::string esc_name = fg_cli::json_escape(st.device_name);
            std::printf("{\"running\":true,\"pid\":%u,\"device\":%d,\"device_name\":\"%s\","
                        "\"state\":\"%s\",\"trimmed\":%s,\"context_ready\":%s,"
                        "\"jobs_completed\":%llu,\"idle_elapsed_sec\":%llu,"
                        "\"trim_sec\":%llu,\"idle_limit_sec\":%llu}\n",
                        st.pid, st.device_ordinal, esc_name.c_str(),
                        st.busy ? "busy" : "idle",
                        st.trimmed ? "true" : "false",
                        st.context_ready ? "true" : "false",
                        static_cast<unsigned long long>(st.jobs_completed),
                        static_cast<unsigned long long>(st.idle_elapsed_sec),
                        static_cast<unsigned long long>(st.trim_sec),
                        static_cast<unsigned long long>(st.idle_limit_sec));
            return 0;
        }
        if (!ok) {
            std::puts("Fulgur GPU session: not running");
            return 1;
        }
        std::printf("Fulgur GPU session\n"
                    "  PID            %u\n"
                    "  Device         %s (ordinal %d)\n"
                    "  State          %s%s\n"
                    "  CUDA context   %s\n"
                    "  Jobs completed %llu\n"
                    "  Idle elapsed   %llu s (trim %llu s, exit %llu s)\n",
                    st.pid, st.device_name.c_str(), st.device_ordinal,
                    st.busy ? "busy" : "idle", st.trimmed ? " (trimmed)" : "",
                    st.context_ready ? "initialized" : "not initialized",
                    static_cast<unsigned long long>(st.jobs_completed),
                    static_cast<unsigned long long>(st.idle_elapsed_sec),
                    static_cast<unsigned long long>(st.trim_sec),
                    static_cast<unsigned long long>(st.idle_limit_sec));
        return 0;
    }
    if (send_stop(cfg)) {
        if (!json) std::puts("Fulgur GPU session stopped");
        else std::puts("{\"stopped\":true}");
    } else {
        if (!json) std::puts("Fulgur GPU session was not running");
        else std::puts("{\"stopped\":false}");
    }
    return 0;
}

int run_worker_main(const std::vector<std::string> &args) {
    // Expected: fulgur --internal-gpu-worker <pipe_name> <device> <idle_sec> <trim_sec> <digest_hex>
    //           [--ready-event <name>] [--caps-path <path>]
    if (args.size() < 7) return 2;
    const std::wstring pipe_name = utf8_to_wide(args[2]);
    int device = 0;
    uint64_t idle_sec = kDefaultAutoIdleSec;
    uint64_t trim_sec = kDefaultTrimSec;
    std::array<uint8_t, 16> expected_digest{};
    if (pipe_name.empty() ||
        std::from_chars(args[3].data(), args[3].data() + args[3].size(), device).ec != std::errc() ||
        std::from_chars(args[4].data(), args[4].data() + args[4].size(), idle_sec).ec != std::errc() ||
        std::from_chars(args[5].data(), args[5].data() + args[5].size(), trim_sec).ec != std::errc() ||
        !parse_hex32(args[6], expected_digest))
        return 2;

    std::wstring ready_event_name;
    fs::path caps_path;
    for (size_t i = 7; i < args.size(); ++i) {
        if (args[i] == "--ready-event" && i + 1 < args.size()) {
            ready_event_name = utf8_to_wide(args[++i]);
        } else if (args[i] == "--caps-path" && i + 1 < args.size()) {
            caps_path = fs::u8path(args[++i]);
        } else {
            return 2;
        }
    }

    const auto &sec = current_user_security();
    if (!sec.valid) return 1;

    WorkerRuntime rt;
    if (!rt.init_cuda(device)) return 1;

    auto create_pipe_instance = [&](bool first) -> HANDLE {
        SECURITY_ATTRIBUTES sa = sec.sa;
        const DWORD open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED |
                                (first ? FILE_FLAG_FIRST_PIPE_INSTANCE : 0u);
        return CreateNamedPipeW(pipe_name.c_str(), open_mode,
                                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                                PIPE_UNLIMITED_INSTANCES, 65536, 65536, 0, &sa);
    };

    UniqueHandle listen_pipe(create_pipe_instance(true));
    if (!listen_pipe) return 1;

    write_caps_file(caps_path, rt.gpu_profile);
    if (!ready_event_name.empty()) {
        UniqueHandle rev(OpenEventW(EVENT_MODIFY_STATE, FALSE, ready_event_name.c_str()));
        if (rev) SetEvent(rev.h);
    }

    UniqueHandle accept_ev(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    UniqueHandle cancel_read_ev(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    UniqueHandle job_start_ev(CreateEventW(nullptr, FALSE, FALSE, nullptr));
    UniqueHandle job_done_ev(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    if (!accept_ev || !cancel_read_ev || !job_start_ev || !job_done_ev) {
        std::error_code ec;
        if (!caps_path.empty()) fs::remove(caps_path, ec);
        return 1;
    }

    auto arm_accept = [&](HANDLE pipe, OVERLAPPED &ov, bool &connected_now) -> bool {
        ResetEvent(accept_ev.h);
        ov = {};
        ov.hEvent = accept_ev.h;
        connected_now = false;
        if (ConnectNamedPipe(pipe, &ov)) {
            connected_now = true;
            return true;
        }
        const DWORD err = GetLastError();
        if (err == ERROR_PIPE_CONNECTED) {
            connected_now = true;
            return true;
        }
        return err == ERROR_IO_PENDING;
    };

    OVERLAPPED accept_ov{};
    bool accept_ready = false;
    if (!arm_accept(listen_pipe.h, accept_ov, accept_ready)) {
        std::error_code ec;
        if (!caps_path.empty()) fs::remove(caps_path, ec);
        return 1;
    }

    auto last_active = std::chrono::steady_clock::now();
    uint64_t jobs_completed = 0;
    bool stop_requested = false;
    UniqueHandle stop_reply_pipe;

    std::atomic<bool> job_running{false};
    std::atomic<bool> job_cancel{false};
    std::atomic<bool> job_done{false};
    std::atomic<bool> worker_exit{false};
    bool job_is_shm = false;
    bool cancel_probe_armed = false;
    uint8_t cancel_probe_byte = 0;
    OVERLAPPED cancel_probe_ov{};
    UniqueHandle active_client_pipe;

    struct ActiveJob {
        WireRequest req{};
        HANDLE pipe = nullptr;
        HANDLE proc = nullptr;
        HANDLE in_h = nullptr;
        HANDLE out_h = nullptr;
    } active_job{};

    std::thread job_thread([&]() {
        while (WaitForSingleObject(job_start_ev.h, INFINITE) == WAIT_OBJECT_0) {
            if (worker_exit.load(std::memory_order_acquire)) break;
            const ActiveJob cur = active_job;
            if (cur.req.op == kOpShmEncode) {
                UniqueHandle proc_guard(cur.proc);
                rt.execute_shm_encode(cur.pipe, proc_guard.h, cur.req, job_cancel);
            } else {
                UniqueHandle g0(cur.in_h), g1(cur.out_h);
                const WireResponse resp = rt.execute(
                    cur.req, g0.h, g1.h ? g1.h : INVALID_HANDLE_VALUE, job_cancel);
                g0.reset();
                g1.reset();
                uint8_t raw_resp[kRespWireSize];
                encode_resp(resp, raw_resp);
                pipe_write_all(cur.pipe, raw_resp, sizeof(raw_resp));
            }
            job_done.store(true, std::memory_order_release);
            SetEvent(job_done_ev.h);
        }
    });

    auto finish_completed_job = [&]() {
        if (!job_running.load(std::memory_order_relaxed)) return;
        WaitForSingleObject(job_done_ev.h, INFINITE);
        ResetEvent(job_done_ev.h);
        if (cancel_probe_armed && active_client_pipe) {
            CancelIoEx(active_client_pipe.h, &cancel_probe_ov);
            DWORD tr = 0;
            GetOverlappedResult(active_client_pipe.h, &cancel_probe_ov, &tr, TRUE);
            cancel_probe_armed = false;
        }
        job_running.store(false, std::memory_order_relaxed);
        job_done.store(false, std::memory_order_relaxed);
        job_is_shm = false;
        if (active_client_pipe) {
            FlushFileBuffers(active_client_pipe.h);
            DisconnectNamedPipe(active_client_pipe.h);
            active_client_pipe.reset();
        }
        last_active = std::chrono::steady_clock::now();
        ++jobs_completed;
        if (rt.fatal_gpu_error) stop_requested = true;
    };

    while (!stop_requested) {
        if (job_done.load(std::memory_order_acquire)) finish_completed_job();

        if (!job_running.load(std::memory_order_relaxed)) {
            const uint64_t idle_elapsed = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - last_active).count());
            if (trim_sec > 0 && !rt.trimmed.load(std::memory_order_acquire) &&
                idle_elapsed >= trim_sec) {
                rt.trim();
                if (rt.fatal_gpu_error) break;
            }
            if (idle_sec > 0 && idle_elapsed >= idle_sec) break;
        }

        if (!accept_ready) {
            HANDLE waits[3]{};
            DWORD nwait = 0;
            const DWORD idx_accept = nwait;
            waits[nwait++] = accept_ev.h;
            DWORD idx_done = DWORD(-1);
            if (job_running.load(std::memory_order_relaxed)) {
                idx_done = nwait;
                waits[nwait++] = job_done_ev.h;
            }
            DWORD idx_cancel = DWORD(-1);
            if (cancel_probe_armed) {
                idx_cancel = nwait;
                waits[nwait++] = cancel_read_ev.h;
            }
            const DWORD wr = WaitForMultipleObjects(nwait, waits, FALSE, 250);
            if (wr == WAIT_OBJECT_0 + idx_accept) {
                DWORD tr = 0;
                if (GetOverlappedResult(listen_pipe.h, &accept_ov, &tr, FALSE)) accept_ready = true;
            } else if (idx_done != DWORD(-1) && wr == WAIT_OBJECT_0 + idx_done) {
                finish_completed_job();
            } else if (idx_cancel != DWORD(-1) && wr == WAIT_OBJECT_0 + idx_cancel) {
                cancel_probe_armed = false;
                job_cancel.store(true, std::memory_order_relaxed);
            }
        }

        if (job_done.load(std::memory_order_acquire)) finish_completed_job();

        if (accept_ready) {
            UniqueHandle cpipe = std::move(listen_pipe);
            listen_pipe.reset(create_pipe_instance(false));
            accept_ready = false;
            if (listen_pipe) {
                if (!arm_accept(listen_pipe.h, accept_ov, accept_ready)) listen_pipe.reset();
            }

            ULONG client_pid = 0;
            UniqueHandle client_proc;
            bool peer_ok = false;
            if (GetNamedPipeClientProcessId(cpipe.h, &client_pid) && client_pid != 0) {
                client_proc.reset(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_DUP_HANDLE,
                                              FALSE, client_pid));
                peer_ok = client_proc && sec.matches_process(client_proc.h);
            }
            if (!peer_ok) {
                DisconnectNamedPipe(cpipe.h);
                continue;
            }

            uint8_t raw_req[kReqWireSize];
            if (!pipe_read_all(cpipe.h, raw_req, sizeof(raw_req), nullptr, nullptr, 1000)) {
                DisconnectNamedPipe(cpipe.h);
                continue;
            }
            WireRequest req{};
            if (!decode_req(raw_req, req) || req.digest != expected_digest) {
                WireResponse rej{};
                rej.code = kRespRejected;
                uint8_t raw_resp[kRespWireSize];
                encode_resp(rej, raw_resp);
                pipe_write_all(cpipe.h, raw_resp, sizeof(raw_resp));
                FlushFileBuffers(cpipe.h);
                DisconnectNamedPipe(cpipe.h);
                continue;
            }

            if (req.op == kOpStatus) {
                const bool busy = job_running.load(std::memory_order_relaxed);
                const uint64_t elapsed = busy ? 0u : static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - last_active).count());
                const std::string payload =
                    std::to_string(elapsed) + "\n" +
                    std::to_string(trim_sec) + "\n" +
                    std::to_string(idle_sec) + "\n" +
                    rt.device_name;
                WireResponse resp{};
                resp.code = kRespOk;
                resp.fg_st = GetCurrentProcessId();
                resp.io_flags = (busy ? 1u : 0u) |
                                (rt.trimmed.load(std::memory_order_acquire) ? 2u : 0u) |
                                (rt.context_ready ? 4u : 0u);
                resp.input_bytes = jobs_completed;
                resp.payload_len = static_cast<uint32_t>(std::min(payload.size(), kMaxStatusPayload));
                uint8_t raw_resp[kRespWireSize];
                encode_resp(resp, raw_resp);
                pipe_write_all(cpipe.h, raw_resp, sizeof(raw_resp));
                if (resp.payload_len) pipe_write_all(cpipe.h, payload.data(), resp.payload_len);
                FlushFileBuffers(cpipe.h);
                DisconnectNamedPipe(cpipe.h);
                continue;
            }

            if (req.op == kOpStop) {
                stop_requested = true;
                job_cancel.store(true, std::memory_order_relaxed);
                stop_reply_pipe = std::move(cpipe);
                break;
            }

            const bool needs_handles = (req.op == kOpEncode || req.op == kOpDecode || req.op == kOpTest);
            if (!needs_handles && req.op != kOpShmEncode) {
                WireResponse rej{};
                rej.code = kRespRejected;
                uint8_t raw_resp[kRespWireSize];
                encode_resp(rej, raw_resp);
                pipe_write_all(cpipe.h, raw_resp, sizeof(raw_resp));
                FlushFileBuffers(cpipe.h);
                DisconnectNamedPipe(cpipe.h);
                continue;
            }

            uint64_t remote_in = 0, remote_out = 0;
            if (needs_handles) {
                uint8_t hbuf[16]{};
                if (!pipe_read_all(cpipe.h, hbuf, sizeof(hbuf), nullptr, nullptr, 1000)) {
                    DisconnectNamedPipe(cpipe.h);
                    continue;
                }
                remote_in = get_u64(hbuf);
                remote_out = get_u64(hbuf + 8u);
            }

            if (job_done.load(std::memory_order_acquire)) finish_completed_job();

            if (job_running.load(std::memory_order_relaxed)) {
                WireResponse busy_resp{};
                busy_resp.code = kRespBusy;
                uint8_t raw_resp[kRespWireSize];
                encode_resp(busy_resp, raw_resp);
                pipe_write_all(cpipe.h, raw_resp, sizeof(raw_resp));
                FlushFileBuffers(cpipe.h);
                DisconnectNamedPipe(cpipe.h);
                continue;
            }

            UniqueHandle local_in, local_out;
            if (needs_handles) {
                HANDLE h0 = nullptr, h1 = nullptr;
                if (!remote_in || !DuplicateHandle(client_proc.h,
                                                   reinterpret_cast<HANDLE>(static_cast<uintptr_t>(remote_in)),
                                                   GetCurrentProcess(), &h0, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
                    WireResponse rej{};
                    rej.code = kRespRejected;
                    uint8_t raw_resp[kRespWireSize];
                    encode_resp(rej, raw_resp);
                    pipe_write_all(cpipe.h, raw_resp, sizeof(raw_resp));
                    FlushFileBuffers(cpipe.h);
                    DisconnectNamedPipe(cpipe.h);
                    continue;
                }
                local_in.reset(h0);
                if (req.op != kOpTest) {
                    if (!remote_out || !DuplicateHandle(client_proc.h,
                                                        reinterpret_cast<HANDLE>(static_cast<uintptr_t>(remote_out)),
                                                        GetCurrentProcess(), &h1, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
                        WireResponse rej{};
                        rej.code = kRespRejected;
                        uint8_t raw_resp[kRespWireSize];
                        encode_resp(rej, raw_resp);
                        pipe_write_all(cpipe.h, raw_resp, sizeof(raw_resp));
                        FlushFileBuffers(cpipe.h);
                        DisconnectNamedPipe(cpipe.h);
                        continue;
                    }
                    local_out.reset(h1);
                }
            }

            active_client_pipe = std::move(cpipe);
            job_cancel.store(false, std::memory_order_relaxed);
            job_done.store(false, std::memory_order_relaxed);
            ResetEvent(job_done_ev.h);
            job_is_shm = (req.op == kOpShmEncode);
            job_running.store(true, std::memory_order_relaxed);

            if (!job_is_shm) {
                // Arm async 1-byte read to detect client disconnect / Ctrl-C immediately.
                ResetEvent(cancel_read_ev.h);
                cancel_probe_ov = {};
                cancel_probe_ov.hEvent = cancel_read_ev.h;
                DWORD n = 0;
                if (ReadFile(active_client_pipe.h, &cancel_probe_byte, 1, &n, &cancel_probe_ov) ||
                    GetLastError() != ERROR_IO_PENDING) {
                    job_cancel.store(true, std::memory_order_relaxed);
                } else {
                    cancel_probe_armed = true;
                }
            }

            active_job = {};
            active_job.req = req;
            active_job.pipe = active_client_pipe.h;
            if (req.op == kOpShmEncode) {
                active_job.proc = client_proc.release();
            } else {
                active_job.in_h = local_in.release();
                active_job.out_h = local_out.release();
            }
            SetEvent(job_start_ev.h);
        }

        if (!job_running.load(std::memory_order_relaxed)) {
            const uint64_t idle_elapsed = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - last_active).count());
            if (trim_sec > 0 && !rt.trimmed.load(std::memory_order_acquire) &&
                idle_elapsed >= trim_sec) {
                rt.trim();
                if (rt.fatal_gpu_error) break;
            }
            if (idle_sec > 0 && idle_elapsed >= idle_sec) break;
        }
    }

    job_cancel.store(true, std::memory_order_relaxed);
    if (job_running.load(std::memory_order_relaxed)) finish_completed_job();
    worker_exit.store(true, std::memory_order_release);
    SetEvent(job_start_ev.h);
    if (job_thread.joinable()) job_thread.join();
    if (listen_pipe) {
        CancelIoEx(listen_pipe.h, &accept_ov);
        listen_pipe.reset();
    }
    if (!caps_path.empty()) {
        std::error_code ec;
        fs::remove(caps_path, ec);
    }
    rt.shutdown();
    if (stop_reply_pipe) {
        WireResponse resp{};
        resp.code = kRespOk;
        uint8_t raw_resp[kRespWireSize];
        encode_resp(resp, raw_resp);
        pipe_write_all(stop_reply_pipe.h, raw_resp, sizeof(raw_resp));
        FlushFileBuffers(stop_reply_pipe.h);
        DisconnectNamedPipe(stop_reply_pipe.h);
        stop_reply_pipe.reset();
    }
    return 0;
}

} // namespace fg_worker

#endif
