#pragma once

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <cstring>
#include <vector>
#else
#include <sys/resource.h>
#include <sys/utsname.h>
#include <unistd.h>
#ifdef __linux__
#include <filesystem>
#include <fstream>
#include <map>
#include <sched.h>
#include <set>
#include <utility>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace fg_bench {
// Zero or an empty string denotes unavailable data. Memory sizes are bytes.
struct System {
    std::string os, os_version, arch, isa, cpu, compiler, timestamp_utc;
    unsigned cores = 0, logical = 0, available = 0;
    uint64_t ram = 0, free_ram = 0;
    uint64_t l3_bytes = 0;
    unsigned l3_domains = 0;
    bool l3_uniform = true;
};

inline std::string clean_spaces(std::string s) {
    std::string out;
    out.reserve(s.size());
    bool prev_space = true;
    for (unsigned char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!prev_space) out.push_back(' ');
            prev_space = true;
        } else {
            out.push_back(char(c));
            prev_space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

inline std::string format_cuda_version(int v) {
    if (v <= 0) return "unknown";
    char buf[24];
    std::snprintf(buf, sizeof buf, "%d.%d", v / 1000, (v % 1000) / 10);
    return buf;
}

inline std::string friendly_cuda_skip(const std::string &raw) {
    if (raw.find("insufficient") != std::string::npos)
        return "No compatible NVIDIA driver detected (running CPU-only)";
    if (raw.find("no CUDA-capable device") != std::string::npos ||
        raw.find("no device") != std::string::npos)
        return "No NVIDIA GPU detected (running CPU-only)";
    if (raw.find("no CUDA encoder") != std::string::npos)
        return "CPU-only build (no CUDA encoder included)";
    return "CUDA unavailable (" + raw + "; running CPU-only)";
}

inline std::string compiler_info() {
    char buf[64]{};
#if defined(__clang__)
    std::snprintf(buf, sizeof(buf), "Clang %d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(_MSC_VER)
    std::snprintf(buf, sizeof(buf), "MSVC %d", int(_MSC_VER));
#elif defined(__GNUC__)
    std::snprintf(buf, sizeof(buf), "GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#else
    return "unknown";
#endif
    return buf;
}

inline std::string utc_timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now) != 0) return {};
#else
    if (!gmtime_r(&now, &utc)) return {};
#endif
    char buf[32]{};
    if (!std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc)) return {};
    return buf;
}

inline std::string detect_isa() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    auto cpuid = [](unsigned leaf, unsigned subleaf, int (&regs)[4]) {
#ifdef _MSC_VER
        __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
#else
        __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
    };
    int regs[4]{};
    cpuid(0, 0, regs);
    const unsigned max_leaf = static_cast<unsigned>(regs[0]);
    bool sse42 = false, avx2 = false, avx512 = false;
    if (max_leaf >= 1) {
        cpuid(1, 0, regs);
        sse42 = (static_cast<unsigned>(regs[2]) & (1u << 20)) != 0;
        const bool osxsave = (static_cast<unsigned>(regs[2]) & (1u << 27)) != 0;
        const bool avx = (static_cast<unsigned>(regs[2]) & (1u << 28)) != 0;
        if (osxsave && avx && max_leaf >= 7) {
            cpuid(7, 0, regs);
            avx2 = (static_cast<unsigned>(regs[1]) & (1u << 5)) != 0;
            const bool avx512f = (static_cast<unsigned>(regs[1]) & (1u << 16)) != 0;
            const bool avx512bw = (static_cast<unsigned>(regs[1]) & (1u << 30)) != 0;
            avx512 = avx512f && avx512bw;
        }
    }
    if (avx512) return "AVX-512";
    if (avx2) return "AVX2";
    if (sse42) return "SSE4.2";
    return "x86-64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "NEON";
#else
    return "portable";
#endif
}

inline uint64_t peak_rss() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    return GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))
        ? memory.PeakWorkingSetSize : 0;
#elif defined(__linux__) || defined(__APPLE__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#ifdef __linux__
    return uint64_t(usage.ru_maxrss) * 1024;
#else
    return usage.ru_maxrss;
#endif
#else
    return 0;
#endif
}

inline System system_info() {
    System sys;
    sys.compiler = compiler_info();
    sys.timestamp_utc = utc_timestamp();
    sys.isa = detect_isa();
#if defined(__x86_64__) || defined(_M_X64)
    sys.arch = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    sys.arch = "aarch64";
#elif defined(__i386__) || defined(_M_IX86)
    sys.arch = "x86";
#endif

#ifdef _WIN32
    sys.os = "Windows";
    if (HMODULE ntdll = GetModuleHandleA("ntdll.dll")) {
        using RtlGetVersionFn = LONG(WINAPI *)(OSVERSIONINFOEXW *);
        auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion"));
        OSVERSIONINFOEXW ver{};
        ver.dwOSVersionInfoSize = sizeof(ver);
        if (fn && fn(&ver) == 0) {
            char vbuf[64]{};
            std::snprintf(vbuf, sizeof(vbuf), "%lu.%lu.%lu",
                          static_cast<unsigned long>(ver.dwMajorVersion),
                          static_cast<unsigned long>(ver.dwMinorVersion),
                          static_cast<unsigned long>(ver.dwBuildNumber));
            sys.os_version = vbuf;
        }
    }
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory)) {
        sys.ram = memory.ullTotalPhys;
        sys.free_ram = memory.ullAvailPhys;
    }
    sys.logical = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    // A single affinity mask cannot describe multiple processor groups.
    DWORD_PTR process, system;
    if (GetActiveProcessorGroupCount() == 1 &&
        GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) {
        for (; process; process &= process - 1) ++sys.available;
    }
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<unsigned char> data(bytes);
    auto *info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(data.data());
    if (bytes && GetLogicalProcessorInformationEx(RelationProcessorCore, info, &bytes)) {
        for (DWORD offset = 0; offset < bytes; ) {
            info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(data.data() + offset);
            offset += info->Size;
            ++sys.cores;
        }
    }
    // Detect L3 cache domains and total L3 size (handles multi-CCD / X3D topologies).
    {
        DWORD cbytes = 0;
        GetLogicalProcessorInformationEx(RelationCache, nullptr, &cbytes);
        if (cbytes) {
            std::vector<unsigned char> cdata(cbytes);
            auto *cinfo = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(cdata.data());
            if (GetLogicalProcessorInformationEx(RelationCache, cinfo, &cbytes)) {
                uint64_t total_l3 = 0, first_l3 = 0;
                unsigned domains = 0;
                bool uniform = true;
                for (DWORD offset = 0; offset < cbytes; ) {
                    cinfo = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(cdata.data() + offset);
                    offset += cinfo->Size;
                    if (cinfo->Relationship == RelationCache && cinfo->Cache.Level == 3 &&
                        cinfo->Cache.CacheSize > 0) {
                        const uint64_t sz = cinfo->Cache.CacheSize;
                        if (domains == 0) first_l3 = sz;
                        else if (sz != first_l3) uniform = false;
                        total_l3 += sz;
                        ++domains;
                    }
                }
                if (domains > 0) {
                    sys.l3_bytes = total_l3;
                    sys.l3_domains = domains;
                    sys.l3_uniform = uniform;
                }
            }
        }
    }
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    auto cpuid = [](unsigned leaf, int (&regs)[4]) {
#ifdef _MSC_VER
        __cpuid(regs, static_cast<int>(leaf));
#else
        __cpuid(leaf, regs[0], regs[1], regs[2], regs[3]);
#endif
    };
    int regs[4];
    cpuid(0x80000000u, regs);
    if (static_cast<unsigned>(regs[0]) >= 0x80000004u) {
        char brand[49]{};
        for (int i = 0; i < 3; ++i) {
            cpuid(0x80000002u + i, regs);
            std::memcpy(brand + 16 * i, regs, 16);
        }
        sys.cpu = brand;
    }
#endif
#else
    const long count = sysconf(_SC_NPROCESSORS_ONLN);
    if (count > 0) sys.logical = static_cast<unsigned>(count);
    struct utsname uts{};
    if (uname(&uts) == 0) sys.os_version = uts.release;
#ifdef __linux__
    sys.os = "Linux";
    cpu_set_t mask{};
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) sys.available = CPU_COUNT(&mask);

    std::ifstream mem("/proc/meminfo");
    std::string key, unit;
    uint64_t value;
    while (mem >> key >> value >> unit) {
        if (key == "MemTotal:") sys.ram = value * 1024;
        if (key == "MemAvailable:") sys.free_ram = value * 1024;
        if (sys.ram && sys.free_ram) break;
    }

    std::ifstream cpu("/proc/cpuinfo");
    std::string line, package, core, arm_impl, arm_part;
    std::set<std::pair<std::string, std::string>> cores;
    while (std::getline(cpu, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        key = line.substr(0, colon);
        key.erase(key.find_last_not_of(" \t") + 1);
        const auto start = line.find_first_not_of(" \t", colon + 1);
        if (start == std::string::npos) continue;
        if (key == "processor") {
            package.clear();
            core.clear();
        } else if ((key == "model name" || key == "Model") && sys.cpu.empty()) sys.cpu = line.substr(start);
        else if (key == "CPU implementer" && arm_impl.empty()) arm_impl = line.substr(start);
        else if (key == "CPU part" && arm_part.empty()) arm_part = line.substr(start);
        else if (key == "physical id") package = line.substr(start);
        else if (key == "core id") core = line.substr(start);
        else continue;
        if (!package.empty() && !core.empty()) cores.emplace(package, core);
    }
    if (sys.cpu.empty() && (!arm_impl.empty() || !arm_part.empty()))
        sys.cpu = "ARM64 (" + arm_impl + ":" + arm_part + ")";
    sys.cores = static_cast<unsigned>(cores.size());
    // Detect L3 cache domains and actual total L3 size (handles asymmetric X3D/hybrid topologies).
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::map<std::string, uint64_t> l3_map;
        uint64_t fallback_sz = 0;
        const fs::path cpu_root("/sys/devices/system/cpu");
        if (fs::exists(cpu_root, ec)) {
            for (const auto &entry : fs::directory_iterator(cpu_root, ec)) {
                const auto name = entry.path().filename().string();
                if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
                    name[3] < '0' || name[3] > '9') continue;
                const fs::path cache_dir = entry.path() / "cache";
                if (!fs::exists(cache_dir, ec)) continue;
                for (const auto &idx : fs::directory_iterator(cache_dir, ec)) {
                    std::ifstream lf(idx.path() / "level");
                    int level = 0;
                    if (!(lf >> level) || level != 3) continue;
                    std::ifstream sf(idx.path() / "size");
                    std::string sz_str;
                    uint64_t bytes = 0;
                    if (sf >> sz_str && !sz_str.empty()) {
                        uint64_t mult = 1;
                        char suffix = sz_str.back();
                        if (suffix == 'K' || suffix == 'k') { mult = 1024; sz_str.pop_back(); }
                        else if (suffix == 'M' || suffix == 'm') { mult = 1024ull * 1024; sz_str.pop_back(); }
                        else if (suffix == 'G' || suffix == 'g') { mult = 1024ull * 1024 * 1024; sz_str.pop_back(); }
                        try {
                            bytes = std::stoull(sz_str) * mult;
                        } catch (...) {}
                    }
                    if (!bytes) continue;
                    if (bytes > fallback_sz) fallback_sz = bytes;
                    std::ifstream mf(idx.path() / "shared_cpu_list");
                    std::string slist;
                    if (std::getline(mf, slist) && !slist.empty()) {
                        auto &slot = l3_map[slist];
                        if (bytes > slot) slot = bytes;
                    }
                }
            }
        }
        if (!l3_map.empty()) {
            uint64_t total = 0, first_sz = l3_map.begin()->second;
            bool uniform = true;
            for (const auto &kv : l3_map) {
                total += kv.second;
                if (kv.second != first_sz) uniform = false;
            }
            sys.l3_bytes = total;
            sys.l3_domains = unsigned(l3_map.size());
            sys.l3_uniform = uniform;
        } else if (fallback_sz > 0) {
            sys.l3_bytes = fallback_sz;
            sys.l3_domains = 1u;
            sys.l3_uniform = true;
        }
    }
#elif defined(__APPLE__)
    sys.os = "macOS";
    sys.available = sys.logical;
    {
        char prod[64]{};
        size_t len = sizeof(prod) - 1;
        if (sysctlbyname("kern.osproductversion", prod, &len, nullptr, 0) == 0 && len > 0) {
            sys.os_version.assign(prod, prod[len - 1] == '\0' ? len - 1 : len);
        }
        char brand[256]{};
        len = sizeof(brand) - 1;
        if (sysctlbyname("machdep.cpu.brand_string", brand, &len, nullptr, 0) == 0 && len > 0) {
            sys.cpu.assign(brand, brand[len - 1] == '\0' ? len - 1 : len);
        }
        uint32_t phys = 0;
        len = sizeof(phys);
        if (sysctlbyname("hw.physicalcpu", &phys, &len, nullptr, 0) == 0 && phys > 0)
            sys.cores = phys;
        uint64_t mem = 0;
        len = sizeof(mem);
        if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0)
            sys.ram = mem;
    }
#endif
#endif
    sys.cpu = clean_spaces(std::move(sys.cpu));
    return sys;
}
} // namespace fg_bench
