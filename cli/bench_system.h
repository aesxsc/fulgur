#pragma once

#include <cstdint>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#include <cstring>
#include <vector>
#else
#include <sys/resource.h>
#include <unistd.h>
#ifdef __linux__
#include <fstream>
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
    std::string os, arch, cpu;
    unsigned cores = 0, logical = 0, available = 0;
    uint64_t ram = 0, free_ram = 0;
};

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
#if defined(__x86_64__) || defined(_M_X64)
    sys.arch = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    sys.arch = "aarch64";
#elif defined(__i386__) || defined(_M_IX86)
    sys.arch = "x86";
#endif

#ifdef _WIN32
    sys.os = "Windows";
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
    std::string line, package, core;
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
        } else if (key == "model name" && sys.cpu.empty()) sys.cpu = line.substr(start);
        else if (key == "physical id") package = line.substr(start);
        else if (key == "core id") core = line.substr(start);
        else continue;
        if (!package.empty() && !core.empty()) cores.emplace(package, core);
    }
    sys.cores = static_cast<unsigned>(cores.size());
#elif defined(__APPLE__)
    sys.os = "macOS";
    sys.available = sys.logical;
    {
        char brand[256]{};
        size_t len = sizeof(brand) - 1;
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
    sys.cpu.erase(0, sys.cpu.find_first_not_of(" \t"));
    sys.cpu.erase(sys.cpu.find_last_not_of(" \t") + 1);
    return sys;
}
} // namespace fg_bench
