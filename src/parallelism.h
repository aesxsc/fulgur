#pragma once

#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

namespace fg {

inline thread_local bool batch_worker = false;

// Query the calling thread each time. Linux workers inherit its affinity mask.
inline unsigned available_threads() noexcept {
    if (batch_worker) return 1;
#if defined(__linux__)
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0)
        return static_cast<unsigned>(CPU_COUNT(&mask));
#endif
    return std::thread::hardware_concurrency();
}

} // namespace fg
