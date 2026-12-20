#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <new>
#include <optional>
#include <system_error>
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

// Single outstanding job per worker. Wait before reusing the job's
// storage. Destruction joins even if the caller exits on an I/O error.
template<class Buffer, class Task>
class StreamJobWorker {
    Task task;
    std::mutex mutex;
    std::condition_variable changed;
    Buffer *pending = nullptr;
    bool closing = false;
    std::thread worker;

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock, [&] { return pending || closing; });
            auto *job = pending;
            if (!job) return;
            lock.unlock();
            std::invoke(task, *job);
            lock.lock();
            pending = nullptr;
            changed.notify_one();
        }
    }

public:
    explicit StreamJobWorker(Task task) : task(task), worker([this] { run(); }) {}
    ~StreamJobWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            closing = true;
            changed.notify_one();
        }
        worker.join();
    }

    void submit(Buffer &job) {
        std::lock_guard<std::mutex> lock(mutex);
        pending = &job;
        changed.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return pending == nullptr; });
    }
};

template<class Worker, class Task>
static bool start_stream_worker(std::optional<Worker> &worker, Task task) {
    try {
        worker.emplace(task);
        return true;
    } catch (const std::system_error &) {
        return false;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

} // namespace fg
