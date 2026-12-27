#pragma once

#include "fulgur.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <new>
#include <optional>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace fg {

inline thread_local bool batch_worker = false;

inline uint64_t decode_memlimit() noexcept { return fg_get_decode_memory_limit(); }
inline uint64_t vram_limit() noexcept { return fg_get_vram_limit(); }

// Query the calling thread each time. Respects explicit -T / fg_set_thread_limit,
// FULGUR_THREADS, Linux cgroup v2/v1 CPU quotas, and CPU affinity.
inline unsigned available_threads() noexcept {
    if (batch_worker) return 1;
    return fg_get_thread_limit();
}

#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT >= 0x0600) && (!defined(FG_SHARED) || defined(FG_BUILDING))
void parallel_dispatch_win(unsigned workers, void (*fn)(unsigned, void *) noexcept,
                           void *user) noexcept;
#endif

// Execute fn(worker_id) for worker_id in [0, workers), running worker 0 on the
// calling thread. On Windows, reuses the OS KERNEL32 thread pool to avoid
// per-batch CreateThread/DllMain overhead and DLL unload deadlocks.
template<unsigned MaxWorkers = 32, class Fn>
inline void parallel_for_workers(unsigned workers, Fn &&fn) {
    if (workers <= 1u) {
        if (workers == 1u) fn(0u);
        return;
    }
    if (workers > MaxWorkers) workers = MaxWorkers;
#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT >= 0x0600) && (!defined(FG_SHARED) || defined(FG_BUILDING))
    using RawFn = std::remove_reference_t<Fn>;
    const auto thunk = [](unsigned id, void *p) noexcept {
        (*static_cast<RawFn *>(p))(id);
    };
    parallel_dispatch_win(workers, thunk, const_cast<std::remove_const_t<RawFn> *>(&fn));
#else
    std::array<std::thread, MaxWorkers - 1u> threads;
    unsigned started = 1u;
    try {
        for (; started < workers; ++started)
            threads[started - 1u] = std::thread([&fn, started] { fn(started); });
    } catch (const std::bad_alloc &) {
    } catch (const std::system_error &) {
    }
    fn(0u);
    for (unsigned i = started; i < workers; ++i) fn(i);
    for (unsigned i = 1u; i < started; ++i) threads[i - 1u].join();
#endif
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

// Lazily started persistent worker pool for repeated batch calls on reusable
// fg_encoder / fg_decoder contexts. Workers set batch_worker = true to prevent
// nested oversubscription and can be released cleanly on trim().
class BatchPool {
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    std::vector<std::thread> threads_;
    std::function<void(unsigned, std::atomic<size_t> &)> job_;
    std::atomic<size_t> *next_ = nullptr;
    uint64_t generation_ = 0;
    unsigned active_limit_ = 0;
    unsigned remaining_ = 0;
    bool closing_ = false;

    void worker_loop(unsigned id, uint64_t seen) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [&] { return closing_ || generation_ != seen; });
            if (closing_) return;
            seen = generation_;
            if (id < active_limit_ && job_) {
                auto *next = next_;
                auto fn = job_;
                lock.unlock();
                const bool prev = batch_worker;
                batch_worker = true;
                fn(id, *next);
                batch_worker = prev;
                lock.lock();
                if (--remaining_ == 0) done_.notify_one();
            }
        }
    }

public:
    ~BatchPool() { trim(); }

    void trim() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (threads_.empty()) return;
            closing_ = true;
        }
        wake_.notify_all();
        for (auto &t : threads_) t.join();
        threads_.clear();
        closing_ = false;
    }

    template<class Work>
    void run(size_t count, unsigned limit, Work &&work) {
        const unsigned desired = unsigned(std::min<size_t>(count, std::max(1u, limit)));
        if (desired <= 1u) {
            std::atomic<size_t> next{0};
            const bool prev = batch_worker;
            batch_worker = true;
            work(0u, next);
            batch_worker = prev;
            return;
        }
        const unsigned need_helpers = desired - 1u;
        if (threads_.size() < need_helpers) {
            try {
                threads_.reserve(need_helpers);
                const uint64_t start_gen = generation_;
                while (threads_.size() < need_helpers) {
                    const unsigned id = unsigned(threads_.size()) + 1u;
                    threads_.emplace_back(&BatchPool::worker_loop, this, id, start_gen);
                }
            } catch (...) {
                // Keep any started helpers and complete remaining items cleanly.
            }
        }
        const unsigned helpers = unsigned(std::min<size_t>(threads_.size(), need_helpers));
        std::atomic<size_t> next{0};
        if (helpers > 0u) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                job_ = [&](unsigned id, std::atomic<size_t> &cursor) { work(id, cursor); };
                next_ = &next;
                active_limit_ = helpers + 1u;
                remaining_ = helpers;
                ++generation_;
            }
            wake_.notify_all();
        }
        const bool prev = batch_worker;
        batch_worker = true;
        work(0u, next);
        batch_worker = prev;
        if (helpers > 0u) {
            std::unique_lock<std::mutex> lock(mutex_);
            done_.wait(lock, [&] { return remaining_ == 0; });
            job_ = nullptr;
            next_ = nullptr;
        }
    }
};

} // namespace fg
