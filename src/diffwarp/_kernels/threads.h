// How the C++ kernels share their work among threads: persistent spin+condvar thread pool.
#pragma once

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

namespace diffwarp {

const int64_t FEWEST = 4096;  // points, or cells, that are worth a thread

namespace detail {

inline void cpu_pause() {
#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#elif defined(_M_ARM64)
    __yield();
#else
    std::this_thread::yield();
#endif
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline int64_t current_pid() {
#if !defined(_WIN32)
    return static_cast<int64_t>(::getpid());
#else
    return 0;
#endif
}

// Persistent spin+condvar thread pool with < 1 us wakeup latency when hot and zero idle CPU burn.
// Fork-safe on POSIX via pthread_atfork + PID verification: a forked child never waits on
// non-existent parent worker threads and lazily constructs its own fresh pool on first use.
class ThreadPool {
public:
    using TaskFn = void (*)(void* ctx, int tid, int n_threads, int64_t begin, int64_t end);

    static ThreadPool& instance() {
        const int64_t pid = current_pid();
        ThreadPool* p = g_pool_.load(std::memory_order_acquire);
        if (p != nullptr && p->owner_pid_ == pid) return *p;
        return create_for_current_process(pid);
    }

    ~ThreadPool() {
        if (owner_pid_ != current_pid()) {
            // Never join or destroy threads inherited from a parent across fork().
            for (auto& w : workers_) {
                if (w.joinable()) w.detach();
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    template <typename Work>
    void run(const int64_t n, const int64_t fewest, const Work& work) {
        const int64_t max_threads = std::max<int64_t>(1, at::get_num_threads());
        const int64_t threads = std::min<int64_t>(max_threads, fewest > 0 ? n / fewest : max_threads);
        if (threads <= 1 || at::in_parallel_region()) {
            work(0, 1, 0, n);
            return;
        }
        // Try-lock prevents deadlock on nested or concurrent calls from another Python thread
        std::unique_lock<std::mutex> dlk(dispatch_mu_, std::try_to_lock);
        if (!dlk.owns_lock()) {
            work(0, 1, 0, n);
            return;
        }

        const int n_thr = (int)threads;
        ensure_workers(n_thr - 1);
        const int actual_thr = std::min(n_thr, (int)workers_.size() + 1);
        if (actual_thr <= 1) {
            work(0, 1, 0, n);
            return;
        }

        const int64_t stretch = (n + actual_thr - 1) / actual_thr;
        struct Adapter {
            const Work* w;
            static void invoke(void* p, int tid, int nt, int64_t b, int64_t e) {
                (*static_cast<const Adapter*>(p)->w)(tid, nt, b, e);
            }
        } adapter{&work};

        const int expected = (int)workers_.size();
        task_fn_ = &Adapter::invoke;
        task_ctx_ = &adapter;
        total_n_ = n;
        stretch_ = stretch;
        active_threads_ = actual_thr;
        expected_done_ = expected;
        failure_ = nullptr;
        done_.store(0, std::memory_order_relaxed);
        dispatcher_waiting_.store(false, std::memory_order_relaxed);

        // Publish work and wake workers (Dekker seq_cst pair prevents lost wakeups)
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_all();
        }

        // Calling thread executes tid = 0
        try {
            work(0, actual_thr, 0, std::min(n, stretch));
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu_);
            if (!failure_) failure_ = std::current_exception();
        }

        // Clock-bounded wait for ALL workers to observe this epoch, then sleep on done_cv_
        if (done_.load(std::memory_order_acquire) < expected) {
            const auto t_start = std::chrono::steady_clock::now();
            while (done_.load(std::memory_order_acquire) < expected) {
                for (int k = 0; k < 64 && done_.load(std::memory_order_acquire) < expected; ++k) {
                    cpu_pause();
                }
                if (done_.load(std::memory_order_acquire) >= expected) break;
                if (std::chrono::steady_clock::now() - t_start >= SPIN_BUDGET) {
                    std::unique_lock<std::mutex> lk(done_mu_);
                    dispatcher_waiting_.store(true, std::memory_order_seq_cst);
                    done_cv_.wait(lk, [&]() {
                        return done_.load(std::memory_order_seq_cst) >= expected;
                    });
                    dispatcher_waiting_.store(false, std::memory_order_relaxed);
                    break;
                }
            }
        }

        if (failure_) std::rethrow_exception(failure_);
    }

private:
    explicit ThreadPool(const int64_t pid) : owner_pid_(pid) {}

    static void shutdown_at_exit() {
        ThreadPool* p = g_pool_.exchange(nullptr, std::memory_order_acq_rel);
        if (p != nullptr && p->owner_pid_ == current_pid()) {
            delete p;
        }
    }

#if !defined(_WIN32)
    static void atfork_prepare() {
        pthread_mutex_lock(&g_init_mu_);
        ThreadPool* p = g_pool_.load(std::memory_order_acquire);
        if (p != nullptr && p->owner_pid_ == current_pid()) {
            p->dispatch_mu_.lock();
            g_atfork_locked_pool_ = p;
        } else {
            g_atfork_locked_pool_ = nullptr;
        }
    }

    static void atfork_parent() {
        if (g_atfork_locked_pool_ != nullptr) {
            g_atfork_locked_pool_->dispatch_mu_.unlock();
            g_atfork_locked_pool_ = nullptr;
        }
        pthread_mutex_unlock(&g_init_mu_);
    }

    static void atfork_child() {
        // Drop the parent's pool pointer without touching dead parent threads or mutexes.
        g_pool_.store(nullptr, std::memory_order_release);
        g_atfork_locked_pool_ = nullptr;
        pthread_mutex_init(&g_init_mu_, nullptr);
    }
#endif

    static ThreadPool& create_for_current_process(const int64_t pid) {
#if !defined(_WIN32)
        static std::once_flag hooks_once;
        std::call_once(hooks_once, []() {
            pthread_atfork(&ThreadPool::atfork_prepare, &ThreadPool::atfork_parent, &ThreadPool::atfork_child);
            std::atexit(&ThreadPool::shutdown_at_exit);
        });
        pthread_mutex_lock(&g_init_mu_);
        ThreadPool* p = g_pool_.load(std::memory_order_acquire);
        if (p == nullptr || p->owner_pid_ != pid) {
            // If pid changed via raw syscall bypassing atfork, abandon old parent pool safely.
            p = new ThreadPool(pid);
            g_pool_.store(p, std::memory_order_release);
        }
        pthread_mutex_unlock(&g_init_mu_);
        return *p;
#else
        static std::mutex init_mu;
        static std::once_flag exit_once;
        std::call_once(exit_once, []() { std::atexit(&ThreadPool::shutdown_at_exit); });
        std::lock_guard<std::mutex> lk(init_mu);
        ThreadPool* p = g_pool_.load(std::memory_order_acquire);
        if (p == nullptr) {
            p = new ThreadPool(pid);
            g_pool_.store(p, std::memory_order_release);
        }
        return *p;
#endif
    }

    void ensure_workers(const int needed) {
        if (needed <= (int)workers_.size()) return;
        const uint64_t cur_epoch = epoch_.load(std::memory_order_relaxed);
        try {
            while ((int)workers_.size() < needed) {
                const int tid = (int)workers_.size() + 1;
                workers_.emplace_back(&ThreadPool::worker_loop, this, tid, cur_epoch);
            }
        } catch (...) {
            // If OS refuses more threads, proceed with what we have
        }
    }

    void worker_loop(const int tid, uint64_t my_epoch) {
        while (true) {
            uint64_t ep = epoch_.load(std::memory_order_acquire);
            if (ep == my_epoch) {
                const auto t_start = std::chrono::steady_clock::now();
                while ((ep = epoch_.load(std::memory_order_acquire)) == my_epoch) {
                    for (int k = 0; k < 64 && (ep = epoch_.load(std::memory_order_acquire)) == my_epoch; ++k) {
                        cpu_pause();
                    }
                    if (ep != my_epoch) break;
                    if (std::chrono::steady_clock::now() - t_start >= SPIN_BUDGET) break;
                }
            }
            if (ep == my_epoch) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&]() {
                    return epoch_.load(std::memory_order_seq_cst) != my_epoch || stop_.load(std::memory_order_acquire);
                });
                sleeping_.fetch_sub(1, std::memory_order_relaxed);
                ep = epoch_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_epoch = ep;

            if (tid < active_threads_) {
                const int64_t b = std::min(total_n_, (int64_t)tid * stretch_);
                const int64_t e = std::min(total_n_, (int64_t)(tid + 1) * stretch_);
                try {
                    task_fn_(task_ctx_, tid, active_threads_, b, e);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu_);
                    if (!failure_) failure_ = std::current_exception();
                }
            }
            const int exp = expected_done_;
            const int finished = done_.fetch_add(1, std::memory_order_seq_cst) + 1;
            if (finished >= exp && dispatcher_waiting_.load(std::memory_order_seq_cst)) {
                {
                    std::lock_guard<std::mutex> lk(done_mu_);
                }
                done_cv_.notify_one();
            }
        }
    }

    static constexpr auto SPIN_BUDGET = std::chrono::microseconds(50);

    inline static std::atomic<ThreadPool*> g_pool_{nullptr};
#if !defined(_WIN32)
    inline static pthread_mutex_t g_init_mu_ = PTHREAD_MUTEX_INITIALIZER;
    inline static ThreadPool* g_atfork_locked_pool_ = nullptr;
#endif

    int64_t owner_pid_ = 0;
    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::mutex done_mu_;
    std::mutex err_mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    alignas(64) std::atomic<bool> dispatcher_waiting_{false};
    std::atomic<bool> stop_{false};

    TaskFn task_fn_ = nullptr;
    void* task_ctx_ = nullptr;
    int64_t total_n_ = 0;
    int64_t stretch_ = 0;
    int active_threads_ = 1;
    int expected_done_ = 0;
    std::exception_ptr failure_;
};

}  // namespace detail

// work(tid, n_threads, begin, end) over [0, n) in consecutive stretches
template <typename Work>
void in_threads_id(const int64_t n, const int64_t fewest, const Work& work) {
    detail::ThreadPool::instance().run(n, fewest, work);
}

// work(begin, end) over [0, n) in consecutive stretches, one per thread, each of `fewest` at least.
template <typename Work>
void in_threads(const int64_t n, const int64_t fewest, const Work& work) {
    detail::ThreadPool::instance().run(n, fewest, [&](int, int, const int64_t b, const int64_t e) {
        work(b, e);
    });
}

}  // namespace diffwarp
