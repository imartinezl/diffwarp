// How the C++ kernels share their work among threads.
#pragma once

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include <algorithm>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace diffwarp {

const int64_t FEWEST = 4096;  // points, or cells, that are worth a thread

// work(begin, end) over [0, n) in consecutive stretches, one per thread, each of `fewest` at
// least. The parallel_for of PyTorch is not used: where PyTorch is built with OpenMP, as its
// packages for Linux and macOS are, it runs in one thread in an extension that is not compiled
// with OpenMP itself.
template <typename Work>
void in_threads(const int64_t n, const int64_t fewest, const Work& work) {
    const int64_t threads = std::min<int64_t>(at::get_num_threads(), n / fewest);
    if (threads <= 1 || at::in_parallel_region()) {
        work(0, n);
        return;
    }
    const int64_t stretch = (n + threads - 1) / threads;
    std::exception_ptr failure;
    std::mutex guard;
    const auto run = [&](const int64_t k) {
        try {
            work(std::min(n, k * stretch), std::min(n, (k + 1) * stretch));
        } catch (...) {
            const std::lock_guard<std::mutex> lock(guard);
            if (!failure) failure = std::current_exception();
        }
    };
    std::vector<std::thread> others;
    try {
        for (int64_t k = 1; k < threads; ++k) others.emplace_back(run, k);
    } catch (...) {  // no more threads to be had: this one does what is left
        for (int64_t k = (int64_t)others.size() + 1; k < threads; ++k) run(k);
    }
    run(0);
    for (auto& other : others) other.join();
    if (failure) std::rethrow_exception(failure);
}

}  // namespace diffwarp
