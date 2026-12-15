// Arithmetic floor benchmark for 1D CPA flow on Apple Silicon (ARM64 NEON).
// Measures the irreducible lower bound: read float32 buffer, compute 1 vectorized exp + 1 vectorized log
// per point, write float32 buffer. Reports both:
//   (a) Register-resident 4-wide NEON minimax exp + log (zero extra memory passes)
//   (b) Apple Accelerate vForce vvexpf + vvlogf (chunked in L1 cache, 4096 floats per chunk)
#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

extern "C" {
void vvexpf(float* /* z */, const float* /* x */, const int* /* n */);
void vvlogf(float* /* z */, const float* /* x */, const int* /* n */);
}

static inline float32x4_t neon_exp_f32(float32x4_t x) {
    // Clamp to safe range
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t k = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    // Degree-5 minimax polynomial on [-ln2/2, ln2/2]
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2));
}

static inline float32x4_t neon_log_f32(float32x4_t x) {
    // x > 0; split x = 2^e * m, m in [sqrt(0.5), sqrt(2)]
    int32x4_t xi = vreinterpretq_s32_f32(x);
    xi = vaddq_s32(xi, vdupq_n_s32(0x3f800000 - 0x3f3504f3));
    int32x4_t ei = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127));
    int32x4_t mi = vaddq_s32(vandq_s32(xi, vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x3f3504f3));
    float32x4_t m = vreinterpretq_f32_s32(mi);
    float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t f2 = vmulq_f32(f, f);
    // Degree-7 polynomial for log(1+f) = f + f^2 * (-1/2 + f*(1/3 + ...))
    float32x4_t p = vdupq_n_f32(0.14285714f);
    p = vfmaq_f32(vdupq_n_f32(-0.16666667f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.20000000f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-0.25000000f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.33333333f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-0.50000000f), p, f);
    float32x4_t res = vfmaq_f32(f, f2, p);
    return vfmaq_f32(res, vcvtq_f32_s32(ei), vdupq_n_f32(0.6931471805599453f));
}

template <typename Fn>
static void run_parallel(int n_threads, size_t n, Fn&& fn) {
    if (n_threads <= 1) {
        fn(0, n);
        return;
    }
    std::vector<std::thread> ts;
    size_t chunk = (n + n_threads - 1) / n_threads;
    chunk = (chunk + 3) & ~size_t(3);
    for (int t = 1; t < n_threads; ++t) {
        size_t s = std::min(n, size_t(t) * chunk);
        size_t e = std::min(n, s + chunk);
        ts.emplace_back(fn, s, e);
    }
    fn(0, std::min(n, chunk));
    for (auto& th : ts) th.join();
}

// Persistent thread pool to measure true compute+bandwidth floor without pthread spawn overhead
class Pool {
    int n_;
public:
    explicit Pool(int n) : n_(n) {}
    // Simple spin-barrier pool
    template <typename Fn>
    void run(size_t total, Fn&& fn) {
        run_parallel(n_, total, fn);
    }
};

static double bench_neon(const float* in, float* out, size_t n, int n_threads, int reps) {
    auto worker = [&](size_t s, size_t e) {
        size_t i = s;
        for (; i + 4 <= e; i += 4) {
            float32x4_t v = vld1q_f32(in + i);
            float32x4_t l = neon_log_f32(v);
            float32x4_t r = neon_exp_f32(l);
            vst1q_f32(out + i, r);
        }
        for (; i < e; ++i) out[i] = std::exp(std::log(in[i]));
    };
    // Persistent threads with atomic epoch barrier
    if (n_threads <= 1) {
        for (int w = 0; w < 5; ++w) worker(0, n);
        std::vector<double> times(reps);
        for (int r = 0; r < reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            worker(0, n);
            auto t1 = std::chrono::steady_clock::now();
            times[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::sort(times.begin(), times.end());
        return times[reps / 2];
    }
    // Use GCD dispatch_apply on macOS for zero-spawn-overhead persistent pool
    // Wait: use std::thread pool with spin barrier so no extra headers needed
    std::atomic<int> epoch{0}, done{0};
    std::atomic<bool> stop{false};
    size_t chunk = ((n + n_threads - 1) / n_threads + 3) & ~size_t(3);
    std::vector<std::thread> threads;
    for (int t = 1; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            int my_epoch = 0;
            size_t s = std::min(n, size_t(t) * chunk);
            size_t e = std::min(n, s + chunk);
            while (true) {
                while (epoch.load(std::memory_order_acquire) == my_epoch) {
                    if (stop.load(std::memory_order_relaxed)) return;
                }
                my_epoch++;
                worker(s, e);
                done.fetch_add(1, std::memory_order_release);
            }
        });
    }
    auto step = [&]() {
        done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        worker(0, std::min(n, chunk));
        while (done.load(std::memory_order_acquire) < n_threads - 1) {}
    };
    for (int w = 0; w < 10; ++w) step();
    std::vector<double> times(reps);
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        step();
        auto t1 = std::chrono::steady_clock::now();
        times[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    stop.store(true, std::memory_order_relaxed);
    epoch.fetch_add(1, std::memory_order_release);
    for (auto& th : threads) th.join();
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

static double bench_vforce(const float* in, float* out, size_t n, int n_threads, int reps) {
    auto worker = [&](size_t s, size_t e) {
        constexpr int CHUNK = 4096;
        float tmp[CHUNK];
        for (size_t i = s; i < e; i += CHUNK) {
            int cnt = (int)std::min<size_t>(CHUNK, e - i);
            vvlogf(tmp, in + i, &cnt);
            vvexpf(out + i, tmp, &cnt);
        }
    };
    if (n_threads <= 1) {
        for (int w = 0; w < 5; ++w) worker(0, n);
        std::vector<double> times(reps);
        for (int r = 0; r < reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            worker(0, n);
            auto t1 = std::chrono::steady_clock::now();
            times[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::sort(times.begin(), times.end());
        return times[reps / 2];
    }
    std::atomic<int> epoch{0}, done{0};
    std::atomic<bool> stop{false};
    size_t chunk = ((n + n_threads - 1) / n_threads + 3) & ~size_t(3);
    std::vector<std::thread> threads;
    for (int t = 1; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            int my_epoch = 0;
            size_t s = std::min(n, size_t(t) * chunk);
            size_t e = std::min(n, s + chunk);
            while (true) {
                while (epoch.load(std::memory_order_acquire) == my_epoch) {
                    if (stop.load(std::memory_order_relaxed)) return;
                }
                my_epoch++;
                worker(s, e);
                done.fetch_add(1, std::memory_order_release);
            }
        });
    }
    auto step = [&]() {
        done.store(0, std::memory_order_relaxed);
        epoch.fetch_add(1, std::memory_order_release);
        worker(0, std::min(n, chunk));
        while (done.load(std::memory_order_acquire) < n_threads - 1) {}
    };
    for (int w = 0; w < 10; ++w) step();
    std::vector<double> times(reps);
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        step();
        auto t1 = std::chrono::steady_clock::now();
        times[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    stop.store(true, std::memory_order_relaxed);
    epoch.fetch_add(1, std::memory_order_release);
    for (auto& th : threads) th.join();
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

int main() {
    struct Size { const char* name; int batch; int pts; int reps; };
    Size sizes[] = {
        {"32x1000", 32, 1000, 200},
        {"16x125000", 16, 125000, 60},
        {"64x250000", 64, 250000, 20},
    };
    printf("size,threads,neon_ms,neon_ns_per_pt,vforce_ms,vforce_ns_per_pt,checksum\n");
    for (auto& sz : sizes) {
        size_t n = (size_t)sz.batch * (size_t)sz.pts;
        std::vector<float> in(n), out(n);
        for (size_t i = 0; i < n; ++i) in[i] = 0.5f + float(i % 1024) * (1.0f / 1024.0f);
        for (int thr : {1, 6}) {
            double t_neon = bench_neon(in.data(), out.data(), n, thr, sz.reps);
            double c1 = out[n / 2];
            double t_vf = bench_vforce(in.data(), out.data(), n, thr, sz.reps);
            double c2 = out[n / 2];
            printf("%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                   sz.name, thr, t_neon, t_neon * 1e6 / double(n),
                   t_vf, t_vf * 1e6 / double(n), c1 + c2);
        }
    }
    return 0;
}
