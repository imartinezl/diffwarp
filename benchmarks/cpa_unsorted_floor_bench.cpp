// Floor benchmark for UNSORTED random points in 1D CPA flow on Apple Silicon (ARM64 NEON).
// Measures the irreducible lower bound per point:
//   read random x -> locate cell (inv_width) -> gather table -> 1 NEON log -> 1 branchless binary
//   search on Q[0..nc] -> 1 NEON exp -> write y.
// Tested for nc = 50 (L1 resident tables) and nc = 2000 (L1/L2 pressure) across 3 sizes, 6 threads.
#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

static inline float32x4_t neon_exp_f32(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(80.0f)), vdupq_n_f32(-80.0f));
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    const int32x4_t k = vcvtq_s32_f32(kf);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, vdupq_n_f32(0.693359375f)), kf, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t pow2 = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2));
}

static inline float32x4_t neon_log_f32(float32x4_t x) {
    int32x4_t xi = vreinterpretq_s32_f32(x);
    xi = vaddq_s32(xi, vdupq_n_s32(0x3f800000 - 0x3f3504f3));
    const int32x4_t ei = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127));
    const int32x4_t mi = vaddq_s32(vandq_s32(xi, vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x3f3504f3));
    const float32x4_t f = vsubq_f32(vreinterpretq_f32_s32(mi), vdupq_n_f32(1.0f));
    const float32x4_t f2 = vmulq_f32(f, f);
    float32x4_t p = vdupq_n_f32(0.14285714f);
    p = vfmaq_f32(vdupq_n_f32(-0.16666667f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.20000000f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-0.25000000f), p, f);
    p = vfmaq_f32(vdupq_n_f32(0.33333333f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-0.50000000f), p, f);
    return vfmaq_f32(vfmaq_f32(f, f2, p), vcvtq_f32_s32(ei), vdupq_n_f32(0.6931471805599453f));
}

static inline int branchless_bsearch(const float* Q, int n, float v) {
    int base = 0, len = n;
    while (len > 1) {
        const int half = len >> 1;
        base += (Q[base + half] <= v) ? half : 0;
        len -= half;
    }
    return (Q[base] <= v) ? base + 1 : base;
}

static double bench_unsorted_floor(const float* in, float* out, const float* Q, const float* slope,
                                   size_t n, int nc, int n_threads, int reps) {
    const float inv_w = (float)nc;
    auto worker = [&](size_t s, size_t e) {
        const float32x4_t vinv = vdupq_n_f32(inv_w);
        const int32x4_t z0 = vdupq_n_s32(0);
        const int32x4_t cmax = vdupq_n_s32(nc - 1);
        for (size_t i = s; i + 4 <= e; i += 4) {
            const float32x4_t xv = vld1q_f32(in + i);
            int32x4_t cv = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(xv, vinv)));
            cv = vmaxq_s32(z0, vminq_s32(cmax, cv));
            int c0 = vgetq_lane_s32(cv, 0), c1 = vgetq_lane_s32(cv, 1);
            int c2 = vgetq_lane_s32(cv, 2), c3 = vgetq_lane_s32(cv, 3);
            float32x4_t sv = {slope[c0], slope[c1], slope[c2], slope[c3]};
            float32x4_t lv = neon_log_f32(vaddq_f32(vdupq_n_f32(1.0f), vmulq_f32(xv, sv)));
            float clk[4];
            vst1q_f32(clk, lv);
            int m0 = branchless_bsearch(Q, nc + 1, clk[0]);
            int m1 = branchless_bsearch(Q, nc + 1, clk[1]);
            int m2 = branchless_bsearch(Q, nc + 1, clk[2]);
            int m3 = branchless_bsearch(Q, nc + 1, clk[3]);
            float32x4_t qv = {Q[m0], Q[m1], Q[m2], Q[m3]};
            float32x4_t yv = neon_exp_f32(vsubq_f32(lv, qv));
            vst1q_f32(out + i, yv);
        }
    };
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
    for (int w = 0; w < 8; ++w) step();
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
    printf("size,nc,threads,floor_ms,floor_ns_per_pt,checksum\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    struct Sz { const char* name; size_t n; int reps; };
    Sz sizes[] = {{"32x1000", 32000, 100}, {"16x125000", 2000000, 40}, {"64x250000", 16000000, 15}};
    for (int nc : {50, 2000}) {
        std::vector<float> Q(nc + 2), slope(nc + 1);
        for (int i = 0; i <= nc + 1; ++i) Q[i] = float(i) / float(nc);
        for (int i = 0; i <= nc; ++i) slope[i] = 0.5f + 0.1f * float(i % 7);
        for (auto& sz : sizes) {
            std::vector<float> in(sz.n), out(sz.n);
            for (size_t i = 0; i < sz.n; ++i) in[i] = dist(rng);
            double ms = bench_unsorted_floor(in.data(), out.data(), Q.data(), slope.data(), sz.n, nc, 6, sz.reps);
            printf("%s,%d,6,%.4f,%.4f,%.4f\n", sz.name, nc, ms, ms * 1e6 / double(sz.n), out[sz.n / 2]);
        }
    }
    return 0;
}
