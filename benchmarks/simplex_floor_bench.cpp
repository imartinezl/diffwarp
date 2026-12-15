// Arithmetic + cell-lookup floor benchmark for SimplexWarp (2D triangles & 3D tetrahedra) on ARM64 NEON.
// Measures the irreducible lower bound per point and step:
//   one cell lookup (locate2 / locate3) + one d x (d+1) affine map (R u + p), repeated 50 steps,
//   across 6 threads in float32, for both uniform random points and a regular grid.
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

template <int D>
static inline void run_floor_2d_neon(
    const float* __restrict__ x0_in, const float* __restrict__ x1_in,
    float* __restrict__ x0_out, float* __restrict__ x1_out,
    const float* __restrict__ table, int n0, int n1, int steps, size_t s, size_t e) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t vn0  = vdupq_n_f32((float)n0);
    const float32x4_t vn1  = vdupq_n_f32((float)n1);
    const float32x4_t vm0  = vdupq_n_f32((float)(n0 - 1));
    const float32x4_t vm1  = vdupq_n_f32((float)(n1 - 1));
    const int32x4_t   in1  = vdupq_n_s32(n1);
    const int32x4_t   i0   = vdupq_n_s32(0);
    const int32x4_t   i1   = vdupq_n_s32(1);
    const int32x4_t   i2   = vdupq_n_s32(2);
    const int32x4_t   i3   = vdupq_n_s32(3);

    for (size_t idx = s; idx + 4 <= e; idx += 4) {
        float32x4_t px = vld1q_f32(x0_in + idx);
        float32x4_t py = vld1q_f32(x1_in + idx);
        for (int st = 0; st < steps; ++st) {
            const float32x4_t sx = vmulq_f32(px, vn0);
            const float32x4_t sy = vmulq_f32(py, vn1);
            const float32x4_t ix = vminq_f32(vmaxq_f32(sx, zero), vn0);
            const float32x4_t iy = vminq_f32(vmaxq_f32(sy, zero), vn1);
            const float32x4_t lx = vminq_f32(vrndmq_f32(ix), vm0);
            const float32x4_t ly = vminq_f32(vrndmq_f32(iy), vm1);
            const float32x4_t wx = vsubq_f32(ix, lx);
            const float32x4_t wy = vsubq_f32(iy, ly);
            const float32x4_t ux = vsubq_f32(sx, lx);
            const float32x4_t uy = vsubq_f32(sy, ly);
            const uint32x4_t below = vcleq_f32(wy, wx);
            const uint32x4_t anti  = vcleq_f32(wy, vsubq_f32(one, wx));
            const int32x4_t loc = vbslq_s32(below, vbslq_s32(anti, i0, i1), vbslq_s32(anti, i3, i2));
            const int32x4_t box = vmlaq_s32(vcvtq_s32_f32(ly), vcvtq_s32_f32(lx), in1);
            const int32x4_t pc  = vaddq_s32(vshlq_n_s32(box, 2), loc);
            const float* r0 = table + vgetq_lane_s32(pc, 0) * 6;
            const float* r1 = table + vgetq_lane_s32(pc, 1) * 6;
            const float* r2 = table + vgetq_lane_s32(pc, 2) * 6;
            const float* r3 = table + vgetq_lane_s32(pc, 3) * 6;
            const float32x4_t a00 = {r0[0], r1[0], r2[0], r3[0]};
            const float32x4_t a01 = {r0[1], r1[1], r2[1], r3[1]};
            const float32x4_t p0  = {r0[2], r1[2], r2[2], r3[2]};
            const float32x4_t a10 = {r0[3], r1[3], r2[3], r3[3]};
            const float32x4_t a11 = {r0[4], r1[4], r2[4], r3[4]};
            const float32x4_t p1  = {r0[5], r1[5], r2[5], r3[5]};
            px = vaddq_f32(px, vaddq_f32(vaddq_f32(vmulq_f32(a00, ux), vmulq_f32(a01, uy)), p0));
            py = vaddq_f32(py, vaddq_f32(vaddq_f32(vmulq_f32(a10, ux), vmulq_f32(a11, uy)), p1));
        }
        vst1q_f32(x0_out + idx, px);
        vst1q_f32(x1_out + idx, py);
    }
}

static inline void run_floor_3d_neon(
    const float* __restrict__ x0_in, const float* __restrict__ x1_in, const float* __restrict__ x2_in,
    float* __restrict__ x0_out, float* __restrict__ x1_out, float* __restrict__ x2_out,
    const float* __restrict__ table, int n0, int n1, int n2, int steps, size_t s, size_t e) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t vn0  = vdupq_n_f32((float)n0);
    const float32x4_t vn1  = vdupq_n_f32((float)n1);
    const float32x4_t vn2  = vdupq_n_f32((float)n2);
    const float32x4_t vm0  = vdupq_n_f32((float)(n0 - 1));
    const float32x4_t vm1  = vdupq_n_f32((float)(n1 - 1));
    const float32x4_t vm2  = vdupq_n_f32((float)(n2 - 1));
    const int32x4_t   in1  = vdupq_n_s32(n1);
    const int32x4_t   in2  = vdupq_n_s32(n2);
    const int32x4_t   i5   = vdupq_n_s32(5);
    const int32x4_t   onei = vdupq_n_s32(1);

    for (size_t idx = s; idx + 4 <= e; idx += 4) {
        float32x4_t px = vld1q_f32(x0_in + idx);
        float32x4_t py = vld1q_f32(x1_in + idx);
        float32x4_t pz = vld1q_f32(x2_in + idx);
        for (int st = 0; st < steps; ++st) {
            const float32x4_t sx = vmulq_f32(px, vn0);
            const float32x4_t sy = vmulq_f32(py, vn1);
            const float32x4_t sz = vmulq_f32(pz, vn2);
            const float32x4_t ix = vminq_f32(vmaxq_f32(sx, zero), vn0);
            const float32x4_t iy = vminq_f32(vmaxq_f32(sy, zero), vn1);
            const float32x4_t iz = vminq_f32(vmaxq_f32(sz, zero), vn2);
            const float32x4_t lx = vminq_f32(vrndmq_f32(ix), vm0);
            const float32x4_t ly = vminq_f32(vrndmq_f32(iy), vm1);
            const float32x4_t lz = vminq_f32(vrndmq_f32(iz), vm2);
            const float32x4_t wx = vsubq_f32(ix, lx);
            const float32x4_t wy = vsubq_f32(iy, ly);
            const float32x4_t wz = vsubq_f32(iz, lz);
            const float32x4_t ux = vsubq_f32(sx, lx);
            const float32x4_t uy = vsubq_f32(sy, ly);
            const float32x4_t uz = vsubq_f32(sz, lz);
            const int32x4_t ii = vcvtq_s32_f32(lx);
            const int32x4_t jj = vcvtq_s32_f32(ly);
            const int32x4_t kk = vcvtq_s32_f32(lz);
            const int32x4_t par = vandq_s32(vaddq_s32(vaddq_s32(ii, jj), kk), onei);
            const float32x4_t w_par = vcvtq_f32_s32(par);
            const float32x4_t w_1mpar = vsubq_f32(one, w_par);
            // Corner cutoffs q = 3, 2, 1, 0
            int32x4_t loc = vdupq_n_s32(0);
            // q=3: a=1,b=1,c=1^par
            {
                float32x4_t far = vaddq_f32(vaddq_f32(vsubq_f32(one, wx), vsubq_f32(one, wy)), vabdq_f32(wz, w_1mpar));
                loc = vbslq_s32(vcleq_f32(far, one), vdupq_n_s32(4), loc);
            }
            // q=2: a=0,b=1,c=par
            {
                float32x4_t far = vaddq_f32(vaddq_f32(wx, vsubq_f32(one, wy)), vabdq_f32(wz, w_par));
                loc = vbslq_s32(vcleq_f32(far, one), vdupq_n_s32(3), loc);
            }
            // q=1: a=1,b=0,c=par
            {
                float32x4_t far = vaddq_f32(vaddq_f32(vsubq_f32(one, wx), wy), vabdq_f32(wz, w_par));
                loc = vbslq_s32(vcleq_f32(far, one), vdupq_n_s32(2), loc);
            }
            // q=0: a=0,b=0,c=1^par
            {
                float32x4_t far = vaddq_f32(vaddq_f32(wx, wy), vabdq_f32(wz, w_1mpar));
                loc = vbslq_s32(vcleq_f32(far, one), vdupq_n_s32(1), loc);
            }
            const int32x4_t box = vmlaq_s32(kk, vmlaq_s32(jj, ii, in1), in2);
            const int32x4_t pc  = vmlaq_s32(loc, box, i5);
            const float* r0 = table + vgetq_lane_s32(pc, 0) * 12;
            const float* r1 = table + vgetq_lane_s32(pc, 1) * 12;
            const float* r2 = table + vgetq_lane_s32(pc, 2) * 12;
            const float* r3 = table + vgetq_lane_s32(pc, 3) * 12;
            auto row_dot = [&](int off) {
                const float32x4_t c0 = {r0[off+0], r1[off+0], r2[off+0], r3[off+0]};
                const float32x4_t c1 = {r0[off+1], r1[off+1], r2[off+1], r3[off+1]};
                const float32x4_t c2 = {r0[off+2], r1[off+2], r2[off+2], r3[off+2]};
                const float32x4_t c3 = {r0[off+3], r1[off+3], r2[off+3], r3[off+3]};
                return vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(c0, ux), vmulq_f32(c1, uy)), vmulq_f32(c2, uz)), c3);
            };
            const float32x4_t dx = row_dot(0);
            const float32x4_t dy = row_dot(4);
            const float32x4_t dz = row_dot(8);
            px = vaddq_f32(px, dx);
            py = vaddq_f32(py, dy);
            pz = vaddq_f32(pz, dz);
        }
        vst1q_f32(x0_out + idx, px);
        vst1q_f32(x1_out + idx, py);
        vst1q_f32(x2_out + idx, pz);
    }
}

template <typename Fn>
static double time_parallel(size_t n, int n_threads, int reps, Fn&& worker) {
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
    for (int w = 0; w < 3; ++w) step();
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
    printf("dim,nc,points_kind,total_points,steps,threads,floor_ms,ns_per_pt_step,checksum\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 0.002f);

    // 2D
    for (int nc : {2, 10, 30}) {
        size_t pieces = 4 * (size_t)nc * nc;
        std::vector<float> tbl(pieces * 6);
        for (auto& v : tbl) v = nd(rng);
        for (int kind = 0; kind < 2; ++kind) {
            size_t n = 16 * 125000;
            std::vector<float> x0(n), x1(n), y0(n), y1(n);
            if (kind == 0) {
                for (size_t i = 0; i < n; ++i) { x0[i] = dist(rng); x1[i] = dist(rng); }
            } else {
                for (size_t i = 0; i < n; ++i) { x0[i] = float(i % 500) / 500.0f; x1[i] = float((i / 500) % 250) / 250.0f; }
            }
            double ms = time_parallel(n, 6, 15, [&](size_t s, size_t e) {
                run_floor_2d_neon<2>(x0.data(), x1.data(), y0.data(), y1.data(), tbl.data(), nc, nc, 50, s, e);
            });
            printf("2D,%d,%s,%zu,50,6,%.3f,%.4f,%.4f\n", nc, kind == 0 ? "uniform" : "grid", n, ms, ms * 1e6 / double(n * 50), y0[n/2] + y1[n/2]);
        }
    }
    // 3D
    for (int nc : {2, 10, 20}) {
        size_t pieces = 5 * (size_t)nc * nc * nc;
        std::vector<float> tbl(pieces * 12);
        for (auto& v : tbl) v = nd(rng);
        for (int kind = 0; kind < 2; ++kind) {
            size_t n = 16 * 125000;
            std::vector<float> x0(n), x1(n), x2(n), y0(n), y1(n), y2(n);
            if (kind == 0) {
                for (size_t i = 0; i < n; ++i) { x0[i] = dist(rng); x1[i] = dist(rng); x2[i] = dist(rng); }
            } else {
                for (size_t i = 0; i < n; ++i) { x0[i] = float(i % 50) / 50.0f; x1[i] = float((i / 50) % 50) / 50.0f; x2[i] = float((i / 2500) % 50) / 50.0f; }
            }
            double ms = time_parallel(n, 6, 10, [&](size_t s, size_t e) {
                run_floor_3d_neon(x0.data(), x1.data(), x2.data(), y0.data(), y1.data(), y2.data(), tbl.data(), nc, nc, nc, 50, s, e);
            });
            printf("3D,%d,%s,%zu,50,6,%.3f,%.4f,%.4f\n", nc, kind == 0 ? "uniform" : "grid", n, ms, ms * 1e6 / double(n * 50), y0[n/2] + y1[n/2] + y2[n/2]);
        }
    }
    return 0;
}
