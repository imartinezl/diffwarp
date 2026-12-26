// The kernels of `simplex_flow(gradient="kernel")` on the CPU, and what Python calls on any
// device.
//
//   steps(...)       where the fixed steps take every point
//   steps_back(...)  the gradients in the table of the steps and in the points: [d_table, dx]
//
// The scalar arithmetic of one point is in steps.h. On ARM64 (when DIFFWARP_NO_NEON is not set),
// float32 forward and backward process 4 points at a time with NEON (8 points interleaved in
// forward) using unfused mul/add in the exact same parenthesization as steps.h so forward output
// stays bit-for-bit identical to the scalar kernel and the tensor operations.
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <vector>

#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
#include <arm_neon.h>
#define DW_STEPS_NEON 1
#else
#define DW_STEPS_NEON 0
#endif

#include "bindings.h"
#include "blockexp.h"
#include "steps.h"
#include "table.h"
#include "threads.h"

namespace {

using diffwarp::in_threads;
using diffwarp::StepInputs;
using diffwarp::StepLdInputs;

// Points that are worth a thread
int64_t fewest_points(const StepInputs& in) { return std::max<int64_t>(1, diffwarp::FEWEST / in.steps); }
int64_t fewest_points_ld(const StepLdInputs& in) { return std::max<int64_t>(1, diffwarp::FEWEST / in.steps); }

#if DW_STEPS_NEON

static inline int32x4_t box_of_4(
    const float32x4_t x, const float32x4_t vnf, const float32x4_t vnm1, float32x4_t* chooses, float32x4_t* u) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t s = vmulq_f32(x, vnf);
    // Match scalar: s < 0 ? 0 : (s > n ? n : s), preserving NaN semantics
    const uint32x4_t lt0 = vcltq_f32(s, zero);
    const uint32x4_t gtn = vcgtq_f32(s, vnf);
    const float32x4_t inside = vbslq_f32(lt0, zero, vbslq_f32(gtn, vnf, s));
    float32x4_t low = vrndmq_f32(inside);
    low = vbslq_f32(vcgtq_f32(low, vnm1), vnm1, low);
    low = vbslq_f32(vcgeq_f32(low, zero), low, zero);
    *chooses = vsubq_f32(inside, low);
    *u = vsubq_f32(s, low);
    return vcvtq_s32_f32(low);
}

static inline int32x4_t locate2_4(
    const float32x4_t x0, const float32x4_t x1, const float32x4_t vn0, const float32x4_t vn0m1,
    const float32x4_t vn1, const float32x4_t vn1m1, const int32x4_t in1, float32x4_t* u0, float32x4_t* u1) {
    float32x4_t w0, w1;
    const int32x4_t i = box_of_4(x0, vn0, vn0m1, &w0, u0);
    const int32x4_t j = box_of_4(x1, vn1, vn1m1, &w1, u1);
    const uint32x4_t below = vcleq_f32(w1, w0);
    const uint32x4_t anti = vcleq_f32(w1, vsubq_f32(vdupq_n_f32(1.0f), w0));
    const int32x4_t loc_b = vbslq_s32(anti, vdupq_n_s32(0), vdupq_n_s32(1));
    const int32x4_t loc_a = vbslq_s32(anti, vdupq_n_s32(3), vdupq_n_s32(2));
    const int32x4_t local = vbslq_s32(below, loc_b, loc_a);
    const int32x4_t box = vmlaq_s32(j, i, in1);
    return vaddq_s32(vshlq_n_s32(box, 2), local);
}

static inline int32x4_t locate3_4(
    const float32x4_t x0, const float32x4_t x1, const float32x4_t x2,
    const float32x4_t vn0, const float32x4_t vn0m1, const float32x4_t vn1, const float32x4_t vn1m1,
    const float32x4_t vn2, const float32x4_t vn2m1, const int32x4_t in1, const int32x4_t in2,
    float32x4_t* u0, float32x4_t* u1, float32x4_t* u2) {
    float32x4_t w0, w1, w2;
    const int32x4_t i = box_of_4(x0, vn0, vn0m1, &w0, u0);
    const int32x4_t j = box_of_4(x1, vn1, vn1m1, &w1, u1);
    const int32x4_t k = box_of_4(x2, vn2, vn2m1, &w2, u2);
    const int32x4_t parity = vandq_s32(vaddq_s32(vaddq_s32(i, j), k), vdupq_n_s32(1));
    const float32x4_t one = vdupq_n_f32(1.0f);
    int32x4_t local = vdupq_n_s32(0);
    for (int q = 3; q >= 0; --q) {
        const float32x4_t af = vdupq_n_f32(static_cast<float>(q & 1));
        const float32x4_t bf = vdupq_n_f32(static_cast<float>(q >> 1));
        const int32x4_t ci = veorq_s32(vdupq_n_s32((q & 1) ^ (q >> 1) ^ 1), parity);
        const float32x4_t cf = vcvtq_f32_s32(ci);
        const float32x4_t far = vaddq_f32(
            vaddq_f32(vabsq_f32(vsubq_f32(w0, af)), vabsq_f32(vsubq_f32(w1, bf))),
            vabsq_f32(vsubq_f32(w2, cf)));
        local = vbslq_s32(vcleq_f32(far, one), vdupq_n_s32(q + 1), local);
    }
    const int32x4_t box = vmlaq_s32(k, vmlaq_s32(j, i, in1), in2);
    return vaddq_s32(vaddq_s32(vshlq_n_s32(box, 2), box), local);
}

static inline void transpose4x4(
    float32x4_t& r0, float32x4_t& r1, float32x4_t& r2, float32x4_t& r3) {
    const float32x4_t t0 = vtrn1q_f32(r0, r1);
    const float32x4_t t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3);
    const float32x4_t t3 = vtrn2q_f32(r2, r3);
    r0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    r1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    r2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    r3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

static inline void gather2_rows(
    const float* mine, const int32_t p0, const int32_t p1, const int32_t p2, const int32_t p3,
    float32x4_t& c00, float32x4_t& c01, float32x4_t& c02,
    float32x4_t& c10, float32x4_t& c11, float32x4_t& c12) {
    const float* r0 = mine + static_cast<int64_t>(p0) * 6;
    if (p0 == p1 && p0 == p2 && p0 == p3) {
        c00 = vdupq_n_f32(r0[0]);
        c01 = vdupq_n_f32(r0[1]);
        c02 = vdupq_n_f32(r0[2]);
        c10 = vdupq_n_f32(r0[3]);
        c11 = vdupq_n_f32(r0[4]);
        c12 = vdupq_n_f32(r0[5]);
        return;
    }
    const float* r1 = mine + static_cast<int64_t>(p1) * 6;
    const float* r2 = mine + static_cast<int64_t>(p2) * 6;
    const float* r3 = mine + static_cast<int64_t>(p3) * 6;
    // Load first 4 floats of each row [r00, r01, r02, r10] and transpose 4x4
    float32x4_t a0 = vld1q_f32(r0);
    float32x4_t a1 = vld1q_f32(r1);
    float32x4_t a2 = vld1q_f32(r2);
    float32x4_t a3 = vld1q_f32(r3);
    transpose4x4(a0, a1, a2, a3);
    c00 = a0;
    c01 = a1;
    c02 = a2;
    c10 = a3;
    // Load last 2 floats [r11, r12] of each row
    const float32x2_t b0 = vld1_f32(r0 + 4);
    const float32x2_t b1 = vld1_f32(r1 + 4);
    const float32x2_t b2 = vld1_f32(r2 + 4);
    const float32x2_t b3 = vld1_f32(r3 + 4);
    const float32x2_t lo01 = vtrn1_f32(b0, b1);
    const float32x2_t hi01 = vtrn2_f32(b0, b1);
    const float32x2_t lo23 = vtrn1_f32(b2, b3);
    const float32x2_t hi23 = vtrn2_f32(b2, b3);
    c11 = vcombine_f32(lo01, lo23);
    c12 = vcombine_f32(hi01, hi23);
}

static inline void step2_4(
    const float* mine, const float32x4_t vn0, const float32x4_t vn0m1,
    const float32x4_t vn1, const float32x4_t vn1m1, const int32x4_t in1,
    float32x4_t& x0, float32x4_t& x1) {
    float32x4_t u0, u1;
    const int32x4_t p = locate2_4(x0, x1, vn0, vn0m1, vn1, vn1m1, in1, &u0, &u1);
    alignas(16) int32_t idx[4];
    vst1q_s32(idx, p);
    float32x4_t c00, c01, c02, c10, c11, c12;
    gather2_rows(mine, idx[0], idx[1], idx[2], idx[3], c00, c01, c02, c10, c11, c12);
    // Exact same unfused parenthesization as step<float, 2>
    const float32x4_t add0 = vaddq_f32(vaddq_f32(vmulq_f32(c00, u0), vmulq_f32(c01, u1)), c02);
    const float32x4_t add1 = vaddq_f32(vaddq_f32(vmulq_f32(c10, u0), vmulq_f32(c11, u1)), c12);
    x0 = vaddq_f32(x0, add0);
    x1 = vaddq_f32(x1, add1);
}

static inline void step3_4(
    const float* mine, const float32x4_t vn0, const float32x4_t vn0m1,
    const float32x4_t vn1, const float32x4_t vn1m1, const float32x4_t vn2, const float32x4_t vn2m1,
    const int32x4_t in1, const int32x4_t in2,
    float32x4_t& x0, float32x4_t& x1, float32x4_t& x2) {
    float32x4_t u0, u1, u2;
    const int32x4_t p = locate3_4(x0, x1, x2, vn0, vn0m1, vn1, vn1m1, vn2, vn2m1, in1, in2, &u0, &u1, &u2);
    alignas(16) int32_t idx[4];
    vst1q_s32(idx, p);
    const float* r0 = mine + static_cast<int64_t>(idx[0]) * 12;
    float32x4_t c0, c1, c2, c3;
    if (idx[0] == idx[1] && idx[0] == idx[2] && idx[0] == idx[3]) {
        const float32x4_t a0 = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(vdupq_n_f32(r0[0]), u0), vmulq_f32(vdupq_n_f32(r0[1]), u1)), vmulq_f32(vdupq_n_f32(r0[2]), u2)), vdupq_n_f32(r0[3]));
        const float32x4_t a1 = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(vdupq_n_f32(r0[4]), u0), vmulq_f32(vdupq_n_f32(r0[5]), u1)), vmulq_f32(vdupq_n_f32(r0[6]), u2)), vdupq_n_f32(r0[7]));
        const float32x4_t a2 = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(vdupq_n_f32(r0[8]), u0), vmulq_f32(vdupq_n_f32(r0[9]), u1)), vmulq_f32(vdupq_n_f32(r0[10]), u2)), vdupq_n_f32(r0[11]));
        x0 = vaddq_f32(x0, a0);
        x1 = vaddq_f32(x1, a1);
        x2 = vaddq_f32(x2, a2);
        return;
    }
    const float* r1 = mine + static_cast<int64_t>(idx[1]) * 12;
    const float* r2 = mine + static_cast<int64_t>(idx[2]) * 12;
    const float* r3 = mine + static_cast<int64_t>(idx[3]) * 12;
    // Row 0 of 3x4
    c0 = vld1q_f32(r0);
    c1 = vld1q_f32(r1);
    c2 = vld1q_f32(r2);
    c3 = vld1q_f32(r3);
    transpose4x4(c0, c1, c2, c3);
    const float32x4_t a0 = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(c0, u0), vmulq_f32(c1, u1)), vmulq_f32(c2, u2)), c3);
    // Row 1 of 3x4
    c0 = vld1q_f32(r0 + 4);
    c1 = vld1q_f32(r1 + 4);
    c2 = vld1q_f32(r2 + 4);
    c3 = vld1q_f32(r3 + 4);
    transpose4x4(c0, c1, c2, c3);
    const float32x4_t a1 = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(c0, u0), vmulq_f32(c1, u1)), vmulq_f32(c2, u2)), c3);
    // Row 2 of 3x4
    c0 = vld1q_f32(r0 + 8);
    c1 = vld1q_f32(r1 + 8);
    c2 = vld1q_f32(r2 + 8);
    c3 = vld1q_f32(r3 + 8);
    transpose4x4(c0, c1, c2, c3);
    const float32x4_t a2 = vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(c0, u0), vmulq_f32(c1, u1)), vmulq_f32(c2, u2)), c3);
    x0 = vaddq_f32(x0, a0);
    x1 = vaddq_f32(x1, a1);
    x2 = vaddq_f32(x2, a2);
}

static at::Tensor steps_cpu_f32_2d_neon(const StepInputs& in) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor y = at::empty({n_batch, n_points, 2}, in.table.options());
    const float* x = in.x.data_ptr<float>();
    const float* table = in.table.data_ptr<float>();
    float* out = y.data_ptr<float>();
    const int n0 = in.n[0], n1 = in.n[1], n_steps = in.steps;
    const float32x4_t vn0 = vdupq_n_f32(static_cast<float>(n0)), vn0m1 = vdupq_n_f32(static_cast<float>(n0 - 1));
    const float32x4_t vn1 = vdupq_n_f32(static_cast<float>(n1)), vn1m1 = vdupq_n_f32(static_cast<float>(n1 - 1));
    const int32x4_t in1 = vdupq_n_s32(n1);
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const float* mine = table + b * pieces * 6;
            const float* x_base = x + (x_rows == 1 ? 0 : first) * 2;
            // Process 8 points (2x4 NEON) at a time to hide gather latency
            for (; j + 8 <= row_end; j += 8) {
                const int64_t i = j - first;
                const float32x4x2_t a = vld2q_f32(x_base + i * 2);
                const float32x4x2_t c = vld2q_f32(x_base + (i + 4) * 2);
                float32x4_t ax0 = a.val[0], ax1 = a.val[1];
                float32x4_t cx0 = c.val[0], cx1 = c.val[1];
                for (int s = 0; s < n_steps; ++s) {
                    step2_4(mine, vn0, vn0m1, vn1, vn1m1, in1, ax0, ax1);
                    step2_4(mine, vn0, vn0m1, vn1, vn1m1, in1, cx0, cx1);
                }
                const float32x4x2_t oa = {{ax0, ax1}};
                const float32x4x2_t oc = {{cx0, cx1}};
                vst2q_f32(out + j * 2, oa);
                vst2q_f32(out + (j + 4) * 2, oc);
            }
            for (; j + 4 <= row_end; j += 4) {
                const int64_t i = j - first;
                const float32x4x2_t a = vld2q_f32(x_base + i * 2);
                float32x4_t ax0 = a.val[0], ax1 = a.val[1];
                for (int s = 0; s < n_steps; ++s) step2_4(mine, vn0, vn0m1, vn1, vn1m1, in1, ax0, ax1);
                const float32x4x2_t oa = {{ax0, ax1}};
                vst2q_f32(out + j * 2, oa);
            }
            for (; j < row_end; ++j) {
                const float* from = x_base + (j - first) * 2;
                float p[3] = {from[0], from[1], 0.0f};
                for (int s = 0; s < n_steps; ++s) diffwarp::step<float, 2>(mine, in.n, p);
                out[j * 2] = p[0];
                out[j * 2 + 1] = p[1];
            }
        }
    });
    return y;
}

static at::Tensor steps_cpu_f32_3d_neon(const StepInputs& in) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor y = at::empty({n_batch, n_points, 3}, in.table.options());
    const float* x = in.x.data_ptr<float>();
    const float* table = in.table.data_ptr<float>();
    float* out = y.data_ptr<float>();
    const int n0 = in.n[0], n1 = in.n[1], n2 = in.n[2], n_steps = in.steps;
    const float32x4_t vn0 = vdupq_n_f32(static_cast<float>(n0)), vn0m1 = vdupq_n_f32(static_cast<float>(n0 - 1));
    const float32x4_t vn1 = vdupq_n_f32(static_cast<float>(n1)), vn1m1 = vdupq_n_f32(static_cast<float>(n1 - 1));
    const float32x4_t vn2 = vdupq_n_f32(static_cast<float>(n2)), vn2m1 = vdupq_n_f32(static_cast<float>(n2 - 1));
    const int32x4_t in1 = vdupq_n_s32(n1), in2 = vdupq_n_s32(n2);
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const float* mine = table + b * pieces * 12;
            const float* x_base = x + (x_rows == 1 ? 0 : first) * 3;
            for (; j + 8 <= row_end; j += 8) {
                const int64_t i = j - first;
                const float32x4x3_t a = vld3q_f32(x_base + i * 3);
                const float32x4x3_t c = vld3q_f32(x_base + (i + 4) * 3);
                float32x4_t ax0 = a.val[0], ax1 = a.val[1], ax2 = a.val[2];
                float32x4_t cx0 = c.val[0], cx1 = c.val[1], cx2 = c.val[2];
                for (int s = 0; s < n_steps; ++s) {
                    step3_4(mine, vn0, vn0m1, vn1, vn1m1, vn2, vn2m1, in1, in2, ax0, ax1, ax2);
                    step3_4(mine, vn0, vn0m1, vn1, vn1m1, vn2, vn2m1, in1, in2, cx0, cx1, cx2);
                }
                const float32x4x3_t oa = {{ax0, ax1, ax2}};
                const float32x4x3_t oc = {{cx0, cx1, cx2}};
                vst3q_f32(out + j * 3, oa);
                vst3q_f32(out + (j + 4) * 3, oc);
            }
            for (; j + 4 <= row_end; j += 4) {
                const int64_t i = j - first;
                const float32x4x3_t a = vld3q_f32(x_base + i * 3);
                float32x4_t ax0 = a.val[0], ax1 = a.val[1], ax2 = a.val[2];
                for (int s = 0; s < n_steps; ++s) {
                    step3_4(mine, vn0, vn0m1, vn1, vn1m1, vn2, vn2m1, in1, in2, ax0, ax1, ax2);
                }
                const float32x4x3_t oa = {{ax0, ax1, ax2}};
                vst3q_f32(out + j * 3, oa);
            }
            for (; j < row_end; ++j) {
                const float* from = x_base + (j - first) * 3;
                float p[3] = {from[0], from[1], from[2]};
                for (int s = 0; s < n_steps; ++s) diffwarp::step<float, 3>(mine, in.n, p);
                out[j * 3] = p[0];
                out[j * 3 + 1] = p[1];
                out[j * 3 + 2] = p[2];
            }
        }
    });
    return y;
}

static std::vector<at::Tensor> steps_back_cpu_f32_2d_neon(
    const StepInputs& in, const at::Tensor& gy, const bool need_x, const bool need_table) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor d_table = need_table ? at::zeros({n_batch, pieces, 2, 3}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, 2}, in.table.options()) : at::Tensor();
    const float* x = in.x.data_ptr<float>();
    const float* table = in.table.data_ptr<float>();
    const float* g = gy.data_ptr<float>();
    float* p_table = need_table ? d_table.data_ptr<float>() : nullptr;
    float* p_dx = need_x ? dx.data_ptr<float>() : nullptr;
    const int n0 = in.n[0], n1 = in.n[1], n_steps = in.steps;
    const int stretch = diffwarp::stretch_of(n_steps);
    const int stretches = (n_steps + stretch - 1) / stretch;
    const float32x4_t vn0 = vdupq_n_f32(static_cast<float>(n0)), vn0m1 = vdupq_n_f32(static_cast<float>(n0 - 1));
    const float32x4_t vn1 = vdupq_n_f32(static_cast<float>(n1)), vn1m1 = vdupq_n_f32(static_cast<float>(n1 - 1));
    const int32x4_t in1 = vdupq_n_s32(n1);
    std::mutex guard;
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        std::vector<float> part;
        float32x4_t kept0[diffwarp::STEP_STRETCH], kept1[diffwarp::STEP_STRETCH];
        float32x4_t path0[diffwarp::STEP_STRETCH], path1[diffwarp::STEP_STRETCH];
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const bool whole = j == first && row_end == first + n_points;
            float* sums = nullptr;
            if (need_table) {
                if (whole) {
                    sums = p_table + b * pieces * 6;
                } else {
                    part.assign(pieces * 6, 0.0f);
                    sums = part.data();
                }
            }
            const float* mine = table + b * pieces * 6;
            const float* x_base = x + (x_rows == 1 ? 0 : first) * 2;
            for (; j + 4 <= row_end; j += 4) {
                const int64_t i0 = j - first;
                const float32x4x2_t st = vld2q_f32(x_base + i0 * 2);
                const float32x4x2_t lg = vld2q_f32(g + j * 2);
                float32x4_t px0 = st.val[0], px1 = st.val[1];
                float32x4_t lam0 = lg.val[0], lam1 = lg.val[1];
                for (int gg = 0; gg < stretches; ++gg) {
                    kept0[gg] = px0;
                    kept1[gg] = px1;
                    if (gg + 1 < stretches) {
                        for (int s = 0; s < stretch; ++s) step2_4(mine, vn0, vn0m1, vn1, vn1m1, in1, px0, px1);
                    }
                }
                for (int gg = stretches - 1; gg >= 0; --gg) {
                    const int count = gg + 1 < stretches ? stretch : n_steps - gg * stretch;
                    px0 = kept0[gg];
                    px1 = kept1[gg];
                    for (int s = 0; s < count; ++s) {
                        path0[s] = px0;
                        path1[s] = px1;
                        if (s + 1 < count) step2_4(mine, vn0, vn0m1, vn1, vn1m1, in1, px0, px1);
                    }
                    for (int s = count - 1; s >= 0; --s) {
                        float32x4_t u0, u1;
                        const int32x4_t p = locate2_4(path0[s], path1[s], vn0, vn0m1, vn1, vn1m1, in1, &u0, &u1);
                        alignas(16) int32_t idx[4];
                        vst1q_s32(idx, p);
                        const bool same = (idx[0] == idx[1] && idx[0] == idx[2] && idx[0] == idx[3]);
                        if (need_table) {
                            const float32x4_t d00 = vmulq_f32(lam0, u0);
                            const float32x4_t d01 = vmulq_f32(lam0, u1);
                            const float32x4_t d10 = vmulq_f32(lam1, u0);
                            const float32x4_t d11 = vmulq_f32(lam1, u1);
                            if (same) {
                                float* dst = sums + static_cast<int64_t>(idx[0]) * 6;
                                dst[0] += vaddvq_f32(d00);
                                dst[1] += vaddvq_f32(d01);
                                dst[2] += vaddvq_f32(lam0);
                                dst[3] += vaddvq_f32(d10);
                                dst[4] += vaddvq_f32(d11);
                                dst[5] += vaddvq_f32(lam1);
                            } else {
                                alignas(16) float a00[4], a01[4], a02[4], a10[4], a11[4], a12[4];
                                vst1q_f32(a00, d00);
                                vst1q_f32(a01, d01);
                                vst1q_f32(a02, lam0);
                                vst1q_f32(a10, d10);
                                vst1q_f32(a11, d11);
                                vst1q_f32(a12, lam1);
                                for (int l = 0; l < 4; ++l) {
                                    float* dst = sums + static_cast<int64_t>(idx[l]) * 6;
                                    dst[0] += a00[l];
                                    dst[1] += a01[l];
                                    dst[2] += a02[l];
                                    dst[3] += a10[l];
                                    dst[4] += a11[l];
                                    dst[5] += a12[l];
                                }
                            }
                        }
                        float32x4_t c00, c01, c02, c10, c11, c12;
                        gather2_rows(mine, idx[0], idx[1], idx[2], idx[3], c00, c01, c02, c10, c11, c12);
                        const float32x4_t m0 = vmulq_f32(vn0, vaddq_f32(vmulq_f32(lam0, c00), vmulq_f32(lam1, c10)));
                        const float32x4_t m1 = vmulq_f32(vn1, vaddq_f32(vmulq_f32(lam0, c01), vmulq_f32(lam1, c11)));
                        lam0 = vaddq_f32(lam0, m0);
                        lam1 = vaddq_f32(lam1, m1);
                    }
                }
                if (need_x) {
                    const float32x4x2_t ol = {{lam0, lam1}};
                    vst2q_f32(p_dx + j * 2, ol);
                }
            }
            const auto add = [sums](const int64_t piece, const float* sum) {
                for (int m = 0; m < 6; ++m) sums[piece * 6 + m] += sum[m];
            };
            for (; j < row_end; ++j) {
                const float* from = x_base + (j - first) * 2;
                float start[3] = {from[0], from[1], 0.0f}, lam[3] = {g[j * 2], g[j * 2 + 1], 0.0f};
                diffwarp::back<float, 2>(mine, in.n, n_steps, start, lam, need_table, add);
                if (need_x) {
                    p_dx[j * 2] = lam[0];
                    p_dx[j * 2 + 1] = lam[1];
                }
            }
            if (need_table && !whole) {
                const std::lock_guard<std::mutex> lock(guard);
                float* all = p_table + b * pieces * 6;
                for (int64_t m = 0; m < pieces * 6; ++m) all[m] += part[m];
            }
        }
    });
    return {d_table, dx};
}

static std::vector<at::Tensor> steps_back_cpu_f32_3d_neon(
    const StepInputs& in, const at::Tensor& gy, const bool need_x, const bool need_table) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor d_table = need_table ? at::zeros({n_batch, pieces, 3, 4}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, 3}, in.table.options()) : at::Tensor();
    const float* x = in.x.data_ptr<float>();
    const float* table = in.table.data_ptr<float>();
    const float* g = gy.data_ptr<float>();
    float* p_table = need_table ? d_table.data_ptr<float>() : nullptr;
    float* p_dx = need_x ? dx.data_ptr<float>() : nullptr;
    const int n0 = in.n[0], n1 = in.n[1], n2 = in.n[2], n_steps = in.steps;
    const int stretch = diffwarp::stretch_of(n_steps);
    const int stretches = (n_steps + stretch - 1) / stretch;
    const float32x4_t vn0 = vdupq_n_f32(static_cast<float>(n0)), vn0m1 = vdupq_n_f32(static_cast<float>(n0 - 1));
    const float32x4_t vn1 = vdupq_n_f32(static_cast<float>(n1)), vn1m1 = vdupq_n_f32(static_cast<float>(n1 - 1));
    const float32x4_t vn2 = vdupq_n_f32(static_cast<float>(n2)), vn2m1 = vdupq_n_f32(static_cast<float>(n2 - 1));
    const int32x4_t in1 = vdupq_n_s32(n1), in2 = vdupq_n_s32(n2);
    std::mutex guard;
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        std::vector<float> part;
        float32x4_t kept0[diffwarp::STEP_STRETCH], kept1[diffwarp::STEP_STRETCH], kept2[diffwarp::STEP_STRETCH];
        float32x4_t path0[diffwarp::STEP_STRETCH], path1[diffwarp::STEP_STRETCH], path2[diffwarp::STEP_STRETCH];
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const bool whole = j == first && row_end == first + n_points;
            float* sums = nullptr;
            if (need_table) {
                if (whole) {
                    sums = p_table + b * pieces * 12;
                } else {
                    part.assign(pieces * 12, 0.0f);
                    sums = part.data();
                }
            }
            const float* mine = table + b * pieces * 12;
            const float* x_base = x + (x_rows == 1 ? 0 : first) * 3;
            for (; j + 4 <= row_end; j += 4) {
                const int64_t i0 = j - first;
                const float32x4x3_t st = vld3q_f32(x_base + i0 * 3);
                const float32x4x3_t lg = vld3q_f32(g + j * 3);
                float32x4_t px0 = st.val[0], px1 = st.val[1], px2 = st.val[2];
                float32x4_t lam0 = lg.val[0], lam1 = lg.val[1], lam2 = lg.val[2];
                for (int gg = 0; gg < stretches; ++gg) {
                    kept0[gg] = px0;
                    kept1[gg] = px1;
                    kept2[gg] = px2;
                    if (gg + 1 < stretches) {
                        for (int s = 0; s < stretch; ++s) {
                            step3_4(mine, vn0, vn0m1, vn1, vn1m1, vn2, vn2m1, in1, in2, px0, px1, px2);
                        }
                    }
                }
                for (int gg = stretches - 1; gg >= 0; --gg) {
                    const int count = gg + 1 < stretches ? stretch : n_steps - gg * stretch;
                    px0 = kept0[gg];
                    px1 = kept1[gg];
                    px2 = kept2[gg];
                    for (int s = 0; s < count; ++s) {
                        path0[s] = px0;
                        path1[s] = px1;
                        path2[s] = px2;
                        if (s + 1 < count) {
                            step3_4(mine, vn0, vn0m1, vn1, vn1m1, vn2, vn2m1, in1, in2, px0, px1, px2);
                        }
                    }
                    for (int s = count - 1; s >= 0; --s) {
                        float32x4_t u0, u1, u2;
                        const int32x4_t p = locate3_4(
                            path0[s], path1[s], path2[s], vn0, vn0m1, vn1, vn1m1, vn2, vn2m1, in1, in2, &u0, &u1, &u2);
                        alignas(16) int32_t idx[4];
                        vst1q_s32(idx, p);
                        const bool same = (idx[0] == idx[1] && idx[0] == idx[2] && idx[0] == idx[3]);
                        if (need_table) {
                            if (same) {
                                float* dst = sums + static_cast<int64_t>(idx[0]) * 12;
                                dst[0] += vaddvq_f32(vmulq_f32(lam0, u0));
                                dst[1] += vaddvq_f32(vmulq_f32(lam0, u1));
                                dst[2] += vaddvq_f32(vmulq_f32(lam0, u2));
                                dst[3] += vaddvq_f32(lam0);
                                dst[4] += vaddvq_f32(vmulq_f32(lam1, u0));
                                dst[5] += vaddvq_f32(vmulq_f32(lam1, u1));
                                dst[6] += vaddvq_f32(vmulq_f32(lam1, u2));
                                dst[7] += vaddvq_f32(lam1);
                                dst[8] += vaddvq_f32(vmulq_f32(lam2, u0));
                                dst[9] += vaddvq_f32(vmulq_f32(lam2, u1));
                                dst[10] += vaddvq_f32(vmulq_f32(lam2, u2));
                                dst[11] += vaddvq_f32(lam2);
                            } else {
                                alignas(16) float uu0[4], uu1[4], uu2[4], ll0[4], ll1[4], ll2[4];
                                vst1q_f32(uu0, u0);
                                vst1q_f32(uu1, u1);
                                vst1q_f32(uu2, u2);
                                vst1q_f32(ll0, lam0);
                                vst1q_f32(ll1, lam1);
                                vst1q_f32(ll2, lam2);
                                for (int l = 0; l < 4; ++l) {
                                    float* dst = sums + static_cast<int64_t>(idx[l]) * 12;
                                    const float a0 = ll0[l], a1 = ll1[l], a2 = ll2[l];
                                    const float b0 = uu0[l], b1 = uu1[l], b2 = uu2[l];
                                    dst[0] += a0 * b0;
                                    dst[1] += a0 * b1;
                                    dst[2] += a0 * b2;
                                    dst[3] += a0;
                                    dst[4] += a1 * b0;
                                    dst[5] += a1 * b1;
                                    dst[6] += a1 * b2;
                                    dst[7] += a1;
                                    dst[8] += a2 * b0;
                                    dst[9] += a2 * b1;
                                    dst[10] += a2 * b2;
                                    dst[11] += a2;
                                }
                            }
                        }
                        const float* r0 = mine + static_cast<int64_t>(idx[0]) * 12;
                        float32x4_t m0, m1, m2;
                        if (same) {
                            m0 = vmulq_f32(vn0, vaddq_f32(vaddq_f32(vmulq_f32(lam0, vdupq_n_f32(r0[0])), vmulq_f32(lam1, vdupq_n_f32(r0[4]))), vmulq_f32(lam2, vdupq_n_f32(r0[8]))));
                            m1 = vmulq_f32(vn1, vaddq_f32(vaddq_f32(vmulq_f32(lam0, vdupq_n_f32(r0[1])), vmulq_f32(lam1, vdupq_n_f32(r0[5]))), vmulq_f32(lam2, vdupq_n_f32(r0[9]))));
                            m2 = vmulq_f32(vn2, vaddq_f32(vaddq_f32(vmulq_f32(lam0, vdupq_n_f32(r0[2])), vmulq_f32(lam1, vdupq_n_f32(r0[6]))), vmulq_f32(lam2, vdupq_n_f32(r0[10]))));
                        } else {
                            const float* r1 = mine + static_cast<int64_t>(idx[1]) * 12;
                            const float* r2 = mine + static_cast<int64_t>(idx[2]) * 12;
                            const float* r3 = mine + static_cast<int64_t>(idx[3]) * 12;
                            float32x4_t a0 = vld1q_f32(r0), a1 = vld1q_f32(r1), a2 = vld1q_f32(r2), a3 = vld1q_f32(r3);
                            transpose4x4(a0, a1, a2, a3);
                            float32x4_t b0 = vld1q_f32(r0 + 4), b1 = vld1q_f32(r1 + 4), b2 = vld1q_f32(r2 + 4), b3 = vld1q_f32(r3 + 4);
                            transpose4x4(b0, b1, b2, b3);
                            float32x4_t c0 = vld1q_f32(r0 + 8), c1 = vld1q_f32(r1 + 8), c2 = vld1q_f32(r2 + 8), c3 = vld1q_f32(r3 + 8);
                            transpose4x4(c0, c1, c2, c3);
                            m0 = vmulq_f32(vn0, vaddq_f32(vaddq_f32(vmulq_f32(lam0, a0), vmulq_f32(lam1, b0)), vmulq_f32(lam2, c0)));
                            m1 = vmulq_f32(vn1, vaddq_f32(vaddq_f32(vmulq_f32(lam0, a1), vmulq_f32(lam1, b1)), vmulq_f32(lam2, c1)));
                            m2 = vmulq_f32(vn2, vaddq_f32(vaddq_f32(vmulq_f32(lam0, a2), vmulq_f32(lam1, b2)), vmulq_f32(lam2, c2)));
                        }
                        lam0 = vaddq_f32(lam0, m0);
                        lam1 = vaddq_f32(lam1, m1);
                        lam2 = vaddq_f32(lam2, m2);
                    }
                }
                if (need_x) {
                    const float32x4x3_t ol = {{lam0, lam1, lam2}};
                    vst3q_f32(p_dx + j * 3, ol);
                }
            }
            const auto add = [sums](const int64_t piece, const float* sum) {
                for (int m = 0; m < 12; ++m) sums[piece * 12 + m] += sum[m];
            };
            for (; j < row_end; ++j) {
                const float* from = x_base + (j - first) * 3;
                float start[3] = {from[0], from[1], from[2]};
                float lam[3] = {g[j * 3], g[j * 3 + 1], g[j * 3 + 2]};
                diffwarp::back<float, 3>(mine, in.n, n_steps, start, lam, need_table, add);
                if (need_x) {
                    p_dx[j * 3] = lam[0];
                    p_dx[j * 3 + 1] = lam[1];
                    p_dx[j * 3 + 2] = lam[2];
                }
            }
            if (need_table && !whole) {
                const std::lock_guard<std::mutex> lock(guard);
                float* all = p_table + b * pieces * 12;
                for (int64_t m = 0; m < pieces * 12; ++m) all[m] += part[m];
            }
        }
    });
    return {d_table, dx};
}

#endif  // DW_STEPS_NEON

template <typename T, int D>
at::Tensor steps_cpu(const StepInputs& in) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor y = at::empty({n_batch, n_points, D}, in.table.options());
    const T* x = in.x.data_ptr<T>();
    const T* table = in.table.data_ptr<T>();
    T* out = y.data_ptr<T>();
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            const int64_t b = j / n_points, i = j - b * n_points;
            const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * D;
            T p[3] = {T(0), T(0), T(0)};
            for (int k = 0; k < D; ++k) p[k] = from[k];
            const T* mine = table + b * pieces * (D * (D + 1));
            for (int s = 0; s < in.steps; ++s) diffwarp::step<T, D>(mine, in.n, p);
            for (int k = 0; k < D; ++k) out[j * D + k] = p[k];
        }
    });
    return y;
}

template <typename T, int D>
std::vector<at::Tensor> steps_back_cpu(const StepInputs& in, const at::Tensor& gy, const bool need_x, const bool need_table) {
    const int numbers = D * (D + 1);
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor d_table = need_table ? at::zeros({n_batch, pieces, D, D + 1}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, D}, in.table.options()) : at::Tensor();
    const T* x = in.x.data_ptr<T>();
    const T* table = in.table.data_ptr<T>();
    const T* g = gy.data_ptr<T>();
    T* p_table = need_table ? d_table.data_ptr<T>() : nullptr;
    T* p_dx = need_x ? dx.data_ptr<T>() : nullptr;
    std::mutex guard;
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        // A thread adds straight to the sums of the maps that are all its own. Of a map that
        // it shares with another thread it keeps its part here, and adds it when it is done.
        std::vector<T> part;
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const bool whole = j == first && row_end == first + n_points;
            T* sums = nullptr;
            if (need_table) {
                if (whole) {
                    sums = p_table + b * pieces * numbers;
                } else {
                    part.assign(pieces * numbers, T(0));
                    sums = part.data();
                }
            }
            const auto add = [sums](const int64_t piece, const T* sum) {
                for (int m = 0; m < D * (D + 1); ++m) sums[piece * (D * (D + 1)) + m] += sum[m];
            };
            const T* mine = table + b * pieces * numbers;
            for (; j < row_end; ++j) {
                const T* from = x + ((x_rows == 1 ? 0 : first) + (j - first)) * D;
                T start[3] = {T(0), T(0), T(0)}, lam[3] = {T(0), T(0), T(0)};
                for (int k = 0; k < D; ++k) {
                    start[k] = from[k];
                    lam[k] = g[j * D + k];
                }
                diffwarp::back<T, D>(mine, in.n, in.steps, start, lam, need_table, add);
                if (need_x) {
                    for (int k = 0; k < D; ++k) p_dx[j * D + k] = lam[k];
                }
            }
            if (need_table && !whole) {
                const std::lock_guard<std::mutex> lock(guard);
                T* all = p_table + b * pieces * numbers;
                for (int64_t m = 0; m < pieces * numbers; ++m) all[m] += part[m];
            }
        }
    });
    return {d_table, dx};
}

StepInputs step_inputs(at::Tensor x, at::Tensor table, const int64_t n0, const int64_t n1, const int64_t n2, const int64_t n_steps) {
    const auto dtype = table.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, "diffwarp kernels: float32 or float64, got ", dtype);
    TORCH_CHECK(
        x.scalar_type() == dtype && x.device() == table.device() && x.is_contiguous() && table.is_contiguous(),
        "diffwarp kernels: the points and the table of the steps must be of one precision, on one device, contiguous");
    TORCH_CHECK(table.dim() == 4 && (table.size(2) == 2 || table.size(2) == 3) && table.size(3) == table.size(2) + 1, "diffwarp kernels: the table must be [n_batch, pieces, D, D + 1], D = 2 or 3");
    const int64_t D = table.size(2);
    TORCH_CHECK(x.dim() == 3 && (x.size(0) == 1 || x.size(0) == table.size(0)) && x.size(2) == D, "diffwarp kernels: the points must be [1 or n_batch, n_points, D]");
    TORCH_CHECK(n0 >= 1 && n1 >= 1 && (D == 2 || n2 >= 1) && n0 < (1 << 20) && n1 < (1 << 20) && n2 < (1 << 20), "diffwarp kernels: the boxes along each axis must be at least 1");
    TORCH_CHECK(table.size(1) == (D == 2 ? 4 * n0 * n1 : 5 * n0 * n1 * n2), "diffwarp kernels: the table does not have the pieces of the mesh");
    TORCH_CHECK(n_steps >= 1 && n_steps <= diffwarp::STEP_LIMIT, "diffwarp kernels: from 1 to ", diffwarp::STEP_LIMIT, " steps, got ", n_steps);
    return StepInputs{x, table, {(int)n0, (int)n1, (int)(D == 2 ? 1 : n2)}, (int)n_steps};
}

at::Tensor steps(at::Tensor x, at::Tensor table, const int64_t n0, const int64_t n1, const int64_t n2, const int64_t n_steps) {
    const StepInputs in = step_inputs(x, table, n0, n1, n2, n_steps);
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::steps_cuda(in);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = table.size(2) == 2;
    if (table.scalar_type() == at::kFloat) {
#if DW_STEPS_NEON
        if (in.table.size(1) < (1LL << 30)) {
            return flat ? steps_cpu_f32_2d_neon(in) : steps_cpu_f32_3d_neon(in);
        }
#endif
        return flat ? steps_cpu<float, 2>(in) : steps_cpu<float, 3>(in);
    }
    return flat ? steps_cpu<double, 2>(in) : steps_cpu<double, 3>(in);
}

std::vector<at::Tensor> steps_back(
    at::Tensor x, at::Tensor table, const int64_t n0, const int64_t n1, const int64_t n2, const int64_t n_steps, at::Tensor gy, const bool need_x,
    const bool need_table) {
    const StepInputs in = step_inputs(x, table, n0, n1, n2, n_steps);
    TORCH_CHECK(
        gy.scalar_type() == table.scalar_type() && gy.device() == table.device() && gy.is_contiguous() && gy.dim() == 3 &&
            gy.size(0) == table.size(0) && gy.size(1) == x.size(1) && gy.size(2) == table.size(2),
        "diffwarp kernels: the gradient of the output must be [n_batch, n_points, D], contiguous");
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::steps_back_cuda(in, gy, need_x, need_table);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = table.size(2) == 2;
    if (table.scalar_type() == at::kFloat) {
#if DW_STEPS_NEON
        if (in.table.size(1) < (1LL << 30)) {
            return flat ? steps_back_cpu_f32_2d_neon(in, gy, need_x, need_table) : steps_back_cpu_f32_3d_neon(in, gy, need_x, need_table);
        }
#endif
        return flat ? steps_back_cpu<float, 2>(in, gy, need_x, need_table) : steps_back_cpu<float, 3>(in, gy, need_x, need_table);
    }
    return flat ? steps_back_cpu<double, 2>(in, gy, need_x, need_table) : steps_back_cpu<double, 3>(in, gy, need_x, need_table);
}

template <typename T, int D>
std::vector<at::Tensor> steps_ld_cpu(const StepLdInputs& in) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    const int64_t h_rows = in.h.size(0);
    const int max_ray = 4 * (in.n[0] + in.n[1] + (D == 3 ? in.n[2] : 0)) + 8;
    at::Tensor y = at::empty({n_batch, n_points, D}, in.table.options());
    at::Tensor ld = at::empty({n_batch, n_points}, in.table.options());
    const T* x = in.x.data_ptr<T>();
    const T* table = in.table.data_ptr<T>();
    const T* div = in.div.data_ptr<T>();
    const T* h = in.h.data_ptr<T>();
    const T* slopes = in.slopes.data_ptr<T>();
    const T* consts = in.consts.data_ptr<T>();
    const int64_t* neighbours = in.neighbours.data_ptr<int64_t>();
    const int64_t* back_f = in.back.data_ptr<int64_t>();
    T* out_y = y.data_ptr<T>();
    T* out_ld = ld.data_ptr<T>();
    in_threads(n_batch * n_points, fewest_points_ld(in), [&](const int64_t begin, const int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            const int64_t b = j / n_points, i = j - b * n_points;
            const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * D;
            T p[3] = {T(0), T(0), T(0)};
            for (int k = 0; k < D; ++k) p[k] = from[k];
            T ldv = T(0);
            diffwarp::forward_ld<T, D>(
                table + b * pieces * (D * (D + 1)), div + b * pieces, h[h_rows == 1 ? 0 : b],
                slopes, consts, neighbours, back_f, in.n, in.steps, in.crossing_term, max_ray, p, &ldv);
            for (int k = 0; k < D; ++k) out_y[j * D + k] = p[k];
            out_ld[j] = ldv;
        }
    });
    return {y, ld};
}

template <typename T, int D>
std::vector<at::Tensor> steps_ld_back_cpu(
    const StepLdInputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_div, const bool need_h) {
    const int numbers = D * (D + 1);
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    const int64_t h_rows = in.h.size(0);
    const int max_ray = 4 * (in.n[0] + in.n[1] + (D == 3 ? in.n[2] : 0)) + 8;
    at::Tensor d_table = need_table ? at::zeros({n_batch, pieces, D, D + 1}, in.table.options()) : at::Tensor();
    at::Tensor d_div = need_div ? at::zeros({n_batch, pieces}, in.table.options()) : at::Tensor();
    at::Tensor d_h = need_h ? at::zeros({n_batch}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, D}, in.table.options()) : at::Tensor();
    const T* x = in.x.data_ptr<T>();
    const T* table = in.table.data_ptr<T>();
    const T* div = in.div.data_ptr<T>();
    const T* h = in.h.data_ptr<T>();
    const T* slopes = in.slopes.data_ptr<T>();
    const T* consts = in.consts.data_ptr<T>();
    const int64_t* neighbours = in.neighbours.data_ptr<int64_t>();
    const int64_t* back_f = in.back.data_ptr<int64_t>();
    const T* p_gy = has_gy ? gy.data_ptr<T>() : nullptr;
    const T* p_gl = has_gl ? gl.data_ptr<T>() : nullptr;
    T* p_table = need_table ? d_table.data_ptr<T>() : nullptr;
    T* p_div = need_div ? d_div.data_ptr<T>() : nullptr;
    T* p_h = need_h ? d_h.data_ptr<T>() : nullptr;
    T* p_dx = need_x ? dx.data_ptr<T>() : nullptr;
    std::mutex guard;
    in_threads(n_batch * n_points, fewest_points_ld(in), [&](const int64_t begin, const int64_t end) {
        std::vector<T> part_t, part_d;
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const bool whole = j == first && row_end == first + n_points;
            T* sums_t = nullptr;
            T* sums_d = nullptr;
            if (need_table) {
                if (whole) {
                    sums_t = p_table + b * pieces * numbers;
                } else {
                    part_t.assign(pieces * numbers, T(0));
                    sums_t = part_t.data();
                }
            }
            if (need_div) {
                if (whole) {
                    sums_d = p_div + b * pieces;
                } else {
                    part_d.assign(pieces, T(0));
                    sums_d = part_d.data();
                }
            }
            const auto add_table = [sums_t](const int64_t piece, const T* sum) {
                for (int m = 0; m < D * (D + 1); ++m) sums_t[piece * (D * (D + 1)) + m] += sum[m];
            };
            const auto add_div = [sums_d](const int64_t piece, const T val) { sums_d[piece] += val; };
            const T* mine_t = table + b * pieces * numbers;
            const T* mine_d = div + b * pieces;
            const T h_b = h[h_rows == 1 ? 0 : b];
            T dh_local = T(0);
            for (; j < row_end; ++j) {
                const T* from = x + ((x_rows == 1 ? 0 : first) + (j - first)) * D;
                T start[3] = {T(0), T(0), T(0)}, lam[3] = {T(0), T(0), T(0)};
                for (int k = 0; k < D; ++k) {
                    start[k] = from[k];
                    lam[k] = has_gy ? p_gy[j * D + k] : T(0);
                }
                const T glv = has_gl ? p_gl[j] : T(0);
                T dh_pt = T(0);
                diffwarp::back_ld<T, D>(
                    mine_t, mine_d, h_b, slopes, consts, neighbours, back_f, in.n, in.steps,
                    in.crossing_term, max_ray, start, lam, glv, has_gl, need_table, need_div,
                    add_table, add_div, &dh_pt);
                dh_local += dh_pt;
                if (need_x) {
                    for (int k = 0; k < D; ++k) p_dx[j * D + k] = lam[k];
                }
            }
            if ((need_table || need_div || need_h) && !whole) {
                const std::lock_guard<std::mutex> lock(guard);
                if (need_table) {
                    T* all = p_table + b * pieces * numbers;
                    for (int64_t m = 0; m < pieces * numbers; ++m) all[m] += part_t[m];
                }
                if (need_div) {
                    T* all = p_div + b * pieces;
                    for (int64_t m = 0; m < pieces; ++m) all[m] += part_d[m];
                }
                if (need_h) p_h[b] += dh_local;
            } else if (need_h && whole) {
                p_h[b] = dh_local;
            }
        }
    });
    return {d_table, d_div, d_h, dx};
}

StepLdInputs step_ld_inputs(
    at::Tensor x, at::Tensor table, at::Tensor div, at::Tensor h, at::Tensor slopes, at::Tensor consts,
    at::Tensor neighbours, at::Tensor back, const int64_t n0, const int64_t n1, const int64_t n2,
    const int64_t n_steps, const bool crossing_term) {
    const StepInputs base = step_inputs(x, table, n0, n1, n2, n_steps);
    const auto dtype = table.scalar_type();
    const auto dev = table.device();
    const int64_t n_batch = table.size(0), pieces = table.size(1), D = table.size(2);
    TORCH_CHECK(
        div.scalar_type() == dtype && div.device() == dev && div.is_contiguous() && div.dim() == 2 &&
            div.size(0) == n_batch && div.size(1) == pieces,
        "diffwarp kernels: div must be [n_batch, pieces], contiguous");
    TORCH_CHECK(
        h.scalar_type() == dtype && h.device() == dev && h.is_contiguous() && h.dim() == 1 &&
            (h.size(0) == 1 || h.size(0) == n_batch),
        "diffwarp kernels: h must be [1 or n_batch], contiguous");
    TORCH_CHECK(
        slopes.scalar_type() == dtype && slopes.device() == dev && slopes.is_contiguous() && slopes.dim() == 3 &&
            slopes.size(0) == pieces && slopes.size(1) == D + 1 && slopes.size(2) == D,
        "diffwarp kernels: slopes must be [pieces, D + 1, D], contiguous");
    TORCH_CHECK(
        consts.scalar_type() == dtype && consts.device() == dev && consts.is_contiguous() && consts.dim() == 2 &&
            consts.size(0) == pieces && consts.size(1) == D + 1,
        "diffwarp kernels: consts must be [pieces, D + 1], contiguous");
    TORCH_CHECK(
        neighbours.scalar_type() == at::kLong && neighbours.device() == dev && neighbours.is_contiguous() &&
            neighbours.dim() == 2 && neighbours.size(0) == pieces && neighbours.size(1) == D + 1,
        "diffwarp kernels: neighbours must be int64 [pieces, D + 1], contiguous");
    TORCH_CHECK(
        back.scalar_type() == at::kLong && back.device() == dev && back.is_contiguous() &&
            back.dim() == 2 && back.size(0) == pieces && back.size(1) == D + 1,
        "diffwarp kernels: back must be int64 [pieces, D + 1], contiguous");
    return StepLdInputs{base.x, base.table, div, h, slopes, consts, neighbours, back, {base.n[0], base.n[1], base.n[2]}, base.steps, crossing_term};
}

std::vector<at::Tensor> steps_ld(
    at::Tensor x, at::Tensor table, at::Tensor div, at::Tensor h, at::Tensor slopes, at::Tensor consts,
    at::Tensor neighbours, at::Tensor back, const int64_t n0, const int64_t n1, const int64_t n2,
    const int64_t n_steps, const bool crossing_term) {
    const StepLdInputs in = step_ld_inputs(x, table, div, h, slopes, consts, neighbours, back, n0, n1, n2, n_steps, crossing_term);
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::steps_ld_cuda(in);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = table.size(2) == 2;
    if (table.scalar_type() == at::kFloat) return flat ? steps_ld_cpu<float, 2>(in) : steps_ld_cpu<float, 3>(in);
    return flat ? steps_ld_cpu<double, 2>(in) : steps_ld_cpu<double, 3>(in);
}

std::vector<at::Tensor> steps_ld_back(
    at::Tensor x, at::Tensor table, at::Tensor div, at::Tensor h, at::Tensor slopes, at::Tensor consts,
    at::Tensor neighbours, at::Tensor back, const int64_t n0, const int64_t n1, const int64_t n2,
    const int64_t n_steps, const bool crossing_term, at::Tensor gy, const bool has_gy, at::Tensor gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_div, const bool need_h) {
    const StepLdInputs in = step_ld_inputs(x, table, div, h, slopes, consts, neighbours, back, n0, n1, n2, n_steps, crossing_term);
    if (has_gy) {
        TORCH_CHECK(
            gy.scalar_type() == table.scalar_type() && gy.device() == table.device() && gy.is_contiguous() && gy.dim() == 3 &&
                gy.size(0) == table.size(0) && gy.size(1) == x.size(1) && gy.size(2) == table.size(2),
            "diffwarp kernels: gy must be [n_batch, n_points, D], contiguous");
    }
    if (has_gl) {
        TORCH_CHECK(
            gl.scalar_type() == table.scalar_type() && gl.device() == table.device() && gl.is_contiguous() && gl.dim() == 2 &&
                gl.size(0) == table.size(0) && gl.size(1) == x.size(1),
            "diffwarp kernels: gl must be [n_batch, n_points], contiguous");
    }
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::steps_ld_back_cuda(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = table.size(2) == 2;
    if (table.scalar_type() == at::kFloat) {
        return flat ? steps_ld_back_cpu<float, 2>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h)
                    : steps_ld_back_cpu<float, 3>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h);
    }
    return flat ? steps_ld_back_cpu<double, 2>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h)
                : steps_ld_back_cpu<double, 3>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h);
}

// ---- the block exponential of the steps of every piece (`_BlockExpMinusOne` in simplex.py)

void check_block_exp(const at::Tensor& hA, const at::Tensor& hv, const at::Tensor& halvings) {
    TORCH_CHECK(hA.dim() == 3 && (hA.size(1) == 2 || hA.size(1) == 3) && hA.size(2) == hA.size(1) && hA.is_contiguous(),
                "diffwarp kernels: hA must be [m, D, D], D = 2 or 3, contiguous");
    TORCH_CHECK(hv.dim() == 3 && hv.size(0) == hA.size(0) && hv.size(1) == hA.size(1) && hv.size(2) == 1 && hv.is_contiguous(),
                "diffwarp kernels: hv must be [m, D, 1], contiguous");
    TORCH_CHECK(halvings.dim() == 1 && halvings.size(0) == hA.size(0) && halvings.is_contiguous(),
                "diffwarp kernels: halvings must be [m], contiguous");
    TORCH_CHECK(hv.scalar_type() == hA.scalar_type() && halvings.scalar_type() == hA.scalar_type() &&
                    (hA.scalar_type() == at::kFloat || hA.scalar_type() == at::kDouble),
                "diffwarp kernels: hA, hv and halvings must be all float32 or all float64");
    TORCH_CHECK(hv.device() == hA.device() && halvings.device() == hA.device(), "diffwarp kernels: one device");
}

template <typename T, int D>
void block_exp_cpu(const at::Tensor& hA, const at::Tensor& hv, const at::Tensor& halvings, at::Tensor& eA, at::Tensor& ev) {
    const T *a = hA.data_ptr<T>(), *v = hv.data_ptr<T>(), *s = halvings.data_ptr<T>();
    T *oa = eA.data_ptr<T>(), *ov = ev.data_ptr<T>();
    const int terms = sizeof(T) == 4 ? 8 : 14;
    at::parallel_for(0, hA.size(0), 1024, [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i)
            diffwarp::block_exp_one<T, D>(a + i * D * D, v + i * D, (int)s[i], terms, oa + i * D * D, ov + i * D);
    });
}

template <typename T, int D>
void block_exp_back_cpu(const at::Tensor& hA, const at::Tensor& hv, const at::Tensor& halvings, const at::Tensor& gA,
                        const at::Tensor& gv, at::Tensor& oA, at::Tensor& ov) {
    const T *a = hA.data_ptr<T>(), *v = hv.data_ptr<T>(), *s = halvings.data_ptr<T>(), *ga = gA.data_ptr<T>(), *gvv = gv.data_ptr<T>();
    T *pa = oA.data_ptr<T>(), *pv = ov.data_ptr<T>();
    const int terms = sizeof(T) == 4 ? 8 : 14;
    at::parallel_for(0, hA.size(0), 1024, [&](int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i)
            diffwarp::block_exp_back_one<T, D>(a + i * D * D, v + i * D, (int)s[i], terms, ga + i * D * D, gvv + i * D,
                                               pa + i * D * D, pv + i * D);
    });
}

std::vector<at::Tensor> block_exp(at::Tensor hA, at::Tensor hv, at::Tensor halvings) {
    check_block_exp(hA, hv, halvings);
    at::Tensor eA = at::empty_like(hA), ev = at::empty_like(hv);
    if (hA.size(0) == 0) return {eA, ev};
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (hA.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        diffwarp::block_exp_cuda(hA, hv, halvings, eA, ev);
        return {eA, ev};
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = hA.size(1) == 2;
    if (hA.scalar_type() == at::kFloat) flat ? block_exp_cpu<float, 2>(hA, hv, halvings, eA, ev) : block_exp_cpu<float, 3>(hA, hv, halvings, eA, ev);
    else flat ? block_exp_cpu<double, 2>(hA, hv, halvings, eA, ev) : block_exp_cpu<double, 3>(hA, hv, halvings, eA, ev);
    return {eA, ev};
}

std::vector<at::Tensor> block_exp_back(at::Tensor hA, at::Tensor hv, at::Tensor halvings, at::Tensor gA, at::Tensor gv) {
    check_block_exp(hA, hv, halvings);
    TORCH_CHECK(gA.sizes() == hA.sizes() && gv.sizes() == hv.sizes() && gA.is_contiguous() && gv.is_contiguous() &&
                    gA.scalar_type() == hA.scalar_type() && gv.scalar_type() == hA.scalar_type() &&
                    gA.device() == hA.device() && gv.device() == hA.device(),
                "diffwarp kernels: the gradients must have the shapes of hA and hv, contiguous");
    at::Tensor oA = at::empty_like(hA), ov = at::empty_like(hv);
    if (hA.size(0) == 0) return {oA, ov};
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (hA.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        diffwarp::block_exp_back_cuda(hA, hv, halvings, gA, gv, oA, ov);
        return {oA, ov};
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = hA.size(1) == 2;
    if (hA.scalar_type() == at::kFloat) flat ? block_exp_back_cpu<float, 2>(hA, hv, halvings, gA, gv, oA, ov) : block_exp_back_cpu<float, 3>(hA, hv, halvings, gA, gv, oA, ov);
    else flat ? block_exp_back_cpu<double, 2>(hA, hv, halvings, gA, gv, oA, ov) : block_exp_back_cpu<double, 3>(hA, hv, halvings, gA, gv, oA, ov);
    return {oA, ov};
}

// ---- the whole table of the steps from the velocities (table.h); used on CUDA, here for tests

diffwarp::TableInputs table_inputs(at::Tensor vel, at::Tensor h, at::Tensor cells, at::Tensor slopes, at::Tensor at_corner, at::Tensor sides) {
    const auto dtype = vel.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, "diffwarp kernels: float32 or float64, got ", dtype);
    TORCH_CHECK(vel.dim() == 3 && (vel.size(2) == 2 || vel.size(2) == 3), "diffwarp kernels: the velocities must be [n_batch, n_vertices, D]");
    const int64_t D = vel.size(2), P = cells.size(0);
    TORCH_CHECK(h.dim() == 1 && (h.size(0) == 1 || h.size(0) == vel.size(0)), "diffwarp kernels: h must be [1 or n_batch]");
    TORCH_CHECK(cells.dim() == 2 && cells.size(1) == D + 1 && cells.scalar_type() == at::kLong, "diffwarp kernels: cells must be [pieces, D + 1], int64");
    TORCH_CHECK(slopes.dim() == 3 && slopes.size(0) == P && slopes.size(1) == D + 1 && slopes.size(2) == D, "diffwarp kernels: slopes must be [pieces, D + 1, D]");
    TORCH_CHECK(at_corner.dim() == 2 && at_corner.size(0) == P && at_corner.size(1) == D + 1, "diffwarp kernels: at_corner must be [pieces, D + 1]");
    TORCH_CHECK(sides.dim() == 1 && sides.size(0) == D, "diffwarp kernels: sides must be [D]");
    for (const at::Tensor* t : {&vel, &h, &cells, &slopes, &at_corner, &sides}) {
        TORCH_CHECK(t->is_contiguous() && t->device() == vel.device(), "diffwarp kernels: the inputs of the table must be contiguous, on one device");
    }
    for (const at::Tensor* t : {&h, &slopes, &at_corner, &sides}) {
        TORCH_CHECK(t->scalar_type() == dtype, "diffwarp kernels: the inputs of the table must be of one precision");
    }
    return diffwarp::TableInputs{vel, h, cells, slopes, at_corner, sides};
}

template <typename T, int D>
void table_steps_cpu(const diffwarp::TableInputs& in, at::Tensor& table) {
    const int64_t B = in.vel.size(0), P = in.cells.size(0), V = in.vel.size(1), hr = in.h.size(0);
    const T *vel = in.vel.data_ptr<T>(), *h = in.h.data_ptr<T>(), *sl = in.slopes.data_ptr<T>(), *ac = in.at_corner.data_ptr<T>(), *sd = in.sides.data_ptr<T>();
    const int64_t* cells = in.cells.data_ptr<int64_t>();
    T* out = table.data_ptr<T>();
    at::parallel_for(0, B * P, 1024, [&](int64_t lo, int64_t hi) {
        for (int64_t j = lo; j < hi; ++j) {
            const int64_t b = j / P, c = j - b * P;
            diffwarp::table_one<T, D>(vel + b * V * D, cells, sl, ac, sd, c, h[hr == 1 ? 0 : b], out + j * D * (D + 1));
        }
    });
}

template <typename T, int D>
void table_steps_back_cpu(const diffwarp::TableInputs& in, const at::Tensor& g, const at::Tensor& order, const at::Tensor& offsets,
                          at::Tensor& g_vel, at::Tensor& gh) {
    const int64_t B = in.vel.size(0), P = in.cells.size(0), V = in.vel.size(1), hr = in.h.size(0);
    const T *vel = in.vel.data_ptr<T>(), *h = in.h.data_ptr<T>(), *sl = in.slopes.data_ptr<T>(), *ac = in.at_corner.data_ptr<T>(), *sd = in.sides.data_ptr<T>();
    const int64_t* cells = in.cells.data_ptr<int64_t>();
    const T* gt = g.data_ptr<T>();
    at::Tensor g_at = at::empty({B, P, D + 1, D}, in.vel.options());
    T* ga = g_at.data_ptr<T>();
    T* ghp = gh.defined() ? gh.data_ptr<T>() : nullptr;
    at::parallel_for(0, B * P, 1024, [&](int64_t lo, int64_t hi) {
        for (int64_t j = lo; j < hi; ++j) {
            const int64_t b = j / P, c = j - b * P;
            diffwarp::table_back_one<T, D>(vel + b * V * D, cells, sl, ac, sd, c, h[hr == 1 ? 0 : b], gt + j * D * (D + 1),
                                           ga + j * (D + 1) * D, ghp == nullptr ? (T*)nullptr : ghp + j);
        }
    });
    const int64_t *ord = order.data_ptr<int64_t>(), *off = offsets.data_ptr<int64_t>();
    T* gv = g_vel.data_ptr<T>();
    at::parallel_for(0, B * V, 1024, [&](int64_t lo, int64_t hi) {
        for (int64_t j = lo; j < hi; ++j) {
            const int64_t b = j / V, v = j - b * V;
            T acc[D];
            for (int i = 0; i < D; ++i) acc[i] = T(0);
            for (int64_t e = off[v]; e < off[v + 1]; ++e) {
                const T* src = ga + (b * P * (D + 1) + ord[e]) * D;
                for (int i = 0; i < D; ++i) acc[i] = acc[i] + src[i];
            }
            for (int i = 0; i < D; ++i) gv[j * D + i] = acc[i];
        }
    });
}

at::Tensor table_steps(at::Tensor vel, at::Tensor h, at::Tensor cells, at::Tensor slopes, at::Tensor at_corner, at::Tensor sides) {
    const diffwarp::TableInputs in = table_inputs(vel, h, cells, slopes, at_corner, sides);
    const int64_t D = vel.size(2);
    at::Tensor table = at::empty({vel.size(0), cells.size(0), D, D + 1}, vel.options());
    if (table.numel() == 0) return table;
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (vel.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        diffwarp::table_steps_cuda(in, table);
        return table;
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    if (vel.scalar_type() == at::kFloat) D == 2 ? table_steps_cpu<float, 2>(in, table) : table_steps_cpu<float, 3>(in, table);
    else D == 2 ? table_steps_cpu<double, 2>(in, table) : table_steps_cpu<double, 3>(in, table);
    return table;
}

std::vector<at::Tensor> table_steps_back(at::Tensor vel, at::Tensor h, at::Tensor cells, at::Tensor slopes, at::Tensor at_corner, at::Tensor sides,
                                         at::Tensor g_table, at::Tensor order, at::Tensor offsets, const bool need_h) {
    const diffwarp::TableInputs in = table_inputs(vel, h, cells, slopes, at_corner, sides);
    const int64_t D = vel.size(2), B = vel.size(0), P = cells.size(0), V = vel.size(1);
    TORCH_CHECK(g_table.dim() == 4 && g_table.size(0) == B && g_table.size(1) == P && g_table.size(2) == D && g_table.size(3) == D + 1 &&
                    g_table.is_contiguous() && g_table.scalar_type() == vel.scalar_type() && g_table.device() == vel.device(),
                "diffwarp kernels: the gradient in the table must be [n_batch, pieces, D, D + 1], contiguous");
    TORCH_CHECK(order.dim() == 1 && order.size(0) == P * (D + 1) && order.scalar_type() == at::kLong && order.is_contiguous() &&
                    offsets.dim() == 1 && offsets.size(0) == V + 1 && offsets.scalar_type() == at::kLong && offsets.is_contiguous() &&
                    order.device() == vel.device() && offsets.device() == vel.device(),
                "diffwarp kernels: order must be [pieces (D + 1)] and offsets [n_vertices + 1], int64");
    if (B * P == 0) return {at::zeros_like(vel), need_h ? at::zeros({B, P}, vel.options()) : at::Tensor()};
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (vel.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::table_steps_back_cuda(in, g_table, order, offsets, need_h);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    at::Tensor g_vel = at::empty_like(vel);
    at::Tensor gh = need_h ? at::empty({B, P}, vel.options()) : at::Tensor();
    if (vel.scalar_type() == at::kFloat) D == 2 ? table_steps_back_cpu<float, 2>(in, g_table, order, offsets, g_vel, gh) : table_steps_back_cpu<float, 3>(in, g_table, order, offsets, g_vel, gh);
    else D == 2 ? table_steps_back_cpu<double, 2>(in, g_table, order, offsets, g_vel, gh) : table_steps_back_cpu<double, 3>(in, g_table, order, offsets, g_vel, gh);
    return {g_vel, gh};
}

}  // namespace

namespace diffwarp {

void bind_steps(pybind11::module& m) {
    m.def("block_exp", &block_exp, "exp([[hA, hv], [0, 0]]) - I of every piece: eA, ev");
    m.def("block_exp_back", &block_exp_back, "The exact reverse of block_exp: d_hA, d_hv");
    m.def("table_steps", &table_steps, "The table of the steps of every piece from the velocities at the vertices");
    m.def("table_steps_back", &table_steps_back, "The exact reverse of table_steps: d_velocities, d_h per piece");
    m.def("steps", &steps, "Where the fixed steps take every point");
    m.def("steps_back", &steps_back, "The gradients of the fixed steps: d_table, dx");
    m.def("steps_ld", &steps_ld, "Fixed steps and log-determinant (with optional crossing term)");
    m.def("steps_ld_back", &steps_ld_back, "Exact gradients of steps_ld: d_table, d_div, d_h, dx");
}

}  // namespace diffwarp
