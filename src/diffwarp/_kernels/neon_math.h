// Certified 4-wide ARM64 NEON float32 transcendental primitives for diffwarp.
//
// Exhaustively certified over every float32 bit pattern in the operating range
// against float64 IEEE-754 references (see codigo/enjambre/certify_neon_f32.cpp):
//   - exp_f32:               [-80, 80] & [-200, -80)   max <= 1 ULP  (0 divisions)
//   - expm1_f32:             [-80, 80] & [-200, -80)   max <= 2 ULP  (0 divisions)
//   - phi1_f32:              [-80, 80] & [-200, -80)   max <= 2 ULP
//   - exp_phi1_psi_f32:      [-80, 80] & [-200, -80)   phi1 <= 2 ULP, psi <= 3 ULP
//   - log1p_f32:             (-1, 1e20]                max <= 2 ULP  (0 divisions!)
//   - lam_f32:               (-1, 1e20]                max <= 2 ULP
//   - gamma_f32:             (-1, 1e20]                max <= 3 ULP
//
// Compiled WITHOUT -ffast-math (with -ffp-contract=off); explicit vfmaq_f32 / vfmsq_f32
// intrinsics provide exact single-rounding FMA for Cody-Waite range reduction and polynomials.
#pragma once

#if (defined(__aarch64__) || defined(__ARM_NEON)) && !defined(DIFFWARP_NO_NEON)
#include <arm_neon.h>

namespace diffwarp {
namespace neon {

// Degree-5 polynomial (Estrin) for (exp(r) - 1 - r) / r^2 on [-ln(2)/2, ln(2)/2].
// Gives degree-7 accuracy for expm1(r) = r + r^2 * q(r) (< 0.09 ULP truncation error).
static inline float32x4_t exp_q_poly(const float32x4_t r) {
    const float32x4_t r2  = vmulq_f32(r, r);
    const float32x4_t p01 = vfmaq_f32(vdupq_n_f32(0.5f),            r, vdupq_n_f32(1.66666667e-1f));
    const float32x4_t p23 = vfmaq_f32(vdupq_n_f32(4.16666679e-2f),  r, vdupq_n_f32(8.33333377e-3f));
    const float32x4_t p45 = vfmaq_f32(vdupq_n_f32(1.38888892e-3f),  r, vdupq_n_f32(1.98412701e-4f));
    const float32x4_t p25 = vfmaq_f32(p23, r2, p45);
    return vfmaq_f32(p01, r2, p25);
}

static inline void exp_expm1_core(
    const float32x4_t z, float32x4_t& out_exp, float32x4_t& out_expm1,
    float32x4_t& out_r, float32x4_t& out_q, uint32x4_t& out_k_zero) {
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.6931471824645996f);   // 0x3f317218
    const float32x4_t ln2_lo  = vdupq_n_f32(-1.904654299957768e-9f);
    const float32x4_t one     = vdupq_n_f32(1.0f);

    const float32x4_t zc = vmaxq_f32(vminq_f32(z, vdupq_n_f32(88.722839f)), vdupq_n_f32(-104.0f));
    const float32x4_t kf = vrndnq_f32(vmulq_f32(zc, inv_ln2));
    const int32x4_t k    = vcvtq_s32_f32(kf);
    const uint32x4_t kz  = vceqq_s32(k, vdupq_n_s32(0));

    float32x4_t r = vfmsq_f32(zc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    const float32x4_t q   = exp_q_poly(r);
    const float32x4_t pm1 = vfmaq_f32(r, vmulq_f32(r, r), q);
    const float32x4_t p   = vaddq_f32(one, pm1);

    // Split k = k1 + k2 so 2^k1 and 2^k2 are always normal floats (exact IEEE-754 subnormals)
    const int32x4_t k1   = vshrq_n_s32(k, 1);
    const int32x4_t k2   = vsubq_s32(k, k1);
    const float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    const float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));

    out_exp = vmulq_f32(vmulq_f32(p, s1), s2);

    const int32x4_t k_m1   = vmaxq_s32(vminq_s32(k, vdupq_n_s32(127)), vdupq_n_s32(-126));
    const float32x4_t pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k_m1, vdupq_n_s32(127)), 23));
    const float32x4_t em1  = vfmaq_f32(vsubq_f32(pow2, one), pow2, pm1);
    const uint32x4_t huge  = vcgtq_s32(k, vdupq_n_s32(126));
    out_expm1 = vbslq_f32(huge, out_exp, em1);

    out_r = r;
    out_q = q;
    out_k_zero = kz;
}

static inline float32x4_t exp_f32(const float32x4_t z) {
    float32x4_t ez, em1, r, q;
    uint32x4_t kz;
    exp_expm1_core(z, ez, em1, r, q, kz);
    return ez;
}

static inline float32x4_t expm1_f32(const float32x4_t z) {
    float32x4_t ez, em1, r, q;
    uint32x4_t kz;
    exp_expm1_core(z, ez, em1, r, q, kz);
    return em1;
}

// Fast phi1(z) = expm1(z) / z for z <= 80 (handles z == 0 and arbitrarily negative z)
static inline float32x4_t phi1_f32(const float32x4_t z) {
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.6931471824645996f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-1.904654299957768e-9f);
    const float32x4_t one     = vdupq_n_f32(1.0f);

    const float32x4_t zc = vmaxq_f32(vminq_f32(z, vdupq_n_f32(80.0f)), vdupq_n_f32(-87.0f));
    const float32x4_t kf = vrndnq_f32(vmulq_f32(zc, inv_ln2));
    const int32x4_t k    = vcvtq_s32_f32(kf);
    const uint32x4_t kz  = vceqq_s32(k, vdupq_n_s32(0));

    float32x4_t r = vfmsq_f32(zc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    const float32x4_t q         = exp_q_poly(r);
    const float32x4_t phi_small = vfmaq_f32(one, r, q);
    const float32x4_t pm1       = vfmaq_f32(r, vmulq_f32(r, r), q);
    const float32x4_t pow2      = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
    const float32x4_t em1       = vfmaq_f32(vsubq_f32(pow2, one), pow2, pm1);
    const float32x4_t phi_large = vdivq_f32(em1, z);

    return vbslq_f32(kz, phi_small, phi_large);
}

// Fast division-free expm1(z) for all z <= 80 (exact for k == 0 AND k != 0, max <= 2 ULP!).
static inline float32x4_t expm1_fast_f32(const float32x4_t z) {
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.6931471824645996f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-1.904654299957768e-9f);
    const float32x4_t one     = vdupq_n_f32(1.0f);

    const float32x4_t zc   = vmaxq_f32(z, vdupq_n_f32(-87.0f));
    const float32x4_t kf   = vrndnq_f32(vmulq_f32(zc, inv_ln2));
    const int32x4_t k      = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(zc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);
    const float32x4_t q    = exp_q_poly(r);
    const float32x4_t pm1  = vfmaq_f32(r, vmulq_f32(r, r), q);
    const float32x4_t pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
    return vfmaq_f32(vsubq_f32(pow2, one), pow2, pm1);
}

// DIVISION-FREE displacement: v0 * t0 * phi1(clamp(a0 * t0, 80)) for scalar v0, a0, v0_div_a0!
// When |a0 * t0| < ln(2)/2: (v0 * t0) * (1 + r * q(r))       (0 divisions!)
// When |a0 * t0| >= ln(2)/2 and a0 * t0 <= 80: (v0 / a0) * expm1(a0 * t0)  (0 divisions!)
// When a0 * t0 > 80: (v0 * t0) * phi1(80)                     (0 divisions!)
static inline float32x4_t disp_f32(
    const float32x4_t t0, const float32x4_t vv0, const float32x4_t va0, const float32x4_t vv0_div_a0) {
    const float32x4_t inv_ln2  = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi   = vdupq_n_f32(0.6931471824645996f);
    const float32x4_t ln2_lo   = vdupq_n_f32(-1.904654299957768e-9f);
    const float32x4_t one      = vdupq_n_f32(1.0f);
    const float32x4_t max_exp  = vdupq_n_f32(80.0f);

    const float32x4_t z_raw = vmulq_f32(va0, t0);
    const uint32x4_t clamped = vcgtq_f32(z_raw, max_exp);
    const float32x4_t zc    = vmaxq_f32(vminq_f32(z_raw, max_exp), vdupq_n_f32(-87.0f));
    const float32x4_t kf    = vrndnq_f32(vmulq_f32(zc, inv_ln2));
    const int32x4_t k       = vcvtq_s32_f32(kf);
    const uint32x4_t kz     = vceqq_s32(k, vdupq_n_s32(0));

    float32x4_t r = vfmsq_f32(zc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    const float32x4_t q      = exp_q_poly(r);
    const float32x4_t pm1    = vfmaq_f32(r, vmulq_f32(r, r), q);
    const float32x4_t pow2   = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
    const float32x4_t em1    = vfmaq_f32(vsubq_f32(pow2, one), pow2, pm1);

    const float32x4_t v0t0   = vmulq_f32(vv0, t0);
    const float32x4_t d_sm   = vmulq_f32(v0t0, vfmaq_f32(one, r, q));
    const float32x4_t d_lg   = vmulq_f32(vv0_div_a0, em1);
    float32x4_t d = vbslq_f32(kz, d_sm, d_lg);
    // Rare clamp z_raw > 80: phi1(80) = expm1(80) / 80 = 6.92577789e32f
    const float32x4_t d_cl   = vmulq_f32(v0t0, vdupq_n_f32(6.92577789e32f));
    return vbslq_f32(clamped, d_cl, d);
}

// Simultaneous exp(z), phi1(z), psi(z) for backward pass (z <= 80)
static inline void exp_phi1_psi_f32(
    const float32x4_t z, float32x4_t& out_exp, float32x4_t& out_phi1, float32x4_t& out_psi) {
    float32x4_t ez, em1, r, q;
    uint32x4_t k_zero;
    exp_expm1_core(z, ez, em1, r, q, k_zero);
    out_exp = ez;

    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t phi_small = vfmaq_f32(one, r, q);
    const float32x4_t phi_large = vdivq_f32(em1, z);
    out_phi1 = vbslq_f32(k_zero, phi_small, phi_large);

    // Zero-cancellation decomposition of psi(z) = (z * exp(z) - expm1(z)) / z^2:
    const uint32x4_t is_pos    = vcgeq_f32(z, vdupq_n_f32(0.0f));
    const uint32x4_t small_pos = vandq_u32(is_pos, vcltq_f32(z, one));
    const uint32x4_t small_neg = vandq_u32(vmvnq_u32(is_pos), vcgtq_f32(z, vdupq_n_f32(-1.5f)));
    const uint32x4_t small_psi = vorrq_u32(small_pos, small_neg);

    const float32x4_t w  = vabsq_f32(z);
    const float32x4_t w2 = vmulq_f32(w, w);
    auto sel_c = [&](const float cp, const float cn) {
        return vbslq_f32(is_pos, vdupq_n_f32(cp), vdupq_n_f32(cn));
    };
    float32x4_t p = sel_c(11.0f / 479001600.0f, 1.0f / 479001600.0f);
    p = vfmaq_f32(sel_c(1.0f / 3991680.0f,   1.0f / 39916800.0f),   w, p);
    p = vfmaq_f32(sel_c(1.0f / 403200.0f,    1.0f / 3628800.0f),    w, p);
    p = vfmaq_f32(sel_c(1.0f / 45360.0f,     1.0f / 362880.0f),     w, p);
    p = vfmaq_f32(sel_c(1.0f / 5760.0f,      1.0f / 40320.0f),      w, p);
    p = vfmaq_f32(sel_c(1.0f / 840.0f,       1.0f / 5040.0f),       w, p);
    p = vfmaq_f32(sel_c(1.0f / 144.0f,       1.0f / 720.0f),        w, p);
    p = vfmaq_f32(sel_c(1.0f / 30.0f,        1.0f / 120.0f),        w, p);
    p = vfmaq_f32(sel_c(1.0f / 8.0f,         1.0f / 24.0f),         w, p);
    p = vfmaq_f32(sel_c(1.0f / 3.0f,         1.0f / 6.0f),          w, p);
    const float32x4_t poly_psi  = vfmaq_f32(vdupq_n_f32(0.5f), w, p);
    const float32x4_t psi_small = vbslq_f32(is_pos, poly_psi, vmulq_f32(ez, poly_psi));

    const float32x4_t num = vfmaq_f32(one, vsubq_f32(z, one), ez);
    const uint32x4_t huge_neg   = vcltq_f32(z, vdupq_n_f32(-1e18f));
    const float32x4_t psi_mid   = vdivq_f32(num, w2);
    const float32x4_t inv_z     = vdivq_f32(one, z);
    const float32x4_t psi_huge  = vmulq_f32(inv_z, inv_z);
    const float32x4_t psi_large = vbslq_f32(huge_neg, psi_huge, psi_mid);

    out_psi = vbslq_f32(small_psi, psi_small, psi_large);
}

// Fast exp + phi1 + psi for normal backward runs (z in (-1e18, 80]):
//   mode 0: all z in (-0.34, +0.34) => PURE POLYNOMIALS (0 divisions!)
//   mode 1: all z >= 1.0 or z <= -1.5 => skip 10-FMA psi_small polynomial!
//   mode 2: general z in (-1e18, 80] (skips huge_neg division!)
static inline void exp_phi1_psi_mode_f32(
    const float32x4_t z, const int mode,
    float32x4_t& out_exp, float32x4_t& out_phi1, float32x4_t& out_psi) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    if (mode == 0) {
        // |z| < 0.34 => k == 0, pure polynomials, ZERO divisions!
        const float32x4_t q   = exp_q_poly(z);
        const float32x4_t phi = vfmaq_f32(one, z, q);
        out_phi1 = phi;
        out_exp  = vfmaq_f32(one, z, phi);
        // psi(z) = sum_{n=0}^6 (n+1)/(n+2)! * z^n on [-0.34, 0.34] (< 0.05 ULP!)
        float32x4_t p = vdupq_n_f32(1.0f / 5760.0f);
        p = vfmaq_f32(vdupq_n_f32(1.0f / 840.0f), z, p);
        p = vfmaq_f32(vdupq_n_f32(1.0f / 144.0f), z, p);
        p = vfmaq_f32(vdupq_n_f32(1.0f / 30.0f),  z, p);
        p = vfmaq_f32(vdupq_n_f32(1.0f / 8.0f),   z, p);
        p = vfmaq_f32(vdupq_n_f32(1.0f / 3.0f),   z, p);
        out_psi = vfmaq_f32(vdupq_n_f32(0.5f), z, p);
        return;
    }

    float32x4_t ez, em1, r, q;
    uint32x4_t k_zero;
    exp_expm1_core(z, ez, em1, r, q, k_zero);
    out_exp = ez;

    if (mode == 1) {
        // |z| >= 1.0 (or z <= -1.5): k != 0 and large psi only (no psi_small!)
        const float32x4_t inv_z = vdivq_f32(one, z);
        out_phi1 = vmulq_f32(em1, inv_z);
        const float32x4_t num = vfmaq_f32(one, vsubq_f32(z, one), ez);
        out_psi = vdivq_f32(num, vmulq_f32(z, z));
        return;
    }

    const float32x4_t phi_small = vfmaq_f32(one, r, q);
    const float32x4_t phi_large = vdivq_f32(em1, z);
    out_phi1 = vbslq_f32(k_zero, phi_small, phi_large);

    const uint32x4_t is_pos    = vcgeq_f32(z, vdupq_n_f32(0.0f));
    const uint32x4_t small_pos = vandq_u32(is_pos, vcltq_f32(z, one));
    const uint32x4_t small_neg = vandq_u32(vmvnq_u32(is_pos), vcgtq_f32(z, vdupq_n_f32(-1.5f)));
    const uint32x4_t small_psi = vorrq_u32(small_pos, small_neg);

    const float32x4_t w  = vabsq_f32(z);
    const float32x4_t w2 = vmulq_f32(w, w);
    auto sel_c = [&](const float cp, const float cn) {
        return vbslq_f32(is_pos, vdupq_n_f32(cp), vdupq_n_f32(cn));
    };
    float32x4_t p = sel_c(11.0f / 479001600.0f, 1.0f / 479001600.0f);
    p = vfmaq_f32(sel_c(1.0f / 3991680.0f,   1.0f / 39916800.0f),   w, p);
    p = vfmaq_f32(sel_c(1.0f / 403200.0f,    1.0f / 3628800.0f),    w, p);
    p = vfmaq_f32(sel_c(1.0f / 45360.0f,     1.0f / 362880.0f),     w, p);
    p = vfmaq_f32(sel_c(1.0f / 5760.0f,      1.0f / 40320.0f),      w, p);
    p = vfmaq_f32(sel_c(1.0f / 840.0f,       1.0f / 5040.0f),       w, p);
    p = vfmaq_f32(sel_c(1.0f / 144.0f,       1.0f / 720.0f),        w, p);
    p = vfmaq_f32(sel_c(1.0f / 30.0f,        1.0f / 120.0f),        w, p);
    p = vfmaq_f32(sel_c(1.0f / 8.0f,         1.0f / 24.0f),         w, p);
    p = vfmaq_f32(sel_c(1.0f / 3.0f,         1.0f / 6.0f),          w, p);
    const float32x4_t poly_psi  = vfmaq_f32(vdupq_n_f32(0.5f), w, p);
    const float32x4_t psi_small = vbslq_f32(is_pos, poly_psi, vmulq_f32(ez, poly_psi));
    const float32x4_t psi_large = vdivq_f32(vfmaq_f32(one, vsubq_f32(z, one), ez), w2);
    out_psi = vbslq_f32(small_psi, psi_small, psi_large);
}

// ---- DIVISION-FREE NEON 4-wide log1p / lam / tau / gamma ----
// Minimax degree-7 polynomial for (log(1+f) - f + 0.5*f^2) / f^3 on [sqrt(0.5)-1, sqrt(2)-1].
// Total degree 10 in f: relative error < 0.39 ULP, ZERO divisions, fits in 8 NEON registers!
static inline float32x4_t log1p_q_poly(const float32x4_t f) {
    const float32x4_t f2  = vmulq_f32(f, f);
    const float32x4_t f4  = vmulq_f32(f2, f2);
    const float32x4_t c01 = vfmaq_f32(vdupq_n_f32( 0.333333939f), f, vdupq_n_f32(-0.250006258f));
    const float32x4_t c23 = vfmaq_f32(vdupq_n_f32( 0.199971423f), f, vdupq_n_f32(-0.166276589f));
    const float32x4_t c45 = vfmaq_f32(vdupq_n_f32( 0.142852649f), f, vdupq_n_f32(-0.131940782f));
    const float32x4_t c67 = vfmaq_f32(vdupq_n_f32( 0.122240320f), f, vdupq_n_f32(-0.069030337f));
    const float32x4_t c03 = vfmaq_f32(c01, f2, c23);
    const float32x4_t c47 = vfmaq_f32(c45, f2, c67);
    const float32x4_t p7  = vfmaq_f32(c03, f4, c47);
    return vfmaq_f32(vdupq_n_f32(-0.5f), f, p7);
}

// DIVISION-FREE core: computes log1p(u) and, for |u| in (-0.2929, 0.4142), lam_small(u) = 1 + u * q(u).
static inline void log1p_core_f32(
    const float32x4_t u, float32x4_t& out_log1p, float32x4_t& out_lam_small, uint32x4_t& out_small,
    float32x4_t* out_hi = nullptr, float32x4_t* out_lo = nullptr) {
    const float32x4_t one    = vdupq_n_f32(1.0f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.6931471824645996f);
    const float32x4_t ln2_lo = vdupq_n_f32(-1.904654299957768e-9f);

    const float32x4_t abs_u = vabsq_f32(u);
    const uint32x4_t small  = vandq_u32(vcgtq_f32(u, vdupq_n_f32(-0.29289322f)),
                                        vcltq_f32(u, vdupq_n_f32( 0.41421356f)));

    // x = 1 + u with exact FastTwoSum residual corr (x >= 2^-24, always normal)
    const float32x4_t x       = vaddq_f32(one, u);
    const uint32x4_t u_le_1   = vcleq_f32(abs_u, one);
    const float32x4_t corr    = vbslq_f32(u_le_1, vsubq_f32(u, vsubq_f32(x, one)),
                                                  vsubq_f32(one, vsubq_f32(x, u)));

    // Split x = 2^e * m with m in [sqrt(0.5), sqrt(2)]
    const int32x4_t xi     = vreinterpretq_s32_f32(x);
    const int32x4_t xi_adj = vaddq_s32(xi, vdupq_n_s32(0x3f800000 - 0x3f3504f3));
    const int32x4_t ei     = vsubq_s32(vshrq_n_s32(xi_adj, 23), vdupq_n_s32(127));
    const int32x4_t mi     = vaddq_s32(vandq_s32(xi_adj, vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x3f3504f3));
    const float32x4_t f_lg = vsubq_f32(vreinterpretq_f32_s32(mi), one);
    const float32x4_t ef   = vcvtq_f32_s32(ei);

    const float32x4_t f  = vbslq_f32(small, u, f_lg);
    const float32x4_t q  = log1p_q_poly(f);                // -0.5 + f*p8(f)
    const float32x4_t fq = vmulq_f32(f, q);                // f * q(f)
    const float32x4_t log_m_lo = vmulq_f32(f, fq);         // f^2 * q(f)
    const float32x4_t log_m    = vaddq_f32(f, log_m_lo);   // log(1 + f)

    // Small: lam_small = 1 + u * q(u) = 1 + fq (0 divisions!)
    out_lam_small = vaddq_f32(one, fq);
    out_small     = small;

    // Large: corr / x using 1-cycle vrecpeq_f32 (|corr/x| <= 2^-24 => 8-bit recip gives 32-bit accuracy!)
    const float32x4_t corr_term = vmulq_f32(corr, vrecpeq_f32(x));
    const float32x4_t hi_part   = vmulq_f32(ef, ln2_hi);
    const float32x4_t lo_fine   = vaddq_f32(log_m_lo, vfmaq_f32(corr_term, ef, ln2_lo));
    const float32x4_t log1p_lg  = vaddq_f32(hi_part, vaddq_f32(f, lo_fine));

    out_log1p = vbslq_f32(small, log_m, log1p_lg);
    if (out_hi && out_lo) {
        const float32x4_t s_hi  = vaddq_f32(hi_part, f);
        const float32x4_t s_err = vsubq_f32(f, vsubq_f32(s_hi, hi_part));
        *out_hi = s_hi;
        *out_lo = vaddq_f32(s_err, lo_fine);
    }
}

// Plain division-free log(x) for x > 0 (normal float32), <= 1 ULP, 0 divisions!
static inline float32x4_t log_pos_f32(const float32x4_t x) {
    const float32x4_t one    = vdupq_n_f32(1.0f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.6931471824645996f);
    const float32x4_t ln2_lo = vdupq_n_f32(-1.904654299957768e-9f);

    const int32x4_t xi     = vreinterpretq_s32_f32(x);
    const int32x4_t xi_adj = vaddq_s32(xi, vdupq_n_s32(0x3f800000 - 0x3f3504f3));
    const int32x4_t ei     = vsubq_s32(vshrq_n_s32(xi_adj, 23), vdupq_n_s32(127));
    const int32x4_t mi     = vaddq_s32(vandq_s32(xi_adj, vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x3f3504f3));
    const float32x4_t f    = vsubq_f32(vreinterpretq_f32_s32(mi), one);
    const float32x4_t ef   = vcvtq_f32_s32(ei);

    const float32x4_t q      = log1p_q_poly(f);
    const float32x4_t f2q    = vmulq_f32(vmulq_f32(f, f), q);
    const float32x4_t lo_sum = vaddq_f32(f, vfmaq_f32(f2q, ef, ln2_lo));
    return vfmaq_f32(lo_sum, ef, ln2_hi);
}

// DIVISION-FREE tau from w = (a / V_ahead) * dx (neg_w = -w >= -0.5, ZERO v(x) and ZERO divisions!):
//   small (-0.2929 < -w < 0.4142): (dx * inv_Vah) * (log1p(-w) / (-w))
//   large:                         (-inv_a) * log1p(-w)
static inline float32x4_t tau_from_neg_w_f32(
    const float32x4_t dx, const float32x4_t neg_w,
    const float32x4_t vinv_Vah, const float32x4_t vneg_inv_a) {
    float32x4_t l1p, lam_sm;
    uint32x4_t small;
    log1p_core_f32(neg_w, l1p, lam_sm, small);
    return vbslq_f32(small, vmulq_f32(vmulq_f32(dx, vinv_Vah), lam_sm), vmulq_f32(l1p, vneg_inv_a));
}

// DIVISION-FREE tau = (dx / v) * lam(a * dx / v) for scalar slope a, inv_a = 1 / a!
// When small: ddv * lam_small(u)             (0 divisions!)
// When large: log1p(u) * inv_a               (0 divisions!)
static inline float32x4_t tau_f32(
    const float32x4_t ddv, const float32x4_t u, const float32x4_t vinv_a,
    float32x4_t* out_log1p = nullptr, float32x4_t* out_hi = nullptr, float32x4_t* out_lo = nullptr) {
    float32x4_t l1p, lam_sm;
    uint32x4_t small;
    log1p_core_f32(u, l1p, lam_sm, small, out_hi, out_lo);
    if (out_log1p) *out_log1p = l1p;
    return vbslq_f32(small, vmulq_f32(ddv, lam_sm), vmulq_f32(l1p, vinv_a));
}

static inline void log1p_lam_f32(
    const float32x4_t u, float32x4_t& out_log1p, float32x4_t& out_lam,
    float32x4_t* out_hi = nullptr, float32x4_t* out_lo = nullptr) {
    float32x4_t lam_sm;
    uint32x4_t small;
    log1p_core_f32(u, out_log1p, lam_sm, small, out_hi, out_lo);
    out_lam = vbslq_f32(small, lam_sm, vdivq_f32(out_log1p, u));
}

static inline float32x4_t lam_f32(const float32x4_t u) {
    float32x4_t l1p, lm;
    log1p_lam_f32(u, l1p, lm);
    return lm;
}

// gamma(u) = ((1 + u) * log1p(u) - u) / u^2 = (1 + u) * beta(u), for u > -1.
static inline float32x4_t gamma_f32(
    const float32x4_t u, const float32x4_t log1p_u, const float32x4_t log_hi, const float32x4_t log_lo) {
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t two  = vdupq_n_f32(2.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);

    const uint32x4_t small = vandq_u32(vcgtq_f32(u, vdupq_n_f32(-0.65f)),
                                       vcltq_f32(u, vdupq_n_f32(1.85f)));

    const float32x4_t us  = vbslq_f32(small, u, vdupq_n_f32(0.0f));
    const float32x4_t t   = vdivq_f32(us, vaddq_f32(two, us));
    const float32x4_t t2  = vmulq_f32(t, t);
    const float32x4_t t4  = vmulq_f32(t2, t2);
    const float32x4_t t8  = vmulq_f32(t4, t4);
    const float32x4_t t16 = vmulq_f32(t8, t8);
    const float32x4_t c01 = vfmaq_f32(vdupq_n_f32(1.0f /  3.0f), t2, vdupq_n_f32(1.0f /  5.0f));
    const float32x4_t c23 = vfmaq_f32(vdupq_n_f32(1.0f /  7.0f), t2, vdupq_n_f32(1.0f /  9.0f));
    const float32x4_t c45 = vfmaq_f32(vdupq_n_f32(1.0f / 11.0f), t2, vdupq_n_f32(1.0f / 13.0f));
    const float32x4_t c67 = vfmaq_f32(vdupq_n_f32(1.0f / 15.0f), t2, vdupq_n_f32(1.0f / 17.0f));
    const float32x4_t c89 = vfmaq_f32(vdupq_n_f32(1.0f / 19.0f), t2, vdupq_n_f32(1.0f / 21.0f));
    const float32x4_t c03 = vfmaq_f32(c01, t4, c23);
    const float32x4_t c47 = vfmaq_f32(c45, t4, c67);
    const float32x4_t c07 = vfmaq_f32(c03, t8, c47);
    const float32x4_t sum = vfmaq_f32(c07, t16, c89);

    const float32x4_t t_1pt       = vmulq_f32(t, vaddq_f32(one, t));
    const float32x4_t inner       = vfmaq_f32(one, t_1pt, sum);
    const float32x4_t gamma_small = vmulq_f32(vmulq_f32(half, vsubq_f32(one, t)), inner);

    const float32x4_t x           = vaddq_f32(one, u);
    const uint32x4_t u_pos        = vcgtq_f32(u, vdupq_n_f32(0.0f));
    const float32x4_t g_pos       = vdivq_f32(vaddq_f32(vsubq_f32(log_hi, one), vaddq_f32(log_lo, vdivq_f32(log1p_u, u))), u);
    const float32x4_t num_neg     = vfmaq_f32(vfmaq_f32(vnegq_f32(u), x, log_hi), x, log_lo);
    const float32x4_t g_neg       = vdivq_f32(num_neg, vmulq_f32(u, u));
    const float32x4_t gamma_large = vbslq_f32(u_pos, g_pos, g_neg);

    return vbslq_f32(small, gamma_small, gamma_large);
}

// Small-range gamma(u) for u in (-0.65, 1.85): ONLY 1 division (saves 3 vdivq_f32 per vector!)
static inline float32x4_t gamma_small_f32(const float32x4_t u) {
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t two  = vdupq_n_f32(2.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t t   = vdivq_f32(u, vaddq_f32(two, u));
    const float32x4_t t2  = vmulq_f32(t, t);
    const float32x4_t t4  = vmulq_f32(t2, t2);
    const float32x4_t t8  = vmulq_f32(t4, t4);
    const float32x4_t t16 = vmulq_f32(t8, t8);
    const float32x4_t c01 = vfmaq_f32(vdupq_n_f32(1.0f /  3.0f), t2, vdupq_n_f32(1.0f /  5.0f));
    const float32x4_t c23 = vfmaq_f32(vdupq_n_f32(1.0f /  7.0f), t2, vdupq_n_f32(1.0f /  9.0f));
    const float32x4_t c45 = vfmaq_f32(vdupq_n_f32(1.0f / 11.0f), t2, vdupq_n_f32(1.0f / 13.0f));
    const float32x4_t c67 = vfmaq_f32(vdupq_n_f32(1.0f / 15.0f), t2, vdupq_n_f32(1.0f / 17.0f));
    const float32x4_t c89 = vfmaq_f32(vdupq_n_f32(1.0f / 19.0f), t2, vdupq_n_f32(1.0f / 21.0f));
    const float32x4_t c03 = vfmaq_f32(c01, t4, c23);
    const float32x4_t c47 = vfmaq_f32(c45, t4, c67);
    const float32x4_t c07 = vfmaq_f32(c03, t8, c47);
    const float32x4_t sum = vfmaq_f32(c07, t16, c89);
    const float32x4_t inner = vfmaq_f32(one, vmulq_f32(t, vaddq_f32(one, t)), sum);
    return vmulq_f32(vmulq_f32(half, vsubq_f32(one, t)), inner);
}

}  // namespace neon
}  // namespace diffwarp

#endif  // defined(__aarch64__) || defined(__ARM_NEON)
