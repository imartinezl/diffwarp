// One point through the exact flow of `triangle.triangle_flow`, and its exact adjoint, for the
// C++ kernel and for the CUDA one.
//
// Each point moves independently from triangle to triangle using the squaring-free closed-form
// 2x2 exponential/integral `pair` and the contracting fixed-point representation of `triangle.py`.
// The backward pass computes the exact adjoint of the forward trajectory (including the implicit
// crossing-time derivative `moment` on `log_det`, with zero differentiation through root-finding)
// using fixed-size stack checkpoint buffers (O(1) memory per point, no dynamic allocations).
#pragma once

#include "point.h"

#ifdef __CUDACC__
#define DW_TRI_DEVICE_FN __device__ __forceinline__
#else
#define DW_TRI_DEVICE_FN inline
#endif

namespace diffwarp {

// ---- extra <cmath> helpers for float and double

DW_FN float m_sqrt(const float z) { return ::sqrtf(z); }
DW_FN double m_sqrt(const double z) { return ::sqrt(z); }
DW_FN float m_sin(const float z) { return ::sinf(z); }
DW_FN double m_sin(const double z) { return ::sin(z); }
DW_FN float m_cos(const float z) { return ::cosf(z); }
DW_FN double m_cos(const double z) { return ::cos(z); }
DW_FN float m_atan(const float z) { return ::atanf(z); }
DW_FN double m_atan(const double z) { return ::atan(z); }
DW_FN float m_atanh(const float z) { return ::atanhf(z); }
DW_FN double m_atanh(const double z) { return ::atanh(z); }

template <typename T>
DW_FN T m_min(const T a, const T b) { return a < b ? a : b; }

template <typename T>
DW_FN T m_max(const T a, const T b) { return a > b ? a : b; }

template <typename T>
DW_FN T tri_eps() { return sizeof(T) == 4 ? T(1.1920928955078125e-7) : T(2.2204460492503131e-16); }

template <typename T>
DW_FN T tri_inf() {
#ifdef __CUDA_ARCH__
    return sizeof(T) == 4 ? T(__int_as_float(0x7f800000)) : T(__longlong_as_double(0x7ff0000000000000LL));
#else
    return std::numeric_limits<T>::infinity();
#endif
}

template <typename T>
DW_FN T tri_pi() { return T(3.14159265358979323846264338327950288); }

// 1 / k! for k = 0..19 (non-static local array so it is valid in both host and CUDA device code)
template <typename T>
DW_FN T inv_fact(const int k) {
    const double table[20] = {
        1.0,
        1.0,
        0.5,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
        1.0 / 87178291200.0,
        1.0 / 1307674368000.0,
        1.0 / 20922789888000.0,
        1.0 / 355687428096000.0,
        1.0 / 6402373705728000.0,
        1.0 / 121645100408832000.0,
    };
    return T(table[k]);
}

DW_FN int tri_back_edge(const int k) { return k == 0 ? 1 : (k == 1 ? 0 : 2); }
const int TRI_AROUND = 8;
const int TRI_MAX_ROOT_ITERS = 200;
const int TRI_BUF = 16;  // fixed stack buffer size for checkpointed reverse pass

// Locate the triangle of (x0, x1) in the unit square: matches `_locate` in triangle.py
template <typename T>
DW_FN int64_t locate_tri(const T x0, const T x1, const int n0, const int n1) {
    const T s0 = x0 * T(n0), s1 = x1 * T(n1);
    T i_f = m_floor(s0);
    if (!(i_f > T(0))) i_f = T(0);  // handles i_f <= 0 and NaN without UB
    if (i_f > T(n0 - 1)) i_f = T(n0 - 1);
    T j_f = m_floor(s1);
    if (!(j_f > T(0))) j_f = T(0);  // handles j_f <= 0 and NaN without UB
    if (j_f > T(n1 - 1)) j_f = T(n1 - 1);
    const T u = s0 - i_f, w = s1 - j_f;
    const bool below = w <= u, anti = w <= T(1) - u;
    const int local = below ? (anti ? 0 : 1) : (anti ? 3 : 2);
    return 4 * ((int64_t)i_f * (int64_t)n1 + (int64_t)j_f) + local;
}

// exp(t A) = ec I + es B and I(t) = ic I + is B, for A = m I + B with B^2 = delta I and det = det(A).
// Exact per-point evaluation matching `_pair` in triangle.py.
template <typename T>
DW_FN void tri_pair(const T m, const T delta, const T det, const T t, T* ec, T* es, T* ic, T* is_) {
    const bool single = sizeof(T) == 4;
    const int degree = single ? 7 : 12;
    const T zm = m * t;
    const T zd = delta * t * t;
    const T omega_t = m_sqrt(m_abs(zd));
    const T rho_t = m_abs(zm) + omega_t;

    if (rho_t <= T(0.5)) {
        const T xm = m * t, xd = delta * t;
        T pa = inv_fact<T>(degree + 1), pb = T(0);
        for (int k = degree; k >= 1; --k) {
            const T npa = inv_fact<T>(k) + xm * pa + xd * pb;
            const T npb = xm * pb + t * pa;
            pa = npa;
            pb = npb;
        }
        *ec = T(1) + xm * pa + xd * pb;
        *es = xm * pb + t * pa;
        *ic = t * pa;
        *is_ = t * pb;
        return;
    }

    if (omega_t <= T(0.5)) {
        if (m_abs(zm) <= T(1.0)) {
            const T s = T(0.25) * t;
            const T xm = m * s, xd = delta * s;
            T pa = inv_fact<T>(degree + 1), pb = T(0);
            for (int k = degree; k >= 1; --k) {
                const T npa = inv_fact<T>(k) + xm * pa + xd * pb;
                const T npb = xm * pb + s * pa;
                pa = npa;
                pb = npb;
            }
            T c = T(1) + xm * pa + xd * pb, sv = xm * pb + s * pa;
            T icv = s * pa, isv = s * pb;
            for (int d = 0; d < 2; ++d) {
                const T nic = icv + c * icv + delta * (sv * isv);
                const T nis = isv + c * isv + sv * icv;
                const T nc = c * c + delta * (sv * sv);
                const T ns = T(2) * c * sv;
                icv = nic;
                isv = nis;
                c = nc;
                sv = ns;
            }
            *ec = c;
            *es = sv;
            *ic = icv;
            *is_ = isv;
            return;
        }
        // |m * t| > 1.0 and omega_t <= 0.5: det >= 0.75 m^2
        const int terms = single ? 4 : 7;
        T c_tail = zd * inv_fact<T>(2 * terms);
        T s_ser = inv_fact<T>(2 * terms + 1);
        for (int k = terms - 1; k >= 1; --k) {
            c_tail = zd * (inv_fact<T>(2 * k) + c_tail);
            s_ser = inv_fact<T>(2 * k + 1) + zd * s_ser;
        }
        s_ser = T(1) + zd * s_ser;
        const T e = m_exp(zm), em = m_expm1(zm);
        const T c = e * (T(1) + c_tail);
        const T sv = t * e * s_ser;
        const T ecm1 = em + e * c_tail;
        *ec = c;
        *es = sv;
        *ic = (m * ecm1 - delta * sv) / det;
        *is_ = (m * sv - ecm1) / det;
        return;
    }

    if (delta > T(0)) {
        const T w = m_sqrt(delta);
        const T lam_big = m >= T(0) ? m + w : m - w;
        const T lam_sml = det / lam_big;
        const T lam1 = m >= T(0) ? lam_big : lam_sml;
        const T lam2 = m >= T(0) ? lam_sml : lam_big;
        const T z1 = lam1 * t, z2 = lam2 * t;
        const T e1 = m_exp(z1), e2 = m_exp(z2);
        *ec = T(0.5) * (e1 + e2);
        *es = (e1 - e2) / (T(2) * w);
        const T p1 = phi1(z1), p2 = phi1(z2);
        *ic = T(0.5) * t * (p1 + p2);
        if (z1 <= T(-2.0)) {
            *is_ = (T(1) + (z2 * e1 - z1 * e2) / (T(2) * w * t)) / det;
        } else {
            *is_ = T(0.5) * t * (p1 - p2) / w;
        }
        return;
    }

    // delta < 0 and omega_t > 0.5
    const T w = m_sqrt(-delta);
    const T wt = w * t;
    const T e = m_exp(zm), em = m_expm1(zm);
    const T c = e * m_cos(wt);
    const T sv = e * m_sin(wt) / w;
    const T sh = m_sin(T(0.5) * wt);
    const T ecm1 = em - T(2) * e * sh * sh;
    const T D = m * m - delta;
    *ec = c;
    *es = sv;
    *ic = (m * ecm1 - delta * sv) / D;
    *is_ = (m * sv - ecm1) / D;
}

// Simultaneous evaluation of (ec, es, ic, is_) and the partial derivatives of (ic, is_) wrt (m, delta):
//   jc = d(ic)/dm,  js = d(is)/dm = 2 * d(ic)/ddelta,  ks = d(is)/ddelta
template <typename T>
DW_FN void tri_pair_with_derivs(
    const T m, const T delta, const T det, const T t, T* ec, T* es, T* ic, T* is_, T* jc, T* js, T* ks) {
    const bool single = sizeof(T) == 4;
    const int degree = single ? 7 : 12;
    const T zm = m * t;
    const T zd = delta * t * t;
    const T omega_t = m_sqrt(m_abs(zd));
    const T rho_t = m_abs(zm) + omega_t;

    if (rho_t <= T(0.5)) {
        const T xm = m * t, xd = delta * t;
        T pa = inv_fact<T>(degree + 1), pb = T(0);
        T dpa_m = T(0), dpb_m = T(0), dpa_d = T(0), dpb_d = T(0);
        for (int k = degree; k >= 1; --k) {
            const T ndpa_m = t * pa + xm * dpa_m + xd * dpb_m;
            const T ndpb_m = t * pb + xm * dpb_m + t * dpa_m;
            const T ndpa_d = t * pb + xm * dpa_d + xd * dpb_d;
            const T ndpb_d = xm * dpb_d + t * dpa_d;
            const T npa = inv_fact<T>(k) + xm * pa + xd * pb;
            const T npb = xm * pb + t * pa;
            pa = npa;
            pb = npb;
            dpa_m = ndpa_m;
            dpb_m = ndpb_m;
            dpa_d = ndpa_d;
            dpb_d = ndpb_d;
        }
        *ec = T(1) + xm * pa + xd * pb;
        *es = xm * pb + t * pa;
        *ic = t * pa;
        *is_ = t * pb;
        *jc = t * dpa_m;
        *js = t * dpb_m;
        *ks = t * dpb_d;
        return;
    }

    if (omega_t <= T(0.5)) {
        if (m_abs(zm) <= T(1.0)) {
            const T s = T(0.25) * t;
            const T xm = m * s, xd = delta * s;
            T pa = inv_fact<T>(degree + 1), pb = T(0);
            T dpa_m = T(0), dpb_m = T(0), dpa_d = T(0), dpb_d = T(0);
            for (int k = degree; k >= 1; --k) {
                const T ndpa_m = s * pa + xm * dpa_m + xd * dpb_m;
                const T ndpb_m = s * pb + xm * dpb_m + s * dpa_m;
                const T ndpa_d = s * pb + xm * dpa_d + xd * dpb_d;
                const T ndpb_d = xm * dpb_d + s * dpa_d;
                const T npa = inv_fact<T>(k) + xm * pa + xd * pb;
                const T npb = xm * pb + s * pa;
                pa = npa;
                pb = npb;
                dpa_m = ndpa_m;
                dpb_m = ndpb_m;
                dpa_d = ndpa_d;
                dpb_d = ndpb_d;
            }
            T c = T(1) + xm * pa + xd * pb, sv = xm * pb + s * pa;
            T icv = s * pa, isv = s * pb;
            T dc_m = s * pa + xm * dpa_m + xd * dpb_m;
            T ds_m = s * pb + xm * dpb_m + s * dpa_m;
            T dic_m = s * dpa_m, dis_m = s * dpb_m;
            T dc_d = s * pb + xm * dpa_d + xd * dpb_d;
            T ds_d = xm * dpb_d + s * dpa_d;
            T dic_d = s * dpa_d, dis_d = s * dpb_d;
            for (int d = 0; d < 2; ++d) {
                const T ndic_m = dic_m + dc_m * icv + c * dic_m + delta * (ds_m * isv + sv * dis_m);
                const T ndis_m = dis_m + dc_m * isv + c * dis_m + ds_m * icv + sv * dic_m;
                const T ndc_m = T(2) * (c * dc_m + delta * sv * ds_m);
                const T nds_m = T(2) * (dc_m * sv + c * ds_m);

                const T ndic_d = dic_d + dc_d * icv + c * dic_d + sv * isv + delta * (ds_d * isv + sv * dis_d);
                const T ndis_d = dis_d + dc_d * isv + c * dis_d + ds_d * icv + sv * dic_d;
                const T ndc_d = T(2) * c * dc_d + sv * sv + T(2) * delta * sv * ds_d;
                const T nds_d = T(2) * (dc_d * sv + c * ds_d);

                const T nic = icv + c * icv + delta * (sv * isv);
                const T nis = isv + c * isv + sv * icv;
                const T nc = c * c + delta * (sv * sv);
                const T ns = T(2) * c * sv;
                icv = nic;
                isv = nis;
                c = nc;
                sv = ns;
                dic_m = ndic_m;
                dis_m = ndis_m;
                dc_m = ndc_m;
                ds_m = nds_m;
                dic_d = ndic_d;
                dis_d = ndis_d;
                dc_d = ndc_d;
                ds_d = nds_d;
            }
            *ec = c;
            *es = sv;
            *ic = icv;
            *is_ = isv;
            *jc = dic_m;
            *js = dis_m;
            *ks = dis_d;
            return;
        }
        // |m * t| > 1.0 and omega_t <= 0.5
        const int terms = single ? 4 : 7;
        T c_tail = zd * inv_fact<T>(2 * terms);
        T s_ser = inv_fact<T>(2 * terms + 1);
        T ds_ser = T(terms) * inv_fact<T>(2 * terms + 1);
        for (int k = terms - 1; k >= 1; --k) {
            c_tail = zd * (inv_fact<T>(2 * k) + c_tail);
            s_ser = inv_fact<T>(2 * k + 1) + zd * s_ser;
            ds_ser = T(k) * inv_fact<T>(2 * k + 1) + zd * ds_ser;
        }
        s_ser = T(1) + zd * s_ser;
        const T e = m_exp(zm), em = m_expm1(zm);
        const T c = e * (T(1) + c_tail);
        const T sv = t * e * s_ser;
        const T ecm1 = em + e * c_tail;
        const T icv = (m * ecm1 - delta * sv) / det;
        const T isv = (m * sv - ecm1) / det;
        const T rc = t * c - icv, rs = t * sv - isv;
        const T jcv = (m * rc - delta * rs) / det;
        const T jsv = (m * rs - rc) / det;
        const T des_d = t * t * t * e * ds_ser;
        *ec = c;
        *es = sv;
        *ic = icv;
        *is_ = isv;
        *jc = jcv;
        *js = jsv;
        *ks = (des_d - T(0.5) * jsv) / m;
        return;
    }

    if (delta > T(0)) {
        const T w = m_sqrt(delta);
        const T lam_big = m >= T(0) ? m + w : m - w;
        const T lam_sml = det / lam_big;
        const T lam1 = m >= T(0) ? lam_big : lam_sml;
        const T lam2 = m >= T(0) ? lam_sml : lam_big;
        const T z1 = lam1 * t, z2 = lam2 * t;
        const T e1 = m_exp(z1), e2 = m_exp(z2);
        const T c = T(0.5) * (e1 + e2);
        const T sv = (e1 - e2) / (T(2) * w);
        T p1, ps1, p2, ps2;
        phi1_and_psi(z1, &e1, &p1, &ps1);
        phi1_and_psi(z2, &e2, &p2, &ps2);
        const T icv = T(0.5) * t * (p1 + p2);
        const T jcv = T(0.5) * t * t * (ps1 + ps2);
        T isv, jsv, ksv;
        if (z1 <= T(-2.0)) {
            isv = (T(1) + (z2 * e1 - z1 * e2) / (T(2) * w * t)) / det;
            const T rc = t * c - icv, rs = t * sv - isv;
            jsv = (m * rs - rc) / det;
            ksv = ((t * c - sv) / (T(2) * delta) - T(0.5) * jsv) / m;
        } else {
            isv = T(0.5) * t * (p1 - p2) / w;
            jsv = T(0.5) * t * t * (ps1 - ps2) / w;
            ksv = (jcv - isv) / (T(2) * delta);
        }
        *ec = c;
        *es = sv;
        *ic = icv;
        *is_ = isv;
        *jc = jcv;
        *js = jsv;
        *ks = ksv;
        return;
    }

    // delta < 0 and omega_t > 0.5
    const T w = m_sqrt(-delta);
    const T wt = w * t;
    const T e = m_exp(zm), em = m_expm1(zm);
    const T c = e * m_cos(wt);
    const T sv = e * m_sin(wt) / w;
    const T sh = m_sin(T(0.5) * wt);
    const T ecm1 = em - T(2) * e * sh * sh;
    const T D = m * m - delta;
    const T icv = (m * ecm1 - delta * sv) / D;
    const T isv = (m * sv - ecm1) / D;
    const T rc = t * c - icv, rs = t * sv - isv;
    const T jcv = (m * rc - delta * rs) / D;
    const T jsv = (m * rs - rc) / D;
    T ksv;
    if (zm <= T(-2.0) && m_abs(m) > w) {
        ksv = ((t * c - sv) / (T(2) * delta) - T(0.5) * jsv) / m;
    } else {
        ksv = (jcv - isv) / (T(2) * delta);
    }
    *ec = c;
    *es = sv;
    *ic = icv;
    *is_ = isv;
    *jc = jcv;
    *js = jsv;
    *ks = ksv;
}

// Single-point root finder matching `_first_root` in triangle.py
template <typename T>
DW_FN void tri_first_root(
    const T m, const T delta, const T det, const T rho, const T* g0, const T* alpha, const T* beta,
    const bool use_fp, const T* g_inf, const T* fp_p, const T* fp_q, const bool* rising, const T horizon,
    T* out_tau, int* out_edge) {
    const T eps = tri_eps<T>();
    const T inf = tri_inf<T>();
    T t = horizon;
    for (int k = 0; k < 3; ++k) {
        if (!rising[k]) continue;
        const T disc = alpha[k] * alpha[k] - T(2) * (m * alpha[k] + beta[k]) * g0[k];
        const T guess = disc >= T(0) ? -T(2) * g0[k] / (alpha[k] + m_sqrt(disc)) : -g0[k] / alpha[k];
        if (guess < t) t = guess;
    }
    T lo = T(0), hi = horizon;
    bool found = false;
    T g[3] = {T(0), T(0), T(0)};

    for (int iter = 0; iter < TRI_MAX_ROOT_ITERS; ++iter) {
        T ec, es, ic, is_;
        tri_pair(m, delta, det, t, &ec, &es, &ic, &is_);
        const bool fp_here = use_fp && (m * t <= T(-0.5));
        T slopes[3];
        T top = -inf;
        int best = 0;
        for (int k = 0; k < 3; ++k) {
            g[k] = fp_here ? (g_inf[k] + fp_p[k] * ec + fp_q[k] * es) : (g0[k] + alpha[k] * ic + beta[k] * is_);
            slopes[k] = alpha[k] * ec + beta[k] * es;
            if (rising[k] && g[k] > top) {
                top = g[k];
                best = k;
            }
        }
        const T alpha_k = alpha[best], beta_k = beta[best];
        const T slope = slopes[best];
        const T curve = alpha_k * (m * ec + delta * es) + beta_k * (ec + m * es);
        const bool above = (top > T(0)) || (top == T(0) && slope > T(0));
        if (above) {
            found = true;
            hi = t;
        } else {
            lo = t;
        }
        const bool missing = !found && (t >= horizon);
        const T step = -top / slope;
        const T factor = T(1) + T(0.5) * step * curve / slope;
        T next_t = t + ((factor > T(0.5) && factor < T(2)) ? step / factor : step);
        const bool inside = (slope > T(0)) && (next_t > lo) && (next_t < hi);
        if (!inside) next_t = found ? T(0.5) * (lo + hi) : horizon;
        const T jump = next_t - t;
        const T tight = T(4) * eps * hi;
        const T scale = fp_here
            ? (m_abs(g_inf[best]) + m_abs(fp_p[best] * ec) + m_abs(fp_q[best] * es))
            : (m_abs(g0[best]) + m_abs(alpha_k * ic) + m_abs(beta_k * is_));
        const bool rounding = (slope > T(0)) && (m_abs(top) <= T(4) * eps * scale);
        const T leaves = (curve * curve / (slope * slope) + rho * rho) * m_abs(jump) * m_abs(jump) * m_abs(jump);
        bool alone = true;
        for (int k = 0; k < 3; ++k) {
            if (rising[k] && k != best && (g[k] + slopes[k] * jump) >= T(0)) {
                alone = false;
                break;
            }
        }
        const bool settled = rounding || (found && (m_abs(jump) <= tight || (hi - lo) <= tight)) || (inside && alone && leaves <= tight);
        if (settled || missing) {
            *out_tau = settled ? (rounding ? t : next_t) : horizon;
            *out_edge = settled ? best : -1;
            return;
        }
        t = next_t;
    }

    if (found) {
        T top = -inf;
        int best = 0;
        for (int k = 0; k < 3; ++k) {
            if (rising[k] && g[k] > top) {
                top = g[k];
                best = k;
            }
        }
        *out_tau = hi;
        *out_edge = best;
    } else {
        *out_tau = horizon;
        *out_edge = -1;
    }
}

// Single-point `_exit` matching triangle.py
template <typename T>
DW_FN void tri_exit(
    const T m, const T delta, const T det, const T rho, const T* g0, const T* alpha, const T* beta,
    const bool* live, const bool* barred, const T left, const bool use_fp, const T* g_inf, const T* fp_p, const T* fp_q,
    T* out_tau, int* out_edge, int* out_turning) {
    const T inf = tri_inf<T>();
    const T pi = tri_pi<T>();
    const T omega = m_sqrt(m_abs(delta));
    const bool spiral = delta < T(0);

    bool rising[3], turns[3];
    T first = inf;
    int which = 0;
    for (int k = 0; k < 3; ++k) {
        rising[k] = live[k] && !barred[k] && ((alpha[k] > T(0)) || (alpha[k] == T(0) && beta[k] > T(0)));
        const T t0 = -alpha[k] / beta[k];
        const T r = omega * t0;
        const T z = delta * t0 * t0;
        const T series = t0 * (T(1) + z * (T(1.0 / 3.0) + z * T(0.2)));
        const bool near = m_abs(r) < T(1e-3);
        T turn;
        if (spiral) {
            if (near && t0 > T(0)) {
                turn = series;
            } else {
                T angle = m_atan(r);
                if (!(angle > T(0))) angle = angle + pi;
                turn = angle / omega;
            }
            turns[k] = (alpha[k] != T(0)) || (beta[k] != T(0));
        } else {
            turn = near ? series : m_atanh(r) / omega;
            turns[k] = (t0 > T(0)) && (r < T(1));
        }
        const T valid_turn = (turns[k] && live[k] && turn > T(0)) ? turn : inf;
        if (valid_turn < first) {
            first = valid_turn;
            which = k;
        }
    }
    const bool stops = first < left;
    const T horizon = stops ? first : left;

    // Instant exit if already on an edge and going out
    if (left <= T(0)) {
        *out_tau = T(0);
        *out_edge = -1;
        *out_turning = -1;
        return;
    }
    for (int k = 0; k < 3; ++k) {
        if (rising[k] && g0[k] >= T(0)) {
            *out_tau = T(0);
            *out_edge = k;
            *out_turning = -1;
            return;
        }
    }

    bool can_cross[3];
    bool any_cross = false;
    for (int k = 0; k < 3; ++k) {
        can_cross[k] = rising[k] && !(use_fp && g_inf[k] <= T(0) && !turns[k]);
        if (can_cross[k]) any_cross = true;
    }

    T tau = horizon;
    int edge = -1;
    if (any_cross) {
        tri_first_root(m, delta, det, rho, g0, alpha, beta, use_fp, g_inf, fp_p, fp_q, can_cross, horizon, &tau, &edge);
    }
    *out_tau = tau;
    *out_edge = edge;
    *out_turning = (stops && edge < 0) ? which : -1;
}

// Per-map / mesh read-only pointers
template <typename T>
struct TriMesh {
    const T* table;          // [n_tri, 6]: a00, a01, a10, a11, u0, u1
    const T* lam_star;       // [n_tri, 3]
    const T* x_star;         // [n_tri, 2]
    const uint8_t* fp_valid; // [n_tri]
    const T* geometry;       // [n_tri, 8]: c00,c01, c10,c11, c20,c21, r0, r1
    const int64_t* nbrs;     // [n_tri, 3]
    int n0, n1;
};

template <typename T>
struct TriState {
    T x0, x1, left;
    int32_t tri;
    int8_t entry, flat, stalled;
    uint8_t bounced;
};

template <typename T>
struct TriPiece {
    T x0, x1, time, m, slope;
    int32_t tri;
    int8_t edge;
    uint8_t flags;  // bit 0: still, bit 1: frozen, bit 2: crossing
};

// Advance one piece of trajectory. Returns true if the trajectory has ended.
template <typename T>
DW_FN bool tri_step(const TriMesh<T>& mesh, TriState<T>* st, T* log_det, TriPiece<T>* rec) {
    const T eps = tri_eps<T>();
    const T tiny = T(8) * eps;
    const int64_t tri = (int64_t)st->tri;
    const T* row = mesh.table + tri * 6;
    const T a00 = row[0], a01 = row[1], a10 = row[2], a11 = row[3], u0 = row[4], u1 = row[5];
    const T* geom = mesh.geometry + tri * 8;
    const T c0[3] = {geom[0], geom[2], geom[4]};
    const T c1[3] = {geom[1], geom[3], geom[5]};
    const T r0 = geom[6], r1 = geom[7];
    const int64_t* nb = mesh.nbrs + tri * 3;

    const T x0 = st->x0, x1 = st->x1;
    const T d0 = x0 - r0, d1 = x1 - r1;
    T v0 = u0 + a00 * d0 + a01 * d1;
    T v1 = u1 + a10 * d0 + a11 * d1;
    const T m = T(0.5) * (a00 + a11);
    const T d = T(0.5) * (a00 - a11);
    const T delta = d * d + a01 * a10;
    const T det = a00 * a11 - a01 * a10;

    const T size0 = m_abs(u0) + m_abs(a00 * d0) + m_abs(a01 * d1);
    const T size1 = m_abs(u1) + m_abs(a10 * d0) + m_abs(a11 * d1);
    const bool still = (m_abs(v0) <= tiny * size0) && (m_abs(v1) <= tiny * size1);
    if (still) {
        v0 = T(0);
        v1 = T(0);
    }
    const T w0 = d * v0 + a01 * v1, w1 = a10 * v0 - d * v1;

    const bool use_fp = (mesh.fp_valid[tri] != 0) && (m < T(0)) && (det > T(0));
    const T* ls = mesh.lam_star + tri * 3;
    const T* xs = mesh.x_star + tri * 2;
    const T dx0 = x0 - xs[0], dx1 = x1 - xs[1];
    const T bx0 = d * dx0 + a01 * dx1, bx1 = a10 * dx0 - d * dx1;

    const T third[3] = {T(0), T(0), T(1)};
    T g0[3], alpha[3], beta[3], seen[3], curved[3], g_inf[3], fp_p[3], fp_q[3];
    bool live[3], barred[3];
    for (int k = 0; k < 3; ++k) {
        T g0k = -(c0[k] * d0 + c1[k] * d1 + third[k]);
        const T ak = -(c0[k] * v0 + c1[k] * v1);
        const T bk = -(c0[k] * w0 + c1[k] * w1);
        const T near_v = tiny * (m_abs(c0[k]) * size0 + m_abs(c1[k]) * size1);
        const T near_w = tiny * (m_abs(c0[k]) * (m_abs(d) * size0 + m_abs(a01) * size1) +
                                 m_abs(c1[k]) * (m_abs(a10) * size0 + m_abs(d) * size1));
        const bool came = (k == (int)st->entry);
        if (came || g0k >= -tiny * (m_abs(c0[k] * d0) + m_abs(c1[k] * d1) + third[k])) g0k = T(0);
        T sk = came ? (ak < T(0) ? ak : T(0)) : ak;
        if (m_abs(sk) <= near_v || k == (int)st->flat) sk = T(0);
        const T ck = m_abs(bk) <= near_w ? T(0) : bk;
        g0[k] = g0k;
        alpha[k] = ak;
        beta[k] = bk;
        seen[k] = sk;
        curved[k] = ck;
        live[k] = nb[k] >= 0;
        barred[k] = came && (st->bounced != 0);
        g_inf[k] = -ls[k];
        fp_p[k] = -(c0[k] * dx0 + c1[k] * dx1);
        fp_q[k] = -(c0[k] * bx0 + c1[k] * bx1);
    }

    const T rho = m_abs(m) + m_sqrt(m_abs(delta));
    T tau;
    int edge, turning;
    tri_exit(m, delta, det, rho, g0, seen, curved, live, barred, st->left, use_fp, g_inf, fp_p, fp_q, &tau, &edge, &turning);

    const bool crossing = edge >= 0;
    const bool frozen = st->stalled > TRI_AROUND;
    const bool ending = (!crossing && turning < 0) || frozen;
    const T time = frozen ? T(0) : (ending ? st->left : tau);

    T ec, es, ic, is_;
    tri_pair(m, delta, det, time, &ec, &es, &ic, &is_);
    const bool fp_step = use_fp && (m * time <= T(-0.5)) && !still;
    const T nx0 = fp_step ? (xs[0] + ec * dx0 + es * bx0) : (x0 + ic * v0 + is_ * w0);
    const T nx1 = fp_step ? (xs[1] + ec * dx1 + es * bx1) : (x1 + ic * v1 + is_ * w1);

    if (log_det != nullptr) *log_det = *log_det + T(2) * m * time;

    if (rec != nullptr) {
        const int across = crossing ? edge : 0;
        const T sl = alpha[across] * ec + beta[across] * es;
        rec->x0 = x0;
        rec->x1 = x1;
        rec->time = time;
        rec->m = m;
        rec->slope = sl;
        rec->tri = st->tri;
        rec->edge = (int8_t)edge;
        rec->flags = (uint8_t)((still ? 1 : 0) | (frozen ? 2 : 0) | (crossing ? 4 : 0));
    }

    const bool instant = crossing && (tau == T(0));
    st->x0 = nx0;
    st->x1 = nx1;
    st->stalled = (int8_t)(instant ? (st->stalled + 1) : 0);
    st->bounced = (uint8_t)((instant && edge == (int)st->entry) ? 1 : 0);
    if (crossing) {
        st->tri = (int32_t)nb[edge];
        st->entry = (int8_t)tri_back_edge(edge);
        st->flat = -1;
    } else {
        st->entry = -1;
        st->flat = (int8_t)turning;
    }
    st->left = st->left - tau;
    return ending;
}

// Forward flow of one point. Returns true if finished within max_crossings + 1 pieces.
template <typename T>
DW_FN bool tri_flow_point(
    const TriMesh<T>& mesh, const T sx0, const T sx1, const T t_abs, const int max_crossings, T* out_y0, T* out_y1, T* out_ld) {
    TriState<T> st;
    st.x0 = sx0;
    st.x1 = sx1;
    st.left = t_abs;
    st.tri = (int32_t)locate_tri(sx0, sx1, mesh.n0, mesh.n1);
    st.entry = -1;
    st.flat = -1;
    st.stalled = 0;
    st.bounced = 0;

    T ld = T(0);
    bool finished = false;
    for (int iter = 0; iter <= max_crossings; ++iter) {
        if (tri_step(mesh, &st, &ld, (TriPiece<T>*)nullptr)) {
            finished = true;
            break;
        }
    }
    T y0 = st.x0, y1 = st.x1;
    const bool inside = (sx0 >= T(0)) && (sx0 <= T(1)) && (sx1 >= T(0)) && (sx1 <= T(1));
    if (inside) {
        if (y0 < T(0)) y0 = T(0);
        if (y0 > T(1)) y0 = T(1);
        if (y1 < T(0)) y1 = T(0);
        if (y1 > T(1)) y1 = T(1);
    }
    if (sx0 == T(0) || sx0 == T(1)) y0 = sx0;
    if (sx1 == T(0) || sx1 == T(1)) y1 = sx1;
    *out_y0 = y0;
    *out_y1 = y1;
    *out_ld = ld;
    return finished;
}

// Adjoint of one recorded piece, stepping lam backward from the end of `rec` to its start.
template <typename T, typename AddTable>
DW_TRI_DEVICE_FN void tri_piece_back(
    const TriMesh<T>& mesh, const TriPiece<T>& rec, const T m_next, const bool is_last,
    const T gl, T* lam, const bool need_table, const AddTable& add_table, T* d_t) {
    const T eps = tri_eps<T>();
    const int64_t tri = (int64_t)rec.tri;
    const T* row = mesh.table + tri * 6;
    const T a00 = row[0], a01 = row[1], a10 = row[2], a11 = row[3], u0 = row[4], u1 = row[5];
    const T* geom = mesh.geometry + tri * 8;
    const T r0 = geom[6], r1 = geom[7];
    const bool still = (rec.flags & 1) != 0;
    const bool frozen = (rec.flags & 2) != 0;
    const bool crossing = (rec.flags & 4) != 0;

    // Crossing-time implicit derivative on log_det:
    // moment_s contributes 2 * (m_s - m_{s+1}) * (c_edge . dx'_s) / slope_s
    if (crossing && rec.slope > eps && gl != T(0)) {
        const int e = (int)rec.edge;
        const T factor = (T(2) * (rec.m - m_next) * gl) / rec.slope;
        lam[0] += factor * geom[2 * e];
        lam[1] += factor * geom[2 * e + 1];
    }

    const T d0 = rec.x0 - r0, d1 = rec.x1 - r1;
    const T v0 = still ? T(0) : (u0 + a00 * d0 + a01 * d1);
    const T v1 = still ? T(0) : (u1 + a10 * d0 + a11 * d1);
    const T m = rec.m;
    const T d = T(0.5) * (a00 - a11);
    const T delta = d * d + a01 * a10;
    const T det = a00 * a11 - a01 * a10;
    const T w0 = still ? T(0) : (d * v0 + a01 * v1);
    const T w1 = still ? T(0) : (a10 * v0 - d * v1);

    T ec, es, ic, is_, jc = T(0), js = T(0), ks = T(0);
    if (need_table) {
        tri_pair_with_derivs(m, delta, det, rec.time, &ec, &es, &ic, &is_, &jc, &js, &ks);
    } else {
        tri_pair(m, delta, det, rec.time, &ec, &es, &ic, &is_);
    }

    if (is_last && !frozen) {
        *d_t += lam[0] * (ec * v0 + es * w0) + lam[1] * (ec * v1 + es * w1) + T(2) * m * gl;
    }

    if (need_table) {
        const T gu0 = (ic + is_ * d) * lam[0] + (is_ * a10) * lam[1];
        const T gu1 = (is_ * a01) * lam[0] + (ic - is_ * d) * lam[1];
        const T g_ic = lam[0] * v0 + lam[1] * v1;
        const T g_is = lam[0] * w0 + lam[1] * w1;
        const T g_m = g_ic * jc + g_is * js + T(2) * rec.time * gl;
        const T g_delta = g_ic * (T(0.5) * js) + g_is * ks;
        const T g_d = is_ * (lam[0] * v0 - lam[1] * v1) + T(2) * d * g_delta;
        T d_row[6];
        d_row[0] = gu0 * d0 + T(0.5) * (g_m + g_d);
        d_row[1] = gu0 * d1 + is_ * lam[0] * v1 + a10 * g_delta;
        d_row[2] = gu1 * d0 + is_ * lam[1] * v0 + a01 * g_delta;
        d_row[3] = gu1 * d1 + T(0.5) * (g_m - g_d);
        d_row[4] = gu0;
        d_row[5] = gu1;
        add_table(tri, d_row);
    }

    const T l0 = (ec + es * d) * lam[0] + (es * a10) * lam[1];
    const T l1 = (es * a01) * lam[0] + (ec - es * d) * lam[1];
    lam[0] = l0;
    lam[1] = l1;
}

// Replay a chunk of `count` (<= TRI_BUF) pieces starting from `base`, and process them in reverse.
template <typename T, typename AddTable>
DW_TRI_DEVICE_FN void tri_replay_chunk(
    const TriMesh<T>& mesh, const TriState<T>& base, const int count, const int chunk_start, const int total_pieces,
    const T gl, T* lam, T* m_next, const bool need_table, const AddTable& add_table, T* d_t) {
    TriPiece<T> buf[TRI_BUF];
    TriState<T> st = base;
    for (int i = 0; i < count; ++i) {
        tri_step(mesh, &st, (T*)nullptr, &buf[i]);
    }
    for (int i = count - 1; i >= 0; --i) {
        const bool is_last = (chunk_start + i == total_pieces - 1);
        tri_piece_back(mesh, buf[i], *m_next, is_last, gl, lam, need_table, add_table, d_t);
        *m_next = buf[i].m;
    }
}

// Exact adjoint of one point's trajectory with O(1) stack memory:
//   - S <= TRI_BUF (16): single forward pass, zero recomputation
//   - 16 < S <= 256: 2-level checkpointing (16 checkpoints)
//   - S > 256: 3-level checkpointing (handles arbitrary S cleanly with no heap allocation)
template <typename T, typename AddTable>
DW_TRI_DEVICE_FN void tri_back_point(
    const TriMesh<T>& mesh, const T sx0, const T sx1, const T t_abs, const int max_crossings,
    const T gy0, const T gy1, const T gl, T* out_dx, T* out_dt, const bool need_table, const AddTable& add_table) {
    TriState<T> init;
    init.x0 = sx0;
    init.x1 = sx1;
    init.left = t_abs;
    init.tri = (int32_t)locate_tri(sx0, sx1, mesh.n0, mesh.n1);
    init.entry = -1;
    init.flat = -1;
    init.stalled = 0;
    init.bounced = 0;

    TriPiece<T> pieces[TRI_BUF];
    TriState<T> st = init;
    int total = 0;
    for (int iter = 0; iter <= max_crossings; ++iter) {
        TriPiece<T> rec;
        const bool ended = tri_step(mesh, &st, (T*)nullptr, &rec);
        if (total < TRI_BUF) pieces[total] = rec;
        ++total;
        if (ended) break;
    }

    // Clamp gradient at the end of the trajectory (matches `torch.where(inside, y.clamp(0, 1), y)`,
    // which zeroes the gradient at the endpoints <= 0 and >= 1 as well)
    T lam[2] = {gy0, gy1};
    const bool inside = (sx0 >= T(0)) && (sx0 <= T(1)) && (sx1 >= T(0)) && (sx1 <= T(1));
    if (inside) {
        if (st.x0 <= T(0) || st.x0 >= T(1)) lam[0] = T(0);
        if (st.x1 <= T(0) || st.x1 >= T(1)) lam[1] = T(0);
    }

    T d_t = T(0);
    T m_next = T(0);

    if (total <= TRI_BUF) {
        for (int i = total - 1; i >= 0; --i) {
            tri_piece_back(mesh, pieces[i], m_next, i == total - 1, gl, lam, need_table, add_table, &d_t);
            m_next = pieces[i].m;
        }
    } else {
        // Level 1: up to TRI_BUF coarse checkpoints covering [0, total)
        TriState<T> coarse[TRI_BUF];
        const int stride1 = (total + TRI_BUF - 1) / TRI_BUF;
        const int n_coarse = (total + stride1 - 1) / stride1;
        st = init;
        for (int g = 0; g < n_coarse; ++g) {
            coarse[g] = st;
            if (g + 1 < n_coarse) {
                for (int s = 0; s < stride1; ++s) tri_step(mesh, &st, (T*)nullptr, (TriPiece<T>*)nullptr);
            }
        }
        for (int g = n_coarse - 1; g >= 0; --g) {
            const int g_start = g * stride1;
            const int g_len = (g + 1 < n_coarse) ? stride1 : (total - g_start);
            if (g_len <= TRI_BUF) {
                tri_replay_chunk(mesh, coarse[g], g_len, g_start, total, gl, lam, &m_next, need_table, add_table, &d_t);
            } else {
                // Level 2: sub-divide coarse block into <= TRI_BUF fine checkpoints
                TriState<T> fine[TRI_BUF];
                const int stride2 = (g_len + TRI_BUF - 1) / TRI_BUF;
                const int n_fine = (g_len + stride2 - 1) / stride2;
                st = coarse[g];
                for (int f = 0; f < n_fine; ++f) {
                    fine[f] = st;
                    if (f + 1 < n_fine) {
                        for (int s = 0; s < stride2; ++s) tri_step(mesh, &st, (T*)nullptr, (TriPiece<T>*)nullptr);
                    }
                }
                for (int f = n_fine - 1; f >= 0; --f) {
                    const int f_start = g_start + f * stride2;
                    int f_len = (f + 1 < n_fine) ? stride2 : (g_start + g_len - f_start);
                    // Handle arbitrary f_len > TRI_BUF by walking chunks of TRI_BUF from fine[f]
                    int rem = f_len;
                    while (rem > 0) {
                        const int c_len = rem > TRI_BUF ? TRI_BUF : rem;
                        const int offset = rem - c_len;
                        TriState<T> sub = fine[f];
                        for (int s = 0; s < offset; ++s) tri_step(mesh, &sub, (T*)nullptr, (TriPiece<T>*)nullptr);
                        tri_replay_chunk(mesh, sub, c_len, f_start + offset, total, gl, lam, &m_next, need_table, add_table, &d_t);
                        rem -= c_len;
                    }
                }
            }
        }
    }

    if (out_dx != nullptr) {
        out_dx[0] = lam[0];
        out_dx[1] = lam[1];
    }
    *out_dt = d_t;
}

}  // namespace diffwarp
