// CPU-specialized table building, scalar kernels (float64 & non-ARM64), and 4-wide ARM64 NEON
// float32 monotone-run & block-coherent leaf kernels for `cpa_flow(gradient="kernel")`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "point.h"
#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
#include "neon_math.h"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DW_NOINLINE __attribute__((noinline))
#else
#define DW_NOINLINE
#endif

namespace diffwarp {

// Per-map CPU field using compact int32 stop indices and precomputed per-cell stay tables.
template <typename T>
struct CpuField {
    const T* V;
    const T* slope;
    const T* Q;
    const T* W;                 // nullptr when log_derivative == false
    const T* verts;
    const int32_t* stop_left;
    const int32_t* stop_right;
    const T* phi_stay;          // phi1(clamp(slope[c] * t))
    const T* growth_stay;       // exp(clamp(slope[c] * t))       (backward only)
    const T* psi_stay;          // psi(clamp(slope[c] * t))       (backward only)
    const T* x_thresh_r;        // x < x_thresh_r[c] && v > 0 => guaranteed !leaves
    const T* x_thresh_l;        // x > x_thresh_l[c] && v < 0 => guaranteed !leaves
    int nc;
    bool uniform;
    T xmin, width, inv_width;
    T t;
    bool contained;
};

struct AlignedScratch {
    std::vector<uint8_t> buf;

    uint8_t* reserve(const size_t bytes) {
        const size_t need = bytes + 64;
        if (buf.size() < need) buf.resize(need);
        uintptr_t p = reinterpret_cast<uintptr_t>(buf.data());
        uintptr_t aligned = (p + 63u) & ~uintptr_t(63u);
        return reinterpret_cast<uint8_t*>(aligned);
    }
};

inline AlignedScratch& cpu_table_scratch() {
    thread_local AlignedScratch s;
    return s;
}

template <typename T>
struct CpuTables {
    const T* V;
    const T* verts;
    const T* t_ptr;
    T t_scalar;
    bool t_is_scalar;
    int64_t verts_rows;
    int64_t t_rows;
    int nc;
    bool uniform;
    T xmin, width, inv_width;
    bool contained;
    bool has_W;
    bool for_backward;

    T* slope;
    T* Q;
    T* W;
    int32_t* stop_left;
    int32_t* stop_right;
    T* phi_stay;
    T* growth_stay;
    T* psi_stay;
    T* x_thresh_r;
    T* x_thresh_l;
    T* uniform_verts;

    const T* verts_of(const int64_t b) const {
        return verts + (verts_rows == 1 ? 0 : b * (nc + 1));
    }
    T time_of(const int64_t b) const {
        return t_is_scalar ? t_scalar : t_ptr[t_rows == 1 ? 0 : b];
    }
    CpuField<T> field_of(const int64_t b) const {
        const int64_t n1 = nc + 1;
        CpuField<T> f;
        f.V = V + b * n1;
        f.slope = slope + b * nc;
        f.Q = Q + b * n1;
        f.W = has_W ? (W + b * n1) : nullptr;
        f.verts = verts_of(b);
        f.stop_left = stop_left + b * n1;
        f.stop_right = stop_right + b * n1;
        f.phi_stay = phi_stay + b * nc;
        f.growth_stay = for_backward ? (growth_stay + b * nc) : nullptr;
        f.psi_stay = for_backward ? (psi_stay + b * nc) : nullptr;
        f.x_thresh_r = x_thresh_r + b * nc;
        f.x_thresh_l = x_thresh_l + b * nc;
        f.nc = nc;
        f.uniform = uniform;
        f.xmin = xmin;
        f.width = width;
        f.inv_width = inv_width;
        f.t = time_of(b);
        f.contained = contained;
        return f;
    }
};

template <typename T>
CpuTables<T> alloc_cpu_tables(
    const int64_t n_batch, const int nc, const T* V, const T* verts_in, const int64_t verts_rows_in,
    const T* t_ptr, const int64_t t_rows, const bool t_is_scalar, const T t_scalar,
    const bool uniform, const double xmin_d, const double width_d, const bool contained,
    const bool need_W, const bool for_backward) {
    const int64_t n1 = nc + 1;
    const bool synth_verts = uniform && (verts_in == nullptr);
    auto align64 = [](size_t x) { return (x + 63u) & ~size_t(63u); };

    size_t off = 0;
    const size_t o_slope  = off; off += align64(size_t(n_batch * nc) * sizeof(T));
    const size_t o_Q      = off; off += align64(size_t(n_batch * n1) * sizeof(T));
    const size_t o_W      = off; if (need_W) off += align64(size_t(n_batch * n1) * sizeof(T));
    const size_t o_sl     = off; off += align64(size_t(n_batch * n1) * sizeof(int32_t));
    const size_t o_sr     = off; off += align64(size_t(n_batch * n1) * sizeof(int32_t));
    const size_t o_phi    = off; off += align64(size_t(n_batch * nc) * sizeof(T));
    const size_t o_xr     = off; off += align64(size_t(n_batch * nc) * sizeof(T));
    const size_t o_xl     = off; off += align64(size_t(n_batch * nc) * sizeof(T));
    const size_t o_growth = off; if (for_backward) off += align64(size_t(n_batch * nc) * sizeof(T));
    const size_t o_psi    = off; if (for_backward) off += align64(size_t(n_batch * nc) * sizeof(T));
    const size_t o_verts  = off; if (synth_verts)  off += align64(size_t(n1) * sizeof(T));

    uint8_t* base = cpu_table_scratch().reserve(off);

    CpuTables<T> s;
    s.V = V;
    s.t_ptr = t_ptr;
    s.t_rows = t_rows;
    s.t_is_scalar = t_is_scalar;
    s.t_scalar = t_scalar;
    s.nc = nc;
    s.uniform = uniform;
    s.xmin = (T)xmin_d;
    s.width = (T)width_d;
    s.inv_width = uniform ? (T)(1.0 / width_d) : T(0);
    s.contained = contained;
    s.has_W = need_W;
    s.for_backward = for_backward;

    s.slope       = reinterpret_cast<T*>(base + o_slope);
    s.Q           = reinterpret_cast<T*>(base + o_Q);
    s.W           = need_W ? reinterpret_cast<T*>(base + o_W) : nullptr;
    s.stop_left   = reinterpret_cast<int32_t*>(base + o_sl);
    s.stop_right  = reinterpret_cast<int32_t*>(base + o_sr);
    s.phi_stay    = reinterpret_cast<T*>(base + o_phi);
    s.x_thresh_r  = reinterpret_cast<T*>(base + o_xr);
    s.x_thresh_l  = reinterpret_cast<T*>(base + o_xl);
    s.growth_stay = for_backward ? reinterpret_cast<T*>(base + o_growth) : nullptr;
    s.psi_stay    = for_backward ? reinterpret_cast<T*>(base + o_psi) : nullptr;
    s.uniform_verts = synth_verts ? reinterpret_cast<T*>(base + o_verts) : nullptr;

    if (synth_verts) {
        const T step = (T)width_d;
        const T xmax = (T)(xmin_d + width_d * double(nc));
        const int half = (nc + 1) / 2;
        s.uniform_verts[0] = (T)xmin_d;
        for (int k = 1; k < nc; ++k) {
            s.uniform_verts[k] = (k < half) ? ((T)xmin_d + step * (T)k) : (xmax - step * (T)(nc - k));
        }
        s.uniform_verts[nc] = xmax;
        s.verts = s.uniform_verts;
        s.verts_rows = 1;
    } else {
        s.verts = verts_in;
        s.verts_rows = verts_rows_in;
    }
    return s;
}

template <typename T>
inline void fill_cpu_tables_row(const CpuTables<T>& s, const int64_t b) {
    const int nc = s.nc;
    const int64_t n1 = nc + 1;
    const T* V = s.V + b * n1;
    const T* verts = s.verts_of(b);
    const T t = s.time_of(b);
    T* slope = s.slope + b * nc;
    T* Q = s.Q + b * n1;
    T* W = s.has_W ? (s.W + b * n1) : nullptr;
    int32_t* stop_left = s.stop_left + b * n1;
    int32_t* stop_right = s.stop_right + b * n1;
    T* phi_stay = s.phi_stay + b * nc;
    T* x_thresh_r = s.x_thresh_r + b * nc;
    T* x_thresh_l = s.x_thresh_l + b * nc;
    T* growth_stay = s.for_backward ? (s.growth_stay + b * nc) : nullptr;
    T* psi_stay = s.for_backward ? (s.psi_stay + b * nc) : nullptr;

    const T inf = std::numeric_limits<T>::infinity();
    const T margin_scale = sizeof(T) == 4 ? T(1e-3) : T(1e-9);
    const T max_exp = max_exponent<T>();

    Q[0] = T(0);
    if (W) W[0] = T(0);
    stop_left[0] = -1;
    int32_t first = 0;

    for (int c = 0; c < nc; ++c) {
        const T h = s.uniform ? s.width : (verts[c + 1] - verts[c]);
        const Cell<T> k = cell(V, h, t, c, nc);
        const T a = k.slope;
        slope[c] = a;
        Q[c + 1] = Q[c] + k.time;
        if (W) W[c + 1] = W[c] + a * k.time;
        if (!k.crossable) first = c + 1;
        stop_left[c + 1] = first - 1;
        stop_right[c] = k.crossable ? 1 : 0;

        const T z_stay = clamp_exponent(a * t);
        if (s.for_backward) {
            const T g = m_exp(z_stay);
            T ph, ps;
            phi1_and_psi(z_stay, &g, &ph, &ps);
            growth_stay[c] = g;
            phi_stay[c] = ph;
            psi_stay[c] = ps;
        } else {
            phi_stay[c] = phi1(z_stay);
        }

        const T neg_at = -a * t;
        const bool neg_ok = neg_at < max_exp;
        const T phi_neg = neg_ok ? phi1(neg_at) : T(0);

        if (c == nc - 1 || V[c + 1] <= T(0)) {
            x_thresh_r[c] = inf;
        } else if (neg_ok) {
            const T dx_max = V[c + 1] * t * phi_neg;
            const T margin = margin_scale * (dx_max + h);
            const T thr = verts[c + 1] - dx_max - margin;
            x_thresh_r[c] = std::isfinite(thr) ? thr : -inf;
        } else {
            x_thresh_r[c] = -inf;
        }

        if (c == 0 || V[c] >= T(0)) {
            x_thresh_l[c] = -inf;
        } else if (neg_ok) {
            const T dx_max = (-V[c]) * t * phi_neg;
            const T margin = margin_scale * (dx_max + h);
            const T thr = verts[c] + dx_max + margin;
            x_thresh_l[c] = std::isfinite(thr) ? thr : inf;
        } else {
            x_thresh_l[c] = inf;
        }
    }
    stop_right[nc] = nc;
    for (int c = nc - 1; c >= 0; --c) {
        stop_right[c] = stop_right[c] != 0 ? stop_right[c + 1] : c;
    }
}

template <typename T>
inline int cell_of_cpu(const T x, const CpuField<T>& f) {
    const int nc = f.nc;
    if (f.uniform) {
        const T q = m_floor((x - f.xmin) / f.width);
        if (!(q > T(0))) return 0;  // handles q <= 0 and NaN without UB
        return q >= T(nc - 1) ? nc - 1 : (int)q;
    }
    const int c = count_not_above(f.verts, nc + 1, x) - 1;
    return c < 0 ? 0 : (c > nc - 1 ? nc - 1 : c);
}

template <typename T>
inline T cell_width_cpu(const int c, const CpuField<T>& f) {
    return f.uniform ? f.width : (f.verts[c + 1] - f.verts[c]);
}

template <typename T>
inline bool held_low_cpu(const T x, const T y, const CpuField<T>& f) {
    return f.V[0] >= T(0) && x >= f.verts[0] && y < f.verts[0];
}
template <typename T>
inline bool held_high_cpu(const T x, const T y, const CpuField<T>& f) {
    return f.V[f.nc] <= T(0) && x <= f.verts[f.nc] && y > f.verts[f.nc];
}

// ---- Optimized scalar point functions (float64, non-ARM64, and NEON boundary points) ----

template <typename T, bool LOG_D>
inline T flow_point_cpu(const T x, const CpuField<T>& f, int& last_m, T* out_log) {
    const int nc = f.nc;
    const int c = cell_of_cpu(x, f);
    const T a = f.slope[c];
    const T from_left = x - f.verts[c], from_right = x - f.verts[c + 1];
    const T v = from_left <= -from_right ? (f.V[c] + a * from_left) : (f.V[c + 1] + a * from_right);

    const bool stay_guaranteed =
        (v == T(0)) || (v > T(0) ? (x < f.x_thresh_r[c]) : (x > f.x_thresh_l[c]));

    T y;
    if (stay_guaranteed) {
        y = x + (v * f.t) * f.phi_stay[c];
        if (LOG_D) *out_log = a * f.t;
    } else {
        const bool right = v > T(0);
        const int k_ahead = c + (right ? 1 : 0);
        const T dx = f.verts[k_ahead] - x;
        bool can = (f.V[k_ahead] * v > T(0)) && (right ? c < nc - 1 : c > 0);
        const T vs = can ? v : T(1);
        const T dx_div_v = dx / vs;
        const T u = a * dx_div_v;
        can = can && (u > T(-1));
        const T tau = dx_div_v * lam(can ? u : T(0));
        const bool leaves = can && (tau <= f.t);
        if (!leaves) {
            y = x + (v * f.t) * f.phi_stay[c];
            if (LOG_D) *out_log = a * f.t;
        } else {
            const T spare = f.t - tau;
            const T Q_ahead = f.Q[k_ahead];
            const T clock = right ? (Q_ahead + spare) : (Q_ahead - spare);
            const int lowest = right ? c + 1 : f.stop_left[c];
            const int highest = right ? f.stop_right[c + 1 < nc ? c + 1 : nc] : c - 1;
            int m = last_m;
            if (!(m >= lowest && m <= highest &&
                  (m == lowest || f.Q[m] <= clock) &&
                  (m == highest || clock < f.Q[m + 1]))) {
                m = search_m(f.Q, clock, lowest, highest);
                last_m = m;
            }
            const int k_entry = m + (right ? 0 : 1);
            const T Q_entry = f.Q[k_entry];
            T since_entry = right ? (clock - Q_entry) : (Q_entry - clock);
            if (since_entry < T(0)) since_entry = T(0);
            const T a0 = f.slope[m];
            y = f.verts[k_entry] + f.V[k_entry] * since_entry * phi1(clamp_exponent(a0 * since_entry));
            if (LOG_D) {
                const T crossed = right ? (f.W[k_entry] - f.W[k_ahead]) : (f.W[k_ahead] - f.W[k_entry]);
                *out_log = a * tau + (crossed + a0 * since_entry);
            }
        }
    }
    if (f.contained) {
        if (held_low_cpu(x, y, f)) y = f.verts[0];
        if (held_high_cpu(x, y, f)) y = f.verts[nc];
    }
    return y;
}

template <typename T, bool HAS_GY, bool HAS_GL, bool NEED_X>
inline void grad_point_cpu(
    const T x, const CpuField<T>& f, T gy, const T gl, int& last_m,
    T* dV_b, T* ends_b, double& weight_acc, T* out_dx) {
    const int nc = f.nc;
    const int c = cell_of_cpu(x, f);
    const T a = f.slope[c];
    const T from_l = x - f.verts[c], from_r = x - f.verts[c + 1];
    const T v = from_l <= -from_r ? (f.V[c] + a * from_l) : (f.V[c + 1] + a * from_r);
    const T h_own = cell_width_cpu(c, f);

    const bool stay_guaranteed =
        (v == T(0)) || (v > T(0) ? (x < f.x_thresh_r[c]) : (x > f.x_thresh_l[c]));

    bool leaves = false;
    bool right = v > T(0);
    int k_ahead = c + (right ? 1 : 0);
    T dx = T(0), dx_div_v = T(0), u = T(0), tau = T(0);
    if (!stay_guaranteed) {
        dx = f.verts[k_ahead] - x;
        bool can = (f.V[k_ahead] * v > T(0)) && (right ? c < nc - 1 : c > 0);
        const T vs = can ? v : T(1);
        dx_div_v = dx / vs;
        u = a * dx_div_v;
        can = can && (u > T(-1));
        tau = dx_div_v * lam(can ? u : T(0));
        leaves = can && (tau <= f.t);
    }

    if (!leaves) {
        const T growth = f.growth_stay[c];
        const T phi_last = f.phi_stay[c];
        const T psi_last = f.psi_stay[c];
        const T v_end = v * growth;
        if (HAS_GY && f.contained) {
            const T y = x + (v * f.t) * phi_last;
            if (held_low_cpu(x, y, f) || held_high_cpu(x, y, f)) gy = T(0);
        }
        const T gy_val = HAS_GY ? gy : T(0);
        const T weight = HAS_GL ? (gy_val * v_end + gl * a) : (gy_val * v_end);
        const T flat = f.t * phi_last;
        const T tilt = (v / h_own) * f.t * f.t * psi_last;
        const T fl = from_l / h_own, fr = (f.verts[c + 1] - x) / h_own;
        T to_left = gy_val * (fr * flat - tilt);
        T to_right = gy_val * (fl * flat + tilt);
        if (HAS_GL) {
            const T stays = gl * f.t / h_own;
            to_left -= stays;
            to_right += stays;
        }
        dV_b[c]     += to_left;
        dV_b[c + 1] += to_right;
        weight_acc  += (double)weight;
        if (NEED_X) *out_dx = gy_val * growth;
        return;
    }

    const T spare = f.t - tau;
    const T Q_ahead = f.Q[k_ahead];
    const T clock = right ? (Q_ahead + spare) : (Q_ahead - spare);
    const int lowest = right ? c + 1 : f.stop_left[c];
    const int highest = right ? f.stop_right[c + 1 < nc ? c + 1 : nc] : c - 1;
    int m = last_m;
    if (!(m >= lowest && m <= highest &&
          (m == lowest || f.Q[m] <= clock) &&
          (m == highest || clock < f.Q[m + 1]))) {
        m = search_m(f.Q, clock, lowest, highest);
        last_m = m;
    }
    const int k_entry = m + (right ? 0 : 1);
    const T Q_entry = f.Q[k_entry];
    T since_entry = right ? (clock - Q_entry) : (Q_entry - clock);
    if (since_entry < T(0)) since_entry = T(0);
    const T x0 = f.verts[k_entry];
    const T v0 = f.V[k_entry];
    const T a0 = f.slope[m];
    const T h_last = cell_width_cpu(m, f);

    const T z_last = clamp_exponent(a0 * since_entry);
    const T growth = m_exp(z_last);
    const T v_end = v0 * growth;
    T phi_last, psi_last;
    phi1_and_psi(z_last, &growth, &phi_last, &psi_last);
    if (HAS_GY && f.contained) {
        const T y = x0 + v0 * since_entry * phi_last;
        if (held_low_cpu(x, y, f) || held_high_cpu(x, y, f)) gy = T(0);
    }
    const T gy_val = HAS_GY ? gy : T(0);
    const T weight = HAS_GL ? (gy_val * v_end + gl * a0) : (gy_val * v_end);

    T flat_own, tilt_own;
    if (a * tau <= max_exponent<T>()) {
        flat_own = dx_div_v;
        tilt_own = (dx / h_own) * dx_div_v * gamma(u);
    } else {
        T phi_o, psi_o;
        phi1_and_psi(max_exponent<T>(), (const T*)nullptr, &phi_o, &psi_o);
        flat_own = tau * phi_o;
        tilt_own = (v / h_own) * tau * tau * psi_o;
    }
    const T fl = from_l / h_own, fr = (f.verts[c + 1] - x) / h_own;
    const T carried = weight / f.V[k_ahead];
    T own_l = carried * (fr * flat_own - tilt_own);
    T own_r = carried * (fl * flat_own + tilt_own);
    if (HAS_GL) {
        const T there = gl / v;
        own_l -= there * fr;
        own_r -= there * fl;
    }
    dV_b[c]     += own_l;
    dV_b[c + 1] += own_r;

    const T flat_last = since_entry * phi_last;
    const T tilt_last = (v0 / h_last) * since_entry * since_entry * psi_last;
    T last_l = gy_val * ((right ? flat_last : T(0)) - tilt_last);
    T last_r = gy_val * ((right ? T(0) : flat_last) + tilt_last);
    if (HAS_GL) {
        const T entry = gl / v0;
        const T stays = gl * since_entry / h_last;
        last_l += (right ? entry : T(0)) - stays;
        last_r += (right ? T(0) : entry) + stays;
    }
    dV_b[m]     += last_l;
    dV_b[m + 1] += last_r;

    const T thr = right ? weight : -weight;
    ends_b[right ? c + 1 : m + 1] += thr;
    ends_b[right ? m : c]         -= thr;
    weight_acc += (double)weight;
    if (NEED_X) {
        T dx_out = gy_val * (v_end / v);
        if (HAS_GL) dx_out += gl * (a0 - a) / v;
        *out_dx = dx_out;
    }
}

template <typename T, bool LOG_D>
inline void flow_row_scalar(
    const T* x_row, const int64_t start, const int64_t stop, const CpuField<T>& f, T* out_y, T* out_log) {
    int last_m = 0;
    for (int64_t i = start; i < stop; ++i) {
        out_y[i] = flow_point_cpu<T, LOG_D>(x_row[i], f, last_m, LOG_D ? (out_log + i) : nullptr);
    }
}

template <typename T, bool HAS_GY, bool HAS_GL, bool NEED_X>
inline void gradients_row_scalar(
    const T* x_row, const T* gy_row, const T* gl_row, const int64_t start, const int64_t stop,
    const CpuField<T>& f, T* dV_b, T* ends_b, double& weight_acc, T* dx_row) {
    int last_m = 0;
    for (int64_t i = start; i < stop; ++i) {
        grad_point_cpu<T, HAS_GY, HAS_GL, NEED_X>(
            x_row[i], f, HAS_GY ? gy_row[i] : T(0), HAS_GL ? gl_row[i] : T(0),
            last_m, dV_b, ends_b, weight_acc, NEED_X ? (dx_row + i) : nullptr);
    }
}

// ================================================================================================
// ARM64 NEON 4-wide float32 monotone-run leaf kernels (ZERO spills, ZERO vdivq_f32 in hot path!)
// ================================================================================================
#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)

// O(n) NEON check: returns true iff p[0..n-1] is non-decreasing. Exits in ~2 ns on unsorted arrays,
// ~3 us for 125,000 sorted floats! A NaN makes the row unsorted (every comparison with it is
// false), so such rows go through the per-point path, which handles each point on its own.
inline bool is_nondecreasing_f32(const float* p, const int64_t n) {
    if (n <= 1) return true;
    int64_t i = 0;
    for (; i + 17 <= n; i += 16) {
        // lanes where p[i] <= p[i + 1] holds; any lane where it fails (including NaN) is unsorted
        uint32x4_t b0 = vcleq_f32(vld1q_f32(p + i),      vld1q_f32(p + i + 1));
        uint32x4_t b1 = vcleq_f32(vld1q_f32(p + i + 4),  vld1q_f32(p + i + 5));
        uint32x4_t b2 = vcleq_f32(vld1q_f32(p + i + 8),  vld1q_f32(p + i + 9));
        uint32x4_t b3 = vcleq_f32(vld1q_f32(p + i + 12), vld1q_f32(p + i + 13));
        if (vminvq_u32(vandq_u32(vandq_u32(b0, b1), vandq_u32(b2, b3))) == 0) return false;
    }
    for (; i + 1 < n; ++i) {
        if (!(p[i] <= p[i + 1])) return false;
    }
    return true;
}

// Pure leaf loop: ALL n points are guaranteed to STAY in cell c (handles any n >= 0!).
template <bool LOG_D>
DW_NOINLINE void flow_leaf_stay_f32(
    const float* __restrict__ xp, const int64_t n,
    const float xc, const float xc1, const float vc, const float vc1, const float a,
    const float t_val, const float phi_stay, const bool check_low, const bool check_high,
    const bool interior, const float x_lo, const float x_hi,
    float* __restrict__ yp, float* __restrict__ lp) {
    const float32x4_t vxc  = vdupq_n_f32(xc);
    const float32x4_t vxc1 = vdupq_n_f32(xc1);
    const float32x4_t vvc  = vdupq_n_f32(vc);
    const float32x4_t vvc1 = vdupq_n_f32(vc1);
    const float32x4_t va   = vdupq_n_f32(a);
    const float32x4_t vt   = vdupq_n_f32(t_val);
    const float32x4_t vphi = vdupq_n_f32(phi_stay);
    const float32x4_t vxlo = vdupq_n_f32(x_lo);
    const float32x4_t vxhi = vdupq_n_f32(x_hi);
    const float32x4_t vld  = vdupq_n_f32(a * t_val);

    int64_t k = 0;
    if (interior || (!check_low && !check_high)) {
        for (; k + 4 <= n; k += 4) {
            const float32x4_t xv = vld1q_f32(xp + k);
            const float32x4_t fl = vsubq_f32(xv, vxc);
            const float32x4_t fr = vsubq_f32(xv, vxc1);
            const float32x4_t vv = vbslq_f32(
                vcleq_f32(fl, vnegq_f32(fr)),
                vaddq_f32(vvc, vmulq_f32(va, fl)),
                vaddq_f32(vvc1, vmulq_f32(va, fr)));
            float32x4_t yv = vaddq_f32(xv, vmulq_f32(vmulq_f32(vv, vt), vphi));
            if (check_low)  yv = vmaxq_f32(yv, vxlo);
            if (check_high) yv = vminq_f32(yv, vxhi);
            vst1q_f32(yp + k, yv);
            if (LOG_D) vst1q_f32(lp + k, vld);
        }
    } else {
        for (; k + 4 <= n; k += 4) {
            const float32x4_t xv = vld1q_f32(xp + k);
            const float32x4_t fl = vsubq_f32(xv, vxc);
            const float32x4_t fr = vsubq_f32(xv, vxc1);
            const float32x4_t vv = vbslq_f32(
                vcleq_f32(fl, vnegq_f32(fr)),
                vaddq_f32(vvc, vmulq_f32(va, fl)),
                vaddq_f32(vvc1, vmulq_f32(va, fr)));
            float32x4_t yv = vaddq_f32(xv, vmulq_f32(vmulq_f32(vv, vt), vphi));
            if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
            if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
            vst1q_f32(yp + k, yv);
            if (LOG_D) vst1q_f32(lp + k, vld);
        }
    }
    for (; k < n; ++k) {
        const float x = xp[k];
        const float fl = x - xc, fr = x - xc1;
        const float v = (fl <= -fr) ? (vc + a * fl) : (vc1 + a * fr);
        float y = x + (v * t_val) * phi_stay;
        if (check_low && x >= x_lo && y < x_lo) y = x_lo;
        if (check_high && x <= x_hi && y > x_hi) y = x_hi;
        yp[k] = y;
        if (LOG_D) lp[k] = a * t_val;
    }
}

// Ultra-tight fused single-pass leaf for L1-tight (|nw| < 0.18, deg-6 Taylor < 0.22 ULP) + E2:
// ZERO spills, ZERO in-loop dup.4s, ZERO divisions!
DW_NOINLINE void flow_leaf_fused_L1tE2_f32(
    const float* __restrict__ xp, const int64_t n,
    const float x_ahead, const float neg_cw, const float inv_Vah,
    const float a0_Ct, const float a0, const float x0, const float v0_da0,
    float* __restrict__ yp) {
    const float32x4_t one      = vdupq_n_f32(1.0f);
    const float32x4_t vx_ah    = vdupq_n_f32(x_ahead);
    const float32x4_t vneg_cw  = vdupq_n_f32(neg_cw);
    const float32x4_t vinv_Vah = vdupq_n_f32(inv_Vah);
    const float32x4_t va0_Ct   = vdupq_n_f32(a0_Ct);
    const float32x4_t va0      = vdupq_n_f32(a0);
    const float32x4_t vx0      = vdupq_n_f32(x0);
    const float32x4_t vv0_da0  = vdupq_n_f32(v0_da0);

    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t xv = vld1q_f32(xp + k);
        const float32x4_t dx = vsubq_f32(vx_ah, xv);
        const float32x4_t f  = vmulq_f32(vneg_cw, dx);
        const float32x4_t f2 = vmulq_f32(f, f);
        const float32x4_t f4 = vmulq_f32(f2, f2);
        // -1/2 + f*(1/3 + f*(-1/4 + f*(1/5 + f*(-1/6 + f*(1/7 - f/8)))))
        const float32x4_t c01 = vfmaq_f32(vdupq_n_f32(-0.5f),          f, vdupq_n_f32( 1.0f / 3.0f));
        const float32x4_t c23 = vfmaq_f32(vdupq_n_f32(-0.25f),         f, vdupq_n_f32( 0.2f));
        const float32x4_t c45 = vfmaq_f32(vdupq_n_f32(-1.0f / 6.0f),   f, vdupq_n_f32( 1.0f / 7.0f));
        const float32x4_t q   = vfmaq_f32(vfmaq_f32(c01, f2, c23), f4, vfmaq_f32(c45, f2, vdupq_n_f32(-0.125f)));
        const float32x4_t lam = vfmaq_f32(one, f, q);
        const float32x4_t t0  = vmulq_f32(vmulq_f32(dx, vinv_Vah), lam);
        const float32x4_t z0  = vfmsq_f32(va0_Ct, va0, t0);
        const float32x4_t em1 = neon::expm1_fast_f32(z0);
        vst1q_f32(yp + k, vaddq_f32(vx0, vmulq_f32(vv0_da0, em1)));
    }
    for (; k < n; ++k) {
        const float dx = x_ahead - xp[k];
        const float t0 = (dx * inv_Vah) * diffwarp::lam(neg_cw * dx);
        yp[k] = x0 + v0_da0 * ::expm1f(a0_Ct - a0 * t0);
    }
}

// Constant-y fill for strongly contracting interior runs (z_hi < -25 => expm1(z0) == -1 exact in f32!)
DW_NOINLINE void flow_leaf_const_f32(const int64_t n, const float val, float* __restrict__ yp) {
    const float32x4_t v = vdupq_n_f32(val);
    int64_t k = 0;
    for (; k + 16 <= n; k += 16) {
        vst1q_f32(yp + k,      v);
        vst1q_f32(yp + k + 4,  v);
        vst1q_f32(yp + k + 8,  v);
        vst1q_f32(yp + k + 12, v);
    }
    for (; k + 4 <= n; k += 4) vst1q_f32(yp + k, v);
    for (; k < n; ++k) yp[k] = val;
}

// Ultra-tight fused single-pass leaf for L2+E2 (!LOG_D, no clamp, se > 0, half-cell affine ratio):
// 6 lines: load -> affine ratio -> log_pos -> fma(z0) -> expm1_fast -> store (1.0x arithmetic floor!)
DW_NOINLINE void flow_leaf_fused_L2E2_f32(
    const float* __restrict__ xp, const int64_t n,
    const float xc_ref, const float r_ref, const float c_w,
    const float a0_Ct, const float a0_div_a, const float x0, const float v0_da0,
    float* __restrict__ yp) {
    const float32x4_t vxc_ref   = vdupq_n_f32(xc_ref);
    const float32x4_t vr_ref    = vdupq_n_f32(r_ref);
    const float32x4_t vc_w      = vdupq_n_f32(c_w);
    const float32x4_t va0_Ct    = vdupq_n_f32(a0_Ct);
    const float32x4_t va0_div_a = vdupq_n_f32(a0_div_a);
    const float32x4_t vx0       = vdupq_n_f32(x0);
    const float32x4_t vv0_da0   = vdupq_n_f32(v0_da0);

    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t xv    = vld1q_f32(xp + k);
        const float32x4_t ratio = vfmaq_f32(vr_ref, vc_w, vsubq_f32(xv, vxc_ref));
        const float32x4_t log_r = neon::log_pos_f32(ratio);
        const float32x4_t z0    = vfmaq_f32(va0_Ct, va0_div_a, log_r);
        const float32x4_t em1   = neon::expm1_fast_f32(z0);
        vst1q_f32(yp + k, vaddq_f32(vx0, vmulq_f32(vv0_da0, em1)));
    }
    for (; k < n; ++k) {
        const float ratio = r_ref + c_w * (xp[k] - xc_ref);
        const float z0 = a0_Ct + a0_div_a * ::logf(ratio);
        yp[k] = x0 + v0_da0 * ::expm1f(z0);
    }
}

// Ultra-tight fused single-pass leaf for L1+E2 (!LOG_D, no clamp, se > 0):
DW_NOINLINE void flow_leaf_fused_L1E2_f32(
    const float* __restrict__ xp, const int64_t n,
    const float x_ahead, const float neg_cw, const float inv_Vah,
    const float a0_Ct, const float a0, const float x0, const float v0_da0,
    float* __restrict__ yp) {
    const float32x4_t one      = vdupq_n_f32(1.0f);
    const float32x4_t vx_ah    = vdupq_n_f32(x_ahead);
    const float32x4_t vneg_cw  = vdupq_n_f32(neg_cw);
    const float32x4_t vinv_Vah = vdupq_n_f32(inv_Vah);
    const float32x4_t va0_Ct   = vdupq_n_f32(a0_Ct);
    const float32x4_t va0      = vdupq_n_f32(a0);
    const float32x4_t vx0      = vdupq_n_f32(x0);
    const float32x4_t vv0_da0  = vdupq_n_f32(v0_da0);

    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t xv  = vld1q_f32(xp + k);
        const float32x4_t dx  = vsubq_f32(vx_ah, xv);
        const float32x4_t nw  = vmulq_f32(vneg_cw, dx);
        const float32x4_t lam = vfmaq_f32(one, nw, neon::log1p_q_poly(nw));
        const float32x4_t t0  = vmulq_f32(vmulq_f32(dx, vinv_Vah), lam);
        const float32x4_t z0  = vfmsq_f32(va0_Ct, va0, t0);
        const float32x4_t em1 = neon::expm1_fast_f32(z0);
        vst1q_f32(yp + k, vaddq_f32(vx0, vmulq_f32(vv0_da0, em1)));
    }
    for (; k < n; ++k) {
        const float dx = x_ahead - xp[k];
        const float nw = neg_cw * dx;
        const float t0 = (dx * inv_Vah) * diffwarp::lam(nw);
        const float z0 = a0_Ct - a0 * t0;
        yp[k] = x0 + v0_da0 * ::expm1f(z0);
    }
}

// Ultra-tight fused single-pass leaf for L1+E1 (!LOG_D, no clamp, se > 0 — pure polynomials!):
DW_NOINLINE void flow_leaf_fused_L1E1_f32(
    const float* __restrict__ xp, const int64_t n,
    const float x_ahead, const float neg_cw, const float inv_Vah,
    const float C_t, const float x0, const float v0, const float a0,
    float* __restrict__ yp) {
    const float32x4_t one      = vdupq_n_f32(1.0f);
    const float32x4_t vx_ah    = vdupq_n_f32(x_ahead);
    const float32x4_t vneg_cw  = vdupq_n_f32(neg_cw);
    const float32x4_t vinv_Vah = vdupq_n_f32(inv_Vah);
    const float32x4_t vCt      = vdupq_n_f32(C_t);
    const float32x4_t vx0      = vdupq_n_f32(x0);
    const float32x4_t vv0      = vdupq_n_f32(v0);
    const float32x4_t va0      = vdupq_n_f32(a0);

    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t xv  = vld1q_f32(xp + k);
        const float32x4_t dx  = vsubq_f32(vx_ah, xv);
        const float32x4_t nw  = vmulq_f32(vneg_cw, dx);
        const float32x4_t lam = vfmaq_f32(one, nw, neon::log1p_q_poly(nw));
        const float32x4_t se  = vsubq_f32(vCt, vmulq_f32(vmulq_f32(dx, vinv_Vah), lam));
        const float32x4_t z0  = vmulq_f32(va0, se);
        const float32x4_t ph  = vfmaq_f32(one, z0, neon::exp_q_poly(z0));
        vst1q_f32(yp + k, vaddq_f32(vx0, vmulq_f32(vmulq_f32(vv0, se), ph)));
    }
    for (; k < n; ++k) {
        const float dx = x_ahead - xp[k];
        const float nw = neg_cw * dx;
        const float se = C_t - (dx * inv_Vah) * diffwarp::lam(nw);
        yp[k] = x0 + (v0 * se) * diffwarp::phi1(a0 * se);
    }
}

// Log-mode selector for a homogeneous (c, m) leaving run:
//   0 = L1 (all neg_w in (-0.29, +0.41): pure polynomial, 15 ops, 0 divs!)
//   1 = L2 (all neg_w <= -0.29 or >= +0.41, normal ratio: plain log_pos_f32, 18 ops, 0 divs!)
//   2 = L3 (straddles small/large boundary with max_w <= 0.5: unified log1p_core, 0 divs!)
// Exp-mode selector for a homogeneous (c, m) leaving run:
//   0 = E1 (all |z0| < 0.34: pure polynomial, 10 ops, 0 divs!)
//   1 = E2 (all z0 <= 79.5, |a0| > 1e-6*|v0|, !exact_end: expm1_fast_f32, 18 ops, 0 divs!)
//   2 = E3 (general disp_f32 / exact_end_phi)
//
// Processes an ENTIRE run of arbitrary length n (e.g. 2,500 points!) in L1 tiles of 256 floats.
// Pass 1 (only log constants) and Pass 2 (only exp constants) each fit cleanly in 32 NEON
// registers with ZERO stack spills and ZERO vdivq_f32!
template <bool LOG_D>
DW_NOINLINE void flow_leaf_leave_run_f32(
    const float* __restrict__ xp, const int64_t n,
    const float xc, const float xc1, const float vc, const float vc1, const float a,
    const float x_ahead, const float V_ahead, const float C_t,
    const float x0, const float v0, const float a0, const float crossed,
    const bool check_low, const bool check_high, const bool interior,
    const float x_lo, const float x_hi, const int log_mode, const int exp_mode, const bool exact_end,
    float* __restrict__ yp, float* __restrict__ lp) {
    constexpr int TILE = 256;
    alignas(64) float se_buf[TILE];
    alignas(64) float tau_buf[TILE];

    const float inv_Vah   = 1.0f / V_ahead;
    const float neg_inv_a = (a != 0.0f) ? (-1.0f / a) : 0.0f;
    const float neg_cw    = -a * inv_Vah;
    const float v0_da0    = (a0 != 0.0f) ? (v0 / a0) : 0.0f;

    for (int64_t base = 0; base < n; base += TILE) {
        const int m_tot = (int)std::min<int64_t>(TILE, n - base);
        const int m4 = m_tot & ~3;
        const float* txp = xp + base;
        float* typ = yp + base;
        float* tlp = LOG_D ? (lp + base) : nullptr;

        if (m4 > 0) {
            // ---- PASS 1: txp -> se_buf (ZERO stack spills, ZERO divisions!) ----
            const float32x4_t zero = vdupq_n_f32(0.0f);
            const float32x4_t vCt  = vdupq_n_f32(C_t);

            if (log_mode == 0) {
                // L1: PURE POLYNOMIAL (15 ops, 0 branches, 0 divs!)
                const float32x4_t one      = vdupq_n_f32(1.0f);
                const float32x4_t vx_ah    = vdupq_n_f32(x_ahead);
                const float32x4_t vneg_cw  = vdupq_n_f32(neg_cw);
                const float32x4_t vinv_Vah = vdupq_n_f32(inv_Vah);
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv  = vld1q_f32(txp + k);
                    const float32x4_t dx  = vsubq_f32(vx_ah, xv);
                    const float32x4_t nw  = vmulq_f32(vneg_cw, dx);
                    const float32x4_t lam = vfmaq_f32(one, nw, neon::log1p_q_poly(nw));
                    const float32x4_t t0  = vmulq_f32(vmulq_f32(dx, vinv_Vah), lam);
                    vst1q_f32(se_buf + k, vmaxq_f32(vsubq_f32(vCt, t0), zero));
                    if (LOG_D) vst1q_f32(tau_buf + k, t0);
                }
            } else if (log_mode == 1) {
                // L2: PLAIN log_pos_f32(v(x) * inv_Vah) (18 ops, 0 divs, 0 spills!)
                const float32x4_t vxc        = vdupq_n_f32(xc);
                const float32x4_t vxc1       = vdupq_n_f32(xc1);
                const float32x4_t vvc        = vdupq_n_f32(vc);
                const float32x4_t vvc1       = vdupq_n_f32(vc1);
                const float32x4_t va         = vdupq_n_f32(a);
                const float32x4_t vinv_Vah   = vdupq_n_f32(inv_Vah);
                const float32x4_t vneg_inv_a = vdupq_n_f32(neg_inv_a);
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv = vld1q_f32(txp + k);
                    const float32x4_t fl = vsubq_f32(xv, vxc);
                    const float32x4_t fr = vsubq_f32(xv, vxc1);
                    const float32x4_t vv = vbslq_f32(
                        vcleq_f32(fl, vnegq_f32(fr)),
                        vaddq_f32(vvc, vmulq_f32(va, fl)),
                        vaddq_f32(vvc1, vmulq_f32(va, fr)));
                    const float32x4_t t0 = vmulq_f32(neon::log_pos_f32(vmulq_f32(vv, vinv_Vah)), vneg_inv_a);
                    vst1q_f32(se_buf + k, vmaxq_f32(vsubq_f32(vCt, t0), zero));
                    if (LOG_D) vst1q_f32(tau_buf + k, t0);
                }
            } else {
                // L3: UNIFIED tau_from_neg_w_f32 (1x loop -> 0 spills, 0 divs!)
                const float32x4_t vx_ah      = vdupq_n_f32(x_ahead);
                const float32x4_t vneg_cw    = vdupq_n_f32(neg_cw);
                const float32x4_t vinv_Vah   = vdupq_n_f32(inv_Vah);
                const float32x4_t vneg_inv_a = vdupq_n_f32(neg_inv_a);
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv = vld1q_f32(txp + k);
                    const float32x4_t dx = vsubq_f32(vx_ah, xv);
                    const float32x4_t nw = vmulq_f32(vneg_cw, dx);
                    const float32x4_t t0 = neon::tau_from_neg_w_f32(dx, nw, vinv_Vah, vneg_inv_a);
                    vst1q_f32(se_buf + k, vmaxq_f32(vsubq_f32(vCt, t0), zero));
                    if (LOG_D) vst1q_f32(tau_buf + k, t0);
                }
            }

            // ---- PASS 2: se_buf -> typ (ZERO stack spills, ZERO divisions!) ----
            const float32x4_t vx0     = vdupq_n_f32(x0);
            const float32x4_t vv0     = vdupq_n_f32(v0);
            const float32x4_t va0     = vdupq_n_f32(a0);
            const float32x4_t vv0_da0 = vdupq_n_f32(v0_da0);
            const float32x4_t vxlo    = vdupq_n_f32(x_lo);
            const float32x4_t vxhi    = vdupq_n_f32(x_hi);
            const float32x4_t va      = vdupq_n_f32(a);
            const float32x4_t vcr     = vdupq_n_f32(crossed);
            const bool simple_c       = interior || (!check_low && !check_high);

            if (exp_mode == 0 && simple_c) {
                // E1: PURE POLYNOMIAL (10 ops, 0 divs!)
                const float32x4_t one = vdupq_n_f32(1.0f);
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t se = vld1q_f32(se_buf + k);
                    const float32x4_t z0 = vmulq_f32(va0, se);
                    const float32x4_t ph = vfmaq_f32(one, z0, neon::exp_q_poly(z0));
                    float32x4_t yv = vaddq_f32(vx0, vmulq_f32(vmulq_f32(vv0, se), ph));
                    if (check_low)  yv = vmaxq_f32(yv, vxlo);
                    if (check_high) yv = vminq_f32(yv, vxhi);
                    vst1q_f32(typ + k, yv);
                    if (LOG_D) {
                        const float32x4_t t0 = vld1q_f32(tau_buf + k);
                        vst1q_f32(tlp + k, vaddq_f32(vmulq_f32(va, t0), vaddq_f32(vcr, z0)));
                    }
                }
            } else if (exp_mode == 1 && simple_c) {
                // E2: FAST UNCLAMPED expm1_fast_f32 (18 ops, 0 divs, 0 spills!)
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t se = vld1q_f32(se_buf + k);
                    const float32x4_t z0 = vmulq_f32(va0, se);
                    float32x4_t yv = vaddq_f32(vx0, vmulq_f32(vv0_da0, neon::expm1_fast_f32(z0)));
                    if (check_low)  yv = vmaxq_f32(yv, vxlo);
                    if (check_high) yv = vminq_f32(yv, vxhi);
                    vst1q_f32(typ + k, yv);
                    if (LOG_D) {
                        const float32x4_t t0 = vld1q_f32(tau_buf + k);
                        vst1q_f32(tlp + k, vaddq_f32(vmulq_f32(va, t0), vaddq_f32(vcr, z0)));
                    }
                }
            } else if (exp_mode == 3) {
                // E4: Strongly contracting end cell (z_hi < -25): expm1(z0) == -1 exact, phi1 = -1/z0 (0 exp!)
                // Preserves bit-for-bit y == x_lo rounding parity with autograd!
                const float32x4_t neg_one = vdupq_n_f32(-1.0f);
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv  = vld1q_f32(txp + k);
                    const float32x4_t se  = vld1q_f32(se_buf + k);
                    const float32x4_t z0  = vmulq_f32(va0, se);
                    const float32x4_t phi = vdivq_f32(neg_one, z0);
                    float32x4_t yv = vaddq_f32(vx0, vmulq_f32(vmulq_f32(vv0, se), phi));
                    if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
                    if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
                    vst1q_f32(typ + k, yv);
                    if (LOG_D) {
                        const float32x4_t t0 = vld1q_f32(tau_buf + k);
                        vst1q_f32(tlp + k, vaddq_f32(vmulq_f32(va, t0), vaddq_f32(vcr, z0)));
                    }
                }
            } else {
                // E3: General disp_f32 / exact end cell
                const float32x4_t vmax_e = vdupq_n_f32(80.0f);
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv = vld1q_f32(txp + k);
                    const float32x4_t se = vld1q_f32(se_buf + k);
                    float32x4_t yv;
                    if (exact_end) {
                        const float32x4_t phi = neon::phi1_f32(vminq_f32(vmulq_f32(va0, se), vmax_e));
                        yv = vaddq_f32(vx0, vmulq_f32(vmulq_f32(vv0, se), phi));
                    } else {
                        yv = vaddq_f32(vx0, neon::disp_f32(se, vv0, va0, vv0_da0));
                    }
                    if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
                    if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
                    vst1q_f32(typ + k, yv);
                    if (LOG_D) {
                        const float32x4_t t0 = vld1q_f32(tau_buf + k);
                        vst1q_f32(tlp + k, vaddq_f32(vmulq_f32(va, t0), vaddq_f32(vcr, vmulq_f32(va0, se))));
                    }
                }
            }
        }

        // Scalar tail (at most 3 points at end of run)
        for (int k = m4; k < m_tot; ++k) {
            const float x = txp[k];
            const float fl = x - xc, fr = x - xc1;
            const float v = (fl <= -fr) ? (vc + a * fl) : (vc1 + a * fr);
            const float dx = x_ahead - x;
            const float ddv = dx / v;
            const float tau = ddv * lam(a * ddv);
            float se = C_t - tau;
            if (se < 0.0f) se = 0.0f;
            float y = x0 + v0 * se * phi1(clamp_exponent(a0 * se));
            if (check_low && x >= x_lo && y < x_lo) y = x_lo;
            if (check_high && x <= x_hi && y > x_hi) y = x_hi;
            typ[k] = y;
            if (LOG_D) tlp[k] = a * tau + crossed + a0 * se;
        }
    }
}

// General 4-wide NEON gather kernel for unsorted random x
// L1-resident cell-bucketed 4-wide NEON forward kernel for UNSORTED points (f32, nc <= 256).
// Buckets each 2048-point (8 KB) tile into its `nc` cells in O(N) time inside L1 cache so every
// cell processes its points with scalar register constants (zero table gathers, zero vdivq_f32 on
// constant-sign cells, zero binary searches when lowest == highest, and L1-local scatter-back).
template <bool LOG_D>
DW_NOINLINE void flow_leaf_bucketed_f32(
    const float* __restrict__ xp, const int64_t n, const CpuField<float>& f,
    float* __restrict__ yp, float* __restrict__ lp) {
    constexpr int TILE = 2048;
    constexpr int MAX_NC = 256;
    const int nc = f.nc;
    const float t_val = f.t;
    const float32x4_t zero   = vdupq_n_f32(0.0f);
    const float32x4_t vt     = vdupq_n_f32(t_val);
    const float32x4_t vmax_e = vdupq_n_f32(80.0f);
    const float32x4_t vxlo   = vdupq_n_f32(f.verts[0]);
    const float32x4_t vxhi   = vdupq_n_f32(f.verts[nc]);
    const float32x4_t vxmin  = vdupq_n_f32(f.xmin);
    const float32x4_t vw     = vdupq_n_f32(f.width);
    const float32x4_t vcmaxf = vdupq_n_f32((float)(nc - 1));
    const bool check_low  = f.contained && (f.V[0] >= 0.0f);
    const bool check_high = f.contained && (f.V[nc] <= 0.0f);
    const bool uniform    = f.uniform;

    alignas(64) uint16_t cell_of_k[TILE];
    alignas(64) uint16_t cnt[MAX_NC];
    alignas(64) uint16_t off[MAX_NC + 1];
    alignas(64) float    bx[TILE + 4];
    alignas(64) uint16_t bidx[TILE + 4];
    alignas(64) float    by[TILE + 4];
    alignas(64) float    bl[TILE + 4];

    for (int64_t base = 0; base < n; base += TILE) {
        const int m_tot = (int)std::min<int64_t>(TILE, n - base);
        const float* txp = xp + base;
        float* typ = yp + base;
        float* tlp = LOG_D ? (lp + base) : nullptr;

        // 1. Histogram point counts per cell (NaN-safe NEON cell_of)
        std::memset(cnt, 0, (size_t)nc * sizeof(uint16_t));
        int k = 0;
        if (uniform) {
            for (; k + 4 <= m_tot; k += 4) {
                const float32x4_t xv   = vld1q_f32(txp + k);
                const float32x4_t qf   = vrndmq_f32(vdivq_f32(vsubq_f32(xv, vxmin), vw));
                const float32x4_t qpos = vbslq_f32(vcgtq_f32(qf, zero), qf, zero);
                const float32x4_t qcl  = vbslq_f32(vcgeq_f32(qpos, vcmaxf), vcmaxf, qpos);
                const int32x4_t cv = vcvtq_s32_f32(qcl);
                const int c0 = vgetq_lane_s32(cv, 0), c1 = vgetq_lane_s32(cv, 1);
                const int c2 = vgetq_lane_s32(cv, 2), c3 = vgetq_lane_s32(cv, 3);
                cell_of_k[k + 0] = (uint16_t)c0; ++cnt[c0];
                cell_of_k[k + 1] = (uint16_t)c1; ++cnt[c1];
                cell_of_k[k + 2] = (uint16_t)c2; ++cnt[c2];
                cell_of_k[k + 3] = (uint16_t)c3; ++cnt[c3];
            }
        }
        for (; k < m_tot; ++k) {
            const int cl = cell_of_cpu(txp[k], f);
            cell_of_k[k] = (uint16_t)cl;
            ++cnt[cl];
        }

        // 2. Prefix sum offsets & scatter into L1 buckets
        uint16_t acc = 0;
        for (int c = 0; c < nc; ++c) {
            off[c] = acc;
            acc = (uint16_t)(acc + cnt[c]);
        }
        off[nc] = acc;
        uint16_t cur[MAX_NC];
        std::memcpy(cur, off, (size_t)nc * sizeof(uint16_t));
        for (int i = 0; i < m_tot; ++i) {
            const int cl = cell_of_k[i];
            const int pos = cur[cl]++;
            bx[pos]   = txp[i];
            bidx[pos] = (uint16_t)i;
        }

        // 3. Process each non-empty cell with scalar constants in registers!
        int last_m = 0;
        for (int c = 0; c < nc; ++c) {
            const int s = off[c], e = off[c + 1], len = e - s;
            if (len == 0) continue;

            const float xc = f.verts[c], xc1 = f.verts[c + 1];
            const float vc = f.V[c], vc1 = f.V[c + 1];
            const float a = f.slope[c];
            const float phi_s = f.phi_stay[c];
            // Interior cells (0 < c < nc - 1) only receive points in [xc, xc1], so vc*vc1 > 0 guarantees constant sign everywhere in the bucket!
            const bool same_sign = (c > 0 && c < nc - 1) && ((vc * vc1) > 0.0f);

            // Fast case A: identically zero velocity across cell c
            if (vc == 0.0f && vc1 == 0.0f) {
                flow_leaf_stay_f32<LOG_D>(
                    bx + s, len, xc, xc1, vc, vc1, a, t_val, phi_s,
                    check_low, check_high, (c > 0 && c < nc - 1), f.verts[0], f.verts[nc],
                    by + s, LOG_D ? (bl + s) : nullptr);
                continue;
            }

            // Fast case B: constant sign across the entire cell -> fixed direction, division-free tau!
            if (same_sign) {
                const bool dir_right = vc > 0.0f;
                const int k_ah = c + (dir_right ? 1 : 0);
                const float x_ah = f.verts[k_ah], V_ah = f.V[k_ah];
                const float Q_ah = f.Q[k_ah];
                const float inv_Vah = 1.0f / V_ah;
                const float neg_cw = -a * inv_Vah;
                const float neg_inv_a = (a != 0.0f) ? (-1.0f / a) : 0.0f;
                const int lo = dir_right ? (c + 1) : f.stop_left[c];
                const int hi = dir_right ? f.stop_right[c + 1 < nc ? c + 1 : nc] : (c - 1);
                const bool can_exit_cell = dir_right ? (c < nc - 1) : (c > 0);
                if (!can_exit_cell) {
                    flow_leaf_stay_f32<LOG_D>(
                        bx + s, len, xc, xc1, vc, vc1, a, t_val, phi_s,
                        check_low, check_high, false, f.verts[0], f.verts[nc],
                        by + s, LOG_D ? (bl + s) : nullptr);
                    continue;
                }

                // Compute tau for ALL `len` points in cell `c` in 4-wide division-free NEON!
                const float32x4_t vxc      = vdupq_n_f32(xc);
                const float32x4_t vxc1     = vdupq_n_f32(xc1);
                const float32x4_t vvc      = vdupq_n_f32(vc);
                const float32x4_t vvc1     = vdupq_n_f32(vc1);
                const float32x4_t va       = vdupq_n_f32(a);
                const float32x4_t vphis    = vdupq_n_f32(phi_s);
                const float32x4_t vx_ah    = vdupq_n_f32(x_ah);
                const float32x4_t vneg_cw  = vdupq_n_f32(neg_cw);
                const float32x4_t vinv_Vah = vdupq_n_f32(inv_Vah);
                const float32x4_t vneg_ia  = vdupq_n_f32(neg_inv_a);

                const int len4 = len & ~3;
                // Pure L1 polynomial domain: |nw| <= 0.29..0.40 -> exact to < 1 ULP and zero divisions!
                const float v_other = dir_right ? vc : vc1;
                const float ratio_v = v_other / V_ah;
                const bool ratio_safe = (ratio_v > 0.72f) && (ratio_v < 1.40f);

                if (lo == hi) {
                    // HUGE WIN: destination cell m == lo is CONSTANT for every leaving point in cell `c`!
                    // ZERO binary searches AND register-constant phi1!
                    const int ml = lo;
                    const int ke = ml + (dir_right ? 0 : 1);
                    const float x0 = f.verts[ke], v0 = f.V[ke], a0 = f.slope[ml];
                    const float C_t = (float)((dir_right ? (double(Q_ah) - double(f.Q[ke]))
                                                         : (double(f.Q[ke]) - double(Q_ah))) + double(t_val));
                    const float cr = LOG_D ? (dir_right ? (f.W[ke] - f.W[k_ah]) : (f.W[k_ah] - f.W[ke])) : 0.0f;
                    const float32x4_t vx0  = vdupq_n_f32(x0);
                    const float32x4_t vv0  = vdupq_n_f32(v0);
                    const float32x4_t va0  = vdupq_n_f32(a0);
                    const float32x4_t vCt  = vdupq_n_f32(C_t);
                    const float32x4_t vcr  = vdupq_n_f32(cr);
                    const float32x4_t vneg1 = vdupq_n_f32(-1.0f);

                    int j = 0;
                    for (; j < len4; j += 4) {
                        const float32x4_t xv = vld1q_f32(bx + s + j);
                        const float32x4_t dx = vsubq_f32(vx_ah, xv);
                        float32x4_t tauv;
                        uint32x4_t ok;
                        if (ratio_safe) {
                            const float32x4_t nw = vmulq_f32(vneg_cw, dx);
                            tauv = neon::tau_from_neg_w_f32(dx, nw, vinv_Vah, vneg_ia);
                            ok = vcgtq_f32(nw, vdupq_n_f32(-0.999999f));
                        } else {
                            const float32x4_t fl = vsubq_f32(xv, vxc), fr = vsubq_f32(xv, vxc1);
                            const float32x4_t vv = vbslq_f32(vcleq_f32(fl, vnegq_f32(fr)),
                                                             vaddq_f32(vvc, vmulq_f32(va, fl)),
                                                             vaddq_f32(vvc1, vmulq_f32(va, fr)));
                            const float32x4_t ddv = vdivq_f32(dx, vv);
                            const float32x4_t uv  = vmulq_f32(va, ddv);
                            ok = vcgtq_f32(uv, vneg1);
                            tauv = vmulq_f32(ddv, neon::lam_f32(vbslq_f32(ok, uv, zero)));
                        }
                        const uint32x4_t lvs = vandq_u32(ok, vcleq_f32(tauv, vt));
                        const float32x4_t se = vmaxq_f32(vsubq_f32(vCt, tauv), zero);
                        const float32x4_t z0 = vminq_f32(vmulq_f32(va0, se), vmax_e);
                        const float32x4_t y_lv = vaddq_f32(vx0, vmulq_f32(vmulq_f32(vv0, se), neon::phi1_f32(z0)));
                        float32x4_t yv = y_lv;
                        if (vminvq_u32(lvs) != ~0u) {
                            const float32x4_t fl = vsubq_f32(xv, vxc), fr = vsubq_f32(xv, vxc1);
                            const float32x4_t vv = vbslq_f32(vcleq_f32(fl, vnegq_f32(fr)),
                                                             vaddq_f32(vvc, vmulq_f32(va, fl)),
                                                             vaddq_f32(vvc1, vmulq_f32(va, fr)));
                            const float32x4_t y_st = vaddq_f32(xv, vmulq_f32(vmulq_f32(vv, vt), vphis));
                            yv = vbslq_f32(lvs, y_lv, y_st);
                        }
                        if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
                        if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
                        vst1q_f32(by + s + j, yv);
                        if (LOG_D) {
                            const float32x4_t ld_lv = vaddq_f32(vmulq_f32(va, tauv), vaddq_f32(vcr, vmulq_f32(va0, se)));
                            const float32x4_t ld_st = vmulq_f32(va, vt);
                            vst1q_f32(bl + s + j, vbslq_f32(lvs, ld_lv, ld_st));
                        }
                    }
                    for (; j < len; ++j) {
                        by[s + j] = flow_point_cpu<float, LOG_D>(bx[s + j], f, last_m, LOG_D ? (bl + s + j) : nullptr);
                    }
                    continue;
                }

                // General multi-destination cell (lo < hi): 4-wide NEON tau -> branchless search_m -> 4-wide NEON phi1!
                const float32x4_t vneg1 = vdupq_n_f32(-1.0f);
                int j = 0;
                for (; j < len4; j += 4) {
                    const float32x4_t xv = vld1q_f32(bx + s + j);
                    const float32x4_t dx = vsubq_f32(vx_ah, xv);
                    float32x4_t tauv;
                    uint32x4_t ok;
                    if (ratio_safe) {
                        const float32x4_t nw = vmulq_f32(vneg_cw, dx);
                        tauv = neon::tau_from_neg_w_f32(dx, nw, vinv_Vah, vneg_ia);
                        ok = vcgtq_f32(nw, vdupq_n_f32(-0.999999f));
                    } else {
                        const float32x4_t fl = vsubq_f32(xv, vxc), fr = vsubq_f32(xv, vxc1);
                        const float32x4_t vv = vbslq_f32(vcleq_f32(fl, vnegq_f32(fr)),
                                                         vaddq_f32(vvc, vmulq_f32(va, fl)),
                                                         vaddq_f32(vvc1, vmulq_f32(va, fr)));
                        const float32x4_t ddv = vdivq_f32(dx, vv);
                        const float32x4_t uv  = vmulq_f32(va, ddv);
                        ok = vcgtq_f32(uv, vneg1);
                        tauv = vmulq_f32(ddv, neon::lam_f32(vbslq_f32(ok, uv, zero)));
                    }
                    const uint32x4_t lvs = vandq_u32(ok, vcleq_f32(tauv, vt));
                    if (vmaxvq_u32(lvs) == 0u) {
                        // All 4 lanes stay!
                        const float32x4_t fl = vsubq_f32(xv, vxc), fr = vsubq_f32(xv, vxc1);
                        const float32x4_t vv = vbslq_f32(vcleq_f32(fl, vnegq_f32(fr)),
                                                         vaddq_f32(vvc, vmulq_f32(va, fl)),
                                                         vaddq_f32(vvc1, vmulq_f32(va, fr)));
                        float32x4_t yv = vaddq_f32(xv, vmulq_f32(vmulq_f32(vv, vt), vphis));
                        if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
                        if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
                        vst1q_f32(by + s + j, yv);
                        if (LOG_D) vst1q_f32(bl + s + j, vmulq_f32(va, vt));
                        continue;
                    }
                    float tau_a[4], x0_a[4], v0_a[4], t0_a[4], a0_a[4], cr_a[4];
                    uint32_t lvs_a[4];
                    vst1q_f32(tau_a, tauv);
                    vst1q_u32(lvs_a, lvs);
                    for (int l = 0; l < 4; ++l) {
                        if (lvs_a[l]) {
                            const float spare = t_val - tau_a[l];
                            const float clk = dir_right ? (Q_ah + spare) : (Q_ah - spare);
                            const int ml = search_m(f.Q, clk, lo, hi);
                            const int ke = ml + (dir_right ? 0 : 1);
                            float se = dir_right ? (clk - f.Q[ke]) : (f.Q[ke] - clk);
                            if (se < 0.0f) se = 0.0f;
                            x0_a[l] = f.verts[ke];
                            v0_a[l] = f.V[ke];
                            t0_a[l] = se;
                            a0_a[l] = f.slope[ml];
                            if (LOG_D) cr_a[l] = dir_right ? (f.W[ke] - f.W[k_ah]) : (f.W[k_ah] - f.W[ke]);
                        } else {
                            const float xl = bx[s + j + l];
                            const float fl = xl - xc, fr = xl - xc1;
                            x0_a[l] = xl;
                            v0_a[l] = (fl <= -fr) ? (vc + a * fl) : (vc1 + a * fr);
                            t0_a[l] = t_val;
                            a0_a[l] = a;
                            if (LOG_D) cr_a[l] = 0.0f;
                        }
                    }
                    const float32x4_t x0v = vld1q_f32(x0_a);
                    const float32x4_t v0v = vld1q_f32(v0_a);
                    const float32x4_t t0v = vld1q_f32(t0_a);
                    const float32x4_t a0v = vld1q_f32(a0_a);
                    const float32x4_t phv = neon::phi1_f32(vminq_f32(vmulq_f32(a0v, t0v), vmax_e));
                    float32x4_t yv = vaddq_f32(x0v, vmulq_f32(vmulq_f32(v0v, t0v), phv));
                    if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
                    if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
                    vst1q_f32(by + s + j, yv);
                    if (LOG_D) {
                        const float32x4_t crv = vld1q_f32(cr_a);
                        const float32x4_t in_own = vmulq_f32(va, vbslq_f32(lvs, tauv, vt));
                        const float32x4_t after  = vbslq_f32(lvs, vaddq_f32(crv, vmulq_f32(a0v, t0v)), zero);
                        vst1q_f32(bl + s + j, vaddq_f32(in_own, after));
                    }
                }
                for (; j < len; ++j) {
                    by[s + j] = flow_point_cpu<float, LOG_D>(bx[s + j], f, last_m, LOG_D ? (bl + s + j) : nullptr);
                }
                continue;
            }

            // Sign-changing cell (rare: velocity crosses 0 inside cell c): scalar point loop with stay threshold
            for (int j = 0; j < len; ++j) {
                by[s + j] = flow_point_cpu<float, LOG_D>(bx[s + j], f, last_m, LOG_D ? (bl + s + j) : nullptr);
            }
        }

        // 4. Scatter L1 results back to original point indices (typ[0..2047] is 8 KB -> 100% L1 hits!)
        for (int i = 0; i < m_tot; ++i) {
            const int dst = bidx[i];
            typ[dst] = by[i];
            if (LOG_D) tlp[dst] = bl[i];
        }
    }
}

// L1-tiled, stay-filtered, 4-wide NEON forward kernel for UNSORTED points (f32).
template <bool LOG_D>
DW_NOINLINE void flow_leaf_general_f32(
    const float* __restrict__ xp, const int64_t n, const CpuField<float>& f,
    float* __restrict__ yp, float* __restrict__ lp) {
    if (f.nc <= 256 && n >= 64) {
        flow_leaf_bucketed_f32<LOG_D>(xp, n, f, yp, lp);
        return;
    }
    constexpr int TILE = 256;
    const int nc = f.nc;
    const float t_val = f.t;
    const float32x4_t zero   = vdupq_n_f32(0.0f);
    const float32x4_t one    = vdupq_n_f32(1.0f);
    const float32x4_t vt     = vdupq_n_f32(t_val);
    const float32x4_t vmax_e = vdupq_n_f32(80.0f);
    const float32x4_t vxlo   = vdupq_n_f32(f.verts[0]);
    const float32x4_t vxhi   = vdupq_n_f32(f.verts[nc]);
    const float32x4_t vxmin  = vdupq_n_f32(f.xmin);
    const float32x4_t vw     = vdupq_n_f32(f.width);
    const float32x4_t vcmaxf = vdupq_n_f32((float)(nc - 1));
    const bool check_low  = f.contained && (f.V[0] >= 0.0f);
    const bool check_high = f.contained && (f.V[nc] <= 0.0f);
    const bool uniform    = f.uniform;

    alignas(64) int   cand_idx[TILE + 4];
    alignas(64) int   cand_c[TILE + 4];
    alignas(64) int   cand_k[TILE + 4];
    alignas(64) uint8_t cand_r[TILE + 4];
    alignas(64) float cand_x[TILE + 4];
    alignas(64) float cand_v[TILE + 4];
    alignas(64) float cand_a[TILE + 4];
    alignas(64) float cand_dx[TILE + 4];
    alignas(64) float cand_tau[TILE + 4];
    alignas(64) uint32_t cand_lvs[TILE + 4];

    alignas(64) int   lv_idx[TILE + 4];
    alignas(64) float lv_x[TILE + 4];
    alignas(64) float lv_x0[TILE + 4];
    alignas(64) float lv_v0[TILE + 4];
    alignas(64) float lv_t0[TILE + 4];
    alignas(64) float lv_a0[TILE + 4];
    alignas(64) float lv_a[TILE + 4];
    alignas(64) float lv_tau[TILE + 4];
    alignas(64) float lv_cr[TILE + 4];

    for (int64_t base = 0; base < n; base += TILE) {
        const int m_tot = (int)std::min<int64_t>(TILE, n - base);
        const float* txp = xp + base;
        float* typ = yp + base;
        float* tlp = LOG_D ? (lp + base) : nullptr;
        int n_cand = 0;

        // ---- PASS 1: vector cell_of + v(x) + stay fast-path + candidate compaction ----
        int k = 0;
        for (; k + 4 <= m_tot; k += 4) {
            const float32x4_t xv = vld1q_f32(txp + k);
            int c0, c1, c2, c3;
            if (uniform) {
                const float32x4_t qf = vrndmq_f32(vdivq_f32(vsubq_f32(xv, vxmin), vw));
                // NaN-safe clamp: !(qf > 0) -> 0; qf >= nc-1 -> nc-1
                const float32x4_t qpos = vbslq_f32(vcgtq_f32(qf, zero), qf, zero);
                const float32x4_t qcl  = vbslq_f32(vcgeq_f32(qpos, vcmaxf), vcmaxf, qpos);
                const int32x4_t cv = vcvtq_s32_f32(qcl);
                c0 = vgetq_lane_s32(cv, 0); c1 = vgetq_lane_s32(cv, 1);
                c2 = vgetq_lane_s32(cv, 2); c3 = vgetq_lane_s32(cv, 3);
            } else {
                c0 = cell_of_cpu(txp[k + 0], f); c1 = cell_of_cpu(txp[k + 1], f);
                c2 = cell_of_cpu(txp[k + 2], f); c3 = cell_of_cpu(txp[k + 3], f);
            }
            const float32x4_t vxc  = {f.verts[c0],     f.verts[c1],     f.verts[c2],     f.verts[c3]};
            const float32x4_t vxc1 = {f.verts[c0 + 1], f.verts[c1 + 1], f.verts[c2 + 1], f.verts[c3 + 1]};
            const float32x4_t vvc  = {f.V[c0],         f.V[c1],         f.V[c2],         f.V[c3]};
            const float32x4_t vvc1 = {f.V[c0 + 1],     f.V[c1 + 1],     f.V[c2 + 1],     f.V[c3 + 1]};
            const float32x4_t av   = {f.slope[c0],     f.slope[c1],     f.slope[c2],     f.slope[c3]};
            const float32x4_t phs  = {f.phi_stay[c0],  f.phi_stay[c1],  f.phi_stay[c2],  f.phi_stay[c3]};
            const float32x4_t trv  = {f.x_thresh_r[c0], f.x_thresh_r[c1], f.x_thresh_r[c2], f.x_thresh_r[c3]};
            const float32x4_t tlv  = {f.x_thresh_l[c0], f.x_thresh_l[c1], f.x_thresh_l[c2], f.x_thresh_l[c3]};

            const float32x4_t fl = vsubq_f32(xv, vxc);
            const float32x4_t fr = vsubq_f32(xv, vxc1);
            const float32x4_t vv = vbslq_f32(
                vcleq_f32(fl, vnegq_f32(fr)),
                vaddq_f32(vvc, vmulq_f32(av, fl)),
                vaddq_f32(vvc1, vmulq_f32(av, fr)));

            // Write stay prediction for all 4 lanes (0 log, 0 exp, 0 search!)
            float32x4_t yv = vaddq_f32(xv, vmulq_f32(vmulq_f32(vv, vt), phs));
            if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
            if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
            vst1q_f32(typ + k, yv);
            if (LOG_D) vst1q_f32(tlp + k, vmulq_f32(av, vt));

            // Check stay_guaranteed mask in NEON: (v == 0) || (v > 0 ? x < tr : x > tl)
            const uint32x4_t is_pos  = vcgtq_f32(vv, zero);
            const uint32x4_t is_zero = vceqq_f32(vv, zero);
            const uint32x4_t stay_m  = vorrq_u32(is_zero, vbslq_u32(is_pos, vcltq_f32(xv, trv), vcgtq_f32(xv, tlv)));
            if (vminvq_u32(stay_m) == ~0u) continue;  // all 4 lanes stay -> done!

            // At least one lane might leave: compact only the non-stay lanes that can cross!
            const int cs[4] = {c0, c1, c2, c3};
            float v_arr[4], a_arr[4];
            uint32_t stay_arr[4];
            vst1q_f32(v_arr, vv);
            vst1q_f32(a_arr, av);
            vst1q_u32(stay_arr, stay_m);
            for (int l = 0; l < 4; ++l) {
                if (stay_arr[l]) continue;
                const float vl = v_arr[l];
                const int cl = cs[l];
                const bool rl = vl > 0.0f;
                const int kl = cl + (rl ? 1 : 0);
                if ((vl != 0.0f) && (f.V[kl] * vl > 0.0f) && (rl ? cl < nc - 1 : cl > 0)) {
                    const int j = n_cand++;
                    cand_idx[j] = k + l;
                    cand_c[j]   = cl;
                    cand_k[j]   = kl;
                    cand_r[j]   = rl ? 1 : 0;
                    cand_x[j]   = txp[k + l];
                    cand_v[j]   = vl;
                    cand_a[j]   = a_arr[l];
                    cand_dx[j]  = f.verts[kl] - txp[k + l];
                }
            }
        }
        // Tail < 4 points
        int last_m = 0;
        for (; k < m_tot; ++k) {
            typ[k] = flow_point_cpu<float, LOG_D>(txp[k], f, last_m, LOG_D ? (tlp + k) : nullptr);
        }

        if (n_cand == 0) continue;

        // Pad candidate tail to multiple of 4 with safe dummy entries (v=1, dx=0, a=0)
        const int n_cand4 = (n_cand + 3) & ~3;
        for (int j = n_cand; j < n_cand4; ++j) {
            cand_v[j] = 1.0f; cand_a[j] = 0.0f; cand_dx[j] = 0.0f;
        }

        // ---- PASS 2: contiguous 4-wide NEON lam_f32 on candidates -> search_m on leaving points ----
        const float32x4_t vneg1 = vdupq_n_f32(-1.0f);
        for (int j = 0; j < n_cand4; j += 4) {
            const float32x4_t dxv  = vld1q_f32(cand_dx + j);
            const float32x4_t vv   = vld1q_f32(cand_v + j);
            const float32x4_t av   = vld1q_f32(cand_a + j);
            const float32x4_t ddv  = vdivq_f32(dxv, vv);
            const float32x4_t uv   = vmulq_f32(av, ddv);
            const uint32x4_t ok    = vcgtq_f32(uv, vneg1);
            const float32x4_t lm   = neon::lam_f32(vbslq_f32(ok, uv, zero));
            const float32x4_t tauv = vmulq_f32(ddv, lm);
            const uint32x4_t lvs   = vandq_u32(ok, vcleq_f32(tauv, vt));
            vst1q_f32(cand_tau + j, tauv);
            vst1q_u32(cand_lvs + j, lvs);
        }

        int n_lv = 0;
        for (int j = 0; j < n_cand; ++j) {
            if (!cand_lvs[j]) continue;
            const int cl = cand_c[j];
            const int kl = cand_k[j];
            const bool rl = cand_r[j] != 0;
            const float spare = t_val - cand_tau[j];
            const float clk = rl ? (f.Q[kl] + spare) : (f.Q[kl] - spare);
            const int lo = rl ? cl + 1 : f.stop_left[cl];
            const int hi = rl ? f.stop_right[cl + 1 < nc ? cl + 1 : nc] : cl - 1;
            const int ml = search_m(f.Q, clk, lo, hi);
            const int ke = ml + (rl ? 0 : 1);
            float se = rl ? (clk - f.Q[ke]) : (f.Q[ke] - clk);
            if (se < 0.0f) se = 0.0f;
            const int p = n_lv++;
            lv_idx[p] = cand_idx[j];
            lv_x[p]   = cand_x[j];
            lv_x0[p]  = f.verts[ke];
            lv_v0[p]  = f.V[ke];
            lv_t0[p]  = se;
            lv_a0[p]  = f.slope[ml];
            if (LOG_D) {
                lv_a[p]   = cand_a[j];
                lv_tau[p] = cand_tau[j];
                lv_cr[p]  = rl ? (f.W[ke] - f.W[kl]) : (f.W[kl] - f.W[ke]);
            }
        }
        if (n_lv == 0) continue;

        const int n_lv4 = (n_lv + 3) & ~3;
        for (int p = n_lv; p < n_lv4; ++p) {
            lv_x[p] = 0.0f; lv_x0[p] = 0.0f; lv_v0[p] = 0.0f; lv_t0[p] = 0.0f; lv_a0[p] = 0.0f;
            if (LOG_D) { lv_a[p] = 0.0f; lv_tau[p] = 0.0f; lv_cr[p] = 0.0f; }
        }

        // ---- PASS 3: contiguous 4-wide NEON phi1_f32 on leaving points -> scatter to typ / tlp ----
        for (int p = 0; p < n_lv4; p += 4) {
            const float32x4_t x0v = vld1q_f32(lv_x0 + p);
            const float32x4_t v0v = vld1q_f32(lv_v0 + p);
            const float32x4_t t0v = vld1q_f32(lv_t0 + p);
            const float32x4_t a0v = vld1q_f32(lv_a0 + p);
            const float32x4_t phv = neon::phi1_f32(vminq_f32(vmulq_f32(a0v, t0v), vmax_e));
            float32x4_t yv = vaddq_f32(x0v, vmulq_f32(vmulq_f32(v0v, t0v), phv));
            if (check_low || check_high) {
                const float32x4_t xv = vld1q_f32(lv_x + p);
                if (check_low)  yv = vbslq_f32(vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)), vxlo, yv);
                if (check_high) yv = vbslq_f32(vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)), vxhi, yv);
            }
            float y_out[4];
            vst1q_f32(y_out, yv);
            const int lim = std::min(4, n_lv - p);
            for (int l = 0; l < lim; ++l) typ[lv_idx[p + l]] = y_out[l];
            if (LOG_D) {
                const float32x4_t av  = vld1q_f32(lv_a + p);
                const float32x4_t tv  = vld1q_f32(lv_tau + p);
                const float32x4_t crv = vld1q_f32(lv_cr + p);
                const float32x4_t ldv = vaddq_f32(vmulq_f32(av, tv), vaddq_f32(crv, vmulq_f32(a0v, t0v)));
                float ld_out[4];
                vst1q_f32(ld_out, ldv);
                for (int l = 0; l < lim; ++l) tlp[lv_idx[p + l]] = ld_out[l];
            }
        }
    }
}

// Helper: partition a monotone non-decreasing slice x_row[start .. stop) into maximal homogeneous
// STAY and LEAVE (c, m, dir_right) runs in O(nc * log(N)), invoking callbacks for each run!
template <typename OnStay, typename OnLeave, typename OnPoint>
inline void partition_monotone_runs_f32(
    const float* __restrict__ x_row, const int64_t start, const int64_t stop,
    const CpuField<float>& f, const OnStay& on_stay, const OnLeave& on_leave, const OnPoint& on_point) {
    const int nc = f.nc;
    const float t_val = f.t;

    auto eval_vel = [&](const float x, const int c) -> float {
        const float a = f.slope[c];
        const float fl = x - f.verts[c], fr = x - f.verts[c + 1];
        return (fl <= -fr) ? (f.V[c] + a * fl) : (f.V[c + 1] + a * fr);
    };
    auto eval_tau_leaves = [&](const float x, const int c, const bool right, float& tau_out) -> bool {
        const float v = eval_vel(x, c);
        const int k_ah = c + (right ? 1 : 0);
        const float dx = f.verts[k_ah] - x;
        if (v == 0.0f || !(f.V[k_ah] * v > 0.0f) || !(right ? c < nc - 1 : c > 0)) {
            tau_out = 0.0f;
            return false;
        }
        const float ddv = dx / v;
        const float u = f.slope[c] * ddv;
        if (!(u > -1.0f)) { tau_out = 0.0f; return false; }
        tau_out = ddv * lam(u);
        return tau_out <= t_val;
    };
    auto eval_m = [&](const float x, const int c, const bool right, const int lowest, const int highest, float& clk_out) -> int {
        float tau = 0.0f;
        eval_tau_leaves(x, c, right, tau);
        const int k_ah = c + (right ? 1 : 0);
        const float Q_ah = f.Q[k_ah];
        clk_out = right ? (Q_ah + (t_val - tau)) : (Q_ah - (t_val - tau));
        return search_m(f.Q, clk_out, lowest, highest);
    };

    auto process_sign_interval = [&](const int c, const bool dir_right, const int64_t s_lo, const int64_t s_hi) {
        if (s_lo >= s_hi) return;
        const int k_ah = c + (dir_right ? 1 : 0);
        const bool can_ever = dir_right ? (c < nc - 1 && f.V[k_ah] > 0.0f) : (c > 0 && f.V[k_ah] < 0.0f);
        if (!can_ever) {
            on_stay(c, s_lo, s_hi);
            return;
        }
        float tau_lo = 0.0f, tau_hi = 0.0f;
        const bool lv_lo_b = eval_tau_leaves(x_row[s_lo], c, dir_right, tau_lo);
        const bool lv_hi_b = eval_tau_leaves(x_row[s_hi - 1], c, dir_right, tau_hi);

        int64_t lv_start = s_lo, lv_end = s_hi;
        if (!lv_lo_b && !lv_hi_b) {
            on_stay(c, s_lo, s_hi);
            return;
        } else if (lv_lo_b && lv_hi_b) {
            // Entire interval leaves
        } else if (dir_right) {
            // tau decreasing => STAY on [s_lo, split), LEAVE on [split, s_hi)
            int64_t lo = s_lo, hi = s_hi;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                float tm;
                if (eval_tau_leaves(x_row[mid], c, true, tm)) hi = mid; else lo = mid + 1;
            }
            const int64_t guard_lo = std::max(s_lo, lo - 1);
            const int64_t guard_hi = std::min(s_hi, lo + 1);
            if (s_lo < guard_lo) on_stay(c, s_lo, guard_lo);
            for (int64_t k = guard_lo; k < guard_hi; ++k) on_point(k);
            lv_start = guard_hi;
            lv_end = s_hi;
        } else {
            // tau increasing => LEAVE on [s_lo, split), STAY on [split, s_hi)
            int64_t lo = s_lo, hi = s_hi;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                float tm;
                if (eval_tau_leaves(x_row[mid], c, false, tm)) lo = mid + 1; else hi = mid;
            }
            const int64_t guard_lo = std::max(s_lo, lo - 1);
            const int64_t guard_hi = std::min(s_hi, lo + 1);
            lv_start = s_lo;
            lv_end = guard_lo;
            for (int64_t k = guard_lo; k < guard_hi; ++k) on_point(k);
            if (guard_hi < s_hi) on_stay(c, guard_hi, s_hi);
        }

        if (lv_start >= lv_end) return;

        // Partition [lv_start, lv_end) into constant-m runs (m is monotone in x!)
        const int lowest  = dir_right ? (c + 1) : f.stop_left[c];
        const int highest = dir_right ? f.stop_right[c + 1 < nc ? c + 1 : nc] : (c - 1);
        float clk_end = 0.0f;
        const int m_last = eval_m(x_row[lv_end - 1], c, dir_right, lowest, highest, clk_end);

        int64_t p = lv_start;
        while (p < lv_end) {
            float clk_p = 0.0f;
            const int m_cur = eval_m(x_row[p], c, dir_right, lowest, highest, clk_p);
            int64_t r_end = lv_end;
            if (m_cur != m_last) {
                int64_t lo = p + 1, hi = lv_end;
                while (lo < hi) {
                    const int64_t mid = (lo + hi) >> 1;
                    float cm;
                    if (eval_m(x_row[mid], c, dir_right, lowest, highest, cm) == m_cur) lo = mid + 1;
                    else hi = mid;
                }
                r_end = lo;
            }
            // Guard 1 point at an internal m-transition so rounding right on Q[m+1] is exact
            int64_t clean_end = r_end;
            if (r_end < lv_end && clean_end > p) --clean_end;
            if (clean_end - p >= 4) {
                on_leave(c, m_cur, dir_right, p, clean_end);
            } else {
                for (int64_t k = p; k < clean_end; ++k) on_point(k);
            }
            for (int64_t k = clean_end; k < r_end; ++k) on_point(k);
            p = r_end;
        }
    };

    int64_t pos = start;
    while (pos < stop) {
        const int c = cell_of_cpu(x_row[pos], f);
        int64_t cell_end = stop;
        if (c < nc - 1 && cell_of_cpu(x_row[stop - 1], f) > c) {
            int64_t lo = pos + 1, hi = stop;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                if (cell_of_cpu(x_row[mid], f) <= c) lo = mid + 1; else hi = mid;
            }
            cell_end = lo;
        }

        const float v_lo = eval_vel(x_row[pos], c);
        const float v_hi = eval_vel(x_row[cell_end - 1], c);
        if (v_lo == 0.0f && v_hi == 0.0f) {
            on_stay(c, pos, cell_end);
        } else if (v_lo > 0.0f && v_hi > 0.0f) {
            process_sign_interval(c, true, pos, cell_end);
        } else if (v_lo < 0.0f && v_hi < 0.0f) {
            process_sign_interval(c, false, pos, cell_end);
        } else {
            // v crosses or touches zero inside [pos, cell_end)
            const bool increasing_v = (v_hi >= v_lo);
            int64_t lo = pos, hi = cell_end;
            while (lo < hi) {
                const int64_t mid = (lo + hi) >> 1;
                const float vm = eval_vel(x_row[mid], c);
                if (increasing_v ? (vm < 0.0f) : (vm > 0.0f)) lo = mid + 1; else hi = mid;
            }
            int64_t z_lo = lo;
            int64_t z_hi = lo;
            while (z_hi < cell_end && eval_vel(x_row[z_hi], c) == 0.0f) ++z_hi;
            // Guard 1 point on each side of the zero so tiny v(x) ~ 1e-7 uses exact scalar
            const int64_t g_lo = std::max(pos, z_lo - 1);
            const int64_t g_hi = std::min(cell_end, z_hi + 1);
            if (pos < g_lo) process_sign_interval(c, !increasing_v, pos, g_lo);
            for (int64_t k = g_lo; k < g_hi; ++k) on_point(k);
            if (g_hi < cell_end) process_sign_interval(c, increasing_v, g_hi, cell_end);
        }
        pos = cell_end;
    }
}

// Monotone-run forward dispatcher (falls back to 4-wide NEON gather if x is unsorted!)
template <bool LOG_D>
inline void flow_row_neon_f32(
    const float* __restrict__ x_row, const int64_t start, const int64_t stop,
    const CpuField<float>& f, float* __restrict__ out_y, float* __restrict__ out_log,
    const bool known_sorted) {
    const int64_t n = stop - start;
    if (n <= 0) return;
    const bool sorted = known_sorted || is_nondecreasing_f32(x_row + start, n);
    if (!sorted) {
        flow_leaf_general_f32<LOG_D>(x_row + start, n, f, out_y + start, LOG_D ? (out_log + start) : nullptr);
        return;
    }

    const int nc = f.nc;
    const float t_val = f.t;
    const float x_lo = f.verts[0], x_hi = f.verts[nc];
    const bool check_low  = f.contained && (f.V[0] >= 0.0f);
    const bool check_high = f.contained && (f.V[nc] <= 0.0f);
    int last_m = 0;

    partition_monotone_runs_f32(
        x_row, start, stop, f,
        [&](const int c, const int64_t lo, const int64_t hi) {
            flow_leaf_stay_f32<LOG_D>(
                x_row + lo, hi - lo, f.verts[c], f.verts[c + 1], f.V[c], f.V[c + 1], f.slope[c],
                t_val, f.phi_stay[c], check_low, check_high, (c > 0 && c < nc - 1), x_lo, x_hi,
                out_y + lo, LOG_D ? (out_log + lo) : nullptr);
        },
        [&](const int c, const int m, const bool dir_right, const int64_t lo, const int64_t hi) {
            const int k_ah = c + (dir_right ? 1 : 0);
            const int k_en = m + (dir_right ? 0 : 1);
            const float a = f.slope[c], a0 = f.slope[m];
            const float x_ah = f.verts[k_ah], V_ah = f.V[k_ah];
            const float x0 = f.verts[k_en], v0 = f.V[k_en];
            const float C_t = (float)((dir_right ? (double(f.Q[k_ah]) - double(f.Q[k_en]))
                                                 : (double(f.Q[k_en]) - double(f.Q[k_ah]))) + double(t_val));
            const float crossed = LOG_D ? (dir_right ? (f.W[k_en] - f.W[k_ah]) : (f.W[k_ah] - f.W[k_en])) : 0.0f;

            // Choose optimal zero-branch log_mode from the run's exact [min_w, max_w]!
            // If a run straddles w = 0.5 (v/V_ah crosses 0.5, common in cells near V=0!),
            // split cleanly at w = 0.45 into L2 (w >= 0.45) and L1/L3 (w <= 0.45) — ZERO general fallback!
            auto dispatch_leave_sub = [&](const int64_t slo, const int64_t shi) {
                if (slo >= shi) return;
                const float w1 = (a / V_ah) * (x_ah - x_row[slo]);
                const float w2 = (a / V_ah) * (x_ah - x_row[shi - 1]);
                const float nw_lo = std::min(-w1, -w2);
                const float nw_hi = std::max(-w1, -w2);
                const float r_lo = std::min(1.0f - w1, 1.0f - w2);
                const float r_hi = std::max(1.0f - w1, 1.0f - w2);
                int log_mode;
                if (nw_lo > -0.29f && nw_hi < 0.41f) {
                    log_mode = 0;  // L1: pure polynomial!
                } else if ((nw_hi <= -0.295f || nw_lo >= 0.415f) && r_lo > 1e-30f && r_hi < 1e30f) {
                    log_mode = 1;  // L2: plain log_pos_f32!
                } else if (nw_lo >= -0.5f) {
                    log_mode = 2;  // L3: unified tau_from_neg_w_f32!
                } else {
                    flow_leaf_general_f32<LOG_D>(x_row + slo, shi - slo, f, out_y + slo, LOG_D ? (out_log + slo) : nullptr);
                    return;
                }

                // Choose optimal zero-branch exp_mode from the sub-run's exact [min_z0, max_z0]!
                auto ep_se = [&](const float x) -> float {
                    const float fl = x - f.verts[c], fr = x - f.verts[c + 1];
                    const float v = (fl <= -fr) ? (f.V[c] + a * fl) : (f.V[c + 1] + a * fr);
                    const float ddv = (x_ah - x) / v;
                    const float se = C_t - ddv * lam(a * ddv);
                    return se > 0.0f ? se : 0.0f;
                };
                const float se1 = ep_se(x_row[slo]);
                const float se2 = ep_se(x_row[shi - 1]);
                const float se_lo = std::min(se1, se2);
                const float z1 = a0 * se1;
                const float z2 = a0 * se2;
                const float z_lo = std::min(z1, z2), z_hi = std::max(z1, z2);

                // Strongly contracting interior run (z_hi < -25): expm1(z0) == -1.0f exact in f32!
                // y(x) = x0 - v0 / a0 is constant across the entire run (0 log, 0 exp!).
                if constexpr (!LOG_D) {
                    if (z_hi < -25.0f && m > 0 && m < nc - 1 && a0 != 0.0f) {
                        float y_const = x0 - v0 / a0;
                        if (check_low && y_const < x_lo) y_const = x_lo;
                        if (check_high && y_const > x_hi) y_const = x_hi;
                        flow_leaf_const_f32(shi - slo, y_const, out_y + slo);
                        return;
                    }
                }

                // Only need exact phi1 division on end cells when contracting toward the end (z_lo < -16)
                const bool exact_end = (z_lo < -16.0f) && ((check_low && m == 0) || (check_high && m == nc - 1));
                int exp_mode;
                if (exact_end && z_hi < -25.0f) {
                    exp_mode = 3;  // E4: phi1 = -1/z0 (0 exp, bit-exact end rounding!)
                } else if (!exact_end && z_lo > -0.34f && z_hi < 0.34f) {
                    exp_mode = 0;  // E1: pure polynomial!
                } else if (!exact_end && z_hi <= 79.5f && std::fabs(a0) > 1e-6f * std::fabs(v0)) {
                    exp_mode = 1;  // E2: fast expm1_fast_f32!
                } else {
                    exp_mode = 2;  // E3: general disp_f32 / exact_end
                }

                // Check if fused single-pass zero-clamp leaves can run (LOG_D == false, se > 0, y strictly in (x_lo, x_hi))
                if constexpr (!LOG_D) {
                    bool no_clamp = (!check_low && !check_high) || (m > 0 && m < nc - 1);
                    if (!no_clamp && !exact_end) {
                        const float y1 = x0 + (v0 * se1) * phi1(clamp_exponent(z1));
                        const float y2 = x0 + (v0 * se2) * phi1(clamp_exponent(z2));
                        const float y_lo = std::min(y1, y2), y_hi = std::max(y1, y2);
                        no_clamp = (!check_low || y_lo > x_lo + 1e-5f) && (!check_high || y_hi < x_hi - 1e-5f);
                    }
                    if (no_clamp && se_lo > 1e-4f) {
                        const float inv_Vah = 1.0f / V_ah;
                        if (log_mode == 0 && exp_mode == 0) {
                            flow_leaf_fused_L1E1_f32(
                                x_row + slo, shi - slo, x_ah, -a * inv_Vah, inv_Vah, C_t, x0, v0, a0, out_y + slo);
                            return;
                        }
                        if (log_mode == 0 && exp_mode == 1) {
                            const float a0_Ct = (float)(double(a0) * double(C_t));
                            if (nw_lo > -0.18f && nw_hi < 0.18f) {
                                flow_leaf_fused_L1tE2_f32(
                                    x_row + slo, shi - slo, x_ah, -a * inv_Vah, inv_Vah, a0_Ct, a0, x0, v0 / a0, out_y + slo);
                            } else {
                                flow_leaf_fused_L1E2_f32(
                                    x_row + slo, shi - slo, x_ah, -a * inv_Vah, inv_Vah, a0_Ct, a0, x0, v0 / a0, out_y + slo);
                            }
                            return;
                        }
                        if (log_mode == 1 && exp_mode == 1) {
                            const float xc = f.verts[c], xc1 = f.verts[c + 1];
                            const float mid_c = 0.5f * (xc + xc1);
                            const float a0_Ct = (float)(double(a0) * double(C_t));
                            const float a0_div_a = (float)(double(a0) / double(a));
                            const float c_w = a * inv_Vah;
                            const float v0_da0 = v0 / a0;
                            if (x_row[shi - 1] <= mid_c) {
                                flow_leaf_fused_L2E2_f32(
                                    x_row + slo, shi - slo, xc, f.V[c] * inv_Vah, c_w, a0_Ct, a0_div_a, x0, v0_da0, out_y + slo);
                                return;
                            }
                            if (x_row[slo] > mid_c) {
                                flow_leaf_fused_L2E2_f32(
                                    x_row + slo, shi - slo, xc1, f.V[c + 1] * inv_Vah, c_w, a0_Ct, a0_div_a, x0, v0_da0, out_y + slo);
                                return;
                            }
                            int64_t ml = slo, mh = shi;
                            while (ml < mh) {
                                const int64_t mid = (ml + mh) >> 1;
                                if (x_row[mid] <= mid_c) ml = mid + 1; else mh = mid;
                            }
                            if (ml > slo) {
                                flow_leaf_fused_L2E2_f32(
                                    x_row + slo, ml - slo, xc, f.V[c] * inv_Vah, c_w, a0_Ct, a0_div_a, x0, v0_da0, out_y + slo);
                            }
                            if (shi > ml) {
                                flow_leaf_fused_L2E2_f32(
                                    x_row + ml, shi - ml, xc1, f.V[c + 1] * inv_Vah, c_w, a0_Ct, a0_div_a, x0, v0_da0, out_y + ml);
                            }
                            return;
                        }
                    }
                }

                flow_leaf_leave_run_f32<LOG_D>(
                    x_row + slo, shi - slo, f.verts[c], f.verts[c + 1], f.V[c], f.V[c + 1], a,
                    x_ah, V_ah, C_t, x0, v0, a0, crossed,
                    check_low, check_high, (c > 0 && c < nc - 1), x_lo, x_hi, log_mode, exp_mode, exact_end,
                    out_y + slo, LOG_D ? (out_log + slo) : nullptr);
            };

            const float w1_all = (a / V_ah) * (x_ah - x_row[lo]);
            const float w2_all = (a / V_ah) * (x_ah - x_row[hi - 1]);
            const float nw_lo_all = std::min(-w1_all, -w2_all);
            const float nw_hi_all = std::max(-w1_all, -w2_all);
            if (nw_lo_all < -0.5f && nw_hi_all > -0.295f) {
                // Split cleanly at w = 0.45 (x_split = x_ah - 0.45 * V_ah / a)
                const float x_split = x_ah - 0.45f * (V_ah / a);
                int64_t bl = lo, bh = hi;
                while (bl < bh) {
                    const int64_t mid = (bl + bh) >> 1;
                    if (x_row[mid] < x_split) bl = mid + 1; else bh = mid;
                }
                dispatch_leave_sub(lo, bl);
                dispatch_leave_sub(bl, hi);
            } else {
                dispatch_leave_sub(lo, hi);
            }
        },
        [&](const int64_t k) {
            out_y[k] = flow_point_cpu<float, LOG_D>(x_row[k], f, last_m, LOG_D ? (out_log + k) : nullptr);
        });
}

// ---- Backward leaf kernels (arbitrary run length, L1-tiled 2-pass, ZERO spills!) ----

template <bool HAS_GY, bool HAS_GL, bool NEED_X>
DW_NOINLINE void grad_leaf_stay_f32(
    const float* __restrict__ xp, const float* __restrict__ gyp, const float* __restrict__ glp,
    const int64_t n, const float xc, const float xc1, const float vc, const float vc1, const float a,
    const float h_own, const float t_val, const float g_stay, const float phi_s, const float psi_s,
    const bool check_low, const bool check_high, const float x_lo, const float x_hi,
    float& out_own_l, float& out_own_r, double& out_weight, float* __restrict__ dxp) {
    const float32x4_t zero    = vdupq_n_f32(0.0f);
    const float32x4_t vxc     = vdupq_n_f32(xc);
    const float32x4_t vxc1    = vdupq_n_f32(xc1);
    const float32x4_t vvc     = vdupq_n_f32(vc);
    const float32x4_t vvc1    = vdupq_n_f32(vc1);
    const float32x4_t va      = vdupq_n_f32(a);
    const float32x4_t vt      = vdupq_n_f32(t_val);
    const float32x4_t vg      = vdupq_n_f32(g_stay);
    const float32x4_t vphi    = vdupq_n_f32(phi_s);
    const float inv_h         = 1.0f / h_own;
    const float32x4_t vinv_h  = vdupq_n_f32(inv_h);
    const float32x4_t vflat   = vdupq_n_f32(t_val * phi_s);
    const float32x4_t vtilt_c = vdupq_n_f32((t_val * t_val * psi_s) * inv_h);
    const float32x4_t vgl_c   = vdupq_n_f32(t_val * inv_h);
    const float32x4_t vxlo    = vdupq_n_f32(x_lo);
    const float32x4_t vxhi    = vdupq_n_f32(x_hi);
    const bool any_c = HAS_GY && (check_low || check_high);

    float32x4_t acc_l = zero, acc_r = zero;
    float64x2_t acc_dt = vdupq_n_f64(0.0);

    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        const float32x4_t xv     = vld1q_f32(xp + k);
        const float32x4_t fl_raw = vsubq_f32(xv, vxc);
        const float32x4_t fr_raw = vsubq_f32(xv, vxc1);
        const float32x4_t vv     = vbslq_f32(
            vcleq_f32(fl_raw, vnegq_f32(fr_raw)),
            vaddq_f32(vvc, vmulq_f32(va, fl_raw)),
            vaddq_f32(vvc1, vmulq_f32(va, fr_raw)));
        float32x4_t gy       = HAS_GY ? vld1q_f32(gyp + k) : zero;
        const float32x4_t gl = HAS_GL ? vld1q_f32(glp + k) : zero;
        if (any_c) {
            const float32x4_t yv = vaddq_f32(xv, vmulq_f32(vmulq_f32(vv, vt), vphi));
            uint32x4_t held = vdupq_n_u32(0);
            if (check_low)  held = vorrq_u32(held, vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)));
            if (check_high) held = vorrq_u32(held, vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)));
            gy = vbslq_f32(held, zero, gy);
        }
        const float32x4_t v_end  = vmulq_f32(vv, vg);
        const float32x4_t weight = HAS_GL ? vfmaq_f32(vmulq_f32(gy, v_end), gl, va) : vmulq_f32(gy, v_end);
        acc_dt = vaddq_f64(acc_dt, vcvt_f64_f32(vget_low_f32(weight)));
        acc_dt = vaddq_f64(acc_dt, vcvt_f64_f32(vget_high_f32(weight)));

        const float32x4_t tilt = vmulq_f32(vv, vtilt_c);
        const float32x4_t fl   = vmulq_f32(fl_raw, vinv_h);
        const float32x4_t fr   = vmulq_f32(vsubq_f32(vxc1, xv), vinv_h);
        float32x4_t own_l = vmulq_f32(gy, vsubq_f32(vmulq_f32(fr, vflat), tilt));
        float32x4_t own_r = vmulq_f32(gy, vfmaq_f32(tilt, fl, vflat));
        if (HAS_GL) {
            const float32x4_t stays = vmulq_f32(gl, vgl_c);
            own_l = vsubq_f32(own_l, stays);
            own_r = vaddq_f32(own_r, stays);
        }
        acc_l = vaddq_f32(acc_l, own_l);
        acc_r = vaddq_f32(acc_r, own_r);
        if (NEED_X) vst1q_f32(dxp + k, vmulq_f32(gy, vg));
    }
    float ol = vaddvq_f32(acc_l), or_ = vaddvq_f32(acc_r);
    double wt = vaddvq_f64(acc_dt);
    for (; k < n; ++k) {
        const float x = xp[k];
        const float fl_r = x - xc, fr_r = x - xc1;
        const float v = (fl_r <= -fr_r) ? (vc + a * fl_r) : (vc1 + a * fr_r);
        float gy_v = HAS_GY ? gyp[k] : 0.0f;
        const float gl_v = HAS_GL ? glp[k] : 0.0f;
        if (any_c) {
            const float y = x + (v * t_val) * phi_s;
            if ((check_low && x >= x_lo && y < x_lo) || (check_high && x <= x_hi && y > x_hi)) gy_v = 0.0f;
        }
        const float v_end = v * g_stay;
        const float w = HAS_GL ? (gy_v * v_end + gl_v * a) : (gy_v * v_end);
        wt += (double)w;
        const float flat = t_val * phi_s, tilt = (v * inv_h) * t_val * t_val * psi_s;
        const float fl = fl_r * inv_h, fr = (xc1 - x) * inv_h;
        float tl = gy_v * (fr * flat - tilt), tr = gy_v * (fl * flat + tilt);
        if (HAS_GL) { const float st = gl_v * t_val * inv_h; tl -= st; tr += st; }
        ol += tl; or_ += tr;
        if (NEED_X) dxp[k] = gy_v * g_stay;
    }
    out_own_l  += ol;
    out_own_r  += or_;
    out_weight += wt;
}

template <bool HAS_GY, bool HAS_GL, bool NEED_X, bool DIR_RIGHT>
DW_NOINLINE void grad_leaf_leave_run_f32(
    const float* __restrict__ xp, const float* __restrict__ gyp, const float* __restrict__ glp,
    const int64_t n, const float xc, const float xc1, const float vc, const float vc1, const float a,
    const float h_own, const float x_ah, const float V_ah, const float C_t,
    const float x0, const float v0, const float a0, const float h_last,
    const bool check_low, const bool check_high, const float x_lo, const float x_hi,
    const bool gamma_is_small, const int psi_mode,
    float& out_own_l, float& out_own_r, float& out_last_l, float& out_last_r,
    float& out_through, double& out_weight, float* __restrict__ dxp) {
    constexpr int TILE = 256;
    alignas(64) float se_buf[TILE];
    alignas(64) float ddv_buf[TILE];
    alignas(64) float gam_buf[TILE];
    alignas(64) float inv_v_buf[TILE];

    const float inv_a   = (a != 0.0f) ? (1.0f / a) : 0.0f;
    const float inv_ho  = 1.0f / h_own;
    const float inv_Vah = 1.0f / V_ah;
    const float inv_v0  = 1.0f / v0;
    const float inv_hl  = 1.0f / h_last;
    const bool any_c    = HAS_GY && (check_low || check_high);

    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t acc_ol = zero, acc_or = zero;
    float32x4_t acc_ll = zero, acc_lr = zero, acc_thr = zero;
    float64x2_t acc_dt = vdupq_n_f64(0.0);

    for (int64_t base = 0; base < n; base += TILE) {
        const int m_tot = (int)std::min<int64_t>(TILE, n - base);
        const int m4 = m_tot & ~3;
        const float* txp  = xp + base;
        const float* tgyp = HAS_GY ? (gyp + base) : nullptr;
        const float* tglp = HAS_GL ? (glp + base) : nullptr;
        float* tdxp       = NEED_X ? (dxp + base) : nullptr;

        if (m4 > 0) {
            // ---- PASS 1: log1p + gamma -> se_buf, ddv_buf, gam_buf ----
            const float32x4_t one    = vdupq_n_f32(1.0f);
            const float32x4_t vxc    = vdupq_n_f32(xc);
            const float32x4_t vxc1   = vdupq_n_f32(xc1);
            const float32x4_t vvc    = vdupq_n_f32(vc);
            const float32x4_t vvc1   = vdupq_n_f32(vc1);
            const float32x4_t va     = vdupq_n_f32(a);
            const float32x4_t vinv_a = vdupq_n_f32(inv_a);
            const float32x4_t vx_ah  = vdupq_n_f32(x_ah);
            const float32x4_t vCt    = vdupq_n_f32(C_t);

            if (gamma_is_small) {
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv     = vld1q_f32(txp + k);
                    const float32x4_t fl_raw = vsubq_f32(xv, vxc);
                    const float32x4_t fr_raw = vsubq_f32(xv, vxc1);
                    const float32x4_t vv     = vbslq_f32(
                        vcleq_f32(fl_raw, vnegq_f32(fr_raw)),
                        vaddq_f32(vvc, vmulq_f32(va, fl_raw)),
                        vaddq_f32(vvc1, vmulq_f32(va, fr_raw)));
                    const float32x4_t dx  = vsubq_f32(vx_ah, xv);
                    float32x4_t ddv;
                    if (HAS_GL || NEED_X) {
                        const float32x4_t inv_v = vdivq_f32(one, vv);
                        vst1q_f32(inv_v_buf + k, inv_v);
                        ddv = vmulq_f32(dx, inv_v);
                    } else {
                        ddv = vdivq_f32(dx, vv);
                    }
                    const float32x4_t u   = vmulq_f32(va, ddv);
                    const float32x4_t tau = neon::tau_f32(ddv, u, vinv_a);
                    const float32x4_t se  = vmaxq_f32(vsubq_f32(vCt, tau), zero);
                    const float32x4_t gam = neon::gamma_small_f32(u);
                    vst1q_f32(se_buf + k,  se);
                    vst1q_f32(ddv_buf + k, ddv);
                    vst1q_f32(gam_buf + k, gam);
                }
            } else {
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv     = vld1q_f32(txp + k);
                    const float32x4_t fl_raw = vsubq_f32(xv, vxc);
                    const float32x4_t fr_raw = vsubq_f32(xv, vxc1);
                    const float32x4_t vv     = vbslq_f32(
                        vcleq_f32(fl_raw, vnegq_f32(fr_raw)),
                        vaddq_f32(vvc, vmulq_f32(va, fl_raw)),
                        vaddq_f32(vvc1, vmulq_f32(va, fr_raw)));
                    const float32x4_t dx  = vsubq_f32(vx_ah, xv);
                    float32x4_t ddv;
                    if (HAS_GL || NEED_X) {
                        const float32x4_t inv_v = vdivq_f32(one, vv);
                        vst1q_f32(inv_v_buf + k, inv_v);
                        ddv = vmulq_f32(dx, inv_v);
                    } else {
                        ddv = vdivq_f32(dx, vv);
                    }
                    const float32x4_t u   = vmulq_f32(va, ddv);
                    float32x4_t l1p, lhi, llo;
                    const float32x4_t tau = neon::tau_f32(ddv, u, vinv_a, &l1p, &lhi, &llo);
                    const float32x4_t se  = vmaxq_f32(vsubq_f32(vCt, tau), zero);
                    const float32x4_t gam = neon::gamma_f32(u, l1p, lhi, llo);
                    vst1q_f32(se_buf + k,  se);
                    vst1q_f32(ddv_buf + k, ddv);
                    vst1q_f32(gam_buf + k, gam);
                }
            }

            // ---- PASS 2: exp + phi1 + psi + register accumulation ----
            const float32x4_t vinv_ho = vdupq_n_f32(inv_ho);
            const float32x4_t vinv_Va = vdupq_n_f32(inv_Vah);
            const float32x4_t vx0     = vdupq_n_f32(x0);
            const float32x4_t vv0     = vdupq_n_f32(v0);
            const float32x4_t vinv_v0 = vdupq_n_f32(inv_v0);
            const float32x4_t va0     = vdupq_n_f32(a0);
            const float32x4_t vinv_hl = vdupq_n_f32(inv_hl);
            const float32x4_t vv0_hl  = vdupq_n_f32(v0 * inv_hl);
            const float32x4_t vmax_e  = vdupq_n_f32(80.0f);
            const float32x4_t vxlo    = vdupq_n_f32(x_lo);
            const float32x4_t vxhi    = vdupq_n_f32(x_hi);
            const float32x4_t vda     = vdupq_n_f32(a0 - a);

            auto run_pass2 = [&](auto pmode_tag) {
                constexpr int PMODE = decltype(pmode_tag)::value;
                for (int k = 0; k < m4; k += 4) {
                    const float32x4_t xv     = vld1q_f32(txp + k);
                    const float32x4_t se     = vld1q_f32(se_buf + k);
                    const float32x4_t ddv    = vld1q_f32(ddv_buf + k);
                    const float32x4_t gam    = vld1q_f32(gam_buf + k);
                    float32x4_t gy           = HAS_GY ? vld1q_f32(tgyp + k) : zero;
                    const float32x4_t gl     = HAS_GL ? vld1q_f32(tglp + k) : zero;

                    const float32x4_t z_last = vminq_f32(vmulq_f32(va0, se), vmax_e);
                    float32x4_t growth, phi_last, psi_last;
                    if constexpr (PMODE < 3) {
                        neon::exp_phi1_psi_mode_f32(z_last, PMODE, growth, phi_last, psi_last);
                    } else {
                        neon::exp_phi1_psi_f32(z_last, growth, phi_last, psi_last);
                    }

                    if (any_c) {
                        const float32x4_t yv = vaddq_f32(vx0, vmulq_f32(vmulq_f32(vv0, se), phi_last));
                        uint32x4_t held = vdupq_n_u32(0);
                        if (check_low)  held = vorrq_u32(held, vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)));
                        if (check_high) held = vorrq_u32(held, vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)));
                        gy = vbslq_f32(held, zero, gy);
                    }
                    const float32x4_t v_end  = vmulq_f32(vv0, growth);
                    const float32x4_t weight = HAS_GL ? vfmaq_f32(vmulq_f32(gy, v_end), gl, va0) : vmulq_f32(gy, v_end);
                    acc_dt = vaddq_f64(acc_dt, vcvt_f64_f32(vget_low_f32(weight)));
                    acc_dt = vaddq_f64(acc_dt, vcvt_f64_f32(vget_high_f32(weight)));

                    const float32x4_t dx       = vsubq_f32(vx_ah, xv);
                    const float32x4_t tilt_own = vmulq_f32(vmulq_f32(vmulq_f32(dx, vinv_ho), ddv), gam);
                    const float32x4_t fl       = vmulq_f32(vsubq_f32(xv, vxc), vinv_ho);
                    const float32x4_t fr       = vmulq_f32(vsubq_f32(vxc1, xv), vinv_ho);
                    const float32x4_t carried  = vmulq_f32(weight, vinv_Va);
                    float32x4_t own_l = vmulq_f32(carried, vsubq_f32(vmulq_f32(fr, ddv), tilt_own));
                    float32x4_t own_r = vmulq_f32(carried, vfmaq_f32(tilt_own, fl, ddv));
                    if (HAS_GL) {
                        const float32x4_t there = vmulq_f32(gl, vld1q_f32(inv_v_buf + k));
                        own_l = vfmsq_f32(own_l, there, fr);
                        own_r = vfmsq_f32(own_r, there, fl);
                    }
                    acc_ol = vaddq_f32(acc_ol, own_l);
                    acc_or = vaddq_f32(acc_or, own_r);

                    const float32x4_t flat_last = vmulq_f32(se, phi_last);
                    const float32x4_t tilt_last = vmulq_f32(vmulq_f32(vv0_hl, vmulq_f32(se, se)), psi_last);
                    float32x4_t last_l = DIR_RIGHT ? vmulq_f32(gy, vsubq_f32(flat_last, tilt_last))
                                                   : vnegq_f32(vmulq_f32(gy, tilt_last));
                    float32x4_t last_r = DIR_RIGHT ? vmulq_f32(gy, tilt_last)
                                                   : vmulq_f32(gy, vaddq_f32(flat_last, tilt_last));
                    if (HAS_GL) {
                        const float32x4_t entry = vmulq_f32(gl, vinv_v0);
                        const float32x4_t stays = vmulq_f32(vmulq_f32(gl, se), vinv_hl);
                        if (DIR_RIGHT) {
                            last_l = vaddq_f32(last_l, vsubq_f32(entry, stays));
                            last_r = vaddq_f32(last_r, stays);
                        } else {
                            last_l = vsubq_f32(last_l, stays);
                            last_r = vaddq_f32(last_r, vaddq_f32(entry, stays));
                        }
                    }
                    acc_ll  = vaddq_f32(acc_ll, last_l);
                    acc_lr  = vaddq_f32(acc_lr, last_r);
                    acc_thr = DIR_RIGHT ? vaddq_f32(acc_thr, weight) : vsubq_f32(acc_thr, weight);

                    if (NEED_X) {
                        const float32x4_t inv_v = vld1q_f32(inv_v_buf + k);
                        float32x4_t dx_out = vmulq_f32(gy, vmulq_f32(v_end, inv_v));
                        if (HAS_GL) dx_out = vfmaq_f32(dx_out, gl, vmulq_f32(vda, inv_v));
                        vst1q_f32(tdxp + k, dx_out);
                    }
                }
            };
            if (psi_mode == 0)      run_pass2(std::integral_constant<int, 0>{});
            else if (psi_mode == 1) run_pass2(std::integral_constant<int, 1>{});
            else if (psi_mode == 2) run_pass2(std::integral_constant<int, 2>{});
            else                    run_pass2(std::integral_constant<int, 3>{});
        }

        // Scalar tail (at most 3 points at end of run)
        for (int k = m4; k < m_tot; ++k) {
            const float x = txp[k];
            const float fl_r = x - xc, fr_r = x - xc1;
            const float v = (fl_r <= -fr_r) ? (vc + a * fl_r) : (vc1 + a * fr_r);
            float gy_v = HAS_GY ? tgyp[k] : 0.0f;
            const float gl_v = HAS_GL ? tglp[k] : 0.0f;
            const float dx = x_ah - x;
            const float ddv = dx / v;
            const float u = a * ddv;
            const float tau = ddv * lam(u);
            float se = C_t - tau;
            if (se < 0.0f) se = 0.0f;
            const float z_last = clamp_exponent(a0 * se);
            const float g = m_exp(z_last);
            float ph, ps;
            phi1_and_psi(z_last, &g, &ph, &ps);
            if (any_c) {
                const float y = x0 + v0 * se * ph;
                if ((check_low && x >= x_lo && y < x_lo) || (check_high && x <= x_hi && y > x_hi)) gy_v = 0.0f;
            }
            const float v_end = v0 * g;
            const float w = HAS_GL ? (gy_v * v_end + gl_v * a0) : (gy_v * v_end);
            out_weight += (double)w;
            const float tilt_o = (dx * inv_ho) * ddv * gamma(u);
            const float fl = fl_r * inv_ho, fr = (xc1 - x) * inv_ho;
            const float car = w * inv_Vah;
            float ol = car * (fr * ddv - tilt_o), or_ = car * (fl * ddv + tilt_o);
            if (HAS_GL) { const float th = gl_v / v; ol -= th * fr; or_ -= th * fl; }
            out_own_l += ol; out_own_r += or_;
            const float flat_l = se * ph, tilt_l = (v0 * inv_hl) * se * se * ps;
            float ll = gy_v * ((DIR_RIGHT ? flat_l : 0.0f) - tilt_l);
            float lr = gy_v * ((DIR_RIGHT ? 0.0f : flat_l) + tilt_l);
            if (HAS_GL) {
                const float en = gl_v * inv_v0, st = gl_v * se * inv_hl;
                ll += (DIR_RIGHT ? en : 0.0f) - st;
                lr += (DIR_RIGHT ? 0.0f : en) + st;
            }
            out_last_l += ll; out_last_r += lr;
            out_through += DIR_RIGHT ? w : -w;
            if (NEED_X) {
                float dxo = gy_v * (v_end / v);
                if (HAS_GL) dxo += gl_v * (a0 - a) / v;
                tdxp[k] = dxo;
            }
        }
    }

    out_own_l   += vaddvq_f32(acc_ol);
    out_own_r   += vaddvq_f32(acc_or);
    out_last_l  += vaddvq_f32(acc_ll);
    out_last_r  += vaddvq_f32(acc_lr);
    out_through += vaddvq_f32(acc_thr);
    out_weight  += vaddvq_f64(acc_dt);
}

// L1-tiled, stay-filtered, 4-wide NEON backward kernel for UNSORTED points (f32).
// Replaces the 100% scalar fallback on unsorted float32 inputs:
// - Stay points execute in 4-wide NEON using precomputed growth_stay/phi_stay/psi_stay (0 log, 0 exp).
// - Candidate-leaving points are compacted in L1 for contiguous 4-wide NEON lam_f32 + gamma_f32,
//   branchless search_m ONLY for points that actually leave, and contiguous 4-wide NEON exp_phi1_psi_f32.
template <bool HAS_GY, bool HAS_GL, bool NEED_X>
DW_NOINLINE void grad_leaf_general_f32(
    const float* __restrict__ x_row, const float* __restrict__ gy_row, const float* __restrict__ gl_row,
    const int64_t start, const int64_t stop, const CpuField<float>& f,
    float* __restrict__ dV_b, float* __restrict__ ends_b, double& weight_acc, float* __restrict__ dx_row) {
    constexpr int TILE = 256;
    const int nc = f.nc;
    const float t_val = f.t;
    const float t2 = t_val * t_val;
    const float32x4_t zero   = vdupq_n_f32(0.0f);
    const float32x4_t one    = vdupq_n_f32(1.0f);
    const float32x4_t vt     = vdupq_n_f32(t_val);
    const float32x4_t vt2    = vdupq_n_f32(t2);
    const float32x4_t vmax_e = vdupq_n_f32(80.0f);
    const float32x4_t vxlo   = vdupq_n_f32(f.verts[0]);
    const float32x4_t vxhi   = vdupq_n_f32(f.verts[nc]);
    const float32x4_t vxmin  = vdupq_n_f32(f.xmin);
    const float32x4_t vw     = vdupq_n_f32(f.width);
    const float32x4_t vcmaxf = vdupq_n_f32((float)(nc - 1));
    const bool check_low  = HAS_GY && f.contained && (f.V[0] >= 0.0f);
    const bool check_high = HAS_GY && f.contained && (f.V[nc] <= 0.0f);
    const bool any_c      = check_low || check_high;
    const bool uniform    = f.uniform;
    const float inv_w_u   = uniform ? (1.0f / f.width) : 0.0f;

    alignas(64) int      cand_idx[TILE + 4];
    alignas(64) int      cand_c[TILE + 4];
    alignas(64) int      cand_k[TILE + 4];
    alignas(64) uint8_t  cand_r[TILE + 4];
    alignas(64) float    cand_x[TILE + 4];
    alignas(64) float    cand_v[TILE + 4];
    alignas(64) float    cand_a[TILE + 4];
    alignas(64) float    cand_dx[TILE + 4];
    alignas(64) float    cand_gy[TILE + 4];
    alignas(64) float    cand_gl[TILE + 4];
    alignas(64) float    cand_ddv[TILE + 4];
    alignas(64) float    cand_tau[TILE + 4];
    alignas(64) float    cand_atau[TILE + 4];
    alignas(64) float    cand_gam[TILE + 4];
    alignas(64) uint32_t cand_lvs[TILE + 4];

    alignas(64) int     lv_idx[TILE + 4];
    alignas(64) int     lv_c[TILE + 4];
    alignas(64) int     lv_m[TILE + 4];
    alignas(64) uint8_t lv_r[TILE + 4];
    alignas(64) float   lv_x[TILE + 4];
    alignas(64) float   lv_v[TILE + 4];
    alignas(64) float   lv_a[TILE + 4];
    alignas(64) float   lv_xc[TILE + 4];
    alignas(64) float   lv_xc1[TILE + 4];
    alignas(64) float   lv_inv_ho[TILE + 4];
    alignas(64) float   lv_dx[TILE + 4];
    alignas(64) float   lv_Vah[TILE + 4];
    alignas(64) float   lv_ddv[TILE + 4];
    alignas(64) float   lv_gam[TILE + 4];
    alignas(64) float   lv_x0[TILE + 4];
    alignas(64) float   lv_v0[TILE + 4];
    alignas(64) float   lv_se[TILE + 4];
    alignas(64) float   lv_a0[TILE + 4];
    alignas(64) float   lv_inv_hl[TILE + 4];
    alignas(64) float   lv_gy[TILE + 4];
    alignas(64) float   lv_gl[TILE + 4];

    float64x2_t acc_dt = vdupq_n_f64(0.0);
    int last_m = 0;

    auto finish_stay_scalar = [&](const int idx, const int cl, const float xl, const float vl, const float al,
                                  float gyl, const float gll) {
        const float ph = f.phi_stay[cl], gr = f.growth_stay[cl], ps = f.psi_stay[cl];
        if (any_c) {
            const float yv = xl + (vl * t_val) * ph;
            if ((check_low && xl >= f.verts[0] && yv < f.verts[0]) ||
                (check_high && xl <= f.verts[nc] && yv > f.verts[nc])) gyl = 0.0f;
        }
        const float v_end = vl * gr;
        const float w = HAS_GL ? (gyl * v_end + gll * al) : (gyl * v_end);
        weight_acc += (double)w;
        const float inv_h = uniform ? inv_w_u : (1.0f / (f.verts[cl + 1] - f.verts[cl]));
        const float fl = (xl - f.verts[cl]) * inv_h;
        const float fr = (f.verts[cl + 1] - xl) * inv_h;
        const float flat = t_val * ph;
        const float tilt = (vl * inv_h) * t2 * ps;
        float ol = gyl * (fr * flat - tilt);
        float or_ = gyl * (fl * flat + tilt);
        if (HAS_GL) {
            const float st = gll * t_val * inv_h;
            ol -= st;
            or_ += st;
        }
        dV_b[cl]     += ol;
        dV_b[cl + 1] += or_;
        if (NEED_X) dx_row[idx] = gyl * gr;
    };

    for (int64_t base = start; base < stop; base += TILE) {
        const int m_tot = (int)std::min<int64_t>(TILE, stop - base);
        const float* txp  = x_row + base;
        const float* tgyp = HAS_GY ? (gy_row + base) : nullptr;
        const float* tglp = HAS_GL ? (gl_row + base) : nullptr;
        float* tdxp       = NEED_X ? (dx_row + base) : nullptr;
        int n_cand = 0;

        // ---- PASS 1: vector cell_of + v(x) + stay-path (0 log, 0 exp) + compaction ----
        int k = 0;
        for (; k + 4 <= m_tot; k += 4) {
            const float32x4_t xv = vld1q_f32(txp + k);
            int c0, c1, c2, c3;
            if (uniform) {
                const float32x4_t qf = vrndmq_f32(vdivq_f32(vsubq_f32(xv, vxmin), vw));
                const float32x4_t qpos = vbslq_f32(vcgtq_f32(qf, zero), qf, zero);
                const float32x4_t qcl  = vbslq_f32(vcgeq_f32(qpos, vcmaxf), vcmaxf, qpos);
                const int32x4_t cv = vcvtq_s32_f32(qcl);
                c0 = vgetq_lane_s32(cv, 0); c1 = vgetq_lane_s32(cv, 1);
                c2 = vgetq_lane_s32(cv, 2); c3 = vgetq_lane_s32(cv, 3);
            } else {
                c0 = cell_of_cpu(txp[k + 0], f); c1 = cell_of_cpu(txp[k + 1], f);
                c2 = cell_of_cpu(txp[k + 2], f); c3 = cell_of_cpu(txp[k + 3], f);
            }
            const float32x4_t vxc  = {f.verts[c0],     f.verts[c1],     f.verts[c2],     f.verts[c3]};
            const float32x4_t vxc1 = {f.verts[c0 + 1], f.verts[c1 + 1], f.verts[c2 + 1], f.verts[c3 + 1]};
            const float32x4_t vvc  = {f.V[c0],         f.V[c1],         f.V[c2],         f.V[c3]};
            const float32x4_t vvc1 = {f.V[c0 + 1],     f.V[c1 + 1],     f.V[c2 + 1],     f.V[c3 + 1]};
            const float32x4_t av   = {f.slope[c0],     f.slope[c1],     f.slope[c2],     f.slope[c3]};
            const float32x4_t trv  = {f.x_thresh_r[c0], f.x_thresh_r[c1], f.x_thresh_r[c2], f.x_thresh_r[c3]};
            const float32x4_t tlv  = {f.x_thresh_l[c0], f.x_thresh_l[c1], f.x_thresh_l[c2], f.x_thresh_l[c3]};

            const float32x4_t fl_raw = vsubq_f32(xv, vxc);
            const float32x4_t fr_raw = vsubq_f32(xv, vxc1);
            const float32x4_t vv = vbslq_f32(
                vcleq_f32(fl_raw, vnegq_f32(fr_raw)),
                vaddq_f32(vvc, vmulq_f32(av, fl_raw)),
                vaddq_f32(vvc1, vmulq_f32(av, fr_raw)));

            const uint32x4_t is_pos  = vcgtq_f32(vv, zero);
            const uint32x4_t is_zero = vceqq_f32(vv, zero);
            const uint32x4_t stay_m  = vorrq_u32(is_zero, vbslq_u32(is_pos, vcltq_f32(xv, trv), vcgtq_f32(xv, tlv)));
            const uint32_t min_stay = vminvq_u32(stay_m);

            if (min_stay == ~0u) {
                // Fast path: all 4 lanes stay -> pure 4-wide NEON (0 log, 0 exp)!
                const float32x4_t phs = {f.phi_stay[c0],    f.phi_stay[c1],    f.phi_stay[c2],    f.phi_stay[c3]};
                const float32x4_t grs = {f.growth_stay[c0], f.growth_stay[c1], f.growth_stay[c2], f.growth_stay[c3]};
                const float32x4_t pss = {f.psi_stay[c0],    f.psi_stay[c1],    f.psi_stay[c2],    f.psi_stay[c3]};
                float32x4_t gy = HAS_GY ? vld1q_f32(tgyp + k) : zero;
                const float32x4_t gl = HAS_GL ? vld1q_f32(tglp + k) : zero;
                if (any_c) {
                    const float32x4_t yv = vaddq_f32(xv, vmulq_f32(vmulq_f32(vv, vt), phs));
                    uint32x4_t held = vdupq_n_u32(0);
                    if (check_low)  held = vorrq_u32(held, vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)));
                    if (check_high) held = vorrq_u32(held, vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)));
                    gy = vbslq_f32(held, zero, gy);
                }
                const float32x4_t v_end = vmulq_f32(vv, grs);
                const float32x4_t wv = HAS_GL ? vfmaq_f32(vmulq_f32(gy, v_end), gl, av) : vmulq_f32(gy, v_end);
                acc_dt = vaddq_f64(acc_dt, vcvt_f64_f32(vget_low_f32(wv)));
                acc_dt = vaddq_f64(acc_dt, vcvt_f64_f32(vget_high_f32(wv)));
                const float32x4_t inv_h = uniform ? vdupq_n_f32(inv_w_u) : vdivq_f32(one, vsubq_f32(vxc1, vxc));
                const float32x4_t fl = vmulq_f32(fl_raw, inv_h);
                const float32x4_t fr = vmulq_f32(vsubq_f32(vxc1, xv), inv_h);
                const float32x4_t flat = vmulq_f32(vt, phs);
                const float32x4_t tilt = vmulq_f32(vmulq_f32(vmulq_f32(vv, inv_h), vt2), pss);
                float32x4_t ol  = vmulq_f32(gy, vsubq_f32(vmulq_f32(fr, flat), tilt));
                float32x4_t or_ = vmulq_f32(gy, vfmaq_f32(tilt, fl, flat));
                if (HAS_GL) {
                    const float32x4_t st = vmulq_f32(vmulq_f32(gl, vt), inv_h);
                    ol  = vsubq_f32(ol, st);
                    or_ = vaddq_f32(or_, st);
                }
                float ol_a[4], or_a[4];
                vst1q_f32(ol_a, ol); vst1q_f32(or_a, or_);
                dV_b[c0] += ol_a[0]; dV_b[c0 + 1] += or_a[0];
                dV_b[c1] += ol_a[1]; dV_b[c1 + 1] += or_a[1];
                dV_b[c2] += ol_a[2]; dV_b[c2 + 1] += or_a[2];
                dV_b[c3] += ol_a[3]; dV_b[c3 + 1] += or_a[3];
                if (NEED_X) vst1q_f32(tdxp + k, vmulq_f32(gy, grs));
                continue;
            }

            const int cs[4] = {c0, c1, c2, c3};
            float v_arr[4], a_arr[4];
            uint32_t stay_arr[4];
            vst1q_f32(v_arr, vv);
            vst1q_f32(a_arr, av);
            vst1q_u32(stay_arr, stay_m);
            for (int l = 0; l < 4; ++l) {
                const int cl = cs[l];
                const float xl = txp[k + l];
                const float vl = v_arr[l];
                const float al = a_arr[l];
                const float gyl = HAS_GY ? tgyp[k + l] : 0.0f;
                const float gll = HAS_GL ? tglp[k + l] : 0.0f;
                if (stay_arr[l]) {
                    finish_stay_scalar((int)(base + k + l), cl, xl, vl, al, gyl, gll);
                } else {
                    const bool rl = vl > 0.0f;
                    const int kl = cl + (rl ? 1 : 0);
                    if ((vl != 0.0f) && (f.V[kl] * vl > 0.0f) && (rl ? cl < nc - 1 : cl > 0)) {
                        const int j = n_cand++;
                        cand_idx[j] = (int)(base + k + l);
                        cand_c[j]   = cl;
                        cand_k[j]   = kl;
                        cand_r[j]   = rl ? 1 : 0;
                        cand_x[j]   = xl;
                        cand_v[j]   = vl;
                        cand_a[j]   = al;
                        cand_dx[j]  = f.verts[kl] - xl;
                        cand_gy[j]  = gyl;
                        cand_gl[j]  = gll;
                    } else {
                        finish_stay_scalar((int)(base + k + l), cl, xl, vl, al, gyl, gll);
                    }
                }
            }
        }
        // Tail < 4 points
        for (; k < m_tot; ++k) {
            grad_point_cpu<float, HAS_GY, HAS_GL, NEED_X>(
                txp[k], f, HAS_GY ? tgyp[k] : 0.0f, HAS_GL ? tglp[k] : 0.0f,
                last_m, dV_b, ends_b, weight_acc, NEED_X ? (tdxp + k) : nullptr);
        }

        if (n_cand == 0) continue;

        const int n_cand4 = (n_cand + 3) & ~3;
        for (int j = n_cand; j < n_cand4; ++j) {
            cand_v[j] = 1.0f; cand_a[j] = 0.0f; cand_dx[j] = 0.0f;
        }

        // ---- PASS 2: contiguous 4-wide NEON lam_f32 + gamma_f32 on candidates ----
        const float32x4_t vneg1 = vdupq_n_f32(-1.0f);
        for (int j = 0; j < n_cand4; j += 4) {
            const float32x4_t dxv  = vld1q_f32(cand_dx + j);
            const float32x4_t vv   = vld1q_f32(cand_v + j);
            const float32x4_t av   = vld1q_f32(cand_a + j);
            const float32x4_t ddv  = vdivq_f32(dxv, vv);
            const float32x4_t uv   = vmulq_f32(av, ddv);
            const uint32x4_t ok    = vcgtq_f32(uv, vneg1);
            const float32x4_t us   = vbslq_f32(ok, uv, zero);
            float32x4_t l1p, lm, lhi, llo;
            neon::log1p_lam_f32(us, l1p, lm, &lhi, &llo);
            const float32x4_t tauv = vmulq_f32(ddv, lm);
            const uint32x4_t lvs   = vandq_u32(ok, vcleq_f32(tauv, vt));
            const float32x4_t gamv = neon::gamma_f32(us, l1p, lhi, llo);
            vst1q_f32(cand_ddv + j, ddv);
            vst1q_f32(cand_tau + j, tauv);
            vst1q_f32(cand_atau + j, vmulq_f32(av, tauv));
            vst1q_f32(cand_gam + j, gamv);
            vst1q_u32(cand_lvs + j, lvs);
        }

        int n_lv = 0;
        for (int j = 0; j < n_cand; ++j) {
            if (!cand_lvs[j]) {
                finish_stay_scalar(cand_idx[j], cand_c[j], cand_x[j], cand_v[j], cand_a[j], cand_gy[j], cand_gl[j]);
                continue;
            }
            if (cand_atau[j] > 79.0f) {
                grad_point_cpu<float, HAS_GY, HAS_GL, NEED_X>(
                    cand_x[j], f, cand_gy[j], cand_gl[j], last_m, dV_b, ends_b, weight_acc,
                    NEED_X ? (dx_row + cand_idx[j]) : nullptr);
                continue;
            }
            const int cl = cand_c[j];
            const int kl = cand_k[j];
            const bool rl = cand_r[j] != 0;
            const float spare = t_val - cand_tau[j];
            const float clk = rl ? (f.Q[kl] + spare) : (f.Q[kl] - spare);
            const int lo = rl ? cl + 1 : f.stop_left[cl];
            const int hi = rl ? f.stop_right[cl + 1 < nc ? cl + 1 : nc] : cl - 1;
            const int ml = search_m(f.Q, clk, lo, hi);
            const int ke = ml + (rl ? 0 : 1);
            float se = rl ? (clk - f.Q[ke]) : (f.Q[ke] - clk);
            if (se < 0.0f) se = 0.0f;
            const int p = n_lv++;
            lv_idx[p]    = cand_idx[j];
            lv_c[p]      = cl;
            lv_m[p]      = ml;
            lv_r[p]      = rl ? 1 : 0;
            lv_x[p]      = cand_x[j];
            lv_v[p]      = cand_v[j];
            lv_a[p]      = cand_a[j];
            lv_xc[p]     = f.verts[cl];
            lv_xc1[p]    = f.verts[cl + 1];
            lv_inv_ho[p] = uniform ? inv_w_u : (1.0f / (f.verts[cl + 1] - f.verts[cl]));
            lv_dx[p]     = cand_dx[j];
            lv_Vah[p]    = f.V[kl];
            lv_ddv[p]    = cand_ddv[j];
            lv_gam[p]    = cand_gam[j];
            lv_x0[p]     = f.verts[ke];
            lv_v0[p]     = f.V[ke];
            lv_se[p]     = se;
            lv_a0[p]     = f.slope[ml];
            lv_inv_hl[p] = uniform ? inv_w_u : (1.0f / (f.verts[ml + 1] - f.verts[ml]));
            lv_gy[p]     = cand_gy[j];
            lv_gl[p]     = cand_gl[j];
        }
        if (n_lv == 0) continue;

        const int n_lv4 = (n_lv + 3) & ~3;
        for (int p = n_lv; p < n_lv4; ++p) {
            lv_x[p] = 0.0f; lv_v[p] = 1.0f; lv_a[p] = 0.0f; lv_xc[p] = 0.0f; lv_xc1[p] = 1.0f;
            lv_inv_ho[p] = 1.0f; lv_dx[p] = 0.0f; lv_Vah[p] = 1.0f; lv_ddv[p] = 0.0f; lv_gam[p] = 0.5f;
            lv_x0[p] = 0.0f; lv_v0[p] = 1.0f; lv_se[p] = 0.0f; lv_a0[p] = 0.0f; lv_inv_hl[p] = 1.0f;
            lv_gy[p] = 0.0f; lv_gl[p] = 0.0f; lv_r[p] = 0;
        }

        // ---- PASS 3: contiguous 4-wide NEON exp_phi1_psi_f32 on leaving points ----
        for (int p = 0; p < n_lv4; p += 4) {
            const float32x4_t xv     = vld1q_f32(lv_x + p);
            const float32x4_t x0v    = vld1q_f32(lv_x0 + p);
            const float32x4_t v0v    = vld1q_f32(lv_v0 + p);
            const float32x4_t sev    = vld1q_f32(lv_se + p);
            const float32x4_t a0v    = vld1q_f32(lv_a0 + p);
            float32x4_t gy           = HAS_GY ? vld1q_f32(lv_gy + p) : zero;
            const float32x4_t gl     = HAS_GL ? vld1q_f32(lv_gl + p) : zero;

            const float32x4_t z_last = vminq_f32(vmulq_f32(a0v, sev), vmax_e);
            float32x4_t growth, phi_last, psi_last;
            neon::exp_phi1_psi_f32(z_last, growth, phi_last, psi_last);

            if (any_c) {
                const float32x4_t yv = vaddq_f32(x0v, vmulq_f32(vmulq_f32(v0v, sev), phi_last));
                uint32x4_t held = vdupq_n_u32(0);
                if (check_low)  held = vorrq_u32(held, vandq_u32(vcgeq_f32(xv, vxlo), vcltq_f32(yv, vxlo)));
                if (check_high) held = vorrq_u32(held, vandq_u32(vcleq_f32(xv, vxhi), vcgtq_f32(yv, vxhi)));
                gy = vbslq_f32(held, zero, gy);
            }
            const float32x4_t v_end  = vmulq_f32(v0v, growth);
            const float32x4_t weight = HAS_GL ? vfmaq_f32(vmulq_f32(gy, v_end), gl, a0v) : vmulq_f32(gy, v_end);

            const float32x4_t vxc    = vld1q_f32(lv_xc + p);
            const float32x4_t vxc1   = vld1q_f32(lv_xc1 + p);
            const float32x4_t inv_ho = vld1q_f32(lv_inv_ho + p);
            const float32x4_t dxv    = vld1q_f32(lv_dx + p);
            const float32x4_t ddv    = vld1q_f32(lv_ddv + p);
            const float32x4_t gam    = vld1q_f32(lv_gam + p);
            const float32x4_t carried = vdivq_f32(weight, vld1q_f32(lv_Vah + p));
            const float32x4_t fl     = vmulq_f32(vsubq_f32(xv, vxc), inv_ho);
            const float32x4_t fr     = vmulq_f32(vsubq_f32(vxc1, xv), inv_ho);
            const float32x4_t tilt_o = vmulq_f32(vmulq_f32(vmulq_f32(dxv, inv_ho), ddv), gam);
            float32x4_t own_l = vmulq_f32(carried, vsubq_f32(vmulq_f32(fr, ddv), tilt_o));
            float32x4_t own_r = vmulq_f32(carried, vfmaq_f32(tilt_o, fl, ddv));
            if (HAS_GL) {
                const float32x4_t there = vdivq_f32(gl, vld1q_f32(lv_v + p));
                own_l = vfmsq_f32(own_l, there, fr);
                own_r = vfmsq_f32(own_r, there, fl);
            }

            const float32x4_t inv_hl = vld1q_f32(lv_inv_hl + p);
            const float32x4_t flat_l = vmulq_f32(sev, phi_last);
            const float32x4_t tilt_l = vmulq_f32(vmulq_f32(vmulq_f32(v0v, inv_hl), vmulq_f32(sev, sev)), psi_last);
            const uint32x4_t rmask = {
                lv_r[p + 0] ? ~0u : 0u, lv_r[p + 1] ? ~0u : 0u,
                lv_r[p + 2] ? ~0u : 0u, lv_r[p + 3] ? ~0u : 0u,
            };
            float32x4_t last_l = vmulq_f32(gy, vsubq_f32(vbslq_f32(rmask, flat_l, zero), tilt_l));
            float32x4_t last_r = vmulq_f32(gy, vaddq_f32(vbslq_f32(rmask, zero, flat_l), tilt_l));
            if (HAS_GL) {
                const float32x4_t entry = vdivq_f32(gl, v0v);
                const float32x4_t stays = vmulq_f32(vmulq_f32(gl, sev), inv_hl);
                last_l = vsubq_f32(vaddq_f32(last_l, vbslq_f32(rmask, entry, zero)), stays);
                last_r = vaddq_f32(vaddq_f32(last_r, vbslq_f32(rmask, zero, entry)), stays);
            }

            float ol_a[4], or_a[4], ll_a[4], lr_a[4], w_a[4], dx_a[4];
            vst1q_f32(ol_a, own_l); vst1q_f32(or_a, own_r);
            vst1q_f32(ll_a, last_l); vst1q_f32(lr_a, last_r);
            vst1q_f32(w_a, weight);
            if (NEED_X) {
                const float32x4_t vv = vld1q_f32(lv_v + p);
                float32x4_t dxo = vmulq_f32(gy, vdivq_f32(v_end, vv));
                if (HAS_GL) dxo = vaddq_f32(dxo, vdivq_f32(vmulq_f32(gl, vsubq_f32(a0v, vld1q_f32(lv_a + p))), vv));
                vst1q_f32(dx_a, dxo);
            }
            const int lim = std::min(4, n_lv - p);
            for (int l = 0; l < lim; ++l) {
                const int cl = lv_c[p + l], ml = lv_m[p + l];
                const bool rl = lv_r[p + l] != 0;
                const float wl = w_a[l];
                dV_b[cl]     += ol_a[l];
                dV_b[cl + 1] += or_a[l];
                dV_b[ml]     += ll_a[l];
                dV_b[ml + 1] += lr_a[l];
                const float thr = rl ? wl : -wl;
                ends_b[rl ? cl + 1 : ml + 1] += thr;
                ends_b[rl ? ml : cl]         -= thr;
                weight_acc += (double)wl;
                if (NEED_X) dx_row[lv_idx[p + l]] = dx_a[l];
            }
        }
    }
    weight_acc += vgetq_lane_f64(acc_dt, 0) + vgetq_lane_f64(acc_dt, 1);
}

template <bool HAS_GY, bool HAS_GL, bool NEED_X>
inline void gradients_row_neon_f32(
    const float* __restrict__ x_row, const float* __restrict__ gy_row, const float* __restrict__ gl_row,
    const int64_t start, const int64_t stop, const CpuField<float>& f,
    float* __restrict__ dV_b, float* __restrict__ ends_b, double& weight_acc, float* __restrict__ dx_row,
    const bool known_sorted) {
    const int64_t n = stop - start;
    if (n <= 0) return;
    const bool sorted = known_sorted || is_nondecreasing_f32(x_row + start, n);
    if (!sorted) {
        grad_leaf_general_f32<HAS_GY, HAS_GL, NEED_X>(
            x_row, gy_row, gl_row, start, stop, f, dV_b, ends_b, weight_acc, dx_row);
        return;
    }

    const int nc = f.nc;
    const float t_val = f.t;
    const float x_lo = f.verts[0], x_hi = f.verts[nc];
    const bool check_low  = HAS_GY && f.contained && (f.V[0] >= 0.0f);
    const bool check_high = HAS_GY && f.contained && (f.V[nc] <= 0.0f);
    int last_m = 0;

    partition_monotone_runs_f32(
        x_row, start, stop, f,
        [&](const int c, const int64_t lo, const int64_t hi) {
            grad_leaf_stay_f32<HAS_GY, HAS_GL, NEED_X>(
                x_row + lo, HAS_GY ? (gy_row + lo) : nullptr, HAS_GL ? (gl_row + lo) : nullptr,
                hi - lo, f.verts[c], f.verts[c + 1], f.V[c], f.V[c + 1], f.slope[c],
                cell_width_cpu(c, f), t_val, f.growth_stay[c], f.phi_stay[c], f.psi_stay[c],
                check_low, check_high, x_lo, x_hi,
                dV_b[c], dV_b[c + 1], weight_acc, NEED_X ? (dx_row + lo) : nullptr);
        },
        [&](const int c, const int m, const bool dir_right, const int64_t lo, const int64_t hi) {
            const int k_ah = c + (dir_right ? 1 : 0);
            const int k_en = m + (dir_right ? 0 : 1);
            const float a = f.slope[c], a0 = f.slope[m];
            const float C_t = (float)((dir_right ? (double(f.Q[k_ah]) - double(f.Q[k_en]))
                                                 : (double(f.Q[k_en]) - double(f.Q[k_ah]))) + double(t_val));
            auto ep_info = [&](const float x, float& u_o, float& atau_o, float& zlast_o) {
                const float fl = x - f.verts[c], fr = x - f.verts[c + 1];
                const float v = (fl <= -fr) ? (f.V[c] + a * fl) : (f.V[c + 1] + a * fr);
                const float ddv = (f.verts[k_ah] - x) / v;
                u_o = a * ddv;
                const float tau = ddv * lam(u_o);
                atau_o = a * tau;
                float se = C_t - tau;
                if (se < 0.0f) se = 0.0f;
                zlast_o = clamp_exponent(a0 * se);
            };
            float u1, at1, z1, u2, at2, z2;
            ep_info(x_row[lo], u1, at1, z1);
            ep_info(x_row[hi - 1], u2, at2, z2);
            if (at1 > 79.0f || at2 > 79.0f) {
                for (int64_t k = lo; k < hi; ++k) {
                    grad_point_cpu<float, HAS_GY, HAS_GL, NEED_X>(
                        x_row[k], f, HAS_GY ? gy_row[k] : 0.0f, HAS_GL ? gl_row[k] : 0.0f,
                        last_m, dV_b, ends_b, weight_acc, NEED_X ? (dx_row + k) : nullptr);
                }
                return;
            }
            const float u_lo = std::min(u1, u2), u_hi = std::max(u1, u2);
            const float z_lo = std::min(z1, z2), z_hi = std::max(z1, z2);
            const bool gamma_is_small = (u_lo > -0.64f && u_hi < 1.84f);
            int psi_mode;
            if (z_lo > -0.34f && z_hi < 0.34f) psi_mode = 0;
            else if ((z_lo >= 1.0f || z_hi <= -1.5f) && z_lo > -1e18f) psi_mode = 1;
            else if (z_lo > -1e18f) psi_mode = 2;
            else psi_mode = 3;

            float thr = 0.0f;
            if (dir_right) {
                grad_leaf_leave_run_f32<HAS_GY, HAS_GL, NEED_X, true>(
                    x_row + lo, HAS_GY ? (gy_row + lo) : nullptr, HAS_GL ? (gl_row + lo) : nullptr,
                    hi - lo, f.verts[c], f.verts[c + 1], f.V[c], f.V[c + 1], a, cell_width_cpu(c, f),
                    f.verts[k_ah], f.V[k_ah], C_t,
                    f.verts[k_en], f.V[k_en], a0, cell_width_cpu(m, f),
                    check_low, check_high, x_lo, x_hi, gamma_is_small, psi_mode,
                    dV_b[c], dV_b[c + 1], dV_b[m], dV_b[m + 1], thr, weight_acc,
                    NEED_X ? (dx_row + lo) : nullptr);
                ends_b[c + 1] += thr;
                ends_b[m]     -= thr;
            } else {
                grad_leaf_leave_run_f32<HAS_GY, HAS_GL, NEED_X, false>(
                    x_row + lo, HAS_GY ? (gy_row + lo) : nullptr, HAS_GL ? (gl_row + lo) : nullptr,
                    hi - lo, f.verts[c], f.verts[c + 1], f.V[c], f.V[c + 1], a, cell_width_cpu(c, f),
                    f.verts[k_ah], f.V[k_ah], C_t,
                    f.verts[k_en], f.V[k_en], a0, cell_width_cpu(m, f),
                    check_low, check_high, x_lo, x_hi, gamma_is_small, psi_mode,
                    dV_b[c], dV_b[c + 1], dV_b[m], dV_b[m + 1], thr, weight_acc,
                    NEED_X ? (dx_row + lo) : nullptr);
                ends_b[m + 1] += thr;
                ends_b[c]     -= thr;
            }
        },
        [&](const int64_t k) {
            grad_point_cpu<float, HAS_GY, HAS_GL, NEED_X>(
                x_row[k], f, HAS_GY ? gy_row[k] : 0.0f, HAS_GL ? gl_row[k] : 0.0f,
                last_m, dV_b, ends_b, weight_acc, NEED_X ? (dx_row + k) : nullptr);
        });
}

// Fast zero-alloc NEON finiteness check (bit-mask exponent != all-1s; 16 floats/iter)
inline bool all_finite_f32_range(const float* p, const int64_t n) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    int64_t i = 0;
    uint32x4_t bad = vdupq_n_u32(0);
    for (; i + 16 <= n; i += 16) {
        uint32x4_t a0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i)),      exp_mask), exp_mask);
        uint32x4_t a1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i + 4)),  exp_mask), exp_mask);
        uint32x4_t a2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i + 8)),  exp_mask), exp_mask);
        uint32x4_t a3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i + 12)), exp_mask), exp_mask);
        bad = vorrq_u32(bad, vorrq_u32(vorrq_u32(a0, a1), vorrq_u32(a2, a3)));
    }
    for (; i + 4 <= n; i += 4) {
        uint32x4_t a0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i)), exp_mask), exp_mask);
        bad = vorrq_u32(bad, a0);
    }
    if (vmaxvq_u32(bad) != 0) return false;
    for (; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

inline bool all_finite_f64_range(const double* p, const int64_t n) {
    const uint64x2_t exp_mask = vdupq_n_u64(0x7ff0000000000000ull);
    int64_t i = 0;
    uint64x2_t bad = vdupq_n_u64(0);
    for (; i + 8 <= n; i += 8) {
        uint64x2_t a0 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vld1q_f64(p + i)),     exp_mask), exp_mask);
        uint64x2_t a1 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vld1q_f64(p + i + 2)), exp_mask), exp_mask);
        uint64x2_t a2 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vld1q_f64(p + i + 4)), exp_mask), exp_mask);
        uint64x2_t a3 = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(vld1q_f64(p + i + 6)), exp_mask), exp_mask);
        bad = vorrq_u64(bad, vorrq_u64(vorrq_u64(a0, a1), vorrq_u64(a2, a3)));
    }
    if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0) return false;
    for (; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

#else

inline bool all_finite_f32_range(const float* p, const int64_t n) {
    for (int64_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}
inline bool all_finite_f64_range(const double* p, const int64_t n) {
    for (int64_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
    return true;
}

#endif  // defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)

}  // namespace diffwarp
