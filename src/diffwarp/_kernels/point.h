// The flow of one point and its gradients, for the C++ kernel and for the CUDA one.
//
// This is `_cell_tables`, `_route`, `_flow`, `_flow_gradients` and `_add_whole_cells` of
// functional.py, with the same operations in the same order and the same names: first what is
// done once for every cell of a map (the crossing times, their running sum, the cells that
// stop a point), then what is done for every point, which reads those tables in `Field`.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#ifdef __CUDACC__
#define DW_FN __host__ __device__ __forceinline__
#else
#define DW_FN inline
#endif

namespace diffwarp {

// ---- the functions of <cmath>, by their C names, for the two precisions

DW_FN float m_exp(const float z) { return ::expf(z); }
DW_FN double m_exp(const double z) { return ::exp(z); }
DW_FN float m_expm1(const float z) { return ::expm1f(z); }
DW_FN double m_expm1(const double z) { return ::expm1(z); }
DW_FN float m_log1p(const float z) { return ::log1pf(z); }
DW_FN double m_log1p(const double z) { return ::log1p(z); }
DW_FN float m_abs(const float z) { return ::fabsf(z); }
DW_FN double m_abs(const double z) { return ::fabs(z); }
DW_FN float m_floor(const float z) { return ::floorf(z); }
DW_FN double m_floor(const double z) { return ::floor(z); }

// ---- series near zero, as `_SERIES`, `_horner` and `_guarded` in functional.py

template <typename T>
DW_FN T horner(const T z, const T* c, const int n) {
    T out = z * c[n - 1] + c[n - 2];
    for (int i = n - 3; i >= 0; --i) out = out * z + c[i];
    return out;
}

template <typename T>
DW_FN T max_exponent() { return sizeof(T) == 4 ? T(80.0) : T(700.0); }

// expm1(z) / z
template <typename T>
DW_FN T phi1(const T z) {
    const bool single = sizeof(T) == 4;
    if (m_abs(z) < (single ? T(0.1) : T(0.01))) {
        const T c[8] = {T(1.0), T(1.0 / 2), T(1.0 / 6), T(1.0 / 24), T(1.0 / 120), T(1.0 / 720), T(1.0 / 5040), T(1.0 / 40320)};
        return horner(z, c, single ? 7 : 8);
    }
    return m_expm1(z) / z;
}

// log1p(u) / u, for u > -1
template <typename T>
DW_FN T lam(const T u) {
    const bool single = sizeof(T) == 4;
    if (m_abs(u) < (single ? T(0.05) : T(0.01))) {
        const T c[9] = {T(1.0), T(-1.0 / 2), T(1.0 / 3), T(-1.0 / 4), T(1.0 / 5), T(-1.0 / 6), T(1.0 / 7), T(-1.0 / 8), T(1.0 / 9)};
        return horner(u, c, single ? 8 : 9);
    }
    return m_log1p(u) / u;
}

// (z exp(z) - expm1(z)) / z^2, the derivative of phi1
template <typename T>
DW_FN T psi(const T z) {
    const bool single = sizeof(T) == 4;
    if (m_abs(z) < (single ? T(0.1) : T(0.01))) {
        const T c[8] = {T(1.0 / 2), T(2.0 / 6), T(3.0 / 24), T(4.0 / 120), T(5.0 / 720), T(6.0 / 5040), T(7.0 / 40320), T(8.0 / 362880)};
        return horner(z, c, single ? 7 : 8);
    }
    return (z * m_exp(z) - m_expm1(z)) / (z * z);
}

// (u - log1p(u)) / u^2, for u > -1
template <typename T>
DW_FN T alpha(const T u) {
    const bool single = sizeof(T) == 4;
    if (m_abs(u) < (single ? T(0.05) : T(0.01))) {
        const T c[9] = {T(1.0 / 2), T(-1.0 / 3), T(1.0 / 4), T(-1.0 / 5), T(1.0 / 6), T(-1.0 / 7), T(1.0 / 8), T(-1.0 / 9), T(1.0 / 10)};
        return horner(u, c, single ? 8 : 9);
    }
    return (u - m_log1p(u)) / (u * u);
}

// (log1p(u) - u / (1 + u)) / u^2, for u > -1
template <typename T>
DW_FN T beta(const T u) {
    const bool single = sizeof(T) == 4;
    if (m_abs(u) < (single ? T(0.05) : T(0.01))) {
        const T c[9] = {T(1.0 / 2), T(-2.0 / 3), T(3.0 / 4), T(-4.0 / 5), T(5.0 / 6), T(-6.0 / 7), T(7.0 / 8), T(-8.0 / 9), T(9.0 / 10)};
        return horner(u, c, single ? 8 : 9);
    }
    return (m_log1p(u) - u / (T(1) + u)) / (u * u);
}

// ((1 + u) * log1p(u) - u) / u^2 = (1 + u) * beta(u), for u > -1.
// Satisfies tau^2 * psi(a * tau) = (dx / v)^2 * gamma(u) when a * tau = log1p(u).
template <typename T>
DW_FN T gamma(const T u) {
    const bool single = sizeof(T) == 4;
    if (m_abs(u) < (single ? T(0.05) : T(0.01))) {
        const T c[9] = {
            T(1.0 / 2), T(-1.0 / 6), T(1.0 / 12), T(-1.0 / 20), T(1.0 / 30),
            T(-1.0 / 42), T(1.0 / 56), T(-1.0 / 72), T(1.0 / 90),
        };
        return horner(u, c, single ? 8 : 9);
    }
    const T l = m_log1p(u);
    if (u > (single ? T(1e18) : T(1e150))) return (l - T(1)) / u;
    return ((T(1) + u) * l - u) / (u * u);
}

// phi1(z) and psi(z) at once: they share expm1(z), and `exp_z` is exp(z) if it is already known
template <typename T>
DW_FN void phi1_and_psi(const T z, const T* exp_z, T* phi, T* psi_) {
    const bool single = sizeof(T) == 4;
    if (m_abs(z) < (single ? T(0.1) : T(0.01))) {  // the two series start at the same place
        *phi = phi1(z);
        *psi_ = psi(z);
        return;
    }
    const T less_one = m_expm1(z);
    *phi = less_one / z;
    *psi_ = (z * (exp_z == nullptr ? m_exp(z) : *exp_z) - less_one) / (z * z);
}

// ---- what is known of the field of one batch element

template <typename T>
struct Field {
    const T* V;                 // [nc + 1] velocity at the vertices
    const T* slope;             // [nc]
    const T* Q;                 // [nc + 1] the clock at every vertex
    const T* W;                 // [nc + 1] the running sum of slope times crossing time
    const int32_t* stop_left;   // [nc + 1]
    const int32_t* stop_right;  // [nc + 1]
    const T* verts;             // [nc + 1]
    int nc;
    bool uniform;               // cells of equal width: xmin and width are used to find the cell
    T xmin, width;
    T t;                        // time, >= 0
    bool contained;
};

// The same for the whole batch: every table has one row per batch element, but the vertices
// and the time, which can have one row for all of them.
template <typename T>
struct Tables {
    const T *V, *slope, *Q, *W, *verts, *t;
    const int32_t *stop_left, *stop_right;
    int nc;
    int64_t verts_rows, t_rows;
    bool uniform;
    T xmin, width;
    bool contained;
    bool t_is_scalar;  // one time for all the maps, passed by value: t is not read
    T t_scalar;
};

template <typename T>
DW_FN const T* verts_of(const Tables<T>& s, const int64_t b) { return s.verts + (s.verts_rows == 1 ? 0 : b * (s.nc + 1)); }

template <typename T>
DW_FN T time_of(const Tables<T>& s, const int64_t b) { return s.t_is_scalar ? s.t_scalar : s.t[s.t_rows == 1 ? 0 : b]; }

template <typename T>
DW_FN Field<T> field_of(const Tables<T>& s, const int64_t b) {
    Field<T> f;
    const int64_t n1 = s.nc + 1;
    f.V = s.V + b * n1;
    f.slope = s.slope + b * s.nc;
    f.Q = s.Q + b * n1;
    f.W = s.W + b * n1;
    f.stop_left = s.stop_left + b * n1;
    f.stop_right = s.stop_right + b * n1;
    f.verts = verts_of(s, b);
    f.nc = s.nc;
    f.uniform = s.uniform;
    f.xmin = s.xmin;
    f.width = s.width;
    f.t = time_of(s, b);
    f.contained = s.contained;
    return f;
}

// ---- `_cell_tables`: what the flow of one map for a time t needs of each of its cells

template <typename T>
struct Cell {
    T slope;
    T time;       // to cross it, zero when it is not crossed
    T v_ref, u;   // the velocity of its slower vertex, and how much faster the other one is
    bool crossable, ref_left;
};

template <typename T>
DW_FN Cell<T> cell(const T* V, const T h, const T t, const int c, const int nc) {
    Cell<T> k;
    const T v_left = V[c], v_right = V[c + 1];
    k.slope = (v_right - v_left) / h;
    bool crossable = v_left * v_right > T(0);  // no zero of v in the closed cell
    k.ref_left = m_abs(v_left) <= m_abs(v_right);
    k.v_ref = crossable ? (k.ref_left ? v_left : v_right) : T(1);
    const T u = crossable ? ((k.ref_left ? v_right : v_left) - k.v_ref) / k.v_ref : T(0);
    crossable = crossable && m_abs(u) <= std::numeric_limits<T>::max();  // finite
    const T time = m_abs(h / k.v_ref) * lam(crossable ? u : T(0));
    crossable = crossable && time <= t && c > 0 && c < nc - 1;  // the two end cells have nothing behind them
    k.crossable = crossable;
    k.time = crossable ? time : T(0);
    k.u = crossable ? u : T(0);
    return k;
}

// The rows of the tables of one map: slope [nc]; the clock Q, the running sum W of slope times
// crossing time, and the cells stop_left and stop_right where a point that goes through each
// vertex is stopped, all [nc + 1].
template <typename T>
DW_FN void fill_tables(
    const T* V, const T* verts, const bool uniform, const T width, const T t, const int nc,
    T* slope, T* Q, T* W, int32_t* stop_left, int32_t* stop_right) {
    Q[0] = T(0);
    W[0] = T(0);
    stop_left[0] = -1;
    int32_t first = 0;  // the first vertex from which this one is reached through cells that are crossed
    for (int c = 0; c < nc; ++c) {
        const Cell<T> k = cell(V, uniform ? width : verts[c + 1] - verts[c], t, c, nc);
        slope[c] = k.slope;
        Q[c + 1] = Q[c] + k.time;
        W[c + 1] = W[c] + k.slope * k.time;
        if (!k.crossable) first = c + 1;
        stop_left[c + 1] = first - 1;
        stop_right[c] = k.crossable ? 1 : 0;  // for the pass that follows
    }
    stop_right[nc] = nc;
    for (int c = nc - 1; c >= 0; --c) stop_right[c] = stop_right[c] != 0 ? stop_right[c + 1] : c;
}

// `_add_whole_cells`: what the points that cross the cell c whole, with weights that add up
// to `through`, give to the gradient at its two vertices
template <typename T>
DW_FN void whole_cell(const T* V, const T h, const T t, const int c, const int nc, const T through, T* to_left, T* to_right) {
    const Cell<T> k = cell(V, h, t, c, nc);
    const T scale = (k.crossable ? through * h / k.v_ref : T(0)) / k.v_ref;
    const T to_ref = scale * alpha(k.u), to_other = scale * beta(k.u);
    *to_left = k.ref_left ? to_ref : to_other;
    *to_right = k.ref_left ? to_other : to_ref;
}

// Number of entries of the increasing `sorted` that are <= value: searchsorted(..., right=True)
// Branchless binary search (avoids branch mispredictions on unsorted / straddling queries).
template <typename T>
DW_FN int count_not_above(const T* sorted, const int n, const T value) {
    if (n <= 0) return 0;
    int base = 0, len = n;
    while (len > 1) {
        const int half = len >> 1;
        base += (sorted[base + half] <= value) ? half : 0;
        len -= half;
    }
    return (sorted[base] <= value) ? base + 1 : base;
}

// Clamped destination cell m = clamp(count_not_above(Q, nc + 1, clock) - 1, lowest, highest).
// Searches only Q[lowest + 1 .. highest] (exact mathematical equivalence!).
template <typename T>
DW_FN int search_m(const T* Q, const T clock, const int lowest, const int highest) {
    if (lowest >= highest) return lowest;
    return lowest + count_not_above(Q + lowest + 1, highest - lowest, clock);
}

template <typename T>
DW_FN int cell_of(const T x, const Field<T>& f) {
    if (f.uniform) {
        const T q = m_floor((x - f.xmin) / f.width);
        if (!(q > T(0))) return 0;  // handles q <= 0 and NaN without UB
        return q >= T(f.nc - 1) ? f.nc - 1 : (int)q;
    }
    const int c = count_not_above(f.verts, f.nc + 1, x) - 1;
    return c < 0 ? 0 : (c > f.nc - 1 ? f.nc - 1 : c);
}

template <typename T>
DW_FN T cell_width(const int c, const Field<T>& f) { return f.uniform ? f.width : f.verts[c + 1] - f.verts[c]; }

// ---- `_route`: where the flow takes a point

template <typename T>
struct Route {
    int c, m, k_ahead, k_entry;
    bool right, leaves;
    T v, a, dx, dx_div_v, u, tau, since_entry, x0, v0, t0, a0;
};

template <typename T>
DW_FN Route<T> route(const T x, const Field<T>& f) {
    Route<T> r;
    const int nc = f.nc;
    const int c = cell_of(x, f);
    // the velocity, measured from the nearer vertex
    const T a = f.slope[c];
    const T from_left = x - f.verts[c], from_right = x - f.verts[c + 1];
    const T v = from_left <= -from_right ? f.V[c] + a * from_left : f.V[c + 1] + a * from_right;
    const bool right = v > T(0);
    const int k_ahead = c + (right ? 1 : 0);
    // time to leave its own cell
    const T dx = f.verts[k_ahead] - x;
    bool can = (v != T(0)) && (f.V[k_ahead] * v > T(0)) && (right ? c < nc - 1 : c > 0);
    const T vs = can ? v : T(1);
    const T dx_div_v = dx / vs;
    const T u = a * dx_div_v;
    can = can && (u > T(-1));
    const T tau = dx_div_v * lam(can ? u : T(0));
    const bool leaves = can && (tau <= f.t);
    // cell in which the remaining time runs out, by binary search on the clock
    const T spare = leaves ? f.t - tau : T(0);
    const T Q_ahead = f.Q[k_ahead];
    const T clock = right ? Q_ahead + spare : Q_ahead - spare;
    int m = c;
    if (leaves) {
        const int lowest = right ? c + 1 : (int)f.stop_left[c];
        const int highest = right ? (int)f.stop_right[c + 1 < nc ? c + 1 : nc] : c - 1;
        m = search_m(f.Q, clock, lowest, highest);
    }
    // closed form of the last cell, from where the point enters it
    const int k_entry = m + (right ? 0 : 1);
    const T Q_entry = f.Q[k_entry];
    T since_entry = right ? clock - Q_entry : Q_entry - clock;
    if (since_entry < T(0)) since_entry = T(0);
    r.c = c; r.m = m; r.k_ahead = k_ahead; r.k_entry = k_entry;
    r.right = right; r.leaves = leaves;
    r.v = v; r.a = a; r.dx = dx; r.dx_div_v = dx_div_v; r.u = u; r.tau = tau; r.since_entry = since_entry;
    r.x0 = leaves ? f.verts[k_entry] : x;
    r.v0 = leaves ? f.V[k_entry] : v;
    r.t0 = leaves ? since_entry : f.t;
    r.a0 = f.slope[m];
    return r;
}

// Whether `_flow` holds on an end of the interval a point that rounding took out of it
template <typename T>
DW_FN bool held_low(const T x, const T y, const Field<T>& f) { return f.V[0] >= T(0) && x >= f.verts[0] && y < f.verts[0]; }

template <typename T>
DW_FN bool held_high(const T x, const T y, const Field<T>& f) { return f.V[f.nc] <= T(0) && x <= f.verts[f.nc] && y > f.verts[f.nc]; }

template <typename T>
DW_FN T clamp_exponent(const T z) { return z > max_exponent<T>() ? max_exponent<T>() : z; }

// ---- `_flow`: the end of the trajectory and, if log_d is not null, the log-derivative

template <typename T>
DW_FN T flow(const T x, const Field<T>& f, T* log_d) {
    const Route<T> r = route(x, f);
    T y = r.x0 + r.v0 * r.t0 * phi1(clamp_exponent(r.a0 * r.t0));
    if (f.contained) {
        if (held_low(x, y, f)) y = f.verts[0];
        if (held_high(x, y, f)) y = f.verts[f.nc];
    }
    if (log_d != nullptr) {
        const T W_ahead = f.W[r.k_ahead], W_entry = f.W[r.k_entry];
        const T crossed = r.right ? W_entry - W_ahead : W_ahead - W_entry;
        const T in_own_cell = r.a * (r.leaves ? r.tau : f.t);
        *log_d = in_own_cell + (r.leaves ? crossed + r.a0 * r.since_entry : T(0));
    }
    return y;
}

// ---- `_flow_gradients`: what one point adds to the gradients

template <typename T>
struct Shares {
    int c, m;                  // its own cell and the one where it ends
    bool leaves, right;
    T own_left, own_right;     // to the two vertices of its own cell
    T last_left, last_right;   // to the two vertices of the last cell, if it leaves its own
    T through;                 // its weight, signed, on the cells it crosses whole
    T weight;                  // to the time
    T dx;                      // to the point itself
};

template <typename T>
DW_FN Shares<T> shares(const T x, const Field<T>& f, T gy, const bool has_gl, const T gl) {
    Shares<T> s;
    const Route<T> r = route(x, f);
    const bool leaves = r.leaves, right = r.right;
    const T h_own = cell_width(r.c, f), h_last = cell_width(r.m, f);
    const T z_last = clamp_exponent(r.a0 * r.t0);
    const T growth = m_exp(z_last);
    const T v_end = r.v0 * growth;
    T phi_last, psi_last, phi_own, psi_own;
    phi1_and_psi(z_last, &growth, &phi_last, &psi_last);
    if (f.contained) {
        const T y = r.x0 + r.v0 * r.t0 * phi_last;
        if (held_low(x, y, f) || held_high(x, y, f)) gy = T(0);
    }
    const T weight = has_gl ? gy * v_end + gl * r.a0 : gy * v_end;
    const T v_start = leaves ? r.v : T(1);

    // the cell of the point: until it leaves it, or all the time
    T flat, tilt;
    if (!leaves) {
        // z == z_last, so phi_own == phi_last and psi_own == psi_last
        flat = f.t * phi_last;
        tilt = r.v / h_own * f.t * f.t * psi_last;
    } else if (r.a * r.tau <= max_exponent<T>()) {
        // Exact identity: a * tau = log1p(u) => tau * phi1(a * tau) = dx / v
        // and (v / h_own) * tau^2 * psi(a * tau) = (dx / h_own) * (dx / v) * gamma(u)
        flat = r.dx_div_v;
        tilt = (r.dx / h_own) * r.dx_div_v * gamma(r.u);
    } else {
        const T z = max_exponent<T>();
        phi1_and_psi(z, (const T*)nullptr, &phi_own, &psi_own);
        flat = r.tau * phi_own;
        tilt = r.v / h_own * r.tau * r.tau * psi_own;
    }
    const T from_left = (x - f.verts[r.c]) / h_own, from_right = (f.verts[r.c + 1] - x) / h_own;
    const T carried = leaves ? weight / f.V[r.k_ahead] : gy;
    T to_left = carried * (from_right * flat - tilt), to_right = carried * (from_left * flat + tilt);
    if (has_gl) {
        const T there = gl / v_start, stays = gl * f.t / h_own;
        to_left = to_left - (leaves ? there * from_right : stays);
        to_right = to_right - (leaves ? there * from_left : -stays);
    }
    s.own_left = to_left;
    s.own_right = to_right;

    // the cell where it ends, from the vertex it came in through
    flat = r.t0 * phi_last;
    tilt = r.v0 / h_last * r.t0 * r.t0 * psi_last;
    to_left = gy * ((right ? flat : T(0)) - tilt);
    to_right = gy * ((right ? T(0) : flat) + tilt);
    if (has_gl) {
        const T entry = gl / (leaves ? r.v0 : T(1)), stays = gl * r.t0 / h_last;
        to_left = to_left + (right ? entry : T(0)) - stays;
        to_right = to_right + (right ? T(0) : entry) + stays;
    }
    s.last_left = to_left;
    s.last_right = to_right;

    s.through = leaves ? (right ? weight : -weight) : T(0);
    s.weight = weight;
    s.dx = gy * (leaves ? v_end / v_start : growth);
    if (has_gl && leaves) s.dx = s.dx + gl * (r.a0 - r.a) / v_start;
    s.c = r.c; s.m = r.m; s.leaves = leaves; s.right = right;
    return s;
}

}  // namespace diffwarp
