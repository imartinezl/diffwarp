// One point through the fixed steps of `simplex.simplex_flow`, and back through them, for the
// C++ kernel and for the CUDA one.
//
// The table of a map has, for every piece of its mesh (a triangle or a tetrahedron), the
// D x (D + 1) numbers (R | p) of what a step adds to a point as a function of its coordinates
// u within the box of the piece: R u + p. `locate` and `step` do the operations of `_locate`
// and of the loop of `simplex_flow` in simplex.py, in the same order, so that the kernels and
// the tensor operations take every point through the same pieces.
#pragma once

#include "point.h"

#ifdef __CUDACC__
#define DW_DEVICE_FN __device__ __forceinline__
#else
#define DW_DEVICE_FN inline
#endif

namespace diffwarp {

const int STEP_STRETCH = 16;                         // most steps between two positions that are kept
const int STEP_LIMIT = STEP_STRETCH * STEP_STRETCH;  // most steps: MAX_KERNEL_STEPS in simplex.py

// Along one axis with n boxes: the box of a point and its coordinate within it, the one that
// chooses the piece (of the point brought to the border, if it is outside) and the one that
// the step uses (of the point itself)
template <typename T>
DW_FN int64_t box_of(const T x, const int n, T* chooses, T* u) {
    const T s = x * T(n);
    const T inside = s < T(0) ? T(0) : (s > T(n) ? T(n) : s);
    T low = m_floor(inside);
    if (low > T(n - 1)) low = T(n - 1);
    if (!(low >= T(0))) low = T(0);  // of a point that is not a number
    *chooses = inside - low;
    *u = s - low;
    return (int64_t)low;
}

// The triangle of a point, of the four of its rectangle
template <typename T>
DW_FN int64_t locate2(const T* x, const int* n, T* u) {
    T w0, w1;
    const int64_t i = box_of(x[0], n[0], &w0, u);
    const int64_t j = box_of(x[1], n[1], &w1, u + 1);
    const bool below = w1 <= w0, anti = w1 <= T(1) - w0;
    return 4 * (i * n[1] + j) + (below ? (anti ? 0 : 1) : (anti ? 3 : 2));
}

// The tetrahedron of a point, of the five of its box: one of the four on the corners that
// are cut off, the lowest that holds the point, or the one in the middle
template <typename T>
DW_FN int64_t locate3(const T* x, const int* n, T* u) {
    T w0, w1, w2;
    const int64_t i = box_of(x[0], n[0], &w0, u);
    const int64_t j = box_of(x[1], n[1], &w1, u + 1);
    const int64_t k = box_of(x[2], n[2], &w2, u + 2);
    const int parity = (int)((i + j + k) & 1);
    int local = 0;
    for (int q = 3; q >= 0; --q) {
        const int a = q & 1, b = q >> 1, c = a ^ b ^ 1 ^ parity;
        const T far = m_abs(w0 - T(a)) + m_abs(w1 - T(b)) + m_abs(w2 - T(c));
        if (far <= T(1)) local = q + 1;
    }
    return 5 * ((i * n[1] + j) * n[2] + k) + local;
}

// x and u have room for three numbers in any dimension
template <typename T, int D>
DW_FN int64_t locate(const T* x, const int* n, T* u) {
    return D == 2 ? locate2(x, n, u) : locate3(x, n, u);
}

// One step of a point x, with the table of its map
template <typename T, int D>
DW_FN void step(const T* table, const int* n, T* x) {
    T u[3];
    const T* row = table + locate<T, D>(x, n, u) * (D * (D + 1));
    T add[3];
    for (int k = 0; k < D; ++k) {
        const T* r = row + k * (D + 1);
        T total = r[0] * u[0];
        for (int j = 1; j < D; ++j) total = total + r[j] * u[j];
        add[k] = total + r[D];
    }
    for (int k = 0; k < D; ++k) x[k] = x[k] + add[k];
}

// The steps between two positions that are kept: the smallest number whose square is at
// least `steps`, so that there are no more stretches than steps in one
DW_FN int stretch_of(const int steps) {
    int stretch = 1;
    while (stretch * stretch < steps) ++stretch;
    return stretch;
}

// The gradient of a loss through the steps of one point. `lam` comes with the gradient in
// the end of the point and leaves with the gradient in its start. With `sums`, what the point
// gives to the gradient in the table goes to add(piece, numbers), the D (D + 1) numbers of one
// piece at a time: those of consecutive steps in the same piece are added first.
//
// Nothing of the forward pass is kept between calls. The point takes its steps again and
// keeps its position at the start of every stretch of them; then, from the last stretch to
// the first, it takes the steps of the stretch once more, keeping every position, and goes
// back through them. A step is x' = x + R u + p with u = n x - (the box), so going back
// through it the gradient g in x' becomes g + n (R^T g) in x, and gives g u^T and g to the
// R and the p of the piece.
template <typename T, int D, typename Add>
DW_DEVICE_FN void back(const T* table, const int* n, const int steps, const T* start, T* lam, const bool sums, const Add& add) {
    const int numbers = D * (D + 1);
    const int stretch = stretch_of(steps);
    const int stretches = (steps + stretch - 1) / stretch;
    T kept[STEP_STRETCH][3];
    T x[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < D; ++k) x[k] = start[k];
    for (int g = 0; g < stretches; ++g) {
        for (int k = 0; k < D; ++k) kept[g][k] = x[k];
        if (g + 1 < stretches) {
            for (int i = 0; i < stretch; ++i) step<T, D>(table, n, x);
        }
    }
    T path[STEP_STRETCH][3];
    T sum[12];
    int64_t piece = -1;
    for (int g = stretches - 1; g >= 0; --g) {
        const int count = g + 1 < stretches ? stretch : steps - g * stretch;
        for (int k = 0; k < D; ++k) x[k] = kept[g][k];
        for (int i = 0; i < count; ++i) {
            for (int k = 0; k < 3; ++k) path[i][k] = x[k];
            if (i + 1 < count) step<T, D>(table, n, x);
        }
        for (int i = count - 1; i >= 0; --i) {
            T u[3];
            const int64_t here = locate<T, D>(path[i], n, u);
            const T* row = table + here * numbers;
            if (sums) {
                if (here != piece) {
                    if (piece >= 0) add(piece, sum);
                    for (int m = 0; m < numbers; ++m) sum[m] = T(0);
                    piece = here;
                }
                for (int k = 0; k < D; ++k) {
                    for (int j = 0; j < D; ++j) sum[k * (D + 1) + j] += lam[k] * u[j];
                    sum[k * (D + 1) + D] += lam[k];
                }
            }
            T more[3];
            for (int j = 0; j < D; ++j) {
                T total = lam[0] * row[j];
                for (int k = 1; k < D; ++k) total += lam[k] * row[k * (D + 1) + j];
                more[j] = T(n[j]) * total;
            }
            for (int j = 0; j < D; ++j) lam[j] += more[j];
        }
    }
    if (sums && piece >= 0) add(piece, sum);
}

// Machine epsilon matching torch.finfo(dtype).eps
template <typename T>
DW_FN T step_eps();
template <>
DW_FN float step_eps<float>() { return 1.1920928955078125e-7f; }
template <>
DW_FN double step_eps<double>() { return 2.2204460492503131e-16; }

// Exact integral of piecewise-constant divergence along one straight step [xa, xb], matching
// `_crossing_log_det` in simplex.py.
template <typename T, int D>
DW_FN T crossing_ld_step(
    const T* xa, const T* xb, const int64_t piece, const int64_t piece_next, const T h_b,
    const T* div, const T* slopes, const T* consts, const int64_t* neighbours, const int64_t* back,
    const bool crossing_term, const int max_ray) {
    if (!crossing_term || piece_next == piece) return h_b * div[piece];
    const int dp1 = D + 1;
    const T eps = step_eps<T>();
    int64_t cur_c = piece;
    int64_t entry_f = -1;
    T s_cur = T(0);
    T acc = T(0);
    for (int iter = 0; iter < max_ray; ++iter) {
        const T* sl_c = slopes + cur_c * dp1 * D;
        const T* co_c = consts + cur_c * dp1;
        const int64_t* nb_c = neighbours + cur_c * dp1;
        T s_min = T(2);
        int f_best = 0;
        for (int f = 0; f < dp1; ++f) {
            T la = sl_c[f * D] * xa[0], lb = sl_c[f * D] * xb[0];
            for (int j = 1; j < D; ++j) {
                la = la + sl_c[f * D + j] * xa[j];
                lb = lb + sl_c[f * D + j] * xb[j];
            }
            la = la + co_c[f];
            lb = lb + co_c[f];
            const T dl = la - lb;
            if (nb_c[f] >= 0 && f != entry_f && dl > eps && lb < T(0)) {
                const T sc = la / dl;
                if (sc < s_min) {
                    s_min = sc;
                    f_best = f;
                }
            }
        }
        const bool exits = (cur_c != piece_next) && (s_min < T(1));
        const T s_next = s_min > s_cur ? s_min : s_cur;
        acc = acc + h_b * (exits ? (s_next - s_cur) : (T(1) - s_cur)) * div[cur_c];
        if (!exits) return acc;
        entry_f = back[cur_c * dp1 + f_best];
        cur_c = nb_c[f_best];
        s_cur = s_next;
    }
    return acc + h_b * (T(1) - s_cur) * div[cur_c];
}

// Forward pass of fixed steps + log-determinant for one point.
template <typename T, int D>
DW_FN void forward_ld(
    const T* table, const T* div, const T h_b, const T* slopes, const T* consts,
    const int64_t* neighbours, const int64_t* back, const int* n, const int steps,
    const bool crossing_term, const int max_ray, T* x, T* ld_out) {
    T u[3];
    int64_t piece = locate<T, D>(x, n, u);
    T ld = T(0);
    for (int s = 0; s < steps; ++s) {
        const T xa[3] = {x[0], x[1], x[2]};
        const T* row = table + piece * (D * (D + 1));
        T add[3];
        for (int k = 0; k < D; ++k) {
            const T* r = row + k * (D + 1);
            T total = r[0] * u[0];
            for (int j = 1; j < D; ++j) total = total + r[j] * u[j];
            add[k] = total + r[D];
        }
        for (int k = 0; k < D; ++k) x[k] = x[k] + add[k];
        const int64_t piece_next = locate<T, D>(x, n, u);
        ld = ld + crossing_ld_step<T, D>(xa, x, piece, piece_next, h_b, div, slopes, consts, neighbours, back, crossing_term, max_ray);
        piece = piece_next;
    }
    *ld_out = ld;
}

// Exact reverse-mode adjoint of `crossing_ld_step`: accumulates gradients into g_xa, g_xb,
// *d_h_acc, and add_div(piece, val) with O(1) registers.
template <typename T, int D, typename AddDiv>
DW_DEVICE_FN void crossing_ld_step_adj(
    const T* xa, const T* xb, const int64_t piece, const int64_t piece_next, const T h_b, const T gl,
    const T* div, const T* slopes, const T* consts, const int64_t* neighbours, const int64_t* back,
    const bool crossing_term, const int max_ray, T* g_xa, T* g_xb, T* d_h_acc,
    const bool need_div, const AddDiv& add_div) {
    if (!crossing_term || piece_next == piece) {
        *d_h_acc += gl * div[piece];
        if (need_div) add_div(piece, gl * h_b);
        return;
    }
    const int dp1 = D + 1;
    const T eps = step_eps<T>();
    int64_t cur_c = piece;
    int64_t entry_f = -1;
    T s_cur = T(0);
    // Active unclamped crossing fraction state for exact telescoping adjoint
    bool has_act = false;
    T act_s = T(0), act_dl = T(1), act_w = T(0);
    T act_sl[3] = {T(0), T(0), T(0)};

    auto flush_act = [&]() {
        if (!has_act) return;
        const T ca = act_w * (T(1) - act_s) / act_dl;
        const T cb = act_w * act_s / act_dl;
        for (int j = 0; j < D; ++j) {
            g_xa[j] += ca * act_sl[j];
            g_xb[j] += cb * act_sl[j];
        }
        has_act = false;
    };

    for (int iter = 0; iter < max_ray; ++iter) {
        const T* sl_c = slopes + cur_c * dp1 * D;
        const T* co_c = consts + cur_c * dp1;
        const int64_t* nb_c = neighbours + cur_c * dp1;
        T s_min = T(2), dl_best = T(1);
        int f_best = 0;
        for (int f = 0; f < dp1; ++f) {
            T la = sl_c[f * D] * xa[0], lb = sl_c[f * D] * xb[0];
            for (int j = 1; j < D; ++j) {
                la = la + sl_c[f * D + j] * xa[j];
                lb = lb + sl_c[f * D + j] * xb[j];
            }
            la = la + co_c[f];
            lb = lb + co_c[f];
            const T dl = la - lb;
            if (nb_c[f] >= 0 && f != entry_f && dl > eps && lb < T(0)) {
                const T sc = la / dl;
                if (sc < s_min) {
                    s_min = sc;
                    dl_best = dl;
                    f_best = f;
                }
            }
        }
        const bool exits = (cur_c != piece_next) && (s_min < T(1));
        const T div_c = div[cur_c];
        if (!exits) {
            const T ds = T(1) - s_cur;
            *d_h_acc += gl * ds * div_c;
            if (need_div) add_div(cur_c, gl * h_b * ds);
            if (has_act) {
                act_w -= gl * h_b * div_c;
                flush_act();
            }
            return;
        }
        if (s_min > s_cur) {
            const T ds = s_min - s_cur;
            *d_h_acc += gl * ds * div_c;
            if (need_div) add_div(cur_c, gl * h_b * ds);
            if (has_act) {
                act_w -= gl * h_b * div_c;
                flush_act();
            }
            has_act = true;
            act_s = s_min;
            act_dl = dl_best;
            act_w = gl * h_b * div_c;
            for (int j = 0; j < D; ++j) act_sl[j] = sl_c[f_best * D + j];
            s_cur = s_min;
        }
        // If s_min <= s_cur, s_next = s_cur so (s_next - s_cur) == 0: zero contribution from cur_c,
        // and the previous active crossing stays active with its current weight.
        entry_f = back[cur_c * dp1 + f_best];
        cur_c = nb_c[f_best];
    }
    const T ds = T(1) - s_cur;
    *d_h_acc += gl * ds * div[cur_c];
    if (need_div) add_div(cur_c, gl * h_b * ds);
    if (has_act) {
        act_w -= gl * h_b * div[cur_c];
        flush_act();
    }
}

// Checkpointed reverse-mode adjoint of fixed steps + log-determinant for one point.
template <typename T, int D, typename AddTable, typename AddDiv>
DW_DEVICE_FN void back_ld(
    const T* table, const T* div, const T h_b, const T* slopes, const T* consts,
    const int64_t* neighbours, const int64_t* back_f, const int* n, const int steps,
    const bool crossing_term, const int max_ray, const T* start, T* lam, const T gl, const bool has_gl,
    const bool need_table, const bool need_div, const AddTable& add_table, const AddDiv& add_div, T* d_h_out) {
    const int numbers = D * (D + 1);
    const int stretch = stretch_of(steps);
    const int stretches = (steps + stretch - 1) / stretch;
    T kept[STEP_STRETCH][3];
    T x[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < D; ++k) x[k] = start[k];
    for (int g = 0; g < stretches; ++g) {
        for (int k = 0; k < D; ++k) kept[g][k] = x[k];
        if (g + 1 < stretches) {
            for (int i = 0; i < stretch; ++i) step<T, D>(table, n, x);
        }
    }
    T path[STEP_STRETCH + 1][3];
    T sum[12];
    int64_t piece_acc = -1;
    T d_h_acc = T(0);
    for (int g = stretches - 1; g >= 0; --g) {
        const int count = g + 1 < stretches ? stretch : steps - g * stretch;
        for (int k = 0; k < D; ++k) x[k] = kept[g][k];
        for (int i = 0; i < count; ++i) {
            for (int k = 0; k < 3; ++k) path[i][k] = x[k];
            step<T, D>(table, n, x);
        }
        for (int k = 0; k < 3; ++k) path[count][k] = x[k];
        for (int i = count - 1; i >= 0; --i) {
            T u[3], u_next[3];
            const int64_t here = locate<T, D>(path[i], n, u);
            const T* row = table + here * numbers;
            T g_xa[3] = {T(0), T(0), T(0)};
            if (has_gl) {
                const int64_t next_c = locate<T, D>(path[i + 1], n, u_next);
                T g_xb[3] = {T(0), T(0), T(0)};
                crossing_ld_step_adj<T, D>(
                    path[i], path[i + 1], here, next_c, h_b, gl, div, slopes, consts, neighbours, back_f,
                    crossing_term, max_ray, g_xa, g_xb, &d_h_acc, need_div, add_div);
                for (int j = 0; j < D; ++j) lam[j] += g_xb[j];
            }
            if (need_table) {
                if (here != piece_acc) {
                    if (piece_acc >= 0) add_table(piece_acc, sum);
                    for (int m = 0; m < numbers; ++m) sum[m] = T(0);
                    piece_acc = here;
                }
                for (int k = 0; k < D; ++k) {
                    for (int j = 0; j < D; ++j) sum[k * (D + 1) + j] += lam[k] * u[j];
                    sum[k * (D + 1) + D] += lam[k];
                }
            }
            T more[3];
            for (int j = 0; j < D; ++j) {
                T total = lam[0] * row[j];
                for (int k = 1; k < D; ++k) total += lam[k] * row[k * (D + 1) + j];
                more[j] = T(n[j]) * total;
            }
            for (int j = 0; j < D; ++j) lam[j] += more[j] + g_xa[j];
        }
    }
    if (need_table && piece_acc >= 0) add_table(piece_acc, sum);
    *d_h_out = d_h_acc;
}

}  // namespace diffwarp
