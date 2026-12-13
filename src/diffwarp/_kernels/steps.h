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

}  // namespace diffwarp
