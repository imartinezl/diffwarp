// The whole table of the steps of one piece of one map, and its exact reverse, for the C++
// kernel and the CUDA one: what `_field`, the products by h, `_halvings`, the block
// exponential (blockexp.h) and the scaling by the sides of the box compute in simplex.py, in
// one function. The reverse is the derivative of this forward, taken by hand: the number of
// halvings is a constant of the piece, as in `_BlockExpKernel`.
//
// velocities [n_batch, n_vertices, D], h [1 or n_batch], cells [pieces, D + 1] (int64),
// slopes [pieces, D + 1, D], at_corner [pieces, D + 1], sides [D]; the table is
// [n_batch, pieces, D, D + 1]: D u + p with D = (exp(hA) - 1) diag(sides), p = the last column.
#pragma once

#include "blockexp.h"

namespace diffwarp {

const int MOST_HALVINGS = 64;  // _MAX_HALVINGS of simplex.py

DW_FN float t_abs(const float z) { return ::fabsf(z); }
DW_FN double t_abs(const double z) { return ::fabs(z); }
DW_FN float t_ceil_log2(const float z) { return ::ceilf(::log2f(z)); }
DW_FN double t_ceil_log2(const double z) { return ::ceil(::log2(z)); }

template <typename T>
DW_FN int halvings_of(const T size) {
    // nan_to_num(ceil(log2(2 size)), nan=0, posinf=64).clamp(0, 64) of simplex.py
    const T l = t_ceil_log2(T(2) * size);
    if (l != l) return 0;
    if (l >= T(MOST_HALVINGS)) return MOST_HALVINGS;
    if (l <= T(0)) return 0;
    return (int)l;
}

// hA [D x D], hv [D] and the field A, v of the piece c of the map b
template <typename T, int D>
DW_FN void piece_field(const T* vel, const int64_t* cells, const T* slopes, const T* at_corner, const int64_t c, const T hh,
                       T* A, T* v, T* hA, T* hv) {
    T at[(D + 1) * D];
    for (int k = 0; k <= D; ++k) {
        const T* row = vel + cells[c * (D + 1) + k] * D;
        for (int i = 0; i < D; ++i) at[k * D + i] = row[i];
    }
    const T* s = slopes + c * (D + 1) * D;
    const T* o = at_corner + c * (D + 1);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            T total = at[i] * s[j];
            for (int k = 1; k <= D; ++k) total = m_fma(at[k * D + i], s[k * D + j], total);
            A[i * D + j] = total;
            hA[i * D + j] = hh * total;
        }
        T total = at[i] * o[0];
        for (int k = 1; k <= D; ++k) total = m_fma(at[k * D + i], o[k], total);
        v[i] = total;
        hv[i] = hh * total;
    }
}

template <typename T, int D>
DW_FN int piece_halvings(const T* hA, const T* hv) {
    T size = T(0);
    for (int i = 0; i < D; ++i) {
        T row = T(0);
        for (int j = 0; j < D; ++j) row = row + t_abs(hA[i * D + j]);
        row = row + t_abs(hv[i]);
        size = (row > size || row != row) ? row : size;  // a NaN wins, as amax does
    }
    return halvings_of<T>(size);
}

template <typename T, int D>
DW_FN void table_one(const T* vel, const int64_t* cells, const T* slopes, const T* at_corner, const T* sides, const int64_t c,
                     const T hh, T* out) {
    T A[D * D], v[D], hA[D * D], hv[D], eA[D * D], ev[D];
    piece_field<T, D>(vel, cells, slopes, at_corner, c, hh, A, v, hA, hv);
    block_exp_one<T, D>(hA, hv, piece_halvings<T, D>(hA, hv), sizeof(T) == 4 ? 8 : 14, eA, ev);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) out[i * (D + 1) + j] = eA[i * D + j] * sides[j];
        out[i * (D + 1) + D] = ev[i];
    }
}

// g: the gradient in the table of the piece [D, D + 1]. Writes the gradient in the velocities
// of its D + 1 vertices, g_at [D + 1, D] (the vertex k of the piece, then the component), and,
// if gh is not null, the piece's share of the gradient in h.
template <typename T, int D>
DW_FN void table_back_one(const T* vel, const int64_t* cells, const T* slopes, const T* at_corner, const T* sides, const int64_t c,
                          const T hh, const T* g, T* g_at, T* gh) {
    T A[D * D], v[D], hA[D * D], hv[D];
    piece_field<T, D>(vel, cells, slopes, at_corner, c, hh, A, v, hA, hv);
    T gEA[D * D], gEv[D], ghA[D * D], ghv[D];
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) gEA[i * D + j] = g[i * (D + 1) + j] * sides[j];
        gEv[i] = g[i * (D + 1) + D];
    }
    block_exp_back_one<T, D>(hA, hv, piece_halvings<T, D>(hA, hv), sizeof(T) == 4 ? 8 : 14, gEA, gEv, ghA, ghv);
    if (gh != nullptr) {
        T total = T(0);
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) total = m_fma(ghA[i * D + j], A[i * D + j], total);
            total = m_fma(ghv[i], v[i], total);
        }
        *gh = total;
    }
    T gA[D * D], gv[D];
    for (int m = 0; m < D * D; ++m) gA[m] = hh * ghA[m];
    for (int i = 0; i < D; ++i) gv[i] = hh * ghv[i];
    const T* s = slopes + c * (D + 1) * D;
    const T* o = at_corner + c * (D + 1);
    for (int k = 0; k <= D; ++k) {
        for (int i = 0; i < D; ++i) {
            T total = gv[i] * o[k];
            for (int j = 0; j < D; ++j) total = m_fma(gA[i * D + j], s[k * D + j], total);
            g_at[k * D + i] = total;
        }
    }
}

}  // namespace diffwarp
