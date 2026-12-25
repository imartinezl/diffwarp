// exp([[hA, hv], [0, 0]]) - I of one piece, and its exact reverse, for the C++ kernel and the
// CUDA one: `_block_exp_fwd_chunk` and `_block_exp_bwd_chunk` of simplex.py with the same
// operations in the same order, one matrix at a time. S = [hA | hv] / 2^s is D x (D + 1);
// the Taylor terms are T_k = (T_{k-1}[:, :D] S) / k, k = 2..terms, E = sum of them, and then
// s squarings E -> 2 E + E[:, :D] E. In place of the tensor code's list of the E before every
// squaring, the reverse pass takes the squarings again from the start (s is small: the step
// of a piece is short).
#pragma once

#include "point.h"

namespace diffwarp {

const int BLOCK_EXP_MOST_TERMS = 14;

// The products of the matrices are sums of fused multiply-adds in ascending order, which is
// what torch's batched product of small matrices computes on the CPU, so that the table of
// the steps is the one of the tensor operations bit for bit there.
DW_FN float m_fma(const float a, const float b, const float c) { return ::fmaf(a, b, c); }
DW_FN double m_fma(const double a, const double b, const double c) { return ::fma(a, b, c); }

template <typename T>
DW_FN T block_exp_scale(const int halvings) {
    T scale = T(1);
    for (int q = 0; q < halvings; ++q) scale = scale * T(0.5);  // exact: a power of two
    return scale;
}

// R = P[:, :D] Q for P, Q of D x (D + 1)
template <typename T, int D>
DW_FN void left_times(const T* P, const T* Q, T* R) {
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= D; ++j) {
            T total = P[i * (D + 1)] * Q[j];
            for (int l = 1; l < D; ++l) total = m_fma(P[i * (D + 1) + l], Q[l * (D + 1) + j], total);
            R[i * (D + 1) + j] = total;
        }
    }
}

template <typename T, int D>
DW_FN void square_once(T* E) {
    T P[D * (D + 1)];
    left_times<T, D>(E, E, P);
    for (int m = 0; m < D * (D + 1); ++m) E[m] = T(2) * E[m] + P[m];
}

// S and the Taylor sum E (before the squarings); with `kept`, the A parts of T_1 .. T_{terms-1}
template <typename T, int D>
DW_FN void block_exp_series(const T* hA, const T* hv, const T scale, const int terms, T* S, T* E, T* kept) {
    const int W = D + 1;
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) S[i * W + j] = hA[i * D + j] * scale;
        S[i * W + D] = hv[i] * scale;
    }
    T term[D * (D + 1)], next[D * (D + 1)];
    for (int m = 0; m < D * W; ++m) term[m] = E[m] = S[m];
    for (int k = 2; k <= terms; ++k) {
        if (kept != nullptr) {
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) kept[(k - 2) * D * D + i * D + j] = term[i * W + j];
        }
        left_times<T, D>(term, S, next);
        const T inv = T(1.0 / k);
        for (int m = 0; m < D * W; ++m) {
            term[m] = next[m] * inv;
            E[m] = E[m] + term[m];
        }
    }
}

template <typename T, int D>
DW_FN void block_exp_one(const T* hA, const T* hv, const int halvings, const int terms, T* eA, T* ev) {
    const int W = D + 1;
    T S[D * (D + 1)], E[D * (D + 1)];
    block_exp_series<T, D>(hA, hv, block_exp_scale<T>(halvings), terms, S, E, (T*)nullptr);
    for (int q = 0; q < halvings; ++q) square_once<T, D>(E);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) eA[i * D + j] = E[i * W + j];
        ev[i] = E[i * W + D];
    }
}

template <typename T, int D>
DW_FN void block_exp_back_one(
    const T* hA, const T* hv, const int halvings, const int terms, const T* gEA, const T* gEv, T* ghA, T* ghv) {
    const int W = D + 1;
    const T scale = block_exp_scale<T>(halvings);
    T S[D * (D + 1)], E0[D * (D + 1)], kept[(BLOCK_EXP_MOST_TERMS - 1) * D * D];
    block_exp_series<T, D>(hA, hv, scale, terms, S, E0, kept);
    T gE[D * (D + 1)];
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) gE[i * W + j] = gEA[i * D + j];
        gE[i * W + D] = gEv[i];
    }
    // the squarings backwards: E' = 2 E + E[:, :D] E
    for (int q = halvings - 1; q >= 0; --q) {
        T Eq[D * (D + 1)];
        for (int m = 0; m < D * W; ++m) Eq[m] = E0[m];
        for (int r = 0; r < q; ++r) square_once<T, D>(Eq);
        T g[D * (D + 1)];
        for (int i = 0; i < D; ++i) {  // 2 gE + Eq[:, :D]^T gE
            for (int j = 0; j < W; ++j) {
                T total = Eq[i] * gE[j];
                for (int l = 1; l < D; ++l) total = m_fma(Eq[l * W + i], gE[l * W + j], total);
                g[i * W + j] = T(2) * gE[i * W + j] + total;
            }
        }
        for (int i = 0; i < D; ++i) {  // [:, :D] += gE Eq^T
            for (int j = 0; j < D; ++j) {
                T total = gE[i * W] * Eq[j * W];
                for (int l = 1; l < W; ++l) total = m_fma(gE[i * W + l], Eq[j * W + l], total);
                g[i * W + j] = g[i * W + j] + total;
            }
        }
        for (int m = 0; m < D * W; ++m) gE[m] = g[m];
    }
    // the series backwards: T_k = (T_{k-1}[:, :D] S) / k
    T gTA[D * D], gS[D * (D + 1)], G[D * (D + 1)];
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            gTA[i * D + j] = gE[i * W + j];
            gS[i * W + j] = T(0);
        }
        gS[i * W + D] = gE[i * W + D];
    }
    for (int k = terms; k >= 2; --k) {
        const T inv = T(1.0 / k);
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) G[i * W + j] = gTA[i * D + j] * inv;
            G[i * W + D] = gE[i * W + D] * inv;
        }
        const T* prev = kept + (k - 2) * D * D;
        for (int i = 0; i < D; ++i) {  // gS += prev^T G
            for (int j = 0; j < W; ++j) {
                T total = prev[i] * G[j];
                for (int l = 1; l < D; ++l) total = m_fma(prev[l * D + i], G[l * W + j], total);
                gS[i * W + j] = gS[i * W + j] + total;
            }
        }
        for (int i = 0; i < D; ++i) {  // gTA = gEA + G S^T
            for (int j = 0; j < D; ++j) {
                T total = G[i * W] * S[j * W];
                for (int l = 1; l < W; ++l) total = m_fma(G[i * W + l], S[j * W + l], total);
                gTA[i * D + j] = gE[i * W + j] + total;
            }
        }
    }
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) ghA[i * D + j] = (gS[i * W + j] + gTA[i * D + j]) * scale;
        ghv[i] = gS[i * W + D] * scale;
    }
}

}  // namespace diffwarp
