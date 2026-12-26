// What Python hands to the kernels, for the C++ file and for the CUDA one.
#pragma once

#include <ATen/ATen.h>
#include <vector>

#include "point.h"

namespace diffwarp {

// All the tensors are contiguous, of one precision and on one device.
struct Inputs {
    at::Tensor x;           // [1 or n_batch, n_points]
    at::Tensor V;           // [n_batch, nc + 1]
    at::Tensor verts;       // [1 or n_batch, nc + 1]
    at::Tensor t;           // [1 or n_batch], >= 0
    bool uniform;           // cells of equal width
    double xmin, width;     // of the cells of equal width
    bool contained;
    bool t_is_scalar = false;  // the CUDA kernels then take t_scalar by value and t is not read
    double t_scalar = 0.0;
};

// The tables of every map, which the kernels fill before they follow any point
struct Built {
    at::Tensor slope;                  // [n_batch, nc]
    at::Tensor Q, W;                   // [n_batch, nc + 1]
    at::Tensor stop_left, stop_right;  // [n_batch, nc + 1], int32
};

inline Built empty_tables(const Inputs& in) {
    const int64_t n_batch = in.V.size(0), n1 = in.V.size(1);
    const auto integers = in.V.options().dtype(at::kInt);
    return Built{
        at::empty({n_batch, n1 - 1}, in.V.options()), at::empty({n_batch, n1}, in.V.options()), at::empty({n_batch, n1}, in.V.options()),
        at::empty({n_batch, n1}, integers), at::empty({n_batch, n1}, integers)};
}

template <typename T>
Tables<T> tables_of(const Inputs& in, const Built& built) {
    Tables<T> s;
    s.V = in.V.data_ptr<T>();
    s.slope = built.slope.defined() ? built.slope.data_ptr<T>() : nullptr;
    s.Q = built.Q.defined() ? built.Q.data_ptr<T>() : nullptr;
    s.W = built.W.defined() ? built.W.data_ptr<T>() : nullptr;
    s.verts = in.verts.data_ptr<T>();
    s.t = in.t_is_scalar ? nullptr : in.t.data_ptr<T>();
    s.stop_left = built.stop_left.defined() ? built.stop_left.data_ptr<int32_t>() : nullptr;
    s.stop_right = built.stop_right.defined() ? built.stop_right.data_ptr<int32_t>() : nullptr;
    s.nc = (int)in.V.size(1) - 1;
    s.verts_rows = in.verts.size(0);
    s.t_rows = in.t_is_scalar ? 1 : in.t.size(0);
    s.uniform = in.uniform;
    s.xmin = (T)in.xmin;
    s.width = (T)in.width;
    s.contained = in.contained;
    s.t_is_scalar = in.t_is_scalar;
    s.t_scalar = (T)in.t_scalar;
    return s;
}

// Defined in kernels.cu
std::vector<at::Tensor> flow_cuda(const Inputs& in, bool log_derivative);
std::vector<at::Tensor> gradients_cuda(const Inputs& in, const at::Tensor& gy, bool has_gy, const at::Tensor& gl, bool has_gl, bool need_x);
bool all_finite_cuda(const at::Tensor& a, const at::Tensor& b);

// The fixed steps of `simplex_flow`: the points [1 or n_batch, n_points, D], the table of the
// steps of every map [n_batch, pieces, D, D + 1], the boxes along each axis and the steps
struct StepInputs {
    at::Tensor x, table;
    int n[3];
    int steps;
};

// Same as StepInputs, plus per-piece divergence and mesh ray-walking tables for log_determinant
struct StepLdInputs {
    at::Tensor x, table, div, h, slopes, consts, neighbours, back;
    int n[3];
    int steps;
    bool crossing_term;
};

// Defined in steps.cu
at::Tensor steps_cuda(const StepInputs& in);
std::vector<at::Tensor> steps_back_cuda(const StepInputs& in, const at::Tensor& gy, bool need_x, bool need_table);
void block_exp_cuda(const at::Tensor& hA, const at::Tensor& hv, const at::Tensor& halvings, at::Tensor& eA, at::Tensor& ev);
void block_exp_back_cuda(const at::Tensor& hA, const at::Tensor& hv, const at::Tensor& halvings, const at::Tensor& gA,
                         const at::Tensor& gv, at::Tensor& oA, at::Tensor& ov);
// The whole table of the steps, from the velocities at the vertices (table.h): what Python
// hands over is checked in steps.cpp
struct TableInputs {
    at::Tensor vel, h, cells, slopes, at_corner, sides;
};
void table_steps_cuda(const TableInputs& in, at::Tensor& table);
// g_table [n_batch, pieces, D, D + 1]; order, offsets: the slots c (D + 1) + k of every vertex
// (CSR); returns [g_vel, gh per piece [n_batch, pieces] or undefined]
std::vector<at::Tensor> table_steps_back_cuda(const TableInputs& in, const at::Tensor& g_table, const at::Tensor& order,
                                              const at::Tensor& offsets, bool need_h);
std::vector<at::Tensor> steps_ld_cuda(const StepLdInputs& in);
std::vector<at::Tensor> steps_ld_back_cuda(
    const StepLdInputs& in, const at::Tensor& gy, bool has_gy, const at::Tensor& gl, bool has_gl,
    bool need_x, bool need_table, bool need_div, bool need_h);

// The exact flow on triangles of `triangle_flow`: points [1 or n_batch, n_points, 2],
// affine table [n_batch, n_tri, 6], fixed points lam_star [n_batch, n_tri, 3],
// x_star [n_batch, n_tri, 2], fp_valid [n_batch, n_tri] (uint8),
// mesh geometry [n_tri, 8], mesh neighbours [n_tri, 3] (int64), t_abs [1 or n_batch]
struct TriangleInputs {
    at::Tensor x, table, lam_star, x_star, fp_valid, geometry, neighbours, t_abs;
    int n0, n1;
    int max_crossings;
};

// Defined in triangle.cu
std::vector<at::Tensor> triangle_flow_cuda(const TriangleInputs& in);
std::vector<at::Tensor> triangle_back_cuda(
    const TriangleInputs& in, const at::Tensor& gy, bool has_gy, const at::Tensor& gl, bool has_gl,
    bool need_x, bool need_table, bool need_t);

}  // namespace diffwarp
