// The kernels of `triangle_flow(gradient="kernel")` on an NVIDIA GPU.
//
// The arithmetic of one point is in triangle.h, the same that the C++ kernels run, and there is
// one thread per point. The forward kernel writes y and log_det (and counts any point that did
// not finish within max_crossings). The backward kernel runs the exact checkpointed adjoint per
// point and accumulates into lane-split partial sums for d_table and d_t to minimise atomic
// contention, then reduces across lanes.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <vector>

#include "bindings.h"
#include "launch.h"
#include "triangle.h"

namespace {

using diffwarp::blocks_for;
using diffwarp::check_launch;
using diffwarp::THREADS;
using diffwarp::TriangleInputs;
using diffwarp::TriMesh;

const int TRI_MOST_LANES = 8;
const int64_t TRI_PARTIAL_BYTES = 32 << 20;

template <typename T>
__global__ void triangle_flow_kernel(
    const T* __restrict__ table, const T* __restrict__ lam_star, const T* __restrict__ x_star,
    const uint8_t* __restrict__ fp_valid, const T* __restrict__ geometry, const int64_t* __restrict__ nbrs,
    const T* __restrict__ t_abs_ptr, const int64_t t_rows,
    const int64_t n_tri, const int n0, const int n1, const int max_crossings,
    const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total,
    T* __restrict__ y, T* __restrict__ log_det, int* __restrict__ unfinished) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    TriMesh<T> mesh;
    mesh.table = table + b * n_tri * 6;
    mesh.lam_star = lam_star + b * n_tri * 3;
    mesh.x_star = x_star + b * n_tri * 2;
    mesh.fp_valid = fp_valid + b * n_tri;
    mesh.geometry = geometry;
    mesh.nbrs = nbrs;
    mesh.n0 = n0;
    mesh.n1 = n1;
    const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * 2;
    const T t_abs = t_abs_ptr[t_rows == 1 ? 0 : b];
    T y0, y1, ld;
    if (!diffwarp::tri_flow_point(mesh, from[0], from[1], t_abs, max_crossings, &y0, &y1, &ld)) {
        atomicAdd(unfinished, 1);
    }
    y[2 * j] = y0;
    y[2 * j + 1] = y1;
    log_det[j] = ld;
}

template <typename T>
struct ToTriPartialSums {
    T* sums;
    __device__ __forceinline__ void operator()(const int64_t tri, const T* d_row) const {
        for (int m = 0; m < 6; ++m) atomicAdd(sums + tri * 6 + m, d_row[m]);
    }
};

template <typename T>
__global__ void triangle_back_kernel(
    const T* __restrict__ table, const T* __restrict__ lam_star, const T* __restrict__ x_star,
    const uint8_t* __restrict__ fp_valid, const T* __restrict__ geometry, const int64_t* __restrict__ nbrs,
    const T* __restrict__ t_abs_ptr, const int64_t t_rows,
    const int64_t n_tri, const int n0, const int n1, const int max_crossings,
    const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total,
    const T* __restrict__ gy, const T* __restrict__ gl,
    const int lanes, T* __restrict__ sums_table, T* __restrict__ sums_t, T* __restrict__ dx) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    TriMesh<T> mesh;
    mesh.table = table + b * n_tri * 6;
    mesh.lam_star = lam_star + b * n_tri * 3;
    mesh.x_star = x_star + b * n_tri * 2;
    mesh.fp_valid = fp_valid + b * n_tri;
    mesh.geometry = geometry;
    mesh.nbrs = nbrs;
    mesh.n0 = n0;
    mesh.n1 = n1;
    const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * 2;
    const T t_abs = t_abs_ptr[t_rows == 1 ? 0 : b];
    const T gy0 = gy == nullptr ? T(0) : gy[2 * j];
    const T gy1 = gy == nullptr ? T(0) : gy[2 * j + 1];
    const T glv = gl == nullptr ? T(0) : gl[j];
    const int lane = (int)(j & (lanes - 1));
    const ToTriPartialSums<T> add{sums_table == nullptr ? (T*)nullptr : sums_table + (b * lanes + lane) * n_tri * 6};
    T point_dx[2];
    T point_dt = T(0);
    diffwarp::tri_back_point(
        mesh, from[0], from[1], t_abs, max_crossings,
        gy0, gy1, glv, dx == nullptr ? (T*)nullptr : point_dx, &point_dt, sums_table != nullptr, add);
    if (dx != nullptr) {
        dx[2 * j] = point_dx[0];
        dx[2 * j + 1] = point_dx[1];
    }
    if (sums_t != nullptr && point_dt != T(0)) {
        atomicAdd(sums_t + b * lanes + lane, point_dt);
    }
}

template <typename T>
std::vector<at::Tensor> triangle_flow_of(const TriangleInputs& in) {
    const int64_t n_batch = in.table.size(0), n_tri = in.table.size(1), n_points = in.x.size(1), total = n_batch * n_points;
    at::Tensor y = at::empty({n_batch, n_points, 2}, in.table.options());
    at::Tensor log_det = at::empty({n_batch, n_points}, in.table.options());
    if (total > 0) {
        at::Tensor unfinished = at::zeros({1}, in.table.options().dtype(at::kInt));
        triangle_flow_kernel<T><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            in.table.data_ptr<T>(), in.lam_star.data_ptr<T>(), in.x_star.data_ptr<T>(),
            in.fp_valid.data_ptr<uint8_t>(), in.geometry.data_ptr<T>(), in.neighbours.data_ptr<int64_t>(),
            in.t_abs.data_ptr<T>(), in.t_abs.size(0),
            n_tri, in.n0, in.n1, in.max_crossings,
            in.x.data_ptr<T>(), in.x.size(0), n_points, total,
            y.data_ptr<T>(), log_det.data_ptr<T>(), unfinished.data_ptr<int>());
        check_launch("the forward kernel of triangle_flow");
        const int bad = unfinished.item<int>();
        TORCH_CHECK(
            bad == 0, bad, " points have not finished after ", in.max_crossings,
            " pieces of trajectory; pass a larger max_crossings");
    }
    return {y, log_det};
}

template <typename T>
std::vector<at::Tensor> triangle_back_of(
    const TriangleInputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_t) {
    const int64_t n_batch = in.table.size(0), n_tri = in.table.size(1), n_points = in.x.size(1), total = n_batch * n_points;
    int lanes = 1;
    const int64_t one_lane = n_batch * n_tri * 6 * (int64_t)sizeof(T);
    while (lanes < TRI_MOST_LANES && (int64_t)lanes * 64 <= n_points && 2 * lanes * one_lane <= TRI_PARTIAL_BYTES) lanes *= 2;
    at::Tensor sums_table = need_table ? at::zeros({n_batch, lanes, n_tri, 6}, in.table.options()) : at::Tensor();
    at::Tensor sums_t = need_t ? at::zeros({n_batch, lanes}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, 2}, in.table.options()) : at::Tensor();
    if (total > 0) {
        triangle_back_kernel<T><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            in.table.data_ptr<T>(), in.lam_star.data_ptr<T>(), in.x_star.data_ptr<T>(),
            in.fp_valid.data_ptr<uint8_t>(), in.geometry.data_ptr<T>(), in.neighbours.data_ptr<int64_t>(),
            in.t_abs.data_ptr<T>(), in.t_abs.size(0),
            n_tri, in.n0, in.n1, in.max_crossings,
            in.x.data_ptr<T>(), in.x.size(0), n_points, total,
            has_gy ? gy.data_ptr<T>() : nullptr, has_gl ? gl.data_ptr<T>() : nullptr,
            lanes,
            need_table ? sums_table.data_ptr<T>() : nullptr,
            need_t ? sums_t.data_ptr<T>() : nullptr,
            need_x ? dx.data_ptr<T>() : nullptr);
        check_launch("the backward kernel of triangle_flow");
    }
    return {need_table ? sums_table.sum(1) : sums_table, need_t ? sums_t.sum(1) : sums_t, dx};
}

}  // namespace

namespace diffwarp {

std::vector<at::Tensor> triangle_flow_cuda(const TriangleInputs& in) {
    const at::cuda::CUDAGuard guard(in.table.device());
    return in.table.scalar_type() == at::kFloat ? triangle_flow_of<float>(in) : triangle_flow_of<double>(in);
}

std::vector<at::Tensor> triangle_back_cuda(
    const TriangleInputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_t) {
    const at::cuda::CUDAGuard guard(in.table.device());
    if (in.table.scalar_type() == at::kFloat) {
        return triangle_back_of<float>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_t);
    }
    return triangle_back_of<double>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_t);
}

}  // namespace diffwarp
