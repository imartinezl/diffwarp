// The kernels of `simplex_flow(gradient="kernel")` on an NVIDIA GPU.
//
// The arithmetic of one point is in steps.h, the same that the C++ kernels run, and there is
// one thread per point. The forward kernel writes the end of each point and nothing else. The
// backward one adds what each point gives to the numbers of every piece it was in. Many
// points add to the same numbers, most of all those next to each other, which are in the same
// piece; so every sum is split in `lanes` partial sums and a thread adds to the one of its
// place among all the threads, and a thread adds what its consecutive steps in one piece give
// only once. The partial sums are then added.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <vector>

#include "bindings.h"
#include "launch.h"
#include "blockexp.h"
#include "steps.h"

namespace {

using diffwarp::blocks_for;
using diffwarp::check_launch;
using diffwarp::StepInputs;
using diffwarp::StepLdInputs;
using diffwarp::THREADS;

const int MOST_LANES = 8;
const int64_t PARTIAL_BYTES = 32 << 20;  // that the partial sums of all the maps can take

template <typename T, int D>
__global__ void steps_kernel(
    const T* __restrict__ table, const int64_t pieces, const int n0, const int n1, const int n2, const int steps,
    const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total, T* __restrict__ y) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    const int n[3] = {n0, n1, n2};
    const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * D;
    T p[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < D; ++k) p[k] = from[k];
    const T* mine = table + b * pieces * (D * (D + 1));
    for (int s = 0; s < steps; ++s) diffwarp::step<T, D>(mine, n, p);
    for (int k = 0; k < D; ++k) y[j * D + k] = p[k];
}

// Adds the numbers of one piece to the partial sums of a map: [pieces, NUMBERS]
template <typename T, int NUMBERS>
struct ToPartialSums {
    T* sums;
    __device__ __forceinline__ void operator()(const int64_t piece, const T* numbers) const {
        for (int m = 0; m < NUMBERS; ++m) atomicAdd(sums + piece * NUMBERS + m, numbers[m]);
    }
};

// sums: [n_batch, lanes, pieces, D, D + 1], or nothing if the gradient in the table is not asked
template <typename T, int D>
__global__ void steps_back_kernel(
    const T* __restrict__ table, const int64_t pieces, const int n0, const int n1, const int n2, const int steps,
    const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total,
    const T* __restrict__ gy, const int lanes, T* __restrict__ sums, T* __restrict__ dx) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    const int n[3] = {n0, n1, n2};
    const int numbers = D * (D + 1);
    const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * D;
    T start[3] = {T(0), T(0), T(0)}, lam[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < D; ++k) {
        start[k] = from[k];
        lam[k] = gy[j * D + k];
    }
    const ToPartialSums<T, D * (D + 1)> add{sums == nullptr ? (T*)nullptr : sums + (b * lanes + (j & (lanes - 1))) * pieces * numbers};
    diffwarp::back<T, D>(table + b * pieces * numbers, n, steps, start, lam, sums != nullptr, add);
    if (dx != nullptr) {
        for (int k = 0; k < D; ++k) dx[j * D + k] = lam[k];
    }
}

template <typename T, int D>
at::Tensor steps_of(const StepInputs& in) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), total = n_batch * n_points;
    at::Tensor y = at::empty({n_batch, n_points, D}, in.table.options());
    if (total > 0) {
        steps_kernel<T, D><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            in.table.data_ptr<T>(), pieces, in.n[0], in.n[1], in.n[2], in.steps, in.x.data_ptr<T>(), in.x.size(0), n_points, total, y.data_ptr<T>());
        check_launch("the kernel of the steps");
    }
    return y;
}

template <typename T, int D>
std::vector<at::Tensor> steps_back_of(const StepInputs& in, const at::Tensor& gy, const bool need_x, const bool need_table) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), total = n_batch * n_points;
    // More partial sums while there are points enough to fill them and they fit in PARTIAL_BYTES
    int lanes = 1;
    const int64_t one_lane = n_batch * pieces * D * (D + 1) * (int64_t)sizeof(T);
    while (lanes < MOST_LANES && (int64_t)lanes * 64 <= n_points && 2 * lanes * one_lane <= PARTIAL_BYTES) lanes *= 2;
    at::Tensor sums = need_table ? at::zeros({n_batch, lanes, pieces, D, D + 1}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, D}, in.table.options()) : at::Tensor();
    if (total > 0) {
        steps_back_kernel<T, D><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            in.table.data_ptr<T>(), pieces, in.n[0], in.n[1], in.n[2], in.steps, in.x.data_ptr<T>(), in.x.size(0), n_points, total,
            gy.data_ptr<T>(), lanes, need_table ? sums.data_ptr<T>() : nullptr, need_x ? dx.data_ptr<T>() : nullptr);
        check_launch("the backward kernel of the steps");
    }
    return {need_table ? sums.sum(1) : sums, dx};
}

template <typename T, int D>
__global__ void steps_ld_kernel(
    const T* __restrict__ table, const T* __restrict__ div, const T* __restrict__ h, const int64_t h_rows,
    const T* __restrict__ slopes, const T* __restrict__ consts, const int64_t* __restrict__ neighbours,
    const int64_t* __restrict__ back_f, const int64_t pieces, const int n0, const int n1, const int n2,
    const int steps, const bool crossing_term, const int max_ray,
    const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total,
    T* __restrict__ y, T* __restrict__ ld) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    const int n[3] = {n0, n1, n2};
    const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * D;
    T p[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < D; ++k) p[k] = from[k];
    T ldv = T(0);
    diffwarp::forward_ld<T, D>(
        table + b * pieces * (D * (D + 1)), div + b * pieces, h[h_rows == 1 ? 0 : b],
        slopes, consts, neighbours, back_f, n, steps, crossing_term, max_ray, p, &ldv);
    for (int k = 0; k < D; ++k) y[j * D + k] = p[k];
    ld[j] = ldv;
}

template <typename T>
struct ToDivSums {
    T* sums;
    __device__ __forceinline__ void operator()(const int64_t piece, const T val) const { atomicAdd(sums + piece, val); }
};

template <typename T, int D>
__global__ void steps_ld_back_kernel(
    const T* __restrict__ table, const T* __restrict__ div, const T* __restrict__ h, const int64_t h_rows,
    const T* __restrict__ slopes, const T* __restrict__ consts, const int64_t* __restrict__ neighbours,
    const int64_t* __restrict__ back_f, const int64_t pieces, const int n0, const int n1, const int n2,
    const int steps, const bool crossing_term, const int max_ray,
    const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total,
    const T* __restrict__ gy, const bool has_gy, const T* __restrict__ gl, const bool has_gl,
    const int lanes, T* __restrict__ sums_t, T* __restrict__ sums_d, T* __restrict__ d_h, T* __restrict__ dx) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    const int n[3] = {n0, n1, n2};
    const int numbers = D * (D + 1);
    const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * D;
    T start[3] = {T(0), T(0), T(0)}, lam[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < D; ++k) {
        start[k] = from[k];
        lam[k] = has_gy ? gy[j * D + k] : T(0);
    }
    const T glv = has_gl ? gl[j] : T(0);
    const int lane = (int)(j & (lanes - 1));
    const ToPartialSums<T, D * (D + 1)> add_t{sums_t == nullptr ? (T*)nullptr : sums_t + (b * lanes + lane) * pieces * numbers};
    const ToDivSums<T> add_d{sums_d == nullptr ? (T*)nullptr : sums_d + (b * lanes + lane) * pieces};
    T dh_pt = T(0);
    diffwarp::back_ld<T, D>(
        table + b * pieces * numbers, div + b * pieces, h[h_rows == 1 ? 0 : b],
        slopes, consts, neighbours, back_f, n, steps, crossing_term, max_ray,
        start, lam, glv, has_gl, sums_t != nullptr, sums_d != nullptr, add_t, add_d, &dh_pt);
    if (d_h != nullptr) atomicAdd(d_h + b, dh_pt);
    if (dx != nullptr) {
        for (int k = 0; k < D; ++k) dx[j * D + k] = lam[k];
    }
}

template <typename T, int D>
std::vector<at::Tensor> steps_ld_of(const StepLdInputs& in) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), total = n_batch * n_points;
    const int max_ray = 4 * (in.n[0] + in.n[1] + (D == 3 ? in.n[2] : 0)) + 8;
    at::Tensor y = at::empty({n_batch, n_points, D}, in.table.options());
    at::Tensor ld = at::empty({n_batch, n_points}, in.table.options());
    if (total > 0) {
        steps_ld_kernel<T, D><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            in.table.data_ptr<T>(), in.div.data_ptr<T>(), in.h.data_ptr<T>(), in.h.size(0),
            in.slopes.data_ptr<T>(), in.consts.data_ptr<T>(), in.neighbours.data_ptr<int64_t>(), in.back.data_ptr<int64_t>(),
            pieces, in.n[0], in.n[1], in.n[2], in.steps, in.crossing_term, max_ray,
            in.x.data_ptr<T>(), in.x.size(0), n_points, total, y.data_ptr<T>(), ld.data_ptr<T>());
        check_launch("the log-determinant kernel of the steps");
    }
    return {y, ld};
}

template <typename T, int D>
std::vector<at::Tensor> steps_ld_back_of(
    const StepLdInputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_div, const bool need_h) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), total = n_batch * n_points;
    const int max_ray = 4 * (in.n[0] + in.n[1] + (D == 3 ? in.n[2] : 0)) + 8;
    int lanes = 1;
    const int64_t one_lane = n_batch * pieces * (D * (D + 1) + 1) * (int64_t)sizeof(T);
    while (lanes < MOST_LANES && (int64_t)lanes * 64 <= n_points && 2 * lanes * one_lane <= PARTIAL_BYTES) lanes *= 2;
    at::Tensor sums_t = need_table ? at::zeros({n_batch, lanes, pieces, D, D + 1}, in.table.options()) : at::Tensor();
    at::Tensor sums_d = need_div ? at::zeros({n_batch, lanes, pieces}, in.table.options()) : at::Tensor();
    at::Tensor d_h = need_h ? at::zeros({n_batch}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, D}, in.table.options()) : at::Tensor();
    if (total > 0) {
        steps_ld_back_kernel<T, D><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            in.table.data_ptr<T>(), in.div.data_ptr<T>(), in.h.data_ptr<T>(), in.h.size(0),
            in.slopes.data_ptr<T>(), in.consts.data_ptr<T>(), in.neighbours.data_ptr<int64_t>(), in.back.data_ptr<int64_t>(),
            pieces, in.n[0], in.n[1], in.n[2], in.steps, in.crossing_term, max_ray,
            in.x.data_ptr<T>(), in.x.size(0), n_points, total,
            has_gy ? gy.data_ptr<T>() : nullptr, has_gy, has_gl ? gl.data_ptr<T>() : nullptr, has_gl,
            lanes, need_table ? sums_t.data_ptr<T>() : nullptr, need_div ? sums_d.data_ptr<T>() : nullptr,
            need_h ? d_h.data_ptr<T>() : nullptr, need_x ? dx.data_ptr<T>() : nullptr);
        check_launch("the backward log-determinant kernel of the steps");
    }
    return {need_table ? sums_t.sum(1) : sums_t, need_div ? sums_d.sum(1) : sums_d, d_h, dx};
}

template <typename T, int D>
__global__ void block_exp_kernel(const T* __restrict__ hA, const T* __restrict__ hv, const T* __restrict__ halvings, const int64_t m,
                                 T* __restrict__ eA, T* __restrict__ ev) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    diffwarp::block_exp_one<T, D>(hA + i * D * D, hv + i * D, (int)halvings[i], sizeof(T) == 4 ? 8 : 14, eA + i * D * D, ev + i * D);
}

template <typename T, int D>
__global__ void block_exp_back_kernel(const T* __restrict__ hA, const T* __restrict__ hv, const T* __restrict__ halvings, const int64_t m,
                                      const T* __restrict__ gA, const T* __restrict__ gv, T* __restrict__ oA, T* __restrict__ ov) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    diffwarp::block_exp_back_one<T, D>(hA + i * D * D, hv + i * D, (int)halvings[i], sizeof(T) == 4 ? 8 : 14, gA + i * D * D, gv + i * D,
                                       oA + i * D * D, ov + i * D);
}

}  // namespace

namespace diffwarp {

void block_exp_cuda(const at::Tensor& hA, const at::Tensor& hv, const at::Tensor& halvings, at::Tensor& eA, at::Tensor& ev) {
    const at::cuda::CUDAGuard guard(hA.device());
    const int64_t m = hA.size(0);
    const auto stream = at::cuda::getCurrentCUDAStream();
#define DW_BE(T, D) block_exp_kernel<T, D><<<blocks_for(m), THREADS, 0, stream>>>( \
        hA.data_ptr<T>(), hv.data_ptr<T>(), halvings.data_ptr<T>(), m, eA.data_ptr<T>(), ev.data_ptr<T>())
    if (hA.scalar_type() == at::kFloat) { if (hA.size(1) == 2) DW_BE(float, 2); else DW_BE(float, 3); }
    else { if (hA.size(1) == 2) DW_BE(double, 2); else DW_BE(double, 3); }
#undef DW_BE
    check_launch("the kernel of the block exponential");
}

void block_exp_back_cuda(const at::Tensor& hA, const at::Tensor& hv, const at::Tensor& halvings, const at::Tensor& gA,
                         const at::Tensor& gv, at::Tensor& oA, at::Tensor& ov) {
    const at::cuda::CUDAGuard guard(hA.device());
    const int64_t m = hA.size(0);
    const auto stream = at::cuda::getCurrentCUDAStream();
#define DW_BEB(T, D) block_exp_back_kernel<T, D><<<blocks_for(m), THREADS, 0, stream>>>( \
        hA.data_ptr<T>(), hv.data_ptr<T>(), halvings.data_ptr<T>(), m, gA.data_ptr<T>(), gv.data_ptr<T>(), oA.data_ptr<T>(), ov.data_ptr<T>())
    if (hA.scalar_type() == at::kFloat) { if (hA.size(1) == 2) DW_BEB(float, 2); else DW_BEB(float, 3); }
    else { if (hA.size(1) == 2) DW_BEB(double, 2); else DW_BEB(double, 3); }
#undef DW_BEB
    check_launch("the backward kernel of the block exponential");
}

at::Tensor steps_cuda(const StepInputs& in) {
    const at::cuda::CUDAGuard guard(in.table.device());
    const bool flat = in.table.size(2) == 2;
    if (in.table.scalar_type() == at::kFloat) return flat ? steps_of<float, 2>(in) : steps_of<float, 3>(in);
    return flat ? steps_of<double, 2>(in) : steps_of<double, 3>(in);
}

std::vector<at::Tensor> steps_back_cuda(const StepInputs& in, const at::Tensor& gy, const bool need_x, const bool need_table) {
    const at::cuda::CUDAGuard guard(in.table.device());
    const bool flat = in.table.size(2) == 2;
    if (in.table.scalar_type() == at::kFloat) {
        return flat ? steps_back_of<float, 2>(in, gy, need_x, need_table) : steps_back_of<float, 3>(in, gy, need_x, need_table);
    }
    return flat ? steps_back_of<double, 2>(in, gy, need_x, need_table) : steps_back_of<double, 3>(in, gy, need_x, need_table);
}

std::vector<at::Tensor> steps_ld_cuda(const StepLdInputs& in) {
    const at::cuda::CUDAGuard guard(in.table.device());
    const bool flat = in.table.size(2) == 2;
    if (in.table.scalar_type() == at::kFloat) return flat ? steps_ld_of<float, 2>(in) : steps_ld_of<float, 3>(in);
    return flat ? steps_ld_of<double, 2>(in) : steps_ld_of<double, 3>(in);
}

std::vector<at::Tensor> steps_ld_back_cuda(
    const StepLdInputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_div, const bool need_h) {
    const at::cuda::CUDAGuard guard(in.table.device());
    const bool flat = in.table.size(2) == 2;
    if (in.table.scalar_type() == at::kFloat) {
        return flat ? steps_ld_back_of<float, 2>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h)
                    : steps_ld_back_of<float, 3>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h);
    }
    return flat ? steps_ld_back_of<double, 2>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h)
                : steps_ld_back_of<double, 3>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_div, need_h);
}

}  // namespace diffwarp
