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
#include "steps.h"

namespace {

using diffwarp::blocks_for;
using diffwarp::check_launch;
using diffwarp::StepInputs;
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

}  // namespace

namespace diffwarp {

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

}  // namespace diffwarp
