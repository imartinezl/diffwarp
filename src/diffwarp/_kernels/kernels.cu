// The kernels of `cpa_flow(gradient="kernel")` on an NVIDIA GPU.
//
// The arithmetic is in point.h, the same that the C++ kernels run. A first kernel, with one
// thread per map, fills the tables of the cells. Then there is one thread per point. The
// forward kernel writes the end of each trajectory and nothing else. The backward one adds
// what each point gives to the vertices of its own cell and of the cell where it ends, and to
// the two ends of the range of cells that it crosses whole: six numbers per point, whatever
// the number of cells. Many points add to the same number, so every sum is split in `lanes`
// partial sums and a thread adds to the one of its place among all the threads: those of a
// warp then never wait for each other, and with few cells, where all the points of a map add
// to a handful of numbers, neither do those of nearby blocks. The partial sums are then added,
// and a last kernel, again with one thread per map, adds what the cells that are crossed
// whole give.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <vector>

#include "bindings.h"
#include "launch.h"

namespace {

using diffwarp::blocks_for;
using diffwarp::check_launch;
using diffwarp::THREADS;
const int64_t PARTIAL_SUMS = 16384;  // numbers that the partial sums of one map can take

template <typename T>
__global__ void tables_kernel(
    const diffwarp::Tables<T> s, const int64_t n_batch,
    T* __restrict__ slope, T* __restrict__ Q, T* __restrict__ W, int64_t* __restrict__ stop_left, int64_t* __restrict__ stop_right) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_batch) return;
    const int64_t n1 = s.nc + 1;
    diffwarp::fill_tables(
        s.V + b * n1, diffwarp::verts_of(s, b), s.uniform, s.width, diffwarp::time_of(s, b), s.nc,
        slope + b * s.nc, Q + b * n1, W + b * n1, stop_left + b * n1, stop_right + b * n1);
}

template <typename T>
__global__ void flow_kernel(
    const diffwarp::Tables<T> s, const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total,
    T* __restrict__ y, T* __restrict__ log_d) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    const diffwarp::Field<T> f = diffwarp::field_of(s, b);
    y[j] = diffwarp::flow(x[(x_rows == 1 ? 0 : b * n_points) + i], f, log_d == nullptr ? (T*)nullptr : log_d + j);
}

// sums: [n_batch, lanes, 2 (nc + 1) + 1], for every map and lane what the points add to the
// vertices, then to the ends of the cells that they cross whole, then to the time
template <typename T>
__global__ void gradients_kernel(
    const diffwarp::Tables<T> s, const T* __restrict__ x, const int64_t x_rows, const int64_t n_points, const int64_t total,
    const T* __restrict__ gy, const T* __restrict__ gl, const int lanes, T* __restrict__ sums, T* __restrict__ dx) {
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    const int64_t b = j / n_points, i = j - b * n_points;
    const diffwarp::Field<T> f = diffwarp::field_of(s, b);
    const diffwarp::Shares<T> sh = diffwarp::shares(
        x[(x_rows == 1 ? 0 : b * n_points) + i], f, gy == nullptr ? T(0) : gy[j], gl != nullptr, gl == nullptr ? T(0) : gl[j]);
    const int64_t n1 = s.nc + 1;
    T* dV = sums + (b * lanes + (j & (lanes - 1))) * (2 * n1 + 1);
    T* ends = dV + n1;
    atomicAdd(dV + sh.c, sh.own_left);
    atomicAdd(dV + sh.c + 1, sh.own_right);
    if (sh.leaves) {
        atomicAdd(dV + sh.m, sh.last_left);
        atomicAdd(dV + sh.m + 1, sh.last_right);
        atomicAdd(ends + (sh.right ? sh.c + 1 : sh.m + 1), sh.through);
        atomicAdd(ends + (sh.right ? sh.m : sh.c), -sh.through);
    }
    atomicAdd(dV + 2 * n1, sh.weight);
    if (dx != nullptr) dx[j] = sh.dx;
}

// sums: [n_batch, 2 (nc + 1) + 1], the partial sums of every map added
template <typename T>
__global__ void whole_cells_kernel(const diffwarp::Tables<T> s, const int64_t n_batch, const T* __restrict__ sums, T* __restrict__ dV, T* __restrict__ dt) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_batch) return;
    const int64_t n1 = s.nc + 1;
    const T* mine = sums + b * (2 * n1 + 1);
    T* out = dV + b * n1;
    for (int64_t k = 0; k < n1; ++k) out[k] = mine[k];
    dt[b] = mine[2 * n1];
    const T* V = s.V + b * n1;
    const T* verts = diffwarp::verts_of(s, b);
    const T t = diffwarp::time_of(s, b);
    T through = T(0);
    for (int c = 0; c < s.nc; ++c) {
        through += mine[n1 + c];
        T to_left, to_right;
        diffwarp::whole_cell(V, s.uniform ? s.width : verts[c + 1] - verts[c], t, c, s.nc, through, &to_left, &to_right);
        out[c] += to_left;
        out[c + 1] += to_right;
    }
}

// The tables of every map
template <typename T>
diffwarp::Built tables_of_maps(const diffwarp::Inputs& in) {
    const diffwarp::Built built = diffwarp::empty_tables(in);
    const int64_t n_batch = in.V.size(0);
    if (n_batch > 0) {
        tables_kernel<T><<<blocks_for(n_batch), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            diffwarp::tables_of<T>(in, built), n_batch, built.slope.data_ptr<T>(), built.Q.data_ptr<T>(), built.W.data_ptr<T>(),
            built.stop_left.data_ptr<int64_t>(), built.stop_right.data_ptr<int64_t>());
        check_launch("the kernel of the cells");
    }
    return built;
}

template <typename T>
std::vector<at::Tensor> flow_of(const diffwarp::Inputs& in, const bool log_derivative) {
    const int64_t n_batch = in.V.size(0), n_points = in.x.size(1), total = n_batch * n_points;
    at::Tensor y = at::empty({n_batch, n_points}, in.V.options());
    at::Tensor log_d = log_derivative ? at::empty({n_batch, n_points}, in.V.options()) : at::Tensor();
    if (total > 0) {
        const diffwarp::Built built = tables_of_maps<T>(in);
        flow_kernel<T><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            diffwarp::tables_of<T>(in, built), in.x.data_ptr<T>(), in.x.size(0), n_points, total, y.data_ptr<T>(),
            log_derivative ? log_d.data_ptr<T>() : nullptr);
        check_launch("the forward kernel");
    }
    if (log_derivative) return {y, log_d};
    return {y};
}

template <typename T>
std::vector<at::Tensor> gradients_of(
    const diffwarp::Inputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl, const bool need_x) {
    const int64_t n_batch = in.V.size(0), n_points = in.x.size(1), total = n_batch * n_points, n1 = in.V.size(1);
    // At least as many partial sums as threads of a warp, when there are points enough to
    // fill them, and more while those of a map are no more than PARTIAL_SUMS numbers
    int lanes = 1;
    while ((int64_t)lanes * 64 <= n_points && (lanes < 32 || 2 * (int64_t)lanes * (2 * n1 + 1) <= PARTIAL_SUMS)) lanes *= 2;
    at::Tensor sums = at::zeros({n_batch, lanes, 2 * n1 + 1}, in.V.options());
    at::Tensor dV = at::empty({n_batch, n1}, in.V.options());
    at::Tensor dt = at::empty({n_batch}, in.V.options());
    at::Tensor dx = need_x ? at::empty({n_batch, n_points}, in.V.options()) : at::Tensor();
    if (n_batch > 0) {
        const diffwarp::Built built = tables_of_maps<T>(in);
        const diffwarp::Tables<T> s = diffwarp::tables_of<T>(in, built);
        if (total > 0) {
            gradients_kernel<T><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
                s, in.x.data_ptr<T>(), in.x.size(0), n_points, total, has_gy ? gy.data_ptr<T>() : nullptr,
                has_gl ? gl.data_ptr<T>() : nullptr, lanes, sums.data_ptr<T>(), need_x ? dx.data_ptr<T>() : nullptr);
            check_launch("the backward kernel");
        }
        sums = sums.sum(1);
        whole_cells_kernel<T><<<blocks_for(n_batch), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            s, n_batch, sums.data_ptr<T>(), dV.data_ptr<T>(), dt.data_ptr<T>());
        check_launch("the kernel of the cells that are crossed whole");
    }
    return {dV, dt, dx};
}

}  // namespace

namespace diffwarp {

std::vector<at::Tensor> flow_cuda(const Inputs& in, const bool log_derivative) {
    const at::cuda::CUDAGuard guard(in.V.device());
    return in.V.scalar_type() == at::kFloat ? flow_of<float>(in, log_derivative) : flow_of<double>(in, log_derivative);
}

std::vector<at::Tensor> gradients_cuda(
    const Inputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl, const bool need_x) {
    const at::cuda::CUDAGuard guard(in.V.device());
    if (in.V.scalar_type() == at::kFloat) return gradients_of<float>(in, gy, has_gy, gl, has_gl, need_x);
    return gradients_of<double>(in, gy, has_gy, gl, has_gl, need_x);
}

}  // namespace diffwarp
