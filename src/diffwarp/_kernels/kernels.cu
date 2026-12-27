// The kernels of `cpa_flow(gradient="kernel")` on an NVIDIA GPU.
//
// The forward pass is one kernel when the cells are few (FUSED_CELLS) and a block of threads
// holds the points of at most two maps (n_points >= THREADS): each block builds the tables of
// its maps in shared memory, the cells in parallel, one thread per cell, and the running sums
// in order by one thread, so the tables are those of `fill_tables` bit for bit. Otherwise, and
// in the backward pass, the tables are filled by a kernel of their own, as described below.
// The index of a point is 32 bits when all the points fit (a 64-bit division per thread is
// several times dearer), which changes no number.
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

#include <algorithm>
#include <vector>

#include "bindings.h"
#include "launch.h"

namespace {

using diffwarp::blocks_for;
using diffwarp::check_launch;
using diffwarp::THREADS;
const int64_t PARTIAL_SUMS = 16384;  // numbers that the partial sums of one map can take
const int FUSED_CELLS = 256;          // at most THREADS: one thread per cell builds the shared tables
const int64_t INT32_POINTS = 2147483647LL;

template <typename T>
__global__ void tables_kernel(
    const diffwarp::Tables<T> s, const int64_t n_batch,
    T* __restrict__ slope, T* __restrict__ Q, T* __restrict__ W, int32_t* __restrict__ stop_left, int32_t* __restrict__ stop_right) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_batch) return;
    const int64_t n1 = s.nc + 1;
    diffwarp::fill_tables(
        s.V + b * n1, diffwarp::verts_of(s, b), s.uniform, s.width, diffwarp::time_of(s, b), s.nc,
        slope + b * s.nc, Q + b * n1, W + b * n1, stop_left + b * n1, stop_right + b * n1);
}

template <typename T, typename I>
__global__ void flow_kernel(
    const diffwarp::Tables<T> s, const T* __restrict__ x, const int64_t x_rows, const I n_points, const I total,
    T* __restrict__ y, T* __restrict__ log_d) {
    const I j = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x;
    if (j >= total) return;
    const I b = j / n_points, i = j - b * n_points;
    const diffwarp::Field<T> f = diffwarp::field_of(s, (int64_t)b);
    y[j] = diffwarp::flow(x[(x_rows == 1 ? 0 : (int64_t)b * n_points) + i], f, log_d == nullptr ? (T*)nullptr : log_d + j);
}

// The bytes of shared memory of the tables of one map, laid out as in `shared_tables`
template <typename T>
__host__ __device__ inline int64_t shared_bytes_of_map(const int nc) {
    const int64_t n1 = nc + 1;
    const int64_t floats = (nc + 2 * n1) * (int64_t)sizeof(T);
    return (floats + 7) / 8 * 8 + 2 * n1 * (int64_t)sizeof(int32_t);
}

// `fill_tables` of the map b into shared memory, with all the threads of the block: the cells
// in parallel (cell() is a pure function of its cell), then the running sums Q and W and the
// stops in the order of `fill_tables` by one thread, `serial`. The caller synchronises after.
template <typename T>
__device__ inline void shared_tables(
    const diffwarp::Tables<T>& s, const int64_t b, char* base, const bool serial,
    T*& slope, T*& Q, T*& W, int32_t*& stop_left, int32_t*& stop_right) {
    const int nc = s.nc, n1 = nc + 1;
    slope = reinterpret_cast<T*>(base);
    Q = slope + nc;
    W = Q + n1;
    stop_left = reinterpret_cast<int32_t*>(base + ((nc + 2 * (int64_t)n1) * (int64_t)sizeof(T) + 7) / 8 * 8);
    stop_right = stop_left + n1;
    const T* V = s.V + b * n1;
    const T* verts = diffwarp::verts_of(s, b);
    const T t = diffwarp::time_of(s, b);
    for (int c = threadIdx.x; c < nc; c += blockDim.x) {
        const diffwarp::Cell<T> k = diffwarp::cell(V, s.uniform ? s.width : verts[c + 1] - verts[c], t, c, nc);
        slope[c] = k.slope;
        Q[c + 1] = k.time;              // the crossing time, summed below
        W[c + 1] = k.slope * k.time;    // the same product as in fill_tables (no contraction: --fmad=false)
        stop_right[c] = k.crossable ? 1 : 0;
    }
    __syncthreads();
    if (serial) {
        Q[0] = T(0);
        W[0] = T(0);
        stop_left[0] = -1;
        int32_t first = 0;
        for (int c = 0; c < nc; ++c) {
            Q[c + 1] = Q[c] + Q[c + 1];
            W[c + 1] = W[c] + W[c + 1];
            if (stop_right[c] == 0) first = c + 1;
            stop_left[c + 1] = first - 1;
        }
        stop_right[nc] = nc;
        for (int c = nc - 1; c >= 0; --c) stop_right[c] = stop_right[c] != 0 ? stop_right[c + 1] : c;
    }
}

// The tables and the flow in one kernel: the points of a block belong to at most two maps
template <typename T, typename I>
__global__ void fused_flow_kernel(
    const diffwarp::Tables<T> s, const T* __restrict__ x, const int64_t x_rows, const I n_points, const I total,
    T* __restrict__ y, T* __restrict__ log_d) {
    extern __shared__ __align__(16) char shared[];
    const I first_j = (I)blockIdx.x * (I)blockDim.x;
    const I last_j = (first_j + (I)blockDim.x - 1 < total ? first_j + (I)blockDim.x - 1 : total - 1);
    const I b0 = first_j / n_points, b1 = last_j / n_points;
    const int64_t per_map = shared_bytes_of_map<T>(s.nc);
    T *slope[2], *Q[2], *W[2];
    int32_t *stop_left[2], *stop_right[2];
    // the first map's serial pass by thread 0, the second's by the first thread of another warp
    shared_tables(s, (int64_t)b0, shared, threadIdx.x == 0, slope[0], Q[0], W[0], stop_left[0], stop_right[0]);
    if (b1 != b0) shared_tables(s, (int64_t)b1, shared + per_map, threadIdx.x == 32, slope[1], Q[1], W[1], stop_left[1], stop_right[1]);
    __syncthreads();
    const I j = first_j + (I)threadIdx.x;
    if (j >= total) return;
    const I b = j / n_points, i = j - b * n_points;
    const int which = b == b0 ? 0 : 1;
    diffwarp::Field<T> f = diffwarp::field_of(s, (int64_t)b);  // V, verts, t and the options
    f.slope = slope[which];
    f.Q = Q[which];
    f.W = W[which];
    f.stop_left = stop_left[which];
    f.stop_right = stop_right[which];
    y[j] = diffwarp::flow(x[(x_rows == 1 ? 0 : (int64_t)b * n_points) + i], f, log_d == nullptr ? (T*)nullptr : log_d + j);
}

// sums: [n_batch, lanes, 2 (nc + 1) + 1], for every map and lane what the points add to the
// vertices, then to the ends of the cells that they cross whole, then to the time
template <typename T, typename I>
__global__ void gradients_kernel(
    const diffwarp::Tables<T> s, const T* __restrict__ x, const int64_t x_rows, const I n_points, const I total,
    const T* __restrict__ gy, const T* __restrict__ gl, const int lanes, T* __restrict__ sums, T* __restrict__ dx) {
    const I j = (I)blockIdx.x * (I)blockDim.x + (I)threadIdx.x;
    if (j >= total) return;
    const I b = j / n_points, i = j - b * n_points;
    const diffwarp::Field<T> f = diffwarp::field_of(s, (int64_t)b);
    const diffwarp::Shares<T> sh = diffwarp::shares(
        x[(x_rows == 1 ? 0 : (int64_t)b * n_points) + i], f, gy == nullptr ? T(0) : gy[j], gl != nullptr, gl == nullptr ? T(0) : gl[j]);
    const int64_t n1 = s.nc + 1;
    T* dV = sums + ((int64_t)b * lanes + (int64_t)(j & (I)(lanes - 1))) * (2 * n1 + 1);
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
            built.stop_left.data_ptr<int32_t>(), built.stop_right.data_ptr<int32_t>());
        check_launch("the kernel of the cells");
    }
    return built;
}

template <typename T, typename I>
void launch_flow(const diffwarp::Inputs& in, const int64_t n_points, const int64_t total, at::Tensor& y, at::Tensor& log_d, const bool log_derivative) {
    const int nc = (int)in.V.size(1) - 1;
    const auto stream = at::cuda::getCurrentCUDAStream();
    T* log_ptr = log_derivative ? log_d.data_ptr<T>() : nullptr;
    if (nc <= FUSED_CELLS && n_points >= diffwarp::THREADS) {
        const diffwarp::Built none;  // the tables live in shared memory
        fused_flow_kernel<T, I><<<blocks_for(total), THREADS, 2 * shared_bytes_of_map<T>(nc), stream>>>(
            diffwarp::tables_of<T>(in, none), in.x.data_ptr<T>(), in.x.size(0), (I)n_points, (I)total, y.data_ptr<T>(), log_ptr);
        check_launch("the forward kernel");
        return;
    }
    const diffwarp::Built built = tables_of_maps<T>(in);
    flow_kernel<T, I><<<blocks_for(total), THREADS, 0, stream>>>(
        diffwarp::tables_of<T>(in, built), in.x.data_ptr<T>(), in.x.size(0), (I)n_points, (I)total, y.data_ptr<T>(), log_ptr);
    check_launch("the forward kernel");
}

template <typename T>
std::vector<at::Tensor> flow_of(const diffwarp::Inputs& in, const bool log_derivative) {
    const int64_t n_batch = in.V.size(0), n_points = in.x.size(1), total = n_batch * n_points;
    at::Tensor y = at::empty({n_batch, n_points}, in.V.options());
    at::Tensor log_d = log_derivative ? at::empty({n_batch, n_points}, in.V.options()) : at::Tensor();
    if (total > 0) {
        if (total <= INT32_POINTS - THREADS) launch_flow<T, int32_t>(in, n_points, total, y, log_d, log_derivative);
        else launch_flow<T, int64_t>(in, n_points, total, y, log_d, log_derivative);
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
            const T* gy_ptr = has_gy ? gy.data_ptr<T>() : nullptr;
            const T* gl_ptr = has_gl ? gl.data_ptr<T>() : nullptr;
            T* dx_ptr = need_x ? dx.data_ptr<T>() : nullptr;
            if (total <= INT32_POINTS - THREADS)
                gradients_kernel<T, int32_t><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
                    s, in.x.data_ptr<T>(), in.x.size(0), (int32_t)n_points, (int32_t)total, gy_ptr, gl_ptr, lanes, sums.data_ptr<T>(), dx_ptr);
            else
                gradients_kernel<T, int64_t><<<blocks_for(total), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
                    s, in.x.data_ptr<T>(), in.x.size(0), n_points, total, gy_ptr, gl_ptr, lanes, sums.data_ptr<T>(), dx_ptr);
            check_launch("the backward kernel");
        }
        sums = sums.sum(1);
        whole_cells_kernel<T><<<blocks_for(n_batch), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            s, n_batch, sums.data_ptr<T>(), dV.data_ptr<T>(), dt.data_ptr<T>());
        check_launch("the kernel of the cells that are crossed whole");
    }
    return {dV, dt, dx};
}

// bad[0] |= 1 if some entry of a or b is not finite
template <typename T>
__global__ void finite_kernel(const T* __restrict__ a, const int64_t na, const T* __restrict__ b, const int64_t nb, int* __restrict__ bad) {
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    bool ok = true;
    for (int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; k < na + nb; k += stride) {
        const T v = k < na ? a[k] : b[k - na];
        ok = ok && isfinite(v);
    }
    if (__syncthreads_or(!ok) && threadIdx.x == 0) atomicOr(bad, 1);
}

}  // namespace

namespace diffwarp {

bool all_finite_cuda(const at::Tensor& a, const at::Tensor& b) {
    const at::cuda::CUDAGuard guard(a.device());
    const int64_t n = a.numel() + b.numel();
    if (n == 0) return true;
    const auto stream = at::cuda::getCurrentCUDAStream();
    at::Tensor bad = at::empty({1}, a.options().dtype(at::kInt));
    C10_CUDA_CHECK(cudaMemsetAsync(bad.data_ptr<int>(), 0, sizeof(int), stream));
    const int64_t blocks = std::min<int64_t>((n + THREADS - 1) / THREADS, 1024);
    if (a.scalar_type() == at::kFloat)
        finite_kernel<float><<<(unsigned)blocks, THREADS, 0, stream>>>(a.data_ptr<float>(), a.numel(), b.data_ptr<float>(), b.numel(), bad.data_ptr<int>());
    else
        finite_kernel<double><<<(unsigned)blocks, THREADS, 0, stream>>>(a.data_ptr<double>(), a.numel(), b.data_ptr<double>(), b.numel(), bad.data_ptr<int>());
    check_launch("the finiteness check");
    return bad.item<int>() == 0;
}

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
