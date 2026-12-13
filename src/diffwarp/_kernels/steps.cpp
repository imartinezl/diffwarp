// The kernels of `simplex_flow(gradient="kernel")` on the CPU, and what Python calls on any
// device.
//
//   steps(...)       where the fixed steps take every point
//   steps_back(...)  the gradients in the table of the steps and in the points: [d_table, dx]
//
// The arithmetic of one point is in steps.h. Here the points, one map after another, are
// shared in consecutive stretches among as many threads as PyTorch uses for its own
// operations.
#include <torch/extension.h>

#include <algorithm>
#include <mutex>
#include <vector>

#include "bindings.h"
#include "steps.h"
#include "threads.h"

namespace {

using diffwarp::in_threads;
using diffwarp::StepInputs;

// Points that are worth a thread
int64_t fewest_points(const StepInputs& in) { return std::max<int64_t>(1, diffwarp::FEWEST / in.steps); }

template <typename T, int D>
at::Tensor steps_cpu(const StepInputs& in) {
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor y = at::empty({n_batch, n_points, D}, in.table.options());
    const T* x = in.x.data_ptr<T>();
    const T* table = in.table.data_ptr<T>();
    T* out = y.data_ptr<T>();
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        for (int64_t j = begin; j < end; ++j) {
            const int64_t b = j / n_points, i = j - b * n_points;
            const T* from = x + ((x_rows == 1 ? 0 : b * n_points) + i) * D;
            T p[3] = {T(0), T(0), T(0)};
            for (int k = 0; k < D; ++k) p[k] = from[k];
            const T* mine = table + b * pieces * (D * (D + 1));
            for (int s = 0; s < in.steps; ++s) diffwarp::step<T, D>(mine, in.n, p);
            for (int k = 0; k < D; ++k) out[j * D + k] = p[k];
        }
    });
    return y;
}

template <typename T, int D>
std::vector<at::Tensor> steps_back_cpu(const StepInputs& in, const at::Tensor& gy, const bool need_x, const bool need_table) {
    const int numbers = D * (D + 1);
    const int64_t n_batch = in.table.size(0), pieces = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor d_table = need_table ? at::zeros({n_batch, pieces, D, D + 1}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, D}, in.table.options()) : at::Tensor();
    const T* x = in.x.data_ptr<T>();
    const T* table = in.table.data_ptr<T>();
    const T* g = gy.data_ptr<T>();
    T* p_table = need_table ? d_table.data_ptr<T>() : nullptr;
    T* p_dx = need_x ? dx.data_ptr<T>() : nullptr;
    std::mutex guard;
    in_threads(n_batch * n_points, fewest_points(in), [&](const int64_t begin, const int64_t end) {
        // A thread adds straight to the sums of the maps that are all its own. Of a map that
        // it shares with another thread it keeps its part here, and adds it when it is done.
        std::vector<T> part;
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const bool whole = j == first && row_end == first + n_points;
            T* sums = nullptr;
            if (need_table) {
                if (whole) {
                    sums = p_table + b * pieces * numbers;
                } else {
                    part.assign(pieces * numbers, T(0));
                    sums = part.data();
                }
            }
            const auto add = [sums, numbers](const int64_t piece, const T* sum) {
                for (int m = 0; m < numbers; ++m) sums[piece * numbers + m] += sum[m];
            };
            const T* mine = table + b * pieces * numbers;
            for (; j < row_end; ++j) {
                const T* from = x + ((x_rows == 1 ? 0 : first) + (j - first)) * D;
                T start[3] = {T(0), T(0), T(0)}, lam[3] = {T(0), T(0), T(0)};
                for (int k = 0; k < D; ++k) {
                    start[k] = from[k];
                    lam[k] = g[j * D + k];
                }
                diffwarp::back<T, D>(mine, in.n, in.steps, start, lam, need_table, add);
                if (need_x) {
                    for (int k = 0; k < D; ++k) p_dx[j * D + k] = lam[k];
                }
            }
            if (need_table && !whole) {
                const std::lock_guard<std::mutex> lock(guard);
                T* all = p_table + b * pieces * numbers;
                for (int64_t m = 0; m < pieces * numbers; ++m) all[m] += part[m];
            }
        }
    });
    return {d_table, dx};
}

StepInputs step_inputs(at::Tensor x, at::Tensor table, const int64_t n0, const int64_t n1, const int64_t n2, const int64_t n_steps) {
    const auto dtype = table.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, "diffwarp kernels: float32 or float64, got ", dtype);
    TORCH_CHECK(
        x.scalar_type() == dtype && x.device() == table.device() && x.is_contiguous() && table.is_contiguous(),
        "diffwarp kernels: the points and the table of the steps must be of one precision, on one device, contiguous");
    TORCH_CHECK(table.dim() == 4 && (table.size(2) == 2 || table.size(2) == 3) && table.size(3) == table.size(2) + 1, "diffwarp kernels: the table must be [n_batch, pieces, D, D + 1], D = 2 or 3");
    const int64_t D = table.size(2);
    TORCH_CHECK(x.dim() == 3 && (x.size(0) == 1 || x.size(0) == table.size(0)) && x.size(2) == D, "diffwarp kernels: the points must be [1 or n_batch, n_points, D]");
    TORCH_CHECK(n0 >= 1 && n1 >= 1 && (D == 2 || n2 >= 1) && n0 < (1 << 20) && n1 < (1 << 20) && n2 < (1 << 20), "diffwarp kernels: the boxes along each axis must be at least 1");
    TORCH_CHECK(table.size(1) == (D == 2 ? 4 * n0 * n1 : 5 * n0 * n1 * n2), "diffwarp kernels: the table does not have the pieces of the mesh");
    TORCH_CHECK(n_steps >= 1 && n_steps <= diffwarp::STEP_LIMIT, "diffwarp kernels: from 1 to ", diffwarp::STEP_LIMIT, " steps, got ", n_steps);
    return StepInputs{x, table, {(int)n0, (int)n1, (int)(D == 2 ? 1 : n2)}, (int)n_steps};
}

at::Tensor steps(at::Tensor x, at::Tensor table, const int64_t n0, const int64_t n1, const int64_t n2, const int64_t n_steps) {
    const StepInputs in = step_inputs(x, table, n0, n1, n2, n_steps);
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::steps_cuda(in);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = table.size(2) == 2;
    if (table.scalar_type() == at::kFloat) return flat ? steps_cpu<float, 2>(in) : steps_cpu<float, 3>(in);
    return flat ? steps_cpu<double, 2>(in) : steps_cpu<double, 3>(in);
}

std::vector<at::Tensor> steps_back(
    at::Tensor x, at::Tensor table, const int64_t n0, const int64_t n1, const int64_t n2, const int64_t n_steps, at::Tensor gy, const bool need_x,
    const bool need_table) {
    const StepInputs in = step_inputs(x, table, n0, n1, n2, n_steps);
    TORCH_CHECK(
        gy.scalar_type() == table.scalar_type() && gy.device() == table.device() && gy.is_contiguous() && gy.dim() == 3 &&
            gy.size(0) == table.size(0) && gy.size(1) == x.size(1) && gy.size(2) == table.size(2),
        "diffwarp kernels: the gradient of the output must be [n_batch, n_points, D], contiguous");
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::steps_back_cuda(in, gy, need_x, need_table);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    const bool flat = table.size(2) == 2;
    if (table.scalar_type() == at::kFloat) return flat ? steps_back_cpu<float, 2>(in, gy, need_x, need_table) : steps_back_cpu<float, 3>(in, gy, need_x, need_table);
    return flat ? steps_back_cpu<double, 2>(in, gy, need_x, need_table) : steps_back_cpu<double, 3>(in, gy, need_x, need_table);
}

}  // namespace

namespace diffwarp {

void bind_steps(pybind11::module& m) {
    m.def("steps", &steps, "Where the fixed steps take every point");
    m.def("steps_back", &steps_back, "The gradients of the fixed steps: d_table, dx");
}

}  // namespace diffwarp
