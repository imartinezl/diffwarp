// The kernels of `cpa_flow(gradient="kernel")` on the CPU, and what Python calls on any device.
//
//   flow(...)       the end of every trajectory and, if asked, the log-derivative
//   gradients(...)  the gradients in the velocities, in the time and in the points: [dV, dt, dx]
//
// The module also has the kernels of `simplex_flow(gradient="kernel")`, which are in steps.cpp.
//
// The arithmetic is in point.h: that of the cells of a map, done once, and that of one point.
// Here the points, one map after another, are shared in consecutive stretches among as many
// threads as PyTorch uses for its own operations.
#include <torch/extension.h>

#include <algorithm>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "bindings.h"
#include "threads.h"

namespace diffwarp {
void bind_steps(pybind11::module& m);     // steps.cpp
void bind_triangle(pybind11::module& m);  // triangle.cpp
}

namespace {

using diffwarp::Built;
using diffwarp::FEWEST;
using diffwarp::in_threads;
using diffwarp::Inputs;

// The tables of every map
template <typename T>
Built tables_cpu(const Inputs& in) {
    const Built built = diffwarp::empty_tables(in);
    const auto s = diffwarp::tables_of<T>(in, built);
    const int64_t n_batch = in.V.size(0), n1 = in.V.size(1);
    T* slope = built.slope.data_ptr<T>();
    T* Q = built.Q.data_ptr<T>();
    T* W = built.W.data_ptr<T>();
    int64_t* stop_left = built.stop_left.data_ptr<int64_t>();
    int64_t* stop_right = built.stop_right.data_ptr<int64_t>();
    in_threads(n_batch, std::max<int64_t>(1, FEWEST / n1), [&](const int64_t begin, const int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            diffwarp::fill_tables(
                s.V + b * n1, diffwarp::verts_of(s, b), s.uniform, s.width, diffwarp::time_of(s, b), s.nc,
                slope + b * s.nc, Q + b * n1, W + b * n1, stop_left + b * n1, stop_right + b * n1);
        }
    });
    return built;
}

template <typename T>
std::vector<at::Tensor> flow_cpu(const Inputs& in, const bool log_derivative) {
    const int64_t n_batch = in.V.size(0), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor y = at::empty({n_batch, n_points}, in.V.options());
    at::Tensor log_d = log_derivative ? at::empty({n_batch, n_points}, in.V.options()) : at::Tensor();
    const Built built = tables_cpu<T>(in);
    const auto s = diffwarp::tables_of<T>(in, built);
    const T* x = in.x.data_ptr<T>();
    T* out = y.data_ptr<T>();
    T* out_log = log_derivative ? log_d.data_ptr<T>() : nullptr;
    in_threads(n_batch * n_points, FEWEST, [&](const int64_t begin, const int64_t end) {
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const auto f = diffwarp::field_of(s, b);
            const T* x_row = x + (x_rows == 1 ? 0 : first);
            for (; j < row_end; ++j) out[j] = diffwarp::flow(x_row[j - first], f, out_log == nullptr ? nullptr : out_log + j);
        }
    });
    if (log_derivative) return {y, log_d};
    return {y};
}

template <typename T>
std::vector<at::Tensor> gradients_cpu(
    const Inputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl, const bool need_x) {
    const int64_t n_batch = in.V.size(0), n_points = in.x.size(1), x_rows = in.x.size(0), n1 = in.V.size(1);
    at::Tensor dV = at::zeros({n_batch, n1}, in.V.options());
    at::Tensor dt = at::empty({n_batch}, in.V.options());
    at::Tensor dx = need_x ? at::empty({n_batch, n_points}, in.V.options()) : at::Tensor();
    const Built built = tables_cpu<T>(in);
    const auto s = diffwarp::tables_of<T>(in, built);
    const T* x = in.x.data_ptr<T>();
    const T* p_gy = has_gy ? gy.data_ptr<T>() : nullptr;
    const T* p_gl = has_gl ? gl.data_ptr<T>() : nullptr;
    T* p_dV = dV.data_ptr<T>();
    T* p_dt = dt.data_ptr<T>();
    T* p_dx = need_x ? dx.data_ptr<T>() : nullptr;
    // Of every point, its weight at the first cell that it crosses whole and minus its weight
    // after the last one: the running sum is the weight of the points that cross each cell
    std::vector<T> ends(n_batch * n1, T(0));
    std::vector<double> time(n_batch, 0.0);  // one number for all the points of a map: summed in double
    std::mutex guard;
    in_threads(n_batch * n_points, FEWEST, [&](const int64_t begin, const int64_t end) {
        // A thread adds straight to the sums of the maps that are all its own. Of a map that
        // it shares with another thread it keeps its part here, and adds it when it is done.
        std::vector<T> part(2 * n1);
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const bool whole = j == first && row_end == first + n_points;
            if (!whole) std::fill(part.begin(), part.end(), T(0));
            T* dV_b = whole ? p_dV + b * n1 : part.data();
            T* ends_b = whole ? ends.data() + b * n1 : part.data() + n1;
            const auto f = diffwarp::field_of(s, b);
            const T* x_row = x + (x_rows == 1 ? 0 : first);
            double weight = 0.0;
            for (; j < row_end; ++j) {
                const auto sh = diffwarp::shares(x_row[j - first], f, has_gy ? p_gy[j] : T(0), has_gl, has_gl ? p_gl[j] : T(0));
                dV_b[sh.c] += sh.own_left;
                dV_b[sh.c + 1] += sh.own_right;
                if (sh.leaves) {
                    dV_b[sh.m] += sh.last_left;
                    dV_b[sh.m + 1] += sh.last_right;
                    ends_b[sh.right ? sh.c + 1 : sh.m + 1] += sh.through;
                    ends_b[sh.right ? sh.m : sh.c] -= sh.through;
                }
                weight += (double)sh.weight;
                if (need_x) p_dx[j] = sh.dx;
            }
            if (whole) {
                time[b] = weight;
            } else {
                const std::lock_guard<std::mutex> lock(guard);
                for (int64_t k = 0; k < n1; ++k) {
                    p_dV[b * n1 + k] += part[k];
                    ends[b * n1 + k] += part[n1 + k];
                }
                time[b] += weight;
            }
        }
    });
    // The cells that are crossed whole
    in_threads(n_batch, std::max<int64_t>(1, FEWEST / n1), [&](const int64_t begin, const int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            const T* V = s.V + b * n1;
            const T* verts = diffwarp::verts_of(s, b);
            const T t = diffwarp::time_of(s, b);
            T through = T(0);
            for (int c = 0; c < s.nc; ++c) {
                through += ends[b * n1 + c];
                T to_left, to_right;
                diffwarp::whole_cell(V, s.uniform ? s.width : verts[c + 1] - verts[c], t, c, s.nc, through, &to_left, &to_right);
                p_dV[b * n1 + c] += to_left;
                p_dV[b * n1 + c + 1] += to_right;
            }
            p_dt[b] = (T)time[b];
        }
    });
    return {dV, dt, dx};
}

Inputs inputs(at::Tensor x, at::Tensor V, at::Tensor verts, at::Tensor t, const bool uniform, const double xmin, const double width, const bool contained) {
    const auto dtype = V.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, "diffwarp kernels: float32 or float64, got ", dtype);
    TORCH_CHECK(V.dim() == 2 && V.size(1) >= 2, "diffwarp kernels: V must be [n_batch, nc + 1]");
    const int64_t n_batch = V.size(0), n1 = V.size(1);
    for (const at::Tensor* a : {&x, &V, &verts, &t}) {
        TORCH_CHECK(
            a->scalar_type() == dtype && a->device() == V.device() && a->is_contiguous(),
            "diffwarp kernels: the points, the velocities, the vertices and the time must be of one precision, on one device, contiguous");
    }
    TORCH_CHECK(x.dim() == 2 && (x.size(0) == 1 || x.size(0) == n_batch), "diffwarp kernels: x must be [1 or n_batch, n_points]");
    TORCH_CHECK(verts.dim() == 2 && (verts.size(0) == 1 || verts.size(0) == n_batch) && verts.size(1) == n1, "diffwarp kernels: verts must be [1 or n_batch, nc + 1]");
    TORCH_CHECK(t.dim() == 1 && (t.size(0) == 1 || t.size(0) == n_batch), "diffwarp kernels: t must be [1 or n_batch]");
    return Inputs{x, V, verts, t, uniform, xmin, width, contained};
}

std::vector<at::Tensor> flow(
    at::Tensor x, at::Tensor V, at::Tensor verts, at::Tensor t, const bool uniform, const double xmin, const double width, const bool contained,
    const bool log_derivative) {
    const Inputs in = inputs(x, V, verts, t, uniform, xmin, width, contained);
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (V.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::flow_cuda(in, log_derivative);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    return V.scalar_type() == at::kFloat ? flow_cpu<float>(in, log_derivative) : flow_cpu<double>(in, log_derivative);
}

std::vector<at::Tensor> gradients(
    at::Tensor x, at::Tensor V, at::Tensor verts, at::Tensor t, const bool uniform, const double xmin, const double width, const bool contained,
    at::Tensor gy, const bool has_gy, at::Tensor gl, const bool has_gl, const bool need_x) {
    const Inputs in = inputs(x, V, verts, t, uniform, xmin, width, contained);
    const int64_t n_batch = V.size(0), n_points = x.size(1);
    for (const auto& g : {std::make_pair(&gy, has_gy), std::make_pair(&gl, has_gl)}) {
        if (!g.second) continue;
        TORCH_CHECK(
            g.first->scalar_type() == V.scalar_type() && g.first->device() == V.device() && g.first->is_contiguous() && g.first->dim() == 2 &&
                g.first->size(0) == n_batch && g.first->size(1) == n_points,
            "diffwarp kernels: the gradients of the outputs must be [n_batch, n_points], contiguous");
    }
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (V.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::gradients_cuda(in, gy, has_gy, gl, has_gl, need_x);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    if (V.scalar_type() == at::kFloat) return gradients_cpu<float>(in, gy, has_gy, gl, has_gl, need_x);
    return gradients_cpu<double>(in, gy, has_gy, gl, has_gl, need_x);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flow", &flow, "The flow of every point: y, and the log-derivative if asked");
    m.def("gradients", &gradients, "The gradients of the flow: dV, dt, dx");
    diffwarp::bind_steps(m);
    diffwarp::bind_triangle(m);
#ifdef DIFFWARP_WITH_CUDA
    m.attr("with_cuda") = true;
#else
    m.attr("with_cuda") = false;
#endif
}
