// The kernels of `triangle_flow(gradient="kernel")` on the CPU, and what Python calls on any
// device.
//
//   triangle_flow(...)  where the exact flow takes every point, and its log-determinant
//   triangle_back(...)  the gradients in the affine table, in the time, and in the points:
//                       [d_table, d_t, dx]
//
// The arithmetic of one point is in triangle.h. Here the points, one map after another, are
// shared in consecutive stretches among as many threads as PyTorch uses for its own operations.
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

#include "bindings.h"
#include "threads.h"
#include "triangle.h"

namespace {

using diffwarp::in_threads;
using diffwarp::TriangleInputs;
using diffwarp::TriMesh;

int64_t fewest_tri_points() { return std::max<int64_t>(1, diffwarp::FEWEST / 8); }

template <typename T>
TriMesh<T> mesh_for(const TriangleInputs& in, const int64_t b, const int64_t n_tri) {
    TriMesh<T> m;
    m.table = in.table.data_ptr<T>() + b * n_tri * 6;
    m.lam_star = in.lam_star.data_ptr<T>() + b * n_tri * 3;
    m.x_star = in.x_star.data_ptr<T>() + b * n_tri * 2;
    m.fp_valid = in.fp_valid.data_ptr<uint8_t>() + b * n_tri;
    m.geometry = in.geometry.data_ptr<T>();
    m.nbrs = in.neighbours.data_ptr<int64_t>();
    m.n0 = in.n0;
    m.n1 = in.n1;
    return m;
}

template <typename T>
std::vector<at::Tensor> triangle_flow_cpu(const TriangleInputs& in) {
    const int64_t n_batch = in.table.size(0), n_tri = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    const int64_t t_rows = in.t_abs.size(0);
    at::Tensor y = at::empty({n_batch, n_points, 2}, in.table.options());
    at::Tensor log_det = at::empty({n_batch, n_points}, in.table.options());
    const T* x = in.x.data_ptr<T>();
    const T* t_ptr = in.t_abs.data_ptr<T>();
    T* out_y = y.data_ptr<T>();
    T* out_ld = log_det.data_ptr<T>();
    std::atomic<int64_t> unfinished(0);

    in_threads(n_batch * n_points, fewest_tri_points(), [&](const int64_t begin, const int64_t end) {
        int64_t local_unfinished = 0;
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const TriMesh<T> mesh = mesh_for<T>(in, b, n_tri);
            const T t_abs = t_ptr[t_rows == 1 ? 0 : b];
            const T* x_row = x + (x_rows == 1 ? 0 : first) * 2;
            for (; j < row_end; ++j) {
                const int64_t i = j - first;
                T y0, y1, ld;
                if (!diffwarp::tri_flow_point(mesh, x_row[2 * i], x_row[2 * i + 1], t_abs, in.max_crossings, &y0, &y1, &ld)) {
                    ++local_unfinished;
                }
                out_y[2 * j] = y0;
                out_y[2 * j + 1] = y1;
                out_ld[j] = ld;
            }
        }
        if (local_unfinished > 0) unfinished.fetch_add(local_unfinished, std::memory_order_relaxed);
    });

    const int64_t bad = unfinished.load(std::memory_order_relaxed);
    TORCH_CHECK(
        bad == 0, bad, " points have not finished after ", in.max_crossings,
        " pieces of trajectory; pass a larger max_crossings");
    return {y, log_det};
}

template <typename T>
std::vector<at::Tensor> triangle_back_cpu(
    const TriangleInputs& in, const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_t) {
    const int64_t n_batch = in.table.size(0), n_tri = in.table.size(1), n_points = in.x.size(1), x_rows = in.x.size(0);
    const int64_t t_rows = in.t_abs.size(0);
    at::Tensor d_table = need_table ? at::zeros({n_batch, n_tri, 6}, in.table.options()) : at::Tensor();
    at::Tensor d_t = need_t ? at::zeros({n_batch}, in.table.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points, 2}, in.table.options()) : at::Tensor();

    const T* x = in.x.data_ptr<T>();
    const T* t_ptr = in.t_abs.data_ptr<T>();
    const T* p_gy = has_gy ? gy.data_ptr<T>() : nullptr;
    const T* p_gl = has_gl ? gl.data_ptr<T>() : nullptr;
    T* p_table = need_table ? d_table.data_ptr<T>() : nullptr;
    T* p_dt = need_t ? d_t.data_ptr<T>() : nullptr;
    T* p_dx = need_x ? dx.data_ptr<T>() : nullptr;
    std::vector<double> time_sums(n_batch, 0.0);
    std::mutex guard;

    in_threads(n_batch * n_points, fewest_tri_points(), [&](const int64_t begin, const int64_t end) {
        std::vector<T> part;
        int64_t j = begin;
        while (j < end) {
            const int64_t b = j / n_points, first = b * n_points, row_end = std::min(end, first + n_points);
            const bool whole = j == first && row_end == first + n_points;
            T* sums = nullptr;
            if (need_table) {
                if (whole) {
                    sums = p_table + b * n_tri * 6;
                } else {
                    part.assign(n_tri * 6, T(0));
                    sums = part.data();
                }
            }
            const auto add = [sums](const int64_t tri, const T* d_row) {
                for (int m = 0; m < 6; ++m) sums[tri * 6 + m] += d_row[m];
            };
            const TriMesh<T> mesh = mesh_for<T>(in, b, n_tri);
            const T t_abs = t_ptr[t_rows == 1 ? 0 : b];
            const T* x_row = x + (x_rows == 1 ? 0 : first) * 2;
            double dt_acc = 0.0;
            for (; j < row_end; ++j) {
                const int64_t i = j - first;
                const T gy0 = has_gy ? p_gy[2 * j] : T(0);
                const T gy1 = has_gy ? p_gy[2 * j + 1] : T(0);
                const T glv = has_gl ? p_gl[j] : T(0);
                T point_dx[2];
                T point_dt = T(0);
                diffwarp::tri_back_point(
                    mesh, x_row[2 * i], x_row[2 * i + 1], t_abs, in.max_crossings,
                    gy0, gy1, glv, need_x ? point_dx : (T*)nullptr, &point_dt, need_table, add);
                if (need_x) {
                    p_dx[2 * j] = point_dx[0];
                    p_dx[2 * j + 1] = point_dx[1];
                }
                dt_acc += (double)point_dt;
            }
            if (whole) {
                if (need_t) time_sums[b] = dt_acc;
            } else {
                const std::lock_guard<std::mutex> lock(guard);
                if (need_table) {
                    T* all = p_table + b * n_tri * 6;
                    for (int64_t m = 0; m < n_tri * 6; ++m) all[m] += part[m];
                }
                if (need_t) time_sums[b] += dt_acc;
            }
        }
    });

    if (need_t) {
        for (int64_t b = 0; b < n_batch; ++b) p_dt[b] = (T)time_sums[b];
    }
    return {d_table, d_t, dx};
}

TriangleInputs triangle_inputs(
    at::Tensor x, at::Tensor table, at::Tensor lam_star, at::Tensor x_star, at::Tensor fp_valid,
    at::Tensor geometry, at::Tensor neighbours, at::Tensor t_abs,
    const int64_t n0, const int64_t n1, const int64_t max_crossings) {
    const auto dtype = table.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, "diffwarp kernels: float32 or float64, got ", dtype);
    for (const at::Tensor* a : {&x, &table, &lam_star, &x_star, &geometry, &t_abs}) {
        TORCH_CHECK(
            a->scalar_type() == dtype && a->device() == table.device() && a->is_contiguous(),
            "diffwarp kernels: triangle inputs must be of one precision, on one device, contiguous");
    }
    TORCH_CHECK(
        fp_valid.scalar_type() == at::kByte && fp_valid.device() == table.device() && fp_valid.is_contiguous(),
        "diffwarp kernels: fp_valid must be contiguous uint8 on the same device");
    TORCH_CHECK(
        neighbours.scalar_type() == at::kLong && neighbours.device() == table.device() && neighbours.is_contiguous(),
        "diffwarp kernels: neighbours must be contiguous int64 on the same device");
    TORCH_CHECK(n0 >= 1 && n1 >= 1 && n0 < (1 << 20) && n1 < (1 << 20), "diffwarp kernels: n_cells must be at least 1");
    const int64_t n_tri = 4 * n0 * n1;
    TORCH_CHECK(table.dim() == 3 && table.size(1) == n_tri && table.size(2) == 6, "diffwarp kernels: table must be [n_batch, n_tri, 6]");
    const int64_t n_batch = table.size(0);
    TORCH_CHECK(x.dim() == 3 && (x.size(0) == 1 || x.size(0) == n_batch) && x.size(2) == 2, "diffwarp kernels: x must be [1 or n_batch, n_points, 2]");
    TORCH_CHECK(lam_star.dim() == 3 && lam_star.size(0) == n_batch && lam_star.size(1) == n_tri && lam_star.size(2) == 3, "diffwarp kernels: lam_star shape");
    TORCH_CHECK(x_star.dim() == 3 && x_star.size(0) == n_batch && x_star.size(1) == n_tri && x_star.size(2) == 2, "diffwarp kernels: x_star shape");
    TORCH_CHECK(fp_valid.dim() == 2 && fp_valid.size(0) == n_batch && fp_valid.size(1) == n_tri, "diffwarp kernels: fp_valid shape");
    TORCH_CHECK(geometry.dim() == 2 && geometry.size(0) == n_tri && geometry.size(1) == 8, "diffwarp kernels: geometry shape");
    TORCH_CHECK(neighbours.dim() == 2 && neighbours.size(0) == n_tri && neighbours.size(1) == 3, "diffwarp kernels: neighbours shape");
    TORCH_CHECK(t_abs.dim() == 1 && (t_abs.size(0) == 1 || t_abs.size(0) == n_batch), "diffwarp kernels: t_abs must be [1 or n_batch]");
    TORCH_CHECK(max_crossings >= 1, "diffwarp kernels: max_crossings must be at least 1");
    return TriangleInputs{x, table, lam_star, x_star, fp_valid, geometry, neighbours, t_abs, (int)n0, (int)n1, (int)max_crossings};
}

std::vector<at::Tensor> triangle_flow_fn(
    at::Tensor x, at::Tensor table, at::Tensor lam_star, at::Tensor x_star, at::Tensor fp_valid,
    at::Tensor geometry, at::Tensor neighbours, at::Tensor t_abs,
    const int64_t n0, const int64_t n1, const int64_t max_crossings) {
    const TriangleInputs in = triangle_inputs(x, table, lam_star, x_star, fp_valid, geometry, neighbours, t_abs, n0, n1, max_crossings);
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::triangle_flow_cuda(in);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    return table.scalar_type() == at::kFloat ? triangle_flow_cpu<float>(in) : triangle_flow_cpu<double>(in);
}

std::vector<at::Tensor> triangle_back_fn(
    at::Tensor x, at::Tensor table, at::Tensor lam_star, at::Tensor x_star, at::Tensor fp_valid,
    at::Tensor geometry, at::Tensor neighbours, at::Tensor t_abs,
    const int64_t n0, const int64_t n1, const int64_t max_crossings,
    at::Tensor gy, const bool has_gy, at::Tensor gl, const bool has_gl,
    const bool need_x, const bool need_table, const bool need_t) {
    const TriangleInputs in = triangle_inputs(x, table, lam_star, x_star, fp_valid, geometry, neighbours, t_abs, n0, n1, max_crossings);
    const int64_t n_batch = table.size(0), n_points = x.size(1);
    if (has_gy) {
        TORCH_CHECK(
            gy.scalar_type() == table.scalar_type() && gy.device() == table.device() && gy.is_contiguous() &&
                gy.dim() == 3 && gy.size(0) == n_batch && gy.size(1) == n_points && gy.size(2) == 2,
            "diffwarp kernels: gy must be [n_batch, n_points, 2], contiguous");
    }
    if (has_gl) {
        TORCH_CHECK(
            gl.scalar_type() == table.scalar_type() && gl.device() == table.device() && gl.is_contiguous() &&
                gl.dim() == 2 && gl.size(0) == n_batch && gl.size(1) == n_points,
            "diffwarp kernels: gl must be [n_batch, n_points], contiguous");
    }
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (table.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::triangle_back_cuda(in, gy, has_gy, gl, has_gl, need_x, need_table, need_t);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    if (table.scalar_type() == at::kFloat) {
        return triangle_back_cpu<float>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_t);
    }
    return triangle_back_cpu<double>(in, gy, has_gy, gl, has_gl, need_x, need_table, need_t);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("triangle_flow", &triangle_flow_fn, "The exact flow on triangles: y, log_det");
    m.def("triangle_back", &triangle_back_fn, "The exact adjoint of the flow on triangles: d_table, d_t, dx");
#ifdef DIFFWARP_WITH_CUDA
    m.attr("with_cuda") = true;
#else
    m.attr("with_cuda") = false;
#endif
}
