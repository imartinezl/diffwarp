// The kernels of `cpa_flow(gradient="kernel")` on the CPU, and what Python calls on any device.
//
//   flow(...)       the end of every trajectory and, if asked, the log-derivative
//   gradients(...)  the gradients in the velocities, in the time and in the points: [dV, dt, dx]
//   all_finite(...) zero-allocation NEON finiteness check for validate=True on CPU
//
// The module also has the kernels of `simplex_flow(gradient="kernel")`, which are in steps.cpp.
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#include "bindings.h"
#include "cpu_kernels.h"
#include "threads.h"

namespace diffwarp {
void bind_steps(pybind11::module& m);     // steps.cpp
}

namespace {

using diffwarp::AlignedScratch;
using diffwarp::CpuField;
using diffwarp::CpuTables;
using diffwarp::FEWEST;
using diffwarp::in_threads;
using diffwarp::in_threads_id;
using diffwarp::Inputs;

const int64_t CPU_FEWEST = 2048;

template <typename T>
CpuTables<T> build_tables_cpu(
    const Inputs& in, const bool t_is_scalar, const double t_scalar,
    const bool need_W, const bool for_backward) {
    const int64_t n_batch = in.V.size(0);
    const int nc = (int)in.V.size(1) - 1;
    const int64_t n1 = nc + 1;
    const bool empty_verts = in.uniform && in.verts.numel() == 0;
    const T* verts_ptr = empty_verts ? nullptr : in.verts.data_ptr<T>();
    const int64_t verts_rows = empty_verts ? 1 : in.verts.size(0);
    const T* t_ptr = t_is_scalar ? nullptr : in.t.data_ptr<T>();
    const int64_t t_rows = t_is_scalar ? 1 : in.t.size(0);

    CpuTables<T> s = diffwarp::alloc_cpu_tables<T>(
        n_batch, nc, in.V.data_ptr<T>(), verts_ptr, verts_rows,
        t_ptr, t_rows, t_is_scalar, (T)t_scalar,
        in.uniform, in.xmin, in.width, in.contained, need_W, for_backward);

    in_threads(n_batch, std::max<int64_t>(1, 128 / n1), [&](const int64_t begin, const int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            diffwarp::fill_cpu_tables_row(s, b);
        }
    });
    return s;
}

template <typename T>
std::vector<at::Tensor> flow_cpu(
    const Inputs& in, const bool t_is_scalar, const double t_scalar, const bool log_derivative) {
    const int64_t n_batch = in.V.size(0), n_points = in.x.size(1), x_rows = in.x.size(0);
    at::Tensor y = at::empty({n_batch, n_points}, in.V.options());
    at::Tensor log_d = log_derivative ? at::empty({n_batch, n_points}, in.V.options()) : at::Tensor();
    if (n_batch == 0 || n_points == 0) {
        if (log_derivative) return {y, log_d};
        return {y};
    }

    const CpuTables<T> s = build_tables_cpu<T>(in, t_is_scalar, t_scalar, log_derivative, false);
    const T* x = in.x.data_ptr<T>();
    T* out = y.data_ptr<T>();
    T* out_log = log_derivative ? log_d.data_ptr<T>() : nullptr;

#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
    bool shared_sorted = false;
    if constexpr (std::is_same<T, float>::value) {
        if (x_rows == 1) shared_sorted = diffwarp::is_nondecreasing_f32(x, n_points);
    }
#endif

    auto dispatch = [&](auto log_tag) {
        constexpr bool LOG_D = decltype(log_tag)::value;
        const int64_t total = n_batch * n_points;
        constexpr int64_t TILE = 32768;
        if (total >= 4 * TILE) {
            // Dynamic atomic tile stealing eliminates map-to-map load imbalance across threads!
            std::atomic<int64_t> cursor{0};
            in_threads(total, CPU_FEWEST, [&](const int64_t, const int64_t) {
                while (true) {
                    const int64_t begin = cursor.fetch_add(TILE, std::memory_order_relaxed);
                    if (begin >= total) break;
                    const int64_t end = std::min(total, begin + TILE);
                    int64_t j = begin;
                    while (j < end) {
                        const int64_t b = j / n_points;
                        const int64_t first = b * n_points;
                        const int64_t row_end = std::min(end, first + n_points);
                        const CpuField<T> f = s.field_of(b);
                        const T* x_row = x + (x_rows == 1 ? 0 : first);
                        T* y_row = out + first;
                        T* l_row = LOG_D ? (out_log + first) : nullptr;
#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
                        if constexpr (std::is_same<T, float>::value) {
                            diffwarp::flow_row_neon_f32<LOG_D>(x_row, j - first, row_end - first, f, y_row, l_row, shared_sorted);
                        } else {
                            diffwarp::flow_row_scalar<T, LOG_D>(x_row, j - first, row_end - first, f, y_row, l_row);
                        }
#else
                        diffwarp::flow_row_scalar<T, LOG_D>(x_row, j - first, row_end - first, f, y_row, l_row);
#endif
                        j = row_end;
                    }
                }
            });
            return;
        }
        in_threads(total, CPU_FEWEST, [&](const int64_t begin, const int64_t end) {
            int64_t j = begin;
            while (j < end) {
                const int64_t b = j / n_points;
                const int64_t first = b * n_points;
                const int64_t row_end = std::min(end, first + n_points);
                const int64_t start = j - first;
                const int64_t stop = row_end - first;
                const CpuField<T> f = s.field_of(b);
                const T* x_row = x + (x_rows == 1 ? 0 : first);
                T* y_row = out + first;
                T* l_row = LOG_D ? (out_log + first) : nullptr;
#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
                if constexpr (std::is_same<T, float>::value) {
                    diffwarp::flow_row_neon_f32<LOG_D>(x_row, start, stop, f, y_row, l_row, shared_sorted);
                } else {
                    diffwarp::flow_row_scalar<T, LOG_D>(x_row, start, stop, f, y_row, l_row);
                }
#else
                diffwarp::flow_row_scalar<T, LOG_D>(x_row, start, stop, f, y_row, l_row);
#endif
                j = row_end;
            }
        });
    };

    if (log_derivative) dispatch(std::true_type{});
    else dispatch(std::false_type{});

    if (log_derivative) return {y, log_d};
    return {y};
}

template <typename T>
std::vector<at::Tensor> gradients_cpu(
    const Inputs& in, const bool t_is_scalar, const double t_scalar,
    const at::Tensor& gy, const bool has_gy, const at::Tensor& gl, const bool has_gl,
    const bool need_x, const bool need_t) {
    const int64_t n_batch = in.V.size(0), n_points = in.x.size(1), x_rows = in.x.size(0), n1 = in.V.size(1);
    at::Tensor dV = at::zeros({n_batch, n1}, in.V.options());
    at::Tensor dt = need_t ? at::zeros({n_batch}, in.V.options()) : at::Tensor();
    at::Tensor dx = need_x ? at::empty({n_batch, n_points}, in.V.options()) : at::Tensor();
    if (n_batch == 0 || n_points == 0) {
        return {dV, dt, dx};
    }

    const CpuTables<T> s = build_tables_cpu<T>(in, t_is_scalar, t_scalar, false, true);
    const T* x = in.x.data_ptr<T>();
    const T* p_gy = has_gy ? gy.data_ptr<T>() : nullptr;
    const T* p_gl = has_gl ? gl.data_ptr<T>() : nullptr;
    T* p_dV = dV.data_ptr<T>();
    T* p_dt = need_t ? dt.data_ptr<T>() : nullptr;
    T* p_dx = need_x ? dx.data_ptr<T>() : nullptr;

    // Reusable thread_local buffers for `ends`, `time`, and lock-free per-thread partial maps
    thread_local std::vector<T> ends_buf;
    thread_local std::vector<double> time_buf;
    ends_buf.assign(size_t(n_batch * n1), T(0));
    time_buf.assign(size_t(n_batch), 0.0);

    // Each thread can split at most 2 maps (the first and last map of its contiguous stretch).
    // Store partial sums per thread without any mutex, then merge deterministically after!
    const int max_thr = std::max(1, at::get_num_threads());
    struct Partial {
        int64_t b = -1;
        double weight = 0.0;
    };
    thread_local std::vector<Partial> partials_meta;
    thread_local std::vector<T> partials_data;
    partials_meta.assign(size_t(2 * max_thr), Partial{});
    partials_data.resize(size_t(2 * max_thr) * size_t(2 * n1));
    int used_threads = 1;

    T* p_ends = ends_buf.data();
    double* p_time = time_buf.data();
    Partial* p_meta = partials_meta.data();
    T* p_pdata = partials_data.data();

#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
    bool shared_sorted = false;
    if constexpr (std::is_same<T, float>::value) {
        if (x_rows == 1) shared_sorted = diffwarp::is_nondecreasing_f32(x, n_points);
    }
#endif

    auto dispatch = [&](auto gy_tag, auto gl_tag, auto dx_tag) {
        constexpr bool HAS_GY = decltype(gy_tag)::value;
        constexpr bool HAS_GL = decltype(gl_tag)::value;
        constexpr bool NEED_X = decltype(dx_tag)::value;

        in_threads_id(n_batch * n_points, CPU_FEWEST, [&](const int tid, const int n_thr, const int64_t begin, const int64_t end) {
            if (tid == 0) used_threads = n_thr;
            int slot_used = 0;
            int64_t j = begin;
            while (j < end) {
                const int64_t b = j / n_points;
                const int64_t first = b * n_points;
                const int64_t row_end = std::min(end, first + n_points);
                const bool whole = (j == first && row_end == first + n_points);

                T* dV_b;
                T* ends_b;
                int slot_idx = -1;
                if (whole) {
                    dV_b = p_dV + b * n1;
                    ends_b = p_ends + b * n1;
                } else {
                    slot_idx = 2 * tid + slot_used++;
                    T* slot_ptr = p_pdata + size_t(slot_idx) * size_t(2 * n1);
                    std::fill(slot_ptr, slot_ptr + 2 * n1, T(0));
                    dV_b = slot_ptr;
                    ends_b = slot_ptr + n1;
                    p_meta[slot_idx].b = b;
                    p_meta[slot_idx].weight = 0.0;
                }

                const CpuField<T> f = s.field_of(b);
                const T* x_row = x + (x_rows == 1 ? 0 : first);
                const T* gy_row = HAS_GY ? (p_gy + first) : nullptr;
                const T* gl_row = HAS_GL ? (p_gl + first) : nullptr;
                T* dx_row = NEED_X ? (p_dx + first) : nullptr;
                double weight_acc = 0.0;

#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
                if constexpr (std::is_same<T, float>::value) {
                    diffwarp::gradients_row_neon_f32<HAS_GY, HAS_GL, NEED_X>(
                        x_row, gy_row, gl_row, j - first, row_end - first, f, dV_b, ends_b, weight_acc, dx_row, shared_sorted);
                } else {
                    diffwarp::gradients_row_scalar<T, HAS_GY, HAS_GL, NEED_X>(
                        x_row, gy_row, gl_row, j - first, row_end - first, f, dV_b, ends_b, weight_acc, dx_row);
                }
#else
                diffwarp::gradients_row_scalar<T, HAS_GY, HAS_GL, NEED_X>(
                    x_row, gy_row, gl_row, j - first, row_end - first, f, dV_b, ends_b, weight_acc, dx_row);
#endif

                if (whole) {
                    p_time[b] = weight_acc;
                } else {
                    p_meta[slot_idx].weight = weight_acc;
                }
                j = row_end;
            }
        });
    };

    if (has_gy && !has_gl) {
        if (need_x) dispatch(std::true_type{}, std::false_type{}, std::true_type{});
        else        dispatch(std::true_type{}, std::false_type{}, std::false_type{});
    } else if (has_gy && has_gl) {
        if (need_x) dispatch(std::true_type{}, std::true_type{}, std::true_type{});
        else        dispatch(std::true_type{}, std::true_type{}, std::false_type{});
    } else if (!has_gy && has_gl) {
        if (need_x) dispatch(std::false_type{}, std::true_type{}, std::true_type{});
        else        dispatch(std::false_type{}, std::true_type{}, std::false_type{});
    }

    // Deterministic lock-free merge of the at most 2 * used_threads partial maps
    for (int slot = 0; slot < 2 * used_threads; ++slot) {
        const int64_t b = partials_meta[slot].b;
        if (b < 0) continue;
        const T* slot_ptr = partials_data.data() + size_t(slot) * size_t(2 * n1);
        T* dst_dV = p_dV + b * n1;
        T* dst_ends = ends_buf.data() + b * n1;
        for (int64_t k = 0; k < n1; ++k) {
            dst_dV[k] += slot_ptr[k];
            dst_ends[k] += slot_ptr[n1 + k];
        }
        time_buf[b] += partials_meta[slot].weight;
    }

    // Whole-cell pass
    in_threads(n_batch, std::max<int64_t>(1, FEWEST / n1), [&](const int64_t begin, const int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            const T* V = s.V + b * n1;
            const T* verts = s.verts_of(b);
            const T t = s.time_of(b);
            T through = T(0);
            for (int c = 0; c < s.nc; ++c) {
                through += p_ends[b * n1 + c];
                T to_left, to_right;
                diffwarp::whole_cell(V, s.uniform ? s.width : verts[c + 1] - verts[c], t, c, s.nc, through, &to_left, &to_right);
                p_dV[b * n1 + c] += to_left;
                p_dV[b * n1 + c + 1] += to_right;
            }
            if (need_t) p_dt[b] = (T)p_time[b];
        }
    });
    return {dV, dt, dx};
}

Inputs inputs(
    at::Tensor x, at::Tensor V, at::Tensor verts, at::Tensor t,
    const bool t_is_scalar, const bool uniform, const double xmin, const double width, const bool contained) {
    const auto dtype = V.scalar_type();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, "diffwarp kernels: float32 or float64, got ", dtype);
    TORCH_CHECK(V.dim() == 2 && V.size(1) >= 2, "diffwarp kernels: V must be [n_batch, nc + 1]");
    const int64_t n_batch = V.size(0), n1 = V.size(1);
    TORCH_CHECK(
        x.scalar_type() == dtype && x.device() == V.device() && x.is_contiguous() && V.is_contiguous(),
        "diffwarp kernels: the points and the velocities must be of one precision, on one device, contiguous");
    TORCH_CHECK(x.dim() == 2 && (x.size(0) == 1 || x.size(0) == n_batch), "diffwarp kernels: x must be [1 or n_batch, n_points]");
    if (!(uniform && !V.is_cuda() && verts.numel() == 0)) {
        TORCH_CHECK(
            verts.scalar_type() == dtype && verts.device() == V.device() && verts.is_contiguous(),
            "diffwarp kernels: verts must match precision, device, and be contiguous");
        TORCH_CHECK(verts.dim() == 2 && (verts.size(0) == 1 || verts.size(0) == n_batch) && verts.size(1) == n1,
                    "diffwarp kernels: verts must be [1 or n_batch, nc + 1]");
    }
    if (!t_is_scalar) {
        TORCH_CHECK(
            t.scalar_type() == dtype && t.device() == V.device() && t.is_contiguous(),
            "diffwarp kernels: t must match precision, device, and be contiguous");
        TORCH_CHECK(t.dim() == 1 && (t.size(0) == 1 || t.size(0) == n_batch), "diffwarp kernels: t must be [1 or n_batch]");
    }
    return Inputs{x, V, verts, t, uniform, xmin, width, contained};
}

std::vector<at::Tensor> flow(
    at::Tensor x, at::Tensor V, at::Tensor verts, at::Tensor t, const bool uniform, const double xmin, const double width, const bool contained,
    const bool log_derivative) {
    const Inputs in = inputs(x, V, verts, t, false, uniform, xmin, width, contained);
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (V.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        return diffwarp::flow_cuda(in, log_derivative);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    return V.scalar_type() == at::kFloat ? flow_cpu<float>(in, false, 0.0, log_derivative)
                                         : flow_cpu<double>(in, false, 0.0, log_derivative);
}

std::vector<at::Tensor> flow_scalar(
    at::Tensor x, at::Tensor V, at::Tensor verts, const double t_scalar, const bool uniform, const double xmin, const double width,
    const bool contained, const bool log_derivative) {
    Inputs in = inputs(x, V, verts, at::Tensor(), true, uniform, xmin, width, contained);
    const pybind11::gil_scoped_release other_python_threads_can_run;
    if (V.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        in.t_is_scalar = true;
        in.t_scalar = t_scalar;
        return diffwarp::flow_cuda(in, log_derivative);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    return V.scalar_type() == at::kFloat ? flow_cpu<float>(in, true, t_scalar, log_derivative)
                                         : flow_cpu<double>(in, true, t_scalar, log_derivative);
}

std::vector<at::Tensor> gradients(
    at::Tensor x, at::Tensor V, at::Tensor verts, at::Tensor t, const bool uniform, const double xmin, const double width, const bool contained,
    at::Tensor gy, const bool has_gy, at::Tensor gl, const bool has_gl, const bool need_x) {
    const Inputs in = inputs(x, V, verts, t, false, uniform, xmin, width, contained);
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
    if (V.scalar_type() == at::kFloat) return gradients_cpu<float>(in, false, 0.0, gy, has_gy, gl, has_gl, need_x, true);
    return gradients_cpu<double>(in, false, 0.0, gy, has_gy, gl, has_gl, need_x, true);
}

std::vector<at::Tensor> gradients_scalar(
    at::Tensor x, at::Tensor V, at::Tensor verts, const double t_scalar, const bool uniform, const double xmin, const double width,
    const bool contained, at::Tensor gy, const bool has_gy, at::Tensor gl, const bool has_gl, const bool need_x) {
    Inputs in = inputs(x, V, verts, at::Tensor(), true, uniform, xmin, width, contained);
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
        in.t_is_scalar = true;
        in.t_scalar = t_scalar;
        return diffwarp::gradients_cuda(in, gy, has_gy, gl, has_gl, need_x);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    if (V.scalar_type() == at::kFloat) return gradients_cpu<float>(in, true, t_scalar, gy, has_gy, gl, has_gl, need_x, false);
    return gradients_cpu<double>(in, true, t_scalar, gy, has_gy, gl, has_gl, need_x, false);
}

bool check_tensor_finite(const at::Tensor& a) {
    const int64_t n = a.numel();
    if (n == 0) return true;
    const auto dtype = a.scalar_type();
    if (dtype == at::kFloat) {
        const float* p = a.data_ptr<float>();
        if (n < 262144) return diffwarp::all_finite_f32_range(p, n);
        std::atomic<bool> ok{true};
        in_threads(n, 65536, [&](const int64_t b, const int64_t e) {
            if (ok.load(std::memory_order_relaxed) && !diffwarp::all_finite_f32_range(p + b, e - b)) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
        return ok.load(std::memory_order_relaxed);
    }
    const double* p = a.data_ptr<double>();
    if (n < 131072) return diffwarp::all_finite_f64_range(p, n);
    std::atomic<bool> ok{true};
    in_threads(n, 32768, [&](const int64_t b, const int64_t e) {
        if (ok.load(std::memory_order_relaxed) && !diffwarp::all_finite_f64_range(p + b, e - b)) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load(std::memory_order_relaxed);
}

bool all_finite(at::Tensor a, at::Tensor b) {
    if (a.is_cuda()) {
#ifdef DIFFWARP_WITH_CUDA
        TORCH_CHECK(b.device() == a.device() && a.scalar_type() == b.scalar_type() && a.is_contiguous() && b.is_contiguous() &&
                        (a.scalar_type() == at::kFloat || a.scalar_type() == at::kDouble),
                    "all_finite expects contiguous tensors of one precision on one device");
        const pybind11::gil_scoped_release nogil;
        return diffwarp::all_finite_cuda(a, b);
#else
        TORCH_CHECK(false, "diffwarp kernels: this module was compiled without CUDA");
#endif
    }
    TORCH_CHECK(a.device().is_cpu() && b.device().is_cpu() && a.is_contiguous() && b.is_contiguous(),
                "all_finite expects contiguous CPU tensors");
    const pybind11::gil_scoped_release nogil;
    return check_tensor_finite(a) && check_tensor_finite(b);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flow", &flow, "The flow of every point: y, and the log-derivative if asked");
    m.def("flow_scalar", &flow_scalar, "Flow with one time for all the maps, passed by value (CPU and CUDA)");
    m.def("gradients", &gradients, "The gradients of the flow: dV, dt, dx");
    m.def("gradients_scalar", &gradients_scalar, "Gradients with one time for all the maps, passed by value (CPU and CUDA)");
    m.def("all_finite", &all_finite, "Finiteness of two contiguous tensors: CPU, or CUDA with one kernel and one synchronisation");
    diffwarp::bind_steps(m);
#if defined(__aarch64__) && !defined(DIFFWARP_NO_NEON)
    m.attr("use_neon") = true;
#else
    m.attr("use_neon") = false;
#endif
#ifdef DIFFWARP_WITH_CUDA
    m.attr("with_cuda") = true;
#else
    m.attr("with_cuda") = false;
#endif
}
