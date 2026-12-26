"""Families of increasing maps of an interval ("warps"), behind one interface.

A warp does not own its parameters: they are an input, one row per map, so that they can come
from a network, from an optimiser or from a sampler. A family only fixes how a row of parameters
becomes a map.
"""
import math

import torch
from torch import nn

from . import _kernels
from . import functional as F
from .basis import step_basis

__all__ = ["Warp", "CPAWarp", "NumericCPAWarp", "PiecewiseLinearWarp", "RationalQuadraticWarp", "ComposedWarp"]

_STEP_BASIS_CACHE = {}


def _cached_step_basis(n_cells, zero_boundary, periodic, dtype, device):
    if torch.compiler.is_compiling():
        return step_basis(n_cells, zero_boundary, dtype=dtype, device=device, periodic=periodic)
    key = (n_cells, zero_boundary, periodic, dtype, device)
    basis = _STEP_BASIS_CACHE.get(key)
    if basis is None:
        if len(_STEP_BASIS_CACHE) >= 64:
            _STEP_BASIS_CACHE.clear()
        # Built outside inference mode so that a basis first made there still serves training.
        with torch.inference_mode(False):
            basis = step_basis(n_cells, zero_boundary, dtype=dtype, device=device, periodic=periodic)
        _STEP_BASIS_CACHE[key] = basis
    return basis


class Warp(nn.Module):
    """Interface of a family of increasing maps y = w(x; params) of the interval `domain`.

    params is [..., n_params], one row per map: [n_batch, n_params], or with more leading
    dimensions, such as [n_batch, n_channels, n_params] for one map per channel. x and y are
    [..., n_points] with the same leading dimensions (those of size 1 in x are expanded), or
    [n_points], shared by all the maps.

    Subclasses implement `_map`. With `validate`, shapes, types and finiteness of the inputs are
    checked on every call.
    """

    n_params: int
    domain: tuple
    validate = True
    periodic = False
    _params_name = "params"

    def forward(self, x, params, **options):
        """y = w(x)."""
        return self._call(x, params, False, False, options)

    def forward_with_log_derivative(self, x, params, **options):
        """(y, log dy/dx)."""
        return self._call(x, params, False, True, options)

    def inverse(self, y, params, **options):
        """x such that forward(x, params) == y."""
        return self._call(y, params, True, False, options)

    def inverse_with_log_derivative(self, y, params, **options):
        """(x, log dx/dy), with x such that forward(x, params) == y."""
        return self._call(y, params, True, True, options)

    def identity_params(self, n_batch=1, dtype=torch.float32, device=None):
        """Parameters of the identity map: zeros, in every family. `n_batch` can be a tuple of
        leading dimensions, such as (n_batch, n_channels)."""
        lead = (n_batch,) if isinstance(n_batch, int) else tuple(n_batch)
        return torch.zeros(*lead, self.n_params, dtype=dtype, device=device)

    def grid(self, n_points, dtype=torch.float32, device=None):
        """n_points equally spaced points covering the domain, ends included. In a periodic
        warp the last end is left out: it is the first point again."""
        if self.periodic:
            steps = torch.arange(n_points, dtype=dtype, device=device) / n_points
            return self.domain[0] + (self.domain[1] - self.domain[0]) * steps
        return torch.linspace(self.domain[0], self.domain[1], n_points, dtype=dtype, device=device)

    def warp_signal(self, signal, params, n_points=None, lengths=None, **options):
        """Signals read at the warped positions: out(x) = signal(w(x)).

        signal: [n_batch, length] or [n_batch, channels, length], sampled on `grid(length)`. In
            a periodic warp it is one period, which repeats.
        params: [n_batch, n_params], one map per signal, shared by its channels; or
            [n_batch, channels, n_params], one map per channel.
        lengths: [n_batch], for series of different lengths stored in one tensor: series b is
            the first lengths[b] samples of its row and covers the whole domain.
        Returns the same layout with `n_points` samples (default: the length of the input).
        """
        grid = self.grid(n_points or signal.shape[-1], dtype=signal.dtype, device=signal.device)
        return F.resample(signal, self.forward(grid, params, **options), *self.domain, lengths=lengths, periodic=self.periodic)

    def extra_repr(self):
        return "n_params=%d, domain=%s" % (self.n_params, self.domain)

    def _map(self, x, params, inverse, log_derivative, **options):
        """The map itself, for x [n, n_points] or [n_points] and params [n, n_params]: the image
        (or the preimage, with `inverse`), and with `log_derivative` also the logarithm of its
        derivative, as a pair."""
        raise NotImplementedError

    def _call(self, x, params, inverse, log_derivative, options):
        if self.validate:
            self._check_inputs(x, params)
            self._check_options(params, **options)
        lead = params.shape[:-1]
        if x.dim() > 1:
            x = x.expand(*lead, x.shape[-1]).reshape(-1, x.shape[-1])
        if len(lead) > 1:
            params = params.reshape(-1, params.shape[-1])
        out = self._map(x, params, inverse, log_derivative, **self._per_map(lead, options))
        if len(lead) == 1:
            return out
        return tuple(o.reshape(*lead, -1) for o in out) if log_derivative else out.reshape(*lead, -1)

    def _check_options(self, params):
        pass

    def _per_map(self, lead, options):
        """The options, with those that hold one value per map flattened as the parameters are."""
        return options

    def _set_domain(self, domain, validate):
        if not float(domain[1]) > float(domain[0]):
            raise ValueError("domain must be (xmin, xmax) with xmax > xmin, got %s" % (domain,))
        self.domain = (float(domain[0]), float(domain[1]))
        self.validate = bool(validate)

    def _check_inputs(self, x, params):
        name = self._params_name
        if not (torch.is_tensor(x) and torch.is_tensor(params)):
            raise TypeError("x and %s must be tensors" % name)
        if params.dtype not in (torch.float32, torch.float64) or x.dtype != params.dtype:
            raise TypeError("x and %s must both be float32 or both float64, got %s and %s" % (name, x.dtype, params.dtype))
        if x.device != params.device:
            raise ValueError("x (%s) and %s (%s) must be on the same device" % (x.device, name, params.device))
        if params.dim() < 2 or params.shape[-1] != self.n_params:
            raise ValueError("%s must be [n_batch, ..., %d], got %s" % (name, self.n_params, tuple(params.shape)))
        lead = tuple(params.shape[:-1])
        if x.dim() != 1 and (x.dim() != params.dim() or any(n not in (1, m) for n, m in zip(x.shape[:-1], lead))):
            raise ValueError("x must be [n_points] or %s + [n_points], got %s" % (list(lead), tuple(x.shape)))
        if not bool(torch.isfinite(x).all() & torch.isfinite(params).all()):  # one synchronisation on a GPU, not two
            raise ValueError("x and %s must be finite" % name)


class CPAWarp(Warp):
    """Flows of continuous piecewise-affine (CPA) velocity fields, integrated in closed form.

    y = phi^t(x) solves dx/dt = v(x) from x for a time t. Each map is a bi-Lipschitz homeomorphism
    and they form a one-parameter group for each field: phi^0 is the identity, phi^-t is the
    inverse of phi^t and phi^(t+s) = phi^t o phi^s, all at the cost of one evaluation. On the
    interior of the domain, phi^t is C1 (a diffeomorphism) if and only if no interior vertex has
    zero velocity with a change of slope; as a function of the parameters it is C1 wherever
    v(x) != 0 (at an interior vertex with v = 0 and a slope change, only one-sided derivatives
    exist).

    n_cells: cells in which v is affine, of equal width unless `vertices` are given.
    zero_boundary: v vanishes at both ends, so the ends do not move and the domain maps onto itself.
    domain: the interval (xmin, xmax); (0, 1) by default, or the ends of `vertices`.
    basis: matrix [n_cells + 1, n_params] giving the vertex velocities of each parameter. The
        default is `step_basis`, computed in the precision and on the device of the parameters
        (`basis` is then None and the module has no state). `nodal_basis` makes the parameters
        the vertex velocities themselves; see also `basis_from_affine`.
        When given, `zero_boundary` is read from it. It is stored with the module in its own
        precision, and converted to that of the parameters on every call.
    vertices: increasing coordinates of the n_cells + 1 vertices, for cells of different widths
        (narrow ones where the warps need more detail). `n_cells` can then be left out. The
        calls also take `vertices`, a tensor that replaces these: [n_cells + 1], or one set per
        map with the leading dimensions of the parameters. Those can be learned or predicted
        (`functional.increasing_knots` makes them out of unconstrained numbers).
    periodic: the domain is a circle, for signals that repeat: the field has one velocity at the
        two ends, and points leave through one and come back through the other. There are
        n_cells parameters, the first of which turns the circle, and `zero_boundary` is not
        used. The maps are not brought back into the domain: y - x is how far a point has
        travelled, whole turns included (`warp_signal` reads the signal modulo its period).
    gradient: "autograd", the default, lets autograd differentiate the closed form of the flow.
        "closed_form" uses the gradients written by hand (`functional.cpa_flow`), which keep
        no graph: training takes the memory of the inputs, the outputs and one block of
        points, in place of tens of times the size of the result. In exchange there are only
        first derivatives (no gradient of a gradient), none for `vertices`, and the transforms
        of `torch.func` other than `grad` do not apply.
        "kernel" computes the same map and the same gradients in a compiled function per
        point: C++ on the CPU and CUDA on an NVIDIA GPU (not on the Apple GPU). It is compiled
        the first time it is used, which needs a C++ compiler and `ninja` (and `nvcc` for
        CUDA), and it keeps nothing of the size of the points but the outputs. Its limits are
        those of "closed_form", and its gradients do not run under any transform of
        `torch.func`.
    block_size: with gradient="closed_form", the points of each map that are computed at a time.
        By default, as many as make 262,144 values among all the maps; 0 for all at once. Smaller
        blocks take less memory and, where the operations run on several threads, more time.
    """

    _params_name = "theta"

    def __init__(
        self, n_cells=None, zero_boundary=True, domain=None, basis=None, vertices=None, periodic=False, validate=True,
        gradient="autograd", block_size=None,
    ):  # fmt: skip
        super().__init__()
        self.periodic = bool(periodic)
        if gradient not in ("autograd", "closed_form", "kernel"):
            raise ValueError("gradient must be 'autograd', 'closed_form' or 'kernel', got %r" % (gradient,))
        if block_size is not None and (isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 0):
            raise ValueError("block_size must be None or a number of points, 0 for all of them, got %r" % (block_size,))
        self.gradient, self.block_size = gradient, block_size
        if vertices is not None:
            vertices = tuple(float(v) for v in (vertices.tolist() if torch.is_tensor(vertices) else vertices))
            if len(vertices) < 2 or not all(math.isfinite(v) for v in vertices) or not all(b > a for a, b in zip(vertices, vertices[1:])):
                raise ValueError("vertices must be increasing coordinates, at least two, got %s" % (vertices,))
            ends = (vertices[0], vertices[-1])
            if domain is not None and (float(domain[0]), float(domain[1])) != ends:
                raise ValueError("domain %s is not the first and last of the vertices, %s" % (tuple(domain), ends))
            if n_cells is not None and int(n_cells) != len(vertices) - 1:
                raise ValueError("n_cells is %d, but %d vertices make %d cells" % (n_cells, len(vertices), len(vertices) - 1))
            n_cells, domain = len(vertices) - 1, ends
        elif n_cells is None:
            raise TypeError("n_cells or vertices must be given")
        self.vertices = vertices
        self._set_domain((0.0, 1.0) if domain is None else domain, validate)
        if basis is None:
            step_basis(n_cells, zero_boundary, periodic=periodic)  # refuses a number of cells that is too small
            zero_boundary = zero_boundary and not periodic
        else:
            basis = torch.as_tensor(basis).detach().clone()
            if basis.dtype not in (torch.float32, torch.float64):
                basis = basis.to(torch.float64)
            if basis.dim() != 2 or basis.shape[0] != n_cells + 1:
                raise ValueError("basis must be [n_cells + 1, n_params] = [%d, n_params], got %s" % (n_cells + 1, tuple(basis.shape)))
            if periodic and not (basis[0] == basis[-1]).all():
                raise ValueError("in a periodic warp the first and last rows of the basis must be equal: they are one vertex")
            zero_boundary = bool((basis[0] == 0).all() and (basis[-1] == 0).all())
        self.n_cells = int(n_cells)
        self.zero_boundary = bool(zero_boundary)
        self.register_buffer("basis", basis)

    @property
    def n_params(self):
        if self.basis is None:
            return self.n_cells if self.periodic else self.n_cells - 1 if self.zero_boundary else self.n_cells + 1
        return self.basis.shape[1]

    def basis_matrix(self, dtype=torch.float32, device=None, vertices=None):
        """The basis in use, [n_cells + 1, n_params]: the one given (where it is stored), or
        `step_basis` (on `device`) for the vertices of the warp, or for those given here."""
        if self.basis is not None:
            return self.basis.to(dtype)
        if vertices is None:
            vertices = self.vertex_coordinates(dtype, device)
        return step_basis(self.n_cells, self.zero_boundary, dtype=dtype, device=device, vertices=vertices, periodic=self.periodic)

    def vertex_coordinates(self, dtype=torch.float32, device=None):
        """The `vertices` given to the warp as a tensor [n_cells + 1]; None for cells of equal width."""
        return None if self.vertices is None else torch.tensor(self.vertices, dtype=dtype, device=device)

    def extra_repr(self):
        ends = "periodic" if self.periodic else "zero_boundary=%s" % self.zero_boundary
        cells = "" if self.vertices is None else ", cells of different widths"
        gradient = "" if self.gradient == "autograd" else ", gradient=%s" % self.gradient
        return "n_cells=%d, n_params=%d, %s, domain=%s%s%s" % (self.n_cells, self.n_params, ends, self.domain, cells, gradient)

    def identity_params(self, n_batch=1, dtype=torch.float32, device=None):
        if device is None and self.basis is not None:
            device = self.basis.device
        return super().identity_params(n_batch, dtype, device)

    def vertex_velocities(self, theta, vertices=None):
        """The field of each row of parameters, as its values at the vertices [..., n_cells + 1]."""
        if self.basis is None and vertices is None and self.vertices is None:
            return theta @ _cached_step_basis(self.n_cells, self.zero_boundary, self.periodic, theta.dtype, theta.device).T
        basis = self.basis_matrix(theta.dtype, theta.device, vertices)
        if basis.dim() == 2:
            return theta @ basis.T
        return (basis @ theta[..., None])[..., 0]  # one basis per map: its vertices are its own

    def _check_inputs(self, x, params):
        name = self._params_name
        if not (torch.is_tensor(x) and torch.is_tensor(params)):
            raise TypeError("x and %s must be tensors" % name)
        if params.dtype not in (torch.float32, torch.float64) or x.dtype != params.dtype:
            raise TypeError("x and %s must both be float32 or both float64, got %s and %s" % (name, x.dtype, params.dtype))
        if x.device != params.device:
            raise ValueError("x (%s) and %s (%s) must be on the same device" % (x.device, name, params.device))
        if params.dim() < 2 or params.shape[-1] != self.n_params:
            raise ValueError("%s must be [n_batch, ..., %d], got %s" % (name, self.n_params, tuple(params.shape)))
        lead = tuple(params.shape[:-1])
        if x.dim() != 1 and (x.dim() != params.dim() or any(n not in (1, m) for n, m in zip(x.shape[:-1], lead))):
            raise ValueError("x must be [n_points] or %s + [n_points], got %s" % (list(lead), tuple(x.shape)))
        if (
            self.gradient == "kernel"
            and x.device.type in ("cpu", "cuda")
            and x.is_contiguous()
            and params.is_contiguous()
            and not torch._C._functorch.is_functorch_wrapped_tensor(x)
            and not torch._C._functorch.is_functorch_wrapped_tensor(params)
        ):
            mod = _kernels.loaded_module(x.device)
            # on CUDA: one kernel and one synchronisation in place of five launches and one
            if mod is not None and (x.device.type == "cpu" or getattr(mod, "with_cuda", False)):
                if not mod.all_finite(x, params):
                    raise ValueError("x and %s must be finite" % name)
                return
        if not bool(torch.isfinite(x).all() & torch.isfinite(params).all()):  # one synchronisation on a GPU, not two
            raise ValueError("x and %s must be finite" % name)

    def velocity(self, x, theta, vertices=None):
        """v(x) [n_batch, n_points]."""
        if self.validate:
            self._check_inputs(x, theta)
            self._check_options(theta, vertices=vertices)
        if vertices is None:
            vertices = self.vertex_coordinates(theta.dtype, theta.device)
        return F.cpa_velocity(x, self.vertex_velocities(theta, vertices), *self.domain, vertices=vertices, periodic=self.periodic)

    def forward(self, x, theta, t=1.0, vertices=None):
        """y = phi^t(x). t is a number, or a tensor with one time per map: with the leading
        dimensions of theta, or those and a last one of size 1."""
        return self._call(x, theta, False, False, {"t": t, "vertices": vertices})

    def forward_with_log_derivative(self, x, theta, t=1.0, vertices=None):
        """(phi^t(x), log d phi^t / dx), the second one exact and at almost no extra cost."""
        return self._call(x, theta, False, True, {"t": t, "vertices": vertices})

    def inverse(self, y, theta, t=1.0, vertices=None):
        """x such that phi^t(x) == y, which is phi^-t(y)."""
        return self._call(y, theta, True, False, {"t": t, "vertices": vertices})

    def inverse_with_log_derivative(self, y, theta, t=1.0, vertices=None):
        """(x, log dx/dy), with x such that phi^t(x) == y."""
        return self._call(y, theta, True, True, {"t": t, "vertices": vertices})

    def _map(self, x, theta, inverse, log_derivative, t=1.0, vertices=None):
        if inverse:
            t = t.neg() if torch.is_tensor(t) else -t
        if vertices is None:
            vertices = self.vertex_coordinates(theta.dtype, theta.device)
        return self._integrate(x, self.vertex_velocities(theta, vertices), t, log_derivative, vertices)

    def _integrate(self, x, V, t, log_derivative, vertices):
        return F.cpa_flow(
            x, V, t, *self.domain, log_derivative=log_derivative, vertices=vertices, periodic=self.periodic,
            gradient=self.gradient, block_size=self.block_size,
        )  # fmt: skip

    def _per_map(self, lead, options):
        t, vertices = options.get("t"), options.get("vertices")
        if torch.is_tensor(t) and t.numel() > 1:
            if t.dim() == len(lead) + 1:
                t = t.squeeze(-1)
            options = dict(options, t=t.expand(lead).reshape(-1))
        if vertices is not None and vertices.dim() > 1:
            options = dict(options, vertices=vertices.expand(*lead, -1).reshape(-1, vertices.shape[-1]))
        return options

    def _check_options(self, theta, t=1.0, vertices=None):
        if self.basis is not None and theta.device != self.basis.device:
            raise ValueError("theta (%s) and the warp (%s) must be on the same device" % (theta.device, self.basis.device))
        if vertices is not None:
            lead = list(theta.shape[:-1])
            if not torch.is_tensor(vertices) or vertices.dtype != theta.dtype or vertices.device != theta.device:
                raise TypeError("vertices must be a tensor with the precision and the device of theta")
            fits = vertices.dim() == 1 or (vertices.dim() == theta.dim() and all(n in (1, m) for n, m in zip(vertices.shape[:-1], lead)))
            if vertices.shape[-1] != self.n_cells + 1 or not fits:
                raise ValueError("vertices must be [%d] or %s, got %s" % (self.n_cells + 1, lead + [self.n_cells + 1], tuple(vertices.shape)))
            if not (torch.isfinite(vertices).all() and (vertices[..., 1:] > vertices[..., :-1]).all()):
                raise ValueError("vertices must be finite and increasing")
            if not ((vertices[..., 0] == self.domain[0]).all() and (vertices[..., -1] == self.domain[1]).all()):
                raise ValueError("the first and last vertices must be the ends of the domain, %s" % (self.domain,))
        if torch.is_tensor(t):
            lead = theta.shape[:-1]
            shape = t.shape[:-1] if t.dim() == len(lead) + 1 and t.shape[-1] == 1 else t.shape
            try:
                fits = t.numel() == 1 or torch.broadcast_shapes(shape, lead) == lead
            except RuntimeError:
                fits = False
            if not fits:
                raise ValueError("t must be a number or have one value per map, %s, got %s" % (list(lead), tuple(t.shape)))
            if not torch.isfinite(t).all():
                raise ValueError("t must be finite")
        elif not math.isfinite(t):
            raise ValueError("t must be finite")


class NumericCPAWarp(CPAWarp):
    """The fields of `CPAWarp`, integrated numerically with `n_steps` fixed steps of `method`
    ("rk4" or "euler") instead of in closed form.

    It stands for the warps defined as the numerical solution of an ODE. Its cost grows with
    `n_steps`, `inverse` is only approximately the inverse, and the map is increasing only if the
    steps are small enough for the field. The gradient of its log-derivative with respect to the
    parameters is wrong for any number of steps (see `functional.cpa_flow_numeric`): the maps
    can be trained, a density through their log-derivative cannot.
    """

    def __init__(self, n_cells=None, n_steps=50, method="rk4", **kwargs):
        super().__init__(n_cells, **kwargs)
        if self.gradient != "autograd":
            raise ValueError("gradient=%r is for the closed form of the flow: a numerical integration is differentiated by autograd" % (self.gradient,))
        if method not in ("rk4", "euler"):
            raise ValueError("method must be 'rk4' or 'euler', got %r" % (method,))
        if int(n_steps) < 1:
            raise ValueError("n_steps must be at least 1")
        self.n_steps = int(n_steps)
        self.method = method

    def extra_repr(self):
        return super().extra_repr() + ", n_steps=%d, method=%s" % (self.n_steps, self.method)

    def _integrate(self, x, V, t, log_derivative, vertices):
        return F.cpa_flow_numeric(
            x, V, t, *self.domain, n_steps=self.n_steps, method=self.method, log_derivative=log_derivative, vertices=vertices, periodic=self.periodic
        )


class PiecewiseLinearWarp(Warp):
    """Increasing piecewise-linear maps of the domain onto itself, with knots equally spaced.

    The parameters are the logits of the heights of the `n_segments` segments: the heights are
    positive and add up to the length of the domain, and their running sum gives the values at the
    knots. This is the family used, with small variations, by the warps built as "positive
    increments and a cumulative sum".

    min_slope: lowest slope a segment can have, which keeps the inverse finite.
    """

    def __init__(self, n_segments, domain=(0.0, 1.0), min_slope=1e-4, validate=True):
        super().__init__()
        self._set_domain(domain, validate)
        if int(n_segments) < 2:
            raise ValueError("n_segments must be at least 2")
        if not 0 <= min_slope < 1:
            raise ValueError("min_slope must be in [0, 1)")
        self.n_segments = self.n_params = int(n_segments)
        self.min_slope = float(min_slope)

    def knot_values(self, params):
        """Values of the map at the knots [n_batch, n_segments + 1], from xmin to xmax."""
        return F.increasing_knots(params, *self.domain, min_step=self.min_slope)

    def _map(self, x, params, inverse, log_derivative):
        out = F.piecewise_linear(x, self.knot_values(params), *self.domain, inverse=inverse)
        return out if log_derivative else out[0]


class RationalQuadraticWarp(Warp):
    """Increasing rational-quadratic splines of the domain onto itself, the map of neural spline
    flows (Durkan et al., 2019): smooth, with inverse and derivative in closed form.

    The parameters are, in this order, the logits of the widths of the `n_bins` bins, the logits
    of their heights, and the unconstrained derivatives at the knots.

    free_ends: the derivatives at the two ends are parameters too (n_params = 3 n_bins + 1).
        Without it they are fixed to 1, as in neural spline flows (n_params = 3 n_bins - 1).
    min_bin, min_derivative: lowest relative width and height of a bin, and lowest derivative.
    """

    def __init__(self, n_bins, domain=(0.0, 1.0), free_ends=True, min_bin=1e-3, min_derivative=1e-3, validate=True):
        super().__init__()
        self._set_domain(domain, validate)
        if int(n_bins) < 2:
            raise ValueError("n_bins must be at least 2")
        if not (0 <= min_bin < 1 and 0 <= min_derivative < 1):
            raise ValueError("min_bin and min_derivative must be in [0, 1)")
        self.n_bins = int(n_bins)
        self.free_ends = bool(free_ends)
        self.n_params = 3 * self.n_bins + (1 if free_ends else -1)
        self.min_bin, self.min_derivative = float(min_bin), float(min_derivative)
        self._offset = math.log(math.expm1(1 - self.min_derivative))  # zero parameters give derivative 1

    def knots(self, params):
        """(positions, values, derivatives) at the knots, each [n_batch, n_bins + 1]."""
        K = self.n_bins
        X = F.increasing_knots(params[:, :K], *self.domain, min_step=self.min_bin)
        Y = F.increasing_knots(params[:, K : 2 * K], *self.domain, min_step=self.min_bin)
        D = self.min_derivative + torch.nn.functional.softplus(params[:, 2 * K :] + self._offset)
        if not self.free_ends:
            one = torch.ones_like(D[:, :1])
            D = torch.cat([one, D, one], 1)
        return X, Y, D

    def _map(self, x, params, inverse, log_derivative):
        out = F.rational_quadratic(x, *self.knots(params), inverse=inverse)
        return out if log_derivative else out[0]


class ComposedWarp(Warp):
    """Several warps applied one after another: y = w_n(... w_2(w_1(x))).

    The parameters are those of the warps, side by side in the same order, so n_params is the sum
    of theirs. The inverse undoes them in reverse order and the log-derivatives add up. Composing
    K flows of `CPAWarp` gives, exactly, the flow of a field that changes K times along the
    integration: more maps than a single field reaches, still in closed form.
    """

    def __init__(self, warps, validate=True):
        super().__init__()
        warps = list(warps)
        if not warps:
            raise ValueError("at least one warp is needed")
        if any(warp.domain != warps[0].domain for warp in warps):
            raise ValueError("the warps must share their domain, got %s" % ([warp.domain for warp in warps],))
        if any(warp.periodic != warps[0].periodic for warp in warps):
            raise ValueError("the warps must be all periodic or none")
        self.warps = nn.ModuleList(warps)
        self._set_domain(warps[0].domain, validate)
        self.periodic = warps[0].periodic
        self.n_params = sum(warp.n_params for warp in warps)

    def split(self, params):
        """The parameters of each warp, in order."""
        return params.split([warp.n_params for warp in self.warps], dim=-1)

    def _map(self, x, params, inverse, log_derivative):
        steps = list(zip(self.warps, self.split(params)))
        total = 0.0
        for warp, piece in reversed(steps) if inverse else steps:
            x = warp._map(x, piece, inverse, log_derivative)
            if log_derivative:
                x, log = x
                total = total + log
        return (x, total) if log_derivative else x
