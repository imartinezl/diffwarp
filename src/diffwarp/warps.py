"""Families of increasing maps of an interval ("warps"), behind one interface.

A warp does not own its parameters: they are an input, one row per batch element, so that they can
come from a network, from an optimiser or from a sampler. A family only fixes how a row of
parameters becomes a map.
"""
import math

import torch
from torch import nn

from . import functional as F
from .basis import nodal_basis

__all__ = ["Warp", "CPAWarp", "NumericCPAWarp", "PiecewiseLinearWarp", "RationalQuadraticWarp"]


class Warp(nn.Module):
    """Interface of a family of increasing maps y = w(x; params) of the interval `domain`.

    x and y are [n_batch, n_points] (or [n_points], shared by the batch) and params is
    [n_batch, n_params]. Subclasses implement `forward_with_log_derivative` and `inverse`.
    With `validate`, shapes, types and finiteness of the inputs are checked on every call.
    """

    n_params: int
    domain: tuple
    validate = True
    _params_name = "params"

    def forward_with_log_derivative(self, x, params):
        """(y, log dy/dx)."""
        raise NotImplementedError

    def inverse_with_log_derivative(self, y, params):
        """(x, log dx/dy), with x such that forward(x, params) == y."""
        raise NotImplementedError

    def forward(self, x, params):
        return self.forward_with_log_derivative(x, params)[0]

    def inverse(self, y, params):
        """x such that forward(x, params) == y."""
        return self.inverse_with_log_derivative(y, params)[0]

    def identity_params(self, n_batch=1, dtype=torch.float32, device=None):
        """Parameters of the identity map: zeros, in every family."""
        return torch.zeros(n_batch, self.n_params, dtype=dtype, device=device)

    def grid(self, n_points, dtype=torch.float32, device=None):
        """n_points equally spaced points covering the domain, ends included."""
        return torch.linspace(self.domain[0], self.domain[1], n_points, dtype=dtype, device=device)

    def warp_signal(self, signal, params, n_points=None, **kwargs):
        """Signals read at the warped positions: out(x) = signal(w(x)).

        signal: [n_batch, length] or [n_batch, channels, length], sampled on `grid(length)`.
        Returns the same layout with `n_points` samples (default: the input length).
        """
        grid = self.grid(n_points or signal.shape[-1], dtype=signal.dtype, device=signal.device)
        return F.resample(signal, self.forward(grid, params, **kwargs), *self.domain)

    def extra_repr(self):
        return "n_params=%d, domain=%s" % (self.n_params, self.domain)

    def _set_domain(self, domain, validate):
        if not float(domain[1]) > float(domain[0]):
            raise ValueError("domain must be (xmin, xmax) with xmax > xmin, got %s" % (domain,))
        self.domain = (float(domain[0]), float(domain[1]))
        self.validate = bool(validate)

    def _check_inputs(self, x, params):
        if not self.validate:
            return
        name = self._params_name
        if not (torch.is_tensor(x) and torch.is_tensor(params)):
            raise TypeError("x and %s must be tensors" % name)
        if params.dtype not in (torch.float32, torch.float64) or x.dtype != params.dtype:
            raise TypeError("x and %s must both be float32 or both float64, got %s and %s" % (name, x.dtype, params.dtype))
        if x.device != params.device:
            raise ValueError("x (%s) and %s (%s) must be on the same device" % (x.device, name, params.device))
        if params.dim() != 2 or params.shape[1] != self.n_params:
            raise ValueError("%s must be [n_batch, %d], got %s" % (name, self.n_params, tuple(params.shape)))
        if x.dim() not in (1, 2) or (x.dim() == 2 and x.shape[0] != params.shape[0]):
            raise ValueError("x must be [n_points] or [%d, n_points], got %s" % (params.shape[0], tuple(x.shape)))
        if not (torch.isfinite(x).all() and torch.isfinite(params).all()):
            raise ValueError("x and %s must be finite" % name)


class CPAWarp(Warp):
    """Flows of continuous piecewise-affine (CPA) velocity fields, integrated in closed form.

    y = phi^t(x) solves dx/dt = v(x) from x for a time t. These maps are diffeomorphisms and form
    a one-parameter group for each field: phi^0 is the identity, phi^-t is the inverse of phi^t and
    phi^(t+s) = phi^t o phi^s, all at the cost of one evaluation.

    n_cells: cells of equal width in which v is affine.
    zero_boundary: v vanishes at both ends, so the ends do not move and the domain maps onto itself.
    domain: the interval (xmin, xmax).
    basis: matrix [n_cells + 1, n_params] giving the vertex velocities of each parameter; default
        `nodal_basis`, where the parameters are the vertex velocities. See `step_basis` and
        `basis_from_affine`.
        When given, `zero_boundary` is read from it. It is stored in its own precision and
        converted to that of the parameters on every call.
    """

    _params_name = "theta"

    def __init__(self, n_cells, zero_boundary=True, domain=(0.0, 1.0), basis=None, validate=True):
        super().__init__()
        self._set_domain(domain, validate)
        if basis is None:
            basis = nodal_basis(n_cells, zero_boundary)
        else:
            basis = torch.as_tensor(basis).detach().clone()
            if basis.dtype not in (torch.float32, torch.float64):
                basis = basis.to(torch.float64)
            if basis.dim() != 2 or basis.shape[0] != n_cells + 1:
                raise ValueError("basis must be [n_cells + 1, n_params] = [%d, n_params], got %s" % (n_cells + 1, tuple(basis.shape)))
            zero_boundary = bool((basis[0] == 0).all() and (basis[-1] == 0).all())
        self.n_cells = int(n_cells)
        self.zero_boundary = bool(zero_boundary)
        self.register_buffer("basis", basis)

    @property
    def n_params(self):
        return self.basis.shape[1]

    def extra_repr(self):
        return "n_cells=%d, n_params=%d, zero_boundary=%s, domain=%s" % (self.n_cells, self.n_params, self.zero_boundary, self.domain)

    def identity_params(self, n_batch=1, dtype=torch.float32, device=None):
        return super().identity_params(n_batch, dtype, self.basis.device if device is None else device)

    def vertex_velocities(self, theta):
        """The field of each row of parameters, as its values at the vertices [n_batch, n_cells + 1]."""
        return theta @ self.basis.to(theta.dtype).T

    def velocity(self, x, theta):
        """v(x) [n_batch, n_points]."""
        self._check(x, theta)
        return F.cpa_velocity(x, self.vertex_velocities(theta), *self.domain)

    def forward(self, x, theta, t=1.0):
        """y = phi^t(x)."""
        return self._flow(x, theta, t, False)

    def forward_with_log_derivative(self, x, theta, t=1.0):
        """(phi^t(x), log d phi^t / dx), the second one exact and at almost no extra cost."""
        return self._flow(x, theta, t, True)

    def inverse(self, y, theta, t=1.0):
        """x such that phi^t(x) == y, which is phi^-t(y)."""
        return self._flow(y, theta, t.neg() if torch.is_tensor(t) else -t, False)

    def inverse_with_log_derivative(self, y, theta, t=1.0):
        """(x, log dx/dy), with x such that phi^t(x) == y."""
        return self._flow(y, theta, t.neg() if torch.is_tensor(t) else -t, True)

    def _flow(self, x, theta, t, log_derivative):
        self._check(x, theta, t)
        return F.cpa_flow(x, self.vertex_velocities(theta), t, *self.domain, log_derivative=log_derivative)

    def _check(self, x, theta, t=None):
        if not self.validate:
            return
        self._check_inputs(x, theta)
        if theta.device != self.basis.device:
            raise ValueError("theta (%s) and the warp (%s) must be on the same device" % (theta.device, self.basis.device))
        if torch.is_tensor(t):
            if t.numel() not in (1, theta.shape[0]):
                raise ValueError("t must be a number or have one value per batch element, got %s" % (tuple(t.shape),))
            if not torch.isfinite(t).all():
                raise ValueError("t must be finite")
        elif t is not None and not math.isfinite(t):
            raise ValueError("t must be finite")


class NumericCPAWarp(CPAWarp):
    """The fields of `CPAWarp`, integrated numerically with `n_steps` fixed steps of `method`
    ("rk4" or "euler") instead of in closed form.

    It stands for the warps defined as the numerical solution of an ODE. Its cost grows with
    `n_steps`, `inverse` is only approximately the inverse, and the map is increasing only if the
    steps are small enough for the field.
    """

    def __init__(self, n_cells, n_steps=50, method="rk4", **kwargs):
        super().__init__(n_cells, **kwargs)
        if method not in ("rk4", "euler"):
            raise ValueError("method must be 'rk4' or 'euler', got %r" % (method,))
        if int(n_steps) < 1:
            raise ValueError("n_steps must be at least 1")
        self.n_steps = int(n_steps)
        self.method = method

    def extra_repr(self):
        return super().extra_repr() + ", n_steps=%d, method=%s" % (self.n_steps, self.method)

    def _flow(self, x, theta, t, log_derivative):
        self._check(x, theta, t)
        return F.cpa_flow_numeric(x, self.vertex_velocities(theta), t, *self.domain, n_steps=self.n_steps, method=self.method, log_derivative=log_derivative)


def _cumulative(logits, floor, xmin, xmax):
    """Increasing knots from xmin to xmax, both exact: the steps are softmax(logits), each kept
    above `floor` times the average step."""
    n = logits.shape[1]
    steps = floor / n + (1 - floor) * torch.softmax(logits, dim=1)
    inner = xmin + (xmax - xmin) * steps.cumsum(1)[:, :-1]
    return torch.cat([torch.full_like(steps[:, :1], xmin), inner, torch.full_like(steps[:, :1], xmax)], 1)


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
        return _cumulative(params, self.min_slope, *self.domain)

    def forward_with_log_derivative(self, x, params):
        self._check_inputs(x, params)
        return F.piecewise_linear(x, self.knot_values(params), *self.domain)

    def inverse_with_log_derivative(self, y, params):
        self._check_inputs(y, params)
        return F.piecewise_linear(y, self.knot_values(params), *self.domain, inverse=True)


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
        X = _cumulative(params[:, :K], self.min_bin, *self.domain)
        Y = _cumulative(params[:, K : 2 * K], self.min_bin, *self.domain)
        D = self.min_derivative + torch.nn.functional.softplus(params[:, 2 * K :] + self._offset)
        if not self.free_ends:
            one = torch.ones_like(D[:, :1])
            D = torch.cat([one, D, one], 1)
        return X, Y, D

    def forward_with_log_derivative(self, x, params):
        self._check_inputs(x, params)
        return F.rational_quadratic(x, *self.knots(params))

    def inverse_with_log_derivative(self, y, params):
        self._check_inputs(y, params)
        return F.rational_quadratic(y, *self.knots(params), inverse=True)
