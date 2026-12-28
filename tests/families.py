"""The families of warps that the tests run on, and the parameters they are tried with."""
import numpy as np
import torch

from diffwarp import ComposedWarp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, QuadraticWarp, RationalQuadraticWarp

UNEQUAL = (0.0, 0.03, 0.2, 0.25, 0.6, 0.61, 0.9, 1.0)  # seven cells, the widest 35 times the narrowest

FAMILIES = {
    "cpa": lambda **kw: CPAWarp(8, **kw),
    "numeric_rk4": lambda **kw: NumericCPAWarp(8, n_steps=40, **kw),
    "numeric_euler": lambda **kw: NumericCPAWarp(8, n_steps=200, method="euler", **kw),
    "piecewise_linear": lambda **kw: PiecewiseLinearWarp(8, **kw),
    "rational_quadratic": lambda **kw: RationalQuadraticWarp(5, **kw),
    "rational_quadratic_fixed_ends": lambda **kw: RationalQuadraticWarp(5, free_ends=False, **kw),
    "cpa_unequal_cells": lambda **kw: CPAWarp(vertices=UNEQUAL, **kw),
    "numeric_unequal_cells": lambda **kw: NumericCPAWarp(vertices=UNEQUAL, n_steps=40, **kw),
    "cpa_closed_form_gradient": lambda **kw: CPAWarp(8, gradient="closed_form", **kw),
    "cpa_closed_form_gradient_unequal_cells": lambda **kw: CPAWarp(vertices=UNEQUAL, gradient="closed_form", block_size=5, **kw),
    "cpa_kernel": lambda **kw: CPAWarp(8, gradient="kernel", **kw),
    "cpa_kernel_unequal_cells": lambda **kw: CPAWarp(vertices=UNEQUAL, gradient="kernel", **kw),
    "quadratic": lambda **kw: QuadraticWarp(8, **kw),
    "quadratic_nodal": lambda **kw: QuadraticWarp(8, basis="nodal", **kw),
    "composed": lambda **kw: ComposedWarp([RationalQuadraticWarp(3, **kw), CPAWarp(5, **kw), PiecewiseLinearWarp(4, **kw)]),
}

# How well inverse() undoes forward(): to rounding in the families with a closed-form inverse, to
# the truncation error of the integrator in the numerical ones (measured: 7e-5 with 40 steps of
# Runge-Kutta 4 and 5e-2 with 200 steps of Euler, for these parameters)
INVERSE_TOLERANCE = {"numeric_rk4": 2e-4, "numeric_euler": 6e-2, "numeric_unequal_cells": 2e-2}


def kernel_missing():
    """Why gradient="kernel" cannot be used here (no compiler, no ninja), or None if it can.
    The first call compiles the C++ kernel if it is not compiled yet."""
    from diffwarp import _kernels

    try:
        _kernels.module(torch.device("cpu"))
    except RuntimeError as error:
        return str(error.__cause__ or error).strip().splitlines()[-1]
    return None


def random_params(warp, n_batch=3, seed=11, dtype=torch.float64):
    """[n_batch, n_params], or with the leading dimensions of the tuple `n_batch`."""
    lead = (n_batch,) if isinstance(n_batch, int) else tuple(n_batch)
    return torch.tensor(0.5 * np.random.default_rng(seed).normal(size=(*lead, warp.n_params)), dtype=dtype)
