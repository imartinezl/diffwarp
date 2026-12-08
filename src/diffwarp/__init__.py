"""diffwarp: differentiable increasing maps of an interval ("warps") in PyTorch.

Several families share one interface (`Warp`): the flow of continuous piecewise-affine velocity
fields integrated in closed form (`CPAWarp`) or numerically (`NumericCPAWarp`), piecewise-linear
maps (`PiecewiseLinearWarp`) and rational-quadratic splines (`RationalQuadraticWarp`). All of them
are plain tensor operations: no compiled extension, gradients by autograd, any device.
"""
from . import functional
from .basis import basis_from_affine, nodal_basis, step_basis
from .warps import ComposedWarp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, Warp

__version__ = "0.0.1"
__all__ = [
    "CPAWarp",
    "ComposedWarp",
    "NumericCPAWarp",
    "PiecewiseLinearWarp",
    "RationalQuadraticWarp",
    "Warp",
    "basis_from_affine",
    "functional",
    "nodal_basis",
    "step_basis",
]
