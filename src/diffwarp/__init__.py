"""diffwarp: differentiable increasing maps of an interval ("warps") in PyTorch.

Several families share one interface (`Warp`): the flow of continuous piecewise-affine velocity
fields integrated in closed form (`CPAWarp`) or numerically (`NumericCPAWarp`), piecewise-linear
maps (`PiecewiseLinearWarp`) and rational-quadratic splines (`RationalQuadraticWarp`). All of them
are plain tensor operations: no compiled extension, gradients by autograd, any device.

`BoxWarp` builds, from the closed-form flow, bijections of a box in two or three dimensions with
an exact inverse and an exact Jacobian determinant.
"""
from . import box, functional
from .basis import basis_from_affine, nodal_basis, step_basis
from .box import BoxWarp
from .warps import ComposedWarp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, Warp

__version__ = "0.0.1"
__all__ = [
    "BoxWarp",
    "CPAWarp",
    "ComposedWarp",
    "NumericCPAWarp",
    "PiecewiseLinearWarp",
    "RationalQuadraticWarp",
    "Warp",
    "basis_from_affine",
    "box",
    "functional",
    "nodal_basis",
    "step_basis",
]
