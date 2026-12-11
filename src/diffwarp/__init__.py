"""diffwarp: differentiable increasing maps of an interval ("warps") in PyTorch.

Several families share one interface (`Warp`): the flow of continuous piecewise-affine velocity
fields integrated in closed form (`CPAWarp`) or numerically (`NumericCPAWarp`), piecewise-linear
maps (`PiecewiseLinearWarp`) and rational-quadratic splines (`RationalQuadraticWarp`). All of them
are plain tensor operations: no compiled extension, gradients by autograd, any device.

`losses` has what joint alignment minimises with them: the within-class variance and its
regularisers, the inverse consistency of ICAE and an elastic variance.

`BoxWarp` builds, from the closed-form flow, bijections of a box in two or three dimensions with
an exact inverse and an exact Jacobian determinant. `TriangleWarp` follows exactly, from triangle
to triangle, the flow of a field that is affine on each triangle of a mesh of a rectangle.
"""
from . import box, functional, losses, triangle
from .basis import basis_from_affine, nodal_basis, step_basis
from .box import BoxWarp
from .triangle import TriangleWarp
from .warps import ComposedWarp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, Warp

__version__ = "0.0.1"
__all__ = [
    "BoxWarp",
    "CPAWarp",
    "ComposedWarp",
    "NumericCPAWarp",
    "PiecewiseLinearWarp",
    "RationalQuadraticWarp",
    "TriangleWarp",
    "Warp",
    "basis_from_affine",
    "box",
    "functional",
    "losses",
    "nodal_basis",
    "step_basis",
    "triangle",
]
