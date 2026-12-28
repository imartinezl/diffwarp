"""diffwarp: differentiable increasing maps of an interval ("warps") in PyTorch.

Several families share one interface (`Warp`): the flow of continuous piecewise-affine velocity
fields integrated in closed form (`CPAWarp`) or numerically (`NumericCPAWarp`), piecewise-linear
maps (`PiecewiseLinearWarp`) and rational-quadratic splines (`RationalQuadraticWarp`).
`QuadraticWarp` is the flow of a C1 field, a quadratic B-spline, also in closed form. All of them
are plain tensor operations: no compiled extension, gradients by autograd, any device. One
option of `CPAWarp` and of `SimplexWarp` is not: `gradient="kernel"`, which compiles a kernel the
first time it is used.

`losses` has what joint alignment minimises with them: the within-class variance and its
regularisers, the inverse consistency of ICAE and an elastic variance.

`BoxWarp` builds, from the closed-form flow, bijections of a box in two or three dimensions with
an exact inverse and an exact Jacobian determinant. `TriangleWarp` follows exactly, from triangle
to triangle, the flow of a field that is affine on each triangle of a mesh of a rectangle.
`SimplexWarp` integrates such a field, on triangles or on tetrahedra, with the fixed steps of
libcpab and FG-CPAB.
"""
from . import box, functional, losses, quadratic, simplex, triangle
from .basis import basis_from_affine, nodal_basis, step_basis
from .box import BoxWarp
from .quadratic import QuadraticWarp
from .simplex import SimplexWarp
from .triangle import TriangleWarp
from .warps import ComposedWarp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, Warp

__version__ = "0.0.1"
__all__ = [
    "BoxWarp",
    "CPAWarp",
    "ComposedWarp",
    "NumericCPAWarp",
    "PiecewiseLinearWarp",
    "QuadraticWarp",
    "RationalQuadraticWarp",
    "SimplexWarp",
    "TriangleWarp",
    "Warp",
    "basis_from_affine",
    "box",
    "functional",
    "losses",
    "nodal_basis",
    "quadratic",
    "simplex",
    "step_basis",
    "triangle",
]
