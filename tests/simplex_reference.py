"""Independent reference for the flow on triangles and tetrahedra and its log-determinant, in
NumPy and SciPy.

It shares with the library only the mesh (vertices and cells of `simplex_mesh`) and the map from
parameters to vertex velocities. Each point is integrated with SciPy's DOP853 inside one simplex
at a time, where the field is x' = A_c x + b_c, and the solver's own root finder stops it where
one of the barycentric coordinates of that simplex reaches zero. The next simplex is found by
trying all of them, not with the library's neighbour table or `_locate`. A_c and b_c are solved
from the vertex positions and velocities, not taken from the library's tables. The
log-determinant of the flow is the sum over the visited simplices of tr(A_c) times the time
spent in c.

`tests/test_simplex_logdet_exact.py` uses it as the exact flow in space, and checks it against
`triangle_flow` (exact) in the plane. On a 2 x 2 x 2 mesh it traces 60 points and their central
differences for 27 parameters in about a second.
"""
import math

import numpy as np
import torch
from scipy.integrate import solve_ivp

from diffwarp.simplex import simplex_mesh


class Mesh:
    """Vertices, cells and barycentric coordinates of `simplex_mesh(n_cells)` in NumPy."""

    def __init__(self, n_cells):
        mesh = simplex_mesh(tuple(n_cells), torch.float64)
        self.d = d = len(n_cells)
        self.vertices = mesh.vertices.numpy().copy()
        self.cells = mesh.cells.numpy().copy()
        corners = self.vertices[self.cells]  # [C, d+1, d]
        self.system = np.concatenate([corners, np.ones((len(corners), d + 1, 1))], -1)  # rows (x_k, 1)
        inverse = np.linalg.inv(self.system)  # lam = (x, 1) @ inverse
        self.bary_w, self.bary_c = inverse[:, :d, :], inverse[:, d, :]
        self.volumes = np.abs(np.linalg.det(self.system)) / math.factorial(d)
        # A face whose vertices share a coordinate 0 or 1 lies on the border, which no trajectory
        # crosses (the normal velocity vanishes there): not a stopping event.
        self.border_face = np.zeros((len(corners), d + 1), bool)
        for f in range(d + 1):
            others = np.delete(corners, f, axis=1)
            for k in range(d):
                column = others[:, :, k]
                self.border_face[:, f] |= np.all(np.isclose(column, 0.0), 1) | np.all(np.isclose(column, 1.0), 1)

    def bary(self, x):
        """[C, d+1] barycentric coordinates of the point x in every simplex."""
        return x @ self.bary_w + self.bary_c

    def affine(self, V):
        """A [C, d, d] and b [C, d] with v(x) = A_c x + b_c in simplex c, from velocities V [n_vertices, d]."""
        solution = np.linalg.solve(self.system, V[self.cells])  # rows: A^T (d of them), then b
        return np.transpose(solution[:, : self.d, :], (0, 2, 1)), solution[:, self.d, :]

    def locate(self, x, direction=None, delta=1e-9):
        """The simplex that holds x, or x + delta * direction / |direction|, by trying them all."""
        if direction is not None and np.linalg.norm(direction) > 0:
            x = x + delta * direction / np.linalg.norm(direction)
        return int(np.argmax(self.bary(x).min(1)))

    def clipped_fractions(self, xa, xb):
        """[C] length fraction of the straight segment [xa, xb] inside each simplex, by clipping the
        segment against every simplex (lam(s) = lam(xa) + s (lam(xb) - lam(xa)) >= 0)."""
        la, lb = self.bary(xa), self.bary(xb)
        dl = lb - la
        with np.errstate(divide="ignore", invalid="ignore"):
            s0 = -la / dl
        lo = np.where(dl > 0, s0, 0.0).max(1).clip(min=0.0)
        hi = np.where(dl < 0, s0, 1.0).min(1).clip(max=1.0)
        hi = np.where(((dl == 0) & (la < 0)).any(1), -1.0, hi)  # parallel to a face, outside it
        return np.clip(hi - lo, 0.0, None)


def trace(mesh, A, b, x0, t, tol=1e-13, max_visits=10000):
    """(x(t), log-determinant) of the exact flow from x0 for a time t, which may be negative."""
    sign = 1.0 if t >= 0 else -1.0
    A, b = sign * A, sign * b
    x = np.array(x0, dtype=float)
    left = abs(t)
    c = mesh.locate(x)
    c = mesh.locate(x, A[c] @ x + b[c])
    log_det = 0.0
    for _ in range(max_visits):
        if left <= 0:
            return x, log_det
        Ac, bc, w, w0 = A[c], b[c], mesh.bary_w[c], mesh.bary_c[c]
        events = []
        for f in range(mesh.d + 1):
            if mesh.border_face[c, f]:
                continue

            def event(_, y, f=f):
                return y @ w[:, f] + w0[f]

            event.terminal, event.direction = True, -1
            events.append(event)
        solution = solve_ivp(lambda _, y: Ac @ y + bc, (0.0, left), x, method="DOP853", rtol=tol, atol=tol, events=events)
        spent, x = solution.t[-1], solution.y[:, -1]
        log_det += np.trace(Ac) * spent  # the sign of the time is in A
        left -= spent
        if solution.status != 1:  # reached the end of the time
            return x, log_det
        velocity = Ac @ x + bc
        unit = velocity / max(np.linalg.norm(velocity), 1e-300)
        following = mesh.locate(x, velocity)
        if spent < 1e-13:  # a visit of no length: on an edge or a vertex
            x = x + 1e-11 * unit
            following = mesh.locate(x, velocity, delta=1e-8)
        if following == c:  # grazing, or rounding
            x = x + 1e-12 * unit
            following = mesh.locate(x, velocity, delta=1e-7)
        c = following
    raise RuntimeError("too many simplices visited")


def exact_flow(n_cells, V, points, t, mesh=None):
    """(x(t) [N, d], log-determinant [N]) of the exact flow for vertex velocities V [n_vertices, d]."""
    mesh = Mesh(n_cells) if mesh is None else mesh
    A, b = mesh.affine(np.asarray(V, dtype=float))
    out = [trace(mesh, A, b, p, t) for p in np.asarray(points, dtype=float)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def exact_gradient(n_cells, warp, theta, points, t, eps=1e-6, mesh=None):
    """[N, n_params] derivative of each point's exact log-determinant with respect to the parameters
    theta [n_params] of `warp`, by central differences of `exact_flow`."""
    mesh = Mesh(n_cells) if mesh is None else mesh
    theta = np.asarray(theta, dtype=float)
    gradient = np.zeros((len(points), len(theta)))
    for i in range(len(theta)):
        step = np.zeros_like(theta)
        step[i] = eps
        up = warp.velocities(torch.tensor(theta + step)[None])[0].numpy()
        down = warp.velocities(torch.tensor(theta - step)[None])[0].numpy()
        gradient[:, i] = (exact_flow(n_cells, up, points, t, mesh)[1] - exact_flow(n_cells, down, points, t, mesh)[1]) / (2 * eps)
    return gradient
