"""Independent reference: the flow by a general-purpose ODE solver, in NumPy and SciPy.

Shares no code and no formula with the library: each point is integrated numerically inside one
cell at a time, and the solver's own root finder locates the instant it reaches a vertex, where
the integration restarts. Integrating straight through the vertices is not accurate enough: the
field has a kink there and the step-size control of the solver assumes it is smooth.

The field is given by its vertex values; the first and last cells extend beyond the interval.
"""
import numpy as np
from scipy.integrate import solve_ivp


def velocity(x, verts, V):
    nc = len(verts) - 1
    c = np.clip(np.searchsorted(verts, x, side="right") - 1, 0, nc - 1)
    return V[c] + (V[c + 1] - V[c]) / (verts[c + 1] - verts[c]) * (x - verts[c])


def _flow_point(x, verts, V, t):
    nc = len(verts) - 1
    remaining = float(t)
    for _ in range(8 * nc + 16):
        v = float(velocity(np.array([x]), verts, V)[0])
        if remaining == 0 or v == 0:
            return x
        moving_right = (v > 0) == (remaining > 0)
        # The cell the point is about to travel through: on a vertex, the one ahead
        c = int(np.clip(np.searchsorted(verts, x, side="right" if moving_right else "left") - 1, 0, nc - 1))
        slope = (V[c + 1] - V[c]) / (verts[c + 1] - verts[c])
        k = c + 1 if moving_right else c
        has_vertex_ahead = 0 < k < nc
        events = None
        if has_vertex_ahead:
            events = lambda s, y, target=verts[k]: y[0] - target  # noqa: E731
            events.terminal = True
        solution = solve_ivp(lambda s, y: V[c] + slope * (y - verts[c]), (0.0, remaining), [x], method="DOP853", rtol=1e-13, atol=1e-15, events=events)
        assert solution.success, solution.message
        if solution.status == 1:  # reached the vertex before the time ran out
            remaining -= float(solution.t_events[0][0])
            x = float(verts[k])
        else:
            return float(solution.y[0, -1])
    raise RuntimeError("the reference did not finish")


def flow(x, verts, V, t):
    verts, V = np.asarray(verts, dtype=np.float64), np.asarray(V, dtype=np.float64)
    return np.array([_flow_point(float(p), verts, V, t) for p in np.asarray(x, dtype=np.float64)])
