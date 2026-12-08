"""Cells of different widths: the flow of a field given at any increasing vertices."""
import numpy as np
import pytest
import torch

import reference
from cases import CASES, GRID, TIMES, field, t64
from diffwarp import CPAWarp, NumericCPAWarp, nodal_basis, step_basis
from diffwarp import functional as F
from families import UNEQUAL, random_params


def unequal_vertices(n_cells, xmin=0.0, xmax=1.0, seed=51):
    """Vertices with widths spread over two orders of magnitude."""
    widths = np.exp(np.random.default_rng(seed + n_cells).uniform(np.log(0.02), np.log(2.0), size=n_cells))
    verts = xmin + (xmax - xmin) * np.concatenate([[0.0], np.cumsum(widths) / widths.sum()])
    verts[-1] = xmax
    return verts


def on(verts, V):
    """The field V, scaled down so that its steepest cell on these vertices is as steep as its
    steepest one on cells of equal width: narrow cells would otherwise turn the fields of
    cases.CASES into expansions that the precision cannot hold."""
    steepest = np.abs(np.diff(V) / np.diff(verts)).max()
    equal = np.abs(np.diff(V)).max() * (len(V) - 1) / (verts[-1] - verts[0])
    return V if steepest <= equal else V * (equal / steepest)


@pytest.fixture
def uneven(case):
    """(name, vertices, vertex velocities) for every field of cases.CASES, on uneven cells."""
    name, V = case
    verts = unequal_vertices(len(V) - 1)
    return name, verts, on(verts, V)


def flow(V, verts, x, t=1.0, **kwargs):
    return F.cpa_flow(t64(x), field(V), t, vertices=t64(verts), **kwargs)[0].numpy()


@pytest.mark.parametrize("time", TIMES)
def test_matches_an_independent_ode_solver(uneven, time):
    name, verts, V = uneven
    some = verts[np.unique(np.linspace(0, len(verts) - 1, 12).round().astype(int))]
    x = np.sort(np.concatenate([GRID[::3], some, [-0.15, 1.2]]))
    expected = reference.flow(x, verts, V, time)
    np.testing.assert_allclose(flow(V, verts, x, time), expected, rtol=1e-10, atol=1e-11)


def test_velocity_matches_the_reference(uneven):
    name, verts, V = uneven
    x = np.sort(np.concatenate([GRID, verts, [-0.15, 1.2]]))
    got = F.cpa_velocity(t64(x), field(V), vertices=t64(verts))[0].numpy()
    np.testing.assert_allclose(got, reference.velocity(x, verts, V), rtol=0, atol=1e-13)
    np.testing.assert_array_equal(F.cpa_velocity(t64(verts), field(V), vertices=t64(verts))[0].numpy(), V)  # exact on the vertices


def test_equal_widths_given_as_vertices_are_the_default(case):
    name, V = case
    verts = torch.linspace(-1.0, 3.0, len(V), dtype=torch.float64)
    x = t64(-1.0 + 4.0 * GRID)
    for time in (1.0, -0.6):
        y, log_derivative = F.cpa_flow(x, field(V), time, -1.0, 3.0, log_derivative=True)
        again, log_again = F.cpa_flow(x, field(V), time, log_derivative=True, vertices=verts)
        np.testing.assert_allclose(again.numpy(), y.numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(log_again.numpy(), log_derivative.numpy(), rtol=0, atol=1e-11)


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_splitting_a_cell_does_not_change_the_flow(case, time):
    # A vertex added inside a cell, with the velocity the field has there, leaves the field as it
    # was: the flow on the finer, uneven cells must be the flow on the cells of equal width
    name, V = case
    nc = len(V) - 1
    coarse = np.linspace(0.0, 1.0, nc + 1)
    extra = np.random.default_rng(52).uniform(0, 1, size=2 * nc + 3)
    fine = np.unique(np.concatenate([coarse, extra]))
    V_fine = np.interp(fine, coarse, V)
    x = t64(GRID)
    y, log_derivative = F.cpa_flow(x, field(V), time, log_derivative=True)
    again, log_again = F.cpa_flow(x, field(V_fine), time, log_derivative=True, vertices=t64(fine))
    np.testing.assert_allclose(again.numpy(), y.numpy(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(log_again.numpy(), log_derivative.numpy(), rtol=0, atol=1e-9)


def test_an_affine_change_of_coordinates_carries_the_flow(uneven):
    # With vertices a X + b and velocities a V, the flow is the one on X carried by x -> a x + b
    name, verts, V = uneven
    a, b = 2.5, -4.0
    y, log_derivative = F.cpa_flow(t64(GRID), field(V), 0.7, log_derivative=True, vertices=t64(verts))
    carried, log_carried = F.cpa_flow(t64(a * GRID + b), field(a * V), 0.7, log_derivative=True, vertices=t64(a * verts + b))
    np.testing.assert_allclose(carried.numpy(), a * y.numpy() + b, rtol=0, atol=1e-11)
    np.testing.assert_allclose(log_carried.numpy(), log_derivative.numpy(), rtol=0, atol=1e-10)


@pytest.mark.parametrize("s,t", [(0.3, 0.5), (0.7, -0.2), (-0.4, -0.9)])
def test_times_add_up(uneven, s, t):
    name, verts, V = uneven
    np.testing.assert_allclose(flow(V, verts, flow(V, verts, GRID, s), t), flow(V, verts, GRID, s + t), rtol=1e-9, atol=1e-9)


def test_negative_time_is_the_inverse(uneven):
    name, verts, V = uneven
    np.testing.assert_allclose(flow(V, verts, flow(V, verts, GRID, 0.2), -0.2), GRID, rtol=0, atol=1e-9)


@pytest.mark.parametrize("time", [1.0, -0.6, 7.0])
def test_is_increasing_and_keeps_fixed_ends(case, time):
    name, V = case
    verts = unequal_vertices(len(V) - 1, -3.0, 2.0)
    V = on(verts, V)
    x = np.unique(np.concatenate([np.linspace(-3, 2, 2001), verts]))
    y = flow(V, verts, x, time)
    assert (np.diff(y) >= -1e-14).all()
    if V[0] == 0 and V[-1] == 0:
        assert y[0] == -3 and y[-1] == 2 and (y >= -3).all() and (y <= 2).all()  # exactly


def test_one_set_of_vertices_per_batch_element():
    rng = np.random.default_rng(53)
    verts = np.stack([unequal_vertices(6, seed=s) for s in (1, 2, 3)])
    V = t64(np.stack([on(v, 0.3 * rng.normal(size=7)) for v in verts]))
    verts = t64(verts)
    x = t64(np.sort(rng.uniform(0, 1, size=(3, 25)), axis=1))
    times = t64([0.8, -0.5, 1.5])
    y, log_derivative = F.cpa_flow(x, V, times, log_derivative=True, vertices=verts)
    velocity = F.cpa_velocity(x, V, vertices=verts)
    numeric = F.cpa_flow_numeric(x, V, times, n_steps=400, vertices=verts)
    for b in range(3):
        one, log_one = F.cpa_flow(x[b : b + 1], V[b : b + 1], float(times[b]), log_derivative=True, vertices=verts[b])
        np.testing.assert_allclose(y[b].numpy(), one[0].numpy(), rtol=0, atol=1e-14)
        np.testing.assert_allclose(log_derivative[b].numpy(), log_one[0].numpy(), rtol=0, atol=1e-13)
        np.testing.assert_allclose(velocity[b].numpy(), F.cpa_velocity(x[b : b + 1], V[b : b + 1], vertices=verts[b])[0].numpy(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(numeric.numpy(), y.numpy(), rtol=0, atol=1e-6)
    shared = F.cpa_flow(x[0], V, times, vertices=verts)  # one grid of points for the three
    np.testing.assert_allclose(shared[1].numpy(), F.cpa_flow(x[:1], V[1:2], float(times[1]), vertices=verts[1])[0].numpy(), rtol=0, atol=1e-14)


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_log_derivative_is_the_log_of_the_derivative(uneven, time):
    name, verts, V = uneven
    verts = t64(verts)
    x = t64(GRID).requires_grad_()
    y, log_derivative = F.cpa_flow(x, field(V), time, log_derivative=True, vertices=verts)
    (dy_dx,) = torch.autograd.grad(y.sum(), x)
    # Compared as derivatives: under a contraction beyond the precision, the one from autograd
    # is rounding noise around zero, and the log-derivative is still exact
    np.testing.assert_allclose(log_derivative.detach().exp().numpy()[0], dy_dx.numpy(), rtol=1e-9, atol=1e-13)


def points_off(verts, n_points=10, margin=1e-3, seed=54):
    """Points that stay clear of the vertices: derivatives jump there."""
    x = np.sort(np.random.default_rng(seed).uniform(0.01, 0.99, size=400))
    return t64(x[np.abs(x[:, None] - np.asarray(verts)[None, :]).min(1) > margin][:: 400 // n_points][:n_points])


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_gradcheck_in_points_field_and_vertices(uneven, time):
    name, verts, V = uneven
    if name == "many_cells":
        pytest.skip("too many inputs for finite differences; covered with fewer cells")
    inputs = (points_off(verts).requires_grad_(), field(V).requires_grad_(), t64(verts).requires_grad_())
    assert torch.autograd.gradcheck(lambda x, V, verts: F.cpa_flow(x, V, time, vertices=verts), inputs, eps=1e-7, atol=1e-5, rtol=1e-4)
    with_log = lambda x, V, verts: F.cpa_flow(x, V, time, log_derivative=True, vertices=verts)[1]  # noqa: E731
    assert torch.autograd.gradcheck(with_log, inputs, eps=1e-7, atol=1e-5, rtol=1e-4)


def test_gradcheck_with_vertices_per_batch_element():
    rng = np.random.default_rng(55)
    verts = np.stack([unequal_vertices(4, seed=s) for s in (4, 5)])
    x = torch.stack([points_off(verts.ravel(), 6, seed=s) for s in (6, 7)]).requires_grad_()
    V = t64(np.stack([on(v, rng.normal(size=5)) for v in verts])).requires_grad_()
    assert torch.autograd.gradcheck(lambda x, V, verts: F.cpa_flow(x, V, 0.8, vertices=verts), (x, V, t64(verts).requires_grad_()), eps=1e-7, atol=1e-5, rtol=1e-4)


def test_numerical_integration_takes_vertices(uneven):
    name, verts, V = uneven
    verts = t64(verts)
    exact, log_exact = F.cpa_flow(t64(GRID), field(V), 0.5, log_derivative=True, vertices=verts)
    numeric, log_numeric = F.cpa_flow_numeric(t64(GRID), field(V), 0.5, n_steps=2000, log_derivative=True, vertices=verts)
    np.testing.assert_allclose(numeric.numpy(), exact.numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(log_numeric.numpy(), log_exact.numpy(), rtol=0, atol=1e-2)


def test_float32_is_close_to_float64():
    rng = np.random.default_rng(56)
    verts = unequal_vertices(8)
    V = np.stack([on(verts, v) for v in rng.normal(size=(4, 9))])
    x = np.linspace(0, 1, 300)
    y64 = F.cpa_flow(t64(x), t64(V), vertices=t64(verts))
    y32 = F.cpa_flow(torch.tensor(x, dtype=torch.float32), torch.tensor(V, dtype=torch.float32), vertices=torch.tensor(verts, dtype=torch.float32))
    assert y32.dtype == torch.float32
    np.testing.assert_allclose(y32.double().numpy(), y64.numpy(), rtol=0, atol=2e-5)


# ---------------------------------------------------------------- increasing_knots, step_basis


def test_increasing_knots():
    logits = t64(np.random.default_rng(57).normal(size=(2, 3, 6)))
    knots = F.increasing_knots(logits, -1.0, 3.0)
    assert knots.shape == (2, 3, 7)
    assert (knots[..., 0] == -1).all() and (knots[..., -1] == 3).all() and (knots.diff(dim=-1) > 0).all()
    np.testing.assert_allclose(knots.diff(dim=-1).numpy(), 4 * torch.softmax(logits, -1).numpy(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(F.increasing_knots(torch.zeros(4, dtype=torch.float64)).numpy(), np.linspace(0, 1, 5), rtol=0, atol=1e-15)
    # No step is below min_step times the average one, however uneven the logits
    floored = F.increasing_knots(t64([0.0, 60.0, -60.0, 5.0]), min_step=0.1)
    assert floored.diff().min() >= 0.1 / 4 - 1e-15 and floored[0] == 0 and floored[-1] == 1


def test_step_basis_with_vertices():
    verts = t64(unequal_vertices(6, -2.0, 5.0))
    basis = step_basis(6, vertices=verts)
    assert basis.shape == (7, 5) and basis.dtype == torch.float64
    assert (basis[0] == 0).all() and (basis[-1] == 0).all()  # exactly: the ends do not move
    # Column j: a step at vertex j minus a ramp that is linear in the coordinate, times the
    # width of the cell that the step climbs, in units of the average width
    ramp = (verts - verts[0]) / 7.0
    widths = verts.diff() / (7.0 / 6)
    for j in range(1, 6):
        expected = widths[j - 1] * ((torch.arange(7) >= j).double() - ramp)
        np.testing.assert_allclose(basis[:, j - 1].numpy(), expected.numpy(), rtol=0, atol=1e-15)
    # So that one parameter gives every cell the slope it gives on cells of equal width
    slopes = (basis.diff(dim=0) / verts.diff()[:, None])[torch.arange(5), torch.arange(5)]
    equal_slopes = step_basis(6, dtype=torch.float64).diff(dim=0)[torch.arange(5), torch.arange(5)] / (7.0 / 6)
    np.testing.assert_allclose((slopes - equal_slopes).numpy(), (1 / 7.0 * (1 - widths[:5])).numpy(), rtol=0, atol=1e-13)
    equal = torch.linspace(0, 1, 7, dtype=torch.float64)
    np.testing.assert_allclose(step_basis(6, vertices=equal).numpy(), step_basis(6, dtype=torch.float64).numpy(), rtol=0, atol=1e-15)
    several = torch.stack([verts, equal * 7 - 2])
    stacked = step_basis(6, vertices=several)
    assert stacked.shape == (2, 7, 5)
    np.testing.assert_array_equal(stacked[0].numpy(), basis.numpy())
    # Free ends: a translation, and steps as high as their cells are wide
    free = step_basis(6, zero_boundary=False, vertices=verts)
    assert free.shape == (7, 7) and (free[:, 0] == 1).all()
    np.testing.assert_allclose(free[:, 1:].numpy(), (step_basis(6, zero_boundary=False, dtype=torch.float64)[:, 1:] * widths).numpy(), rtol=0, atol=1e-15)
    np.testing.assert_allclose(step_basis(6, zero_boundary=False, vertices=equal).numpy(), step_basis(6, zero_boundary=False, dtype=torch.float64).numpy(), rtol=0, atol=1e-15)
    assert step_basis(6, zero_boundary=False, vertices=several).shape == (2, 7, 7)


# ---------------------------------------------------------------- CPAWarp with vertices


def test_warp_with_vertices():
    warp = CPAWarp(vertices=UNEQUAL)
    assert warp.n_cells == 7 and warp.n_params == 6 and warp.domain == (0.0, 1.0) and warp.vertices == UNEQUAL
    assert "cells of different widths" in repr(warp) and "different widths" not in repr(CPAWarp(7))
    assert list(warp.state_dict()) == [] and warp.basis is None  # no state: the vertices are part of the definition
    theta = random_params(warp)
    verts = t64(UNEQUAL)
    np.testing.assert_array_equal(warp.vertex_coordinates(torch.float64).numpy(), verts.numpy())
    V = warp.vertex_velocities(theta)
    np.testing.assert_allclose(V.numpy(), (theta @ step_basis(7, vertices=verts).T).numpy(), rtol=0, atol=1e-15)
    assert (V[:, 0] == 0).all() and (V[:, -1] == 0).all()
    x = t64(GRID)
    y, log_derivative = warp.forward_with_log_derivative(x, theta, t=0.7)
    expected, log_expected = F.cpa_flow(x, V, 0.7, log_derivative=True, vertices=verts)
    np.testing.assert_array_equal(y.numpy(), expected.numpy())
    np.testing.assert_array_equal(log_derivative.numpy(), log_expected.numpy())
    np.testing.assert_array_equal(warp.velocity(x, theta).numpy(), F.cpa_velocity(x, V, vertices=verts).numpy())
    # It is not the warp with cells of equal width
    assert (CPAWarp(7)(x, theta, t=0.7) - y).abs().max() > 1e-3
    # Given as a tensor, with the number of cells, in float32
    again = CPAWarp(7, vertices=torch.tensor(UNEQUAL, dtype=torch.float64))
    np.testing.assert_array_equal(again(x, theta, t=0.7).numpy(), y.numpy())
    y32 = warp(x.float(), theta.float(), t=0.7)
    assert y32.dtype == torch.float32
    np.testing.assert_allclose(y32.double().numpy(), y.numpy(), rtol=0, atol=2e-5)


def test_warp_with_vertices_on_another_domain_and_basis():
    verts = unequal_vertices(5, -1.0, 2.0)
    warp = CPAWarp(vertices=verts, basis=nodal_basis(5, zero_boundary=False, dtype=torch.float64))
    assert warp.domain == (-1.0, 2.0) and warp.n_params == 6 and not warp.zero_boundary
    theta = random_params(warp)
    np.testing.assert_array_equal(warp.vertex_velocities(theta).numpy(), theta.numpy())
    x = warp.grid(40, torch.float64)
    np.testing.assert_array_equal(warp(x, theta).numpy(), F.cpa_flow(x, theta, vertices=t64(verts)).numpy())
    np.testing.assert_allclose(warp.inverse(warp(x, theta), theta).numpy(), x.repeat(3, 1).numpy(), rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "arguments,error,match",
    [
        (dict(), TypeError, "n_cells or vertices"),
        (dict(vertices=[0.0, 0.5, 0.4, 1.0]), ValueError, "increasing"),
        (dict(vertices=[0.0, 0.5, 0.5, 1.0]), ValueError, "increasing"),
        (dict(vertices=[0.0]), ValueError, "at least two"),
        (dict(vertices=[0.0, float("nan"), 1.0]), ValueError, "increasing"),
        (dict(vertices=[0.0, 0.3, 1.0], domain=(0.0, 2.0)), ValueError, "first and last of the vertices"),
        (dict(n_cells=3, vertices=[0.0, 0.3, 1.0]), ValueError, "make 2 cells"),
        (dict(vertices=[0.0, 1.0]), ValueError, "at least 2 with zero_boundary"),
    ],
)
def test_bad_vertices_are_refused(arguments, error, match):
    with pytest.raises(error, match=match):
        CPAWarp(**arguments)


@pytest.mark.parametrize("build", [CPAWarp, lambda *a, **kw: NumericCPAWarp(*a, n_steps=30, **kw)])
def test_vertices_given_on_the_call(build):
    warp = build(7)
    theta = random_params(warp)
    x = t64(GRID)
    verts = t64(UNEQUAL)
    fixed = build(vertices=UNEQUAL)
    for call in ("forward", "inverse", "forward_with_log_derivative", "inverse_with_log_derivative", "velocity"):
        got, expected = getattr(warp, call)(x, theta, vertices=verts), getattr(fixed, call)(x, theta)
        for a, b in zip(got, expected) if isinstance(got, tuple) else [(got, expected)]:
            np.testing.assert_array_equal(a.numpy(), b.numpy())
    # They replace the ones of the warp
    equal = torch.linspace(0, 1, 8, dtype=torch.float64)
    np.testing.assert_allclose(fixed(x, theta, vertices=equal).numpy(), warp(x, theta).numpy(), rtol=0, atol=1e-13)


def test_one_set_of_vertices_per_map():
    warp = CPAWarp(6)
    theta = random_params(warp, (2, 3))
    verts = F.increasing_knots(t64(np.random.default_rng(58).normal(size=(2, 3, 6))))
    x = t64(np.sort(np.random.default_rng(59).uniform(0.01, 0.99, size=(2, 3, 15)), axis=-1))
    times = t64([[0.5, -1.0, 2.0], [0.2, 1.5, -0.3]])
    y, log_derivative = warp.forward_with_log_derivative(x, theta, t=times, vertices=verts)
    assert y.shape == (2, 3, 15)
    for b in range(2):
        for c in range(3):
            one, log_one = warp.forward_with_log_derivative(x[b, c][None], theta[b, c][None], t=float(times[b, c]), vertices=verts[b, c])
            np.testing.assert_allclose(y[b, c].numpy(), one[0].numpy(), rtol=0, atol=1e-13)
            np.testing.assert_allclose(log_derivative[b, c].numpy(), log_one[0].numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(warp.inverse(y, theta, t=times, vertices=verts).numpy(), x.numpy(), rtol=0, atol=1e-10)
    V = warp.vertex_velocities(theta, verts)
    assert V.shape == (2, 3, 7) and (V[..., 0] == 0).all() and (V[..., -1] == 0).all()
    # One set per batch element, shared by its channels
    shared = warp(x, theta, vertices=verts[:, :1])
    np.testing.assert_allclose(shared[:, 2].numpy(), warp(x[:, 2], theta[:, 2], vertices=verts[:, 0]).numpy(), rtol=0, atol=1e-13)


def test_vertices_can_be_learned():
    warp = CPAWarp(5)
    theta = random_params(warp, 2)
    logits = t64(np.random.default_rng(60).normal(size=5)).requires_grad_()
    x = points_off(F.increasing_knots(logits).detach().numpy(), 8)

    def run(logits, theta):
        return warp(x, theta, vertices=F.increasing_knots(logits))

    assert torch.autograd.gradcheck(run, (logits, theta.requires_grad_()), eps=1e-7, atol=1e-5, rtol=1e-4)
    run(logits, theta).square().sum().backward()
    assert logits.grad.abs().min() > 0


@pytest.mark.parametrize(
    "vertices,error,match",
    [
        (lambda v: v.tolist(), TypeError, "must be a tensor"),
        (lambda v: v.float(), TypeError, "precision and the device"),
        (lambda v: v[:-1], ValueError, "vertices must be \\[8\\] or \\[3, 8\\]"),
        (lambda v: v.repeat(2, 1), ValueError, "vertices must be \\[8\\] or \\[3, 8\\]"),
        (lambda v: v.repeat(3, 1, 1), ValueError, "vertices must be \\[8\\] or \\[3, 8\\]"),
        (lambda v: v.flip(0), ValueError, "finite and increasing"),
        (lambda v: torch.cat([v[:3], v[2:3], v[4:]]), ValueError, "finite and increasing"),
        (lambda v: v * float("nan"), ValueError, "finite and increasing"),
        (lambda v: v * 2, ValueError, "ends of the domain"),
        (lambda v: v + 0.5, ValueError, "ends of the domain"),
    ],
)
def test_bad_vertices_on_the_call_are_refused(vertices, error, match):
    warp = CPAWarp(7)
    with pytest.raises(error, match=match):
        warp(t64(GRID), random_params(warp), vertices=vertices(t64(UNEQUAL)))
    with pytest.raises(error, match=match):
        warp.velocity(t64(GRID), random_params(warp), vertices=vertices(t64(UNEQUAL)))


def test_numerical_warp_uses_the_vertices():
    exact, numeric = CPAWarp(vertices=UNEQUAL), NumericCPAWarp(vertices=UNEQUAL, n_steps=400)
    theta = random_params(exact)
    x = t64(GRID)
    y = exact(x, theta)
    np.testing.assert_allclose(numeric(x, theta).numpy(), y.numpy(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(NumericCPAWarp(7, n_steps=400)(x, theta, vertices=t64(UNEQUAL)).numpy(), y.numpy(), rtol=0, atol=1e-6)
    assert (NumericCPAWarp(7, n_steps=400)(x, theta) - y).abs().max() > 1e-3
