"""Velocity fields used across the tests, as their values at the vertices of [0, 1]."""
import numpy as np
import torch


def _zero_ends(inner):
    return np.concatenate([[0.0], inner, [0.0]])


def _normal(seed, size):
    return np.random.default_rng(seed).normal(size=size)


# The regimes that closed forms tend to get wrong are here on purpose: cells with zero or tiny
# slope, a zero of the field exactly on a vertex, fields that are zero or constant, one or two cells.
CASES = {
    "random_zero_boundary": _zero_ends(_normal(7, 4)),  # 5 cells
    "random_free": 0.4 * _normal(8, 9),  # 8 cells, the ends move
    "steep": _zero_ends(3.0 * _normal(9, 5)),  # 6 cells
    "flat_cell": np.array([0.0, 0.5, 0.5, 0.0]),  # the middle cell has slope 0
    "constant_field": np.full(5, 0.3),
    "tiny_slope": 0.3 + 1e-9 * np.linspace(0, 1, 5),
    "tiny_negative_slope": -0.25 - 1e-12 * np.linspace(0, 1, 5),
    "zero_at_a_vertex": np.array([0.4, -0.3, 0.2, 0.0, -0.5]),
    "zero_field": np.zeros(4),
    "one_cell": np.array([0.2, -0.3]),
    "two_cells": np.array([0.3, 0.1, 0.4]),
    "many_cells": _zero_ends(0.05 * _normal(10, 199)),  # 200 cells
}

GRID = np.linspace(0.0137, 0.9871, 41)  # no point on a vertex of any case: derivatives jump there
TIMES = (1.0, 0.45, -0.6, 0.0)


def vertices(V, xmin=0.0, xmax=1.0):
    return np.linspace(xmin, xmax, len(V))


def t64(values):
    return torch.tensor(np.asarray(values, dtype=np.float64))


def field(V):
    """[1, nc + 1] float64 tensor of one field."""
    return t64(V).reshape(1, -1)
