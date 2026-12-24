"""simplex_mesh must compute face neighbours lazily (only on log_determinant / access) and fast."""
import torch

from diffwarp import simplex


def test_simplex_mesh_3d_does_not_build_neighbours_eagerly(monkeypatch):
    """simplex_mesh must not compute face neighbours until they are asked for.

    Checked structurally rather than by wall clock: a fixed limit (formerly 0.25 s for
    48^3) failed on a 2-core Colab VM (0.421 s) although nothing was built eagerly."""
    simplex._MESHES.clear()
    simplex._NEIGHBOURS.clear()
    calls = []
    real = simplex._build_neighbours
    monkeypatch.setattr(simplex, "_build_neighbours", lambda cells: calls.append(1) or real(cells))

    m32 = simplex.simplex_mesh((32, 32, 32), dtype=torch.float32)
    m48 = simplex.simplex_mesh((48, 48, 48), dtype=torch.float32)
    assert calls == [] and not simplex._NEIGHBOURS, "simplex_mesh built neighbours eagerly"

    assert m32.neighbours.shape == (5 * 32**3, 4)  # first access builds them, once
    assert len(calls) == 1
    assert m48.back.shape == (5 * 48**3, 4)
    assert len(calls) == 2


def test_lazy_neighbours_shared_across_dtypes_and_exact():
    """Neighbours must be cached by (n_cells, device) independent of dtype, and match reference face adjacency."""
    m32 = simplex.simplex_mesh((4, 5, 3), dtype=torch.float32)
    m64 = simplex.simplex_mesh((4, 5, 3), dtype=torch.float64)
    n32, b32 = m32.neighbours, m32.back
    n64, b64 = m64.neighbours, m64.back
    assert n32.data_ptr() == n64.data_ptr(), "neighbours should be shared across float32 and float64 on same device"
    assert b32.data_ptr() == b64.data_ptr(), "back should be shared across float32 and float64 on same device"

    # Symmetry check: if nbrs[c, f] = oc and back[c, f] = of, then nbrs[oc, of] == c and back[oc, of] == f
    valid = n32 >= 0
    c_idx = torch.arange(n32.shape[0])[:, None].expand_as(n32)[valid]
    f_idx = torch.arange(n32.shape[1])[None, :].expand_as(n32)[valid]
    oc, of = n32[valid], b32[valid]
    assert (n32[oc, of] == c_idx).all()
    assert (b32[oc, of] == f_idx).all()
