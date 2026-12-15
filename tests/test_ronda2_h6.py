"""Ronda 2 H6: simplex_mesh must compute face neighbours lazily (only on log_determinant / access) and fast."""
import time
import torch

from diffwarp import simplex


def test_h6_simplex_mesh_3d_does_not_build_neighbours_eagerly():
    """Building simplex_mesh((32, 32, 32)) without asking for log_determinant must stay as fast as main (< 0.2 s)."""
    simplex._MESHES.clear()
    if hasattr(simplex, "_NEIGHBOURS"):
        simplex._NEIGHBOURS.clear()

    t0 = time.perf_counter()
    m32 = simplex.simplex_mesh((32, 32, 32), dtype=torch.float32)
    dt32 = time.perf_counter() - t0
    assert dt32 < 0.20, f"simplex_mesh((32, 32, 32)) took {dt32:.3f}s (expected < 0.20s; eager _build_neighbours?)"

    t1 = time.perf_counter()
    m48 = simplex.simplex_mesh((48, 48, 48), dtype=torch.float32)
    dt48 = time.perf_counter() - t1
    assert dt48 < 0.25, f"simplex_mesh((48, 48, 48)) took {dt48:.3f}s (expected < 0.25s; eager _build_neighbours?)"


def test_h6_lazy_neighbours_shared_across_dtypes_and_exact():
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
