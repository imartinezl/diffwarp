"""CPAWarp._check_inputs must not swallow exceptions or trigger compilation from velocity()."""
import types
import pytest
import torch

from diffwarp import CPAWarp, _kernels


def test_velocity_does_not_trigger_kernel_compilation(monkeypatch):
    """Calling CPAWarp(gradient='kernel').velocity() must never compile the C++ extension."""
    monkeypatch.setattr(_kernels, "_modules", {})
    called = []

    def _forbid_build(*args, **kwargs):
        called.append((args, kwargs))
        raise RuntimeError("velocity() must not trigger C++ kernel compilation")

    monkeypatch.setattr(_kernels, "_build", _forbid_build)
    warp = CPAWarp(8, gradient="kernel")
    x = warp.grid(64, dtype=torch.float32)
    theta = torch.zeros(2, warp.n_params, dtype=torch.float32)
    v = warp.velocity(x, theta)
    assert v.shape == (2, 64)
    assert called == [], f"velocity() triggered C++ compilation: {called}"


def test_check_inputs_does_not_swallow_runtime_errors(monkeypatch):
    """If the loaded compiled module raises inside all_finite, _check_inputs must propagate it, not swallow it."""
    fake = types.SimpleNamespace(all_finite=lambda x, p: (_ for _ in ()).throw(RuntimeError("kernel abi boom")))
    monkeypatch.setitem(_kernels._modules, (False, _kernels._no_neon()), fake)
    if (True, _kernels._no_neon()) in _kernels._modules:  # a loaded CUDA module serves the CPU too
        monkeypatch.setitem(_kernels._modules, (True, _kernels._no_neon()), fake)
    warp = CPAWarp(8, gradient="kernel")
    x = warp.grid(64, dtype=torch.float32)
    theta = torch.zeros(2, warp.n_params, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="kernel abi boom"):
        warp._check_inputs(x, theta)
