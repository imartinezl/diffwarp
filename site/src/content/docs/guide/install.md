---
title: Install
description: diffwarp is pure Python and needs only PyTorch. It is installed from a clone of the repository.
---

diffwarp is pure Python and needs only [PyTorch](https://pytorch.org/get-started/locally/). Nothing is compiled, when it is installed or when it is imported, so it runs wherever PyTorch runs.

## From a clone of the repository

It is not on PyPI yet. From the folder of the repository:

```bash
pip install .
```

It needs Python 3.10 or later.

## Check that it works

```python
import torch
from diffwarp import CPAWarp

warp = CPAWarp(n_cells=16)
x = warp.grid(5)
print(warp(x, torch.zeros(1, warp.n_params)))   # zero parameters are the identity: the points themselves
```

```text
tensor([[0.0000, 0.2500, 0.5000, 0.7500, 1.0000]])
```

## Run the tests

The tests need `pytest`, `numpy` and `scipy`, which come with the `test` extra:

```bash
pip install ".[test]"
python -m pytest
```

They compare the closed-form flow with an independent ODE solver (SciPy), and the other families with their definitions and with autograd.

## The one option that compiles

One option of the library is compiled, and only when it is first asked for: `CPAWarp(..., gradient="kernel")`, which takes less memory and is faster ([Memory and compilation](../memory-and-compilation/)). It needs a C++ compiler and `ninja`, and `nvcc` to run on an NVIDIA GPU. The `kernel` extra brings `ninja`:

```bash
pip install ".[kernel]"
```

Everything else works without it. The tests of that option compile it the first time, which takes about a minute, and are skipped where there is no compiler.

## Next

Go on to the [Quickstart](../quickstart/).
