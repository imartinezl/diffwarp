---
title: "Status and known limits"
description: "What the library has been tested on, and where each part of it stops working well."
---

diffwarp is an early version: 0.0.1. It is not on PyPI yet, and it is installed from a clone of its repository ([Install](../../guide/install/)). This page says what it has been run on and where each part of it is known to stop working well.

## What it has been tested with

| Where | With what |
|---|---|
| macOS, on the CPU and on the Apple GPU | PyTorch 2.15 and Python 3.14. Also installed from its wheel in a clean environment. |
| Linux, on the CPU and on an NVIDIA GPU (a Tesla T4) | PyTorch 2.14 and Python 3.13. All 2,624 tests pass there ([On an NVIDIA GPU](../../guide/nvidia/)). |

It has not been run with older versions of PyTorch yet, and `gradient="kernel"` has not been compiled on Windows.

The tests compare the closed-form flow with an independent solver of differential equations (SciPy) and, where difw is installed, with difw given the same basis. The other families are checked against their definitions and against autograd.

```bash
python -m pytest
```

They need `pytest`, `numpy` and `scipy`. Those of `gradient="kernel"` compile it the first time, which takes a minute, and are skipped where there is no compiler.

## Known limits

### The flow in one dimension

- **Memory.** With the gradients of autograd the memory per point is high when training. `gradient="closed_form"` lowers it and is slower. `gradient="kernel"` lowers it to that of the result and is faster, but it has to be compiled, and it has been run on two machines only: an Apple laptop and a Linux machine with a Tesla T4. See [Memory and compilation](../../guide/memory-and-compilation/).
- **A periodic flow** has no derivative with respect to the field where the field touches zero without crossing it: that is where it starts to turn the circle.
- **Very strong fields.** Where the derivative of the map is beyond what the precision holds (an expansion of more than e⁸⁰ in float32, at a still point of a very strong field), the gradients are capped, and the cap of `gradient="closed_form"` is not that of autograd. Under a contraction stronger than the precision resolves, the flow can step down by one rounding error between neighbouring points that it brings together.

### The flow in steps

`NumericCPAWarp` is there to be compared with. It is slower, its inverse is approximate, and with steps that are too long for the field it is not increasing and can leave the interval. Its log-derivative converges with the number of steps, but the gradient of that log-derivative does not: it is off by tens of per cent with 10 steps and with 100. A density cannot be trained through it. With the closed form it can.

### Two and three dimensions

- **`BoxWarp`** is slower than scaling and squaring unless it is compiled, and on a GPU also when compiled. It has been measured on synthetic images only, and `compiled=True` on one machine only. See [BoxWarp against scaling and squaring](../../benchmarks/box-warp/).
- **`TriangleWarp`** is for two dimensions, runs as plain tensor operations only and is the slowest map of the library. In float32 its accuracy falls with the strength of the field: a point that stays long in a triangle that contracts strongly loses digits. It has been compared with other integrators, and not used to fit anything. See [TriangleWarp against fixed steps](../../benchmarks/triangle-warp/).
- **`SimplexWarp`** integrates the field of `TriangleWarp`, or one on tetrahedra, in fixed steps. It is an approximation to the flow: its inverse is not exact, it has no log of the Jacobian determinant, and the map is not continuous across the sides of the pieces. It is in the [API reference](../../api/box-and-triangle/) and has no lesson or guide in these pages yet.

## What has been measured, and how far it goes

Every page of [Benchmarks](../../benchmarks/) ends with what its numbers say and what they do not. In short: everything was measured once or a few times, on one laptop and one rented GPU, with synthetic signals and images. Nothing in these pages is a claim about real data, except the one experiment with a network that [Which parameters are recovered](../../benchmarks/parameters/) reports, and that one did not favour the default of this library.
