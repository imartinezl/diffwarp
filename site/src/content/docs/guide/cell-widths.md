---
title: "Cells of different widths"
description: "Narrow cells where the warps need detail, wide ones elsewhere; the vertices can also be learned."
---

The field of a `CPAWarp` can bend only at its vertices. With cells of equal width the detail is the same everywhere. When the warps need more of it in one part of the domain, the cells can be narrow there and wide elsewhere.

## Fixed vertices

```python
import torch
from diffwarp import CPAWarp

warp = CPAWarp(vertices=[0.0, 0.05, 0.1, 0.15, 0.2, 0.6, 1.0])    # 6 cells, 5 parameters
x = warp.grid(100)
y = warp(x, torch.zeros(8, warp.n_params))
```

The vertices are increasing, and their two ends are the domain. `n_cells` can be left out.

## Vertices as an input

The calls also take `vertices`, a tensor that replaces those of the warp: one set shared by the batch, or one set for each map. They can then be learned or predicted, as the parameters are.

`increasing_knots` makes valid vertices out of any numbers:

```python
from diffwarp.functional import increasing_knots

warp = CPAWarp(n_cells=6)
theta = 0.05 * torch.randn(8, warp.n_params)

logits = torch.zeros(8, 6, requires_grad=True)   # zeros are cells of equal width
vertices = increasing_knots(logits)              # [8, 7]: increasing from 0 to 1, one set for each map
y = warp(x, theta, vertices=vertices)
y.sum().backward()                               # logits.grad: the vertices can be trained
```

The numbers go through a softmax, so the widths are positive and add up to the length of the domain.

## The same parameters on any vertices

With the default parameters, a parameter is a step of the field at a vertex, and the step is as high as the cell that it climbs is wide. So a parameter gives the field the same **slope** in a narrow cell as in a wide one, and the same values are as strong a warp on any vertices.

That matters when the vertices move during training: the parameters do not change meaning as the cells change width.

## Limits

With `gradient="closed_form"` or `gradient="kernel"` (see [Memory and compilation](../memory-and-compilation/)) there is no gradient with respect to `vertices`. Fixed vertices work with any of them.

## Next

- [Signals that repeat](../periodic/)
- [`increasing_knots`](../../api/functional/) and [`step_basis`](../../api/bases/) in the reference.
