---
title: "Memory and compilation"
description: "Why training a flow takes memory, the two ways of taking much less, and what torch.compile gives."
---

By default the library is plain tensor operations, and autograd differentiates them. That is simple and runs anywhere, and it has one cost: **memory when training**. This page is about that cost and the switches that remove it.

## How much memory, and why

A flow is computed as a short loop of tensor operations, and each one keeps a tensor of the size of the result for the backward pass. With 16 maps of 125,000 points in `float32`, whose result alone takes 7.6 MiB, the peak on the CPU is:

| | Inference | Forward and backward |
|---|---|---|
| `CPAWarp`, from 2 to 200 cells | 231 MiB | 434 MiB |
| `CPAWarp`, periodic | 246 MiB | 441 MiB |
| Two `CPAWarp` composed | 238 MiB | 803 MiB |
| `CPAWarp`, `gradient="closed_form"` | 39 MiB | 51 to 56 MiB |
| the same, `block_size=1024` | 8.5 MiB | 8.5 MiB |
| `CPAWarp`, `gradient="kernel"` | 7.6 MiB | 8.1 MiB |
| the same, periodic | 39 MiB | 39 MiB |
| `PiecewiseLinearWarp` | 106 MiB | 114 MiB |
| `RationalQuadraticWarp` | 173 MiB | 288 MiB |

The memory of the flow does not depend on the number of cells. It is large for each point: about 57 times the result when training.

For signals of a few hundred samples none of this matters. It does with long signals, large batches, or the pixels of an image.

## Gradients written by hand

```python
import torch
from diffwarp import CPAWarp

warp = CPAWarp(16, gradient="closed_form")
theta = (0.05 * torch.randn(8, warp.n_params)).requires_grad_()
x = warp.grid(1000)

y = warp(x, theta)
y.sum().backward()                              # theta.grad, with no graph kept
```

With `gradient="closed_form"` the gradients are not those of autograd. They come from formulas: how the end of a path changes when the velocity of a vertex changes is an integral along the path, and it has a closed form in every cell. Nothing is kept from the forward pass. The points are computed in blocks, and the memory is that of the inputs, the outputs and one block.

The maps are the same to the last bit, and the gradients agree with those of autograd to rounding.

`block_size` is the number of points of each map computed at a time. By default it is as many as make 262,144 values among all the maps; smaller blocks take less memory and more time, and `block_size=0` computes all the points at once.

```python
warp = CPAWarp(16, gradient="closed_form", block_size=1024)
```

**What it costs.** Time: on the CPU, about 2 times the forward pass and 4 times the backward pass of autograd. And generality: first derivatives only (a gradient of a gradient is refused), no gradient for `vertices`, and of the transforms of `torch.func` only `grad`.

## The same gradients, compiled

```python
warp = CPAWarp(16, gradient="kernel")
```

`gradient="kernel"` computes the same map and the same gradients with compiled functions that follow each point from its start to its end: C++ on the CPU, with the points shared among the threads of PyTorch, and CUDA on an NVIDIA GPU, with one thread per point. Nothing of the size of the points is built but the outputs, so the memory is that of the result, and there are no blocks to choose. A periodic flow takes 5 times the result.

It is the only part of the library that is compiled, and it is compiled **the first time it is used**: about a minute, once. That needs a C++ compiler and `ninja`, which `pip install ".[kernel]"` brings, and `nvcc` for the GPU. Where they are missing the call says so, and `gradient="closed_form"` gives the same without them.

It is also faster than the tensor operations: on the CPU, 3.8 to 5.6 times forward and 1.7 to 2.2 times backward, and on an NVIDIA T4, 11 to 17 times forward and 9 to 29 times backward ([Memory, and the measurement of FG-CPAB](../../benchmarks/memory/) has the measurements).

**Its limits** are those of `gradient="closed_form"`, and three more: there is no kernel for the Apple GPU, the gradients do not run under any transform of `torch.func`, and on an NVIDIA GPU the sums over the points are added in no fixed order, so two runs agree to rounding and not to the last bit. The map also agrees with that of the other two ways to rounding and not to the last bit: the exponential of the C library is not that of PyTorch.

:::caution[Where it has run]
On two machines: an Apple laptop, with clang, and a Linux machine with a Tesla T4, GCC 13 and CUDA 13. It has not been compiled on Windows.
:::

## torch.compile

The plain module also goes through `torch.compile`:

```python
warp = CPAWarp(16)
fast = torch.compile(warp)
```

On the CPU the first call takes 5 to 14 seconds, and again once when the sizes of the inputs change. After that the flow is 4 times faster forward and 2 to 3 times faster forward and backward: for 32 maps of 1,000 points, from 1.24 to 0.32 ms and from 2.55 to 1.32 ms.

## Which one

| You want | Use |
|---|---|
| The simplest thing, small inputs | the default |
| Less memory, nothing to compile | `gradient="closed_form"` |
| Less memory and more speed, and a compiler is at hand | `gradient="kernel"` |
| More speed with the default gradients | `torch.compile` |
| Gradients of gradients, gradients for `vertices`, `torch.func` | the default |

## Next

- [On an NVIDIA GPU](../nvidia/)
- [Benchmarks](../../benchmarks/memory/) has the measurements and how they were made.
