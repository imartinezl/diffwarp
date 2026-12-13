---
title: "On an NVIDIA GPU"
description: "A notebook that runs the tests and the measurements on the GPU of a Google Colab session, and what its last run gave."
---

The library has been developed on a Mac, which has no NVIDIA GPU. A notebook, `colab/diffwarp_cuda.ipynb`, runs it on the GPU of a Google Colab session: the tests, the memory measurement and the comparison with other libraries.

## Running the notebook

The notebook takes the repository as one file. From the folder of the repository:

```bash
git archive --format=zip -o diffwarp_bundle.zip HEAD
```

It asks for that file, and gives back `diffwarp_colab_results.zip` with everything that it printed and measured.

Its code cells can also be run one by one from a terminal, with the Colab command-line tool of Google: `colab new --gpu T4`, `colab upload` for the file, `colab exec` for each cell and `colab download` for the results.

## What the last run gave

It was last run on 13 December 2026, on a Tesla T4 (15 GiB) with PyTorch 2.14.1, CUDA 13.0, GCC 13.3 and Python 3.13 on Linux, with one CPU thread.

- **All the tests pass**: 2,624, among them the 19 that run on the GPU. 55 are skipped: those of the Apple GPU, one that compares with another library that was not installed, and those that are skipped everywhere.
- The kernels of `gradient="kernel"` are **compiled there** with `nvcc` in about a minute.

## Time and memory on the T4

16 maps of 125,000 points in `float32`, whose result alone takes 7.6 MiB. Each entry is for 2 / 10 / 50 cells:

| | Forward, ms | `backward()`, ms | Memory, MiB |
|---|---|---|---|
| Gradients of autograd | 13.9 / 13.9 / 14.5 | 35.6 / 26.7 / 19.6 | 397 / 397 / 397 |
| `gradient="closed_form"` | 25.2 / 25.3 / 25.7 | 53.8 / 49.5 / 46.9 | 42 / 42 / 42 |
| `gradient="kernel"` | 0.97 / 0.99 / 1.07 | 1.2 / 2.3 / 2.1 | 8.5 / 8.4 / 8.5 |
| the same, `validate=False` | 0.67 / 0.69 / 0.78 | 1.1 / 1.7 / 1.8 | 8.5 / 8.4 / 8.5 |
| With `torch.compile` | 1.8 / 1.7 / 1.9 | 10.6 / 8.9 / 7.4 | not measured |

What it says:

- The forward time and the memory do not depend on the number of cells.
- `gradient="kernel"` is 11 to 17 times faster forward than the tensor operations and 9 to 29 times faster backward, with 47 times less memory.
- `validate=False` leaves out the checks of the inputs, which here take 0.1 to 0.4 ms: to see that the inputs are finite, the call has to wait for the GPU.
- `gradient="closed_form"` divides the memory by 9, and multiplies the time of the backward pass by 1.5 to 2.4.

The same run measured three other libraries that integrate these fields: difw, libcpab and FG-CPAB. [Memory, and the measurement of FG-CPAB](../../benchmarks/memory/) has that comparison.

## Next

- [Memory and compilation](../memory-and-compilation/) explains the options of this table.
