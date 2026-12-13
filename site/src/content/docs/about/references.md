---
title: "References and related work"
description: "The papers and libraries that diffwarp builds on or compares itself with."
---

The papers and the libraries that diffwarp builds on, or compares itself with, and where each one appears in these pages.

## Flows of continuous piecewise-affine fields

A velocity field made of straight pieces that join without jumps, and the map that it carries the points to, are the subject of [Fields and flows](../../learn/fields-and-flows/) and [The closed form](../../learn/closed-form/).

- O. Freifeld, S. Hauberg, K. Batmanghelich and J. W. Fisher III. *Transformations Based on Continuous Piecewise-Affine Velocity Fields.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 2017. The family of maps, in one, two and three dimensions.
- I. Martinez, E. Viles and I. G. Olaizola. *Closed-Form Diffeomorphic Transformations for Time Series Alignment.* International Conference on Machine Learning (ICML), 2022. The flow in one dimension in closed form, and its gradient. Its library is difw.
- A. Aflalo, E. Treister, C. Baskin and O. Freifeld. *Factorized Gradients for Scalable Highly-expressive Parametric Diffeomorphisms.* arXiv 2610.34766, 2026. The library FG-CPAB: kernels for NVIDIA GPUs whose memory is that of the result. `gradient="kernel"` follows its design, and [Memory, and the measurement of FG-CPAB](../../benchmarks/memory/) repeats the one-dimensional measurement of its appendix A.

## Other libraries

| Library | What it does | Where it is compared |
|---|---|---|
| **difw** | The closed-form flow in one dimension, with extensions in C++ and CUDA | The tests check `CPAWarp` against it, given the same basis. [Memory](../../benchmarks/memory/) compares time and memory. |
| **libcpab** | The fields of Freifeld and co-authors, integrated in fixed steps, in one to three dimensions | [Memory](../../benchmarks/memory/) |
| **FG-CPAB** | The same scheme with factorised gradients, on NVIDIA GPUs | [Memory](../../benchmarks/memory/), on a Tesla T4 |

The fixed steps of [TriangleWarp against fixed steps](../../benchmarks/triangle-warp/) are the scheme of libcpab and FG-CPAB written with the tensors of this library, and not their code.

## Splines and other increasing maps

`RationalQuadraticWarp` is the increasing spline of normalising flows ([Four families](../../learn/four-families/)).

- J. A. Gregory and R. Delbourgo. *Piecewise Rational Quadratic Interpolation to Monotonic Data.* IMA Journal of Numerical Analysis, 1982. The spline.
- C. Durkan, A. Bekasov, I. Murray and G. Papamakarios. *Neural Spline Flows.* Advances in Neural Information Processing Systems (NeurIPS), 2019. Its use as a map with parameters that a network predicts.
- L. Dinh, D. Krueger and Y. Bengio. *NICE: Non-linear Independent Components Estimation.* 2014. Coupling layers: a map of one coordinate whose parameters depend on the others has an exact inverse. `BoxWarp` is built that way ([Two dimensions](../../learn/two-dimensions/)).

## Aligning signals

The losses of `diffwarp.losses` come from these ([Aligning signals](../../learn/aligning-signals/), [Joint alignment](../../guide/joint-alignment/)).

- R. A. Shapira Weber, M. Eyal, N. Skafte Detlefsen, O. Shriki and O. Freifeld. *Diffeomorphic Temporal Alignment Nets.* NeurIPS, 2019. DTAN: a network predicts one warp per series, and the loss is the variance of the aligned series within a class, with a prior on the fields.
- R. A. Shapira Weber and O. Freifeld. *Regularization-free Diffeomorphic Temporal Alignment Nets.* ICML, 2023. The inverse consistency loss (ICAE), which needs no prior.
- A. Srivastava, E. Klassen, S. H. Joshi and I. H. Jermyn. *Shape Analysis of Elastic Curves in Euclidean Spaces.* IEEE Transactions on Pattern Analysis and Machine Intelligence, 2011. The square-root velocity and the elastic distance, which does not change when the same warp is applied to two series. `elastic_variance` is its variance.
- H. A. Dau and co-authors. *The UCR Time Series Archive.* IEEE/CAA Journal of Automatica Sinica, 2019. The data sets of the alignment experiment that [Which parameters are recovered](../../benchmarks/parameters/) reports.

## Integrating a field on the pixels of an image

- V. Arsigny, O. Commowick, X. Pennec and N. Ayache. *A Log-Euclidean Framework for Statistics on Diffeomorphisms.* Medical Image Computing and Computer-Assisted Intervention (MICCAI), 2006. Scaling and squaring, which [BoxWarp against scaling and squaring](../../benchmarks/box-warp/) and [TriangleWarp against fixed steps](../../benchmarks/triangle-warp/) compare with.
