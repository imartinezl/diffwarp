---
title: "Series of different lengths"
description: "Pad the series, pass their lengths, and each one covers the whole domain with its own number of samples."
---

Recordings of the same event rarely have the same number of samples. They can still go through the library in one tensor: pad them, and say how long each one is.

## Pad, and pass the lengths

```python
import torch
from diffwarp import CPAWarp
from diffwarp.functional import pad_series

series = [torch.randn(3, 80), torch.randn(3, 120), torch.randn(3, 95)]   # [channels, length] each
padded, lengths = pad_series(series)             # [3, 3, 120] and tensor([80, 120, 95])

warp = CPAWarp(16)
theta = 0.05 * torch.randn(3, warp.n_params)
aligned = warp.warp_signal(padded, theta, n_points=100, lengths=lengths)   # [3, 3, 100]
```

`pad_series` takes a list of tensors `[length]` or `[channels, length]` and stacks them, filled with zeros up to the longest.

## What `lengths` means

Each series covers **the whole domain** with its own samples: the first sample of every series is at 0 and its last one at 1, whether it has 80 samples or 120. The series are taken to last the same and to be sampled at different rates.

`n_points` is the number of samples of the output, the same for all. So the call above also brings the three series to a common length of 100.

The padding is never read. Whatever is stored after the last sample of a series, the output is the same.

## Only resampling

With the parameters of the identity, `warp_signal` is a plain resampling to a common length:

```python
same_length = warp.warp_signal(padded, warp.identity_params(3), n_points=100, lengths=lengths)
```

## Next

- [Joint alignment losses](../joint-alignment/) take series of one length: resample first, as above.
- [`resample` and `pad_series`](../../api/functional/) in the reference.
