# T4 results: perf3 (f8d2534) vs main (5b3b95f) vs FG-CPAB (542b20c)

Colab T4, 2026-12-27 10:00–10:42 CET, driver 580.82.07, CUDA 13.0 (nvcc V13.0.88), torch 2.14.1+cu130.
Protocol of perf2 (`benchmarks/perf_profile.py`): 16 maps x 125,000 points, float32, 50 steps.
Three interleaved rounds (main, perf3, FG-CPAB per round); the table gives the median of the three.
Raw files: `t4_results_perf3_f8d2534.zip` (`out/prof_*_{1,2,3}.json`, `ncu_*.txt`, `pytest_*.txt`, `cmp_main_perf3.txt`).

## Timing (ms, median of 3 rounds; memory = peak MiB)

| case | fwd main | fwd perf3 | fwd FG | bwd main | bwd perf3 | bwd FG | mem main | mem perf3 | mem FG | fwd perf3/main | fwd perf3/FG |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1D 2 | 0.818 | 0.566 | 0.405 | 1.059 | 0.902 | 4.761 | 8.5 | 8.5 | 7.6 | 0.69 | 1.40 |
| 1D 10 | 0.972 | 0.711 | 0.471 | 2.332 | 1.619 | 3.368 | 8.4 | 8.4 | 7.6 | 0.73 | 1.51 |
| 1D 50 | 1.061 | 1.054 | 0.408 | 1.600 | 1.135 | 3.368 | 8.5 | 8.5 | 7.6 | 0.99 | 2.58 |
| 2D 2 | 3.315 | 3.178 | 1.842 | 7.414 | 7.260 | 9.749 | 15.3 | 15.3 | 16.0 | 0.96 | 1.72 |
| 2D 10 | 7.433 | 7.396 | 7.078 | 19.089 | 19.241 | 22.818 | 16.6 | 16.6 | 16.5 | 0.99 | 1.04 |
| 2D 30 | 8.991 | 9.138 | 8.606 | 25.384 | 25.667 | 29.778 | 27.6 | 27.6 | 20.2 | 1.02 | 1.06 |
| 3D 2 | 9.141 | 9.200 | 8.699 | 24.908 | 25.082 | 28.990 | 23.2 | 23.2 | 23.0 | 1.01 | 1.06 |
| 3D 10 | 20.665 | 20.631 | 20.700 | 61.000 | 61.680 | 66.992 | 57.0 | 57.0 | 34.0 | 1.00 | 1.00 |
| 3D 20 | 22.385 | 22.694 | 28.714 | 70.982 | 71.994 | 74.201 | 86.2 | 86.2 | 114.5 | 1.01 | 0.79 |

The three 1D forward rounds (ms): perf3 2: 0.566/0.658/0.558, 10: 0.711/0.998/0.704, 50: 1.054/1.554/1.046;
main 2: 0.818/0.770/0.852, 10: 1.164/0.972/0.919, 50: 1.266/1.061/0.891; FG 2: 0.405/0.395/0.430, 10: 0.471/0.411/0.645, 50: 0.408/0.386/0.422.

Forward of 1D according to the profiler (median): perf3 launches 3 kernels (fused_flow, finite, one gemv), main 16, FG-CPAB 13.
Summed GPU kernel time: perf3 0.308 / 0.414 / 0.517 ms at 2 / 10 / 50 cells; main 0.376 / 0.422 / 0.365; FG-CPAB 0.168 / 0.201 / 0.183.
So perf3 saves launches and host time, but its fused kernel gets slower as the number of cells grows. At 50 cells the kernel time alone is 1.4x that of main.

## What the result says

- 1D forward: perf3 beats main at 2 and 10 cells (-31%, -27%) and ties at 50 cells (0.99). It does **not** beat FG-CPAB: it is 1.4x, 1.5x and 2.6x slower. FG-CPAB's closed-form kernel takes about half the GPU time.
- 1D backward (not a target of perf3, but it moved): -15%, -31%, -29% against main. It stays well ahead of FG-CPAB (0.19x to 0.48x).
- 2D/3D: perf3 is equal to main within ±4%, as expected (its changes are 1D-only). Memory is the same as main in every case.

## Against the perf2 table (`t4_results_perf2_77f9dc8.md`, 2026-12-26, another VM)

| case | fwd main (perf2 run) | fwd perf2 | fwd main (today) | fwd perf3 | FG (perf2 run / today) |
|---|---|---|---|---|---|
| 1D 2 | 0.96 | 0.72 | 0.82 | 0.57 | 0.40 / 0.41 |
| 1D 10 | 0.93 | 0.85 | 0.97 | 0.71 | 0.44 / 0.47 |
| 1D 50 | 1.04 | 1.02 | 1.06 | 1.05 | 0.43 / 0.41 |

FG-CPAB and main are within about 15% across the two VMs. Today's main is 2D/3D 7–44% faster than on the perf2 VM (2D 2: 5.97 -> 3.32 ms) (VM variance; perf2's main was b8df0b7). Compare ratios, not absolute values, across the two runs.
perf3's 1D forward over main (0.69 / 0.73 / 0.99) improves on perf2's (0.75 / 0.91 / 0.98) at 2 and 10 cells and is the same at 50.
The 3D 20 memory gain that perf2 reported (152 -> 86 MiB) is now in main as well (86 MiB both).

## Tests (perf3, T4, `-rfEs`)

- 1D CUDA subset (`test_kernel_cuda_fused.py`, `test_kernel.py`, `test_check_inputs.py`): **114 passed, 1 skipped** (no mps) in 19 s.
- Full suite: **3378 passed, 73 skipped, 0 failed, 0 errors** in 1718.6 s (28:38). Skip reasons: no MPS, no `difw`, no clang++, and test-intended skips (moving field ends, periodic precision, too many FD inputs). Full list in `pytest_full.txt`.
- Exactness: `cmp.py` again found main and perf3 bit-identical in all 80 entries (`entries 80 unequal main vs perf3: []`).

## ncu (clocks locked by ncu; durations ~1.7x of normal runs)

Filter `flow_kernel|tables_kernel` (diffwarp) / `forward_1D` (FG), `--launch-skip 20 --launch-count 6`, cases 1:2, 1:10, 1:50.
The skipped launches fall at different points for the three programs, so the profiled launches may not all come from the same case. Read this as a description of each kernel, not as a matched comparison.

| kernel | grid x block | regs/thread | duration | SM throughput | memory throughput | achieved occupancy |
|---|---|---|---|---|---|---|
| main `flow_kernel<float>` | 7813 x 256 | 36 | 272 us | 83% | 44% | 91% |
| main `tables_kernel` | 1 x 256 | 48 | 6.3 us | 0.1% | 1.8% | 9.6% |
| perf3 `fused_flow_kernel<float,int>` | 7813 x 256 | 42 | 454 us | 69% | 44% | 94% |
| perf3 `tables_kernel` (int32) | 1 x 256 | 44 | 6.1 us | 0.1% | 1.6% | 9.3% |
| FG `cpab_cuda_kernel_forward_1D_closed_form` | 489x16 x 256 | 28 | 177 us | 75% | 20% | 87% |

- In these profiled launches, the fused kernel was 1.7x longer than main's flow kernel, and its SM throughput was lower (69% vs 83%; ALU-bound in both).
- The profiled `tables_kernel` launches of perf3 probably come from the backward pass, which still builds tables separately. This is an inference.
- FG-CPAB uses fewer registers and about half the memory throughput.
- This fits the profiler's kernel sums above: the fused kernel's cost grows with the number of cells, so perf3's gain comes from fewer launches and less host overhead, not from faster integration.
- Per-kernel register and resource usage is in `resources_perf3.txt`.

## Not measured

- ncu with the launches matched by case (`--launch-skip` was not aligned per program). It would need a `-k` filter plus `--launch-skip` chosen per case, or NVTX ranges.
- Backward kernels under ncu.
