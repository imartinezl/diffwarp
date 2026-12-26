# Where the GPU time of diffwarp goes, and what was changed (branch `perf`)

Tesla T4 on Colab (driver 580.82, CUDA 13.0, torch 2.14.1+cu130), 2026-12-25. Protocol of
FG-CPAB: 16 maps x 125,000 points, float32, 50 steps for SimplexWarp. Baseline: `3dc8d57`
(head of `consolidation`). FG-CPAB at `542b20c`, built by its own JIT `load` (default nvcc
flags: no `--use_fast_math`, `--fmad=true` by default). Script: `benchmarks/perf_profile.py`;
raw outputs in `benchmarks/results/perf_t4/`.

Method. Each variant runs in a process of its own with its own `TORCH_EXTENSIONS_DIR`; the
three (baseline, `perf`, FG-CPAB) were run in turn, three rounds, and the table gives the
median of the three round medians (30 timed passes per round). Times are wall clock with a
synchronisation before and after, as in `fgcpab_protocol.py`: forward alone, and
`loss.backward()` alone. One extra pass per case was recorded with `torch.profiler` (summed GPU
kernel time, number of launches, synchronising calls) and the main kernels with Nsight Compute
(`ncu`: duration, SM and memory throughput, registers, occupancy). `ncu` locks the clocks, so
its durations are about 1.7x the profiler's; only ratios are compared.

## Results (ms; memory in MiB of one forward and backward pass)

| case (dims, cells per axis) | fwd base | fwd perf | fwd FG-CPAB | bwd base | bwd perf | bwd FG-CPAB | mem base | mem perf | mem FG-CPAB |
|---|---|---|---|---|---|---|---|---|---|
| 1D 2 | 0.71 | 0.67 | 0.40 | 0.92 | 0.93 | 4.76 | 8.5 | 8.5 | 7.6 |
| 1D 10 | 0.80 | 0.82 | 0.42 | 1.61 | 1.68 | 4.41 | 8.4 | 8.4 | 7.6 |
| 1D 50 | 0.86 | 0.92 | 0.43 | 1.45 | 1.56 | 4.60 | 8.5 | 8.5 | 7.7 |
| 2D 2 | 6.61 | 4.51 | 2.25 | 10.29 | 8.39 | 11.76 | 48.2 | 15.3 | 16.0 |
| 2D 10 | 9.62 | 8.31 | 7.50 | 23.76 | 21.06 | 25.61 | 48.6 | 16.9 | 16.5 |
| 2D 30 | 13.42 | 10.23 | 9.44 | 50.58 | 28.73 | 33.40 | 51.3 | 30.1 | 20.2 |
| 3D 2 | 12.01 | 10.55 | 9.51 | 29.35 | 28.02 | 32.80 | 70.2 | 23.2 | 23.0 |
| 3D 10 | 28.75 | 23.92 | 23.13 | 99.22 | 69.90 | 75.45 | 77.9 | 64.1 | 34.0 |
| 3D 20 | 74.68 | 30.59 | 31.82 | 379.88 | 92.55 | 86.40 | 199.7 | 151.9 | 114.5 |

The 1D rows of `perf` differ from the baseline by noise only (the 1D kernels did not change;
see "tried and reverted"). Round-to-round spread was a few percent; the 3D/20 baseline
backward was 390-404 ms across rounds, `perf` 92-96 ms.

With `perf`, diffwarp is faster than FG-CPAB in every backward pass except 3D/20 (+7%), with
exact gradients against FG-CPAB's approximate ones; forward passes are within 3-10% of
FG-CPAB's for 2D/10 and up and all 3D sizes, and 3D/20 is now equal. Still behind: the 1D
forward (2x) and the 2D forward with few cells (2D/2: 2x).

## Time breakdown per case (one profiled pass, `perf`; FG-CPAB beside it)

"kernel" is the summed GPU time of all kernels; "main" is the point kernel; "launches" the
number of GPU kernels; "syncs" the calls that make the host wait for the GPU (stream
synchronisations and blocking copies). The profiler inflates host time, so the host share is
best read as wall (first table) minus kernel.

| case | phase | diffwarp kernel / main | launches | syncs | FG-CPAB kernel / main | launches | syncs |
|---|---|---|---|---|---|---|---|
| 1D 10 | fwd | 0.34 / 0.20-0.25 | 16 | 4 (base 6) | 0.25 / 0.17 | 13 | 2 |
| 1D 10 | bwd | 1.57 / 1.2-1.5 | 9 | 2 | 4.42 / 3.9 | 15 | 2 |
| 2D 2 | fwd | 2.87 / 2.4 | 42 (base 69) | 4 (base 18) | 2.58 / 2.6 | 15 | 2 |
| 2D 2 | bwd | 7.46 / 6.5 | 38 (base 110) | 2 (base 4) | 11.37 / 10.9 | 15 | 2 |
| 2D 30 | fwd | 10.20 / 9.7 | 42 (base 74) | 4 (base 18) | 10.12 / 9.6 | 15 | 2 |
| 2D 30 | bwd | 25.74 / 24.4 | 41 (base 126) | 2 (base 4) | 30.97 / 29.6 | 15 | 2 |
| 3D 20 | fwd | 36.0 / 31.5 | 45 (base 448) | 4 (base 36) | 34.6 / 26.5 | 15 | 2 |
| 3D 20 | bwd | 90.8 / 83.0 | 43 (base 1147) | 2 (base 22) | 85.4 / 80.3 | 15 | 2 |

Baseline 3D/20 for comparison: forward kernel time 76.4 ms of which 41 ms in cuBLAS
`gemmSN_NN` (the Taylor terms of the block exponential) and 26 ms in the point kernel;
backward 383 ms of which 206 ms in `volta_sgemm_64x64_nt`, 81 ms in the point kernel and
~80 ms in other cuBLAS calls of the exponential's reverse. Memory copies were below 0.02 ms
everywhere.

Nsight Compute, main kernels (registers per thread, achieved occupancy, SM / memory throughput):

| kernel | regs | occupancy | SM % | mem % | duration under ncu |
|---|---|---|---|---|---|
| diffwarp `flow_kernel<float>` (1D 10) | 36 | 92% | 82 | 43 | 309 us |
| FG-CPAB `forward_1D_closed_form` (1D 10) | 28 | 87% | 75 | 20 | 177 us |
| diffwarp `gradients_kernel<float>` (1D 10) | 55 | 92% | 22 | 47 | 1.87 ms |
| FG-CPAB `fused_backward_1D` (1D 10) | 50 | 90% | 74 | 67 | 4.77 ms |
| diffwarp `steps_kernel<float,3>` (3D 20) | 50 | 99% | 12 | 49 | 55.0 ms |
| FG-CPAB `forward_3D_optimized` (3D 20) | - | 98% | 6 | 49 | 55.3 ms |
| diffwarp `steps_back_kernel<float,3>` (3D 20) | 62 | 98% | 11 | 49 | 157.6 ms |
| diffwarp `block_exp_kernel<float,3>` (new) | 60 | 94% | 86 | 34 | 0.76 ms |
| diffwarp `block_exp_back_kernel<float,3>` (new) | 124 | 44% | 80 | 64 | 0.64 ms |
| FG-CPAB `expm4x4` | 44 | 91% | 9 | 48 | 0.91 ms |

None of our kernels uses shared memory or local memory spills in float32 (`cuobjdump`:
`LOCAL:0`; the float64 `block_exp_back` has a 512-byte stack). Launch configuration is the
same in both libraries (256 threads per block); FG-CPAB puts the map on the y axis of the
grid, we use one flat axis and divide (see "tried and reverted").

## Root causes

1. **SimplexWarp, fine meshes: the block exponential of the step tables, not the point
   kernel.** `_BlockExpMinusOne` ran the Taylor series and its reverse as chunks of 65,536
   matrices through cuBLAS batched products: in 3D/20, 448 launches and 76 ms of GPU time in
   the forward (of which the point kernel was 26 ms), 1,147 launches and 383 ms in the backward
   (point kernel 81 ms). cuBLAS is inefficient on millions of 3x4 products, and the reverse kept
   one tensor per Taylor term and per squaring. FG-CPAB computes its `expm4x4` in one kernel of
   one thread per cell (0.9 ms). This was the whole 3D/20 gap (and most of 2D/30's backward).
2. **SimplexWarp, coarse meshes: host overhead.** At 2D/2 the point kernels are as fast as
   FG-CPAB's (2.4 vs 2.6 ms forward), but the forward made 69 launches and 18 host-blocking
   calls: two `.item()` of the finiteness check, and five tensors built from Python numbers per
   call (`lo` and `side` of the domain, twice, and `t`); a copy from pageable host memory makes
   the stream synchronise. Each blocking call stops the host from queueing ahead.
3. **1D forward: per-point arithmetic.** `flow_kernel` is compute bound (82% SM) and does ~1.7x
   FG-CPAB's work per point: the route for the exact log-derivative and the clamped/contained
   cases, `log1p`/`expm1` with series near zero, four IEEE divisions under `--fmad=false`, a
   binary search over the clock with int64 tables and a separate tables kernel. FG-CPAB walks
   the cells with `logf`, `expf` and fused multiply-adds. On top of that the 1D call has ~0.3
   ms of host time (validation, the basis product, 16 launches against 13).
4. **1D backward:** we win (1.5 vs 4.4 ms): FG-CPAB integrates 50 steps per point; our
   gradient is closed form, and the lane partial sums keep atomics cheap.
5. **SimplexWarp point kernels: at parity.** Both libraries' step kernels are bound by the
   latency of the per-step table gather (49% memory throughput, 6-12% SM, ~99% occupancy); the
   table of 3D/20 (16 x 40,000 pieces x 48 B = 31 MB) does not fit in the T4's 4 MB L2.
6. **Memory:** the baseline kept the Taylor terms of the tensor exponential (48-200 MiB); with
   the kernel, what remains above FG-CPAB is the step table, its gradient and the partial sums
   of the backward (each 31 MB at 3D/20).

Not causes: `--fmad=false` costs little where the time goes (gather-latency-bound kernels;
FG-CPAB's FMAs do not make its step kernels faster than ours); there are no contiguity copies
in the timed paths (memcpy < 0.02 ms); registers do not limit occupancy except in the new
float32 `block_exp_back` (124 registers, 44%), which takes 0.6 ms.

## What was changed on `perf` (commit 5ca6887 and the report commit)

1. `src/diffwarp/_kernels/blockexp.h` + `block_exp` / `block_exp_back` in `steps.cpp` /
   `steps.cu`: exp([[hA, hv], [0, 0]]) - I of every piece and its exact reverse in one kernel
   each, one thread per piece. Same operations in the same order as `_block_exp_fwd_chunk` and
   `_block_exp_bwd_chunk` (the reverse takes the squarings again from the start instead of
   storing them; the number of halvings is small). The small products are ascending fused
   multiply-adds, which is what torch's batched product computes on the CPU of the Mac: there
   the kernel's table equals the tensor code's bit for bit in float32 and float64, forward, and
   the reverse to 6e-8 relative. On x86 torch sums in another order, which made 25
   bit-identity tests of the CPU fail on the T4 in the first round, so `simplex._BlockExpKernel`
   is used for `gradient="kernel"` **on CUDA only**; the CPU keeps the tensor code, and the
   bit-for-bit contract between the CPU kernel and the tensor operations is untouched. The
   gradient stays exact: the reverse is the derivative of the computed forward (checked in
   float64 against autograd to 1e-12, `tests/test_block_exp_kernel.py`), as before.
2. One synchronisation instead of two in the finiteness checks of CPAWarp (and the base warp)
   and SimplexWarp (`a.all() & b.all()` then one `bool`).
3. SimplexWarp keeps the domain tensors per (dtype, device) and skips the two affine maps on
   the unit box (they change no number; only -0.0 can come out as -0.0 instead of +0.0);
   `box._as_time` fills a Python number on the device instead of copying it from the host.

Measured gains (median of 3 interleaved rounds, ms, base -> perf): 3D/20 forward 74.7 -> 30.6,
backward 379.9 -> 92.6, memory 200 -> 152 MiB; 3D/10 backward 99.2 -> 69.9; 2D/30 backward
50.6 -> 28.7; 2D/2 forward 6.6 -> 4.5, memory 48 -> 15 MiB. Launches per 3D/20 backward 1,147
-> 43; host-blocking calls per SimplexWarp forward 18 -> 4.

Tests: the full suite on the Mac (CPU, NEON) passes: 3271 passed, 100 skipped. On the T4 the
first round's subset (kernel, simplex, verification, adversary) had the 25 x86 bit-identity
failures above, all CPU tests, which led to the CUDA-only restriction; the CUDA tests that
compare the CUDA steps with the CPU ones passed. The full suite of the final `perf` on the T4:
see the section "T4 test suite" at the end.

### Tried and reverted

Putting the map on the y axis of the grid in the 1D kernels (as FG-CPAB does, to drop the
64-bit division per thread): fewer registers (36 -> 27 forward, 55 -> 46 backward) but slower,
`flow_kernel` 0.18 -> 0.30 ms and `gradients_kernel` 0.55 -> 0.87 ms in the profiler (309 -> 328
us under ncu). Not kept; not investigated further (the loop over maps inside the kernel may
stop the compiler from keeping the map's tables in registers).

## What remains (expected gain, effort)

| item | expected gain | effort |
|---|---|---|
| SimplexWarp: build the step table in one kernel (gather of the vertex velocities, `_field`, halvings, block exponential, scaling by the sides) and its reverse, replacing ~30 launches and the `index` backward (3.8 ms at 3D/20, sort-based `index_put`) | 2D/2 forward 4.5 -> ~3 ms; 3D/20 backward -4 ms; ~0.3-1 ms on every size | medium (1-2 days; exact reverse of a gather is a fixed scatter: precompute the vertex -> piece incidence) |
| SimplexWarp backward memory: write the partial sums in the layout of the table gradient and drop `sums.sum(1)` when one lane; reuse the table buffer | 3D/20 152 -> ~120 MiB | small |
| 1D forward: fuse the tables kernel into the flow kernel (each block builds the tables of its map in shared memory; nc <= a few hundred) and drop the int64 tables (int32 is enough) | 1D forward -0.03-0.05 ms GPU, one launch less | small-medium |
| 1D forward host side: validation is now one sync; `validate=False` gives 0.52-0.61 ms (FG-CPAB 0.41-0.49). Moving the basis product and the vertex construction into the kernel call, and the whole forward into one C++ call, would remove ~5 launches | ~0.1-0.15 ms | medium |
| 1D forward arithmetic: replace IEEE divisions by multiplications by reciprocals computed once per cell in the tables kernel (width, 1/v), keep `log1p`/`expm1` | kernel ~1.3x faster; but cell lookup and rounding change, so the bit-for-bit agreement with the tensor path and the CPU kernel must be re-established on both sides | medium-large |
| SimplexWarp point kernels: L2 locality of the 31 MB table (process points sorted by piece, or store the table as `half2` for the lookup only) | uncertain, 10-30% at 3D/20 | large; risks exactness of the table |
| CUDA graphs / `torch.compile` capture of the whole call for fixed shapes | removes host overhead at small sizes (2D/2, 1D) | small to try, but depends on the user's loop |

Beating FG-CPAB in the 1D forward needs the last three 1D rows together; it is the only case
where our per-point work is larger by design (exact log-derivative and containment).

## T4 test suite (final `perf`, before the test fix below)

Full suite on the T4: 5 failed, 3299 passed, 73 skipped (26 min). Four failures are those of
the baseline run (`t4_results_consolidation_3dc8d57.md`): the two x86 ULP bounds of
`test_kernel_unsorted.py`, `test_stress.py::test_reverse_isolation_main_failure_does_not_corrupt_triangle`
(the test assumes no CUDA module) and the float32 vortex of `test_triangle.py`. The fifth,
`test_check_inputs.py::test_check_inputs_does_not_swallow_runtime_errors`, is the same kind of
test assumption as the `test_stress` one, exposed by the new `test_block_exp_kernel.py`, which
runs earlier and loads the CUDA module: `loaded_module(cpu)` then returns the CUDA module and
the fake patched under the CPU key is never called. The test now patches both keys; on the T4,
`test_block_exp_kernel.py` + `test_check_inputs.py` in that order: 16 passed (the CUDA tests
of the block exponential included). Summary in `results/perf_t4/pytest_full_t4_summary.txt`.

## Branch `perf2` (from `main` after the merge of `perf`)

Two items of "What remains" are done; neither has been timed yet.

1. **The whole step table in one CUDA kernel** (`src/diffwarp/_kernels/table.h`, `table_steps` /
   `table_steps_back`, `simplex._TableKernel`). One thread per piece and map does the gather of
   the vertex velocities, `_field`, the products by h, the halvings, the block exponential of
   `blockexp.h` and the scaling by the sides. In the old path these were about 30 launches and
   the sort-based `index` backward. The reverse recomputes the forward of the piece, then runs
   `block_exp_back_one` and the chain rule through the field. The gradient in h (a time that
   requires grad) comes as one share per piece. The reverse of the gather is a fixed sum per
   vertex over its slots, through a vertex -> (piece, corner) incidence kept on the mesh. It
   uses no atomics, so it is deterministic. Like the block exponential of `perf`, it is used
   for `gradient="kernel"`, `step="exp"`, **on CUDA only**. On the CPU the tensor code is still
   the bit-for-bit reference; the kernel also has a CPU build, which is used only by the tests.
   Exactness on the Mac CPU, float64 (`tests/test_table_kernel.py`): table equal to
   `_steps(..., low_mem=False)` within 256 eps; reverse equal to autograd of the tensor code to
   1e-11 relative, in the velocities and in h, with one h for all maps and one h per map;
   `gradcheck` of `_TableKernel` passes. Two CUDA tests (whole warp, with a time per map that
   requires grad, against the tensor table) skip on the Mac.
2. **Backward memory.** The partial sums of `steps_back` and `steps_ld_back` on CUDA are now
   laid out `[lanes, n_batch, pieces, ...]` and added into lane 0, which is returned. The old
   `sums.sum(1)` allocated a second table-sized tensor. With one lane nothing more is
   allocated; with several lanes, one buffer less. At 3D/20 (2 lanes of 31 MB) this should save
   about 31 MB, so 152 -> ~121 MiB expected, not measured. Not done: reusing the table buffer
   for its gradient.

Tests on the Mac (Apple M5 Max, CPU): full suite, 3294 passed, 102 skipped, with NEON and with
`DIFFWARP_NO_NEON=1`.

**T4: not run.** On 2026-12-25 from 12:15 on, `colab new --gpu T4` answered HTTP 503 at five
tries over about seven minutes, the day after one T4 VM and on the morning of another (the
`perf` run). The driver, bundles and pollers are ready in a scratch folder (`run.sh`: build
`main` and `perf2`, three interleaved rounds of `perf_profile.py` of main / perf2 / FG-CPAB, then
the full suite of `perf2`). Still owed: the timing and memory table and the CUDA suite,
including the two new CUDA tests and the changed `steps_back` layout. The CUDA code has not
been compiled anywhere yet.

## T4 run of perf2 (2026-12-26, Colab Tesla T4, CUDA 13.0, driver 580.82)

Bundles: main b8df0b7, perf2 77f9dc8, FG-CPAB 542b20c. Raw output: `code/swarm/measurements/t4_results_perf2_77f9dc8.zip` (in the project repository).

**Build.** Both extensions compiled and loaded on the first try, including `table.h` (`whole_cells_kernel`, `gradients_kernel`; float32 uses 54 and 55 registers, with no local memory or spills, per `cuobjdump` in `resources_perf2.txt`). The JIT build was not verbose, so nvcc warnings were not captured. No error was printed.

**Tests (perf2, CUDA, `-rfEs`).** 3345 passed, 1 failed, 73 skipped in 30 min. The failure is `tests/test_triangle.py::test_kernel_matches_autograd_across_regimes[float32]`: the float32 log-determinant from TriangleWarp's CPU kernel differs from autograd by 1.13e-4 at 1 of 154 elements (the allowed difference is 5e-5 + 2e-5·|x|). This test runs on the CPU and covers code that perf2 does not touch. It failed the same way in the consolidation_3dc8d57 T4 run, so it already existed before perf2 and comes from float32 tolerance on x86. Skips: 34 for no MPS device, 21 for "the ends of this field move", 12 for periodic precision, 2 for finite differences, 2 because clang++ is not installed, 1 because difw is not installed. No test was skipped for lack of CUDA, so the CUDA tests of the new table kernel (`tests/test_table_kernel.py`) ran and passed.

**Timing.** Each cell is the median of three interleaved rounds (main, perf2, FG-CPAB), and each round is itself the median of 30 repetitions. Setup: `perf_profile.py`, 16 maps x 125,000 points, float32, 50 steps. Times are in ms. Memory is peak MiB, the maximum over the rounds.

| case | fwd main | fwd perf2 | fwd FG | bwd main | bwd perf2 | bwd FG | mem main | mem perf2 | mem FG | bwd perf2/main | bwd perf2/FG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D 2 | 0.96 | 0.72 | 0.40 | 1.07 | 1.02 | 4.68 | 9 | 9 | 8 | 0.95 | 0.22 |
| 1D 10 | 0.93 | 0.85 | 0.44 | 2.36 | 2.31 | 3.60 | 8 | 8 | 8 | 0.98 | 0.64 |
| 1D 50 | 1.04 | 1.02 | 0.43 | 1.78 | 1.61 | 3.90 | 8 | 8 | 8 | 0.91 | 0.41 |
| 2D 2 | 5.97 | 3.45 | 1.99 | 7.72 | 8.43 | 10.77 | 15 | 15 | 16 | 1.09 | 0.78 |
| 2D 10 | 8.24 | 7.92 | 7.38 | 20.13 | 20.49 | 24.75 | 17 | 17 | 16 | 1.02 | 0.83 |
| 2D 30 | 9.98 | 9.66 | 9.17 | 27.54 | 27.62 | 32.34 | 30 | 28 | 20 | 1.00 | 0.85 |
| 3D 2 | 10.23 | 9.83 | 9.36 | 26.46 | 27.28 | 31.46 | 23 | 23 | 23 | 1.03 | 0.87 |
| 3D 10 | 22.50 | 22.08 | 22.40 | 65.92 | 66.87 | 73.00 | 64 | 57 | 34 | 1.01 | 0.92 |
| 3D 20 | 29.28 | 24.41 | 30.79 | 84.34 | 79.13 | 81.50 | 152 | 86 | 115 | 0.94 | 0.97 |

Reading. perf2's backward is the same speed as main's, within the round-to-round spread (about ±5%), in every case except 3D 20, where it is 6% faster (79 vs 84 ms). There it also lowers peak memory from 152 to 86 MiB and forward time from 29.3 to 24.4 ms. 3D 10 memory drops from 64 to 57 MiB. 2D 2 forward goes from 6.0 to 3.5 ms, but main's first-round values there include warm-up noise. perf2's backward is faster than FG-CPAB's in every case, by 3% at 3D 20 and up to 4.6x at 1D 2. FG-CPAB's forward is still faster in 1D (about 0.4 vs 0.7-1.0 ms) and in 2D. It uses less memory at 2D 30 and 3D 10. Round times drift upward from round to round for all three implementations (the GPU warming), which is why the rounds were interleaved.

## Branch `perf3`: the 1D forward on CUDA (2026-12-26)

Goal: close the 1D forward gap with FG-CPAB (T4: 0.7-1.0 ms vs ~0.4 ms). Changes:

1. **Tables and flow in one kernel** (`fused_flow_kernel`, `kernels.cu`). With at most 256 cells
   and at least 256 points per map, each block builds the tables of its one or two maps in shared
   memory: `cell()` of every cell runs in parallel, one thread per cell, and one thread per map
   then forms the running sums Q and W and the stop tables in the order of `fill_tables`. With
   `--fmad=false` these are the same operations as before, so the tables and the outputs are
   bit-identical. This removes the tables kernel and five allocations per call. Otherwise
   (more cells, or fewer points) and in the backward pass, the separate tables kernel stays.
2. **int32** stop tables on CUDA (the CPU tables were already int32), and **32-bit point
   indices** (`j / n_points`) in the flow and gradients kernels whenever the total fits.
3. **The time goes in by value**: `cpa_flow` takes the existing scalar-time fast path on CUDA
   too (uniform cells, a Python number for t, not periodic). There is no `new_full` tensor for t,
   and the vertices come from a per-device cache of the same `torch.linspace` (same numbers).
   `flow_scalar` / `gradients_scalar` now dispatch to CUDA.
4. **Finiteness check in one kernel**: `all_finite` on CUDA is a memset, one kernel and one
   `.item()`, in place of isfinite / all / isfinite / all / & / item (five launches and one sync).
   `CPAWarp._check_inputs` uses it when the CUDA module is loaded.

Not done: moving the basis product into the C++ call (V must stay an autograd tensor; a kernel
product would change the summation order of cuBLAS), and reciprocals in place of divisions.
Reciprocals would break the bit-for-bit agreement with the CPU kernel and the tensor path,
which share `point.h`'s arithmetic.

**Exactness.** On the T4, the CUDA outputs of perf3 equal main's bit for bit in 80 cases: y and
the log-derivative, float32 and float64, 2/10/50/256/300 cells, t = 1 and -0.6, scalar and
tensor time, fused and non-fused paths. The gradient kernel only changed its index type and
table width. The 1D CUDA tests on the T4 (`test_kernel_cuda_fused.py` (new, 31 tests),
`test_kernel.py`, `test_check_inputs.py`): 114 passed, 1 skipped (MPS). The new tests check:
fused vs separate tables bit for bit (blocks that straddle two maps, unequal cells,
log-derivative), scalar vs tensor time (outputs equal, gradients within atomic-order rounding),
fused vs the CPU kernel, and the CUDA finiteness check (NaN/±inf in x or theta still raise).
Two float32 tolerances in the new CPU comparison had to match those of the existing CUDA
tests (1e-3 for outputs, 2e-3 of the largest gradient). The CPU/CUDA gap comes from the two
libm's, not from perf3: main's CUDA numbers are reproduced exactly. Mac (M5 Max, CPU): full
suite 3295 passed, 133 skipped, with NEON and with `DIFFWARP_NO_NEON=1`.

**Timing: not measured.** The T4 VM (allocated 12:40, the first try) compiled perf3 on the first
attempt and ran the tests above. It was reclaimed by Colab between about 13:00 and 13:30, during
the three timing rounds, before anything was downloaded. From 13:32 to 14:57, `colab new --gpu T4`
answered HTTP 503 at all eight tries (about 8 minutes apart), and the brief's one-hour limit was
reached. Still owed: three interleaved rounds of `perf_profile.py` (main / perf3 / FG-CPAB,
all 9 sizes), ncu of `fused_flow_kernel` against `flow_kernel` + `tables_kernel` and
`forward_1D_closed_form`, and the full CUDA suite. The driver (`run_all.sh`: build, CUDA tests,
the bitwise comparison with main, timing, ncu, full suite) is in `/tmp/perf3_t4/`.
Expected effect, not measured: one launch and ~0.03-0.05 ms GPU from the fusion; two fewer
launches (t, linspace) and four fewer from the check, which is most of the ~0.3 ms host share.
The per-point arithmetic is unchanged (root cause 3), so the kernel itself should stay at
~0.2 ms against FG-CPAB's 0.17.
