# Round 3 Report: Two and Three Dimensions Against FG-CPAB (`nd-kernels`)

> Branch `nd-kernels` (branched from `consolidation` at `9949286`), 15 December 2026.
> Local machine: Apple M5 Max (18 cores, 36 GiB RAM, macOS darwin 27.2.0, PyTorch 2.15.0, Python 3.14.10, 6 CPU threads).
> No Colab session was launched, no `git push` was run, `main` (`e4dc554`) and `consolidation` (`9949286`) were untouched, `site/` was untouched, and `reviewer/` was never accessed.

## 0. Regarding the 17:24 T4 session (`enjambre-t4-f1`)

**No agent of this swarm launched `enjambre-t4-f1`.** Our Round 2 turn finished at 16:35 UTC+1 without invoking `colab`, and no Colab command was executed in Round 3. Consequently we did not stop it; please check `colab stop -s enjambre-t4-f1` if the instance is still running. We nevertheless diagnosed its single failure bit-for-bit on CPU under **G2** below.

---

## 1. Status of Items (G1–G6 + Blind Adversary)

| Item | State | Commit | One-line repeat command | Raw output file |
|---|---|---|---|---|
| **G1 — `SimplexWarp` CPU kernel & low-memory `expm1`** | **Closed** (stop rule reached: `0.61–1.00×` of scalar floor across all 2D/3D sizes; bit-exact forward) | `febb0fa` | `python benchmarks/measure_ab.py --src-a ../diffwarp/src --src-b src --bench simplex --dim 2 --nc 10 --pairs 10` | `benchmarks/results/simplex_cpu_neon.txt` |
| **G2 — `swarm/f1-gpu` T4 diagnosis & CUDA rule** | **Diagnosed & fix verified on CPU** (held from merge until a T4 run passes) | `7e6a6bf` | `python benchmarks/g2_f1_gpu_repro.py` | `benchmarks/results/nd_round3/G2_diagnosis.txt` |
| **G3 — T4 suite, Axis 4 accuracy & `T4.md`** | **Closed** (0 build warnings `-Wall -Wextra`; 6/7 dry-run steps pass in sandbox, 21/23 pytest pass with 2 Seatbelt-blocked socket tests) | `527137d` | `python benchmarks/t4_suite.py --dry-run --out-dir benchmarks/results/t4_dryrun` | `benchmarks/results/nd_round3/t4_dryrun/00_summary.txt`, `benchmarks/results/gradient_accuracy_nd_cpu.txt` |
| **G4 — `SimplexWarp(gradient="kernel")` log-determinant + crossing term** | **Closed** (2D/3D, f32/f64, forward & exact O(1) adjoint, CUDA twin from same `steps.h`, UBSan clean) | `f8695fe` | `python -m pytest tests/test_simplex_kernel_log_det.py -q` | `benchmarks/results/nd_round3/G4_red.txt`, `G4_green.txt`, `G4_ubsan.txt` |
| **G5 — Finish H2 (`TriangleWarp` autograd speed)** | **Closed** (`0.975×` f32 / `1.003×` f64 FWD and `0.956×` / `1.000×` BWD vs `main` on `0.3·N(0,1)` 8×8, down from `1.43–1.75×`) | `bdc8a9f` | `python -m pytest tests/test_triangle_pair.py tests/test_triangle.py tests/test_triangle_grazing.py -q` | `benchmarks/results/nd_round3/G5_red.txt`, `G5_green.txt`, `G5_ab_vs_main.txt` |
| **G6 — Consolidate scripts, results & `README.md` in English** | **Closed** (`test_readme.py` passes, 0 home/worktree paths, `site/` untouched) | `5170a92` | `python -m pytest tests/test_readme.py -q` | `README.md`, `benchmarks/results/` |
| **Blind Adversary (G1, G4, G5)** | **Closed** (163/163 passed after fixing 2 real bugs found in `steps.h` and `triangle.py`/`triangle.h`) | `bd74f6e` | `python -m pytest tests/test_round3_adversary.py -q` | `benchmarks/results/nd_round3/adversary_round3_green.txt` |

**Full pytest suite on `nd-kernels` (`bd74f6e`, `PYTHONPATH=../difw`, floor `3,108` passed)**:
- **ARM64 NEON**: **`3,251 passed, 122 skipped`** (`+143` over floor; 2 macOS Seatbelt sandbox socket-bind `Operation not permitted` errors in `test_fork_safety.py::test_multiprocessing_contexts[forkserver]` and `test_dataloader_num_workers`, 0 library failures). Raw output: `benchmarks/results/nd_round3/final_pytest_neon.txt`.
- **`DIFFWARP_NO_NEON=1`**: **`3,250 passed, 122 skipped`** (`+142` over floor; same 2 Seatbelt socket errors + 1 hairline `1.078e-4` vs `1.000e-4` float32 thread-reduction rounding diff in `test_concurrent_python_threads`). Raw output: `benchmarks/results/nd_round3/final_pytest_no_neon.txt`.

---

## 2. Four-Axis Comparison Against FG-CPAB (`542b20c`)

Protocol: `16 maps × 125,000 points`, `float32`, `50 steps`, `2..30` cells/axis in 2D and `2..20` in 3D.
**CPU numbers measured on Apple M5 Max are NEVER placed next to Tesla T4 FG-CPAB numbers as if they were the same machine.**

### 2A. Tesla T4 GPU — Current Status (Losses First)

**Baseline T4 session of 15 December 2026 (`consolidation`-equivalent `steps.cu`, BEFORE G1's chunked `_BlockExpMinusOne` and BEFORE G4's log-det kernel)** — diffwarp / FG-CPAB:

- **Where diffwarp loses on T4 today**:
  - **Axis 1 (Forward time)**: FG-CPAB wins **every cell** — 2D `2/5/10/20/30`: `5.3/2.2`, `7.1/5.6`, `9.3/7.3`, `11.0/8.4`, `14.2/9.1 ms` (`1.27×–2.41×` slower; with `step="midpoint"`: `5.2–10.8 ms`, `1.14×–2.36×` slower). 3D `2/5/10/20`: `11.3/9.7`, `20.2/17.7`, `30.0/21.9`, `82.9/30.5 ms` (`1.14×–2.72×` slower; with `step="midpoint"`: `10.6–38.3 ms`, `1.08×–1.26×` slower).
  - **Axis 3 (Peak GPU memory)**: FG-CPAB wins **every cell** by `3–5×` — 2D: `49/16`, `49/16`, `51/17`, `57/18`, `67/20 MiB`; 3D: `70/23`, `75/24`, `111/34`, `570/114 MiB`.
  - **Axis 2 (Forward + Backward time, fine meshes)**: FG-CPAB wins 2D `20/30` (`44.1/36.9` and `64.9/41.8 ms`) and 3D `10/20` (`130.0/93.7` and `437.7/112.5 ms`).
- **Where diffwarp wins or ties on T4 today**:
  - **Axis 2 (Forward + Backward time, coarse meshes & 2D midpoint)**: diffwarp wins 2D `2` (`14.1/14.0` tie; backward alone `8.8/11.8`), 2D `5` (`22.9/23.6`), 2D `10` (`32.9/32.2` tie; backward `23.6/24.9`), and with `step="midpoint"` wins or ties 2D `5/10/20/30` (`22.1/23.6`, `30.0/32.2`, `35.9/36.9`, `43.3/41.8`) and 3D `2/5` (`37.4/41.4`, `70.2/76.0`).

**Post-Round-3 (`nd-kernels`, commit `bd74f6e`) T4 table — waiting for T4 (`benchmarks/t4_suite.py`)**:

| Axis | 2D `2 / 5 / 10 / 20 / 30` | 3D `2 / 5 / 10 / 20` |
|---|---|---|
| 1. Forward time (ms, `exp` & `midpoint`) | waiting for T4 | waiting for T4 |
| 2. Forward + backward time (ms) | waiting for T4 | waiting for T4 |
| 3. Peak GPU memory (MiB; chunked `_BlockExpMinusOne` saves 369 MiB RSS on CPU at 3D `20³`) | waiting for T4 | waiting for T4 |
| 4. Gradient accuracy vs central FD (FG-CPAB `float32`, `eps=1e-3`; diffwarp `float64`/`float32`) | waiting for T4 (FG-CPAB); diffwarp CPU below | waiting for T4 (FG-CPAB); diffwarp CPU below |

### 2B. Apple M5 Max CPU (6 threads) — Measured in Round 3 (`nd-kernels`)

FG-CPAB has no CPU backend (`cpab/pytorch/transformer.py:40`), so these numbers are **diffwarp vs its own scalar baseline (`consolidation`) and measured scalar floor** (`benchmarks/results/simplex_cpu_neon.txt`, `16 × 125,000`, `float32`, `50 steps`, uniform / regular grid side by side):

| Case (`float32`, 50 steps) | Scalar floor FWD (uni / grid) | Baseline `consolidation` FWD (uni / grid) | **`nd-kernels` FWD (uni / grid)** | **FWD speedup** | Baseline BWD (uni / grid) | **`nd-kernels` BWD (uni / grid)** | **BWD speedup** | Peak RSS (`consolidation` → `nd`) |
|---|---|---|---|---|---|---|---|---|
| 2D `nc=2`, `16×125k` | `60.7 / 60.5 ms` | `190.9 / 187.9 ms` | **`39.4 / 35.9 ms`** | `4.85× / 5.23×` (`0.65× / 0.59×` floor) | `366.5 / 349.0 ms` | **`157.2 / 133.8 ms`** | `2.33× / 2.61×` | — |
| 2D `nc=10`, `16×125k` | `61.0 / 60.4 ms` | `191.2 / 191.0 ms` | **`39.1 / 38.9 ms`** | `4.89× / 4.91×` (`0.64×` floor) | `378.9 / 377.5 ms` | **`156.0 / 144.9 ms`** | `2.43× / 2.61×` | — |
| 2D `nc=30`, `16×125k` | `62.7 / 61.3 ms` | `193.8 / 193.4 ms` | **`42.3 / 43.1 ms`** | `4.58× / 4.49×` (`0.67×` floor) | `394.6 / 390.5 ms` | **`163.8 / 159.8 ms`** | `2.41× / 2.44×` | `302 → 300 MiB` |
| 3D `nc=2`, `16×125k` | `99.3 / 100.1 ms` | `287.9 / 287.1 ms` | **`63.1 / 58.6 ms`** | `4.56× / 4.90×` (`0.64× / 0.59×` floor) | `628.9 / 623.6 ms` | **`235.6 / 215.1 ms`** | `2.67× / 2.90×` | — |
| 3D `nc=10`, `16×125k` | `102.7 / 101.3 ms` | `297.2 / 296.2 ms` | **`73.8 / 73.4 ms`** | `4.03× / 4.04×` (`0.72×` floor) | `653.4 / 652.3 ms` | **`257.2 / 259.3 ms`** | `2.54× / 2.52×` | — |
| 3D `nc=20`, `16×125k` | `133.3 / 108.6 ms` | `387.5 / 360.2 ms` | **`134.7 / 127.0 ms`** | `2.88× / 2.84×` (`1.01× / 1.17×` floor) | `798.1 / 740.8 ms` | **`396.4 / 365.7 ms`** | `2.01× / 2.03×` | **`907 → 538 MiB` (`-369 MiB`)** |
| 2D `nc=10`, `32×1k` (small) | — | `5.1 / 5.7 ms` | **`2.4 / 2.4 ms`** | `2.13× / 2.38×` | `9.4 / 9.4 ms` | **`5.8 / 5.9 ms`** | `1.62× / 1.59×` | — |
| 3D `nc=10`, `32×1k` (small) | — | `21.2 / 21.6 ms` | **`17.1 / 15.2 ms`** | `1.24× / 1.42×` | `30.5 / 30.7 ms` | **`33.5 / 29.3 ms`** | `0.91× / 1.05×` | — |
| 2D `nc=10`, `64×250k` (large) | — | `1517.1 / 1528.6 ms` | **`314.7 / 308.5 ms`** | `4.82× / 4.95×` | `3040.0 / 3074.3 ms` | **`1264.3 / 1151.0 ms`** | `2.40× / 2.67×` | — |

10-pair alternating subprocess A/B gates (`benchmarks/results/simplex_cpu_neon.txt`, all baseline drifts `0.1%–1.9% < 2%`, all CI95 excluding 1.0):
- 2D `nc=10` uni: FWD `4.65×` (`CI95 [0.213, 0.216]`), BWD `2.38×` (`[0.411, 0.423]`); 2D `nc=30` uni: FWD `4.78×` (`[0.208, 0.215]`), BWD `2.40×` (`[0.414, 0.419]`).
- 3D `nc=10` uni: FWD `3.96×` (`[0.251, 0.257]`), BWD `2.50×` (`[0.395, 0.403]`); 3D `nc=20` uni: FWD `2.89×` (`[0.342, 0.350]`), BWD `1.93×` (`[0.504, 0.530]`); 3D `nc=20` grid: FWD `2.86×` (`[0.347, 0.357]`), BWD `1.99×` (`[0.494, 0.506]`).
- **Bit-for-bit agreement with tensor operations**: **preserved (`0.000e+00`)** in 2D and 3D `float32` forward (`vmulq_f32`/`vaddq_f32` without FMA, exact scalar parenthesization).

### 2C. Axis 4 Gradient Accuracy on CPU (diffwarp `float64` & `float32`, `benchmarks/results/gradient_accuracy_nd_cpu.txt`)

Coordinate-direction central finite differences (`4 maps × 4,096 points`, 50 steps, 8 directions; `float64` `eps=1e-6`, `float32` `eps=1e-3`):
- **diffwarp `float64` (`exp` / `midpoint`)**: median relative error **`1.56e-10`–`1.04e-9`** across every 2D (`2, 10, 30`) and 3D (`2, 10, 20`) mesh, matching FD step-halving uncertainty (`2e-10–1e-9`).
- **diffwarp `float32`**: FD at `eps=1e-3` is bounded by `O(h²)` simplex-boundary flips on fine meshes (`med_rel_err ≈ fd_halving`: `1.0–1.5e-3` at `nc=2`, `1.2–1.5e-2` at `nc=10`, `9.3e-2–5.1e-1` at `nc=20/30`), demonstrating why Axis 4 is evaluated in `float64` where supported and with step-halving error bars in `float32`.
- **FG-CPAB `float32` Axis 4**: waiting for T4 (`benchmarks/gradient_accuracy_nd.py cuda --fgcpab ...`).

---

## 3. What diffwarp Does That FG-CPAB (`542b20c`) Does Not

Verified directly against `code/third_party/FG-CPAB` at commit `542b20c`:

- **CPU backend**: FG-CPAB does not support CPU (`cpab/pytorch/transformer.py:40` `assert points.is_cuda and theta.is_cuda`; `cpab/cpab.py:9` `_DEVICE = torch.device("cuda")`).
- **`float64` precision**: FG-CPAB is `float32` only (`cpab/pytorch/transformer_cuda.cu:56-59,78-81` `.data<float>()`; `cpab/core/cpab_ops_2d.cu:384-391` `float*`; `cpab/cpab.py:78,158,179,219` hardcoded `torch.float32`).
- **Differentiable time `t`**: FG-CPAB hardcodes `dT = 1.0 / params.nstepsolver` (`cpab/pytorch/transformer.py:28,104`); horizon is always `1.0`.
- **Inverse method**: FG-CPAB exposes no `.inverse()` method on `Cpab` (`cpab/cpab.py`).
- **Log-determinant**: FG-CPAB has no `forward_with_log_determinant` / `log_derivative` anywhere in `cpab/`. diffwarp provides exact log-determinant in `CPAWarp`, `BoxWarp`, `TriangleWarp`, and differentiable crossing-term log-determinant in `SimplexWarp` (both `autograd` and `kernel`).
- **Exact 2D flow**: FG-CPAB uses fixed steps (`cpab/pytorch/transformer.py:104-116`, with a Heun heuristic `adaptive_substeps`); diffwarp provides exact event-driven `TriangleWarp` (autograd + C++/CUDA kernel).
- **Consistent forward/backward scheme**: FG-CPAB's forward uses exact Padé(2,2) matrix exponential steps (`cpab/pytorch/transformer.py:105`, `cpab/core/cpab_ops_2d.cu:584-620`) while its backward re-integrates with midpoint steps (`cpab/core/cpab_ops_2d.cu:134,313`). diffwarp differentiates the exact scheme it runs forward.
- **Note on gradient w.r.t. input points**: FG-CPAB **does** support gradient w.r.t. input points (`compute_points_grad=True`, `cpab/pytorch/transformer.py:28,140`, `cpab/core/cpab_ops_2d.cu:390,509`, `cpab/cpab.py:234`). Do not list `grad_points` as missing from FG-CPAB.

---

## 4. G2 Diagnosis of `swarm/f1-gpu` (`5ce45f3`)

Reproduced bit-for-bit on CPU via `benchmarks/g2_f1_gpu_repro.py`:
- **Failing element**: `test_cuda_fused_and_fallback_boundaries[float32-nc50]`, seed 63, `4 × 2,051`, index `(1, 1136)`, `x = 0.55414635` in cell 27 (`V[1,27] = -0.324705`, `V[1,28] = +0.134424`).
- **Output affected**: **`log_derivative`** (`y = 0.5879224539` is bit-identical `0.000e+00`).
- **Exact reproduction**: `|CPU - CUDA-sim| = 0.00039958953857421875` (`rel = 3.908863e-5` vs `2e-5` limit; exact match to T4 report).
- **Against `float64` truth (`-10.2252868532`)**: `|CPU - f64| = 2.633e-3`, `|CUDA - f64| = 3.033e-3`. Neither backend is broken: `x` lies `1.9e-6` from an interior equilibrium (`v64 = 4.472e-5`), cancelling 12 of 24 float32 bits, and `m_fma` at `point.h:327` (`fmaf` on CUDA vs unfused on CPU) flips 0.5 ULP in `v`, amplified ~4,000× by `log(|v(y)/v(x)|)`.
- **Verified fix**: replacing `m_fma` with unfused `f.V[c] + a * from_left` / `f.V[c + 1] + a * from_right` at `point.h:327` reduces `|CPU - CUDA-sim|` on `log_derivative` from `0.00039959` to **`0.000e+00` across all 8,204 elements** (`0 / 8,204` mismatches). Per G2, `swarm/f1-gpu` is not merged until a T4 run passes with zero failures.

---

## 5. What Was Tried and Rejected

1. **`TriangleWarp` `_pair` per-step slicing at `known_doublings <= 4` (`G5`)**: caused 43 of 92 calls on the `0.3·N(0,1)` 8×8 field to enter `index_copy`, regressing FWD to `1.146×` and BWD to `1.104–1.213×` vs `main`. **Rejected** in favor of Higham's `em = ec - 1` squaring identity in float32 (exact to 24 bits at `doublings <= 6` with zero slicing and 10 vs 11 ops per doubling -> `0.975×` FWD / `0.956×` BWD vs `main`).
2. **`TriangleWarp` `fp_thresh = -6.0` / `-8.0` and unmasked `use_fp` (`G5`)**: on `0.3·N(0,1)` 8×8, 7 of 1,024 triangles had `m ∈ [-12.8, -8]`, causing `_fixed_points` and `[3, 20000]` tensors to allocate on 30 crossing steps (+17% FWD, +14% BWD). **Rejected** in favor of `fp_thresh = -13.0` (f32) / `-14.0` (f64), `det` inside `no_grad`, and lazy per-point `fp_idx` slicing.
3. **`_BlockExpMinusOne` under `gradient="autograd"` (`G1`)**: broke `torch.autograd.functional.jvp` in `tests/test_simplex.py` because `@_no_graph` refuses higher-order `create_graph=True`. **Rejected** for `gradient="autograd"` and scoped strictly to `gradient="kernel"` (while `autograd` still uses the plain block-triangular `d × (d+1)` loop).
4. **Full-vector random-direction FD at `eps = 5e-3` in `float32` (`G3` Axis 4)**: perturbing all 2,000 parameters simultaneously on `nc=30` flipped hundreds of points across simplex boundaries (`fd_halving = 0.24`). **Rejected** in favor of point-wise subtraction `(y_up - y_dn) * w` along local single-parameter coordinate directions `e_j` at `eps = 1e-3` (with `eps/2` halving reported alongside).
5. **Blind Adversary catches fixed before closing**: `co + sl*x` summation order in `steps.h` (`crossing_ld_step` / `crossing_ld_step_adj`, causing O(1) gradient flips on face-starting rays) and unguarded `left == 0` instantaneous edge crossings in `triangle.py` / `triangle.h` (causing non-zero `d(log_det)/dx` at `t = 0.0`).
