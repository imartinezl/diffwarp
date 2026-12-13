/**
 * The little optimisation that some figures do in the page, with no DOM: Adam as PyTorch
 * defines it, gradients by differences, a least-squares fit, and the maps and the signal of
 * the studies in `benchmarks/` of the library.
 *
 * The library differentiates with autograd; here the gradient of a loss is the difference of
 * the loss between two nearby points, one parameter at a time, which is enough for a few
 * dozen parameters. `tests/warp-core.test.mjs` compares a descent made here with the same
 * descent made with the library.
 */

/** The gradient of `loss` at `params`: central differences with a step h. */
export function gradient(loss, params, h = 1e-6) {
  const at = Float64Array.from(params);
  const out = new Float64Array(params.length);
  for (let k = 0; k < params.length; k++) {
    const kept = at[k];
    at[k] = kept + h;
    const above = loss(at);
    at[k] = kept - h;
    const below = loss(at);
    at[k] = kept;
    out[k] = (above - below) / (2 * h);
  }
  return out;
}

/** Adam with the defaults of `torch.optim.Adam`. `step(params, gradient)` changes `params` in place. */
export class Adam {
  constructor(size, rate, { beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8 } = {}) {
    Object.assign(this, { rate, beta1, beta2, epsilon, steps: 0 });
    this.mean = new Float64Array(size);
    this.square = new Float64Array(size);
  }

  step(params, grad) {
    this.steps++;
    const { rate, beta1, beta2, epsilon, mean, square } = this;
    const fixMean = 1 - beta1 ** this.steps;
    const fixSquare = 1 - beta2 ** this.steps;
    for (let k = 0; k < params.length; k++) {
      mean[k] = beta1 * mean[k] + (1 - beta1) * grad[k];
      square[k] = beta2 * square[k] + (1 - beta2) * grad[k] * grad[k];
      params[k] -= (rate * (mean[k] / fixMean)) / (Math.sqrt(square[k] / fixSquare) + epsilon);
    }
  }
}

/**
 * The parameters that make `residuals(params)` smallest in the sum of their squares, from
 * `start`: the Levenberg-Marquardt method, with the Jacobian by differences. A local method:
 * what it finds from the identity, which need not be the best fit there is.
 */
export function leastSquares(residuals, start, { iterations = 60, h = 1e-7 } = {}) {
  let params = Float64Array.from(start);
  let r = residuals(params);
  let cost = r.reduce((sum, v) => sum + v * v, 0);
  let damping = 1e-3;
  const P = params.length;
  for (let iteration = 0; iteration < iterations; iteration++) {
    const J = Array.from({ length: P }, (_, k) => {
      const moved = Float64Array.from(params);
      moved[k] += h;
      const rk = residuals(moved);
      return Float64Array.from(rk, (v, i) => (v - r[i]) / h);
    });
    const JtJ = Array.from({ length: P }, (_, a) => Float64Array.from({ length: P }, (_, b) => J[a].reduce((sum, v, i) => sum + v * J[b][i], 0)));
    const Jtr = Float64Array.from({ length: P }, (_, a) => J[a].reduce((sum, v, i) => sum + v * r[i], 0));
    let improved = false;
    for (let attempt = 0; attempt < 12 && !improved; attempt++) {
      const step = solve(JtJ.map((row, a) => Float64Array.from(row, (v, b) => (a === b ? v * (1 + damping) + 1e-12 : v))), Jtr);
      const trial = Float64Array.from(params, (v, k) => v - step[k]);
      const rTrial = residuals(trial);
      const costTrial = rTrial.reduce((sum, v) => sum + v * v, 0);
      if (Number.isFinite(costTrial) && costTrial < cost) {
        improved = true;
        const gain = cost - costTrial;
        [params, r, cost] = [trial, rTrial, costTrial];
        damping = Math.max(1e-9, damping / 4);
        if (gain < 1e-14 * cost) return { params, cost };
      } else {
        damping *= 6;
      }
    }
    if (!improved) break;
  }
  return { params, cost };
}

/** The solution of A x = b for a symmetric positive-definite A, by elimination. */
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let k = i + 1; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[pivot][i])) pivot = k;
    [M[i], M[pivot]] = [M[pivot], M[i]];
    for (let k = i + 1; k < n; k++) {
      const factor = M[k][i] / M[i][i];
      for (let j = i; j <= n; j++) M[k][j] -= factor * M[i][j];
    }
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) sum -= M[i][j] * x[j];
    x[i] = sum / M[i][i];
  }
  return x;
}

// ---------------------------------------------------------------------------------------------
// The maps and the signal of benchmarks/compare_families.py and benchmarks/recovery_study.py

/**
 * `smooth_targets`: an increasing map of [0, 1] onto itself that is in none of the families,
 * the normalised integral of exp(s) with s a sum of a few sines and cosines. `coefficients` are
 * pairs [cosine, sine], one per mode, and `amplitude` sets how far the map is from the identity.
 * Returns its values on `samples` equally spaced points.
 */
export function smoothTarget(coefficients, amplitude, samples = 401, refine = 16) {
  const n = (samples - 1) * refine;
  const f = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) {
    const u = i / n;
    let s = 0;
    coefficients.forEach(([c, d], k) => {
      const phase = 2 * Math.PI * (k + 1) * u;
      s += (c * Math.cos(phase) + d * Math.sin(phase)) / (k + 1);
    });
    f[i] = Math.exp(amplitude * s);
  }
  // Simpson's rule, added up: the integral at every second point
  const h = 1 / n;
  const integral = new Float64Array(n / 2 + 1);
  for (let i = 0; i < n / 2; i++) integral[i + 1] = integral[i] + (h / 3) * (f[2 * i] + 4 * f[2 * i + 1] + f[2 * i + 2]);
  const every = refine / 2;
  return Float64Array.from({ length: samples }, (_, i) => integral[i * every] / integral[n / 2]);
}

/** The signal of the recovery test: three sines with periods 0.5, 0.2 and 0.11. */
export const testSignal = (u) => Math.sin(4 * Math.PI * u) + 0.6 * Math.sin(10 * Math.PI * u + 0.7) + 0.3 * Math.cos(18 * Math.PI * u);

/** A number drawn from the standard normal distribution. */
export function gaussian(random = Math.random) {
  return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}
