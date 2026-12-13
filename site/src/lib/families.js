/**
 * The other families of the library and the bases of the flow, in plain JavaScript, as
 * `warp-core.js` has the closed-form flow: functions on numbers (float64), one point at a time.
 *
 * Each function follows the definition that the Python library implements, named in its
 * comment, and `tests/warp-core.test.mjs` compares them with values that the library computed.
 * The interval is [0, 1] throughout, which is the default of the library.
 */
import { cellOf } from './warp-core.js';

const clampInt = (i, lo, hi) => Math.min(hi, Math.max(lo, i));

/** How many of the increasing values are <= x: where x would be inserted after its equals. */
function countUpTo(values, x) {
  let lo = 0;
  let hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (values[mid] <= x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function softmax(logits) {
  const top = Math.max(...logits);
  const weights = Array.from(logits, (z) => Math.exp(z - top));
  const total = weights.reduce((sum, w) => sum + w, 0);
  return weights.map((w) => w / total);
}

/** log(1 + exp(z)), linear above 20 as in PyTorch. */
const softplus = (z) => (z > 20 ? z : Math.log1p(Math.exp(z)));

// ---------------------------------------------------------------------------------------------
// Bases of the velocity fields of the flow (diffwarp.basis), with both ends still

/** `nodal_basis`: the parameters are the velocities at the interior vertices. */
export function nodalVelocities(theta) {
  return Float64Array.from([0, ...theta, 0]);
}

/**
 * `step_basis`, the default of `CPAWarp`: parameter j is a step of the field at vertex j, less
 * the ramp that brings the field back to zero at the far end.
 */
export function stepVelocities(theta) {
  const n = theta.length + 1;
  const V = new Float64Array(n + 1);
  for (let k = 0; k <= n; k++) {
    for (let j = 1; j < n; j++) V[k] += theta[j - 1] * ((k >= j ? 1 : 0) - k / n);
  }
  return V;
}

// ---------------------------------------------------------------------------------------------
// Knots, piecewise-linear maps and rational-quadratic splines (diffwarp.functional)

/**
 * `increasing_knots`: K + 1 increasing coordinates from 0 to 1 out of K unconstrained numbers.
 * The steps are the softmax of the logits, each kept above `minStep` times the average step.
 */
export function increasingKnots(logits, minStep = 0) {
  const n = logits.length;
  const share = softmax(logits);
  const knots = new Float64Array(n + 1);
  let sum = 0;
  for (let k = 0; k < n - 1; k++) {
    sum += minStep / n + (1 - minStep) * share[k];
    knots[k + 1] = sum;
  }
  knots[n] = 1;
  return knots;
}

/**
 * `piecewise_linear`: the increasing piecewise-linear map with values Y at K + 1 equally spaced
 * knots. With `inverse`, x is a value and the result is the position that maps to it.
 * @returns {{ y: number, logDerivative: number }}
 */
export function piecewiseLinear(x, Y, inverse = false) {
  if (!(x > 0 && x < 1)) return { y: x, logDerivative: 0 };
  const K = Y.length - 1;
  const knot = (k) => (k === K ? 1 : k / K);
  const c = inverse ? clampInt(countUpTo(Y, x) - 1, 0, K - 1) : clampInt(Math.floor(x * K), 0, K - 1);
  const slope = (Y[c + 1] - Y[c]) * K;
  // Measured from the nearer knot, which makes the knots exact
  if (inverse) {
    const [fromLeft, fromRight] = [x - Y[c], x - Y[c + 1]];
    return { y: fromLeft <= -fromRight ? knot(c) + fromLeft / slope : knot(c + 1) + fromRight / slope, logDerivative: -Math.log(slope) };
  }
  const [fromLeft, fromRight] = [x - knot(c), x - knot(c + 1)];
  return { y: fromLeft <= -fromRight ? Y[c] + slope * fromLeft : Y[c + 1] + slope * fromRight, logDerivative: Math.log(slope) };
}

/** `PiecewiseLinearWarp`: the parameters are the logits of the heights of the segments. */
export function piecewiseLinearWarp(x, params, { inverse = false, minSlope = 1e-4 } = {}) {
  return piecewiseLinear(x, increasingKnots(params, minSlope), inverse);
}

/**
 * `rational_quadratic`: the increasing rational-quadratic spline through the knots (X, Y) with
 * derivatives D there. With `inverse`, x is a value and the result is its position.
 * @returns {{ y: number, logDerivative: number }}
 */
export function rationalQuadratic(x, X, Y, D, inverse = false) {
  const K = X.length - 1;
  const grid = inverse ? Y : X;
  if (!(x > grid[0] && x < grid[K])) return { y: x, logDerivative: 0 };
  const k = clampInt(countUpTo(grid, x) - 1, 0, K - 1);
  const [x0, y0, d0, d1] = [X[k], Y[k], D[k], D[k + 1]];
  const [width, height] = [X[k + 1] - x0, Y[k + 1] - y0];
  const s = height / width;
  const curvature = d0 + d1 - 2 * s;
  let xi;
  let out;
  if (inverse) {
    const dy = x - y0;
    const a = height * (s - d0) + dy * curvature;
    const b = height * d0 - dy * curvature;
    const c = -s * dy;
    xi = (2 * c) / (-b - Math.sqrt(Math.max(0, b * b - 4 * a * c)));
    out = x0 + xi * width;
  } else {
    xi = (x - x0) / width;
  }
  const rest = 1 - xi;
  const denominator = s + curvature * xi * rest;
  if (!inverse) out = y0 + (height * (s * xi * xi + d0 * xi * rest)) / denominator;
  const log = 2 * Math.log(s) + Math.log(d1 * xi * xi + 2 * s * xi * rest + d0 * rest * rest) - 2 * Math.log(denominator);
  return { y: out, logDerivative: inverse ? -log : log };
}

/**
 * `RationalQuadraticWarp.knots`: positions, values and derivatives at the knots from the
 * 3 nBins + 1 parameters (logits of the widths, logits of the heights, derivatives).
 */
export function rationalQuadraticKnots(params, { minBin = 1e-3, minDerivative = 1e-3 } = {}) {
  const K = (params.length - 1) / 3;
  const offset = Math.log(Math.expm1(1 - minDerivative)); // zero parameters give derivative 1
  return {
    X: increasingKnots(Array.prototype.slice.call(params, 0, K), minBin),
    Y: increasingKnots(Array.prototype.slice.call(params, K, 2 * K), minBin),
    D: Float64Array.from(Array.prototype.slice.call(params, 2 * K), (p) => minDerivative + softplus(p + offset)),
  };
}

/** `RationalQuadraticWarp`, with the derivatives at the two ends as parameters too. */
export function rationalQuadraticWarp(x, params, { inverse = false, ...limits } = {}) {
  const { X, Y, D } = rationalQuadraticKnots(params, limits);
  return rationalQuadratic(x, X, Y, D, inverse);
}

// ---------------------------------------------------------------------------------------------
// The flow integrated in steps (diffwarp.functional.cpa_flow_numeric)

/**
 * The flow of the field with values V at the vertices X, with `nSteps` fixed steps of
 * Runge-Kutta 4 or of Euler. An approximation: its inverse (a negative t) is approximate too,
 * and with steps that are too long the map is not increasing. The log-derivative is that of
 * the map that the steps compute, NaN where it is not increasing.
 * @returns {{ y: number, logDerivative: number }}
 */
export function cpaFlowNumeric(x, X, V, t = 1, nSteps = 50, method = 'rk4') {
  const dt = t / nSteps;
  const field = (p) => {
    const c = cellOf(p, X);
    const slope = (V[c + 1] - V[c]) / (X[c + 1] - X[c]);
    return [V[c] + slope * (p - X[c]), slope];
  };
  let y = x;
  let tangent = 1;
  for (let step = 0; step < nSteps; step++) {
    const [k1, a1] = field(y);
    if (method === 'euler') {
      tangent *= 1 + dt * a1;
      y += dt * k1;
      continue;
    }
    const [k2, a2] = field(y + 0.5 * dt * k1);
    const [k3, a3] = field(y + 0.5 * dt * k2);
    const [k4, a4] = field(y + dt * k3);
    const g1 = a1 * tangent;
    const g2 = a2 * (tangent + 0.5 * dt * g1);
    const g3 = a3 * (tangent + 0.5 * dt * g2);
    const g4 = a4 * (tangent + dt * g3);
    tangent += (dt / 6) * (g1 + 2 * g2 + 2 * g3 + g4);
    y += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
  }
  return { y, logDerivative: Math.log(tangent) };
}
