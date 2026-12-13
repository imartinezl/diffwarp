/**
 * The closed-form flow of a continuous piecewise-affine (CPA) velocity field on an interval,
 * in plain JavaScript: functions on numbers (float64), with no DOM and no dependencies.
 *
 * The figures of the site compute with this file. It follows the definition that the Python
 * library implements (`diffwarp.functional.cpa_flow`), one point at a time and cell by cell:
 * the library is vectorised and differentiable, this is neither.
 *
 * The field is given by its values V at the vertices X of the cells, and is affine in between.
 * Inside a cell, with slope a and velocity u at the point, a time T moves the point by
 * u * (exp(a T) - 1) / a, and the next vertex, at a distance d, is reached after
 * log(1 + a d / u) / a. A point is carried from cell to cell until its time is used up.
 */

/** nCells + 1 equally spaced vertices on [xmin, xmax]. */
export function uniformVertices(nCells, xmin = 0, xmax = 1) {
  const X = new Float64Array(nCells + 1);
  for (let k = 0; k <= nCells; k++) X[k] = xmin + ((xmax - xmin) * k) / nCells;
  X[nCells] = xmax;
  return X;
}

/** The cell that holds x: X[c] <= x < X[c + 1]. Points at or beyond an end are in the end cell. */
export function cellOf(x, X) {
  const n = X.length - 1;
  if (x <= X[0]) return 0;
  if (x >= X[n]) return n - 1;
  let lo = 0;
  let hi = n;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (X[mid] <= x) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** v(x): the velocity at x of the field with values V at the vertices X. */
export function cpaVelocity(x, X, V) {
  const c = cellOf(x, X);
  return V[c] + ((V[c + 1] - V[c]) * (x - X[c])) / (X[c + 1] - X[c]);
}

/**
 * Where the point x is after a time t, and the log of the derivative of that map at x.
 *
 * A negative t runs the flow backwards: cpaFlow(y, X, V, -t).y is x again.
 * The log-derivative is the slope of the field added along the trajectory: slope times the
 * time spent, summed over the cells visited.
 * Beyond the two ends the field continues with the affine piece of the end cell.
 *
 * @param {number} x
 * @param {ArrayLike<number>} X vertices, increasing
 * @param {ArrayLike<number>} V velocities at the vertices
 * @param {number} [t]
 * @param {Array<object>} [legs] if given, the trip is written here, one entry per cell visited:
 *   the cell, the time and the place at which the point enters and leaves it, the slope of the
 *   field there and the velocity on entering (those two of the field run backwards if t < 0)
 * @returns {{ y: number, logDerivative: number }}
 */
export function cpaFlow(x, X, V, t = 1, legs = null) {
  const n = X.length - 1;
  const sign = t < 0 ? -1 : 1; // the flow of v for a time -t is the flow of -v for a time t
  const total = Math.abs(t);
  let T = total;
  let y = x;
  let logDerivative = 0;
  let c = cellOf(y, X);

  // Every crossing moves to the next cell in the same direction, so there are at most n of them
  for (let crossings = 0; crossings <= n && T > 0; crossings++) {
    const xl = X[c];
    const xr = X[c + 1];
    const ul = sign * V[c];
    const ur = sign * V[c + 1];
    const a = (ur - ul) / (xr - xl);
    const u = ul + a * (y - xl);
    if (u === 0) {
      // A still point: it stays, and its neighbours approach or leave at the rate of the slope
      logDerivative += a * T;
      legs?.push({ cell: c, t0: total - T, t1: total, x0: y, x1: y, slope: a, speed: 0 });
      break;
    }
    const right = u > 0;
    const last = right ? c === n - 1 : c === 0;
    const xb = right ? xr : xl;
    const ub = right ? ur : ul;
    // Time to the vertex ahead: never, if the field stops or turns before it, or past an end
    let tau = Infinity;
    if (!last && ub * u > 0) tau = a === 0 ? (xb - y) / u : Math.log1p((a * (xb - y)) / u) / a;
    if (tau >= T) {
      const end = y + (a === 0 ? u * T : (u * Math.expm1(a * T)) / a);
      legs?.push({ cell: c, t0: total - T, t1: total, x0: y, x1: end, slope: a, speed: u });
      y = end;
      logDerivative += a * T;
      break;
    }
    legs?.push({ cell: c, t0: total - T, t1: total - T + tau, x0: y, x1: xb, slope: a, speed: u });
    y = xb;
    T -= tau;
    logDerivative += a * tau;
    c += right ? 1 : -1;
  }
  return { y, logDerivative };
}

/** Where a point is a time s after entering a leg of its trip (see `legs` in `cpaFlow`). */
export function legPosition(leg, s) {
  return leg.x0 + (leg.slope === 0 ? leg.speed * s : (leg.speed * Math.expm1(leg.slope * s)) / leg.slope);
}

/**
 * The flow of many points at once: fills `out` (and `logOut`, if given) and returns `out`.
 * @param {ArrayLike<number>} xs
 * @param {ArrayLike<number>} X
 * @param {ArrayLike<number>} V
 * @param {number} t
 * @param {Float64Array} [out]
 * @param {Float64Array} [logOut]
 */
export function cpaFlowMany(xs, X, V, t = 1, out = new Float64Array(xs.length), logOut = null) {
  for (let i = 0; i < xs.length; i++) {
    const r = cpaFlow(xs[i], X, V, t);
    out[i] = r.y;
    if (logOut) logOut[i] = r.logDerivative;
  }
  return out;
}

/** n equally spaced numbers from a to b, both included. */
export function linspace(a, b, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = a + ((b - a) * i) / (n - 1);
  if (n > 1) out[n - 1] = b;
  return out;
}
