/**
 * The map of `BoxWarp` in two dimensions, in plain JavaScript: functions on numbers (float64),
 * one point at a time, with no DOM. It follows `diffwarp.box` (`box_flow`, `axis_flow`,
 * `box_velocity`, `split_schedule`), and `tests/warp-core.test.mjs` compares it with the library.
 *
 * The field is given by its two components at the vertices of a grid of n0 x n1 cells on the
 * unit square: `fields = [U0, U1]`, each an array of n0 + 1 rows of n1 + 1 numbers, `U[i0][i1]`.
 * Component k must be zero on the two sides across the axis k, so that no point leaves.
 *
 * The map moves one coordinate at a time. On a line parallel to an axis, the component along
 * that axis is a continuous piecewise-affine field of one variable, and its flow is the closed
 * form of `warp-core.js`.
 */
import { cpaFlow, uniformVertices } from './warp-core.js';

const clamp01 = (v) => Math.min(1, Math.max(0, v));

const grids = new Map();
/** The vertices of n cells of equal width on [0, 1], made once for each n. */
function vertices(n) {
  if (!grids.has(n)) grids.set(n, uniformVertices(n));
  return grids.get(n);
}

/**
 * `split_schedule`: the pairs [axis, fraction of the time] of `nSteps` symmetric steps. Half a
 * step along every axis but the last, a whole one along the last and the halves again in
 * reverse order; neighbouring sub-steps along the same axis are merged.
 */
export function splitSchedule(nDims, nSteps) {
  const half = Array.from({ length: nDims - 1 }, (_, k) => [k, 0.5 / nSteps]);
  const step = [...half, [nDims - 1, 1 / nSteps], ...half.slice().reverse()];
  const merged = [];
  for (let i = 0; i < nSteps; i++) {
    for (const [k, fraction] of step) {
      const last = merged.at(-1);
      if (last && last[0] === k) last[1] += fraction;
      else merged.push([k, fraction]);
    }
  }
  return merged;
}

/** The component U along `axis`, on the line parallel to that axis through `point`: its values at the vertices. */
export function lineField(point, U, axis) {
  const n = (axis === 0 ? U.length : U[0].length) - 1;
  const m = axis === 0 ? U[0].length : U.length; // vertices across the line
  const s = clamp01(point[1 - axis]) * (m - 1);
  const j = Math.min(Math.max(Math.floor(s), 0), m - 2);
  const w = s - j;
  const V = new Float64Array(n + 1);
  for (let k = 0; k <= n; k++) {
    const low = axis === 0 ? U[k][j] : U[j][k];
    const high = axis === 0 ? U[k][j + 1] : U[j + 1][k];
    V[k] = (1 - w) * low + w * high;
  }
  return V;
}

/**
 * `axis_flow`: the exact flow, for a time t, of the field whose only component is U along
 * `axis`. Returns the new coordinate along that axis and the log of its derivative; the other
 * coordinate does not change.
 * @returns {{ y: number, logDerivative: number }}
 */
export function axisFlow(point, U, axis, t = 1) {
  const V = lineField(point, U, axis);
  return cpaFlow(point[axis], vertices(V.length - 1), V, t);
}

/**
 * `box_flow`: the point after `nSteps` symmetric steps, one coordinate at a time, and the log
 * of the determinant of the Jacobian of that map. A negative t is its exact inverse, for the
 * same number of steps.
 * @param {number[]} point [x0, x1] in the unit square
 * @param {Array} fields the two components at the vertices
 * @param {Array<number[]>} [stages] if given, the point after every sub-step is written here
 * @returns {{ p: number[], logDet: number }}
 */
export function boxFlow(point, fields, t = 1, nSteps = 1, stages = null) {
  const p = [point[0], point[1]];
  let logDet = 0;
  for (const [axis, fraction] of splitSchedule(2, nSteps)) {
    const moved = axisFlow(p, fields[axis], axis, t * fraction);
    p[axis] = moved.y;
    logDet += moved.logDerivative;
    stages?.push([p[0], p[1]]);
  }
  return { p, logDet };
}

/** `box_velocity`: the whole field at a point, [v0, v1]. */
export function boxVelocity(point, fields) {
  return [0, 1].map((axis) => {
    const V = lineField(point, fields[axis], axis);
    const n = V.length - 1;
    const x = clamp01(point[axis]);
    const c = Math.min(Math.max(Math.floor(x * n), 0), n - 1);
    const w = x * n - c;
    return (1 - w) * V[c] + w * V[c + 1];
  });
}

/**
 * The flow of the whole field, which the map of `boxFlow` approaches as its steps grow: here by
 * many small steps of Runge-Kutta 4, to compare with. It is not part of the library.
 */
export function boxFlowReference(point, fields, t = 1, nSteps = 200) {
  const dt = t / nSteps;
  let [x, y] = point;
  for (let i = 0; i < nSteps; i++) {
    const k1 = boxVelocity([x, y], fields);
    const k2 = boxVelocity([x + 0.5 * dt * k1[0], y + 0.5 * dt * k1[1]], fields);
    const k3 = boxVelocity([x + 0.5 * dt * k2[0], y + 0.5 * dt * k2[1]], fields);
    const k4 = boxVelocity([x + dt * k3[0], y + dt * k3[1]], fields);
    x += (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    y += (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
  }
  return [x, y];
}
