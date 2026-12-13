/**
 * What joint alignment needs, in plain JavaScript and with no DOM: reading a signal at warped
 * positions and the losses of `diffwarp.losses`, for the series of one class.
 *
 * Each function follows the one of the library named in its comment, and
 * `tests/warp-core.test.mjs` compares them with values that the library computed. A series is
 * an array of samples on a grid of [0, 1] that includes both ends, and `positions` are where a
 * map takes the points of that grid.
 */

import { stepVelocities } from './families.js';
import { cpaFlow, linspace, uniformVertices } from './warp-core.js';

/** `functional.resample`: the signal at a position of [0, 1], between its two nearest samples. */
export function resample(signal, position) {
  const n = signal.length;
  const p = Math.min(1, Math.max(0, position)) * (n - 1);
  const i = Math.min(Math.floor(p), n - 2);
  return signal[i] + (p - i) * (signal[i + 1] - signal[i]);
}

/**
 * How fast the value that `resample` reads changes with the position. Between two samples it is
 * the slope of the piece that joins them. At a sample, where two pieces meet, it is that of the
 * piece that starts there, which is the one autograd takes in the library. A descent that starts
 * from the identity reads every series exactly at its samples, so the choice decides its first step.
 */
export function resampleSlope(signal, position) {
  const n = signal.length;
  const p = Math.min(1, Math.max(0, position)) * (n - 1);
  const i = Math.min(Math.floor(p), n - 2);
  return (signal[i + 1] - signal[i]) * (n - 1);
}

/** `Warp.warp_signal`: the signal read at the warped positions, out[j] = signal(positions[j]). */
export function readAt(signal, positions, out = new Float64Array(positions.length)) {
  for (let j = 0; j < positions.length; j++) out[j] = resample(signal, positions[j]);
  return out;
}

/** The mean of several series, sample by sample. */
export function meanSeries(rows) {
  const mean = new Float64Array(rows[0].length);
  for (const row of rows) for (let j = 0; j < mean.length; j++) mean[j] += row[j] / rows.length;
  return mean;
}

/** `losses.within_class_variance`, for one class: the mean squared distance of the series to their mean. */
export function variance(rows) {
  const mean = meanSeries(rows);
  let sum = 0;
  for (const row of rows) for (let j = 0; j < mean.length; j++) sum += (row[j] - mean[j]) ** 2;
  return sum / (rows.length * mean.length);
}

/** `losses.centred`, for one class: the rows of parameters minus their mean. */
export function centred(params) {
  const mean = meanSeries(params);
  return params.map((row) => Float64Array.from(row, (v, k) => v - mean[k]));
}

/**
 * `losses.smoothness_prior` on [0, 1]: how unlikely the fields are under a Gaussian process,
 * the mean over the maps of V K^-1 V / n_vertices. `fields` are the velocities at the vertices
 * of each map and `vertices` their coordinates.
 */
export function smoothnessPrior(fields, vertices, sigma, length) {
  const n = vertices.length;
  // K = L L^T, by rows; then V K^-1 V = |L^-1 V|^2
  const L = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = sigma ** 2 * (Math.exp(-0.5 * ((vertices[i] - vertices[j]) / length) ** 2) + (i === j ? 1e-6 : 0));
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(sum) : sum / L[j][j];
    }
  }
  let total = 0;
  for (const V of fields) {
    const z = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let sum = V[i];
      for (let k = 0; k < i; k++) sum -= L[i][k] * z[k];
      z[i] = sum / L[i][i];
      total += z[i] ** 2;
    }
  }
  return total / (fields.length * n);
}

/**
 * `losses.inverse_consistency`, for one class: the mean of the aligned series, read through
 * the inverse of the map of each series, against that series. `forward[i]` and `backward[i]`
 * are where the map of series i and its inverse take the points of the grid.
 */
export function inverseConsistency(series, forward, backward) {
  const mean = meanSeries(series.map((row, i) => readAt(row, forward[i])));
  let sum = 0;
  series.forEach((row, i) => {
    for (let j = 0; j < row.length; j++) sum += (resample(mean, backward[i][j]) - row[j]) ** 2;
  });
  return sum / (series.length * mean.length);
}

/** Differences with the two neighbours over their distance, and with the only one at the ends. */
function slopes(values, step) {
  const n = values.length;
  const out = new Float64Array(n);
  for (let j = 1; j < n - 1; j++) out[j] = (values[j + 1] - values[j - 1]) / (2 * step);
  out[0] = (values[1] - values[0]) / step;
  out[n - 1] = (values[n - 1] - values[n - 2]) / step;
  return out;
}

/** `losses.square_root_velocity`: q = sign(f') sqrt|f'| of a series sampled on [0, 1]. */
export function squareRootVelocity(series) {
  return slopes(series, 1 / (series.length - 1)).map((d) => Math.sign(d) * Math.sqrt(Math.abs(d)));
}

/**
 * `losses.elastic_variance`, for one class: the variance of the square-root velocities of the
 * aligned series, each read at the warped positions and weighted by the root of how much the
 * map stretches there (between the warped positions of the two neighbours of a sample).
 */
export function elasticVariance(series, positions) {
  const tiny = Number.EPSILON ** 2;
  const moved = series.map((row, i) => {
    const q = squareRootVelocity(row);
    const stretch = slopes(positions[i], 1 / (row.length - 1));
    return Float64Array.from(positions[i], (y, j) => resample(q, y) * Math.sqrt(Math.max(stretch[j], tiny)));
  });
  return variance(moved);
}

// ---------------------------------------------------------------------------------------------
// How the variance can fall with nothing aligned: the series and the map of
// `bumps_and_squeeze` in tests/test_losses.py of the library

const SQUEEZE_SAMPLES = 400;
const SQUEEZE_GRID = linspace(0, 1, SQUEEZE_SAMPLES);
const SQUEEZE_VERTICES = uniformVertices(8);
/** Four series that differ in the height of one bump at 0.5. */
const FOUR = [-1, -0.3, 0.4, 1].map((height) => Float64Array.from(SQUEEZE_GRID, (x) => Math.sin(2 * Math.PI * x) + height * Math.exp(-0.5 * ((x - 0.5) / 0.05) ** 2)));

/**
 * The field of the map that the four share, at the vertices of 8 cells: s (y - 0.5) around the
 * bump, which reads the bump exp(s) times faster.
 */
export function squeezeField(s) {
  const V = new Float64Array(9);
  V[3] = -0.125 * s; // the vertices at 0.375 and 0.625
  V[5] = 0.125 * s;
  return V;
}

/** The four series read through the map of strength s, and their plain and elastic variances. */
export function squeezed(s) {
  const V = squeezeField(s);
  const positions = Float64Array.from(SQUEEZE_GRID, (x) => cpaFlow(x, SQUEEZE_VERTICES, V, 1).y);
  const read = FOUR.map((row) => readAt(row, positions));
  return { read, plain: variance(read), elastic: elasticVariance(FOUR, FOUR.map(() => positions)) };
}

// ---------------------------------------------------------------------------------------------
// The alignment that the figure of lesson 7 makes: five recordings of one template, each with
// its own timing and its own height, and one warp for each, found by descent

const bump = (x, mean, width) => Math.exp(-0.5 * ((x - mean) / width) ** 2);
/** The event that every recording shows: three bumps of different heights and widths. */
export const template = (x) => 0.95 * bump(x, 0.2, 0.05) + 0.5 * bump(x, 0.48, 0.035) + 0.72 * bump(x, 0.77, 0.06);

const CELLS = 8;
const SAMPLES = 120;
/** How each recording is out of step with the others: the field of the warp it was read through, and its height. */
export const RECORDINGS = [
  { field: [0, 0.1, 0.14, 0.08, 0.02, -0.03, -0.02, 0.02, 0], height: 1 },
  { field: [0, -0.08, -0.12, -0.1, -0.04, 0.03, 0.08, 0.05, 0], height: 0.9 },
  { field: [0, 0.03, -0.02, -0.09, -0.12, -0.07, 0.02, 0.06, 0], height: 1.1 },
  { field: [0, -0.02, 0.05, 0.11, 0.09, 0.02, -0.07, -0.08, 0], height: 0.95 },
  { field: [0, 0.05, 0.02, -0.03, 0.04, 0.1, 0.11, 0.06, 0], height: 1.05 },
];
export const PRIOR = { weight: 1e-3, sigma: 0.1, length: 0.1 };

/**
 * `torch.linspace(0, 1, n)`: counted from the nearer end, as PyTorch does. At the identity a
 * series is read exactly at its samples, and whether a sample falls a rounding error before or
 * after itself decides which slope the gradient sees there, and so the first step of a descent.
 * With this grid the first step is the library's but for a few samples, which PyTorch rounds
 * in its own way (the tests run the descent on the grid of PyTorch itself, too).
 */
function torchGrid(n) {
  const spacing = 1 / (n - 1);
  return Float64Array.from({ length: n }, (_, i) => (i < n / 2 ? i * spacing : 1 - (n - 1 - i) * spacing));
}

/**
 * The recordings and what is minimised to align them. The parameters are one row of 7 for each
 * recording, one after another, in the step basis of a flow of 8 cells. `loss` is 'variance',
 * 'prior' (the variance and a weighted smoothness prior) or 'centred' (the variance, with the
 * parameters centred before they are used). `grid` is where the recordings are sampled.
 */
export function alignmentProblem(grid = torchGrid(SAMPLES)) {
  const vertices = uniformVertices(CELLS);
  const series = RECORDINGS.map(({ field, height }) => Float64Array.from(grid, (x) => height * template(cpaFlow(x, vertices, field, 1).y)));
  const rows = (flat, loss) => {
    const each = series.map((_, i) => flat.subarray(i * (CELLS - 1), (i + 1) * (CELLS - 1)));
    return loss === 'centred' ? centred(each) : each;
  };
  const place = (row) => {
    const V = stepVelocities(row);
    return Float64Array.from(grid, (x) => cpaFlow(x, vertices, V, 1).y);
  };
  const positions = (flat, loss) => rows(flat, loss).map(place);
  const aligned = (flat, loss) => {
    const at = positions(flat, loss);
    return series.map((row, i) => readAt(row, at[i]));
  };
  const objective = (flat, loss) => {
    const value = variance(aligned(flat, loss));
    if (loss !== 'prior') return value;
    return value + PRIOR.weight * smoothnessPrior(rows(flat, loss).map((row) => stepVelocities(row)), vertices, PRIOR.sigma, PRIOR.length);
  };
  /**
   * The gradient of `objective`, as autograd gives it in the library: the chain rule through the
   * variance, the reading of each series (`resampleSlope`) and the flow, whose derivative in each
   * parameter is taken by differences (the flow is smooth in its parameters; the reading is not).
   */
  const gradient = (flat, loss, h = 1e-6) => {
    const each = rows(flat, loss);
    const at = each.map(place);
    const read = series.map((row, i) => readAt(row, at[i]));
    const mean = meanSeries(read);
    const fields = each.map((row) => stepVelocities(row));
    const prior = (rowsOfFields) => PRIOR.weight * smoothnessPrior(rowsOfFields, vertices, PRIOR.sigma, PRIOR.length);
    const parts = each.map((row, i) => {
      const pull = Float64Array.from(grid, (_, j) => ((2 * (read[i][j] - mean[j])) / (series.length * grid.length)) * resampleSlope(series[i], at[i][j]));
      return Float64Array.from(row, (_, k) => {
        const moved = Float64Array.from(row);
        moved[k] = row[k] + h;
        const above = place(moved);
        const fieldAbove = stepVelocities(moved);
        moved[k] = row[k] - h;
        const below = place(moved);
        let sum = 0;
        for (let j = 0; j < grid.length; j++) sum += (pull[j] * (above[j] - below[j])) / (2 * h);
        if (loss === 'prior') {
          const others = (field) => fields.map((V, m) => (m === i ? field : V));
          sum += (prior(others(fieldAbove)) - prior(others(stepVelocities(moved)))) / (2 * h);
        }
        return sum;
      });
    });
    // Centred parameters are each row minus the mean of the rows: so is their gradient
    const shared = loss === 'centred' ? meanSeries(parts) : new Float64Array(CELLS - 1);
    return Float64Array.from({ length: flat.length }, (_, index) => parts[Math.floor(index / (CELLS - 1))][index % (CELLS - 1)] - shared[index % (CELLS - 1)]);
  };
  return { grid, series, size: series.length * (CELLS - 1), positions, aligned, objective, gradient };
}
