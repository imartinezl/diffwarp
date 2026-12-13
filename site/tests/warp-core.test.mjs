/**
 * The JavaScript port of the warps against the Python library.
 *
 * `reference.json` holds what the library computed (tests/export_reference.py); every function
 * of the port has to give the same numbers, to the rounding of float64. Run with `npm test`.
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import {
  cpaFlowNumeric,
  increasingKnots,
  nodalVelocities,
  piecewiseLinearWarp,
  rationalQuadraticWarp,
  stepVelocities,
} from '../src/lib/families.js';
import { alignmentProblem, centred, elasticVariance, inverseConsistency, readAt, smoothnessPrior, squareRootVelocity, squeezed, variance } from '../src/lib/alignment.js';
import { boxFlow, boxVelocity, splitSchedule } from '../src/lib/box-core.js';
import { Adam, gradient, smoothTarget, testSignal } from '../src/lib/optimise.js';
import { legPoint, triangleFlow, triangleMesh, triangleVelocity } from '../src/lib/triangle-core.js';
import { cpaFlow, legPosition, linspace, uniformVertices } from '../src/lib/warp-core.js';

const { cases } = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url), 'utf8'));
const TOLERANCE = 1e-9; // relative for large numbers, absolute for small ones

/** How far `got` is from what the library gave; null in the reference is NaN or an infinity. */
function distance(got, expected) {
  if (expected === null) return Number.isFinite(got) ? Infinity : 0;
  return Math.abs(got - expected) / Math.max(1, Math.abs(expected));
}

/** Runs `compute` on every case of a kind and checks each number that it returns. */
function compare(kind, compute) {
  test(kind, () => {
    const mine = cases.filter((c) => c.kind === kind);
    assert.ok(mine.length > 0, `no cases of kind "${kind}" in reference.json`);
    let worst = 0;
    let count = 0;
    for (const c of mine) {
      for (const [got, expected, what] of compute(c)) {
        const d = distance(got, expected);
        assert.ok(d <= TOLERANCE, `${kind}, ${what}: got ${got}, the library gives ${expected}`);
        worst = Math.max(worst, d);
        count++;
      }
    }
    console.log(`  ${kind}: ${count} numbers in ${mine.length} cases, largest difference ${worst.toExponential(1)}`);
  });
}

const flow = (c) => {
  const X = c.X ? Float64Array.from(c.X) : uniformVertices(c.V.length - 1);
  return c.x.flatMap((x, i) => {
    const r = cpaFlow(x, X, c.V, c.t);
    return [
      [r.y, c.y[i], `y at x = ${x}, t = ${c.t}`],
      [r.logDerivative, c.log[i], `log-derivative at x = ${x}, t = ${c.t}`],
    ];
  });
};
compare('flow', flow);
compare('flow, cells of different widths', flow);
compare('flow, free ends', flow);

compare('flow in steps', (c) =>
  c.x.flatMap((x, i) => {
    const r = cpaFlowNumeric(x, uniformVertices(c.V.length - 1), c.V, c.t, c.n_steps, c.method);
    return [
      [r.y, c.y[i], `y at x = ${x}, ${c.n_steps} steps of ${c.method}`],
      [r.logDerivative, c.log[i], `log-derivative at x = ${x}, ${c.n_steps} steps of ${c.method}`],
    ];
  }),
);

compare('step basis', (c) => Array.from(stepVelocities(c.theta), (v, k) => [v, c.V[k], `velocity at vertex ${k}`]));
compare('nodal basis', (c) => Array.from(nodalVelocities(c.theta), (v, k) => [v, c.V[k], `velocity at vertex ${k}`]));
compare('increasing knots', (c) => Array.from(increasingKnots(c.logits, c.min_step), (v, k) => [v, c.knots[k], `knot ${k}`]));

const family = (warp) => (c) =>
  c.x.flatMap((x, i) => {
    const there = warp(x, c.params);
    const back = warp(x, c.params, { inverse: true });
    return [
      [there.y, c.y[i], `y at x = ${x}`],
      [there.logDerivative, c.log[i], `log-derivative at x = ${x}`],
      [back.y, c.back[i], `inverse at ${x}`],
      [back.logDerivative, c.log_back[i], `log-derivative of the inverse at ${x}`],
    ];
  });
compare('piecewise linear', family(piecewiseLinearWarp));
compare('rational quadratic', family(rationalQuadraticWarp));

// The trip of a point, cell by cell, is what the figures draw: it has to be the flow itself
test('the legs of a trip', () => {
  let count = 0;
  for (const c of cases.filter((c) => c.kind === 'flow')) {
    const X = uniformVertices(c.V.length - 1);
    for (const x of c.x) {
      const legs = [];
      const r = cpaFlow(x, X, c.V, c.t, legs);
      const last = legs.at(-1);
      if (c.t === 0) {
        assert.equal(legs.length, 0);
        continue;
      }
      assert.equal(last.x1, r.y, 'the last leg ends where the flow does');
      assert.equal(last.t1, Math.abs(c.t), 'the legs use up the whole time');
      assert.equal(legs[0].x0, x);
      assert.equal(legs[0].t0, 0);
      let log = 0;
      legs.forEach((leg, i) => {
        if (i) assert.ok(leg.x0 === legs[i - 1].x1 && Math.abs(leg.t0 - legs[i - 1].t1) < 1e-12, 'each leg starts where the one before ends');
        assert.ok(Math.abs(legPosition(leg, leg.t1 - leg.t0) - leg.x1) <= 1e-12, 'the formula of a leg reaches its end');
        log += leg.slope * (leg.t1 - leg.t0);
        count++;
      });
      assert.ok(Math.abs(log - r.logDerivative) <= 1e-9 * Math.max(1, Math.abs(log)), 'slope times time, added up, is the log-derivative');
    }
  }
  console.log(`  the legs of a trip: ${count} legs`);
});

// ---------------------------------------------------------------------------------------------
// What the lessons after the fourth add: maps of a square, alignment and a descent

const pairs = (flat) => Array.from({ length: flat.length / 2 }, (_, i) => [flat[2 * i], flat[2 * i + 1]]);

compare('split schedule', (c) =>
  splitSchedule(c.n_dims, c.n_steps).flatMap(([axis, fraction], i) => [
    [axis, c.schedule[i][0], `axis of sub-step ${i}`],
    [fraction, c.schedule[i][1], `fraction of sub-step ${i}`],
  ]),
);

compare('box', (c) => {
  const fields = [c.U0, c.U1];
  const velocity = pairs(c.velocity);
  const image = pairs(c.image);
  return pairs(c.points).flatMap((point, i) => {
    const v = boxVelocity(point, fields);
    const r = boxFlow(point, fields, c.t, c.n_steps);
    const back = boxFlow(r.p, fields, -c.t, c.n_steps);
    return [
      [v[0], velocity[i][0], 'velocity, first component'],
      [v[1], velocity[i][1], 'velocity, second component'],
      [r.p[0], image[i][0], `image of ${point}, first coordinate`],
      [r.p[1], image[i][1], `image of ${point}, second coordinate`],
      [r.logDet, c.log_det[i], `log-determinant at ${point}`],
      [back.p[0], point[0], 'the way back, first coordinate'],
      [back.p[1], point[1], 'the way back, second coordinate'],
    ];
  });
});

compare('triangle mesh', (c) => {
  const mesh = triangleMesh(...c.n_cells);
  return [
    ...Array.from(mesh.vertices, (v, i) => [v, c.vertices[i], `coordinate ${i} of the vertices`]),
    ...Array.from(mesh.triangles, (v, i) => [v, c.triangles[i], `vertex ${i} of the triangles`]),
    ...Array.from(mesh.neighbours, (v, i) => [v, c.neighbours[i], `neighbour ${i} of the triangles`]),
  ];
});

compare('triangle', (c) => {
  const mesh = triangleMesh(...c.n_cells);
  const velocity = pairs(c.velocity);
  const image = pairs(c.image);
  return pairs(c.points).flatMap((point, i) => {
    const v = triangleVelocity(point, c.velocities, mesh);
    const legs = [];
    const r = triangleFlow(point, c.velocities, mesh, c.t, legs);
    const last = legs.at(-1);
    const end = legPoint(last, last.t1 - last.t0);
    return [
      [v[0], velocity[i][0], 'velocity, first component'],
      [v[1], velocity[i][1], 'velocity, second component'],
      [r.p[0], image[i][0], `image of ${point}, first coordinate`],
      [r.p[1], image[i][1], `image of ${point}, second coordinate`],
      [r.logDet, c.log_det[i], `log-determinant at ${point}`],
      [end[0], r.p[0], 'the last leg ends where the flow does'],
      [last.t1, Math.abs(c.t), 'the legs use up the whole time'],
    ];
  });
});

compare('alignment', (c) => {
  const X = uniformVertices(8);
  const grid = linspace(0, 1, c.series[0].length);
  const out = [];
  c.series.forEach((row, i) => {
    readAt(row, c.forward[i]).forEach((v, j) => out.push([v, c.aligned[i][j], `series ${i} read at sample ${j}`]));
    squareRootVelocity(row).forEach((v, j) => out.push([v, c.square_root_velocity[i][j], `square-root velocity of series ${i} at sample ${j}`]));
    // The positions themselves, from the flow of this port
    grid.forEach((x, j) => out.push([cpaFlow(x, X, c.fields[i], 1).y, c.forward[i][j], `where the map of series ${i} takes sample ${j}`]));
  });
  const aligned = c.series.map((row, i) => readAt(row, c.forward[i]));
  out.push([variance(aligned), c.variance, 'the variance of the aligned series']);
  centred(c.theta).forEach((row, i) => row.forEach((v, k) => out.push([v, c.centred[i][k], `centred parameter ${k} of map ${i}`])));
  for (const prior of c.priors) out.push([smoothnessPrior(c.fields, X, prior.sigma, prior.length), prior.value, `the prior with sigma ${prior.sigma} and length ${prior.length}`]);
  out.push([inverseConsistency(c.series, c.forward, c.backward), c.inverse_consistency, 'the inverse consistency']);
  out.push([elasticVariance(c.series, c.forward), c.elastic_variance, 'the elastic variance']);
  return out;
});

compare('smooth target', (c) => Array.from(smoothTarget(c.coefficients, c.amplitude), (v, i) => [v, c.values[i], `value at sample ${i}`]));

// A descent here, with gradients by differences, against the same descent with autograd in the
// library: after 40 steps of Adam the parameters agree to what the differences allow
test('descent', () => {
  const mine = cases.filter((c) => c.kind === 'descent');
  assert.ok(mine.length > 0);
  let worst = 0;
  for (const c of mine) {
    const X = uniformVertices(17);
    const xs = linspace(0, 1, c.target.length);
    const observed = Float64Array.from(c.target, testSignal);
    const velocities = c.basis === 'nodal' ? nodalVelocities : stepVelocities;
    const loss = (params) => {
      const V = velocities(params);
      let sum = 0;
      for (let i = 0; i < xs.length; i++) sum += (testSignal(cpaFlow(xs[i], X, V, 1).y) - observed[i]) ** 2;
      return sum / xs.length;
    };
    const params = new Float64Array(16);
    const adam = new Adam(16, c.rate);
    for (let step = 0; step < c.steps; step++) adam.step(params, gradient(loss, params));
    params.forEach((v, k) => {
      const d = Math.abs(v - c.params[k]);
      assert.ok(d < 1e-6, `descent, ${c.basis}: parameter ${k} is ${v}, the library gives ${c.params[k]}`);
      worst = Math.max(worst, d);
    });
    assert.ok(Math.abs(loss(params) - c.loss) < 1e-7, `descent, ${c.basis}: the loss is ${loss(params)}, the library gives ${c.loss}`);
  }
  console.log(`  descent: ${mine.length} runs of 40 steps, parameters within ${worst.toExponential(1)}`);
});

// What the library's own test of the losses measures (tests/test_losses.py): a map that the
// series share and that squeezes what differs lowers the plain variance by exp(-s), with nothing
// aligned, and leaves the elastic variance where it was. The figure of lesson 7 shows these numbers
test('a squeeze shared by the series', () => {
  const start = squeezed(0);
  for (const s of [1, 2]) {
    const now = squeezed(s);
    assert.ok(Math.abs(now.plain / start.plain / Math.exp(-s) - 1) < 1e-2, `the plain variance with s = ${s} is ${now.plain / start.plain} of what it was`);
    assert.ok(Math.abs(now.elastic / start.elastic - 1) < 1e-2, `the elastic variance with s = ${s} is ${now.elastic / start.elastic} of what it was`);
    console.log(`  s = ${s}: plain variance ${(100 * now.plain / start.plain).toFixed(1)} %, elastic ${(100 * now.elastic / start.elastic).toFixed(1)} %`);
  }
});

// The alignment that the figure of lesson 7 runs, against the same descent with the library.
// Where such a descent ends depends on its first step, and that on the rounding of the grid:
// on the grid of PyTorch the two agree closely; on the grid of the figure, which is PyTorch's
// but for the rounding of a few samples, they end at the same place
test('alignment descent', () => {
  const mine = cases.filter((c) => c.kind === 'alignment descent');
  assert.equal(mine.length, 3);
  for (const c of mine) {
    const run = (problem) => {
      const params = new Float64Array(problem.size);
      const adam = new Adam(problem.size, c.rate);
      for (let step = 0; step < c.steps; step++) adam.step(params, problem.gradient(params, c.loss));
      return variance(problem.aligned(params, c.loss));
    };
    const same = alignmentProblem(Float64Array.from(c.grid));
    same.series.forEach((row, i) => row.forEach((v, j) => assert.ok(Math.abs(v - c.series[i][j]) < 1e-12, 'the recordings are those of the library')));
    assert.ok(Math.abs(variance(same.series) - c.before) < 1e-12);
    const [onTheirs, onOurs] = [run(same), run(alignmentProblem())];
    assert.ok(Math.abs(onTheirs / c.after - 1) < 1e-4, `${c.loss}, on the grid of PyTorch: the variance ends at ${onTheirs}, with the library at ${c.after}`);
    assert.ok(Math.abs(onOurs / c.after - 1) < 2e-2, `${c.loss}, on the grid of the figure: the variance ends at ${onOurs}, with the library at ${c.after}`);
    const percent = (v) => ((100 * v) / c.before).toFixed(3);
    console.log(`  alignment descent, ${c.loss}: variance ${percent(onOurs)} % of the start in the figure, ${percent(onTheirs)} % on the grid of PyTorch, ${percent(c.after)} % with the library`);
  }
});
