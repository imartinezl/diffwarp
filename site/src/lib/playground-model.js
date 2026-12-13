/**
 * What the playground computes and the Python that it writes, with no DOM: the families of
 * warps of the library, their parameters, the map of each state and the code that makes the
 * same map with the library.
 *
 * A state is { family, size, basis, method, nSteps, t, params }.
 */
import { cpaFlowNumeric, increasingKnots, nodalVelocities, piecewiseLinear, rationalQuadratic, rationalQuadraticKnots, stepVelocities } from './families.js';
import { cpaFlow, uniformVertices } from './warp-core.js';

export const FAMILIES = {
  cpa: { label: 'Flow of a velocity field, closed form', python: 'CPAWarp', unit: 'cells', sizes: [4, 8, 16], size: 8, flow: true },
  numeric: { label: 'Flow of a velocity field, in steps', python: 'NumericCPAWarp', unit: 'cells', sizes: [4, 8, 16], size: 8, flow: true },
  linear: { label: 'Piecewise linear', python: 'PiecewiseLinearWarp', unit: 'segments', sizes: [4, 8, 16], size: 8, flow: false },
  spline: { label: 'Rational-quadratic spline', python: 'RationalQuadraticWarp', unit: 'bins', sizes: [3, 5, 8], size: 5, flow: false },
};

/** The parameters of a state in groups: what each group is, how many it has and how far they go. */
export function parameterGroups({ family, size, basis }) {
  if (FAMILIES[family].flow) {
    if (basis === 'nodal') return [{ name: 'Parameters: the velocity at each inner vertex', count: size - 1, range: 0.3 }];
    return [{ name: 'Parameters: a step of the field at each inner vertex', count: size - 1, range: 0.4 }];
  }
  if (family === 'linear') return [{ name: 'Parameters: the height of each segment, before it is made positive', count: size, range: 2.5 }];
  return [
    { name: 'Parameters: the width of each bin', count: size, range: 2.5 },
    { name: 'the height of each bin', count: size, range: 2.5 },
    { name: 'the slope at each knot', count: size + 1, range: 3 },
  ];
}

export const parameterCount = (state) => parameterGroups(state).reduce((sum, group) => sum + group.count, 0);

/** The velocities at the vertices of a flow family, from its parameters. */
export function vertexVelocities({ basis, params }) {
  return basis === 'nodal' ? nodalVelocities(params) : stepVelocities(params);
}

/** The parameters, in a basis, of the field with velocities V at the vertices (zero at both ends). */
export function parametersOfField(V, basis) {
  const n = V.length - 1;
  if (basis === 'nodal') return Float64Array.from(V.slice(1, n));
  return Float64Array.from({ length: n - 1 }, (_, i) => V[i + 1] - V[i] + V[n - 1]);
}

/**
 * The map of a state: `map(x, inverse)` gives { y, logDerivative }. Flow families also give
 * the vertices X and their velocities V; the others, the knots of the map (positions and values).
 */
export function makeWarp(state) {
  const { family, size, method, nSteps, t, params } = state;
  if (FAMILIES[family].flow) {
    const X = uniformVertices(size);
    const V = vertexVelocities(state);
    if (family === 'cpa') return { X, V, map: (x, inverse = false) => cpaFlow(x, X, V, inverse ? -t : t) };
    return { X, V, map: (x, inverse = false) => cpaFlowNumeric(x, X, V, inverse ? -t : t, nSteps, method) };
  }
  if (family === 'linear') {
    const Y = increasingKnots(params, 1e-4);
    return { knots: { X: uniformVertices(size), Y }, map: (x, inverse = false) => piecewiseLinear(x, Y, inverse) };
  }
  const { X, Y, D } = rationalQuadraticKnots(params);
  return { knots: { X, Y }, map: (x, inverse = false) => rationalQuadratic(x, X, Y, D, inverse) };
}

const number = (v) => {
  const text = String(Math.round(v * 1000) / 1000);
  return text === '-0' ? '0' : text;
};
const float = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));

/** A row of parameters as Python, broken into lines of eight numbers. */
function tensor(name, params) {
  const numbers = Array.from(params, number);
  const lines = [];
  for (let i = 0; i < numbers.length; i += 8) lines.push(numbers.slice(i, i + 8).join(', '));
  const body = lines.length > 1 ? `\n    ${lines.join(',\n    ')},\n` : lines[0];
  return `${name} = torch.tensor([[${body}]], dtype=torch.float64)`;
}

/** The Python that makes, with the library, the map that the playground shows for a state. */
export function pythonCode(state) {
  const { family, size, basis, method, nSteps, t, params } = state;
  const { python, flow } = FAMILIES[family];
  const names = [python];
  const args = [];
  if (flow) {
    args.push(String(size));
    if (family === 'numeric') args.push(`n_steps=${nSteps}`, `method="${method}"`);
    if (basis === 'nodal') {
      names.push('nodal_basis');
      args.push(`basis=nodal_basis(${size})`);
    }
  } else {
    args.push(`${family === 'linear' ? 'n_segments' : 'n_bins'}=${size}`);
  }
  const name = flow ? 'theta' : 'params';
  const time = flow && t !== 1 ? `, t=${float(t)}` : '';
  const calls = [
    ['x = warp.grid(200, dtype=torch.float64)', '200 points from 0 to 1'],
    [`y = warp(x, ${name}${time})`, 'where each one goes: shape [1, 200]'],
    [`x_back = warp.inverse(y, ${name}${time})`, family === 'numeric' ? 'back again, approximately' : 'and back again'],
    [`y, log_dydx = warp.forward_with_log_derivative(x, ${name}${time})`, 'with the log of the stretch'],
  ];
  const width = Math.max(...calls.map(([code]) => code.length)) + 2;
  const lines = [
    'import torch',
    `from diffwarp import ${names.join(', ')}`,
    '',
    `warp = ${python}(${args.join(', ')})`,
    tensor(name, params),
    '',
    ...calls.map(([code, comment]) => `${code.padEnd(width)}# ${comment}`),
  ];
  return lines.join('\n');
}

/** Parameters to start a family with: a gentle warp, the same every time. */
export function startParameters(state) {
  const { family, size, basis } = state;
  if (FAMILIES[family].flow) {
    const V = Float64Array.from(uniformVertices(size), (x) => 0.17 * Math.sin(2 * Math.PI * x) * (1 - 0.5 * x) + 0.05 * Math.sin(Math.PI * x));
    V[0] = V[size] = 0;
    return parametersOfField(V, basis).map((v) => Math.round(v * 1000) / 1000);
  }
  const wave = (count, size_, phase) => Float64Array.from({ length: count }, (_, k) => Math.round(1000 * size_ * Math.sin(1.9 * k + phase)) / 1000);
  if (family === 'linear') return wave(size, 0.9, 0.4);
  return Float64Array.from([...wave(size, 0.6, 0.4), ...wave(size, 0.6, 2.1), ...wave(size + 1, 0.9, 1.2)]);
}
