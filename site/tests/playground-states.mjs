/**
 * Prints, as JSON, states of the playground of every family and size, each with the Python
 * that the playground writes for it and what its JavaScript computes at 200 points.
 * `check_playground.py` runs that Python with the library and compares.
 */
import { FAMILIES, makeWarp, parameterCount, parametersOfField, pythonCode, startParameters, vertexVelocities } from '../src/lib/playground-model.js';
import { linspace } from '../src/lib/warp-core.js';

let seed = 7;
const random = () => ((seed = (seed * 1103515245 + 12345) % 2147483648), (seed / 2147483648) * 2 - 1);

const states = [];
for (const family of Object.keys(FAMILIES)) {
  for (const size of FAMILIES[family].sizes) {
    for (const basis of FAMILIES[family].flow ? ['step', 'nodal'] : ['step']) {
      for (const variant of ['start', 'random']) {
        const first = variant === 'start';
        const state = { family, size, basis, method: first ? 'rk4' : 'euler', nSteps: first ? 12 : 40, t: first ? 1 : -0.37, params: null };
        state.params = startParameters(state);
        if (!first) state.params = state.params.map(() => Math.round(250 * random()) / 1000);
        if (state.params.length !== parameterCount(state)) throw new Error(`${family}: wrong number of parameters`);
        states.push(state);
      }
    }
  }
}

// Writing a field in the other basis has to give the same field
for (const state of states.filter((s) => FAMILIES[s.family].flow)) {
  const V = vertexVelocities(state);
  for (const basis of ['step', 'nodal']) {
    const again = vertexVelocities({ basis, params: parametersOfField(V, basis) });
    if (V.some((v, k) => Math.abs(v - again[k]) > 1e-15)) throw new Error(`the ${basis} basis does not give the field back`);
  }
}

const xs = linspace(0, 1, 200);
const out = states.map((state) => {
  const warp = makeWarp(state);
  const there = Array.from(xs, (x) => warp.map(x));
  return {
    name: `${state.family}, size ${state.size}, ${state.basis} basis, t = ${state.t}`,
    code: pythonCode(state),
    y: there.map((r) => r.y),
    log: there.map((r) => r.logDerivative),
    back: there.map((r) => warp.map(r.y, true).y),
  };
});
process.stdout.write(JSON.stringify(out));
