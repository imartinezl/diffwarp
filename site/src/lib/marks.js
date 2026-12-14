/**
 * The marks of the site: the lines that a flow draws, as the `d` of SVG paths.
 *
 * Each mark is a few points of an interval followed in time by the flow of a velocity field,
 * with the closed form of `warp-core.js`: the lines bunch and spread and never cross, which is
 * why the map can be undone. Nothing here is drawn by hand. The functions have no DOM and no
 * randomness of their own, so the site computes its marks when it is built: the same name
 * gives the same field on every build.
 */
import { cpaFlow, uniformVertices } from './warp-core.js';

/** Numbers in [0, 1) that depend only on `text`. */
export function seeded(text) {
  let h = 1779033703 ^ text.length;
  for (let i = 0; i < text.length; i++) {
    h = Math.imul(h ^ text.charCodeAt(i), 3432918353);
    h = (h << 13) | (h >>> 19);
  }
  let a = h >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * The field of a name: a few sines sampled at the vertices of `cells` cells, zero at both
 * ends, scaled so that its largest speed is `largest` (in lengths of the interval per unit of
 * time). The same kind of field as the "New field" button of the figures.
 */
export function fieldOf(name, cells = 8, largest = 0.16) {
  const random = seeded(name);
  const X = uniformVertices(cells);
  const waves = [1, 2, 3].map((j) => ({ j, size: (random() * 2 - 1) / j ** 0.5, phase: random() * 2 * Math.PI }));
  const V = Array.from(X, (x) => waves.reduce((sum, w) => sum + w.size * Math.sin(w.j * Math.PI * x + w.phase), 0));
  V[0] = V[cells] = 0;
  const top = Math.max(...V.map(Math.abs)) || 1;
  return { X, V: V.map((v) => (v * largest) / top) };
}

/**
 * Where `count` equally spaced points of [0, 1] are at `samples` moments from time 0 to `t`:
 * one array of positions per point.
 */
export function flowLines({ X, V }, { count = 49, t = 1, samples = 7 } = {}) {
  return Array.from({ length: count }, (_, i) => {
    const x = count === 1 ? 0.5 : i / (count - 1);
    return Array.from({ length: samples }, (_, k) => cpaFlow(x, X, V, (t * k) / (samples - 1)).y);
  });
}

/**
 * The lines as paths in a box `width` by `height`, time running down (or up, with `undo`: the
 * same map undone). Every `every`-th line goes to `major`, the rest to `minor`.
 */
export function linesAsPaths(lines, { width = 1000, height = 24, every = 8, undo = false, inset = 0 } = {}) {
  let minor = '';
  let major = '';
  lines.forEach((line, i) => {
    const last = line.length - 1;
    let d = '';
    line.forEach((x, k) => {
      const y = ((undo ? last - k : k) / last) * height;
      d += `${k ? 'L' : 'M'}${(inset + x * (width - 2 * inset)).toFixed(2)} ${y.toFixed(2)}`;
    });
    if (i % every === 0) major += d;
    else minor += d;
  });
  return { minor, major };
}

/** The field of the logo: it pushes the left of the interval to the right and the right to the left. */
export const LOGO_FIELD = { X: uniformVertices(4), V: [0, 0.3, 0.12, -0.2, 0] };

/**
 * The logo: seven points of the interval followed for a time of 1, in a square of side `size`
 * with a margin of `inset`. The two ends do not move, so the first and last lines are straight.
 */
export function logoPath(size = 24, inset = 3) {
  const lines = flowLines(LOGO_FIELD, { count: 7, samples: 9 });
  const span = size - 2 * inset;
  return lines
    .map((line) => line.map((x, k) => `${k ? 'L' : 'M'}${(inset + x * span).toFixed(2)} ${(inset + (k / (line.length - 1)) * span).toFixed(2)}`).join(''))
    .join('');
}
