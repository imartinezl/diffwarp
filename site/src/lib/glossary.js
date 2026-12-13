/**
 * The words of the glossary as the pages write them. `entries(markdown)` reads the glossary
 * page (`content/docs/about/glossary.md`: one heading and one paragraph per word) and gives,
 * for each word, the text of its entry and the forms under which a page may use it. No DOM
 * here: the site reads it when it is built, and so do the tests.
 */

/** The forms of each word, besides its heading in lower case. A word that is not here has only that one. */
export const FORMS = {
  Alignment: ['alignment'],
  Basis: ['basis', 'bases'],
  Batch: ['batch', 'batches'],
  Cell: ['cell', 'cells'],
  'Closed form': ['closed form', 'closed-form'],
  CPA: ['continuous piecewise-affine', 'piecewise-affine', 'CPA'],
  'Derivative of a warp': ['derivative of a warp', 'derivative of the warp', 'derivative of the map', 'log-derivative'],
  Diffeomorphism: ['diffeomorphism', 'diffeomorphisms'],
  Flow: ['flow', 'flows'],
  Gradient: ['gradient', 'gradients'],
  'Increasing map': ['increasing map', 'increasing maps'],
  'Jacobian determinant': ['Jacobian determinant', 'determinant'],
  Kernel: ['kernel', 'kernels'],
  'Logarithmic axis': ['logarithmic'],
  'Numerical integration': ['numerical integration', 'Runge-Kutta'],
  Parameters: ['parameters', 'parameter'],
  'Round trip': ['round trip', 'round-trip'],
  Signal: ['signal', 'signals'],
  Spline: ['spline', 'splines'],
  Trajectory: ['trajectory', 'trajectories'],
  'Velocity field': ['velocity field', 'velocity fields'],
  Vertex: ['vertex', 'vertices'],
  Warp: ['warp', 'warps'],
};

/** The anchor that the page of the glossary gives to a heading. */
export const anchor = (heading) => heading.toLowerCase().replace(/[^a-z0-9 -]/g, '').trim().replace(/ +/g, '-');

/** The entries of the glossary page: `{ word, id, text, forms }`, in the order of the page. */
export function entries(markdown) {
  const body = markdown.replace(/^---[\s\S]*?\n---\n/, '');
  return body
    .split(/\n## /)
    .slice(1)
    .map((section) => {
      const [heading, ...rest] = section.split('\n');
      const word = heading.trim();
      const text = rest
        .join('\n')
        .trim()
        .split(/\n\s*\n/)[0]
        .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1') // a link: its text
        .replace(/[`*]/g, '')
        .replace(/\s+/g, ' ');
      return { word, id: anchor(word), text, forms: FORMS[word] ?? [word.toLowerCase()] };
    });
}

/**
 * Where the words of the glossary are in a text: `[{ start, end, entry }]`, in order and
 * without overlaps, the longest form first where two start at the same place. A form counts
 * only as a whole word: `warp` is not found in `diffwarp`.
 */
export function find(text, list) {
  const forms = [];
  list.forEach((entry, i) => entry.forms.forEach((form) => forms.push([form.toLowerCase(), i])));
  forms.sort((a, b) => b[0].length - a[0].length);
  const lower = text.toLowerCase();
  const inside = (c) => c !== undefined && /[\w-]/.test(c);
  const found = [];
  let from = 0;
  while (from < lower.length) {
    let best = null;
    for (const [form, i] of forms) {
      let at = lower.indexOf(form, from);
      while (at !== -1 && (inside(lower[at - 1]) || inside(lower[at + form.length]))) at = lower.indexOf(form, at + 1);
      if (at !== -1 && (!best || at < best.start)) best = { start: at, end: at + form.length, entry: i };
    }
    if (!best) break;
    found.push(best);
    from = best.end;
  }
  return found;
}
