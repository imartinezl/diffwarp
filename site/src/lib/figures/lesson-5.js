/**
 * Lesson 5, "Four families of warps": other ways of making an increasing map.
 *
 * <dw-spline-knots> joins a few knots with straight pieces and with the smooth pieces of a
 * spline, and draws how much each of the two maps stretches. <dw-family-fit> fits the flow, the
 * piecewise-linear map and the spline to one target with the same number of parameters.
 */
import { increasingKnots, piecewiseLinear, rationalQuadratic, rationalQuadraticKnots, stepVelocities } from '../families.js';
import { Figure, button, choice, clamp, controls, handle, html, legend, notes, set } from '../figure-kit.js';
import { leastSquares, smoothTarget } from '../optimise.js';
import { MapPanel, StripPlot } from '../panels.js';
import { cpaFlow, linspace, uniformVertices } from '../warp-core.js';

const minus = (text) => text.replace(/-/g, '−');
const small = (v) => minus(v.toExponential(1));

// ---------------------------------------------------------------------------------------------

const BINS = 4;
const KNOTS = uniformVertices(BINS);
const START_VALUES = [0, 0.12, 0.3, 0.8, 1];
const START_SLOPES = [0.5, 0.5, 1.6, 0.9, 0.6];
const GAP = 0.03; // the least that a knot stays above the one before
const REACH = 0.07; // how far from its knot, along the axis, the dot of a slope is drawn

class SplineKnots extends Figure {
  setup() {
    legend(this, [
      ['', 'smooth pieces: a spline'],
      ['dw-key-steps', 'straight pieces'],
    ]);
    const root = this.addStage('A few knots joined by straight pieces and by the smooth pieces of a spline');
    this.map = new MapPanel(root);
    this.straight = this.map.curve('dw-steps');
    this.smooth = this.map.curve('dw-warped');
    this.tangents = this.map.curve('dw-guide');
    this.strip = new StripPlot(root, { label: 'Stretch of each map' });
    this.straightStretch = this.strip.curve('dw-steps');
    this.smoothStretch = this.strip.curve('dw-warped');
    this.hint = html('p', { className: 'dw-caption', textContent: 'Large dots: where a knot goes. Small dots: the slope of the spline at a knot.' }, this);
    this.xs = linspace(0, 1, 241);
    this.Y = Float64Array.from(START_VALUES);
    this.D = Float64Array.from(START_SLOPES);
    this.knots = [1, 2, 3].map((k) =>
      handle(this, root, {
        label: `Where the knot at ${KNOTS[k]} goes`,
        hint: k === 2,
        move: (_, y) => this.setValue(k, (this.map.top + this.map.size - y) / this.map.size),
        step: (dx, dy) => this.setValue(k, this.Y[k] + 0.01 * (dx + dy)),
      }),
    );
    this.slopes = Array.from(KNOTS, (_, k) =>
      handle(this, root, {
        label: `Slope of the spline at the knot at ${KNOTS[k]}`,
        dot: 4.5,
        hit: 13,
        move: (_, y) => this.setSlope(k, ((this.map.top + this.map.size - y) / this.map.size - this.Y[k]) / (this.side(k) * REACH)),
        step: (dx, dy) => this.setSlope(k, this.D[k] + 0.05 * (dx + dy)),
      }),
    );
    const row = controls(this);
    button(row, 'Slopes of the straight pieces', () => this.matchSlopes());
    button(row, 'Reset', () => this.reset());
    this.note = notes(this, 2);
  }

  /** The dot of a slope is drawn to the right of its knot, and to the left of the last one. */
  side(k) {
    return k === BINS ? -1 : 1;
  }

  setValue(k, value) {
    this.Y[k] = clamp(value, this.Y[k - 1] + GAP, this.Y[k + 1] - GAP);
    this.render();
  }

  setSlope(k, slope) {
    this.D[k] = clamp(slope, 0.05, 5);
    this.render();
  }

  /** At each knot, the mean of the slopes of the two straight pieces that meet there. */
  matchSlopes() {
    const pieces = Array.from({ length: BINS }, (_, k) => (this.Y[k + 1] - this.Y[k]) * BINS);
    this.D = Float64Array.from(KNOTS, (_, k) => 0.5 * (pieces[Math.max(k - 1, 0)] + pieces[Math.min(k, BINS - 1)]));
    this.touched();
    this.render();
  }

  reset() {
    this.Y = Float64Array.from(START_VALUES);
    this.D = Float64Array.from(START_SLOPES);
    this.touched();
    this.render();
  }

  layout(W) {
    const narrow = W < 560;
    const pad = narrow ? 14 : 22;
    const { left, bottom, top } = MapPanel.margin;
    const size = narrow ? Math.min(W - 2 * pad - left, 300) : Math.min(290, W * 0.44);
    this.map.layout({ left: pad + left, top, size });
    const from = narrow ? pad : pad + left + size + 44;
    const px = (x) => from + x * (W - pad - from);
    const stripTop = narrow ? top + size + bottom + 28 : top + 26;
    const stripH = narrow ? 110 : size - 46;
    this.strip.layout({ top: stripTop, height: stripH, px });
    return narrow ? stripTop + stripH + 22 : top + size + bottom + 4;
  }

  render() {
    const { xs, Y, D, map, strip } = this;
    const smooth = Array.from(xs, (x) => rationalQuadratic(x, KNOTS, Y, D));
    const straight = Array.from(xs, (x) => piecewiseLinear(x, Y));
    map.draw(this.straight, KNOTS.length, (k) => [KNOTS[k], Y[k]]);
    map.draw(this.smooth, xs.length, (i) => [xs[i], smooth[i].y]);
    const stretchSmooth = smooth.map((r) => Math.exp(r.logDerivative));
    const pieces = Array.from({ length: BINS }, (_, k) => (Y[k + 1] - Y[k]) * BINS);
    const top = Math.max(2, Math.ceil(Math.max(...stretchSmooth, ...pieces)));
    strip.scale(0, top, 1, String);
    strip.draw(this.smoothStretch, xs, stretchSmooth);
    // The slope of the straight pieces is a staircase: drawn with its risers
    let stairs = '';
    pieces.forEach((slope, k) => {
      stairs += `${k ? 'L' : 'M'}${strip.px(KNOTS[k]).toFixed(1)} ${strip.vy(slope).toFixed(1)}H${strip.px(KNOTS[k + 1]).toFixed(1)}`;
    });
    set(this.straightStretch, { d: stairs });

    let tangents = '';
    this.knots.forEach((g, i) => set(g, { transform: `translate(${map.mx(KNOTS[i + 1]).toFixed(1)} ${map.my(Y[i + 1]).toFixed(1)})`, 'aria-valuenow': Y[i + 1].toFixed(2) }));
    this.slopes.forEach((g, k) => {
      const [x, y] = [KNOTS[k] + this.side(k) * REACH, Y[k] + this.side(k) * REACH * D[k]];
      set(g, { transform: `translate(${map.mx(x).toFixed(1)} ${map.my(y).toFixed(1)})`, 'aria-valuenow': D[k].toFixed(2) });
      tangents += `M${map.mx(KNOTS[k]).toFixed(1)} ${map.my(Y[k]).toFixed(1)}L${map.mx(x).toFixed(1)} ${map.my(y).toFixed(1)}`;
    });
    set(this.tangents, { d: tangents });

    const jumps = pieces.slice(1).map((slope, k) => Math.abs(slope - pieces[k]));
    const largest = jumps.indexOf(Math.max(...jumps));
    this.note(0, `Straight pieces: the stretch jumps at every knot, the most at x = ${KNOTS[largest + 1]}, from ${pieces[largest].toFixed(2)} to ${pieces[largest + 1].toFixed(2)}.`, 'bad');
    this.note(1, `Spline: the stretch has no jumps. It goes from ${Math.min(...stretchSmooth).toFixed(2)} to ${Math.max(...stretchSmooth).toFixed(2)} and at each knot it is the slope that you set.`, 'good');
  }
}

// ---------------------------------------------------------------------------------------------

const SAMPLES = 201;
const XS = linspace(0, 1, SAMPLES);

/** An increasing map with corners: straight pieces between knots that are not equally spaced. */
function corners(x) {
  const X = [0, 0.13, 0.3, 0.46, 0.69, 0.85, 1];
  const Y = [0, 0.21, 0.29, 0.56, 0.63, 0.91, 1];
  let k = 0;
  while (k < X.length - 2 && x >= X[k + 1]) k++;
  return Y[k] + ((Y[k + 1] - Y[k]) * (x - X[k])) / (X[k + 1] - X[k]);
}

const WAVES = [
  [0.9, -0.5],
  [-0.6, 0.8],
  [0.5, 0.4],
  [-0.3, -0.6],
];
const TARGETS = {
  smooth: { label: 'a smooth map', values: () => smoothTarget(WAVES, 0.5, SAMPLES) },
  strong: { label: 'a stronger smooth map', values: () => smoothTarget(WAVES, 1.0, SAMPLES) },
  corners: { label: 'a map with corners', values: () => Float64Array.from(XS, corners) },
};

/** The three families with `budget` parameters each: what a row of parameters gives at a point. */
const FAMILIES = [
  {
    key: 'flow',
    name: 'Flow',
    className: 'dw-series-a',
    size: (budget) => `${budget + 1} cells`,
    map: (params) => {
      const X = uniformVertices(params.length + 1);
      const V = stepVelocities(params);
      return (x) => cpaFlow(x, X, V, 1);
    },
  },
  {
    key: 'linear',
    name: 'Straight pieces',
    className: 'dw-series-b',
    size: (budget) => `${budget} segments`,
    map: (params) => {
      const Y = increasingKnots(params, 1e-4);
      return (x) => piecewiseLinear(x, Y);
    },
  },
  {
    key: 'spline',
    name: 'Spline',
    className: 'dw-series-c',
    size: (budget) => `${(budget - 1) / 3} bins`,
    map: (params) => {
      const { X, Y, D } = rationalQuadraticKnots(params);
      return (x) => rationalQuadratic(x, X, Y, D);
    },
  },
];

const fits = new Map();
/** The least-squares fit of a family to a target, from the identity; kept once made. */
function fitOf(family, target, budget) {
  const key = `${family.key} ${target} ${budget}`;
  if (!fits.has(key)) {
    const values = targetOf(target);
    const residuals = (params) => {
      const at = family.map(params);
      return Float64Array.from(XS, (x, i) => at(x).y - values[i]);
    };
    const { params } = leastSquares(residuals, new Float64Array(budget));
    const at = family.map(params);
    const points = Array.from(XS, at);
    fits.set(key, {
      error: Float64Array.from(points, (r, i) => r.y - values[i]),
      stretch: Float64Array.from(points, (r) => Math.exp(r.logDerivative)),
      values: Float64Array.from(points, (r) => r.y),
    });
  }
  return fits.get(key);
}

const targets = new Map();
function targetOf(name) {
  if (!targets.has(name)) targets.set(name, TARGETS[name].values());
  return targets.get(name);
}

class FamilyFit extends Figure {
  setup() {
    this.target = 'smooth';
    this.budget = 7;
    const top = controls(this);
    top.classList.add('dw-controls-top');
    choice(top, 'Target', Object.entries(TARGETS).map(([key, { label }]) => [key, label]), this.target, (value) => this.change({ target: value }));
    choice(top, 'Parameters', [7, 16, 31].map((n) => [String(n), `${n} in each family`]), String(this.budget), (value) => this.change({ budget: Number(value) }));
    legend(this, [['dw-key-orig', 'the target'], ...FAMILIES.map((family) => [`dw-key-series ${family.className}`, family.name.toLowerCase()])]);
    const root = this.addStage('The fits of three families of warps to one target');
    this.map = new MapPanel(root);
    this.targetLine = this.map.curve('dw-orig');
    this.fitLines = FAMILIES.map((family) => this.map.curve(`dw-series ${family.className}`));
    this.errors = new StripPlot(root, { label: 'Error of each fit' });
    this.errorLines = FAMILIES.map((family) => this.errors.curve(`dw-series ${family.className}`));
    this.stretch = new StripPlot(root, { label: 'Stretch of each fit' });
    this.stretchTarget = this.stretch.curve('dw-orig');
    this.stretchLines = FAMILIES.map((family) => this.stretch.curve(`dw-series ${family.className}`));
    this.note = notes(this, 4);
  }

  change(state) {
    Object.assign(this, state);
    this.touched();
    this.note(3, 'Fitting…');
    // After the page has drawn the line above: the largest fits take a moment
    setTimeout(() => this.render(), 20);
  }

  layout(W) {
    const narrow = W < 560;
    const pad = narrow ? 14 : 22;
    const { left, bottom, top } = MapPanel.margin;
    const size = narrow ? Math.min(W - 2 * pad - left, 300) : Math.min(280, W * 0.42);
    this.map.layout({ left: pad + left, top, size });
    const from = narrow ? pad : pad + left + size + 48;
    const px = (x) => from + x * (W - pad - from);
    const stripH = narrow ? 92 : (size - 74) / 2;
    const first = narrow ? top + size + bottom + 28 : top + 22;
    this.errors.layout({ top: first, height: stripH, px });
    const second = first + stripH + 52;
    this.stretch.layout({ top: second, height: stripH, px });
    return narrow ? second + stripH + 22 : top + size + bottom + 4;
  }

  render() {
    const values = targetOf(this.target);
    const results = FAMILIES.map((family) => fitOf(family, this.target, this.budget));
    this.map.draw(this.targetLine, SAMPLES, (i) => [XS[i], values[i]]);
    results.forEach((fit, f) => this.map.draw(this.fitLines[f], SAMPLES, (i) => [XS[i], fit.values[i]]));

    const worst = results.map((fit) => Math.max(...fit.error.map(Math.abs)));
    const span = Math.max(...worst) * 1.08;
    this.errors.scale(-span, span, 0, (v) => (v === 0 ? '0' : small(v)));
    results.forEach((fit, f) => this.errors.draw(this.errorLines[f], XS, fit.error));

    // The stretch of the target, from its samples
    const slope = Float64Array.from(XS, (_, i) => (values[Math.min(i + 1, SAMPLES - 1)] - values[Math.max(i - 1, 0)]) / (XS[Math.min(i + 1, SAMPLES - 1)] - XS[Math.max(i - 1, 0)]));
    const top = Math.max(2, Math.ceil(Math.max(...slope, ...results.flatMap((fit) => Array.from(fit.stretch)))));
    this.stretch.scale(0, top, 1, String);
    this.stretch.draw(this.stretchTarget, XS, slope);
    results.forEach((fit, f) => this.stretch.draw(this.stretchLines[f], XS, fit.stretch));

    const best = worst.indexOf(Math.min(...worst));
    FAMILIES.forEach((family, f) => this.note(f, `${family.name}, ${family.size(this.budget)}: at most ${small(worst[f])} from the target${f === best ? ', the closest of the three' : ''}.`, f === best ? 'good' : ''));
    this.note(3, 'Each fit starts from the identity and is improved step by step until it stops getting better.');
  }
}

customElements.define('dw-spline-knots', SplineKnots);
customElements.define('dw-family-fit', FamilyFit);
