/**
 * Lesson 6, "Which parameters to optimise": the same fields described by other numbers.
 *
 * <dw-one-parameter> changes one parameter of each kind, the velocity at a vertex and a step of
 * the field, and shows which points each one moves. <dw-descent-race> finds a warp by gradient
 * descent from a signal and its warped copy, with each kind of parameters, as the recovery
 * study of the library does (benchmarks/recovery_study.py).
 */
import { nodalVelocities, stepVelocities } from '../families.js';
import { FieldPanel } from '../field-panel.js';
import { Figure, button, choice, controls, legend, notes, playButton, readout, slider, svg, set } from '../figure-kit.js';
import { Adam, gaussian, gradient, smoothTarget, testSignal } from '../optimise.js';
import { CombPanel, StripPlot } from '../panels.js';
import { cpaFlow, linspace, uniformVertices } from '../warp-core.js';

const minus = (text) => text.replace(/-/g, '−');

/** The pixels of two columns side by side, or of one above the other on a narrow screen. */
function columns(W) {
  const narrow = W < 600;
  const pad = narrow ? 14 : 22;
  const gap = 36;
  const width = narrow ? W - 2 * pad : (W - 2 * pad - gap) / 2;
  return { narrow, px: [0, 1].map((c) => (x) => pad + (narrow ? 0 : c * (width + gap)) + x * width) };
}

// ---------------------------------------------------------------------------------------------

const CELLS = 8;
const KINDS = [
  { title: 'The velocity at one vertex', velocities: nodalVelocities },
  { title: 'A step of the field at one vertex', velocities: stepVelocities },
];

class OneParameter extends Figure {
  setup() {
    const root = this.addStage('One parameter of each kind, and the points that each one moves');
    this.X = uniformVertices(CELLS);
    this.xs = linspace(0, 1, 201);
    this.panels = KINDS.map((kind) => ({
      field: new FieldPanel(this, root, { nCells: CELLS, vMax: 0.3, label: kind.title }),
      comb: new CombPanel(root, { label: 'Where each point of the axis goes' }),
    }));
    this.vertex = 3;
    this.value = 0.22;
    const row = controls(this);
    const change = (name) => (value) => ((this[name] = value), this.touched(), this.render());
    slider(row, { name: 'vertex', min: 1, max: CELLS - 1, step: 1, value: this.vertex, input: change('vertex'), wide: false });
    this.outVertex = readout(row);
    slider(row, { name: 'value', min: -0.3, max: 0.3, step: 0.01, value: this.value, input: change('value') });
    this.outValue = readout(row);
    this.note = notes(this, 2);
  }

  layout(W) {
    const { narrow, px } = columns(W);
    const fieldH = narrow ? 104 : 124;
    const combH = narrow ? 28 : 34;
    const height = 26 + fieldH + 38 + combH + 14;
    this.panels.forEach((panel, c) => {
      const top = 26 + (narrow ? c * (height + 6) : 0);
      panel.field.layout({ top, height: fieldH, px: px[c], small: true });
      panel.comb.layout({ top: top + fieldH + 38, height: combH, px: px[c] });
    });
    return narrow ? 2 * height + 6 : height;
  }

  render() {
    const { X, xs, vertex, value } = this;
    const theta = new Float64Array(CELLS - 1);
    theta[vertex - 1] = value;
    this.panels.forEach((panel, c) => {
      const V = KINDS[c].velocities(theta);
      const place = (x) => cpaFlow(x, X, V, 1).y;
      panel.field.render(V);
      panel.comb.render(place);
      const moved = xs.filter((x) => Math.abs(place(x) - x) > 1e-3);
      const share = Math.round((100 * moved.length) / xs.length);
      if (!moved.length) this.note(c, `${KINDS[c].title}: at zero, nothing moves.`);
      else if (c === 0) this.note(c, `${KINDS[c].title}: it moves the points between x = ${moved[0].toFixed(2)} and x = ${moved.at(-1).toFixed(2)}, ${share} % of the axis, and no others.`);
      else this.note(c, `${KINDS[c].title}: it moves ${share} % of the axis, the points on one side one way and those on the other side the other way.`);
    });
    this.outVertex.textContent = `x = ${X[vertex]}`;
    this.outValue.textContent = minus(value.toFixed(2));
  }
}

// ---------------------------------------------------------------------------------------------

const RACE_CELLS = 17;
const SAMPLES = 201;
const STEPS = 600;
const PER_FRAME = 4;
const START_TARGET = [
  [-0.37, -0.74],
  [0.45, -1.11],
  [-0.73, -0.02],
  [-1.02, 0.22],
];
/** How far the targets are from the identity, and the learning rate of each kind of parameters: those of the study. */
const SETS = {
  mild: { label: 'mild', amplitude: 0.25, rates: [0.003, 0.003] },
  medium: { label: 'medium', amplitude: 0.5, rates: [0.003, 0.01] },
};
const RUNNERS = [
  { name: 'Velocities at the vertices', velocities: nodalVelocities },
  { name: 'Steps of the field', velocities: stepVelocities },
];

class DescentRace extends Figure {
  setup() {
    legend(this, [
      ['dw-key-orig', 'what is to be matched'],
      ['', 'what the warp gives so far'],
    ]);
    const root = this.addStage('Gradient descent finding a warp with two kinds of parameters');
    this.X = uniformVertices(RACE_CELLS);
    this.xs = linspace(0, 1, SAMPLES);
    this.columns = RUNNERS.map((runner) => {
      const title = svg('text', { class: 'dw-label dw-title' }, root);
      title.textContent = `Parameters: ${runner.name.toLowerCase()}`;
      const signal = new StripPlot(root, { label: 'The signal, read through the warp' });
      const moved = new StripPlot(root, { label: 'How far the warp moves each point' });
      return {
        title,
        signal,
        moved,
        observed: signal.curve('dw-orig'),
        read: signal.curve('dw-warped dw-thin'),
        truth: moved.curve('dw-orig'),
        found: moved.curve('dw-warped'),
      };
    });
    this.set = 'medium';
    this.coefficients = START_TARGET;
    const row = controls(this);
    this.play = playButton(this, row, () => this.done() && this.restart());
    this.progress = readout(row);
    button(row, 'Start again', () => {
      this.playing = false;
      this.restart();
      this.touched();
      this.render();
    });
    button(row, 'New target', () => this.newTarget());
    choice(row, 'Target', Object.entries(SETS).map(([key, { label }]) => [key, label]), this.set, (value) => ((this.set = value), this.makeTarget()));
    this.note = notes(this, 3);
    this.makeTarget();
  }

  newTarget() {
    this.coefficients = Array.from({ length: 4 }, () => [gaussian(), gaussian()]);
    this.makeTarget();
  }

  makeTarget() {
    this.target = smoothTarget(this.coefficients, SETS[this.set].amplitude, SAMPLES);
    this.observed = Float64Array.from(this.target, testSignal);
    this.playing = false;
    this.restart();
    if (this.svg.hasAttribute('viewBox')) {
      this.touched();
      this.render();
    }
  }

  restart() {
    this.runs = RUNNERS.map((runner, c) => {
      const loss = (params) => {
        const V = runner.velocities(params);
        let sum = 0;
        for (let i = 0; i < SAMPLES; i++) sum += (testSignal(cpaFlow(this.xs[i], this.X, V, 1).y) - this.observed[i]) ** 2;
        return sum / SAMPLES;
      };
      return { loss, params: new Float64Array(RACE_CELLS - 1), adam: new Adam(RACE_CELLS - 1, SETS[this.set].rates[c]) };
    });
    this.step = 0;
  }

  done() {
    return this.step >= STEPS;
  }

  tick() {
    for (let i = 0; i < PER_FRAME && !this.done(); i++) {
      for (const run of this.runs) run.adam.step(run.params, gradient(run.loss, run.params));
      this.step++;
    }
    if (this.done()) this.playing = false;
  }

  layout(W) {
    const { narrow, px } = columns(W);
    const signalH = narrow ? 70 : 84;
    const movedH = narrow ? 70 : 84;
    const height = 18 + 34 + signalH + 50 + movedH + 22;
    this.columns.forEach((column, c) => {
      const top = narrow ? c * (height + 10) : 0;
      set(column.title, { x: px[c](0), y: top + 14 });
      column.signal.layout({ top: top + 18 + 34, height: signalH, px: px[c] });
      column.moved.layout({ top: top + 18 + 34 + signalH + 50, height: movedH, px: px[c] });
    });
    return narrow ? 2 * height + 10 : height;
  }

  render() {
    const { xs, X, target, observed } = this;
    const truth = Float64Array.from(target, (y, i) => y - xs[i]);
    const span = 1.15 * Math.max(...truth.map(Math.abs), 0.05);
    const errors = this.runs.map((run, c) => {
      const column = this.columns[c];
      const V = RUNNERS[c].velocities(run.params);
      const y = Float64Array.from(xs, (x) => cpaFlow(x, X, V, 1).y);
      column.signal.scale(-2, 2, null, () => '');
      column.signal.draw(column.observed, xs, observed);
      column.signal.draw(column.read, xs, y.map(testSignal));
      column.moved.scale(-span, span, 0, (v) => (v === 0 ? '0' : minus(v.toFixed(2))));
      column.moved.draw(column.truth, xs, truth);
      column.moved.draw(column.found, xs, y.map((v, i) => v - xs[i]));
      return Math.max(...y.map((v, i) => Math.abs(v - target[i])));
    });
    this.play.show();
    this.progress.textContent = `step ${this.step} of ${STEPS}`;
    errors.forEach((error, c) => {
      const far = `${RUNNERS[c].name}: the warp is at most ${error.toFixed(3)} from the target`;
      if (!this.done()) this.note(c, `${far}.`);
      else if (error < 0.01) this.note(c, `${far}. Recovered: closer than 0.01 everywhere.`, 'good');
      else this.note(c, `${far}. Not recovered: it has stopped somewhere else.`, 'bad');
    });
    this.note(2, this.step === 0 ? 'Both start from the identity, the warp that moves nothing. Press play.' : '');
  }
}

customElements.define('dw-one-parameter', OneParameter);
customElements.define('dw-descent-race', DescentRace);
