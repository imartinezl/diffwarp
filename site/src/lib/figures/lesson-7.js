/**
 * Lesson 7, "Aligning signals": one warp per recording, found so that the recordings agree.
 *
 * <dw-read-or-carry> shows the two things that "warping a signal" can mean, and which one the
 * library does. <dw-align> finds by gradient descent the warp of each of a few recordings.
 * <dw-squeeze> shows how the variance can fall with nothing aligned, as `tests/test_losses.py`
 * of the library measures it.
 */
import { alignmentProblem, meanSeries, readAt, squeezeField, squeezed, variance } from '../alignment.js';
import { FieldFigure, FieldPanel } from '../field-panel.js';
import { Figure, button, checkbox, choice, clamp, controls, handle, legend, notes, pathThrough, playButton, readout, set, signal, slider, svg } from '../figure-kit.js';
import { Adam } from '../optimise.js';
import { CombPanel, SignalPanel, StripPlot } from '../panels.js';
import { cpaFlow } from '../warp-core.js';

const minus = (text) => text.replace(/-/g, '−');
const percent = (ratio) => `${(100 * ratio).toFixed(100 * ratio >= 9.95 ? 0 : 1)} %`;

// ---------------------------------------------------------------------------------------------

class ReadOrCarry extends FieldFigure {
  setup() {
    this.mode = 'read';
    const top = controls(this);
    top.classList.add('dw-controls-top');
    choice(
      top,
      'The output is the recording',
      [
        ['read', 'read through the warp (the library)'],
        ['carried', 'carried by the warp (the first lessons)'],
      ],
      this.mode,
      (value) => ((this.mode = value), this.touched(), this.render()),
    );
    legend(this, [
      ['dw-key-orig', 'the recording'],
      ['', 'the output'],
    ]);
    const root = this.addStage('A recording read through a warp, or carried by it');
    this.signal = new SignalPanel(root);
    this.guide = svg('path', { class: 'dw-guide' }, root);
    this.arrow = svg('path', { class: 'dw-arrow dw-arrow-read' }, root);
    this.from = svg('circle', { class: 'dw-ghost', r: 5 }, root);
    this.to = svg('circle', { class: 'dw-mark', r: 4.5 }, root);
    this.comb = new CombPanel(root, { label: 'Where the warp takes each point of the axis' });
    this.useField(root, { store: 'lesson-7', start: [0, 0.1, 0.16, 0.13, 0.06, 0.0, -0.04, -0.03, 0] });
    this.probe = 0.3;
    const move = (x) => ((this.probe = clamp(x, 0, 1)), this.render());
    this.handle = handle(this, root, {
      label: 'The point of the axis to look at',
      cursor: 'ew-resize',
      hint: true,
      move: (x) => move((x - this.px(0)) / (this.px(1) - this.px(0))),
      step: (dx, dy) => move(this.probe + 0.01 * (dx + dy)),
    });
    this.note = notes(this, 2);
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    this.px = (x) => pad + x * (W - 2 * pad);
    const sigH = small ? 124 : 160;
    this.signal.layout({ top: 8, height: sigH, px: this.px });
    const combTop = 8 + sigH + 44;
    const combH = small ? 26 : 32;
    this.comb.layout({ top: combTop, height: combH, px: this.px });
    const fieldTop = combTop + combH + 38;
    const fieldH = small ? 108 : 128;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px: this.px, small });
    return fieldTop + fieldH + 6;
  }

  render() {
    const { X, V, px, probe, mode } = this;
    const warp = (x) => cpaFlow(x, X, V, 1).y;
    const unwarp = (x) => cpaFlow(x, X, V, -1).y;
    // Read through w, the graph of the output is that of the recording carried by the inverse of w
    this.signal.render(mode === 'read' ? unwarp : warp);
    this.comb.render(warp);
    this.fieldPanel.render(V);
    const sy = this.signal.sy;
    const there = warp(probe);
    const height = mode === 'read' ? signal(there) : signal(probe);
    const [start, end] = mode === 'read' ? [there, probe] : [probe, there];
    set(this.from, { cx: px(start).toFixed(1), cy: sy(height).toFixed(1) });
    set(this.to, { cx: px(end).toFixed(1), cy: sy(height).toFixed(1) });
    const head = Math.sign(end - start) * Math.min(6, Math.abs(px(end) - px(start)));
    set(this.arrow, { d: `M${px(start).toFixed(1)} ${sy(height).toFixed(1)}H${px(end).toFixed(1)}m${-head} -4l${head} 4l${-head} 4` });
    set(this.guide, { d: `M${px(probe).toFixed(1)} ${sy(0)}V${sy(height).toFixed(1)}` });
    set(this.handle, { transform: `translate(${px(probe).toFixed(1)} ${sy(0)})`, 'aria-valuenow': probe.toFixed(2) });
    if (mode === 'read') {
      this.note(0, `The warp takes x = ${probe.toFixed(2)} to ${there.toFixed(2)}. The output at ${probe.toFixed(2)} is what the recording has at ${there.toFixed(2)}.`);
      this.note(1, 'Where the field pushes right, the output shows what the recording has further right: its features appear earlier.');
    } else {
      this.note(0, `The warp takes x = ${probe.toFixed(2)} to ${there.toFixed(2)}. What the recording has at ${probe.toFixed(2)} appears in the output at ${there.toFixed(2)}.`);
      this.note(1, 'Where the field pushes right, the features of the recording appear later in the output.');
    }
  }
}

// ---------------------------------------------------------------------------------------------

const ALIGN_STEPS = 300;
const RATE = 0.01;
const PROBLEM = alignmentProblem();
const { grid: GRID, series: SERIES } = PROBLEM;
const SAMPLES = GRID.length;
const LOSSES = {
  variance: 'the variance',
  prior: 'the variance and a smoothness prior',
  centred: 'the variance, with centred parameters',
};

/** A few thin lines and a thick one over a baseline: several series and their mean. */
class Bundle {
  constructor(root, label, count) {
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = label;
    this.base = svg('line', { class: 'dw-rule' }, root);
    this.lines = Array.from({ length: count }, () => svg('path', { class: 'dw-bundle' }, root));
    this.mean = svg('path', { class: 'dw-warped' }, root);
  }

  layout({ top, height, px, low = 0, high = 1.15 }) {
    this.px = px;
    this.y = (v) => top + height - ((v - low) / (high - low)) * height;
    set(this.label, { x: px(0), y: top - 8 });
    set(this.base, { x1: px(0), x2: px(1), y1: this.y(0), y2: this.y(0) });
  }

  render(rows, mean = null) {
    const path = (row) => pathThrough(row.length, (j) => [this.px(j / (row.length - 1)), this.y(row[j])]);
    rows.forEach((row, i) => set(this.lines[i], { d: path(row) }));
    set(this.mean, { d: mean ? path(mean) : '' });
  }
}

class Align extends Figure {
  setup() {
    legend(this, [
      ['dw-key-bundle', 'each recording'],
      ['', 'their mean'],
    ]);
    const root = this.addStage('Five recordings of the same event, aligned by gradient descent');
    this.before = new Bundle(root, 'As recorded: three bumps, never at the same time', SERIES.length);
    this.after = new Bundle(root, 'Each one read through its own warp', SERIES.length);
    this.moves = new Bundle(root, 'How far each warp moves the points of the axis', SERIES.length);
    this.loss = 'variance';
    const row = controls(this);
    this.play = playButton(this, row, () => this.done() && this.restart());
    this.progress = readout(row);
    button(row, 'Start again', () => {
      this.playing = false;
      this.restart();
      this.touched();
      this.render();
    });
    choice(row, 'Minimise', Object.entries(LOSSES), this.loss, (value) => {
      this.loss = value;
      this.playing = false;
      this.restart();
      this.touched();
      this.render();
    });
    this.note = notes(this, 3);
    this.startVariance = variance(SERIES);
    this.restart();
  }

  restart() {
    this.params = new Float64Array(PROBLEM.size);
    this.adam = new Adam(PROBLEM.size, RATE);
    this.step = 0;
  }

  done() {
    return this.step >= ALIGN_STEPS;
  }

  tick() {
    for (let i = 0; i < 2 && !this.done(); i++) {
      this.adam.step(this.params, PROBLEM.gradient(this.params, this.loss));
      this.step++;
    }
    if (this.done()) this.playing = false;
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    const px = (x) => pad + x * (W - 2 * pad);
    const height = small ? 96 : 118;
    this.before.layout({ top: 24, height, px });
    this.after.layout({ top: 24 + height + 40, height, px });
    const movesTop = 24 + 2 * (height + 40);
    this.moves.layout({ top: movesTop, height: 64, px, low: -0.2, high: 0.2 });
    return movesTop + 64 + 8;
  }

  render() {
    const positions = PROBLEM.positions(this.params, this.loss);
    const aligned = SERIES.map((row, i) => readAt(row, positions[i]));
    this.before.render(SERIES, meanSeries(SERIES));
    this.after.render(aligned, meanSeries(aligned));
    this.moves.render(positions.map((row) => Float64Array.from(row, (y, j) => y - GRID[j])));
    this.play.show();
    this.progress.textContent = `step ${this.step} of ${ALIGN_STEPS}`;
    const now = variance(aligned);
    const narrowest = Math.min(...positions.map((row) => Math.min(...Array.from({ length: SAMPLES - 1 }, (_, j) => (row[j + 1] - row[j]) * (SAMPLES - 1)))));
    const together = Math.max(...GRID.map((x, j) => Math.abs(positions.reduce((sum, row) => sum + row[j], 0) / positions.length - x)));
    this.note(0, `Variance of the five: ${percent(now / this.startVariance)} of what it was as recorded.`, this.step ? 'good' : '');
    this.note(1, this.step ? `The warp that squeezes most leaves a piece of the axis at ${narrowest.toFixed(2)} of its length. On average the five move a point by up to ${together.toFixed(3)}.` : 'Every warp starts as the identity. Press play.');
    this.note(2, this.done() ? 'What is left is mostly the difference in height between the recordings: a warp moves a bump along the axis and cannot make it taller.' : '');
  }
}

// ---------------------------------------------------------------------------------------------

class Squeeze extends Figure {
  setup() {
    const root = this.addStage('Four series read through one map that squeezes the part where they differ');
    this.bundle = new Bundle(root, 'Four series, read through the same map', 4);
    this.field = new FieldPanel(this, root, { nCells: 8, vMax: 0.4, label: 'The field of that map, the same for the four' });
    this.s = 0;
    this.centre = false;
    const row = controls(this);
    this.slider = slider(row, { name: 'strength', min: 0, max: 3, step: 0.05, value: this.s, input: (value) => ((this.s = value), this.touched(), this.render()) });
    this.out = readout(row);
    checkbox(row, 'Centre the parameters', this.centre, (checked) => ((this.centre = checked), this.touched(), this.render()));
    this.note = notes(this, 3);
    this.start = squeezed(0);
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    const px = (x) => pad + x * (W - 2 * pad);
    const height = small ? 130 : 170;
    this.bundle.layout({ top: 24, height, px, low: -2.1, high: 2.1 });
    const fieldTop = 24 + height + 44;
    const fieldH = small ? 100 : 116;
    this.field.layout({ top: fieldTop, height: fieldH, px, small });
    return fieldTop + fieldH + 6;
  }

  render() {
    // The four share the map: centred, their parameters are zero and the map is the identity
    const s = this.centre ? 0 : this.s;
    const now = squeezed(s);
    this.bundle.render(now.read);
    this.field.render(squeezeField(s));
    this.out.textContent = `s = ${this.s.toFixed(2)}`;
    this.note(0, `Variance: ${percent(now.plain / this.start.plain)} of what it was.${s > 0.3 ? ' Nothing has been aligned: the map has only made the bump narrower.' : ''}`, s > 0.3 ? 'bad' : '');
    this.note(1, `Elastic variance: ${percent(now.elastic / this.start.elastic)} of what it was.`, s > 0.3 ? 'good' : '');
    this.note(2, this.centre ? 'Centred: the part of the parameters that the four share is taken out, and here that is all of it.' : '');
  }
}

customElements.define('dw-read-or-carry', ReadOrCarry);
customElements.define('dw-align', Align);
customElements.define('dw-squeeze', Squeeze);
