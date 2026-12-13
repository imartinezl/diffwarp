/**
 * Lesson 3, "The closed form": how the flow is computed without taking steps.
 *
 * <dw-one-cell> has one cell, where the velocity is a straight line: the path of a point is an
 * exponential, next to the straight steps of Euler. <dw-cell-hops> follows a point from cell to
 * cell, with the moment of each crossing. <dw-closed-vs-steps> puts the map of the closed form
 * next to the one that fixed steps give.
 */
import { cpaFlowNumeric } from '../families.js';
import { FieldFigure } from '../field-panel.js';
import { choice, clamp, controls, handle, legend, notes, pathThrough, readout, set, slider, svg } from '../figure-kit.js';
import { MapPanel, StripPlot } from '../panels.js';
import { cpaFlow, legPosition, linspace } from '../warp-core.js';

const minus = (text) => text.replace(/-/g, '−');
const small = (v) => (v === 0 ? '0' : minus(v.toExponential(1)));

/** A dot on the upper rail of a diagram: where a point starts. `figure.x0` holds it. */
function startHandle(figure, root, low, high) {
  const move = (x) => {
    figure.x0 = clamp(x, low, high);
    figure.render();
  };
  return handle(figure, root, {
    label: 'Where the point starts',
    cursor: 'ew-resize',
    move: (x) => move((x - figure.px(0)) / (figure.px(1) - figure.px(0))),
    step: (dx, dy) => move(figure.x0 + 0.01 * (dx + dy)),
  });
}

// ---------------------------------------------------------------------------------------------

const CELL_TIME = 6; // long enough to see the path bend

class OneCell extends FieldFigure {
  setup() {
    legend(this, [
      ['', 'the path, from the formula'],
      ['dw-key-steps', 'straight steps'],
    ]);
    const root = this.addStage('The path of one point in a cell where the velocity is a straight line');
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = 'One point in one cell: time runs down';
    this.endText = svg('text', { class: 'dw-tick-label', 'text-anchor': 'end' }, root);
    this.endText.textContent = `t = ${CELL_TIME}`;
    this.rails = [svg('line', { class: 'dw-rule' }, root), svg('line', { class: 'dw-rule' }, root)];
    const id = `dw-clip-${Math.random().toString(36).slice(2)}`;
    this.clip = svg('rect', {}, svg('clipPath', { id }, root));
    const inside = svg('g', { 'clip-path': `url(#${id})` }, root);
    this.still = svg('line', { class: 'dw-zero' }, inside);
    this.exact = svg('path', { class: 'dw-warped' }, inside);
    this.stepped = svg('path', { class: 'dw-steps' }, inside);
    this.stepDots = svg('path', { class: 'dw-steps dw-step-dots' }, inside);
    this.x0 = 0.12;
    this.start = startHandle(this, root, 0.05, 0.95);
    this.useField(root, { store: 'lesson-3-cell', start: [0.25, -0.05], vMax: 0.25, freeEnds: true, hint: true, label: 'Velocity in the cell, a straight line: drag its two ends' });
    this.times = linspace(0, CELL_TIME, 61);
    this.nSteps = 4;
    const row = controls(this);
    slider(row, { name: 'straight steps', min: 1, max: 24, step: 1, value: this.nSteps, input: (n) => ((this.nSteps = n), this.touched(), this.render()) });
    this.count = readout(row);
    this.note = notes(this, 3);
  }

  layout(W) {
    const narrow = W < 480;
    const pad = narrow ? 14 : 22;
    this.px = (x) => pad + x * (W - 2 * pad);
    this.top = 30;
    this.height = narrow ? 160 : 200;
    set(this.label, { x: this.px(0), y: this.top - 12 });
    set(this.endText, { x: this.px(1), y: this.top + this.height + 14 });
    this.rails.forEach((rail, i) => set(rail, { x1: this.px(0), x2: this.px(1), y1: this.top + i * this.height, y2: this.top + i * this.height }));
    set(this.clip, { x: this.px(0) - 4, y: this.top - 8, width: this.px(1) - this.px(0) + 8, height: this.height + 16 });
    const fieldTop = this.top + this.height + 56;
    const fieldH = narrow ? 100 : 116;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px: this.px, small: narrow });
    return fieldTop + fieldH + 6;
  }

  render() {
    const { X, V, px, x0, nSteps } = this;
    const ty = (t) => this.top + (t / CELL_TIME) * this.height;
    const a = V[1] - V[0]; // the slope of the field: the cell is one unit wide
    const u = V[0] + a * x0;
    set(this.exact, { d: pathThrough(this.times.length, (j) => [px(cpaFlow(x0, X, V, this.times[j]).y), ty(this.times[j])]) });
    const places = Array.from({ length: nSteps + 1 }, (_, j) => (j ? cpaFlowNumeric(x0, X, V, (CELL_TIME * j) / nSteps, j, 'euler').y : x0));
    const at = (j) => [px(places[j]), ty((CELL_TIME * j) / nSteps)];
    set(this.stepped, { d: pathThrough(nSteps + 1, at) });
    set(this.stepDots, { d: places.map((_, j) => `M${at(j)[0].toFixed(1)} ${at(j)[1].toFixed(1)}h0`).join('') });
    const rest = a === 0 ? NaN : -V[0] / a; // where the field is zero
    this.still.style.display = rest > 0 && rest < 1 ? '' : 'none';
    set(this.still, { x1: px(rest || 0), x2: px(rest || 0), y1: this.top, y2: this.top + this.height });
    set(this.start, { transform: `translate(${px(x0).toFixed(1)} ${this.top})`, 'aria-valuenow': x0.toFixed(2) });
    this.fieldPanel.render(V);

    const end = cpaFlow(x0, X, V, CELL_TIME).y;
    const error = Math.abs(places[nSteps] - end);
    this.count.textContent = String(nSteps);
    this.note(0, minus(`The velocity changes by a = ${a.toFixed(2)} per unit of length. Where the point starts it is u = ${u.toFixed(3)}.`));
    const formula = a === 0 ? `${x0.toFixed(2)} + ${u.toFixed(3)} × t` : `${x0.toFixed(2)} + ${u.toFixed(3)} × (e^(${a.toFixed(2)} t) − 1) / ${a.toFixed(2)}`;
    this.note(1, minus(`The formula: after a time t the point is at ${formula}. At t = ${CELL_TIME}: ${end.toFixed(4)}.`), 'good');
    this.note(2, minus(`With ${nSteps} straight step${nSteps > 1 ? 's' : ''}: ${places[nSteps].toFixed(4)}, off by ${error.toFixed(4)}.`), error >= 0.0005 ? 'bad' : '');
  }
}

// ---------------------------------------------------------------------------------------------

const MAX_LEGS = 8;
const HOP_TIME = 3; // longer than the time of a warp, so that the point crosses several cells

class CellHops extends FieldFigure {
  setup() {
    const root = this.addStage('The trip of one point from cell to cell');
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = 'The trip of one point: time runs down. Drag the dot at the top';
    this.endText = svg('text', { class: 'dw-tick-label', 'text-anchor': 'end' }, root);
    this.endText.textContent = `t = ${HOP_TIME}`;
    this.bands = [0, 1, 2, 3].map(() => svg('rect', { class: 'dw-band' }, root));
    this.rails = [svg('line', { class: 'dw-rule' }, root), svg('line', { class: 'dw-rule' }, root)];
    this.path = svg('path', { class: 'dw-warped' }, root);
    this.marks = Array.from({ length: MAX_LEGS }, () => svg('circle', { class: 'dw-mark', r: 4.5 }, root));
    this.texts = Array.from({ length: MAX_LEGS }, () => svg('text', { class: 'dw-tick-label' }, root));
    this.end = svg('circle', { class: 'dw-particle', r: 6 }, root);
    this.x0 = 0.04;
    this.start = startHandle(this, root, 0.01, 0.99);
    this.useField(root, { store: 'lesson-3-hops', start: [0, 0.2, 0.28, 0.3, 0.22, 0.12, 0.04, -0.06, 0] });
    this.fieldButtons(controls(this), 0.28);
    this.note = notes(this, 2);
  }

  layout(W) {
    const narrow = W < 480;
    const pad = narrow ? 14 : 22;
    this.px = (x) => pad + x * (W - 2 * pad);
    this.top = 30;
    this.height = narrow ? 170 : 210;
    set(this.label, { x: this.px(0), y: this.top - 12 });
    set(this.endText, { x: this.px(1), y: this.top + this.height + 14 });
    this.rails.forEach((rail, i) => set(rail, { x1: this.px(0), x2: this.px(1), y1: this.top + i * this.height, y2: this.top + i * this.height }));
    this.bands.forEach((band, i) => set(band, { x: this.px((2 * i + 1) / 8), y: this.top, width: this.px(1 / 8) - this.px(0), height: this.height }));
    const fieldTop = this.top + this.height + 56;
    const fieldH = narrow ? 108 : 128;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px: this.px, small: narrow });
    return fieldTop + fieldH + 6;
  }

  render() {
    const { X, V, px, x0 } = this;
    const ty = (t) => this.top + (t / HOP_TIME) * this.height;
    const legs = [];
    const { y } = cpaFlow(x0, X, V, HOP_TIME, legs);
    let d = '';
    legs.forEach((leg, i) => {
      const n = Math.max(2, Math.ceil((60 * (leg.t1 - leg.t0)) / HOP_TIME));
      d += pathThrough(n + 1, (j) => {
        const s = ((leg.t1 - leg.t0) * j) / n;
        return [px(legPosition(leg, s)), ty(leg.t0 + s)];
      }).replace('M', i ? 'L' : 'M');
    });
    set(this.path, { d });
    const crossings = legs.slice(0, -1);
    this.marks.forEach((mark, i) => {
      const leg = crossings[i];
      mark.style.display = this.texts[i].style.display = leg ? '' : 'none';
      if (!leg) return;
      const right = leg.x1 < 0.8;
      set(mark, { cx: px(leg.x1).toFixed(1), cy: ty(leg.t1).toFixed(1) });
      set(this.texts[i], { x: px(leg.x1) + (right ? 9 : -9), y: ty(leg.t1) + 4, 'text-anchor': right ? 'start' : 'end' });
      this.texts[i].textContent = `t = ${leg.t1.toFixed(2)}`;
    });
    set(this.end, { cx: px(y).toFixed(1), cy: ty(HOP_TIME) });
    set(this.start, { transform: `translate(${px(x0).toFixed(1)} ${this.top})`, 'aria-valuenow': x0.toFixed(2) });
    this.fieldPanel.render(V);

    const parts = legs.map((leg) => `cell ${leg.cell + 1} for ${(leg.t1 - leg.t0).toFixed(2)}`);
    this.note(0, `${legs.length} leg${legs.length > 1 ? 's' : ''}: ${parts.join(', then ')}. The point ends at ${y.toFixed(4)}.`);
    this.note(1, legs.length > 1 ? 'Each leg is one formula, and the moment of each crossing is another. No steps are taken.' : 'The point never leaves its cell: one formula gives the whole trip.', 'good');
  }
}

// ---------------------------------------------------------------------------------------------

class ClosedVsSteps extends FieldFigure {
  setup() {
    legend(this, [
      ['', 'closed form'],
      ['dw-key-steps', 'fixed steps'],
    ]);
    const root = this.addStage('The map of the closed form next to the map that fixed steps give');
    this.map = new MapPanel(root);
    this.exact = this.map.curve('dw-warped');
    this.stepped = this.map.curve('dw-steps');
    this.strip = new StripPlot(root, { label: 'Fixed steps less closed form' });
    this.error = this.strip.curve('dw-steps');
    this.xs = linspace(0, 1, 301);
    this.useField(root, { store: 'lesson-3-steps', start: [0, 0.26, 0.3, 0.1, -0.28, -0.3, -0.05, 0.2, 0] });
    this.method = 'euler';
    this.nSteps = 2;
    const row = controls(this);
    choice(row, 'method', [['euler', 'Euler'], ['rk4', 'Runge-Kutta 4']], this.method, (value) => ((this.method = value), this.touched(), this.render())); // prettier-ignore
    slider(row, { name: 'steps', min: 1, max: 50, step: 1, value: this.nSteps, wide: false, input: (n) => ((this.nSteps = n), this.touched(), this.render()) });
    this.count = readout(row);
    this.fieldButtons(row, 0.28);
    this.note = notes(this, 3);
  }

  layout(W) {
    const narrow = W < 560;
    const pad = narrow ? 14 : 22;
    const { left, bottom, top } = MapPanel.margin;
    const size = narrow ? Math.min(W - 2 * pad - left, 300) : Math.min(280, W * 0.42);
    this.map.layout({ left: pad + left, top, size });
    const from = narrow ? pad : pad + left + size + 44;
    const px = (x) => from + x * (W - pad - from);
    const stripTop = narrow ? top + size + bottom + 28 : top + 18;
    const stripH = 72;
    this.strip.layout({ top: stripTop, height: stripH, px });
    const fieldTop = stripTop + stripH + 54;
    const fieldH = narrow ? 108 : top + size - fieldTop;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px, small: true });
    return narrow ? fieldTop + fieldH + 6 : top + size + bottom + 4;
  }

  render() {
    const { X, V, xs, method, nSteps } = this;
    const exact = Float64Array.from(xs, (x) => cpaFlow(x, X, V, 1).y);
    const stepped = Float64Array.from(xs, (x) => cpaFlowNumeric(x, X, V, 1, nSteps, method).y);
    const error = stepped.map((y, i) => y - exact[i]);
    const worst = Math.max(...error.map(Math.abs));
    this.map.draw(this.exact, xs.length, (i) => [xs[i], exact[i]]);
    this.map.draw(this.stepped, xs.length, (i) => [xs[i], stepped[i]]);
    const span = Math.max(worst, 1e-16);
    this.strip.scale(-span, span, 0, (v) => (v > 0 ? '+' : '') + small(v));
    this.strip.draw(this.error, xs, error);
    this.fieldPanel.render(V);
    this.count.textContent = String(nSteps);

    this.note(0, `The two maps are at most ${small(worst)} apart.`, worst > 1e-3 ? 'bad' : '');
    const down = [];
    for (let i = 1; i < xs.length; i++) if (stepped[i] <= stepped[i - 1]) down.push(xs[i]);
    if (down.length) this.note(1, `With these steps the map goes down in places between x = ${(down[0] - xs[1]).toFixed(2)} and x = ${down.at(-1).toFixed(2)}: it folds, and is not a warp.`, 'bad');
    else this.note(1, 'With these steps the map goes up everywhere. The closed form does for any field.', 'good');
    let [backExact, backStepped] = [0, 0];
    xs.forEach((x, i) => {
      backExact = Math.max(backExact, Math.abs(cpaFlow(exact[i], X, V, -1).y - x));
      backStepped = Math.max(backStepped, Math.abs(cpaFlowNumeric(stepped[i], X, V, -1, nSteps, method).y - x));
    });
    this.note(2, `There and back again: the closed form returns to within ${small(backExact)} of the start, the steps to within ${small(backStepped)}.`);
  }
}

customElements.define('dw-one-cell', OneCell);
customElements.define('dw-cell-hops', CellHops);
customElements.define('dw-closed-vs-steps', ClosedVsSteps);
