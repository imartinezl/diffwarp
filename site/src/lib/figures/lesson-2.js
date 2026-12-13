/**
 * Lesson 2, "Velocity fields and flows": one field, shaped by the reader, seen three ways.
 *
 * <dw-field-particles> carries a row of points with it, <dw-space-time> draws the path of each
 * point with time running down, and <dw-field-to-map> draws the map that the field makes in a
 * time of 1. The three share the field.
 */
import { FieldFigure } from '../field-panel.js';
import { clock, controls, legend, notes, pathThrough, set, svg } from '../figure-kit.js';
import { MapPanel, SignalPanel } from '../panels.js';
import { cpaFlow, cpaVelocity, linspace } from '../warp-core.js';

const STORE = 'lesson-2';
const START = [0, 0.09, 0.14, 0.06, -0.05, -0.12, -0.06, 0.07, 0];

class FieldParticles extends FieldFigure {
  setup() {
    const root = this.addStage('Points of the axis carried by a velocity field');
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = 'Thirteen points, and the velocity of each one now';
    this.track = svg('line', { class: 'dw-rule' }, root);
    this.starts = Array.from({ length: 13 }, (_, i) => (i + 1) / 14);
    this.ghosts = this.starts.map(() => svg('circle', { class: 'dw-ghost', r: 3.5 }, root));
    this.arrows = this.starts.map(() => svg('path', { class: 'dw-arrow' }, root));
    this.dots = this.starts.map(() => svg('circle', { class: 'dw-particle', r: 6 }, root));
    this.useField(root, { store: STORE, start: START, hint: true });
    const row = controls(this);
    this.clock = clock(this, row, { autoplay: true });
    this.fieldButtons(row);
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    this.px = (x) => pad + x * (W - 2 * pad);
    this.trackY = 62;
    this.reach = Math.min(34, ((W - 2 * pad) / 14) * 0.85); // the longest arrow, in pixels
    set(this.label, { x: this.px(0), y: 16 });
    set(this.track, { x1: this.px(0), x2: this.px(1), y1: this.trackY, y2: this.trackY });
    this.ghosts.forEach((ghost, i) => set(ghost, { cx: this.px(this.starts[i]), cy: this.trackY }));
    const fieldTop = this.trackY + 58;
    const fieldH = small ? 108 : 128;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px: this.px, small });
    return fieldTop + fieldH + 6;
  }

  tick(dt) {
    this.clock.tick(dt);
  }

  render() {
    const { X, V, px, trackY } = this;
    const y = trackY - 17;
    this.starts.forEach((start, i) => {
      const place = cpaFlow(start, X, V, this.clock.t).y;
      const length = (cpaVelocity(place, X, V) / this.fieldPanel.vMax) * this.reach;
      const [from, to, head] = [px(place), px(place) + length, Math.sign(length) * 4.5];
      set(this.dots[i], { cx: from.toFixed(1), cy: trackY });
      set(this.arrows[i], {
        d: Math.abs(length) < 2.5 ? '' : `M${from.toFixed(1)} ${y}H${to.toFixed(1)}M${(to - head).toFixed(1)} ${y - 3.5}L${to.toFixed(1)} ${y}L${(to - head).toFixed(1)} ${y + 3.5}`,
        class: `dw-arrow ${length > 0 ? 'dw-arrow-pos' : 'dw-arrow-neg'}`,
      });
    });
    this.fieldPanel.render(V);
    this.clock.show();
  }
}

class SpaceTime extends FieldFigure {
  setup() {
    const root = this.addStage('The path of each point of the axis as time goes by');
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = 'The path of each point: time runs down';
    this.topText = svg('text', { class: 'dw-tick-label', 'text-anchor': 'end' }, root);
    this.topText.textContent = 't = 0';
    this.bottomText = svg('text', { class: 'dw-tick-label', 'text-anchor': 'end' }, root);
    this.bottomText.textContent = 't = 1';
    this.rails = [svg('line', { class: 'dw-rule' }, root), svg('line', { class: 'dw-rule' }, root)];
    this.thin = svg('path', { class: 'dw-path' }, root);
    this.thick = svg('path', { class: 'dw-path dw-path-major' }, root);
    this.now = svg('line', { class: 'dw-now' }, root);
    this.starts = linspace(0, 1, 25);
    this.times = linspace(0, 1, 41);
    this.dots = Array.from({ length: 7 }, () => svg('circle', { class: 'dw-particle', r: 5 }, root)); // one for each thick path
    this.useField(root, { store: STORE, start: START });
    const row = controls(this);
    this.clock = clock(this, row, { start: 1 });
    this.fieldButtons(row);
    this.note = notes(this, 1);
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    this.px = (x) => pad + x * (W - 2 * pad);
    this.top = 30;
    this.height = small ? 150 : 190;
    set(this.label, { x: this.px(0), y: this.top - 12 });
    set(this.topText, { x: this.px(1), y: this.top - 7 });
    set(this.bottomText, { x: this.px(1), y: this.top + this.height + 14 });
    this.rails.forEach((rail, i) => set(rail, { x1: this.px(0), x2: this.px(1), y1: this.top + i * this.height, y2: this.top + i * this.height }));
    const fieldTop = this.top + this.height + 56;
    const fieldH = small ? 108 : 128;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px: this.px, small });
    return fieldTop + fieldH + 6;
  }

  tick(dt) {
    this.clock.tick(dt);
  }

  render() {
    const { X, V, px, times } = this;
    const ty = (t) => this.top + t * this.height;
    let [thin, thick] = ['', ''];
    let closest = Infinity; // the smallest gap between two neighbours, over the gap they start with
    let before = null;
    this.starts.forEach((start, i) => {
      const path = Float64Array.from(times, (t) => cpaFlow(start, X, V, t).y);
      const d = pathThrough(times.length, (j) => [px(path[j]), ty(times[j])]);
      if (i % 4 === 0) thick += d;
      else thin += d;
      if (before) path.forEach((place, j) => (closest = Math.min(closest, (place - before[j]) * (this.starts.length - 1))));
      before = path;
    });
    set(this.thin, { d: thin });
    set(this.thick, { d: thick });
    const t = this.clock.t;
    set(this.now, { x1: px(0), x2: px(1), y1: ty(t), y2: ty(t) });
    this.dots.forEach((dot, i) => set(dot, { cx: px(cpaFlow(this.starts[4 * i], X, V, t).y).toFixed(1), cy: ty(t).toFixed(1) }));
    this.fieldPanel.render(V);
    this.clock.show();
    this.note(0, `Two neighbours get as close as ${(100 * closest).toFixed(0)}% of the gap they started with. Close, but the paths never touch.`, 'good');
  }
}

class FieldToMap extends FieldFigure {
  setup() {
    legend(this, [
      ['', 'the map that the field makes in a time of 1'],
      ['dw-key-thin', 'the map that moves nothing'],
    ]);
    const root = this.addStage('A velocity field and the map that it makes');
    this.map = new MapPanel(root);
    this.line = this.map.curve('dw-warped');
    this.signal = new SignalPanel(root);
    this.xs = linspace(0, 1, 201);
    this.useField(root, { store: STORE, start: START });
    this.fieldButtons(controls(this));
    this.note = notes(this, 1);
  }

  layout(W) {
    const small = W < 560;
    const pad = small ? 14 : 22;
    const { left, bottom, top } = MapPanel.margin;
    const size = small ? Math.min(W - 2 * pad - left, 300) : Math.min(280, W * 0.42);
    this.map.layout({ left: pad + left, top, size });
    const from = small ? pad : pad + left + size + 44;
    const px = (x) => from + x * (W - pad - from);
    const sigTop = small ? top + size + bottom + 14 : top;
    const sigH = small ? 100 : 104;
    this.signal.layout({ top: sigTop, height: sigH, px });
    const fieldTop = sigTop + sigH + 44;
    const fieldH = small ? 108 : size - sigH - 44;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px, small: true });
    return small ? fieldTop + fieldH + 6 : top + size + bottom + 4;
  }

  render() {
    const { X, V, xs } = this;
    const flows = Array.from(xs, (x) => cpaFlow(x, X, V, 1));
    this.map.draw(this.line, xs.length, (i) => [xs[i], flows[i].y]);
    this.signal.render((x) => cpaFlow(x, X, V, 1).y);
    this.fieldPanel.render(V);
    const slopes = flows.map((flow) => Math.exp(flow.logDerivative));
    this.note(0, `Slope of the map: from ${Math.min(...slopes).toFixed(2)} to ${Math.max(...slopes).toFixed(2)}. It is never zero or less, whatever the field.`, 'good');
  }
}

customElements.define('dw-field-particles', FieldParticles);
customElements.define('dw-space-time', SpaceTime);
customElements.define('dw-field-to-map', FieldToMap);
