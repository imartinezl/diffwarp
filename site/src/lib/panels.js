/**
 * The parts that the figures are made of, besides the velocity field (`field-panel.js`):
 * a signal carried by a map, the strip that shows where each point goes, the graph of a map
 * in a square and a plot of a quantity along the interval.
 *
 * Each one is built once, placed by `layout` and drawn by `render`.
 */
import { pathThrough, set, signal, svg } from './figure-kit.js';
import { linspace } from './warp-core.js';

/** A signal before a map (dashed) and carried by it (solid): each of its points in a new place. */
export class SignalPanel {
  constructor(root, { samples = 220 } = {}) {
    this.xs = linspace(0, 1, samples);
    this.heights = Float64Array.from(this.xs, signal);
    this.baseline = svg('line', { class: 'dw-rule' }, root);
    this.area = svg('path', { class: 'dw-warped-area' }, root);
    this.orig = svg('path', { class: 'dw-orig' }, root);
    this.warped = svg('path', { class: 'dw-warped' }, root);
  }

  layout({ top, height, px }) {
    this.px = px;
    this.sy = (h) => top + height - 4 - h * (height - 14);
    set(this.baseline, { x1: px(0), x2: px(1), y1: this.sy(0), y2: this.sy(0) });
    set(this.orig, { d: pathThrough(this.xs.length, (i) => [px(this.xs[i]), this.sy(this.heights[i])]) });
  }

  /** `place(x)` is where the map takes x. Without `fill`, only the line is drawn. */
  render(place, { fill = true } = {}) {
    const d = pathThrough(this.xs.length, (i) => [this.px(place(this.xs[i])), this.sy(this.heights[i])]);
    set(this.warped, { d });
    set(this.area, { d: fill ? `${d}L${this.px(1)} ${this.sy(0)}L${this.px(0)} ${this.sy(0)}Z` : '' });
  }
}

/** Two rails and a line for each of a few points, from where it is on the first to the second. */
export class CombPanel {
  constructor(root, { label = '', ticks = 33, majorEvery = 4 } = {}) {
    this.ticks = linspace(0, 1, ticks);
    this.majorEvery = majorEvery;
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = label;
    this.minor = svg('path', { class: 'dw-comb' }, root);
    this.major = svg('path', { class: 'dw-comb dw-comb-major' }, root);
    this.rails = [svg('line', { class: 'dw-rule' }, root), svg('line', { class: 'dw-rule' }, root)];
  }

  layout({ top, height, px }) {
    Object.assign(this, { top, bottom: top + height, px });
    set(this.label, { x: px(0), y: top - 10 });
    this.rails.forEach((rail, i) => set(rail, { x1: px(0), x2: px(1), y1: top + i * height, y2: top + i * height }));
  }

  /** Point x goes from `from(x)` on the top rail to `to(x)` on the bottom one. */
  render(to, from = (x) => x) {
    let minor = '';
    let major = '';
    this.ticks.forEach((x, i) => {
      const segment = `M${this.px(from(x)).toFixed(1)} ${this.top}L${this.px(to(x)).toFixed(1)} ${this.bottom}`;
      if (i % this.majorEvery === 0) major += segment;
      else minor += segment;
    });
    set(this.minor, { d: minor });
    set(this.major, { d: major });
  }
}

/** The graph of a map of [0, 1] in a square, with the diagonal (the map that moves nothing). */
export class MapPanel {
  /** Room that the labels need around the square. */
  static margin = { left: 30, bottom: 32, top: 6 };

  constructor(root, { xLabel = 'where a point starts', yLabel = 'where it ends' } = {}) {
    this.frame = svg('rect', { class: 'dw-frame' }, root);
    this.diagonal = svg('line', { class: 'dw-zero' }, root);
    this.xLabel = svg('text', { class: 'dw-label', 'text-anchor': 'middle' }, root);
    this.xLabel.textContent = xLabel;
    this.yLabel = svg('text', { class: 'dw-label', 'text-anchor': 'middle' }, root);
    this.yLabel.textContent = yLabel;
    this.corners = ['0', '1', '0', '1'].map((text) => {
      const node = svg('text', { class: 'dw-tick-label' }, root);
      node.textContent = text;
      return node;
    });
    this.layer = svg('g', {}, root);
  }

  layout({ left, top, size }) {
    Object.assign(this, { left, top, size });
    this.mx = (x) => left + x * size;
    this.my = (y) => top + size - y * size;
    set(this.frame, { x: left, y: top, width: size, height: size });
    set(this.diagonal, { x1: left, y1: top + size, x2: left + size, y2: top });
    set(this.xLabel, { x: left + size / 2, y: top + size + 24 });
    set(this.yLabel, { x: left - 14, y: top + size / 2, transform: `rotate(-90 ${left - 14} ${top + size / 2})` });
    const [x0, x1, y0, y1] = this.corners;
    set(x0, { x: left, y: top + size + 14, 'text-anchor': 'middle' });
    set(x1, { x: left + size, y: top + size + 14, 'text-anchor': 'middle' });
    set(y0, { x: left - 7, y: top + size + 4, 'text-anchor': 'end' });
    set(y1, { x: left - 7, y: top + 4, 'text-anchor': 'end' });
  }

  /** A new line of the graph, drawn over the ones made before. */
  curve(className) {
    return svg('path', { class: className }, this.layer);
  }

  /** Draws `path` through n points, `at(i)` giving the pair (x, y) of each in [0, 1]. */
  draw(path, n, at) {
    set(path, {
      d: pathThrough(n, (i) => {
        const [x, y] = at(i);
        return [this.mx(x), this.my(y)];
      }),
    });
  }
}

/** A quantity along the interval: a band with a label, a scale and a reference line. */
export class StripPlot {
  constructor(root, { label = '' } = {}) {
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = label;
    this.rails = [svg('line', { class: 'dw-rule' }, root), svg('line', { class: 'dw-rule' }, root)];
    this.reference = svg('line', { class: 'dw-zero' }, root);
    this.high = svg('text', { class: 'dw-tick-label', 'text-anchor': 'end' }, root);
    this.low = svg('text', { class: 'dw-tick-label', 'text-anchor': 'end' }, root);
    this.middle = svg('text', { class: 'dw-tick-label', 'text-anchor': 'end' }, root);
    this.layer = svg('g', {}, root);
  }

  layout({ top, height, px }) {
    Object.assign(this, { top, height, px });
    set(this.label, { x: px(0), y: top - 10 });
    this.rails.forEach((rail, i) => set(rail, { x1: px(0), x2: px(1), y1: top + i * height, y2: top + i * height }));
    set(this.high, { x: px(1), y: top - 6 });
    set(this.low, { x: px(1), y: top + height + 14 });
  }

  curve(className) {
    return svg('path', { class: className }, this.layer);
  }

  /** The values from `low` to `high` take the height of the band; a dashed line marks `reference`. */
  scale(low, high, reference = null, format = (v) => String(v)) {
    const { top, height, px } = this;
    this.vy = (v) => top + height - ((v - low) / (high - low)) * height;
    this.high.textContent = format(high);
    this.low.textContent = format(low);
    const shown = reference !== null && reference > low && reference < high;
    this.reference.style.display = this.middle.style.display = shown ? '' : 'none';
    if (shown) {
      set(this.reference, { x1: px(0), x2: px(1), y1: this.vy(reference), y2: this.vy(reference) });
      set(this.middle, { x: px(0) - 5, y: this.vy(reference) + 4 });
      this.middle.textContent = format(reference);
    }
  }

  /** Draws `path` through the values at the positions xs; values that are not numbers break it. */
  draw(path, xs, values) {
    let d = '';
    let pen = false;
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(values[i])) {
        pen = false;
        continue;
      }
      const y = Math.min(this.top + this.height + 40, Math.max(this.top - 40, this.vy(values[i])));
      d += `${pen ? 'L' : 'M'}${this.px(xs[i]).toFixed(1)} ${y.toFixed(1)}`;
      pen = true;
    }
    set(path, { d });
  }
}
