/**
 * The unit square in a drawing, for the figures of maps of the plane: the first coordinate runs
 * to the right and the second one up. It is built once, placed by `layout` and drawn on with
 * the paths that `path` makes.
 */
import { set, svg } from './figure-kit.js';
import { linspace } from './warp-core.js';

export class SquarePanel {
  constructor(root, { label = '' } = {}) {
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = label;
    this.frame = svg('rect', { class: 'dw-frame' }, root);
    this.layer = svg('g', {}, root);
  }

  layout({ left, top, size }) {
    Object.assign(this, { left, top, size });
    set(this.label, { x: left, y: top - 10 });
    set(this.frame, { x: left, y: top, width: size, height: size });
  }

  /** The pixel of a point of the square. */
  at([x, y]) {
    return [this.left + x * this.size, this.top + this.size - y * this.size];
  }

  /** The point of the square under a pixel of the drawing. */
  point(px, py) {
    return [(px - this.left) / this.size, (this.top + this.size - py) / this.size];
  }

  /** A new line of the drawing, over the ones made before. */
  path(className) {
    return svg('path', { class: className }, this.layer);
  }

  /** The `d` of a line through points of the square. */
  through(points) {
    let d = '';
    points.forEach((p, i) => {
      const [x, y] = this.at(p);
      d += `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`;
    });
    return d;
  }

  /** The `d` of an arrow from one point of the square to another. */
  arrow(from, to) {
    const [x0, y0] = this.at(from);
    const [x1, y1] = this.at(to);
    const length = Math.hypot(x1 - x0, y1 - y0);
    if (length < 1.5) return '';
    const head = Math.min(6, length / 2);
    const [ux, uy] = [(x1 - x0) / length, (y1 - y0) / length];
    const side = (sign) => `L${(x1 - head * (ux + sign * 0.6 * uy)).toFixed(1)} ${(y1 - head * (uy - sign * 0.6 * ux)).toFixed(1)}`;
    return `M${x0.toFixed(1)} ${y0.toFixed(1)}L${x1.toFixed(1)} ${y1.toFixed(1)}${side(1)}M${x1.toFixed(1)} ${y1.toFixed(1)}${side(-1)}`;
  }
}

/** The lines of a regular grid of the square, `lines` each way, as lists of points along them. */
export function gridLines(lines, samples) {
  const along = Array.from(linspace(0, 1, samples));
  const out = [];
  for (const c of linspace(0, 1, lines)) {
    out.push(along.map((s) => [s, c]));
    out.push(along.map((s) => [c, s]));
  }
  return out;
}
