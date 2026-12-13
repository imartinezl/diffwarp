/**
 * A velocity field that the reader shapes: its values at the vertices of the cells, joined by
 * straight pieces, with a dot to drag at every interior vertex. The two ends are pinned at zero.
 * Several figures use it under their own drawing.
 */
import { Figure, button, clamp, handle, set, shared, svg } from './figure-kit.js';
import { uniformVertices } from './warp-core.js';

export class FieldPanel {
  /**
   * @param figure the figure that owns the panel
   * @param root the <svg> to draw in
   * @param options `change(k, v)` is called when the reader moves the velocity of vertex k.
   *   With `freeEnds` the two ends have a dot too; without `change` the field is only shown.
   */
  constructor(figure, root, { nCells = 8, vMax = 0.3, label = 'Velocity field: drag the dots', hint = false, freeEnds = false, change = null }) {
    this.n = nCells;
    this.vMax = vMax;
    this.X = uniformVertices(nCells);
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = label;
    this.right = svg('text', { class: 'dw-label dw-label-pos', 'text-anchor': 'end' }, root);
    this.right.textContent = 'pushes right →';
    this.left = svg('text', { class: 'dw-label dw-label-neg', 'text-anchor': 'end' }, root);
    this.left.textContent = '← pushes left';
    this.cells = svg('path', { class: 'dw-cell' }, root);
    this.zero = svg('line', { class: 'dw-zero' }, root);
    this.areaPos = svg('path', { class: 'dw-area-pos' }, root);
    this.areaNeg = svg('path', { class: 'dw-area-neg' }, root);
    this.line = svg('path', { class: 'dw-field' }, root);
    this.pins = freeEnds ? [] : [0, 1].map(() => svg('rect', { class: 'dw-pin', width: 8, height: 8, rx: 1.5 }, root));
    this.V = null;
    this.handles = [];
    if (!change) return;
    for (let k = freeEnds ? 0 : 1; k <= (freeEnds ? nCells : nCells - 1); k++) {
      const g = handle(figure, root, {
        label: `Velocity at x = ${this.X[k].toFixed(3)}`,
        hint: hint && k === (freeEnds ? 0 : 2),
        move: (_, y) => change(k, clamp((this.zeroY - y) / this.scale, -vMax, vMax)),
        step: (dx, dy) => change(k, clamp(this.V[k] + 0.02 * (dx + dy), -vMax, vMax)),
      });
      this.handles.push({ g, k });
    }
  }

  /** Places the panel: `px` maps [0, 1] to pixels, and the panel takes `height` pixels from `top`. */
  layout({ top, height, px, small }) {
    this.px = px;
    this.zeroY = top + height / 2;
    this.scale = (height / 2 - 10) / this.vMax;
    set(this.label, { x: px(0), y: top - 12 });
    set(this.right, { x: px(1), y: top + 4 });
    set(this.left, { x: px(1), y: top + height - 2 });
    this.right.style.display = this.left.style.display = small ? 'none' : '';
    set(this.zero, { x1: px(0), x2: px(1), y1: this.zeroY, y2: this.zeroY });
    let cells = '';
    for (let k = 0; k <= this.n; k++) cells += `M${px(this.X[k]).toFixed(1)} ${top + 10}V${top + height - 10}`;
    set(this.cells, { d: cells });
    this.pins.forEach((pin, i) => set(pin, { x: px(i) - 4, y: this.zeroY - 4 }));
  }

  render(V) {
    this.V = V;
    const { px, X, zeroY } = this;
    const vy = (v) => zeroY - v * this.scale;
    let line = '';
    let pos = '';
    let neg = '';
    for (let k = 0; k <= this.n; k++) line += `${k ? 'L' : 'M'}${px(X[k]).toFixed(1)} ${vy(V[k]).toFixed(1)}`;
    for (let k = 0; k < this.n; k++) {
      const [x0, x1, v0, v1] = [px(X[k]), px(X[k + 1]), V[k], V[k + 1]];
      if (v0 * v1 >= 0) {
        const piece = `M${x0} ${zeroY}L${x0} ${vy(v0)}L${x1} ${vy(v1)}L${x1} ${zeroY}Z`;
        if (v0 + v1 > 0) pos += piece;
        else if (v0 + v1 < 0) neg += piece;
      } else {
        const cross = x0 + ((x1 - x0) * v0) / (v0 - v1); // where the field changes sign
        const first = `M${x0} ${zeroY}L${x0} ${vy(v0)}L${cross} ${zeroY}Z`;
        const second = `M${cross} ${zeroY}L${x1} ${vy(v1)}L${x1} ${zeroY}Z`;
        if (v0 > 0) [pos, neg] = [pos + first, neg + second];
        else [neg, pos] = [neg + first, pos + second];
      }
    }
    set(this.line, { d: line });
    set(this.areaPos, { d: pos });
    set(this.areaNeg, { d: neg });
    this.handles.forEach(({ g, k }) => {
      const v = V[k];
      set(g, { transform: `translate(${px(X[k]).toFixed(1)} ${vy(v).toFixed(1)})`, 'aria-valuenow': v.toFixed(2) });
      g.classList.toggle('dw-pos', v > 0.005);
      g.classList.toggle('dw-neg', v < -0.005);
    });
  }
}

/** A smooth field drawn at random: a few sines, zero at both ends, with a given largest speed. */
export function randomField(X, largest) {
  const n = X.length - 1;
  const waves = [1, 2, 3].map((j) => ({ j, size: (Math.random() * 2 - 1) / j ** 0.5, phase: Math.random() * 2 * Math.PI }));
  const V = Array.from(X, (x) => waves.reduce((sum, w) => sum + w.size * Math.sin(w.j * Math.PI * x + w.phase), 0));
  V[0] = V[n] = 0;
  const top = Math.max(...V.map(Math.abs)) || 1;
  return V.map((v) => (v * largest) / top);
}

/**
 * A figure with a field that the reader shapes. The figures of a page that name the same
 * `store` have one field between them: what is done in one is seen in the others.
 */
export class FieldFigure extends Figure {
  /** Call it from setup(): `start` are the velocities at the vertices that the field starts with. */
  useField(root, { store, start, ...options }) {
    this.X = uniformVertices(start.length - 1);
    this.startField = Float64Array.from(start);
    this.fieldStore = shared(store, this.startField);
    this.fieldPanel = new FieldPanel(this, root, { nCells: start.length - 1, ...options, change: (k, v) => this.setVelocity(k, v) });
    this.fieldStore.watch(this, () => this.render());
  }

  get V() {
    return this.fieldStore.get();
  }

  setVelocity(k, v) {
    const V = Float64Array.from(this.V);
    V[k] = v;
    this.setField(V);
  }

  setField(V) {
    this.fieldStore.set(Float64Array.from(V), this);
    this.touched();
    this.render();
  }

  /** The buttons that change the whole field. */
  fieldButtons(parent, largest = 0.16) {
    button(parent, 'New field', () => this.setField(randomField(this.X, largest)));
    button(parent, 'Reset', () => this.setField(this.startField));
  }
}
