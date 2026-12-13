/**
 * Lesson 1, "What is a warp?": a map made by hand.
 *
 * Seven points of the axis, equally spaced, and where each one goes; in between, the map is a
 * straight piece. Both figures show the same map, and what the reader does in one is seen in
 * the other: <dw-warp-by-hand> moves the points along the axis, <dw-warp-as-curve> draws the
 * map as a curve.
 */
import { Figure, button, checkbox, clamp, controls, handle, legend, notes, set, shared, svg } from '../figure-kit.js';
import { MapPanel, SignalPanel } from '../panels.js';
import { linspace } from '../warp-core.js';

const N = 6; // pieces of the map
const GAP = 0.02; // the closest that two neighbours get while the order is kept
const START = [0, 0.11, 0.27, 0.56, 0.75, 0.88, 1];
const IDENTITY = Array.from({ length: N + 1 }, (_, k) => k / N);
const state = shared('lesson-1', { Y: START.slice(), fold: false });

/** Where the map with values Y at the seven points takes x. */
function place(x, Y) {
  const s = clamp(x, 0, 1) * N;
  const k = Math.min(N - 1, Math.floor(s));
  return Y[k] + (Y[k + 1] - Y[k]) * (s - k);
}

/** The pieces of the map that go backwards. */
const folds = (Y) => Y.slice(1).flatMap((y, k) => (y <= Y[k] ? [k] : []));

/** Moves point k to y: anywhere if points may overtake, between its neighbours if not. */
function moveKnot(figure, k, y) {
  const { Y, fold } = state.get();
  const next = Y.slice();
  next[k] = fold ? clamp(y, 0, 1) : clamp(y, Y[k - 1] + GAP, Y[k + 1] - GAP);
  state.set({ Y: next, fold }, figure);
  figure.render();
}

class WarpByHand extends Figure {
  setup() {
    legend(this, [
      ['dw-key-orig', 'signal before'],
      ['', 'signal after'],
    ]);
    const root = this.addStage('A signal, and the same signal after its points are moved along the axis');
    this.signal = new SignalPanel(root);
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = 'Drag the dots: each one moves a point of the signal';
    this.rails = [svg('line', { class: 'dw-rule' }, root), svg('line', { class: 'dw-rule' }, root)];
    this.lines = svg('path', { class: 'dw-comb' }, root);
    this.knotLines = svg('path', { class: 'dw-comb dw-comb-major' }, root);
    this.foldLines = svg('path', { class: 'dw-comb dw-comb-fold' }, root);
    this.pins = IDENTITY.map(() => svg('rect', { class: 'dw-pin', width: 6, height: 6, rx: 1 }, root));
    this.ticks = linspace(0, 1, 4 * N + 1);
    this.handles = [];
    for (let k = 1; k < N; k++) {
      this.handles.push(
        handle(this, root, {
          label: `Where point ${k} of the axis goes`,
          cursor: 'ew-resize',
          hint: k === 3,
          move: (x) => moveKnot(this, k, (x - this.px(0)) / (this.px(1) - this.px(0))),
          step: (dx, dy) => moveKnot(this, k, state.get().Y[k] + 0.01 * (dx + dy)),
        }),
      );
    }

    const row = controls(this);
    this.foldBox = checkbox(row, 'Let points overtake each other', false, (fold) => {
      // Back in order: the points keep their places, sorted, a little apart
      let Y = state.get().Y.slice();
      if (!fold) {
        Y = Y.slice().sort((a, b) => a - b);
        for (let k = 1; k < N; k++) Y[k] = clamp(Y[k], Y[k - 1] + GAP, 1 - (N - k) * GAP);
        [Y[0], Y[N]] = [0, 1];
      }
      state.set({ Y, fold }, this);
      this.touched();
      this.render();
    });
    button(row, 'Move nothing', () => this.moveTo(IDENTITY));
    button(row, 'Reset', () => this.moveTo(START));
    this.note = notes(this, 1);
    state.watch(this, () => this.render());
  }

  moveTo(Y) {
    state.set({ Y: Y.slice(), fold: state.get().fold }, this);
    this.touched();
    this.render();
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    this.px = (x) => pad + x * (W - 2 * pad);
    const sigH = small ? 112 : 150;
    this.signal.layout({ top: 8, height: sigH, px: this.px });
    this.top = 8 + sigH + 36;
    this.bottom = this.top + (small ? 44 : 52);
    set(this.label, { x: this.px(0), y: this.top - 12 });
    this.rails.forEach((rail, i) => set(rail, { x1: this.px(0), x2: this.px(1), y1: i ? this.bottom : this.top, y2: i ? this.bottom : this.top }));
    this.pins.forEach((pin, k) => set(pin, { x: this.px(k / N) - 3, y: this.top - 3 }));
    return this.bottom + 16;
  }

  render() {
    const { Y, fold } = state.get();
    const { px, top, bottom } = this;
    const folded = folds(Y);
    this.signal.render((x) => place(x, Y), { fill: folded.length === 0 });

    let [thin, thick, back] = ['', '', ''];
    this.ticks.forEach((x, i) => {
      const segment = `M${px(x).toFixed(1)} ${top}L${px(place(x, Y)).toFixed(1)} ${bottom}`;
      const piece = Math.min(N - 1, Math.floor(x * N));
      if (folded.includes(piece) || (i % 4 === 0 && folded.includes(piece - 1))) back += segment;
      else if (i % 4 === 0) thick += segment;
      else thin += segment;
    });
    set(this.lines, { d: thin });
    set(this.knotLines, { d: thick });
    set(this.foldLines, { d: back });
    this.handles.forEach((g, i) => {
      const k = i + 1;
      set(g, { transform: `translate(${px(Y[k]).toFixed(1)} ${bottom})`, 'aria-valuenow': Y[k].toFixed(2) });
      g.classList.toggle('dw-neg', folded.includes(k) || folded.includes(k - 1));
    });
    this.foldBox.checked = fold;
    if (folded.length) this.note(0, 'Folded: where the lines cross, the signal runs backwards and lands on top of itself. No map can undo that.', 'bad');
    else this.note(0, 'The dots are in the order they started in, so every point of the new signal comes from exactly one point of the old one.', 'good');
  }
}

class WarpAsCurve extends Figure {
  setup() {
    legend(this, [
      ['', 'the map'],
      ['dw-key-thin', 'the map that moves nothing'],
    ]);
    const root = this.addStage('The map drawn as a curve: where each point of the axis ends, against where it starts');
    this.map = new MapPanel(root);
    this.line = this.map.curve('dw-warped');
    this.back = this.map.curve('dw-fold');
    this.signal = new SignalPanel(root);
    this.handles = [];
    for (let k = 1; k < N; k++) {
      this.handles.push(
        handle(this, root, {
          label: `Where point ${k} of the axis goes`,
          hint: k === 3,
          move: (_, y) => moveKnot(this, k, (this.map.my(0) - y) / this.map.size),
          step: (dx, dy) => moveKnot(this, k, state.get().Y[k] + 0.01 * (dx + dy)),
        }),
      );
    }
    this.note = notes(this, 2);
    state.watch(this, () => this.render());
  }

  layout(W) {
    const small = W < 560;
    const pad = small ? 14 : 22;
    const { left, bottom, top } = MapPanel.margin;
    const size = small ? Math.min(W - 2 * pad - left, 300) : Math.min(280, W * 0.42);
    this.map.layout({ left: pad + left, top, size });
    if (small) {
      // The signal goes under the square
      const sigTop = top + size + bottom + 14;
      this.signal.layout({ top: sigTop, height: 104, px: (x) => pad + x * (W - 2 * pad) });
      return sigTop + 104 + 8;
    }
    const from = pad + left + size + 44;
    const sigH = 150;
    this.signal.layout({ top: top + (size - sigH) / 2, height: sigH, px: (x) => from + x * (W - pad - from) });
    return top + size + bottom + 4;
  }

  render() {
    const { Y } = state.get();
    const folded = folds(Y);
    this.map.draw(this.line, N + 1, (k) => [k / N, Y[k]]);
    set(this.back, { d: folded.map((k) => `M${this.map.mx(k / N)} ${this.map.my(Y[k])}L${this.map.mx((k + 1) / N)} ${this.map.my(Y[k + 1])}`).join('') });
    this.signal.render((x) => place(x, Y), { fill: folded.length === 0 });
    this.handles.forEach((g, i) => {
      const k = i + 1;
      set(g, { transform: `translate(${this.map.mx(k / N).toFixed(1)} ${this.map.my(Y[k]).toFixed(1)})`, 'aria-valuenow': Y[k].toFixed(2) });
      g.classList.toggle('dw-neg', folded.includes(k) || folded.includes(k - 1));
    });
    const slopes = Y.slice(1).map((y, k) => ((y - Y[k]) * N).toFixed(2).replace('-', '−'));
    this.note(0, `Slope of each piece: ${slopes.join('  ·  ')}`);
    if (folded.length) this.note(1, 'A piece goes down: the map turns back there, and two points of the axis end in the same place.', 'bad');
    else this.note(1, 'Above 1 the piece is steeper than the diagonal and stretches the signal; below 1 it squeezes it. The curve always goes up.', 'good');
  }
}

customElements.define('dw-warp-by-hand', WarpByHand);
customElements.define('dw-warp-as-curve', WarpAsCurve);
