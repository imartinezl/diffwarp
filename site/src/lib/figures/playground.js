/**
 * <dw-playground>: the families of warps of the library, side by side.
 *
 * The reader chooses a family and drags its parameters; the figure draws the map, the signal
 * that it carries and how much it stretches, and writes the Python that makes the same map
 * with the library. What it computes and the code are in `playground-model.js`.
 */
import { FieldPanel, randomField } from '../field-panel.js';
import { Figure, button, checkbox, choice, clamp, controls, handle, html, legend, notes, readout, set, slider, svg } from '../figure-kit.js';
import { MapPanel, SignalPanel, StripPlot } from '../panels.js';
import { FAMILIES, makeWarp, parameterCount, parameterGroups, parametersOfField, pythonCode, startParameters, vertexVelocities } from '../playground-model.js';
import { linspace, uniformVertices } from '../warp-core.js';

const round = (v) => Math.round(v * 1000) / 1000;
const minus = (text) => text.replace(/-/g, '−');
const small = (v) => (v === 0 ? '0' : minus(v.toExponential(1)));

/** One group of parameters: a bar for each, with a dot to drag it up and down. */
class ParamsBand {
  constructor(figure, root, { name, count, range }, offset, change) {
    Object.assign(this, { count, range, offset });
    this.label = svg('text', { class: 'dw-label' }, root);
    this.label.textContent = name;
    this.rails = [svg('line', { class: 'dw-rule' }, root), svg('line', { class: 'dw-rule' }, root)];
    this.zero = svg('line', { class: 'dw-zero' }, root);
    this.bars = svg('path', { class: 'dw-bar' }, root);
    const crowded = count > 12;
    this.handles = Array.from({ length: count }, (_, i) =>
      handle(figure, root, {
        label: `Parameter ${offset + i + 1}`,
        hint: offset + i === 1,
        dot: crowded ? 5 : 6,
        hit: crowded ? 9 : 14,
        move: (_x, y) => change(offset + i, round(clamp((this.zeroY - y) / this.scale, -range, range))),
        step: (dx, dy) => change(offset + i, round(clamp(this.values[i] + (range / 50) * (dx + dy), -range, range))),
      }),
    );
  }

  layout({ top, height, px }) {
    this.zeroY = top + height / 2;
    this.scale = (height / 2 - 8) / this.range;
    this.at = (i) => px((i + 0.5) / this.count);
    set(this.label, { x: px(0), y: top - 10 });
    this.rails.forEach((rail, i) => set(rail, { x1: px(0), x2: px(1), y1: top + i * height, y2: top + i * height }));
    set(this.zero, { x1: px(0), x2: px(1), y1: this.zeroY, y2: this.zeroY });
  }

  render(params) {
    this.values = Array.from({ length: this.count }, (_, i) => params[this.offset + i]);
    let bars = '';
    this.values.forEach((value, i) => {
      const y = this.zeroY - clamp(value, -this.range, this.range) * this.scale;
      bars += `M${this.at(i).toFixed(1)} ${this.zeroY}V${y.toFixed(1)}`;
      set(this.handles[i], { transform: `translate(${this.at(i).toFixed(1)} ${y.toFixed(1)})`, 'aria-valuenow': value });
    });
    set(this.bars, { d: bars });
  }
}

class Playground extends Figure {
  setup() {
    this.state = { family: 'cpa', size: 8, basis: 'step', method: 'rk4', nSteps: 10, t: 1, params: null };
    this.state.params = startParameters(this.state);
    this.showInverse = false;
    this.xs = linspace(0, 1, 201);
    const update = (change) => (value) => {
      change(value);
      this.touched();
      this.sync();
      this.render();
    };
    const pick = controls(this);
    pick.classList.add('dw-controls-top');
    choice(pick, 'family', Object.entries(FAMILIES).map(([key, family]) => [key, family.label]), this.state.family, (family) => this.restart({ family, size: FAMILIES[family].size })); // prettier-ignore
    this.sizeChoice = choice(pick, '', [], '', (size) => this.restart({ size: Number(size) }));
    this.basisChoice = choice(pick, 'parameters', [['step', 'steps of the field (the default)'], ['nodal', 'velocities at the vertices']], this.state.basis, (basis) => this.changeBasis(basis)); // prettier-ignore
    this.methodChoice = choice(pick, 'method', [['rk4', 'Runge-Kutta 4'], ['euler', 'Euler']], this.state.method, update((method) => (this.state.method = method))); // prettier-ignore
    this.stepsSlider = slider(pick, { name: 'steps', min: 1, max: 50, step: 1, value: this.state.nSteps, wide: false, input: update((n) => (this.state.nSteps = n)) });
    this.stepsOut = readout(pick);

    legend(this, [
      ['', 'the map, and the signal that it carries'],
      ['dw-key-orig', 'signal at the start'],
      ['dw-key-inverse', 'the inverse'],
    ]);
    this.addStage('A warp of the chosen family, with its parameters');

    const row = controls(this);
    this.timeSlider = slider(row, { name: 'time', min: -1, max: 1, step: 0.01, value: this.state.t, input: update((t) => (this.state.t = t)) });
    this.timeOut = readout(row);
    checkbox(row, 'Show the inverse', this.showInverse, update((shown) => (this.showInverse = shown)));
    button(row, 'Random', () => this.randomise());
    button(row, 'Identity', () => this.setParams(new Float64Array(parameterCount(this.state))));
    this.note = notes(this, 2);

    const box = html('div', { className: 'dw-code' }, this);
    const head = html('div', { className: 'dw-code-head' }, box);
    html('span', { textContent: 'The same warp, with the library' }, head);
    this.copyButton = button(head, 'Copy', () => this.copy());
    this.code = html('pre', {}, box);
    this.build();
    this.sync();
  }

  /** The drawing of the family and size of the state: built again when either changes. */
  build() {
    const root = this.svg;
    root.replaceChildren();
    const { state } = this;
    this.map = new MapPanel(root);
    this.inverse = this.map.curve('dw-inverse');
    this.line = this.map.curve('dw-warped');
    this.knots = this.map.curve('dw-knots');
    this.signal = new SignalPanel(root);
    this.strip = new StripPlot(root, { label: 'Stretch of the map at each point' });
    this.stretch = this.strip.curve('dw-warped');
    this.field = FAMILIES[state.family].flow ? new FieldPanel(this, root, { nCells: state.size, label: 'The velocity field that the parameters make' }) : null;
    let offset = 0;
    this.bands = parameterGroups(state).map((group) => {
      const band = new ParamsBand(this, root, group, offset, (i, value) => this.setParam(i, value));
      offset += group.count;
      return band;
    });
  }

  /** The controls that the family of the state has, with its values. */
  sync() {
    const { state } = this;
    const { flow, sizes, unit } = FAMILIES[state.family];
    const show = (node, shown) => (node.closest('label, output').style.display = shown ? '' : 'none');
    this.sizeChoice.replaceChildren(...sizes.map((size) => html('option', { value: String(size), textContent: String(size) })));
    this.sizeChoice.value = String(state.size);
    this.sizeChoice.previousSibling.textContent = unit;
    this.basisChoice.value = state.basis;
    show(this.basisChoice, flow);
    show(this.methodChoice, state.family === 'numeric');
    show(this.stepsSlider, state.family === 'numeric');
    show(this.stepsOut, state.family === 'numeric');
    show(this.timeSlider, flow);
    show(this.timeOut, flow);
    this.stepsOut.textContent = String(state.nSteps);
    this.timeOut.textContent = `t = ${minus(state.t.toFixed(2))}`;
  }

  /** Another family or another size: its parameters start again. */
  restart(change) {
    Object.assign(this.state, change);
    this.state.params = startParameters(this.state);
    this.touched();
    this.build();
    this.sync();
    this.refresh();
  }

  /** The same field written with the other parameters. */
  changeBasis(basis) {
    const V = vertexVelocities(this.state);
    this.state.basis = basis;
    this.state.params = parametersOfField(V, basis).map(round);
    this.touched();
    this.build();
    this.sync();
    this.refresh();
  }

  setParam(i, value) {
    this.state.params[i] = value;
    this.render();
  }

  setParams(params) {
    this.state.params = Float64Array.from(params, round);
    this.touched();
    this.render();
  }

  randomise() {
    const { state } = this;
    if (FAMILIES[state.family].flow) return this.setParams(parametersOfField(randomField(uniformVertices(state.size), 0.2), state.basis));
    const params = parameterGroups(state).flatMap((group) => Array.from({ length: group.count }, () => 0.45 * group.range * (2 * Math.random() - 1)));
    return this.setParams(params);
  }

  copy() {
    const done = (text) => {
      this.copyButton.textContent = text;
      setTimeout(() => (this.copyButton.textContent = 'Copy'), 1600);
    };
    const select = () => {
      // No clipboard here: leave the code selected, ready to be copied by hand
      getSelection().selectAllChildren(this.code);
      done('Selected');
    };
    if (navigator.clipboard) navigator.clipboard.writeText(this.code.textContent).then(() => done('Copied'), select);
    else select();
  }

  layout(W) {
    const narrow = W < 640;
    const pad = narrow ? 14 : 22;
    const { left, bottom, top } = MapPanel.margin;
    const size = narrow ? Math.min(W - 2 * pad - left, 320) : Math.min(320, W * 0.4);
    this.map.layout({ left: pad + left, top, size });
    const from = narrow ? pad : pad + left + size + 50;
    const px = (x) => from + x * (W - pad - from);
    const sigTop = narrow ? top + size + bottom + 14 : top;
    const sigH = narrow ? 104 : Math.round(size * 0.5);
    this.signal.layout({ top: sigTop, height: sigH, px });
    const stripTop = sigTop + sigH + 48;
    const stripH = narrow ? 64 : size - sigH - 48;
    this.strip.layout({ top: stripTop, height: stripH, px });
    let y = narrow ? stripTop + stripH + 24 : top + size + bottom + 10;

    const full = (x) => pad + x * (W - 2 * pad);
    if (this.field) {
      this.fieldBox = { top: y + 30, height: 96, px: full, small: narrow };
      y += 30 + 96 + 14;
    }
    const bandH = this.bands.length > 1 ? 70 : 96;
    for (const band of this.bands) {
      band.layout({ top: y + 30, height: bandH, px: full });
      y += 30 + bandH + 10;
    }
    return y + 4;
  }

  render() {
    const { state, xs, map } = this;
    const warp = makeWarp(state);
    const there = Array.from(xs, (x) => warp.map(x));
    const stretch = there.map((result) => Math.exp(result.logDerivative));
    const increasing = there.every((result, i) => i === 0 || result.y > there[i - 1].y);

    map.draw(this.line, xs.length, (i) => [xs[i], there[i].y]);
    if (this.showInverse) map.draw(this.inverse, xs.length, (i) => [xs[i], warp.map(xs[i], true).y]);
    else set(this.inverse, { d: '' });
    const knots = warp.knots ? Array.from(warp.knots.X, (x, k) => `M${map.mx(x).toFixed(1)} ${map.my(warp.knots.Y[k]).toFixed(1)}h0`) : [];
    set(this.knots, { d: knots.join('') });
    this.signal.render((x) => warp.map(x).y, { fill: increasing });
    const finite = stretch.filter(Number.isFinite);
    this.strip.scale(0, Math.max(2, Math.ceil(Math.max(...finite))), 1, String);
    this.strip.draw(this.stretch, xs, stretch);
    if (this.field) {
      // The field is only shown here, so its scale follows it
      this.field.vMax = Math.max(0.15, 1.15 * Math.max(...warp.V.map(Math.abs)));
      this.field.layout(this.fieldBox);
      this.field.render(warp.V);
    }
    this.bands.forEach((band) => band.render(state.params));

    const count = `${state.params.length} parameters.`;
    if (increasing) this.note(0, `${count} The stretch of the map goes from ${Math.min(...finite).toFixed(2)} to ${Math.max(...finite).toFixed(2)}.`);
    else this.note(0, `${count} With these steps the map goes down in places: it folds, and is not a warp.`, 'bad');
    let apart = 0;
    there.forEach((result, i) => (apart = Math.max(apart, Math.abs(warp.map(result.y, true).y - xs[i]))));
    this.note(1, `There and back again, the points return to within ${small(apart)} of where they started.`, apart < 1e-9 ? 'good' : 'bad');
    this.code.textContent = pythonCode(state);
  }
}

customElements.define('dw-playground', Playground);
