/**
 * Lesson 4, "The inverse, and time": what the time of a flow is for.
 *
 * <dw-time-dial> runs a field for any time, forwards or backwards. <dw-two-times> runs it for
 * one time and then for another, next to running it once for their sum. <dw-stretch> draws a
 * map, its inverse and how much each point of the axis is stretched. The three share the field.
 */
import { FieldFigure } from '../field-panel.js';
import { button, clamp, clock, controls, handle, legend, notes, readout, set, slider, svg } from '../figure-kit.js';
import { CombPanel, MapPanel, SignalPanel, StripPlot } from '../panels.js';
import { cpaFlow, linspace } from '../warp-core.js';

const STORE = 'lesson-4';
const START = [0, 0.09, 0.14, 0.06, -0.05, -0.12, -0.06, 0.07, 0];
const minus = (text) => text.replace(/-/g, '−');
const signed = (v) => minus(v.toFixed(2));

class TimeDial extends FieldFigure {
  setup() {
    legend(this, [
      ['dw-key-orig', 'signal at the start'],
      ['', 'carried for a time t'],
    ]);
    const root = this.addStage('A signal carried by a field for a time that can be negative');
    this.signal = new SignalPanel(root);
    this.comb = new CombPanel(root, { label: 'Where each point of the axis goes' });
    this.useField(root, { store: STORE, start: START, hint: true });
    const row = controls(this);
    this.clock = clock(this, row, { from: -1, to: 1, seconds: 5, start: 1 });
    for (const t of [-1, 0, 1]) button(row, `t = ${signed(t).replace('.00', '')}`, () => this.clock.set(t));
    this.note = notes(this, 1);
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    const px = (x) => pad + x * (W - 2 * pad);
    const sigH = small ? 112 : 150;
    this.signal.layout({ top: 8, height: sigH, px });
    const combTop = 8 + sigH + 34;
    const combH = small ? 26 : 32;
    this.comb.layout({ top: combTop, height: combH, px });
    const fieldTop = combTop + combH + 38;
    const fieldH = small ? 108 : 128;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px, small });
    return fieldTop + fieldH + 6;
  }

  tick(dt) {
    this.clock.tick(dt);
  }

  render() {
    const { X, V } = this;
    const t = this.clock.t;
    const place = (x) => cpaFlow(x, X, V, t).y;
    this.signal.render(place);
    this.comb.render(place);
    this.fieldPanel.render(V);
    this.clock.show();
    if (Math.abs(t) < 0.005) this.note(0, 'A time of zero: nothing has moved. This is the identity.');
    else if (t > 0) this.note(0, `The points have followed the field for a time of ${t.toFixed(2)}.`);
    else this.note(0, `The points have followed the field backwards for a time of ${(-t).toFixed(2)}: against the arrows.`);
  }
}

class TwoTimes extends FieldFigure {
  setup() {
    const root = this.addStage('A field run for one time and then for another');
    this.first = new CombPanel(root, { label: 'First, for a time s' });
    this.second = new CombPanel(root, { label: 'Then, from there, for a time r' });
    this.direct = svg('text', { class: 'dw-label' }, root);
    this.direct.textContent = 'Rings: the start, carried once for a time s + r';
    this.rings = Array.from(this.first.ticks, () => svg('circle', { class: 'dw-ghost', r: 5 }, root));
    this.dots = Array.from(this.first.ticks, () => svg('circle', { class: 'dw-particle', r: 2.5 }, root));
    this.useField(root, { store: STORE, start: START });
    this.s = 0.6;
    this.r = -0.6;
    const row = controls(this);
    const change = (name) => (value) => ((this[name] = value), this.touched(), this.render());
    this.sliders = [slider(row, { name: 's', min: -1, max: 1, step: 0.01, value: this.s, input: change('s') })];
    this.outS = readout(row);
    this.sliders.push(slider(row, { name: 'r', min: -1, max: 1, step: 0.01, value: this.r, input: change('r') }));
    this.outR = readout(row);
    const buttons = controls(this);
    button(buttons, 'There and back: r = −s', () => this.setTimes(this.s || 0.6, -(this.s || 0.6)));
    button(buttons, 'Two halves: s = r = 0.5', () => this.setTimes(0.5, 0.5));
    this.note = notes(this, 2);
  }

  setTimes(s, r) {
    Object.assign(this, { s, r });
    this.touched();
    this.render();
  }

  layout(W) {
    const small = W < 480;
    const pad = small ? 14 : 22;
    this.px = (x) => pad + x * (W - 2 * pad);
    const combH = small ? 34 : 42;
    this.first.layout({ top: 30, height: combH, px: this.px });
    this.second.layout({ top: 30 + combH + 34, height: combH, px: this.px });
    this.endY = 30 + 2 * combH + 34;
    set(this.direct, { x: this.px(0), y: this.endY + 26 });
    const fieldTop = this.endY + 26 + 46;
    const fieldH = small ? 108 : 128;
    this.fieldPanel.layout({ top: fieldTop, height: fieldH, px: this.px, small });
    return fieldTop + fieldH + 6;
  }

  render() {
    const { X, V, s, r, px } = this;
    const after = (x) => cpaFlow(x, X, V, s).y;
    const afterBoth = (x) => cpaFlow(after(x), X, V, r).y;
    this.first.render(after);
    this.second.render(afterBoth, after);
    let apart = 0;
    for (const x of linspace(0, 1, 201)) apart = Math.max(apart, Math.abs(afterBoth(x) - cpaFlow(x, X, V, s + r).y));
    this.first.ticks.forEach((x, i) => {
      const shown = i % 2 === 0;
      this.rings[i].style.display = this.dots[i].style.display = shown ? '' : 'none';
      set(this.rings[i], { cx: px(cpaFlow(x, X, V, s + r).y).toFixed(1), cy: this.endY });
      set(this.dots[i], { cx: px(afterBoth(x)).toFixed(1), cy: this.endY });
    });
    this.fieldPanel.render(V);
    this.sliders[0].value = String(s);
    this.sliders[1].value = String(r);
    this.outS.textContent = signed(s);
    this.outR.textContent = signed(r);
    const total = Math.abs(s + r) < 0.005 ? 'zero: every point is back where it started' : `a time of ${signed(s + r)}`;
    this.note(0, `A time of ${signed(s)} and then a time of ${signed(r)} make ${total}.`);
    this.note(1, `The two runs and the single one end at most ${apart === 0 ? '0' : minus(apart.toExponential(1))} apart: the rounding of the computer.`, 'good');
  }
}

class Stretch extends FieldFigure {
  setup() {
    legend(this, [
      ['', 'the map'],
      ['dw-key-inverse', 'its inverse'],
    ]);
    const root = this.addStage('A map, its inverse and how much the map stretches each point');
    this.map = new MapPanel(root);
    this.inverse = this.map.curve('dw-inverse');
    this.line = this.map.curve('dw-warped');
    this.guide = this.map.curve('dw-guide');
    this.strip = new StripPlot(root, { label: 'Stretch of the map at each point' });
    this.stretch = this.strip.curve('dw-warped');
    this.stripGuide = this.strip.curve('dw-guide');
    this.xs = linspace(0, 1, 201);
    this.probe = 0.4;
    this.useField(root, { store: STORE, start: START });
    this.mark = svg('circle', { class: 'dw-mark', r: 4.5 }, root);
    const move = (x) => ((this.probe = clamp(x, 0, 1)), this.render());
    this.handle = handle(this, root, {
      label: 'The point to look at',
      cursor: 'ew-resize',
      hint: true,
      move: (x) => move((x - this.map.left) / this.map.size),
      step: (dx, dy) => move(this.probe + 0.01 * (dx + dy)),
    });
    const row = controls(this);
    this.clock = clock(this, row, { from: -1, to: 1, seconds: 5, start: 1 });
    this.note = notes(this, 2);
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

  tick(dt) {
    this.clock.tick(dt);
  }

  render() {
    const { X, V, xs, map, strip, probe } = this;
    const t = this.clock.t;
    const flows = Array.from(xs, (x) => cpaFlow(x, X, V, t));
    const stretch = flows.map((flow) => Math.exp(flow.logDerivative));
    map.draw(this.line, xs.length, (i) => [xs[i], flows[i].y]);
    map.draw(this.inverse, xs.length, (i) => [flows[i].y, xs[i]]); // the same curve, mirrored in the diagonal
    const top = Math.max(2, Math.ceil(Math.max(...stretch)));
    strip.scale(0, top, 1, String);
    strip.draw(this.stretch, xs, stretch);

    const at = cpaFlow(probe, X, V, t);
    const here = Math.exp(at.logDerivative);
    const back = Math.exp(cpaFlow(at.y, X, V, -t).logDerivative);
    set(this.guide, { d: `M${map.mx(probe)} ${map.my(0)}V${map.my(at.y)}H${map.mx(0)}` });
    set(this.mark, { cx: map.mx(probe).toFixed(1), cy: map.my(at.y).toFixed(1) });
    set(this.handle, { transform: `translate(${map.mx(probe).toFixed(1)} ${map.my(0)})`, 'aria-valuenow': probe.toFixed(2) });
    set(this.stripGuide, { d: `M${strip.px(probe)} ${strip.top + strip.height}V${strip.vy(here)}` });
    this.fieldPanel.render(V);
    this.clock.show();
    this.note(0, `Around x = ${probe.toFixed(2)} the map stretches by ${here.toFixed(3)} and takes the point to ${at.y.toFixed(2)}. There, the inverse stretches by ${back.toFixed(3)}. One times the other is ${(here * back).toFixed(3)}.`);
    this.note(1, `Over the whole interval the stretch goes from ${Math.min(...stretch).toFixed(2)} to ${Math.max(...stretch).toFixed(2)}. It is never zero or less.`, 'good');
  }
}

customElements.define('dw-time-dial', TimeDial);
customElements.define('dw-two-times', TwoTimes);
customElements.define('dw-stretch', Stretch);
