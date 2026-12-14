/**
 * <dw-hero-demo>: the figure of the home page, and the title over it.
 *
 * A velocity field on [0, 1], given at the vertices of eight cells, that the reader shapes by
 * dragging its values up and down. Every point of the axis is carried by the field for a time
 * t, in closed form (`warp-core.js`). Three things ride on those points, one over the other
 * and on the same axis:
 *
 *   the title of the page: each letter is where the flow has taken the place it was set at,
 *     and as wide as the flow has made that place (the stretch of the map there);
 *   the lines under it: the paths of 49 points, from where they started (the lower edge) to
 *     where they are now (the upper one). They bunch and spread and never cross;
 *   a signal, dashed at the start and solid where the flow has carried it.
 *
 * Time runs forwards and then backwards, which brings everything back: the inverse is the
 * same flow. Without JavaScript the title is plain text and the figure says that it needs it.
 *
 * The element builds its own content, so a page only needs the tag and this module. It looks
 * for the title in the element with the class `hero` that holds it.
 */
import { cpaFlow, linspace, uniformVertices } from './warp-core.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const N_CELLS = 8;
const V_MAX = 0.3; // the handles move within [-V_MAX, V_MAX]
const N_CURVE = 220; // samples of the signal
const N_LINES = 49; // points of the axis whose paths are drawn
const LINE_STEPS = 8; // pieces of each path
const START = [0, 0.075, 0.115, 0.05, -0.04, -0.1, -0.05, 0.06, 0];
// The widths that the typeface of the title has (its `wdth` axis), and how far a letter is
// stretched or squeezed beyond them by a plain change of scale
const WIDTH_MIN = 62;
const WIDTH_MAX = 125;
const SCALE_MIN = 0.3;
const SCALE_MAX = 3;

// Seconds of each part of the loop: time forwards, a rest, time backwards, a rest
const UP = 2.8;
const HOLD = 0.9;
const DOWN = 2.8;
const REST = 0.9;
const CYCLE = UP + HOLD + DOWN + REST;

const bump = (x, mean, width) => Math.exp(-0.5 * ((x - mean) / width) ** 2);
const signal = (x) => 0.95 * bump(x, 0.2, 0.05) + 0.5 * bump(x, 0.48, 0.035) + 0.72 * bump(x, 0.77, 0.06);
const ease = (s) => (1 - Math.cos(Math.PI * s)) / 2;
const unease = (e) => Math.acos(1 - 2 * e) / Math.PI;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function svg(name, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  parent?.append(node);
  return node;
}

function html(name, props = {}, parent = null) {
  const node = Object.assign(document.createElement(name), props);
  parent?.append(node);
  return node;
}

/** The time of the flow at each moment of the loop. */
function timeOfLoop(clock) {
  if (clock < UP) return ease(clock / UP);
  if (clock < UP + HOLD) return 1;
  if (clock < UP + HOLD + DOWN) return 1 - ease((clock - UP - HOLD) / DOWN);
  return 0;
}

const ICON_PLAY = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z" fill="currentColor"/></svg>';

class HeroDemo extends HTMLElement {
  connectedCallback() {
    if (this.ready) return;
    this.ready = true;
    this.X = uniformVertices(N_CELLS);
    this.V = Float64Array.from(START);
    this.xs = linspace(0, 1, N_CURVE);
    this.heights = Float64Array.from(this.xs, signal);
    this.starts = linspace(0, 1, N_LINES);
    this.reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.playing = !this.reducedMotion;
    // Without motion the flow is shown halfway: the title is stretched and can still be read
    this.t = this.reducedMotion ? 0.5 : 0;
    this.clock = UP * unease(this.t);
    this.tween = null;
    this.visible = true;
    this.raf = 0;
    this.glyphs = [];
    this.build();
    this.buildTitle();
    new ResizeObserver(() => this.layout()).observe(this.stage);
    new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      this.schedule();
    }).observe(this);
    this.layout();
    // The letters are measured again once the typeface of the title has arrived
    document.fonts?.ready.then(() => this.layout());
    this.schedule();
  }

  build() {
    this.textContent = '';
    this.classList.add('dw-figure', 'dw-hero-figure');

    this.stage = html('div', { className: 'dw-stage' }, this);
    const root = (this.svg = svg('svg', { role: 'group', 'aria-label': 'The paths of the points of an axis, and a signal, carried by the flow of a velocity field' }, this.stage));

    this.lines = svg('path', { class: 'dw-comb' }, root);
    this.linesMajor = svg('path', { class: 'dw-comb dw-comb-major' }, root);
    this.startRail = svg('line', { class: 'dw-rule' }, root);

    this.signalLabel = svg('text', { class: 'dw-label' }, root);
    this.signalLabel.textContent = 'A signal: at the start, dashed, and carried by the flow';
    this.baseline = svg('line', { class: 'dw-rule' }, root);
    this.area = svg('path', { class: 'dw-warped-area' }, root);
    this.orig = svg('path', { class: 'dw-orig' }, root);
    this.warped = svg('path', { class: 'dw-warped' }, root);

    this.fieldLabel = svg('text', { class: 'dw-label' }, root);
    this.fieldLabel.textContent = 'The velocity field: drag the dots';
    this.rightLabel = svg('text', { class: 'dw-label dw-label-pos', 'text-anchor': 'end' }, root);
    this.rightLabel.textContent = 'pushes right →';
    this.leftLabel = svg('text', { class: 'dw-label dw-label-neg', 'text-anchor': 'end' }, root);
    this.leftLabel.textContent = '← pushes left';
    this.cells = svg('path', { class: 'dw-cell' }, root);
    this.zero = svg('line', { class: 'dw-zero' }, root);
    this.areaPos = svg('path', { class: 'dw-area-pos' }, root);
    this.areaNeg = svg('path', { class: 'dw-area-neg' }, root);
    this.field = svg('path', { class: 'dw-field' }, root);
    this.pins = [svg('rect', { class: 'dw-pin', width: 7, height: 7 }, root), svg('rect', { class: 'dw-pin', width: 7, height: 7 }, root)];

    this.handles = [];
    for (let k = 1; k < N_CELLS; k++) {
      const handle = svg('g', { class: 'dw-handle', tabindex: 0, role: 'slider', 'aria-orientation': 'vertical' }, root);
      handle.setAttribute('aria-label', `Velocity at x = ${this.X[k].toFixed(3)}`);
      handle.setAttribute('aria-valuemin', -V_MAX);
      handle.setAttribute('aria-valuemax', V_MAX);
      svg('circle', { class: 'dw-hit', r: 20 }, handle);
      if (k === 2) svg('circle', { class: 'dw-hint', r: 7 }, handle);
      svg('circle', { class: 'dw-dot', r: 6.5 }, handle);
      handle.addEventListener('pointerdown', (event) => this.grab(event, k));
      handle.addEventListener('pointermove', (event) => this.drag(event, k));
      handle.addEventListener('pointerup', (event) => this.release(event));
      handle.addEventListener('pointercancel', (event) => this.release(event));
      handle.addEventListener('keydown', (event) => this.key(event, k));
      this.handles.push(handle);
    }

    const controls = html('div', { className: 'dw-controls' }, this);
    this.playButton = html('button', { type: 'button', className: 'dw-button dw-icon-button' }, controls);
    this.playButton.addEventListener('click', () => this.togglePlay());
    const timeLabel = html('label', { className: 'dw-time' }, controls);
    html('span', { className: 'dw-time-name', textContent: 'time' }, timeLabel);
    this.slider = html('input', { type: 'range', min: '0', max: '1', step: '0.001' }, timeLabel);
    this.slider.addEventListener('input', () => {
      this.playing = false;
      this.t = Number(this.slider.value);
      this.touched();
      this.render();
    });
    this.readout = html('output', { className: 'dw-readout' }, controls);
    const newField = html('button', { type: 'button', className: 'dw-button', textContent: 'New field' }, controls);
    newField.addEventListener('click', () => this.moveTo(randomField(this.X)));
    const reset = html('button', { type: 'button', className: 'dw-button', textContent: 'Reset' }, controls);
    reset.addEventListener('click', () => this.moveTo(START));
  }

  /**
   * The title of the page, one element per letter, so that each can be moved and made wider
   * or narrower. Its words are kept for a screen reader, which does not see the letters.
   */
  buildTitle() {
    // (`title` is taken: it is the tooltip of an element)
    const title = (this.heading = this.closest('.hero')?.querySelector('h1') ?? null);
    if (!title) return;
    const text = title.textContent.trim().replace(/\s+/g, ' ');
    title.setAttribute('aria-label', text);
    title.textContent = '';
    const holder = html('span', { className: 'dw-title-letters' }, title);
    holder.setAttribute('aria-hidden', 'true');
    text.split(' ').forEach((word, i) => {
      if (i) holder.append(' ');
      const group = html('span', { className: 'dw-title-word' }, holder);
      for (const letter of word) {
        const box = html('span', { className: 'dw-title-box' }, group);
        this.glyphs.push({ box, ink: html('span', { className: 'dw-title-letter', textContent: letter }, box) });
      }
    });
    title.classList.add('dw-title-live');
  }

  /**
   * Where each letter of the title is on the axis and how wide it is, with the letters as the
   * page sets them. Their boxes are then held at that width: what the flow does to a letter
   * does not move its neighbours.
   */
  measureTitle() {
    if (!this.heading || !this.glyphs.length) return;
    for (const { box, ink } of this.glyphs) {
      box.style.width = '';
      ink.style.transform = '';
      ink.style.fontVariationSettings = '';
    }
    const axis = this.stage.getBoundingClientRect();
    const boxes = this.glyphs.map(({ box }) => box.getBoundingClientRect());
    this.glyphs.forEach((glyph, i) => {
      glyph.x = (boxes[i].left + boxes[i].width / 2 - axis.left) / axis.width;
      glyph.box.style.width = `${boxes[i].width.toFixed(2)}px`;
    });
    // How much wider and narrower the letters of this typeface get along its width axis.
    // A typeface without that axis (the one of the system, before the site's arrives) gives 1 and 1
    const probe = html('span', { className: 'dw-title-probe', textContent: 'Stretch and squeeze signals' }, this.heading);
    const widthAt = (width) => {
      probe.style.fontVariationSettings = `'wdth' ${width}`;
      return probe.getBoundingClientRect().width;
    };
    const normal = widthAt(100) || 1;
    this.narrowest = Math.min(1, widthAt(WIDTH_MIN) / normal);
    this.widest = Math.max(1, widthAt(WIDTH_MAX) / normal);
    probe.remove();
  }

  /** The width of the typeface that makes a letter `stretch` times as wide, and what is left for a change of scale. */
  letterWidth(stretch) {
    let width = 100;
    let made = 1;
    if (stretch < 1 && this.narrowest < 1) {
      made = Math.max(stretch, this.narrowest);
      width = 100 - ((1 - made) / (1 - this.narrowest)) * (100 - WIDTH_MIN);
    } else if (stretch > 1 && this.widest > 1) {
      made = Math.min(stretch, this.widest);
      width = 100 + ((made - 1) / (this.widest - 1)) * (WIDTH_MAX - 100);
    }
    return { width, scale: clamp(stretch / made, SCALE_MIN, SCALE_MAX) };
  }

  /** Sizes in pixels, from the width that the figure has on the page. */
  layout() {
    const W = Math.max(280, Math.round(this.stage.clientWidth));
    const small = W < 520;
    const linesTop = 2;
    const linesH = small ? 46 : 68;
    const sigTop = linesTop + linesH + (small ? 30 : 34);
    const sigH = small ? 92 : 118;
    const fieldTop = sigTop + sigH + 38;
    const fieldH = small ? 104 : 118;
    const H = fieldTop + fieldH + 6;
    const g = (this.g = {
      W, H, linesTop, linesBottom: linesTop + linesH, sigTop, sigH, fieldTop, fieldH,
      zeroY: fieldTop + fieldH / 2,
      vScale: (fieldH / 2 - 10) / V_MAX,
      px: (x) => 1 + x * (W - 2),
      sy: (h) => sigTop + sigH - 4 - h * (sigH - 14),
    }); // prettier-ignore
    const set = (node, attrs) => Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));

    set(this.svg, { viewBox: `0 0 ${W} ${H}`, height: H });
    set(this.startRail, { x1: g.px(0), x2: g.px(1), y1: g.linesBottom, y2: g.linesBottom });

    set(this.signalLabel, { x: g.px(0), y: sigTop - 10 });
    this.signalLabel.textContent = small ? 'A signal, carried by the flow' : 'A signal: at the start, dashed, and carried by the flow';
    set(this.baseline, { x1: g.px(0), x2: g.px(1), y1: g.sy(0), y2: g.sy(0) });
    let d = '';
    for (let i = 0; i < N_CURVE; i++) d += `${i ? 'L' : 'M'}${g.px(this.xs[i]).toFixed(1)} ${g.sy(this.heights[i]).toFixed(1)}`;
    set(this.orig, { d });

    set(this.fieldLabel, { x: g.px(0), y: fieldTop - 12 });
    set(this.rightLabel, { x: g.px(1), y: fieldTop - 12 });
    set(this.leftLabel, { x: g.px(1), y: fieldTop + fieldH + 2 });
    this.leftLabel.style.display = small ? 'none' : '';
    this.rightLabel.style.display = small ? 'none' : '';
    set(this.zero, { x1: g.px(0), x2: g.px(1), y1: g.zeroY, y2: g.zeroY });
    let cells = '';
    for (let k = 0; k <= N_CELLS; k++) cells += `M${g.px(this.X[k]).toFixed(1)} ${fieldTop + 10}V${fieldTop + fieldH - 10}`;
    set(this.cells, { d: cells });
    set(this.pins[0], { x: g.px(0) - 3.5, y: g.zeroY - 3.5 });
    set(this.pins[1], { x: g.px(1) - 3.5, y: g.zeroY - 3.5 });
    this.measureTitle();
    this.render();
  }

  /** Everything that depends on the field or on the time. */
  render() {
    const { X, V, t, g } = this;
    if (!g) return;

    // The letters of the title: each one at the place the flow has taken it to, as wide as the
    // flow has made that place
    for (const glyph of this.glyphs) {
      const { y, logDerivative } = cpaFlow(glyph.x, X, V, t);
      const { width, scale } = this.letterWidth(Math.exp(logDerivative));
      glyph.ink.style.fontVariationSettings = `'wdth' ${width.toFixed(1)}`;
      glyph.ink.style.transform = `translateX(calc(-50% + ${((y - glyph.x) * g.W).toFixed(2)}px)) scaleX(${scale.toFixed(3)})`;
    }

    // The paths of the points: where each started, at the lower edge, to where it is now
    let minor = '';
    let major = '';
    for (let i = 0; i < N_LINES; i++) {
      let path = '';
      for (let k = 0; k <= LINE_STEPS; k++) {
        const x = k === 0 ? this.starts[i] : cpaFlow(this.starts[i], X, V, (t * k) / LINE_STEPS).y;
        const y = g.linesBottom - (k / LINE_STEPS) * (g.linesBottom - g.linesTop);
        path += `${k ? 'L' : 'M'}${g.px(x).toFixed(1)} ${y.toFixed(1)}`;
      }
      if (i % 8 === 0) major += path;
      else minor += path;
    }
    this.lines.setAttribute('d', minor);
    this.linesMajor.setAttribute('d', major);

    let curve = '';
    for (let i = 0; i < N_CURVE; i++) {
      const y = cpaFlow(this.xs[i], X, V, t).y;
      curve += `${i ? 'L' : 'M'}${g.px(y).toFixed(1)} ${g.sy(this.heights[i]).toFixed(1)}`;
    }
    this.warped.setAttribute('d', curve);
    this.area.setAttribute('d', `${curve}L${g.px(1)} ${g.sy(0)}L${g.px(0)} ${g.sy(0)}Z`);

    const vy = (v) => g.zeroY - v * g.vScale;
    let line = '';
    let pos = '';
    let neg = '';
    for (let k = 0; k <= N_CELLS; k++) line += `${k ? 'L' : 'M'}${g.px(X[k]).toFixed(1)} ${vy(V[k]).toFixed(1)}`;
    for (let k = 0; k < N_CELLS; k++) {
      const [x0, x1, v0, v1] = [g.px(X[k]), g.px(X[k + 1]), V[k], V[k + 1]];
      if (v0 * v1 >= 0) {
        const piece = `M${x0} ${g.zeroY}L${x0} ${vy(v0)}L${x1} ${vy(v1)}L${x1} ${g.zeroY}Z`;
        if (v0 + v1 > 0) pos += piece;
        else if (v0 + v1 < 0) neg += piece;
      } else {
        const cross = x0 + ((x1 - x0) * v0) / (v0 - v1); // where the field changes sign
        const first = `M${x0} ${g.zeroY}L${x0} ${vy(v0)}L${cross} ${g.zeroY}Z`;
        const second = `M${cross} ${g.zeroY}L${x1} ${vy(v1)}L${x1} ${g.zeroY}Z`;
        if (v0 > 0) [pos, neg] = [pos + first, neg + second];
        else [neg, pos] = [neg + first, pos + second];
      }
    }
    this.field.setAttribute('d', line);
    this.areaPos.setAttribute('d', pos);
    this.areaNeg.setAttribute('d', neg);

    this.handles.forEach((handle, i) => {
      const v = V[i + 1];
      handle.setAttribute('transform', `translate(${g.px(X[i + 1]).toFixed(1)} ${vy(v).toFixed(1)})`);
      handle.classList.toggle('dw-pos', v > 0.005);
      handle.classList.toggle('dw-neg', v < -0.005);
      handle.setAttribute('aria-valuenow', v.toFixed(2));
    });

    this.slider.value = String(t);
    this.readout.textContent = `t = ${t.toFixed(2)}`;
    this.playButton.innerHTML = this.playing ? ICON_PAUSE : ICON_PLAY;
    this.playButton.setAttribute('aria-label', this.playing ? 'Pause' : 'Play');
  }

  schedule() {
    if (this.raf || !this.visible || !(this.playing || this.tween)) return;
    this.last = performance.now();
    this.raf = requestAnimationFrame((now) => this.frame(now));
  }

  frame(now) {
    this.raf = 0;
    const dt = Math.min(0.05, (now - this.last) / 1000);
    if (this.tween) {
      const s = Math.min(1, (now - this.tween.start) / this.tween.duration);
      for (let k = 0; k <= N_CELLS; k++) this.V[k] = this.tween.from[k] + (this.tween.to[k] - this.tween.from[k]) * ease(s);
      if (s >= 1) this.tween = null;
    }
    if (this.playing) {
      this.clock = (this.clock + dt) % CYCLE;
      this.t = timeOfLoop(this.clock);
    }
    this.render();
    if (this.visible && (this.playing || this.tween)) {
      this.last = now;
      this.raf = requestAnimationFrame((next) => this.frame(next));
    }
  }

  togglePlay() {
    this.playing = !this.playing;
    // Go on from the time on screen: forwards, or backwards if the flow is at its end
    if (this.playing) this.clock = this.t >= 0.999 ? UP + HOLD : UP * unease(clamp(this.t, 0, 1));
    this.touched();
    this.render();
    this.schedule();
  }

  /** Change the field to another one, smoothly unless the reader asked for less motion. */
  moveTo(target) {
    this.touched();
    if (this.reducedMotion) {
      this.V.set(target);
      this.render();
      return;
    }
    this.tween = { from: Float64Array.from(this.V), to: Float64Array.from(target), start: performance.now(), duration: 450 };
    this.schedule();
  }

  setVelocity(k, v) {
    this.tween = null;
    this.V[k] = clamp(v, -V_MAX, V_MAX);
    this.touched();
    this.render();
  }

  grab(event, k) {
    event.preventDefault();
    try {
      event.currentTarget.setPointerCapture(event.pointerId); // so the drag goes on outside the dot
    } catch {
      // No such pointer (an event made by a script): the drag still works over the dot
    }
    event.currentTarget.focus({ preventScroll: true });
    this.dragging = k;
    this.drag(event, k);
  }

  drag(event, k) {
    if (this.dragging !== k) return;
    const top = this.svg.getBoundingClientRect().top;
    this.setVelocity(k, (this.g.zeroY - (event.clientY - top)) / this.g.vScale);
  }

  release(event) {
    this.dragging = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
  }

  key(event, k) {
    const step = event.shiftKey ? 0.1 : 0.02;
    const moves = { ArrowUp: step, ArrowRight: step, ArrowDown: -step, ArrowLeft: -step };
    if (event.key in moves) this.setVelocity(k, this.V[k] + moves[event.key]);
    else if (event.key === 'Home') this.setVelocity(k, -V_MAX);
    else if (event.key === 'End') this.setVelocity(k, V_MAX);
    else if (event.key === '0') this.setVelocity(k, 0);
    else return;
    event.preventDefault();
  }

  /** The reader has used the figure: the invitation to drag is no longer needed. */
  touched() {
    this.classList.add('dw-touched');
  }
}

/** A smooth field drawn at random: a few sines, zero at both ends, with a fixed largest speed. */
function randomField(X) {
  const n = X.length - 1;
  const waves = [1, 2, 3].map((j) => ({ j, size: (Math.random() * 2 - 1) / j ** 0.5, phase: Math.random() * 2 * Math.PI }));
  const V = Array.from(X, (x) => waves.reduce((sum, w) => sum + w.size * Math.sin(w.j * Math.PI * x + w.phase), 0));
  V[0] = V[n] = 0;
  const largest = Math.max(...V.map(Math.abs)) || 1;
  return V.map((v) => (v * 0.16) / largest);
}

if (!customElements.get('dw-hero-demo')) customElements.define('dw-hero-demo', HeroDemo);
