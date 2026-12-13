/**
 * What the figures of the site share: a base element that sizes its drawing to the page and
 * runs its animation, dots that are dragged, the controls under a drawing and a few helpers.
 *
 * A figure is a custom element that extends `Figure` and gives it four things:
 *   setup()      builds the drawing and the controls, once;
 *   layout(W)    places what does not move, for a width of W pixels, and returns the height;
 *   render()     draws what depends on the state;
 *   tick(dt)     moves the state forward dt seconds, while `wantsFrames()` is true.
 * Drawings are in pixels of the page (the viewBox is the size on screen), so text and dots keep
 * their size on a narrow screen and only the layout changes.
 */
export const SVG_NS = 'http://www.w3.org/2000/svg';

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const ease = (s) => (1 - Math.cos(Math.PI * s)) / 2;
export const unease = (e) => Math.acos(1 - 2 * e) / Math.PI;

export function svg(name, attrs = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, name);
  set(node, attrs);
  parent?.append(node);
  return node;
}

export function html(name, props = {}, parent = null) {
  const node = Object.assign(document.createElement(name), props);
  parent?.append(node);
  return node;
}

export function set(node, attrs) {
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

/** The `d` of a path through n points, `at(i)` giving the pixel of each. */
export function pathThrough(n, at) {
  let d = '';
  for (let i = 0; i < n; i++) {
    const [x, y] = at(i);
    d += `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`;
  }
  return d;
}

const bump = (x, mean, width) => Math.exp(-0.5 * ((x - mean) / width) ** 2);
/** The signal of the figures: three bumps of different heights and widths on [0, 1]. */
export const signal = (x) => 0.95 * bump(x, 0.2, 0.05) + 0.5 * bump(x, 0.48, 0.035) + 0.72 * bump(x, 0.77, 0.06);

/** A state that several figures of a page share: each one draws again when another changes it. */
const stores = new Map();
export function shared(name, initial) {
  if (!stores.has(name)) stores.set(name, { value: initial, listeners: new Set() });
  const store = stores.get(name);
  return {
    get: () => store.value,
    set(value, from) {
      store.value = value;
      store.listeners.forEach((listener) => listener.owner !== from && listener.call());
    },
    watch: (owner, call) => store.listeners.add({ owner, call }),
  };
}

export class Figure extends HTMLElement {
  connectedCallback() {
    if (this.ready) return;
    this.ready = true;
    this.textContent = '';
    this.classList.add('dw-figure');
    this.reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.playing = false;
    this.visible = true;
    this.raf = 0;
    this.setup();
    new ResizeObserver(() => this.refresh()).observe(this.stage);
    new IntersectionObserver(([entry]) => {
      this.visible = entry.isIntersecting;
      this.schedule();
    }).observe(this);
    this.refresh();
    this.schedule();
  }

  /** The drawing: call it from setup(), after anything that goes above the drawing. */
  addStage(label) {
    this.stage = html('div', { className: 'dw-stage' }, this);
    this.svg = svg('svg', { role: 'group', 'aria-label': label }, this.stage);
    return this.svg;
  }

  refresh() {
    const W = Math.max(260, Math.round(this.stage.clientWidth));
    const H = this.layout(W);
    set(this.svg, { viewBox: `0 0 ${W} ${H}`, height: H });
    this.render();
  }

  wantsFrames() {
    return this.playing;
  }

  tick() {}

  schedule() {
    if (this.raf || !this.visible || !this.wantsFrames()) return;
    this.last = performance.now();
    this.raf = requestAnimationFrame((now) => this.frame(now));
  }

  frame(now) {
    this.raf = 0;
    this.tick(Math.min(0.05, (now - this.last) / 1000), now);
    this.last = now;
    this.render();
    if (this.visible && this.wantsFrames()) this.raf = requestAnimationFrame((next) => this.frame(next));
  }

  /** The reader has used the figure: the invitation to drag is no longer needed. */
  touched() {
    this.classList.add('dw-touched');
  }
}

/**
 * A dot to drag. `move(x, y)` gets the pointer in the pixels of the drawing, and
 * `step(dx, dy)` the arrow keys: one unit each, five with shift. `dot` and `hit` are the radius
 * of the dot and of the area around it that takes the pointer.
 */
export function handle(figure, parent, { label, move, step, cursor = 'ns-resize', hint = false, dot = 7, hit = 20 }) {
  const g = svg('g', { class: 'dw-handle', tabindex: 0, role: 'slider', 'aria-label': label }, parent);
  g.style.cursor = cursor;
  svg('circle', { class: 'dw-hit', r: hit }, g);
  if (hint) svg('circle', { class: 'dw-hint', r: 7 }, g);
  svg('circle', { class: 'dw-dot', r: dot }, g);
  let dragging = false;
  const follow = (event) => {
    const box = figure.svg.getBoundingClientRect();
    move(event.clientX - box.left, event.clientY - box.top);
    figure.touched();
  };
  g.addEventListener('pointerdown', (event) => {
    event.preventDefault();
    try {
      g.setPointerCapture(event.pointerId); // so the drag goes on outside the dot
    } catch {
      // No such pointer (an event made by a script): the drag still works over the dot
    }
    g.focus({ preventScroll: true });
    dragging = true;
    follow(event);
  });
  g.addEventListener('pointermove', (event) => dragging && follow(event));
  const release = (event) => {
    dragging = false;
    if (g.hasPointerCapture(event.pointerId)) g.releasePointerCapture(event.pointerId);
  };
  g.addEventListener('pointerup', release);
  g.addEventListener('pointercancel', release);
  g.addEventListener('keydown', (event) => {
    const keys = { ArrowUp: [0, 1], ArrowDown: [0, -1], ArrowRight: [1, 0], ArrowLeft: [-1, 0] };
    if (!(event.key in keys)) return;
    event.preventDefault();
    const size = event.shiftKey ? 5 : 1;
    step(keys[event.key][0] * size, keys[event.key][1] * size);
    figure.touched();
  });
  return g;
}

// ---------------------------------------------------------------------------------------------
// What goes above and under a drawing

/** The key to the lines of a drawing: pairs of a class (see figures.css) and a text. */
export function legend(figure, keys) {
  const row = html('div', { className: 'dw-legend' }, figure);
  for (const [className, text] of keys) html('span', { className: `dw-key ${className}`, textContent: text }, row);
  return row;
}

export const controls = (figure) => html('div', { className: 'dw-controls' }, figure);

export function button(parent, text, click) {
  const node = html('button', { type: 'button', className: 'dw-button', textContent: text }, parent);
  node.addEventListener('click', click);
  return node;
}

const ICON_PLAY = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z" fill="currentColor"/></svg>';

/** Starts and stops the animation of a figure. Call its `show()` from render(). */
export function playButton(figure, parent, started = () => {}) {
  const node = html('button', { type: 'button', className: 'dw-button dw-icon-button' }, parent);
  node.addEventListener('click', () => {
    figure.playing = !figure.playing;
    if (figure.playing) started();
    figure.touched();
    figure.render();
    figure.schedule();
  });
  let shown = null;
  node.show = () => {
    if (shown === figure.playing) return;
    shown = figure.playing;
    node.innerHTML = shown ? ICON_PAUSE : ICON_PLAY;
    node.setAttribute('aria-label', shown ? 'Pause' : 'Play');
  };
  return node;
}

/** A slider with its name in front. `input(value)` is called as it moves. */
export function slider(parent, { name, min, max, step, value, input, wide = true }) {
  const label = html('label', { className: wide ? 'dw-time' : 'dw-time dw-narrow' }, parent);
  html('span', { className: 'dw-time-name', textContent: name }, label);
  const node = html('input', { type: 'range', min: String(min), max: String(max), step: String(step), value: String(value) }, label);
  node.addEventListener('input', () => input(Number(node.value)));
  return node;
}

export const readout = (parent) => html('output', { className: 'dw-readout' }, parent);

/**
 * The time of a figure: a button that plays it from `from` to `to` again and again, a slider and
 * a readout. Returns an object with the time `t`; call its `tick(dt)` from the figure's tick()
 * and its `show()` from render(). `format(t)` is what the readout says.
 */
export function clock(figure, parent, { from = 0, to = 1, seconds = 3.5, hold = 0.9, start = null, autoplay = false, name = 'time', format = null } = {}) {
  figure.playing = autoplay && !figure.reducedMotion;
  const state = { t: start ?? (autoplay && figure.reducedMotion ? to : from), wait: 0 };
  const play = playButton(figure, parent, () => {
    if (state.t >= to) state.t = from;
    state.wait = 0;
  });
  const input = slider(parent, {
    name,
    min: from,
    max: to,
    step: (to - from) / 1000,
    value: state.t,
    input: (value) => {
      figure.playing = false;
      state.t = value;
      figure.touched();
      figure.render();
    },
  });
  const out = readout(parent);
  state.tick = (dt) => {
    if (state.t < to) {
      state.t = Math.min(to, state.t + (dt * (to - from)) / seconds);
    } else if ((state.wait += dt) >= hold) {
      state.t = from; // a rest at the end, and again from the start
      state.wait = 0;
    }
  };
  state.set = (t) => {
    figure.playing = false;
    state.t = t;
    figure.touched();
    figure.render();
  };
  state.show = () => {
    input.value = String(state.t);
    out.textContent = format ? format(state.t) : `t = ${state.t.toFixed(2).replace('-', '−')}`;
    play.show();
  };
  return state;
}

export function checkbox(parent, text, checked, change) {
  const label = html('label', { className: 'dw-check' }, parent);
  const node = html('input', { type: 'checkbox', checked }, label);
  html('span', { textContent: text }, label);
  node.addEventListener('change', () => change(node.checked));
  return node;
}

/** A menu with its name in front; `options` are pairs of a value and a text. */
export function choice(parent, name, options, value, change) {
  const label = html('label', { className: 'dw-choice' }, parent);
  html('span', { className: 'dw-time-name', textContent: name }, label);
  const node = html('select', {}, label);
  for (const [optionValue, text] of options) html('option', { value: optionValue, textContent: text }, node);
  node.value = value;
  node.addEventListener('change', () => change(node.value));
  return node;
}

/** Lines of text under a drawing that say what it measures. Returns the function that sets them. */
export function notes(figure, count) {
  const list = html('div', { className: 'dw-notes' }, figure);
  const lines = Array.from({ length: count }, () => html('p', {}, list));
  return (i, text, state = '') => {
    lines[i].textContent = text;
    lines[i].className = state;
  };
}
