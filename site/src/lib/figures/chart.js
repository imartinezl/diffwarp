/**
 * The charts of the Benchmarks pages. <dw-chart> draws one entry of `src/data/benchmarks.json`
 * (see `scripts/build_benchmarks.py`), which `components/Chart.astro` gives it in `data-spec`
 * and also sets as a table under it: nothing is read from a chart that the table does not say.
 *
 * Two forms. `rows`: a few numbers per named row, as bars from zero on a linear axis and as
 * marks on a logarithmic one, where the length of a bar would mean nothing. `lines`: a number
 * per series along an axis. A chart with switches has one view per choice of them, and the
 * marks move from a view to the next.
 */
import { Figure, clamp, ease, html, set, svg } from '../figure-kit.js';
import { axisOf, formatValue, seriesOf, settings, tickLabel, viewOf } from '../chart-scale.js';

const SHAPES = ['circle', 'square', 'diamond', 'up', 'down', 'plus', 'pentagon'];
const SECONDS = 0.45; // of the move from a view to the next
const LINE = 15; // height of a line of a row's name

/** The outline of a mark around the origin: a series is told by its shape as well as by its colour. */
function shapePath(shape, r = 4.5) {
  const ring = (count, radius, turn = -Math.PI / 2) =>
    'M' + Array.from({ length: count }, (_, i) => `${(radius * Math.cos(turn + (2 * Math.PI * i) / count)).toFixed(2)} ${(radius * Math.sin(turn + (2 * Math.PI * i) / count)).toFixed(2)}`).join('L') + 'Z';
  if (shape === 'square') return `M${-r * 0.9} ${-r * 0.9}h${r * 1.8}v${r * 1.8}h${-r * 1.8}Z`;
  if (shape === 'diamond') return ring(4, r * 1.25);
  if (shape === 'up') return ring(3, r * 1.3);
  if (shape === 'down') return ring(3, r * 1.3, Math.PI / 2);
  if (shape === 'pentagon') return ring(5, r * 1.15);
  if (shape === 'plus') {
    const a = r * 1.15;
    const b = r * 0.42;
    return `M${-b} ${-a}H${b}V${-b}H${a}V${b}H${b}V${a}H${-b}V${b}H${-a}V${-b}H${-b}Z`;
  }
  return `M${-r} 0a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
}

/** A bar from `x` to the right, `width` long: square at the baseline and round at the end that carries the number. */
function barPath(x, y, width, height) {
  const r = Math.min(4, width, height / 2);
  return `M${x} ${y}h${(width - r).toFixed(2)}a${r} ${r} 0 0 1 ${r} ${r}v${(height - 2 * r).toFixed(2)}a${r} ${r} 0 0 1 ${-r} ${r}H${x}Z`;
}

class Chart extends Figure {
  setup() {
    this.spec = JSON.parse(this.dataset.spec);
    this.choice = this.spec.switches.map(() => 0);
    this.classList.add('dw-chart');
    this.shown = new Map(); // where every mark is now, as a fraction of its axis
    this.marks = [];
    this.progress = this.reducedMotion ? 1 : 0;
    if (this.spec.switches.length) this.addSwitches();
    this.legendRow = html('div', { className: 'dw-legend dw-chart-legend' }, this);
    this.addStage(`${this.spec.title}. The numbers are in the table under the chart.`);
    this.ruler = svg('text', { class: 'dw-chart-row', 'aria-hidden': 'true', visibility: 'hidden' });
    this.tip = html('div', { className: 'dw-tip', hidden: true }, this.stage);
    this.tip.setAttribute('role', 'presentation');
    this.syncTables();
  }

  addSwitches() {
    const row = html('div', { className: 'dw-switches' }, this);
    this.options = this.spec.switches.map((item, i) => {
      const group = html('div', { className: 'dw-switch', role: 'group' }, row);
      group.setAttribute('aria-label', item.name);
      html('span', { className: 'dw-switch-name', textContent: item.name }, group);
      const buttons = html('span', { className: 'dw-switch-options' }, group);
      return item.options.map((text, option) => {
        const node = html('button', { type: 'button', className: 'dw-switch-option', textContent: text }, buttons);
        node.setAttribute('aria-pressed', String(option === 0));
        node.addEventListener('click', () => this.choose(i, option));
        return node;
      });
    });
  }

  choose(i, option) {
    if (this.choice[i] === option) return;
    this.choice[i] = option;
    this.options[i].forEach((node, o) => node.setAttribute('aria-pressed', String(o === option)));
    this.progress = this.reducedMotion ? 1 : 0;
    this.hideTip();
    this.syncTables();
    this.refresh();
    this.schedule();
  }

  /** Of the tables under the chart, one per view, only that of the view on show stays. */
  syncTables() {
    const key = this.choice.join('-');
    for (const table of this.closest('.dw-chart-block')?.querySelectorAll('[data-view]') ?? []) table.hidden = table.dataset.view !== key;
  }

  wantsFrames() {
    return this.progress < 1;
  }

  tick(dt) {
    this.progress = Math.min(1, this.progress + dt / SECONDS);
  }

  // -------------------------------------------------------------------------------------------
  // Shared by the two forms

  width(text, className = 'dw-chart-row') {
    this.ruler.setAttribute('class', className);
    this.ruler.textContent = text;
    return this.ruler.getComputedTextLength?.() ?? 0;
  }

  /** A name on one line if it fits in `room` pixels, and else on the two most even lines. */
  wrap(name, room, className = 'dw-chart-row') {
    const whole = this.width(name, className);
    const words = name.split(' ');
    if (whole <= room || words.length < 2) return { lines: [name], width: whole };
    let best = null;
    for (let cut = 1; cut < words.length; cut++) {
      const lines = [words.slice(0, cut).join(' '), words.slice(cut).join(' ')];
      const width = Math.max(...lines.map((line) => this.width(line, className)));
      if (!best || width < best.width) best = { lines, width };
    }
    return best;
  }

  /** What a reference line is and its value, as the text written next to it. */
  referenceText() {
    return `${this.view.reference.name}, ${formatValue(this.view.reference.value, this.cfg.unit)}`;
  }

  /** A mark of a series: `key` names it across views, `to` is its place on the axis from 0 to 1 and `place(f)` puts it at f. */
  mark(key, to, grows, place) {
    const from = this.shown.get(key) ?? (grows ? 0 : to);
    this.marks.push({ key, from, to, place });
  }

  key(series, parent) {
    const { form } = this.spec;
    const bars = form === 'rows' && this.cfg.scale !== 'log';
    const node = html('span', { className: `dw-key dw-chart-key dw-${series.color}`, textContent: series.name }, parent);
    const wide = form === 'lines' ? 24 : 14; // a stretch of line through the mark, for a chart of lines
    const icon = svg('svg', { viewBox: `0 0 ${wide} 12`, width: wide, height: 12, 'aria-hidden': 'true' });
    if (bars) svg('path', { class: 'dw-chart-bar', d: barPath(0, 2, 14, 8) }, icon);
    else {
      if (form === 'lines') svg('path', { class: 'dw-chart-line', d: 'M1 6H23' }, icon);
      svg('path', { class: 'dw-chart-mark', d: shapePath(SHAPES[series.index % SHAPES.length], 4), transform: `translate(${wide / 2} 6)` }, icon);
    }
    node.prepend(icon);
    return node;
  }

  layout(W) {
    const { spec } = this;
    this.view = viewOf(spec, this.choice);
    this.cfg = settings(spec, this.view);
    this.axis = axisOf(spec, this.view);
    this.series = seriesOf(spec, this.view);
    this.svg.textContent = '';
    this.svg.append(this.ruler);
    this.marks = [];
    this.legendRow.textContent = '';
    this.legendRow.hidden = this.series.length < 2;
    if (this.series.length > 1) for (const series of this.series) this.key(series, this.legendRow);
    return spec.form === 'rows' ? this.layoutRows(W) : this.layoutLines(W);
  }

  render() {
    const e = ease(this.progress);
    for (const mark of this.marks) {
      const f = mark.from + (mark.to - mark.from) * e;
      mark.place(f);
      this.shown.set(mark.key, f);
    }
  }

  /** The label of a tick, kept inside the drawing. */
  tickText(parent, text, x, y, W, anchor = 'middle') {
    const node = svg('text', { class: 'dw-chart-tick', y, 'text-anchor': anchor }, parent);
    node.textContent = text;
    const half = anchor === 'middle' ? this.width(text, 'dw-chart-tick') / 2 : 0;
    set(node, { x: anchor === 'middle' ? clamp(x, half + 1, W - half - 1) : x });
    return node;
  }

  // -------------------------------------------------------------------------------------------
  // Rows

  layoutRows(W) {
    const { spec, view, cfg, axis, series } = this;
    const narrow = W < 560;
    const bars = cfg.scale !== 'log';
    const thick = series.length <= 2 ? 12 : series.length === 3 ? 10 : 9;
    const marksHeight = bars ? series.length * thick + (series.length - 1) * 2 : 18;
    const short = (value) => formatValue(value, cfg.unit === '%' ? '%' : '');

    const names = spec.rows.map((name) => this.wrap(name, narrow ? W - 6 : Math.min(0.42 * W, 310)));
    const nameWidth = narrow ? 0 : Math.max(...names.map((name) => name.width));
    const valueRoom = bars ? Math.max(...view.values.flat().map((value) => (value == null ? 0 : this.width(short(value), 'dw-chart-value')))) + 10 : 12;
    const left = narrow ? 3 : nameWidth + 14;
    const right = W - valueRoom;
    const at = (value) => clamp(axis.at(value), 0, 1);
    const px = (f) => left + f * (right - left);

    const grid = svg('g', {}, this.svg);
    const bands = svg('g', {}, this.svg);
    const drawn = svg('g', {}, this.svg);
    const hits = svg('g', {}, this.svg);
    const top = view.reference ? 24 : 6;
    let y = top;
    spec.rows.forEach((name, r) => {
      const lines = names[r].lines;
      const nameHeight = lines.length * LINE;
      const height = narrow ? nameHeight + 4 + marksHeight : Math.max(nameHeight, marksHeight);
      const marksTop = narrow ? y + nameHeight + 4 : y + (height - marksHeight) / 2;
      const label = svg('text', { class: 'dw-chart-row', 'text-anchor': narrow ? 'start' : 'end' }, drawn);
      const baseline = narrow ? y + 11.5 : y + height / 2 - ((lines.length - 1) * LINE) / 2 + 4.5;
      lines.forEach((line, i) => (svg('tspan', { x: narrow ? 3 : nameWidth, y: baseline + i * LINE }, label).textContent = line));

      const band = svg('rect', { class: 'dw-chart-band', x: 0, y: y - 6, width: W, height: height + 12, rx: 6 }, bands);
      const values = series.map((item) => view.values[item.index][r]);
      if (!bars) {
        const middle = marksTop + marksHeight / 2;
        svg('path', { class: 'dw-chart-track', d: `M${left} ${middle}H${right}` }, drawn);
        const span = svg('path', { class: 'dw-chart-span' }, drawn);
        const ends = { low: 0, high: 0 };
        const real = values.filter((value) => value != null && value > 0);
        if (real.length > 1) {
          this.mark(`${r}:low`, at(Math.min(...real)), false, (f) => ((ends.low = f), span.setAttribute('d', `M${px(ends.low).toFixed(1)} ${middle}H${px(ends.high).toFixed(1)}`)));
          this.mark(`${r}:high`, at(Math.max(...real)), false, (f) => ((ends.high = f), span.setAttribute('d', `M${px(ends.low).toFixed(1)} ${middle}H${px(ends.high).toFixed(1)}`)));
        }
        series.forEach((item, s) => {
          if (values[s] == null || values[s] <= 0) return;
          const node = svg('path', { class: `dw-chart-mark dw-${item.color}`, d: shapePath(SHAPES[item.index % SHAPES.length]) }, drawn);
          this.mark(`${item.index}:${r}`, at(values[s]), false, (f) => node.setAttribute('transform', `translate(${px(f).toFixed(1)} ${middle})`));
        });
      } else {
        series.forEach((item, s) => {
          if (values[s] == null) return;
          const barTop = marksTop + s * (thick + 2);
          const node = svg('path', { class: `dw-chart-bar dw-${item.color}` }, drawn);
          const number = svg('text', { class: 'dw-chart-value', y: barTop + thick / 2 + 3.8 }, drawn);
          number.textContent = short(values[s]);
          this.mark(`${item.index}:${r}`, at(values[s]), true, (f) => {
            const width = values[s] > 0 ? Math.max(1.5, f * (right - left)) : 0;
            node.setAttribute('d', barPath(left, barTop, width, thick));
            number.setAttribute('x', (left + width + 5).toFixed(1));
          });
        });
      }

      const said = series.length === 1 ? formatValue(values[0], cfg.unit) : series.map((item, s) => `${item.name} ${formatValue(values[s], cfg.unit)}`).join('; ');
      const hit = svg('rect', { class: 'dw-chart-hit', x: 0, y: y - 6, width: W, height: height + 12, tabindex: 0, role: 'img', 'aria-label': `${name}: ${said}` }, hits);
      const show = (event) => {
        band.classList.add('dw-on');
        const box = this.stage.getBoundingClientRect();
        this.showTip(name, values, event?.clientX == null ? (left + right) / 2 : event.clientX - box.left, r === 0 ? y + height + 8 : y - 8, r === 0 ? 'below' : 'above', W);
      };
      const hide = () => {
        band.classList.remove('dw-on');
        this.hideTip();
      };
      hit.addEventListener('pointerenter', show);
      hit.addEventListener('pointermove', show);
      hit.addEventListener('pointerleave', () => document.activeElement !== hit && hide());
      hit.addEventListener('focus', () => show());
      hit.addEventListener('blur', hide);
      hit.addEventListener('keydown', (event) => event.key === 'Escape' && hide());
      y += height + (narrow ? 15 : 12);
    });

    const bottom = y - (narrow ? 9 : 6);
    axis.ticks.forEach((tick, i) => {
      const x = px(axis.at(tick));
      svg('path', { class: i === 0 && bars ? 'dw-chart-axis' : 'dw-chart-grid', d: `M${x.toFixed(1)} ${top - 4}V${bottom}` }, grid);
      this.tickText(grid, tickLabel(axis, i, cfg.unit), x, bottom + 16, W);
    });
    if (view.reference) {
      const x = px(at(view.reference.value));
      svg('path', { class: 'dw-chart-reference', d: `M${x.toFixed(1)} ${top - 6}V${bottom}` }, drawn);
      // The text starts at the line, or ends at it, on the side with more room; and it stays inside the figure
      const text = this.referenceText();
      const width = this.width(text, 'dw-chart-tick');
      const start = x < W / 2;
      const from = clamp(start ? x + 5 : x - 5 - width, 0, Math.max(0, W - width));
      svg('text', { class: 'dw-chart-tick dw-chart-reference-name', x: from, y: top - 11 }, drawn).textContent = text;
    }
    return bottom + 24;
  }

  // -------------------------------------------------------------------------------------------
  // Lines

  layoutLines(W) {
    const { spec, view, cfg, axis, series } = this;
    const narrow = W < 520;
    const xs = spec.x.values;
    const labels = axis.ticks.map((_, i) => tickLabel(axis, i, cfg.unit));
    const left = Math.max(...labels.map((label) => this.width(label, 'dw-chart-tick'))) + 10;
    const right = W - 10;
    const top = 12;
    const height = narrow ? 200 : 240;
    const bottom = top + height;
    const along = spec.x.scale === 'log' ? Math.log : (value) => value;
    const span = along(xs[xs.length - 1]) - along(xs[0]);
    const px = (i) => left + 16 + ((along(xs[i]) - along(xs[0])) / span) * (right - left - 32);
    const py = (f) => bottom - f * height;
    const at = (value) => clamp(axis.at(value), 0, 1);

    const grid = svg('g', {}, this.svg);
    axis.ticks.forEach((tick, i) => {
      const y = py(axis.at(tick));
      svg('path', { class: i === 0 && cfg.scale !== 'log' ? 'dw-chart-axis' : 'dw-chart-grid', d: `M${left} ${y.toFixed(1)}H${right}` }, grid);
      svg('text', { class: 'dw-chart-tick', x: left - 7, y: y + 4, 'text-anchor': 'end' }, grid).textContent = labels[i];
    });
    xs.forEach((value, i) => this.tickText(grid, value.toLocaleString('en-US'), px(i), bottom + 17, W));
    svg('text', { class: 'dw-chart-tick dw-chart-axis-name', x: (left + right) / 2, y: bottom + 36, 'text-anchor': 'middle' }, grid).textContent = spec.x.name;

    if (view.reference) {
      const y = py(at(view.reference.value));
      svg('path', { class: 'dw-chart-reference', d: `M${left} ${y.toFixed(1)}H${right}` }, this.svg);
      // Over the line, at its end; on two lines where one does not fit in the plot
      const { lines } = this.wrap(this.referenceText(), right - left - 4, 'dw-chart-tick');
      lines.forEach((line, i) => {
        const up = 6 + 14 * (lines.length - 1 - i);
        svg('text', { class: 'dw-chart-tick dw-chart-reference-name', x: right - 2, y: y - up, 'text-anchor': 'end' }, this.svg).textContent = line;
      });
    }

    const cross = svg('path', { class: 'dw-chart-cross', visibility: 'hidden' }, this.svg);
    for (const item of series) {
      const values = view.values[item.index];
      const points = values.map((value, i) => (value == null || (cfg.scale === 'log' && value <= 0) ? null : i)).filter((i) => i != null);
      const line = svg('path', { class: `dw-chart-line dw-${item.color}` }, this.svg);
      const heights = new Map();
      const draw = () => line.setAttribute('d', points.map((i, n) => `${n ? 'L' : 'M'}${px(i).toFixed(1)} ${py(heights.get(i) ?? 0).toFixed(1)}`).join(''));
      for (const i of points) {
        const node = svg('path', { class: `dw-chart-mark dw-${item.color}`, d: shapePath(SHAPES[item.index % SHAPES.length], 4) }, this.svg);
        this.mark(`${item.index}:${i}`, at(values[i]), false, (f) => {
          heights.set(i, f);
          node.setAttribute('transform', `translate(${px(i).toFixed(1)} ${py(f).toFixed(1)})`);
          if (i === points[points.length - 1]) draw();
        });
      }
    }

    // The readout: the pointer, or the arrow keys, choose a place along the axis
    const said = (i) => `${xs[i].toLocaleString('en-US')} ${spec.x.name}: ` + series.map((item) => `${item.name} ${formatValue(view.values[item.index][i], cfg.unit)}`).join('; ');
    const hit = svg('rect', { class: 'dw-chart-hit', x: left, y: top - 8, width: right - left, height: height + 30, tabindex: 0, role: 'slider' }, this.svg);
    set(hit, { 'aria-label': `Readout along the axis: ${spec.x.name}`, 'aria-valuemin': 0, 'aria-valuemax': xs.length - 1, 'aria-orientation': 'horizontal' });
    let index = xs.length - 1;
    const show = (i) => {
      index = clamp(i, 0, xs.length - 1);
      set(cross, { d: `M${px(index).toFixed(1)} ${top - 4}V${bottom}`, visibility: 'visible' });
      set(hit, { 'aria-valuenow': index, 'aria-valuetext': said(index) });
      const title = `${xs[index].toLocaleString('en-US')} ${spec.x.name}`;
      this.showTip(title, series.map((item) => view.values[item.index][index]), px(index), top + 2, 'beside', W);
    };
    const hide = () => {
      cross.setAttribute('visibility', 'hidden');
      this.hideTip();
    };
    const nearest = (event) => {
      const x = event.clientX - this.stage.getBoundingClientRect().left;
      return xs.reduce((best, _, i) => (Math.abs(px(i) - x) < Math.abs(px(best) - x) ? i : best), 0);
    };
    set(hit, { 'aria-valuenow': index, 'aria-valuetext': said(index) });
    hit.addEventListener('pointerenter', (event) => show(nearest(event)));
    hit.addEventListener('pointermove', (event) => show(nearest(event)));
    hit.addEventListener('pointerleave', () => document.activeElement !== hit && hide());
    hit.addEventListener('focus', () => show(index));
    hit.addEventListener('blur', hide);
    hit.addEventListener('keydown', (event) => {
      const to = { ArrowRight: index + 1, ArrowUp: index + 1, ArrowLeft: index - 1, ArrowDown: index - 1, Home: 0, End: xs.length - 1 }[event.key];
      if (event.key === 'Escape') hide();
      if (to == null) return;
      event.preventDefault();
      show(to);
    });
    return bottom + 44;
  }

  // -------------------------------------------------------------------------------------------
  // The readout of a row, or of a place along the axis

  showTip(title, values, x, y, where, W) {
    const { tip, series, cfg } = this;
    tip.textContent = '';
    html('p', { className: 'dw-tip-title', textContent: title }, tip);
    series.forEach((item, s) => {
      const line = html('p', { className: 'dw-tip-line' }, tip);
      if (series.length > 1) {
        this.key(item, line).classList.add('dw-tip-name');
        html('strong', { textContent: formatValue(values[s], cfg.unit) }, line);
      } else html('strong', { textContent: formatValue(values[s], cfg.unit === '' && this.spec.series.length === 1 ? '' : cfg.unit) }, line);
    });
    tip.hidden = false;
    const width = tip.offsetWidth;
    const height = tip.offsetHeight;
    let left = x - width / 2;
    let top = where === 'above' ? y - height : y;
    if (where === 'beside') left = x + 12 + width > W ? x - 12 - width : x + 12;
    tip.style.left = `${clamp(left, 0, Math.max(0, W - width)).toFixed(0)}px`;
    tip.style.top = `${top.toFixed(0)}px`;
  }

  hideTip() {
    this.tip.hidden = true;
  }
}

customElements.define('dw-chart', Chart);
