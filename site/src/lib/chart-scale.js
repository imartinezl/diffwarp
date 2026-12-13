/**
 * What a chart of the Benchmarks pages needs that is not drawing: how a number is written, the
 * ticks of an axis, and which view of a chart a choice of its switches is. No DOM here, so that
 * the page (which sets the table of a chart when the site is built) and the tests use it too.
 *
 * A chart is one entry of `src/data/benchmarks.json`: see `scripts/build_benchmarks.py`.
 */

const SUPERSCRIPT = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const superscript = (whole) => [...String(whole)].map((c) => SUPERSCRIPT[c]).join('');

const PLAIN = (exponent) => exponent >= -3 && exponent <= 5;

/** 10 to a power, as it is written on an axis: 0.01 and 1,000 in full, or 10⁻¹² (`plain` false) where the digits would not fit. */
export function powerOfTen(exponent, plain = PLAIN(exponent)) {
  if (plain || exponent === 0 || exponent === 1) return (10 ** exponent).toLocaleString('en-US', { maximumFractionDigits: 3 });
  return '10' + superscript(exponent);
}

/** A whole number, a half going to the even one: 62.5 is 62, as in the saved outputs of the library, which Python rounded. */
function halfToEven(value) {
  const down = Math.floor(value);
  if (value - down !== 0.5) return Math.round(value);
  return down % 2 === 0 ? down : down + 1;
}

const withUnit = (text, unit) => (unit === '%' ? `${text}%` : unit ? `${text} ${unit}` : text);

/** A measured number with two or three digits: 0.32 ms, 39.1 ms, 1,206 MiB, 3.6 × 10⁻¹² px, 97%. */
export function formatValue(value, unit = '') {
  if (value == null || Number.isNaN(value)) return 'not measured';
  const size = Math.abs(value);
  let text;
  if (size === 0) text = '0';
  else if (unit === '%') text = String(halfToEven(value));
  else if (size < 1e-3 || size >= 1e7) {
    const [mantissa, exponent] = value.toExponential(1).split('e');
    text = `${Number(mantissa)} × 10${superscript(Number(exponent))}`;
  } else if (size >= 100) text = Math.round(value).toLocaleString('en-US');
  else if (size >= 1) text = String(Number(value.toPrecision(3)));
  else text = String(Number(value.toPrecision(2)));
  return withUnit(text, unit);
}

/** The ticks of an axis that starts at zero: round numbers, four to six of them, the last at or above `largest`. */
export function linearAxis(largest, fixed = null) {
  const top = fixed ?? largest;
  const rough = top / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough * 0.999);
  const count = fixed ? Math.round(top / step) : Math.ceil((top / step) * 0.999);
  const ticks = Array.from({ length: count + 1 }, (_, i) => Number((i * step).toPrecision(12)));
  return { min: 0, max: ticks[count], ticks, at: (value) => value / ticks[count] };
}

/** A logarithmic axis over whole powers of ten that holds `smallest` and `largest`, with at most seven ticks. */
export function logAxis(smallest, largest) {
  let low = Math.floor(Math.log10(smallest) + 1e-9);
  let high = Math.ceil(Math.log10(largest) - 1e-9);
  if (high === low) high += 1;
  const every = Math.ceil((high - low) / 6);
  low = high - Math.ceil((high - low) / every) * every;
  const ticks = [];
  for (let e = low; e <= high; e += every) ticks.push(e);
  return {
    min: 10 ** low,
    max: 10 ** high,
    ticks: ticks.map((e) => 10 ** e),
    exponents: ticks,
    at: (value) => (Math.log10(value) - low) / (high - low),
  };
}

export function tickLabel(axis, i, unit = '') {
  // One way of writing for the whole axis: in full only if every tick can be
  if (axis.exponents) return withUnit(powerOfTen(axis.exponents[i], axis.exponents.every(PLAIN)), unit);
  return withUnit(axis.ticks[i].toLocaleString('en-US'), unit);
}

/** What a view of a chart is drawn with: the chart's own unit, scale and largest value unless the view has its own. */
export function settings(spec, view) {
  return {
    unit: view.unit ?? spec.unit ?? '',
    scale: view.scale ?? spec.scale ?? 'linear',
    max: view.max ?? spec.max ?? null,
    axis: view.axis ?? '',
  };
}

/**
 * The axis of a view. Views with the same unit and scale share it, so that a switch between
 * them moves the marks and not the axis; a view that names its axis (`axis`) shares it only
 * with those of that name.
 */
export function axisOf(spec, view) {
  const mine = settings(spec, view);
  const numbers = [];
  for (const other of spec.views) {
    const theirs = settings(spec, other);
    if (theirs.unit !== mine.unit || theirs.scale !== mine.scale || theirs.max !== mine.max || theirs.axis !== mine.axis) continue;
    for (const values of other.values) for (const value of values) if (value != null && (mine.scale !== 'log' || value > 0)) numbers.push(value);
    if (other.reference) numbers.push(other.reference.value);
  }
  if (mine.scale === 'log') return logAxis(Math.min(...numbers), Math.max(...numbers));
  return linearAxis(Math.max(...numbers), mine.max);
}

/** The view that a choice of the switches shows: `choice[i]` is the option of switch i. */
export function viewOf(spec, choice) {
  return spec.views.find((view) => view.key.every((option, i) => option === choice[i]));
}

/** The name of a view, for the caption of its table: the chosen option of every switch. */
export function viewName(spec, view) {
  return spec.switches.map((item, i) => item.options[view.key[i]]).join(', ');
}

/** The series of a chart that a view has at least one number for. */
export function seriesOf(spec, view) {
  return spec.series.map((series, s) => ({ ...series, index: s })).filter((series) => view.values[series.index].some((value) => value != null));
}

/** The table of a view: a head and one row per row of the chart, or per position along its axis. */
export function tableOf(spec, view) {
  const { unit } = settings(spec, view);
  const series = seriesOf(spec, view);
  const names = spec.form === 'rows' ? spec.rows : spec.x.values.map((value) => `${value.toLocaleString('en-US')} ${spec.x.name}`);
  const corner = spec.form === 'rows' ? '' : spec.x.name;
  return {
    head: [corner, ...series.map((item) => item.name)],
    rows: names.map((name, i) => [name, ...series.map((item) => formatValue(view.values[item.index][i], spec.series.length === 1 ? '' : unit))]),
    reference: view.reference ? `${view.reference.name}: ${formatValue(view.reference.value, unit)}` : null,
  };
}
