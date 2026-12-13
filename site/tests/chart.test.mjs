/**
 * The charts of the Benchmarks pages: how a number and an axis are written, and that the
 * data of every chart (src/data/benchmarks.json, made by scripts/build_benchmarks.py) is
 * whole and is drawn by a page. Run with `npm test`.
 */
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { test } from 'node:test';

import { axisOf, formatValue, linearAxis, logAxis, powerOfTen, seriesOf, settings, tableOf, tickLabel, viewName, viewOf } from '../src/lib/chart-scale.js';

const { charts } = JSON.parse(readFileSync(new URL('../src/data/benchmarks.json', import.meta.url), 'utf8'));
const pages = new URL('../src/content/docs/benchmarks/', import.meta.url);

test('a number is written with two or three digits and its unit', () => {
  assert.equal(formatValue(0.319101, 'ms'), '0.32 ms');
  assert.equal(formatValue(39.0903, 'ms'), '39.1 ms');
  assert.equal(formatValue(1.12177, 'ms'), '1.12 ms');
  assert.equal(formatValue(1206.4, 'MiB'), '1,206 MiB');
  assert.equal(formatValue(3.6e-12, 'px'), '3.6 × 10⁻¹² px');
  assert.equal(formatValue(0.0069015), '0.0069');
  assert.equal(formatValue(0, 'px'), '0 px');
  assert.equal(formatValue(null, 'ms'), 'not measured');
});

test('a percentage with a half goes to the even number, as in the saved outputs', () => {
  assert.equal(formatValue(62.5, '%'), '62%');
  assert.equal(formatValue(12.5, '%'), '12%');
  assert.equal(formatValue(97.5, '%'), '98%');
  assert.equal(formatValue(96.875, '%'), '97%');
  assert.equal(formatValue(100, '%'), '100%');
});

test('a linear axis starts at zero and ends on a round number at or above the largest', () => {
  for (const largest of [0.8, 1, 7.63, 97, 100, 433.5, 1206]) {
    const axis = linearAxis(largest);
    assert.equal(axis.ticks[0], 0);
    assert.ok(axis.max >= largest, `${largest}: the axis ends at ${axis.max}`);
    assert.ok(axis.ticks.length >= 4 && axis.ticks.length <= 7, `${largest}: ${axis.ticks.length} ticks`);
    assert.ok(Math.abs(axis.at(axis.max) - 1) < 1e-12);
  }
  assert.deepEqual(linearAxis(100, 100).ticks, [0, 25, 50, 75, 100]);
  assert.deepEqual(linearAxis(0.8, 1).ticks, [0, 0.25, 0.5, 0.75, 1]);
});

test('a logarithmic axis has whole powers of ten, at most seven, and holds its numbers', () => {
  for (const [smallest, largest] of [[0.3, 600], [4.7e-13, 6.2], [1e-4, 1e-2], [5, 5], [0.11, 9000]]) {
    const axis = logAxis(smallest, largest);
    assert.ok(axis.ticks.length >= 2 && axis.ticks.length <= 7, `${smallest}..${largest}: ${axis.ticks.length} ticks`);
    assert.ok(axis.min <= smallest * (1 + 1e-9) && axis.max >= largest * (1 - 1e-9));
    assert.ok(axis.at(smallest) >= -1e-9 && axis.at(largest) <= 1 + 1e-9);
    for (const e of axis.exponents) assert.ok(Number.isInteger(e));
  }
});

test('the ticks of one axis are written in one way', () => {
  assert.equal(powerOfTen(-2), '0.01');
  assert.equal(powerOfTen(3), '1,000');
  assert.equal(powerOfTen(-12), '10⁻¹²');
  const short = logAxis(0.3, 600);
  assert.deepEqual(short.ticks.map((_, i) => tickLabel(short, i, 'ms')), ['0.1 ms', '1 ms', '10 ms', '100 ms', '1,000 ms']);
  const long = logAxis(4.7e-13, 6.2);
  const labels = long.ticks.map((_, i) => tickLabel(long, i, 'px'));
  assert.ok(labels.every((label) => /^(10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+|1|10) px$/.test(label)), labels.join(' | '));
});

test('every chart is whole: a view for every choice of its switches, a number or a gap for every mark', () => {
  const names = Object.keys(charts);
  assert.ok(names.length >= 16);
  for (const name of names) {
    const spec = charts[name];
    const say = (text) => `${name}: ${text}`;
    assert.ok(['rows', 'lines'].includes(spec.form), say('form'));
    assert.ok(spec.title && spec.subtitle, say('title and subtitle'));
    assert.ok(spec.source.length > 0 && spec.source.every((file) => file.startsWith('benchmarks/results/')), say('source'));
    assert.ok(spec.series.length >= 1 && spec.series.length <= 8, say('one to eight series'));
    for (const series of spec.series) assert.match(series.color, /^(c[1-8]|o[1-3])$/, say(`colour of ${series.name}`));
    assert.equal(new Set(spec.series.map((series) => series.color)).size, spec.series.length, say('one colour per series'));
    const along = spec.form === 'rows' ? spec.rows.length : spec.x.values.length;
    assert.ok(along >= 2, say('rows or places along the axis'));

    const choices = spec.switches.reduce((all, item) => all.flatMap((choice) => item.options.map((_, option) => [...choice, option])), [[]]);
    assert.equal(spec.views.length, choices.length, say('one view per choice'));
    for (const choice of choices) {
      const view = viewOf(spec, choice);
      assert.ok(view, say(`no view for the choice ${choice}`));
      const where = say(`view "${viewName(spec, view)}"`);
      assert.equal(view.values.length, spec.series.length, where);
      const { scale } = settings(spec, view);
      for (const values of view.values) {
        assert.equal(values.length, along, where);
        for (const value of values) assert.ok(value === null || (Number.isFinite(value) && value >= 0 && (scale !== 'log' || value > 0)), `${where}: ${value}`);
      }
      assert.ok(seriesOf(spec, view).length >= 1, `${where}: no series has a number`);

      // Every number is inside the axis that draws it
      const axis = axisOf(spec, view);
      for (const values of view.values) for (const value of values) if (value !== null) assert.ok(axis.at(value) >= -1e-9 && axis.at(value) <= 1 + 1e-9, `${where}: ${value} is off its axis`);

      const table = tableOf(spec, view);
      assert.equal(table.rows.length, along, where);
      for (const row of table.rows) assert.equal(row.length, table.head.length, where);
    }
  }
});

test('every chart is drawn by a page, and every page draws charts that exist', () => {
  const used = new Set();
  for (const file of readdirSync(pages)) {
    const text = readFileSync(new URL(file, pages), 'utf8');
    for (const [, name] of text.matchAll(/<Chart\s+name="([^"]+)"/g)) {
      assert.ok(charts[name], `${file} draws "${name}", which is not in benchmarks.json`);
      assert.ok(!used.has(name), `"${name}" is drawn twice`);
      used.add(name);
    }
  }
  for (const name of Object.keys(charts)) assert.ok(used.has(name), `no page draws "${name}"`);
});
