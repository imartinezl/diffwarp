/**
 * The glossary as the pages use it: its entries are read from the page of the glossary, and
 * the words of a text are found whole. Run with `npm test`.
 */
import assert from 'node:assert/strict';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { test } from 'node:test';

import { FORMS, anchor, entries, find } from '../src/lib/glossary.js';

const page = readFileSync(new URL('../src/content/docs/about/glossary.md', import.meta.url), 'utf8');
const list = entries(page);
const found = (text) => find(text, list).map((hit) => `${text.slice(hit.start, hit.end)}>${list[hit.entry].word}`);

test('every heading of the glossary is an entry with a text', () => {
  const headings = page.split('\n').filter((line) => line.startsWith('## ')).map((line) => line.slice(3).trim());
  assert.ok(headings.length >= 20);
  assert.deepEqual(list.map((entry) => entry.word), headings);
  for (const entry of list) {
    assert.ok(entry.text.length > 20, `${entry.word}: no text`);
    assert.ok(!/[`*\[\]]/.test(entry.text), `${entry.word}: Markdown marks left in "${entry.text}"`);
    assert.ok(/[.:]$/.test(entry.text), `${entry.word}: the text is cut`);
  }
});

test('the entries are in alphabetical order', () => {
  const words = list.map((entry) => entry.word.toLowerCase());
  assert.deepEqual(words, [...words].sort());
});

test('the forms belong to entries of the page, and none to two of them', () => {
  const words = new Set(list.map((entry) => entry.word));
  for (const word of Object.keys(FORMS)) assert.ok(words.has(word), `"${word}" has forms and is not in the glossary`);
  const owner = new Map();
  for (const entry of list) {
    assert.ok(entry.forms.length > 0);
    for (const form of entry.forms) {
      const key = form.toLowerCase();
      assert.ok(!owner.has(key), `"${form}" is a form of ${owner.get(key)} and of ${entry.word}`);
      owner.set(key, entry.word);
    }
  }
});

test('the anchors are those of the built page', () => {
  assert.equal(anchor('Closed form'), 'closed-form');
  assert.equal(anchor('Derivative of a warp'), 'derivative-of-a-warp');
  assert.equal(new Set(list.map((entry) => entry.id)).size, list.length);
  // Against the page as Astro built it, where there is a build of the glossary as it is now
  const built = new URL('../dist/about/glossary/index.html', import.meta.url);
  const source = new URL('../src/content/docs/about/glossary.md', import.meta.url);
  if (!existsSync(built) || statSync(built).mtimeMs < statSync(source).mtimeMs) return;
  const html = readFileSync(built, 'utf8');
  for (const entry of list) assert.ok(html.includes(`id="${entry.id}"`), `the built glossary has no heading with id "${entry.id}"`);
});

test('a word is found whole, in any of its forms, the longest first', () => {
  assert.deepEqual(found('The flow of a velocity field.'), ['flow>Flow', 'velocity field>Velocity field']);
  assert.deepEqual(found('Its vertices and cells.'), ['vertices>Vertex', 'cells>Cell']);
  assert.deepEqual(found('A closed-form flow has a closed form.'), ['closed-form>Closed form', 'flow>Flow', 'closed form>Closed form']);
  assert.deepEqual(found('Continuous piecewise-affine fields, CPA for short.'), ['Continuous piecewise-affine>CPA', 'CPA>CPA']);
  assert.deepEqual(found('The Jacobian determinant, or the determinant.'), ['Jacobian determinant>Jacobian determinant', 'determinant>Jacobian determinant']);
});

test('a word inside another one is not found', () => {
  assert.deepEqual(found('diffwarp and CPAWarp, time-warping, subcell, overflow, non-periodic'), []);
  assert.deepEqual(found('warped warping'), []);
});
