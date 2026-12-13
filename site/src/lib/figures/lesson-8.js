/**
 * Lesson 8, "Two and three dimensions": maps of a square.
 *
 * <dw-box-warp> deforms a grid with the map of `BoxWarp`, from velocities that the reader sets
 * at the vertices. <dw-box-stages> shows how that map is made, one coordinate at a time, next to
 * the flow of the whole field. <dw-triangle-flow> follows points from triangle to triangle, as
 * `TriangleWarp` does. The first two share the field.
 */
import { boxFlow, boxFlowReference, splitSchedule, axisFlow } from '../box-core.js';
import { Figure, button, choice, clamp, clock, controls, handle, legend, notes, set, shared, svg } from '../figure-kit.js';
import { SquarePanel, gridLines } from '../plane-panel.js';
import { legPoint, triangleFlow, triangleMesh } from '../triangle-core.js';
import { linspace } from '../warp-core.js';

const minus = (text) => text.replace(/-/g, '−');
const small = (v) => (v === 0 ? '0' : minus(v.toExponential(1)));

/** The square of a figure, as large as the width allows, and where the room beside it starts. */
function placeSquare(W, largest = 380) {
  const pad = W < 480 ? 14 : 22;
  const size = Math.min(largest, W - 2 * pad);
  return { pad, size, left: Math.round((W - size) / 2) };
}

// ---------------------------------------------------------------------------------------------
// The field of the two figures of BoxWarp: both components at the vertices of 4 x 4 cells, set
// at the nine inner ones and zero on the sides

const CELLS = 4;
const INNER = [1, 2, 3].flatMap((i) => [1, 2, 3].map((j) => [i, j]));
const FASTEST = 0.2;

function emptyFields() {
  return [0, 1].map(() => Array.from({ length: CELLS + 1 }, () => new Float64Array(CELLS + 1)));
}

/** A turn around the centre, with a push to the right in the middle. */
function startFields() {
  const fields = emptyFields();
  for (const [i, j] of INNER) {
    const [x, y] = [i / CELLS - 0.5, j / CELLS - 0.5];
    fields[0][i][j] = -0.5 * y + (j === 2 ? 0.07 : 0);
    fields[1][i][j] = 0.5 * x;
  }
  return fields;
}

function randomFields() {
  const fields = emptyFields();
  const waves = Array.from({ length: 6 }, () => 2 * Math.random() - 1);
  let top = 0;
  for (const [i, j] of INNER) {
    const [x, y] = [i / CELLS, j / CELLS];
    fields[0][i][j] = waves[0] * Math.cos(Math.PI * y) + waves[1] * Math.sin(2 * Math.PI * x) + 0.6 * waves[2];
    fields[1][i][j] = waves[3] * Math.cos(Math.PI * x) + waves[4] * Math.sin(2 * Math.PI * y) + 0.6 * waves[5];
    top = Math.max(top, Math.abs(fields[0][i][j]), Math.abs(fields[1][i][j]));
  }
  for (const [i, j] of INNER) {
    fields[0][i][j] *= (0.8 * FASTEST) / top;
    fields[1][i][j] *= (0.8 * FASTEST) / top;
  }
  return fields;
}

const copyFields = (fields) => fields.map((U) => U.map((row) => Float64Array.from(row)));

/** A figure with the field of BoxWarp: the figures of the page have one field between them. */
class BoxFigure extends Figure {
  useFields(root, panel, { drag }) {
    this.panel = panel;
    this.store = shared('lesson-8-box', startFields());
    this.store.watch(this, () => this.render());
    this.cells = panel.path('dw-cell');
    this.mesh = panel.path('dw-mesh');
    this.arrows = panel.path(drag ? 'dw-flow-arrow' : 'dw-flow-arrow dw-faint');
    this.handles = !drag
      ? []
      : INNER.map(([i, j]) =>
          handle(this, root, {
            label: `Velocity at the vertex (${i / CELLS}, ${j / CELLS})`,
            cursor: 'move',
            hint: i === 2 && j === 2,
            dot: 5.5,
            hit: 16,
            move: (px, py) => {
              const [x, y] = panel.point(px, py);
              this.setVelocity(i, j, x - i / CELLS, y - j / CELLS);
            },
            step: (dx, dy) => this.setVelocity(i, j, this.fields[0][i][j] + 0.01 * dx, this.fields[1][i][j] + 0.01 * dy),
          }),
        );
  }

  get fields() {
    return this.store.get();
  }

  setVelocity(i, j, v0, v1) {
    const fields = copyFields(this.fields);
    fields[0][i][j] = clamp(v0, -FASTEST, FASTEST);
    fields[1][i][j] = clamp(v1, -FASTEST, FASTEST);
    this.setFields(fields);
  }

  setFields(fields) {
    this.store.set(fields, this);
    this.touched();
    this.render();
  }

  fieldButtons(parent) {
    button(parent, 'New field', () => this.setFields(randomFields()));
    button(parent, 'Reset', () => this.setFields(startFields()));
  }

  /** The cells of the field, and an arrow at each inner vertex: where a point there would be after a time of 1 at that velocity. */
  renderField() {
    const { panel, fields } = this;
    const lines = gridLines(CELLS + 1, 2);
    set(this.cells, { d: lines.map((line) => panel.through(line)).join('') });
    let arrows = '';
    INNER.forEach(([i, j], k) => {
      const from = [i / CELLS, j / CELLS];
      const to = [from[0] + fields[0][i][j], from[1] + fields[1][i][j]];
      arrows += panel.arrow(from, to);
      if (this.handles[k]) {
        const [x, y] = panel.at(to);
        set(this.handles[k], { transform: `translate(${x.toFixed(1)} ${y.toFixed(1)})`, 'aria-valuetext': `${fields[0][i][j].toFixed(2)}, ${fields[1][i][j].toFixed(2)}` });
      }
    });
    set(this.arrows, { d: arrows });
  }
}

// ---------------------------------------------------------------------------------------------

const BOX_STEPS = 2;
const FINE = gridLines(13, 41);
const LATTICE = linspace(0.04, 0.96, 9);

class BoxWarpFigure extends BoxFigure {
  setup() {
    legend(this, [
      ['', 'a grid, carried by the map'],
      ['dw-key-arrow', 'the velocity at a vertex: drag its dot'],
    ]);
    const root = this.addStage('A grid of the square deformed by the map of BoxWarp');
    this.useFields(root, new SquarePanel(root), { drag: true });
    const row = controls(this);
    this.clock = clock(this, row, { from: -1, to: 1, seconds: 5, start: 1 });
    this.fieldButtons(row);
    this.note = notes(this, 2);
  }

  layout(W) {
    const { size, left } = placeSquare(W);
    this.panel.layout({ left, top: 8, size });
    return size + 16;
  }

  tick(dt) {
    this.clock.tick(dt);
  }

  render() {
    const { panel, fields } = this;
    const t = this.clock.t;
    const map = (p) => boxFlow(p, fields, t, BOX_STEPS);
    set(this.mesh, { d: FINE.map((line) => panel.through(line.map((p) => map(p).p))).join('') });
    this.renderField();
    this.clock.show();
    let [low, high, apart] = [Infinity, 0, 0];
    for (const x of LATTICE) {
      for (const y of LATTICE) {
        const there = map([x, y]);
        const back = boxFlow(there.p, fields, -t, BOX_STEPS).p;
        low = Math.min(low, Math.exp(there.logDet));
        high = Math.max(high, Math.exp(there.logDet));
        apart = Math.max(apart, Math.abs(back[0] - x), Math.abs(back[1] - y));
      }
    }
    this.note(0, `A small square around a point comes out with between ${low.toFixed(2)} and ${high.toFixed(2)} times its area. Never zero or less: the map does not fold.`, 'good');
    this.note(1, `Sent there and back, the points of a 9 × 9 lattice return within ${small(apart)} of where they started.`, 'good');
  }
}

// ---------------------------------------------------------------------------------------------

const TRACERS = [0.22, 0.5, 0.78].flatMap((x) => [0.22, 0.5, 0.78].map((y) => [x, y]));
const AXES = ['left and right', 'up and down'];
const TRIP_TIME = 3; // three times that of a map, so that the paths are long enough to see
const share = (fraction) => (fraction === 1 ? 'the whole' : fraction === 0.5 ? 'half the' : `1/${Math.round(1 / fraction)} of the`);

/** Where the sub-steps of the map take a point, one after another, and its path along the flow of the whole field. */
function tripOf(start, fields, nSteps) {
  const corners = [];
  boxFlow(start, fields, TRIP_TIME, nSteps, corners);
  const flow = [start];
  for (let i = 0; i < 60; i++) flow.push(boxFlowReference(flow.at(-1), fields, TRIP_TIME / 60, 10)); // 600 small steps in all
  return { corners, flow };
}

class BoxStages extends BoxFigure {
  setup() {
    legend(this, [
      ['', 'the map: one coordinate at a time'],
      ['dw-key-orig', 'the flow of the whole field'],
    ]);
    const root = this.addStage('The map of BoxWarp, made of moves along one coordinate, next to the flow of the field');
    this.useFields(root, new SquarePanel(root), { drag: false });
    this.flows = TRACERS.map(() => this.panel.path('dw-orig'));
    this.stairs = TRACERS.map(() => this.panel.path('dw-warped dw-thin'));
    this.dots = TRACERS.map(() => svg('circle', { class: 'dw-particle', r: 4 }, root));
    this.nSteps = 1;
    const row = controls(this);
    this.clock = clock(this, row, { from: 0, to: 1, seconds: 6, hold: 1.4, start: 1, name: 'progress', format: (t) => `${Math.round(100 * t)} %` });
    choice(row, 'Steps', [1, 2, 4, 8].map((n) => [String(n), `n_steps = ${n}`]), '1', (value) => ((this.nSteps = Number(value)), this.touched(), this.render()));
    this.note = notes(this, 2);
  }

  layout(W) {
    const { size, left } = placeSquare(W);
    this.panel.layout({ left, top: 8, size });
    return size + 16;
  }

  tick(dt) {
    this.clock.tick(dt);
  }

  render() {
    const { panel, fields, nSteps } = this;
    const schedule = splitSchedule(2, nSteps);
    // How much of the schedule is done: whole sub-steps, and a part of the one under way
    const done = this.clock.t * schedule.length;
    const whole = Math.min(schedule.length, Math.floor(done));
    const part = done - whole;
    if (this.made?.fields !== fields || this.made.nSteps !== nSteps) this.made = { fields, nSteps, trips: TRACERS.map((start) => tripOf(start, fields, nSteps)) };
    let apart = 0;
    TRACERS.forEach((start, k) => {
      const { corners, flow } = this.made.trips[k];
      const [end, reference] = [corners.at(-1), flow.at(-1)];
      set(this.flows[k], { d: panel.through(flow) });
      apart = Math.max(apart, Math.hypot(end[0] - reference[0], end[1] - reference[1]));
      // The path so far: straight pieces, since each sub-step moves one coordinate
      const path = [start, ...corners.slice(0, whole)];
      let now = path.at(-1);
      if (whole < schedule.length && part > 0) {
        const [axis, fraction] = schedule[whole];
        now = [now[0], now[1]];
        now[axis] = axisFlow(now, fields[axis], axis, TRIP_TIME * fraction * part).y;
        path.push(now);
      }
      set(this.stairs[k], { d: panel.through(path) });
      const [x, y] = panel.at(now);
      set(this.dots[k], { cx: x.toFixed(1), cy: y.toFixed(1) });
    });
    this.renderField();
    set(this.mesh, { d: '' });
    this.clock.show();
    if (whole >= schedule.length) this.note(0, `All ${schedule.length} moves are done.`);
    else {
      const [axis, fraction] = schedule[whole];
      this.note(0, `Move ${whole + 1} of ${schedule.length}: the points go ${AXES[axis]} only, for ${share(fraction)} time.`);
    }
    this.note(1, `With ${nSteps === 1 ? 'one step' : `${nSteps} steps`} the map ends at most ${small(apart)} from where the flow of the whole field takes these nine points.`);
  }
}

// ---------------------------------------------------------------------------------------------

const MESH = triangleMesh(3, 3);
const END_TIME = 1.5;
const START_WAVES = [0.07, 0.22, 0, 0, -0.22, 0.05];
const PARTICLES = linspace(0.1, 0.9, 5);

/** A smooth field at the vertices of the mesh, with no component across the sides of the square. */
function meshField(waves) {
  const velocities = new Float64Array(2 * MESH.nVertices);
  for (let k = 0; k < MESH.nVertices; k++) {
    const [x, y] = [MESH.vertices[2 * k], MESH.vertices[2 * k + 1]];
    const [inX, inY] = [x > 0 && x < 1, y > 0 && y < 1];
    velocities[2 * k] = inX ? Math.sin(Math.PI * x) * (waves[0] + waves[1] * Math.cos(Math.PI * y) + waves[2] * Math.cos(2 * Math.PI * y)) : 0;
    velocities[2 * k + 1] = inY ? Math.sin(Math.PI * y) * (waves[3] + waves[4] * Math.cos(Math.PI * x) + waves[5] * Math.cos(2 * Math.PI * x)) : 0;
  }
  return velocities;
}

/** The path of a trip up to a time t, as points of the square, and where each crossing was. */
function pathOf(legs, t) {
  const points = [legs[0].x0];
  const crossings = [];
  for (const leg of legs) {
    if (leg.t0 >= t) break;
    const until = Math.min(t, leg.t1) - leg.t0;
    for (let i = 1; i <= 8; i++) points.push(legPoint(leg, (until * i) / 8));
    if (leg.t1 <= t && leg !== legs.at(-1)) crossings.push(leg.x1);
  }
  return { points, crossings, end: points.at(-1) };
}

class TriangleFlowFigure extends Figure {
  setup() {
    legend(this, [
      ['dw-key-bundle', 'points carried by the field'],
      ['', 'the point that you drag, with a mark at each edge it crosses'],
    ]);
    const root = this.addStage('Points of the square followed from triangle to triangle along a field');
    this.panel = new SquarePanel(root);
    this.edges = this.panel.path('dw-cell');
    this.field = this.panel.path('dw-flow-arrow dw-faint');
    this.trails = this.panel.path('dw-path');
    this.path = this.panel.path('dw-warped');
    this.marks = this.panel.path('dw-crossing');
    this.dots = Array.from({ length: PARTICLES.length ** 2 }, () => svg('circle', { class: 'dw-particle dw-small', r: 2.5 }, root));
    this.dot = svg('circle', { class: 'dw-mark', r: 5 }, root);
    this.start = [0.3, 0.62];
    this.waves = START_WAVES;
    this.handle = handle(this, root, {
      label: 'Where the point starts',
      cursor: 'move',
      hint: true,
      move: (px, py) => this.setStart(this.panel.point(px, py)),
      step: (dx, dy) => this.setStart([this.start[0] + 0.01 * dx, this.start[1] + 0.01 * dy]),
    });
    const row = controls(this);
    this.clock = clock(this, row, { from: 0, to: END_TIME, seconds: 6, hold: 1.2, autoplay: true });
    button(row, 'New field', () => this.setWaves(Array.from({ length: 6 }, (_, k) => (k % 3 === 0 ? 0.08 : 0.22) * (2 * Math.random() - 1))));
    button(row, 'Reset', () => this.setWaves(START_WAVES));
    this.note = notes(this, 3);
    this.follow();
  }

  setStart([x, y]) {
    this.start = [clamp(x, 0.01, 0.99), clamp(y, 0.01, 0.99)];
    this.trip = null;
    this.render();
  }

  setWaves(waves) {
    this.waves = waves;
    this.touched();
    this.follow();
    this.render();
  }

  /** The trips of the lattice of points along the field, for the whole time of the figure. */
  follow() {
    this.velocities = meshField(this.waves);
    this.trips = Array.from(PARTICLES).flatMap((x) =>
      Array.from(PARTICLES, (y) => {
        const legs = [];
        triangleFlow([x, y], this.velocities, MESH, END_TIME, legs);
        return legs;
      }),
    );
    this.trip = null;
  }

  layout(W) {
    const { size, left } = placeSquare(W);
    this.panel.layout({ left, top: 8, size });
    return size + 16;
  }

  tick(dt) {
    this.clock.tick(dt);
  }

  render() {
    const { panel, velocities, start } = this;
    const t = this.clock.t;
    let edges = '';
    for (let k = 0; k < MESH.nTriangles; k++) {
      const corners = [0, 1, 2].map((v) => [MESH.vertices[2 * MESH.triangles[3 * k + v]], MESH.vertices[2 * MESH.triangles[3 * k + v] + 1]]);
      edges += `${panel.through(corners)}Z`;
    }
    set(this.edges, { d: edges });
    let arrows = '';
    for (let k = 0; k < MESH.nVertices; k++) {
      const from = [MESH.vertices[2 * k], MESH.vertices[2 * k + 1]];
      arrows += panel.arrow(from, [from[0] + 0.35 * velocities[2 * k], from[1] + 0.35 * velocities[2 * k + 1]]);
    }
    set(this.field, { d: arrows });

    let trails = '';
    this.trips.forEach((legs, k) => {
      const { points, end } = pathOf(legs, t);
      trails += panel.through(points);
      const [x, y] = panel.at(end);
      set(this.dots[k], { cx: x.toFixed(1), cy: y.toFixed(1) });
    });
    set(this.trails, { d: trails });

    if (!this.trip) {
      const legs = [];
      const there = triangleFlow(start, velocities, MESH, END_TIME, legs);
      const back = triangleFlow(there.p, velocities, MESH, -END_TIME).p;
      this.trip = { legs, apart: Math.hypot(back[0] - start[0], back[1] - start[1]) };
    }
    const { points, crossings, end } = pathOf(this.trip.legs, t);
    set(this.path, { d: panel.through(points) });
    set(this.marks, { d: crossings.map((p) => panel.at(p)).map(([x, y]) => `M${(x - 4).toFixed(1)} ${y.toFixed(1)}h8M${x.toFixed(1)} ${(y - 4).toFixed(1)}v8`).join('') });
    const [x, y] = panel.at(end);
    set(this.dot, { cx: x.toFixed(1), cy: y.toFixed(1) });
    const [hx, hy] = panel.at(start);
    set(this.handle, { transform: `translate(${hx.toFixed(1)} ${hy.toFixed(1)})`, 'aria-valuetext': `${start[0].toFixed(2)}, ${start[1].toFixed(2)}` });
    this.clock.show();

    const area = Math.exp(triangleFlow(start, velocities, MESH, t).logDet);
    const visited = crossings.length + 1;
    this.note(0, `After a time of ${t.toFixed(2)} the point has been in ${visited} ${visited === 1 ? 'triangle' : 'triangles'}, with one formula in each.`);
    this.note(1, `A small patch around it now has ${area.toFixed(2)} times its area: from the divergence of each triangle and the time spent in it.`);
    this.note(2, `Run backwards from the end of its trip, it returns within ${small(this.trip.apart)} of its start.`, 'good');
  }
}

customElements.define('dw-box-warp', BoxWarpFigure);
customElements.define('dw-box-stages', BoxStages);
customElements.define('dw-triangle-flow', TriangleFlowFigure);
