/**
 * The map of `TriangleWarp`, in plain JavaScript: the flow of a velocity field that is affine
 * on each triangle of a mesh of the unit square, followed from triangle to triangle. Functions
 * on numbers (float64), one point at a time, with no DOM.
 *
 * The mesh, the field and the map are those of `diffwarp.triangle` (`triangle_mesh`,
 * `triangle_velocity`, `triangle_flow`), and `tests/warp-core.test.mjs` compares them with the
 * library. How the moment of a crossing is found is not the library's: the library knows in
 * closed form when the distance to an edge turns around, and here the path is cut into pieces
 * much shorter than a triangle and the crossing is searched inside the piece where it happens.
 * Both find the same root, to rounding, away from paths that only graze an edge.
 *
 * Inside a triangle v(x) = u + A (x - r), and a point with velocity v moves in a time s by
 * P(s) v, with P(s) the integral of exp(w A) for w from 0 to s.
 */

/** The mesh of n0 x n1 rectangles, four triangles each around the centre of the rectangle. */
export function triangleMesh(n0, n1) {
  const corner = (i, j) => i * (n1 + 1) + j;
  const nCorners = (n0 + 1) * (n1 + 1);
  const vertices = new Float64Array(2 * (nCorners + n0 * n1));
  for (let i = 0; i <= n0; i++) {
    for (let j = 0; j <= n1; j++) vertices.set([i / n0, j / n1], 2 * corner(i, j));
  }
  const nTriangles = 4 * n0 * n1;
  const triangles = new Int32Array(3 * nTriangles);
  const neighbours = new Int32Array(3 * nTriangles);
  const slopes = new Float64Array(6 * nTriangles); // the gradient of each barycentric coordinate
  for (let i = 0; i < n0; i++) {
    for (let j = 0; j < n1; j++) {
      const centre = nCorners + i * n1 + j;
      // In float32, as the library has them (triangle.py computes the centres in that precision
      // even for a float64 mesh): 1e-8 away from the true centre, and the same map as the library
      vertices.set([Math.fround((i + 0.5) / n0), Math.fround((j + 0.5) / n1)], 2 * centre);
      const around = [corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)];
      const first = 4 * (i * n1 + j);
      // The triangle across the side of the rectangle: second coordinate low, first high, second high, first low
      const across = [j > 0 ? first - 2 : -1, i < n0 - 1 ? first + 4 * n1 + 3 : -1, j < n1 - 1 ? first + 4 : -1, i > 0 ? first - 4 * n1 + 1 : -1];
      for (let local = 0; local < 4; local++) {
        const t = first + local;
        triangles.set([around[local], around[(local + 1) % 4], centre], 3 * t);
        neighbours.set([first + ((local + 1) % 4), first + ((local + 3) % 4), across[local]], 3 * t);
      }
    }
  }
  for (let t = 0; t < nTriangles; t++) {
    const [p, q, r] = [0, 1, 2].map((k) => [vertices[2 * triangles[3 * t + k]], vertices[2 * triangles[3 * t + k] + 1]]);
    const area2 = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    slopes.set([(q[1] - r[1]) / area2, (r[0] - q[0]) / area2, (r[1] - p[1]) / area2, (p[0] - r[0]) / area2, (p[1] - q[1]) / area2, (q[0] - p[0]) / area2], 6 * t);
  }
  return { n0, n1, nVertices: nCorners + n0 * n1, nCorners, nTriangles, vertices, triangles, neighbours, slopes };
}

/** The triangle of a point of the unit square. */
export function triangleOf(x, mesh) {
  const { n0, n1 } = mesh;
  const s0 = x[0] * n0;
  const s1 = x[1] * n1;
  const i = Math.min(Math.max(Math.floor(s0), 0), n0 - 1);
  const j = Math.min(Math.max(Math.floor(s1), 0), n1 - 1);
  const [u, w] = [s0 - i, s1 - j];
  const below = w <= u;
  const anti = w <= 1 - u;
  return 4 * (i * n1 + j) + (below ? (anti ? 0 : 1) : anti ? 3 : 2);
}

/**
 * The field in a triangle: v(x) = u + A (x - r), with r the centre of its rectangle.
 * `velocities` holds the two components at every vertex of the mesh, one after another.
 */
function affine(t, velocities, mesh, sign) {
  const { triangles, slopes, vertices } = mesh;
  let [a00, a01, a10, a11] = [0, 0, 0, 0];
  for (let k = 0; k < 3; k++) {
    const vertex = triangles[3 * t + k];
    const [v0, v1] = [sign * velocities[2 * vertex], sign * velocities[2 * vertex + 1]];
    const [c0, c1] = [slopes[6 * t + 2 * k], slopes[6 * t + 2 * k + 1]];
    a00 += v0 * c0;
    a01 += v0 * c1;
    a10 += v1 * c0;
    a11 += v1 * c1;
  }
  const centre = triangles[3 * t + 2];
  return { a00, a01, a10, a11, u0: sign * velocities[2 * centre], u1: sign * velocities[2 * centre + 1], r0: vertices[2 * centre], r1: vertices[2 * centre + 1] };
}

/** `triangle_velocity`: the field at a point, [v0, v1]. */
export function triangleVelocity(x, velocities, mesh) {
  const f = affine(triangleOf(x, mesh), velocities, mesh, 1);
  const [d0, d1] = [x[0] - f.r0, x[1] - f.r1];
  return [f.u0 + f.a00 * d0 + f.a01 * d1, f.u1 + f.a10 * d0 + f.a11 * d1];
}

/**
 * How far a point moves in a time s inside a triangle where the field has the matrix A, if its
 * velocity now is v: P(s) v, by the series s (v + B v / 2 + B B v / 6 + ...) with B = s A, on
 * stretches of time short enough for the series to lose nothing.
 * @returns {number[]} [d0, d1]
 */
export function travel(f, v0, v1, s) {
  const size = Math.abs(s) * (Math.abs(f.a00) + Math.abs(f.a01) + Math.abs(f.a10) + Math.abs(f.a11));
  const pieces = Math.max(1, Math.ceil(size));
  const h = s / pieces;
  let [d0, d1] = [0, 0];
  for (let piece = 0; piece < pieces; piece++) {
    // The velocity where this piece starts: v + A d
    let w0 = v0 + f.a00 * d0 + f.a01 * d1;
    let w1 = v1 + f.a10 * d0 + f.a11 * d1;
    let [e0, e1] = [h * w0, h * w1];
    for (let k = 2; k < 40; k++) {
      [w0, w1] = [(h / k) * (f.a00 * w0 + f.a01 * w1), (h / k) * (f.a10 * w0 + f.a11 * w1)];
      e0 += h * w0;
      e1 += h * w1;
      if (Math.abs(w0) + Math.abs(w1) < 1e-18 * (Math.abs(e0 / h) + Math.abs(e1 / h))) break;
    }
    d0 += e0;
    d1 += e1;
  }
  return [d0, d1];
}

/**
 * `triangle_flow`: where a point is after a time t, and the log of the determinant of the
 * Jacobian of that map there. A negative t runs the flow backwards, which is its inverse.
 *
 * @param {number[]} point [x0, x1] in the unit square
 * @param {ArrayLike<number>} velocities the two components at every vertex of the mesh; the
 *   first must be zero on the sides where the first coordinate is 0 or 1, the second on the others
 * @param {object} mesh from `triangleMesh`
 * @param {Array<object>} [legs] if given, the trip is written here, one entry per triangle
 *   visited: the triangle, the times and the places at which the point enters and leaves it and
 *   what `legPoint` needs to draw the path in between
 * @returns {{ p: number[], logDet: number }}
 */
export function triangleFlow(point, velocities, mesh, t = 1, legs = null) {
  const sign = t < 0 ? -1 : 1;
  const total = Math.abs(t);
  const reach = 0.1 * Math.min(1 / mesh.n0, 1 / mesh.n1); // the longest piece of path between two looks at the edges
  let left = total;
  let [x0, x1] = point;
  let tri = triangleOf(point, mesh);
  let barred = -1; // the edge that the point has just come in through
  let logDet = 0;

  for (let visited = 0; visited < 20 * mesh.nTriangles && left > 0; visited++) {
    const f = affine(tri, velocities, mesh, sign);
    const [e0, e1] = [x0 - f.r0, x1 - f.r1];
    const v0 = f.u0 + f.a00 * e0 + f.a01 * e1;
    const v1 = f.u1 + f.a10 * e0 + f.a11 * e1;
    const c = mesh.slopes.subarray(6 * tri, 6 * tri + 6);
    const lambda = [c[0] * e0 + c[1] * e1, c[2] * e0 + c[3] * e1, 1 + c[4] * e0 + c[5] * e1];
    const edge = (k, d) => lambda[k] + c[2 * k] * d[0] + c[2 * k + 1] * d[1]; // barycentric coordinate k after moving by d
    let fastest = 0;
    for (let k = 0; k < 3; k++) {
      const vertex = mesh.triangles[3 * tri + k];
      fastest = Math.max(fastest, Math.hypot(velocities[2 * vertex], velocities[2 * vertex + 1]));
    }
    const look = fastest > 0 ? reach / fastest : Infinity;

    // Look ahead in short pieces for the first edge that the path goes through
    let exit = -1;
    let when = left;
    for (let from = 0; from < left && exit < 0; from += look) {
      const to = Math.min(left, from + look);
      const d = travel(f, v0, v1, to);
      for (let k = 0; k < 3; k++) {
        if (mesh.neighbours[3 * tri + k] < 0) continue; // a side of the square: nothing crosses it
        const g = edge(k, d);
        if (k === barred) {
          if (g > 1e-13) barred = -1; // well inside again: it may leave through that edge later
          continue;
        }
        if (g >= 0) continue;
        // The crossing is between `from` and `to`: Newton's method, kept inside the bracket
        let [lo, hi] = [from, to];
        let s = 0.5 * (lo + hi);
        for (let i = 0; i < 80; i++) {
          const ds = travel(f, v0, v1, s);
          const gs = edge(k, ds);
          if (gs === 0) break;
          if (gs > 0) lo = s;
          else hi = s;
          const slope = c[2 * k] * (v0 + f.a00 * ds[0] + f.a01 * ds[1]) + c[2 * k + 1] * (v1 + f.a10 * ds[0] + f.a11 * ds[1]);
          const newton = slope < 0 ? s - gs / slope : NaN;
          const next = newton > lo && newton < hi ? newton : 0.5 * (lo + hi);
          if (next === s || hi - lo <= 1e-16 * Math.max(1, hi)) break;
          s = next;
        }
        if (exit < 0 || s < when) [exit, when] = [k, s];
      }
    }

    const d = travel(f, v0, v1, when);
    legs?.push({ triangle: tri, t0: total - left, t1: total - left + when, x0: [x0, x1], x1: [x0 + d[0], x1 + d[1]], field: f, v: [v0, v1] });
    x0 += d[0];
    x1 += d[1];
    logDet += (f.a00 + f.a11) * when;
    left -= when;
    if (exit < 0) break;
    const next = mesh.neighbours[3 * tri + exit];
    barred = [0, 1, 2].find((k) => mesh.neighbours[3 * next + k] === tri);
    tri = next;
  }
  return { p: [x0, x1], logDet };
}

/** Where a point is a time s after entering a leg of its trip (see `legs` in `triangleFlow`). */
export function legPoint(leg, s) {
  const d = travel(leg.field, leg.v[0], leg.v[1], s);
  return [leg.x0[0] + d[0], leg.x0[1] + d[1]];
}
