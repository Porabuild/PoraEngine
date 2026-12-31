// The right light in the closed rooms of `look_probe.blood`: a path tracer that shares nothing with the engine.
// Follows every bounce until next to nothing is left of it. Light is in the unit of the picture before its gamma.
const box = (x, y, z, w, h, d, color = [0.7, 0.7, 0.7]) => ({ lo: [x - w / 2, y - h / 2, z - d / 2], hi: [x + w / 2, y + h / 2, z + d / 2], color });
const RED = [0.7, 0.05, 0.05];

export const ROOMS = {
  lamp: {
    boxes: [
      box(0, -0.1, 0, 6.4, 0.2, 6.4), box(0, 4.1, 0, 6.4, 0.2, 6.4), box(0, 2, -3.1, 6.4, 4, 0.2), box(0, 2, 3.1, 6.4, 4, 0.2),
      box(-3.1, 2, 0, 0.2, 4, 6.4, RED), box(3.1, 2, 0, 0.2, 4, 6.4), box(0, 2, 0, 1.6, 0.05, 1.6),
    ],
    lamp: { at: [0, 1.6, 0], radius: 12, strength: 20 },
  },
  glow: {
    boxes: [
      box(0, -0.1, 0, 6.4, 0.2, 6.4), box(0, 4.1, 0, 6.4, 0.2, 6.4), box(0, 2, -3.1, 6.4, 4, 0.2), box(0, 2, 3.1, 6.4, 4, 0.2),
      box(-3.1, 2, 0, 0.2, 4, 6.4), box(3.1, 2, 0, 0.2, 4, 6.4),
    ],
    // `color_intensity` of a lamp is that of a point; this one is a ball that shines everywhere on its surface
    glow: { at: [1, 1, 0], radius: 0.15, strength: 40 },
  },
  sun: {
    boxes: [
      box(0, -0.1, 0, 6.4, 0.2, 6.4), box(-3.1, 2, 0, 0.2, 4, 6.4, RED), box(3.1, 2, 0, 0.2, 4, 6.4),
      ...[-1, 1].flatMap((s) => [box(0, 2, 3.1 * s, 6.4, 4, 0.2), box(2.1 * s, 4.1, 0, 2.2, 0.2, 6.4), box(0, 4.1, 2.1 * s, 2, 0.2, 2.2)]),
    ],
    sun: { to: [0.55, 1, 0], strength: 20 },
  },
};

function meet(boxes, p, d) {
  let best = null, far = Infinity;
  for (const b of boxes) {
    let near = -Infinity, end = Infinity, axis = 0;
    for (let a = 0; a < 3; a++) {
      if (Math.abs(d[a]) < 1e-12) { if (p[a] < b.lo[a] || p[a] > b.hi[a]) { near = Infinity; } continue; }
      let t0 = (b.lo[a] - p[a]) / d[a], t1 = (b.hi[a] - p[a]) / d[a];
      if (t0 > t1) [t0, t1] = [t1, t0];
      if (t0 > near) { near = t0; axis = a; }
      if (t1 < end) end = t1;
    }
    if (near <= end && near > 1e-6 && near < far) { far = near; best = { b, axis }; }
  }
  if (!best) return null;
  const n = [0, 0, 0];
  n[best.axis] = -Math.sign(d[best.axis]);
  return { far, n, color: best.b.color, p: p.map((v, a) => v + d[a] * far + n[a] * 1e-5) };
}

/** Light that a white surface gets straight from the lamp or the sun. */
function direct(room, p, n) {
  if (room.glow) {
    const { at, radius, strength } = room.glow, to = at.map((v, a) => v - p[a]), d2 = to.reduce((s, v) => s + v * v, 0);
    return Math.max(to.reduce((s, v, a) => s + v * n[a], 0), 0) / Math.sqrt(d2) * strength * radius * radius / d2;
  }
  if (room.lamp) {
    const { at, radius, strength } = room.lamp, to = at.map((v, a) => v - p[a]), d2 = to.reduce((s, v) => s + v * v, 0), far = Math.sqrt(d2);
    const d = to.map((v) => v / far), facing = d.reduce((s, v, a) => s + v * n[a], 0), win = 1 - d2 / (radius * radius);
    if (facing <= 0 || win <= 0) return 0;
    const h = meet(room.boxes, p, d);
    return h && h.far < far ? 0 : strength * win * win * facing / (Math.PI * (d2 + 0.55));
  }
  const { to, strength } = room.sun, long = Math.hypot(...to), d = to.map((v) => v / long), facing = d.reduce((s, v, a) => s + v * n[a], 0);
  return facing <= 0 || meet(room.boxes, p, d) ? 0 : strength * facing / Math.PI;
}

/** Color of the surface at `p` with the outside `n`. `bounces` 0 is only the light that comes straight. */
export function reference(room, p, n, color, { paths = 60000, bounces = 40 } = {}) {
  let seed = 12345;
  const chance = () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let v = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    v = (v + Math.imul(v ^ (v >>> 7), 61 | v)) ^ v;
    return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
  };
  const start = p.map((v, a) => v + n[a] * 1e-5), sum = Array(3).fill(direct(room, start, n));
  for (let i = 0; i < paths; i++) {
    let at = start, side = n;
    const left = [1, 1, 1];
    for (let b = 0; b < bounces; b++) {
      // Even over a ball that rests on the surface: what light does on a matt one
      // and the first ray of each path is spread evenly, because most of the light depends on it
      const up = 1 - 2 * (b ? chance() : (i * 0.7548776662466927 + 0.5) % 1), turn = 2 * Math.PI * (b ? chance() : (i * 0.5698402909980532 + 0.5) % 1), flat = Math.sqrt(1 - up * up);
      let d = [flat * Math.cos(turn) + side[0], up + side[1], flat * Math.sin(turn) + side[2]];
      const long = Math.hypot(...d);
      if (long < 1e-6) break;
      d = d.map((v) => v / long);
      const h = meet(room.boxes, at, d);
      if (!h) break;
      const light = direct(room, h.p, h.n);
      for (let c = 0; c < 3; c++) { left[c] *= h.color[c]; sum[c] += light * left[c] / paths; }
      if (Math.max(...left) < 0.002) break;
      at = h.p; side = h.n;
    }
  }
  return sum.map((v, c) => v * color[c]);
}

const W = [0.7, 0.7, 0.7], DOWN = [0, -1, 0], FRONT = [0, 0, 1];
/** Places to measure at. In the first two rooms no lamp and no sun reaches them directly, as [place, outside, color]. */
export const PLACES = {
  glow: [[[-2, 4, -1], DOWN, W], [[2, 4, -1], DOWN, W], [[-2, 3, -3], FRONT, W], [[0, 2, -3], FRONT, W], [[2, 3, -3], FRONT, W], [[-3, 2, -1.5], [1, 0, 0], W], [[3, 2.5, -1.5], [-1, 0, 0], W], [[-1, 0, -2], [0, 1, 0], W]],
  lamp: [[[-2, 4, -1], DOWN, W], [[2, 4, -1], DOWN, W], [[0, 4, -2], DOWN, W], [[-2, 3.4, -3], FRONT, W], [[0, 3.4, -3], FRONT, W], [[2, 3.4, -3], FRONT, W], [[-2.4, 3.8, -3], FRONT, W], [[3, 3.4, -1.5], [-1, 0, 0], W], [[-3, 3.4, -1.5], [1, 0, 0], RED]],
  sun: [[[-2, 4, -1.6], DOWN, W], [[0, 4, -2], DOWN, W], [[2, 4, -1.6], DOWN, W], [[-2, 3, -3], FRONT, W], [[0, 3, -3], FRONT, W], [[2, 3, -3], FRONT, W], [[-1, 1.2, -3], FRONT, W], [[1.5, 1.2, -3], FRONT, W], [[3, 3, -1.5], [-1, 0, 0], W], [[1, 0, -2], [0, 1, 0], W]],
};
