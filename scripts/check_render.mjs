#!/usr/bin/env node
// Judges a render by its pixels, not by what the engine says about itself.
// Usage: node scripts/check_render.mjs BEAUTY.png [--differs OTHER.png MIN_MEAN] [--matches OTHER.png MAX_MEAN]
import fs from "node:fs";
import zlib from "node:zlib";

export function readPng(file) {
  const b = fs.readFileSync(file);
  if (b.readUInt32BE(0) !== 0x89504e47) throw new Error(`${file} is not a PNG`);
  let p = 8, w = 0, h = 0, ch = 0;
  const idat = [];
  while (p < b.length) {
    const len = b.readUInt32BE(p), type = b.toString("latin1", p + 4, p + 8), d = b.subarray(p + 8, p + 8 + len);
    if (type === "IHDR") {
      w = d.readUInt32BE(0); h = d.readUInt32BE(4);
      ch = { 2: 3, 6: 4 }[d[9]];
      if (d[8] !== 8 || !ch || d[12] !== 0) throw new Error(`${file}: unsupported PNG format`);
    } else if (type === "IDAT") idat.push(d);
    p += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idat)), stride = w * ch, out = Buffer.alloc(stride * h);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    for (let x = 0; x < stride; x++) {
      const a = x >= ch ? out[y * stride + x - ch] : 0;
      const u = y ? out[(y - 1) * stride + x] : 0;
      const c = x >= ch && y ? out[(y - 1) * stride + x - ch] : 0;
      let q = 0;
      if (f === 1) q = a; else if (f === 2) q = u; else if (f === 3) q = (a + u) >> 1;
      else if (f === 4) { const t = a + u - c, pa = Math.abs(t - a), pb = Math.abs(t - u), pc = Math.abs(t - c); q = pa <= pb && pa <= pc ? a : pb <= pc ? u : c; }
      out[y * stride + x] = raw[y * (stride + 1) + 1 + x] + q;
    }
  }
  return { w, h, ch, px: out };
}

/** Mean absolute difference per colour channel, 0..255. */
export function meanDiff(a, b) {
  if (a.w !== b.w || a.h !== b.h) throw new Error("image sizes differ");
  let s = 0;
  for (let i = 0; i < a.w * a.h; i++) for (let k = 0; k < 3; k++) s += Math.abs(a.px[i * a.ch + k] - b.px[i * b.ch + k]);
  return s / (a.w * a.h * 3);
}

/** The same for the square of 32 x 32 pixels that differs most: a missing shadow is lost in the mean of a whole picture. */
export function worstTile(a, b) {
  if (a.w !== b.w || a.h !== b.h) throw new Error("image sizes differ");
  let most = 0;
  for (let y = 0; y < a.h; y += 32) for (let x = 0; x < a.w; x += 32) {
    const right = Math.min(x + 32, a.w), low = Math.min(y + 32, a.h);
    let s = 0;
    for (let v = y; v < low; v++) for (let u = x; u < right; u++) for (let k = 0; k < 3; k++) s += Math.abs(a.px[(v * a.w + u) * a.ch + k] - b.px[(v * b.w + u) * b.ch + k]);
    most = Math.max(most, s / ((right - x) * (low - y) * 3));
  }
  return most;
}

export function stats(im) {
  const lum = new Float32Array(im.w * im.h);
  for (let i = 0; i < lum.length; i++) lum[i] = 0.2126 * im.px[i * im.ch] + 0.7152 * im.px[i * im.ch + 1] + 0.0722 * im.px[i * im.ch + 2];
  const s = Float32Array.from(lum).sort(), at = (q) => s[Math.floor(q * (s.length - 1))];
  // Detail is measured on a 960-wide copy so the result does not depend on render resolution
  const k = Math.max(1, Math.round(im.w / 960)), w = Math.floor(im.w / k), h = Math.floor(im.h / k);
  let edge = 0;
  for (let y = 0; y < h; y++) {
    let prev = 0;
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) v += lum[(y * k + j) * im.w + x * k + i];
      v /= k * k;
      if (x) edge += Math.abs(v - prev);
      prev = v;
    }
  }
  return { dark: at(0.05), mid: at(0.5), bright: at(0.995), detail: edge / (w * h) };
}

if (process.argv[1] && import.meta.url.endsWith(process.argv[1].split("/").pop())) {
  const a = process.argv.slice(2), im = readPng(a[0]), st = stats(im), bad = [];
  if (!(st.mid > 12 && st.mid < 170)) bad.push(`exposure: middle brightness ${st.mid.toFixed(0)}`);
  if (st.bright - st.dark < 70) bad.push(`contrast: only ${(st.bright - st.dark).toFixed(0)} levels between dark and bright`);
  if (st.detail < 1.2) bad.push(`detail: ${st.detail.toFixed(2)}, surfaces look flat`);
  for (let i = 1; i < a.length; i += 3) {
    const d = meanDiff(im, readPng(a[i + 1])), lim = Number(a[i + 2]);
    if (a[i] === "--differs" && d < lim) bad.push(`expected a visible difference from ${a[i + 1]}, got ${d.toFixed(2)}`);
    else if (a[i] === "--matches" && d > lim) bad.push(`differs from ${a[i + 1]} by ${d.toFixed(2)}, limit ${lim}`);
    else if (a[i] !== "--differs" && a[i] !== "--matches") bad.push(`unknown option ${a[i]}`);
    st[a[i].slice(2)] = d;
  }
  console.log(JSON.stringify({ ok: bad.length === 0, file: a[0], ...st, problems: bad }));
  process.exit(bad.length ? 1 : 0);
}
