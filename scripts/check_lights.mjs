#!/usr/bin/env node
// Every light in a level must light the scene, however many there are. Renders one level with and without a light and
// judges the pixels. A light the engine only counts, or one that changes when an unrelated light is added, fails.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { readPng, meanDiff } from "./check_render.mjs";

const dir = "out/check_lights", bad = [];
fs.mkdirSync(dir, { recursive: true });
const level = { version: 1, biome: "sunken_mire", seed: 77, hero_spawn: [20, -14], initial_enemies: 0 };
const blue = (x, z) => ({ pos: [x, 2.5, z], color: [0.15, 0.35, 1], intensity: 60, radius: 14 });
const far = (n) => Array.from({ length: n }, (_, i) => ({ pos: [-40 - i, 2, 40], color: [1, 1, 1], intensity: 40, radius: 3 }));
function shot(name, lights) {
  const file = `${dir}/${name}`;
  fs.writeFileSync(`${file}.json`, JSON.stringify({ ...level, lights }));
  const r = JSON.parse(execFileSync("./out/pora", ["render", "--level", `${file}.json`, "--out", `${file}.png`, "--width", "960", "--height", "540", "--ticks", "2"], { encoding: "utf8" }));
  if (!r.ok) throw new Error(`${name}: ${r.error}`);
  return readPng(`${file}.png`);
}
/** Mean change of [red, green, blue] from a to b. */
const change = (a, b) => [0, 1, 2].map((k) => {
  let s = 0;
  for (let i = 0; i < a.w * a.h; i++) s += b.px[i * b.ch + k] - a.px[i * a.ch + k];
  return s / (a.w * a.h);
});

const none = shot("none", []), left = shot("left", [blue(18, -11)]), right = shot("right", [blue(24, -11)]);
const crowd = shot("crowd", [...far(40), blue(18, -11)]);
const add = change(none, left);
if (!(add[2] > 4 && add[2] > add[0] * 2)) bad.push(`a blue light changed the picture by ${add.map((v) => v.toFixed(1))} (red, green, blue)`);
if (meanDiff(left, right) < 1.5) bad.push("moving the light changed nothing");
const noise = meanDiff(none, shot("none_again", [])), drift = meanDiff(left, crowd);
if (drift > noise + 0.5) bad.push(`40 lights out of view changed the picture by ${drift.toFixed(2)} (same scene twice: ${noise.toFixed(2)})`);
console.log(JSON.stringify({ ok: !bad.length, blue_light_adds: add.map((v) => +v.toFixed(2)), moved: +meanDiff(left, right).toFixed(2), unrelated_lights: +drift.toFixed(2), noise: +noise.toFixed(2), problems: bad }));
process.exit(bad.length ? 1 : 0);
