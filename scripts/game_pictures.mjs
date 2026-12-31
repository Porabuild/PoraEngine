#!/usr/bin/env node
// New games must look the same on every system. `draw` makes each starter, each example and the world of
// `look_probe.blood` into a project and draws them; `compare` holds two such folders against each other.
// Usage: node scripts/game_pictures.mjs draw FOLDER [GAME]   (needs out/pora and the shaders)
//        node scripts/game_pictures.mjs compare FOLDER FOLDER
//        node scripts/game_pictures.mjs against FOLDER GAME   (draws one of them and compares it)
//        node scripts/game_pictures.mjs card [GAME]   (Windows: the graphics card against the processor of the same computer.
//        CI has no graphics card, so only this sees what the compiler in a driver does to a shader)
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { meanDiff, readPng, worstTile } from "./check_render.mjs";
import { env, makeGame } from "./new_game.mjs";

const GAMES = {
  platformer: ["wait", "wait*30 D*28 D+Space D*45"],
  fps: ["wait", "W*20 mouse:4,-2*4 MouseLeft wait*12"],
  action: ["wait", "wait*330 S*20 wait*40 MouseLeft*2 wait*26"],
  "acorn-moon": ["wait*60"],
  "dead-orbit": ["wait*60"],
  look: ["wait", "Space", "F", "R", "E", "Q", "T"],
};

/** Draws every picture of `kind` with its program `game`. Returns the name of what drew them. */
function render(game, tmp, kind, folder, more = {}) {
  let by = "";
  GAMES[kind].forEach((script, i) => {
    const file = path.join(folder, `${kind}_${i}.png`), r = spawnSync(game, ["render", file, "--script", script, "--size", "640x360", "--rays", "off"], { cwd: tmp, env: { ...env, ...more }, encoding: "utf8", timeout: 120_000 });
    assert.ok(r.status === 0 && JSON.parse(r.stdout).ok, `${kind} ${script}: ${r.status} ${r.stdout}${r.stderr}`);
    // PORA_DX12_DEBUG=1 lets Windows check every call
    assert.equal(r.stderr, "", `${kind} ${script}`);
    const { gpu, gpu_us, lighting } = JSON.parse(r.stdout);
    console.log(`${kind}_${i}: ${lighting}, ${gpu_us} us on ${gpu}`);
    by = gpu;
  });
  return by;
}

function draw(kinds, folder) {
  const tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pora-pictures-")));
  fs.mkdirSync(folder, { recursive: true });
  try { for (const kind of kinds) render(makeGame(path.join(tmp, kind), kind), tmp, kind, folder); } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
}

function card(kinds) {
  if (process.platform !== "win32") { console.log("SKIPPED: only Windows can draw with the processor instead"); return; }
  const tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pora-card-"))), [drawn, right] = ["card", "processor"].map((n) => path.join(tmp, "pictures", n));
  for (const folder of [drawn, right]) fs.mkdirSync(folder, { recursive: true });
  try {
    for (const kind of kinds) {
      const game = makeGame(path.join(tmp, kind), kind);
      if (/WARP/.test(render(game, tmp, kind, drawn))) { console.log("SKIPPED: this computer has no graphics card to check"); return; }
      assert.match(render(game, tmp, kind, right, { PORA_DX12_WARP: "1" }), /WARP/, "the processor was asked to draw");
    }
    compare(kinds, right, drawn);
  } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
}

function compare(kinds, a, b) {
  const wrong = [];
  let most = 0, worst = 0, count = 0;
  for (const kind of kinds) GAMES[kind].forEach((_, i) => {
    const name = `${kind}_${i}.png`, pair = [readPng(path.join(a, name)), readPng(path.join(b, name))];
    const off = meanDiff(...pair), tile = worstTile(...pair);
    most = Math.max(most, off);
    worst = Math.max(worst, tile);
    count++;
    // As far as the browser may be from the Mac in `test_new_game.mjs`
    if (!(off < 1)) wrong.push(`${name} is ${off.toFixed(2)} levels off`);
    // Healthy pictures reach 2.6, where stars twinkle; without the shadow of a character it is 12.7
    else if (!(tile < 5)) wrong.push(`a part of ${name} is ${tile.toFixed(1)} levels off`);
  });
  assert.deepEqual(wrong, [], "the same game looks different");
  console.log(`ok: ${count} pictures of new games are the same, ${most.toFixed(2)} levels off at most, ${worst.toFixed(1)} in one part`);
}

const [what, a, b] = process.argv.slice(2), all = Object.keys(GAMES);
if (what === "draw" && a && (!b || GAMES[b])) draw(b ? [b] : all, path.resolve(a));
else if (what === "compare" && a && b) compare(all, a, b);
else if (what === "card" && (!a || GAMES[a])) card(a ? [a] : all);
else if (what === "against" && a && GAMES[b]) {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "pora-against-"));
  try { draw([b], folder); compare([b], folder, a); } finally { fs.rmSync(folder, { recursive: true, force: true }); }
} else { console.error("usage: game_pictures.mjs draw FOLDER [GAME] | compare FOLDER FOLDER | against FOLDER GAME | card [GAME]"); process.exit(2); }
