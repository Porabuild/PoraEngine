#!/usr/bin/env node
// New games must look the same on every system. `draw` makes each starter, each example and the world of
// `look_probe.blood` into a project and draws them; `compare` holds two such folders against each other.
// Usage: node scripts/game_pictures.mjs draw FOLDER [GAME]   (needs out/pora and the shaders)
//        node scripts/game_pictures.mjs compare FOLDER FOLDER
//        node scripts/game_pictures.mjs against FOLDER GAME   (draws one of them and compares it)
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { meanDiff, readPng } from "./check_render.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), ".."), EXE = process.platform === "win32" ? ".exe" : "";
const GAMES = {
  platformer: ["wait", "wait*30 D*28 D+Space D*45"],
  fps: ["wait", "W*20 mouse:4,-2*4 MouseLeft wait*12"],
  action: ["wait", "wait*330 S*20 wait*40 MouseLeft*2 wait*26"],
  "acorn-moon": ["wait*60"],
  "dead-orbit": ["wait*60"],
  look: ["wait", "Space", "F", "R", "E", "Q", "T"],
};

async function make(tmp, kind, folder) {
  const dir = path.join(tmp, kind), env = { ...process.env };
  delete env.PORA_SHADER_DIR;
  execFileSync(path.join(ROOT, "out", `pora${EXE}`), ["new", dir, "--kind", kind === "look" ? "action" : kind], { env, stdio: "pipe" });
  if (kind === "look") {
    fs.copyFileSync(path.join(ROOT, "scripts", "look_probe.blood"), path.join(dir, "game", "game.blood"));
    for (const other of ["powers.blood", "place.blood"]) fs.rmSync(path.join(dir, "game", other));
  }
  const built = spawnSync("blood", ["build", "game.main", "--dev", "-o", `out/game${EXE}`], { cwd: dir, env, encoding: "utf8" });
  assert.equal(built.status, 0, `${kind}: ${built.stdout}${built.stderr}${built.error ?? ""}`);
  GAMES[kind].forEach((script, i) => {
    const file = path.join(folder, `${kind}_${i}.png`), r = spawnSync(path.join(dir, "out", `game${EXE}`), ["render", file, "--script", script, "--size", "640x360", "--rays", "off"], { cwd: tmp, env, encoding: "utf8", timeout: 120_000 });
    assert.ok(r.status === 0 && JSON.parse(r.stdout).ok, `${kind} ${script}: ${r.status} ${r.stdout}${r.stderr}`);
    // PORA_DX12_DEBUG=1 lets Windows check every call
    assert.equal(r.stderr, "", `${kind} ${script}`);
    const { gpu, gpu_us, lighting } = JSON.parse(r.stdout);
    console.log(`${kind}_${i}: ${lighting}, ${gpu_us} us on ${gpu}`);
  });
}

async function draw(kinds, folder) {
  const tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pora-pictures-")));
  fs.mkdirSync(folder, { recursive: true });
  try { for (const kind of kinds) await make(tmp, kind, folder); } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
}

function compare(kinds, a, b) {
  const wrong = [];
  let most = 0, count = 0;
  for (const kind of kinds) GAMES[kind].forEach((_, i) => {
    const name = `${kind}_${i}.png`, off = meanDiff(readPng(path.join(a, name)), readPng(path.join(b, name)));
    most = Math.max(most, off);
    count++;
    // As far as the browser may be from the Mac in `test_new_game.mjs`
    if (!(off < 1)) wrong.push(`${name} is ${off.toFixed(2)} levels off`);
  });
  assert.deepEqual(wrong, [], "the same game looks different");
  console.log(`ok: ${count} pictures of new games are the same, ${most.toFixed(2)} levels off at most`);
}

const [what, a, b] = process.argv.slice(2), all = Object.keys(GAMES);
if (what === "draw" && a && (!b || GAMES[b])) await draw(b ? [b] : all, path.resolve(a));
else if (what === "compare" && a && b) compare(all, a, b);
else if (what === "against" && a && GAMES[b]) {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "pora-against-"));
  try { await draw([b], folder); compare([b], folder, a); } finally { fs.rmSync(folder, { recursive: true, force: true }); }
} else { console.error("usage: game_pictures.mjs draw FOLDER [GAME] | compare FOLDER FOLDER | against FOLDER GAME"); process.exit(2); }
