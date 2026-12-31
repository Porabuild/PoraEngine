#!/usr/bin/env node
// The window of a new game on Windows, used as a player does: it shows the picture, real keys and the mouse play the
// game, another size works, and closing it ends the game. Needs a desktop, out/pora.exe and the shaders.
// Usage: node scripts/test_window.mjs [folder to keep the pictures in]
import assert from "node:assert/strict";
import { execFileSync, spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { meanDiff, readPng } from "./check_render.mjs";
import { ROOT, env, makeGame } from "./new_game.mjs";

if (process.platform !== "win32") { console.log("SKIPPED: this window is the one of Windows"); process.exit(0); }
const tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pora-window-"))), keep = path.resolve(process.argv[2] || tmp);
fs.mkdirSync(keep, { recursive: true });

/** Starts the game in a window, does `acts` with it, and returns what it printed and the state it left. */
async function play(dir, name, acts) {
  const session = path.join(tmp, `${name}.json`);
  execFileSync(path.join(dir, "out", "game.exe"), ["run", "--script", "wait", "--save", session], { cwd: tmp, env, stdio: "pipe" });
  fs.mkdirSync(path.join(dir, "out", "live"), { recursive: true }); // a window saves only with the lock that lies here
  const child = spawn(path.join(dir, "out", "game.exe"), ["play", "--size", "640x360", "--session", session, "--rays", "off"], { cwd: dir, env });
  let out = "", err = "";
  child.stdout.on("data", (d) => { out += d; });
  child.stderr.on("data", (d) => { err += d; });
  const ended = new Promise((r) => child.on("exit", r));
  const did = spawnSync("powershell", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path.join(ROOT, "scripts", "window_acts.ps1"), String(child.pid), ...acts], { encoding: "utf8", timeout: 90_000 });
  const late = setTimeout(() => child.kill(), 10_000);
  const code = await ended;
  clearTimeout(late);
  assert.equal(did.status, 0, `${name}: ${did.stdout}${did.stderr}; the game: ${out}${err}`);
  assert.equal(err, "", name); // with PORA_DX12_DEBUG=1 Windows checks every call
  assert.equal(code, 0, `${name}: closing the window did not end the game: ${out}`);
  return { said: JSON.parse(out), left: JSON.parse(fs.readFileSync(session, "utf8")).state, acts: did.stdout };
}

try {
  const flat = path.join(tmp, "platformer"), shown = path.join(keep, "window.png"), large = path.join(keep, "window_large.png"), drawn = path.join(tmp, "drawn.png");
  makeGame(flat, "platformer");
  // D is held for a moment, then Space is only tapped; the window gets another size and is closed with its button
  const run = await play(flat, "platformer", [`picture:${shown}`, "hold:0x20:500", "tap:0x39", "wait:700", "size:800x450", "wait:300", `picture:${large}`, "close"]);
  assert.ok(run.left.x > 4 && run.left.jumps === 1, `keys did not play the game: ${JSON.stringify(run.left)}`);
  assert.deepEqual([run.said.width, run.said.height], [800, 450], "the game did not follow the size of its window");
  assert.ok(run.said.frames > 30, `only ${run.said.frames} pictures`);
  // What the screen shows is what the game draws
  spawnSync(path.join(flat, "out", "game.exe"), ["render", drawn, "--script", "wait*30", "--size", "640x360", "--rays", "off"], { cwd: tmp, env });
  const [a, b] = [readPng(shown), readPng(drawn)];
  assert.deepEqual([a.w, a.h], [640, 360], "the picture in the window has another size than asked for");
  assert.ok(meanDiff(a, b) < 1.5, `the window shows something else than the game draws (${meanDiff(a, b).toFixed(1)} levels)`);
  assert.deepEqual([readPng(large).w, readPng(large).h], [800, 450]);

  // The mute key, whose number is that of D but for one bit, looking around and shooting; Escape ends it
  const fps = path.join(tmp, "fps");
  makeGame(fps, "fps");
  const begin = JSON.parse(execFileSync(path.join(fps, "out", "game.exe"), ["run", "--script", "wait"], { env, encoding: "utf8" })).state;
  const first = await play(fps, "fps", ["hold:0x120:500", "wait:300", "click", "wait:200", "mouse:120:0", "wait:200", "click", "wait:200", "tap:0x01"]);
  const { x, z } = first.left.world.bodies.find((b) => b.id === first.left.hero).pos, { pos: from } = begin.world.bodies.find((b) => b.id === begin.hero);
  assert.ok(Math.hypot(x - from.x, z - from.z) < 0.3, `the mute key moves the player from ${from.x}, ${from.z} to ${x}, ${z}`);
  assert.ok(first.left.yaw !== 0, "the mouse does not turn the player");
  assert.ok(first.left.shots >= 1, "a click does not shoot");
  console.log(`ok: a window shows the game, keys, mouse, another size and closing work (${run.said.frames} pictures on ${run.said.gpu})`);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
