#!/usr/bin/env node
// Works on a new game the way an agent does over MCP, while a second program (the user's window, drawn but not shown)
// has the same game open: play, look, change the state, change the code.
// Usage: node scripts/test_live_game.mjs   (needs out/pora and shaders; macOS)
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

if (process.platform !== "darwin") { console.log("live game: skipped, new games open windows only on macOS so far"); process.exit(0); }
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pora-live-")));
const dir = path.join(tmp, "my_game"), code = path.join(dir, "game", "game.blood");
const env = { ...process.env };
delete env.PORA_SHADER_DIR;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let server = null, view = null;

function connect() {
  server = spawn("./out/game", ["mcp"], { cwd: dir, env, stdio: ["pipe", "pipe", "inherit"] });
  const waiting = new Map();
  let id = 0;
  readline.createInterface({ input: server.stdout }).on("line", (l) => { const m = JSON.parse(l); waiting.get(m.id)?.(m); });
  server.on("exit", () => { for (const done of waiting.values()) done({ gone: true }); });
  return (method, params = {}) => new Promise((r) => { waiting.set(++id, r); server.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id, method, params })}\n`); });
}

try {
  execFileSync(path.join(ROOT, "out", "pora"), ["new", dir, "--kind", "platformer"], { env });
  execFileSync("blood", ["build", "game.main", "--dev", "-o", "out/game"], { cwd: dir, stdio: ["ignore", "ignore", "inherit"] });
  let rpc = connect();
  await rpc("initialize");
  const tools = (await rpc("tools/list")).result.tools.map((t) => t.name);
  let result = null;
  // Calls a tool that must succeed, or with `fails` one whose error must match
  const call = async (name, args = {}, fails = null) => {
    const m = await rpc("tools/call", { name, arguments: args });
    result = m.result;
    assert.ok(result, `${name}: ${JSON.stringify(m)}`);
    const r = result.structuredContent;
    assert.equal(r.ok, fails === null, `${name}: ${JSON.stringify(r)}`);
    assert.equal(Boolean(result.isError), fails !== null);
    if (fails) assert.match(r.error, fails);
    return r;
  };

  // Play, look, keep, change, go back
  assert.equal((await call("game_state")).step, 0);
  const played = await call("game_play", { script: "wait*30 D*28 D+Space D*45" });
  assert.deepEqual([played.step, played.state.collected], [104, 1]);
  await call("game_save", { name: "one-coin" });
  await call("game_look", { width: 320, height: 180 });
  const png = Buffer.from(result.content[1].data, "base64");
  assert.deepEqual([result.content[1].mimeType, png.subarray(1, 4).toString(), png.readUInt32BE(16), png.readUInt32BE(20)], ["image/png", "PNG", 320, 180]);
  const sound = await call("game_listen", { script: "wait*60 Space*3" });
  assert.deepEqual(sound.heard.map((h) => [h.step, h.sound.split(" ")[0]]), [[165, "square"]]);
  const moved = await call("game_set_state", { state: { x: 20.5, y: 5 } });
  assert.deepEqual([moved.state.x, moved.state.y, moved.state.collected], [20.5, 5, 1]);
  assert.deepEqual((await call("game_load", { name: "one-coin" })).state, played.state);
  await call("game_check", { script: "D*30 Space A*20" });
  await call("game_test");
  // Mistakes are answers that say what is wrong, and change nothing
  await call("game_set_state", { state: { xx: 1 } }, /no field \["xx"\]/);
  await call("game_set_state", { state: { x: "far" } }, /does not fit/);
  await call("game_load", { name: "../one-coin" }, /not a name/);
  await call("game_play", { script: "Q*x" }, /script/);
  await call("game_play", { scrip: "D" }, /did you mean 'script'/);
  assert.deepEqual((await call("game_state")).state, played.state);

  // The window goes on from the same state and both see each other's changes
  let answer = "";
  view = spawn("./out/game", ["live", "--frames", "6000", "--size", "160x90"], { cwd: dir, env, stdio: ["ignore", "pipe", "inherit"] });
  view.stdout.on("data", (d) => { answer += d; });
  const closed = new Promise((r) => view.on("exit", r));
  for (let i = 0; (await call("game_state")).step < 200; i++) { assert.ok(i < 100, "the window's steps never arrive"); await sleep(50); }
  await call("game_set_state", { state: { collected: 77 } });

  // New code with a new field: the game goes on, in the window too
  const source = fs.readFileSync(code, "utf8");
  const edited = source.replace("    pub collected: u32\n", "    pub collected: u32\n    pub lives: u32\n").replace("collected: 0u32,", "collected: 0u32, lives: 3u32,");
  assert.equal(edited.split("lives").length, 3);
  fs.writeFileSync(code, edited);
  const reloaded = await call("game_reload");
  assert.deepEqual([reloaded.new_fields, reloaded.state.lives, reloaded.state.collected], [["lives"], 3, 77]);
  assert.ok(reloaded.step >= 200);
  await closed;
  view = null;
  const last = JSON.parse(answer);
  assert.deepEqual([last.ok, last.state.lives, last.state.collected, last.reload], [true, 3, 77, undefined], answer);
  assert.ok(last.step > reloaded.step);

  // Code that does not compile or crashes leaves the game alone
  fs.writeFileSync(code, edited.replace("pub lives: u32", "pub lives: u33"));
  await call("game_reload", {}, /build failed[^]*u33/);
  fs.writeFileSync(code, edited.replace("{ g.advance(inp) }", "{ g.advance(inp); assert g.lives > 5u32 }"));
  await call("game_reload");
  const before = await call("game_state");
  await call("game_play", { script: "D*3" }, /the game failed/);
  assert.deepEqual(await call("game_state"), before);

  // The next server goes on with the same game
  server.stdin.end();
  await new Promise((r) => server.on("exit", r));
  rpc = connect();
  assert.deepEqual(await call("game_state"), before);
  console.log(`ok live game: ${tools.length} tools, code change to running game in ${reloaded.build_ms} ms, window and agent share one game`);
} finally {
  server?.kill();
  view?.kill();
  fs.rmSync(tmp, { recursive: true, force: true });
}
