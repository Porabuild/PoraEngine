// Two headless native clients in one lobby room must take different slots and play the same match.
// Usage: node scripts/test_native_coop.mjs [backend=auto] (needs out/pora and a GPU backend)
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PORA = path.join(ROOT, "out", "pora");
const backend = process.argv[2] || "auto";
const children = new Set();

function start(cmd, args) {
  const child = spawn(cmd, args, { cwd: ROOT, env: { ...process.env, PORA_HEADLESS: "1" }, stdio: ["ignore", "pipe", "inherit"] });
  children.add(child);
  child.on("exit", () => children.delete(child));
  return child;
}

function play(args) {
  const child = start(PORA, ["play", "320", "180", ...args, "--backend", backend]);
  let out = "";
  child.stdout.on("data", (d) => { out += d; });
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { child.kill(); reject(new Error(`pora play timed out: ${out}`)); }, 60_000);
    child.on("error", reject);
    child.on("close", () => {
      clearTimeout(timer);
      try { resolve(JSON.parse(out.trim().split("\n").pop())); } catch { reject(new Error(`not JSON: ${out}`)); }
    });
  });
}

try {
  const lobby = start(process.execPath, [path.join(ROOT, "web", "lobby_server.mjs"), "--port", "0"]);
  const port = await new Promise((resolve, reject) => {
    let out = "";
    lobby.on("exit", () => reject(new Error("lobby exited")));
    lobby.stdout.on("data", (d) => {
      out += d;
      const m = out.match(/PORA_LOBBY_READY .*?"port":(\d+)/);
      if (m) resolve(Number(m[1]));
    });
  });

  const secure = await play(["1", "beauty", "--room", "ABCD-EF23", "--lobby", `wss://127.0.0.1:${port}/ws`]);
  assert.equal(secure.ok, false, "wss:// must be refused");
  assert.match(secure.error, /wss:\/\//);

  // The second client asks for another location and seed; the room's own values must win
  const room = ["--room", "ABCD-EF24", "--lobby", `ws://127.0.0.1:${port}/ws`];
  const first = play(["400", "beauty", ...room, "--location", "sunken_mire", "--seed", "4294967395"]);
  await new Promise((r) => setTimeout(r, 1000));
  const second = play(["300", "beauty", ...room, "--seed", "5"]);
  const [a, b] = await Promise.all([first, second]);
  assert.deepEqual([a.ok, b.ok], [true, true], `${a.error || ""} ${b.error || ""}`);
  assert.deepEqual([a.net_slot, b.net_slot], [0, 1]);
  for (const s of [a, b]) {
    assert.equal(s.net_in_match, true);
    assert.equal(s.seed, 99, "64-bit seeds become the low 32 bits");
    assert.equal(s.location, "sunken_mire");
    assert.equal(s.arpg_tick, s.net_tick, "the drawn game is the shared match");
    assert.ok(s.net_verified_audits > 0, "checksums were compared");
    assert.equal(s.net_desync_count, 0);
  }
  console.log("native co-op: ok");
} finally {
  for (const c of children) c.kill();
}
