#!/usr/bin/env node
// Lobby server hardening tests: memory limits, rate and connection caps, slow consumers, Origin checks,
// room-code randomness, 32-bit room seeds, and per-slot packet ownership in the binary relay.
// Runs `web/lobby_server.mjs` as a child process on a free port; needs no browser and no network access.

import assert from "node:assert/strict";
import crypto from "node:crypto";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import { execFileSync, spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SERVER = path.join(ROOT, "web", "lobby_server.mjs");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startLobby(args = []) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [SERVER, "--port", "0", "--quiet", ...args], { stdio: ["ignore", "pipe", "inherit"] });
    let out = "";
    child.stdout.on("data", (d) => {
      out += d;
      const line = out.split("\n").find((l) => l.startsWith("PORA_LOBBY_READY "));
      if (line) resolve({ child, port: JSON.parse(line.slice("PORA_LOBBY_READY ".length)).port });
    });
    child.once("exit", (code) => reject(new Error(`lobby exited early (${code})`)));
  });
}

async function withLobby(args, fn) {
  const { child, port } = await startLobby(args);
  try {
    return await fn(port, child);
  } finally {
    child.kill("SIGKILL");
  }
}

function frame(opcode, payload, fin = true) {
  const body = Buffer.from(payload);
  const n = body.length;
  const head = n < 126 ? Buffer.alloc(2) : n < 65536 ? Buffer.alloc(4) : Buffer.alloc(10);
  head[0] = (fin ? 0x80 : 0) | opcode;
  if (n < 126) head[1] = 0x80 | n;
  else if (n < 65536) { head[1] = 0x80 | 126; head.writeUInt16BE(n, 2); }
  else { head[1] = 0x80 | 127; head.writeBigUInt64BE(BigInt(n), 2); }
  const mask = crypto.randomBytes(4);
  for (let i = 0; i < n; i++) body[i] ^= mask[i & 3];
  return Buffer.concat([head, mask, body]);
}

// Raw client, so tests can send malformed traffic. `origin: undefined` sends no Origin header (native clients).
function connect(port, { origin, host = `127.0.0.1:${port}` } = {}) {
  return new Promise((resolve, reject) => {
    const sock = net.connect(port, "127.0.0.1");
    const c = { sock, status: 0, closed: false, closeCode: 0, texts: [], binaries: [] };
    let buf = Buffer.alloc(0);
    sock.on("error", () => {});
    sock.on("close", () => { c.closed = true; resolve(c); });
    sock.on("data", (d) => {
      buf = Buffer.concat([buf, d]);
      if (!c.status) {
        const end = buf.indexOf("\r\n\r\n");
        if (end < 0) return;
        c.status = Number(buf.toString("latin1", 9, 12));
        buf = buf.subarray(end + 4);
        resolve(c);
      }
      while (buf.length >= 2) {
        let len = buf[1] & 0x7f, off = 2;
        if (len === 126) { if (buf.length < 4) return; len = buf.readUInt16BE(2); off = 4; }
        if (buf.length < off + len) return;
        const body = Buffer.from(buf.subarray(off, off + len));
        const op = buf[0] & 0x0f;
        buf = buf.subarray(off + len);
        if (op === 1) c.texts.push(JSON.parse(body.toString("utf8")));
        else if (op === 2) c.binaries.push(body);
        else if (op === 8 && len >= 2) c.closeCode = body.readUInt16BE(0);
      }
    });
    c.json = (obj) => sock.write(frame(1, JSON.stringify(obj)));
    c.bin = (bytes) => sock.write(frame(2, bytes));
    c.waitText = async (type) => {
      for (let i = 0; i < 200; i++) {
        const ix = c.texts.findIndex((t) => t.type === type);
        if (ix >= 0) return c.texts.splice(ix, 1)[0];
        if (c.closed) break;
        await sleep(10);
      }
      throw new Error(`no "${type}" message (closed=${c.closed}, code=${c.closeCode}, got=${JSON.stringify(c.texts)})`);
    };
    c.waitClosed = async (ms = 3000) => {
      for (const end = Date.now() + ms; Date.now() < end && !c.closed;) await sleep(10);
      return c.closed;
    };
    sock.write(
      `GET /ws HTTP/1.1\r\nHost: ${host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n` +
      `Sec-WebSocket-Key: ${crypto.randomBytes(16).toString("base64")}\r\n${origin === undefined ? "" : `Origin: ${origin}\r\n`}\r\n`,
    );
    setTimeout(() => reject(new Error("connect timed out")), 5000).unref();
  });
}

const getJson = (port, route) => fetch(`http://127.0.0.1:${port}${route}`).then((r) => r.json());
const rssMb = (pid) => Number(execFileSync("ps", ["-o", "rss=", "-p", String(pid)], { encoding: "utf8" })) / 1024;

async function joinedPair(port, room = "PRAB-2345") {
  const a = await connect(port);
  a.json({ type: "join_room", room, seed: 7 });
  const ja = await a.waitText("room_joined");
  const b = await connect(port);
  b.json({ type: "join_room", room, seed: 9 });
  const jb = await b.waitText("room_joined");
  return { a, b, ja, jb };
}

// One-frame `pora_net` input bundle: [type, sender, count, match epoch, base_tick u32, ack u32, 8-byte frame].
const checksum = (slot, epoch, marker) => { const p = Buffer.alloc(32); p.set([6, slot, 0, epoch]); p[13] = marker; return p; };
function inputBundle(sender, epoch, marker = 0) {
  const p = Buffer.alloc(20);
  p[0] = 1; p[1] = sender; p[2] = 1; p[3] = epoch; p[13] = marker;
  return p;
}

const tests = {
  "fragmented message without an end is cut off and memory stays flat": () => withLobby([], async (port, child) => {
    const before = rssMb(child.pid);
    const c = await connect(port);
    const chunk = Buffer.alloc(512 * 1024, 65);
    c.sock.write(frame(1, chunk, false));
    for (let i = 0; i < 300 && !c.closed; i++) {
      if (!c.sock.write(frame(0, chunk, false))) {
        await Promise.race([new Promise((r) => c.sock.once("drain", r)), sleep(500)]);
      }
    }
    assert.ok(await c.waitClosed(), "server kept a client that sent a 150 MB fragmented message");
    await sleep(200);
    const grown = rssMb(child.pid) - before;
    assert.ok(grown < 60, `lobby RSS grew by ${grown.toFixed(0)} MB`);
  }),

  "many small or empty fragments are limited": () => withLobby([], async (port) => {
    const small = await connect(port);
    small.sock.write(frame(1, Buffer.alloc(16 * 1024, 65), false));
    for (let i = 0; i < 6; i++) small.sock.write(frame(0, Buffer.alloc(16 * 1024, 65), false));
    assert.ok(await small.waitClosed(), "total size of small fragments is not limited");
    assert.equal(small.closeCode, 1009);

    const empty = await connect(port);
    empty.sock.write(Buffer.concat([frame(1, "", false), ...Array.from({ length: 400 }, () => frame(0, "", false))]));
    assert.ok(await empty.waitClosed(), "number of empty fragments is not limited");
  }),

  "fragmented messages within the limit still work": () => withLobby([], async (port) => {
    const c = await connect(port);
    const text = JSON.stringify({ type: "join_room", room: "PRAB-2345", seed: 5 });
    c.sock.write(Buffer.concat([frame(1, text.slice(0, 10), false), frame(9, "hi"), frame(0, text.slice(10), true)]));
    assert.equal((await c.waitText("room_joined")).slot, 0);
    c.sock.destroy();
  }),

  "message rate is limited but 60 Hz play is not": () => withLobby([], async (port) => {
    const { a, b } = await joinedPair(port);
    for (let i = 0; i < 120; i++) {
      for (let k = 0; k < 4; k++) a.bin(inputBundle(0, 1));
      await sleep(5);
    }
    assert.equal(a.closed, false, "normal play traffic was cut off");
    await sleep(100);
    assert.equal(b.binaries.length, 480);
    const flood = Buffer.concat(Array.from({ length: 20000 }, () => frame(2, inputBundle(1, 1))));
    b.sock.write(flood);
    assert.ok(await b.waitClosed(), "flooding client was not dropped");
    a.sock.destroy();
  }),

  "connections are capped": () => withLobby(["--max-clients", "4"], async (port) => {
    const open = [];
    for (let i = 0; i < 4; i++) open.push(await connect(port));
    assert.deepEqual(open.map((c) => c.status), [101, 101, 101, 101]);
    assert.equal((await connect(port)).status, 503);
    open[0].sock.destroy();
    await sleep(100);
    const again = await connect(port);
    assert.equal(again.status, 101);
    for (const c of [...open, again]) c.sock.destroy();
  }),

  "a peer that stops reading is dropped": () => withLobby([], async (port, child) => {
    const { a, b } = await joinedPair(port);
    const before = rssMb(child.pid);
    b.sock.pause();
    const payload = { type: "signal", to: 1, payload: "x".repeat(30000) };
    let left = null;
    for (let i = 0; i < 400 && !left; i++) {
      a.json(payload);
      await sleep(125); // stays under the sender's own byte limit
      left = a.texts.find((t) => t.type === "peer_left");
      assert.equal(a.closed, false, `sender was dropped instead of the stalled reader (code ${a.closeCode})`);
    }
    assert.ok(left, "stalled reader was never dropped");
    assert.ok(rssMb(child.pid) - before < 60, "lobby buffered the stalled reader's backlog");
    a.sock.destroy(); b.sock.destroy();
  }),

  "Origin: same origin, allowed origins and native clients only": () =>
    withLobby(["--allow-origin", "https://play.example"], async (port) => {
      const status = async (opts) => { const c = await connect(port, opts); c.sock.destroy(); return c.status; };
      assert.equal(await status({}), 101, "native client without Origin");
      assert.equal(await status({ origin: `http://127.0.0.1:${port}` }), 101, "same origin");
      assert.equal(await status({ origin: `http://localhost:${port}`, host: `localhost:${port}` }), 101, "same origin on localhost");
      assert.equal(await status({ origin: "https://play.example" }), 101, "allowed origin");
      assert.equal(await status({ origin: "http://evil.example" }), 403, "foreign origin");
      assert.equal(await status({ origin: "null" }), 403, "opaque origin");
      assert.equal(await status({ origin: `http://127.0.0.1:${port + 1}` }), 403, "same host, other port");
      assert.equal(await status({ origin: `http://evil.example:${port}`, host: `evil.example:${port}` }), 403, "DNS rebinding to a loopback server");
    }),

  "room codes are random unless --seed is given": async () => {
    const firstCode = (args) => withLobby(args, async (port) => (await getJson(port, "/api/new-room")).room);
    const [r1, r2] = [await firstCode([]), await firstCode([])];
    assert.match(r1, /^[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}$/);
    assert.notEqual(r1, r2, "two servers handed out the same first room code");
    assert.equal(await firstCode(["--seed", "1337"]), await firstCode(["--seed", "1337"]));
  },

  "room seeds fit the browser's u32 on every path": () => withLobby([], async (port) => {
    const { room, seed } = await getJson(port, "/api/new-room");
    const a = await connect(port);
    a.json({ type: "join_room", room });
    const ja = await a.waitText("room_joined");
    assert.equal(ja.seed, seed);
    // The native client used to ask for a 64-bit seed; both sides must be told the same 32-bit value.
    a.sock.write(frame(1, `{"type":"set_world","seed":9876543210123456789,"seed64":"9876543210123456789","biome":2}`));
    const up = await a.waitText("world_updated");
    const want = Number(9876543210123456789n & 0xffffffffn);
    assert.deepEqual([up.seed, up.seed64], [want, String(want)]);
    a.json({ type: "start_match", seed64: String(2n ** 40n), biome: 1 });
    const st = await a.waitText("start_match");
    assert.ok(st.seed > 0 && st.seed <= 0xffffffff, `seed ${st.seed}`);
    a.sock.destroy();
  }),

  "relay drops packets that claim another player's slot": () => withLobby([], async (port) => {
    const { a, b, ja, jb } = await joinedPair(port);
    assert.deepEqual([ja.slot, jb.slot], [0, 1]);
    b.bin(inputBundle(0, 1, 11));           // player 1 pretends to be player 0
    b.bin(Buffer.from([7, 0, 0]));          // ... and says player 0 left
    b.bin(Buffer.concat([Buffer.from([3, 1, 2]), Buffer.alloc(13)])); // only the host may accept joiners
    const hello = Buffer.alloc(18);
    hello[0] = 2; hello[3] = 3;
    b.bin(hello);                           // slot is stamped by the relay
    b.bin(checksum(0, 1, 33));              // ... and reports a checksum for player 0
    b.bin(inputBundle(1, 1, 22));
    await sleep(200);
    assert.deepEqual(a.binaries.map((p) => p[0]), [2, 1]);
    assert.equal(a.binaries[0][3], 1, "HELLO slot not stamped");
    assert.equal(a.binaries[1][13], 22);
    a.sock.destroy(); b.sock.destroy();
  }),

  "inputs and checksums from before a match restart are dropped": () => withLobby([], async (port) => {
    const { a, b } = await joinedPair(port);
    a.json({ type: "start_match", biome: 0 });
    const first = await b.waitText("start_match");
    a.json({ type: "start_match", biome: 0 });
    const second = await b.waitText("start_match");
    assert.notEqual(first.epoch, second.epoch);
    b.bin(inputBundle(1, first.epoch, 1));
    b.bin(inputBundle(1, second.epoch, 2));
    b.bin(checksum(1, first.epoch, 3));
    b.bin(checksum(1, second.epoch, 4));
    await sleep(200);
    assert.deepEqual(a.binaries.map((p) => p[13]), [2, 4]);
    a.sock.destroy(); b.sock.destroy();
  }),

  "leaving hands over the host role, and leave reports reach everybody in order": () => withLobby(["--loss-pct", "100"], async (port) => {
    const clients = [];
    for (let i = 0; i < 3; i++) {
      const c = await connect(port);
      c.json({ type: "join_room", room: "PRAB-2345" });
      await c.waitText("room_joined");
      clients.push(c);
    }
    const [a, b, c] = clients;
    a.json({ type: "start_match", biome: 0 });
    const { epoch } = await c.waitText("start_match");
    a.sock.destroy();
    assert.equal((await b.waitText("peer_left")).hostSlot, 1);
    await c.waitText("peer_left");
    const report = (from, match, marker) => { const p = Buffer.alloc(20); p.set([8, from, 0, match]); p[12] = marker; return p; };
    b.bin(report(2, epoch, 1)); // speaks for somebody else
    b.bin(report(1, epoch + 1, 2)); // another match
    b.bin(Buffer.concat([report(1, epoch, 3), Buffer.alloc(400)])); // too long
    b.bin(report(1, epoch, 4));
    await sleep(100);
    c.bin(report(2, epoch, 5));
    await sleep(200);
    // Even with 100% simulated loss, and the sender gets its own back
    assert.deepEqual(b.binaries.map((p) => p[12]), [4, 5]);
    assert.deepEqual(c.binaries.map((p) => p[12]), [4, 5]);
    // The new host can start a match
    b.json({ type: "start_match", biome: 0 });
    assert.equal((await c.waitText("start_match")).hostSlot, 1);
    b.sock.destroy(); c.sock.destroy();
  }),

  "malformed request targets do not crash the server": () => withLobby([], async (port) => {
    for (const [target, extra] of [["//", ""], ["//", "Upgrade: websocket\r\nConnection: Upgrade\r\n"], ["/%ff", ""]]) {
      const sock = net.connect(port, "127.0.0.1");
      sock.on("error", () => {});
      sock.write(`GET ${target} HTTP/1.1\r\nHost: x\r\n${extra}\r\n`);
      await sleep(100);
      sock.resetAndDestroy();
    }
    await sleep(100);
    assert.equal((await getJson(port, "/health")).ok, true);
  }),

  "static files are still served": () => withLobby([], async (port) => {
    const res = await new Promise((r) => http.get(`http://127.0.0.1:${port}/web/index.html`, r));
    assert.equal(res.statusCode, 200);
    res.resume();
  }),
};

const only = process.argv[2];
let failed = 0;
let ran = 0;
for (const [name, fn] of Object.entries(tests)) {
  if (only && !name.includes(only)) continue;
  ran++;
  try {
    await fn();
    console.log(`ok   ${name}`);
  } catch (err) {
    failed++;
    console.log(`FAIL ${name}\n     ${String(err?.message || err).split("\n").join("\n     ")}`);
  }
}
console.log(`lobby security: ${ran - failed}/${ran} passed`);
process.exit(failed || !ran ? 1 : 0);
