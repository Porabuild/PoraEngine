#!/usr/bin/env node
// Pora Engine — Zero-Dependency Play-With-Friends Lobby, WebRTC Signaling & Harsh-Network Impairment Server
// Pure Node.js / Bun built-ins only (0 npm dependencies):
//   - HTTP static host with COOP/COEP headers for WebGPU + AudioWorklet + WASM32
//   - Pure RFC-6455 WebSocket signaling & binary relay endpoint (`/ws`)
//   - Unguessable XXXX-XXXX room codes (repeatable only with `--seed`) + WebRTC SDP/ICE signaling + automatic binary relay fallback
//   - Built-in deterministic network impairment proxy (`--rtt-ms`, `--jitter-ms`, `--loss-pct`, `--reorder-pct`)

import http from "node:http";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const ROOM_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const MAX_PLAYERS = 4;

// Per-client limits. Normal play sends about 70 packets/s of up to 96 bytes; WebRTC signaling is a few KB.
const MAX_MESSAGE_BYTES = 64 * 1024; // whole message, all fragments together
const MAX_BINARY_BYTES = 1024;
const MAX_FRAGMENTS = 64;
const MAX_BACKLOG_BYTES = 256 * 1024; // unsent data queued for a client that reads too slowly
const MSG_RATE = { perSec: 600, burst: 1200 };
const BYTE_RATE = { perSec: 256 * 1024, burst: 512 * 1024 };
const DEFAULT_MAX_CLIENTS = 256;

// `pora_net` binary message types
const WIRE_INPUT_BUNDLE = 1;
const WIRE_HELLO = 2;
const WIRE_HELLO_ACK = 3;
const WIRE_PING = 4;
const WIRE_PONG = 5;
const WIRE_CHECKSUM_AUDIT = 6;
const WIRE_LEAVE = 7;
const WIRE_LEAVE_REPORT = 8; // see packages/pora_net/net_leave.blood

function normalizeBiome(raw) {
  const n = Number(raw);
  if (Number.isInteger(n) && n >= 0 && n <= 2) return n;
  return 0;
}

// Room seeds are u32 because the browser simulation takes a u32. Larger values keep their low 32 bits,
// so native and browser players always build the same world.
function normalizeSeed(raw, fallback) {
  let v = 0n;
  if (typeof raw === "string" && /^\d{1,20}$/.test(raw.trim())) v = BigInt(raw.trim());
  else if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) v = BigInt(Math.floor(raw));
  return Number(v & 0xffffffffn) || fallback;
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".wgsl": "text/plain; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
};

function parseArgs(argv) {
  const opts = {
    host: "127.0.0.1",
    port: 8080,
    rttMs: 0,
    jitterMs: 0,
    lossPct: 0,
    reorderPct: 0,
    seed: null,
    forceRelay: false,
    quiet: false,
    allowOrigins: [],
    maxClients: DEFAULT_MAX_CLIENTS,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => (i + 1 < argv.length ? argv[++i] : "");
    if (a === "--host") opts.host = next();
    else if (a === "--port") opts.port = Number(next());
    else if (a === "--rtt-ms") opts.rttMs = Math.max(0, Number(next()));
    else if (a === "--jitter-ms") opts.jitterMs = Math.max(0, Number(next()));
    else if (a === "--loss-pct") opts.lossPct = Math.min(100, Math.max(0, Number(next())));
    else if (a === "--reorder-pct") opts.reorderPct = Math.min(100, Math.max(0, Number(next())));
    else if (a === "--seed") opts.seed = Number(next()) >>> 0;
    else if (a === "--allow-origin") opts.allowOrigins.push(next());
    else if (a === "--max-clients") opts.maxClients = Math.max(1, Number(next()) || DEFAULT_MAX_CLIENTS);
    else if (a === "--force-relay") opts.forceRelay = true;
    else if (a === "--quiet") opts.quiet = true;
  }
  if (opts.rttMs > 0 || opts.jitterMs > 0 || opts.lossPct > 0 || opts.reorderPct > 0) {
    opts.forceRelay = true;
  }
  return opts;
}

function makeRng(seed) {
  let s = (seed >>> 0) || 0x6d2b79f5;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// `randomIndex(n)` returns an integer in [0, n)
function generateRoomCode(randomIndex) {
  let out = "";
  for (let i = 0; i < 8; i++) {
    if (i === 4) out += "-";
    out += ROOM_ALPHABET[randomIndex(ROOM_ALPHABET.length)];
  }
  return out;
}

function normalizeRoomCode(raw) {
  if (typeof raw !== "string") return null;
  const clean = raw.trim().toUpperCase();
  if (clean.length !== 9 || clean[4] !== "-") return null;
  for (let i = 0; i < 9; i++) {
    if (i === 4) continue;
    if (!ROOM_ALPHABET.includes(clean[i])) return null;
  }
  return clean;
}

// FNV-1a 32, identical to `pora_net.RoomCode.seed`
function roomCodeSeed(code) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < code.length; i++) {
    h ^= code.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h || 2026;
}

// =============================================================================
// Pure RFC-6455 WebSocket Frame Encoder / Decoder (Zero Dependencies)
// =============================================================================
function encodeWsFrame(opcode, payloadBuf) {
  const len = payloadBuf.length;
  let header;
  if (len < 126) {
    header = Buffer.allocUnsafe(2);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = len;
  } else if (len < 65536) {
    header = Buffer.allocUnsafe(4);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = 126;
    header.writeUInt16BE(len, 2);
  } else {
    header = Buffer.allocUnsafe(10);
    header[0] = 0x80 | (opcode & 0x0f);
    header[1] = 127;
    header.writeUInt32BE(Math.floor(len / 0x100000000), 2);
    header.writeUInt32BE(len >>> 0, 6);
  }
  return Buffer.concat([header, payloadBuf]);
}

// Destroying the socket runs the client's normal close path, which also leaves its room.
function wsSendFrame(client, opcode, payload) {
  if (!client || client.closed || client.socket.destroyed || !client.socket.writable) return;
  if (client.socket.writableLength > MAX_BACKLOG_BYTES) {
    client.socket.destroy();
    return;
  }
  client.socket.write(encodeWsFrame(opcode, payload));
}

function wsSendText(client, obj) {
  wsSendFrame(client, 0x1, Buffer.from(JSON.stringify(obj), "utf8"));
}

function makeRateLimit({ perSec, burst }) {
  let tokens = burst;
  let last = performance.now();
  return (cost) => {
    const now = performance.now();
    tokens = Math.min(burst, tokens + ((now - last) / 1000) * perSec);
    last = now;
    tokens -= cost;
    return tokens >= 0;
  };
}

function attachWsParser(client, onMessage, onClose) {
  let acc = Buffer.alloc(0);
  let fragOpcode = 0;
  let fragChunks = [];
  let fragBytes = 0;
  const allowMessage = makeRateLimit(MSG_RATE);
  const allowBytes = makeRateLimit(BYTE_RATE);

  const finish = () => {
    if (client.closed) return;
    client.closed = true;
    acc = Buffer.alloc(0);
    fragChunks = [];
    onClose();
  };
  const reject = (code) => {
    const payload = Buffer.allocUnsafe(2);
    payload.writeUInt16BE(code);
    wsSendFrame(client, 0x8, payload);
    client.socket.destroySoon();
    finish();
  };

  client.socket.on("data", (chunk) => {
    if (client.closed) return;
    if (!allowBytes(chunk.length)) return reject(1008);
    acc = acc.length === 0 ? chunk : Buffer.concat([acc, chunk]);

    while (!client.closed && acc.length >= 2) {
      const b0 = acc[0];
      const b1 = acc[1];
      const fin = (b0 & 0x80) !== 0;
      const opcode = b0 & 0x0f;
      const masked = (b1 & 0x80) !== 0;
      let payloadLen = b1 & 0x7f;
      let offset = 2;

      if (payloadLen === 126) {
        if (acc.length < 4) return;
        payloadLen = acc.readUInt16BE(2);
        offset = 4;
      } else if (payloadLen === 127) {
        if (acc.length < 10) return;
        payloadLen = acc.readUInt32BE(2) * 0x100000000 + acc.readUInt32BE(6);
        offset = 10;
      }
      const isControl = opcode >= 0x8;
      if (isControl && (payloadLen > 125 || !fin)) return reject(1002);
      if (!isControl && fragBytes + payloadLen > MAX_MESSAGE_BYTES) return reject(1009);

      const maskBytes = masked ? 4 : 0;
      if (acc.length < offset + maskBytes + payloadLen) return;
      if (!allowMessage(1)) return reject(1008);

      const start = offset + maskBytes;
      const payload = Buffer.from(acc.subarray(start, start + payloadLen));
      if (masked) {
        for (let i = 0; i < payloadLen; i++) payload[i] ^= acc[offset + (i & 3)];
      }
      acc = acc.subarray(start + payloadLen);

      if (opcode === 0x8) {
        wsSendFrame(client, 0x8, Buffer.alloc(0));
        client.socket.end();
        finish();
        return;
      }
      if (opcode === 0x9) {
        wsSendFrame(client, 0xa, payload);
        continue;
      }
      if (opcode === 0x0) {
        if (fragOpcode === 0) return reject(1002);
      } else if (opcode === 0x1 || opcode === 0x2) {
        if (fragOpcode !== 0) return reject(1002);
        fragOpcode = opcode;
      } else {
        continue;
      }

      fragChunks.push(payload);
      fragBytes += payloadLen;
      if (fragChunks.length > MAX_FRAGMENTS) return reject(1009);
      if (fin) {
        const full = fragChunks.length === 1 ? payload : Buffer.concat(fragChunks);
        const op = fragOpcode;
        fragOpcode = 0;
        fragChunks = [];
        fragBytes = 0;
        if (op === 0x2 && full.length > MAX_BINARY_BYTES) return reject(1009);
        onMessage(op, full);
      }
    }
  });

  // HTTP server sockets stay half-open after the peer hangs up, so "end" must close them.
  client.socket.on("end", () => client.socket.destroy());
  client.socket.on("close", finish);
}

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]"]);

// Browsers always send Origin; native clients do not. A loopback server also checks the Host name, so a
// website cannot reach it through a DNS name that points to 127.0.0.1.
function isOriginAllowed(req, allowOrigins, bindHost) {
  const origin = req.headers.origin;
  if (origin === undefined) return true;
  if (allowOrigins.has(origin)) return true;
  try {
    const from = new URL(origin);
    const self = new URL(`${from.protocol}//${req.headers.host}`);
    if (from.host !== self.host) return false;
    const loopbackBind = LOOPBACK_HOSTS.has(bindHost) || bindHost === "::1";
    return !loopbackBind || LOOPBACK_HOSTS.has(self.hostname);
  } catch {
    return false;
  }
}

// =============================================================================
// Lobby Server + Deterministic Network Impairment Proxy
// =============================================================================
export function createLobbyServer(options = {}) {
  const opts = {
    host: options.host ?? "127.0.0.1",
    port: options.port ?? 8080,
    rttMs: options.rttMs ?? 0,
    jitterMs: options.jitterMs ?? 0,
    lossPct: options.lossPct ?? 0,
    reorderPct: options.reorderPct ?? 0,
    seed: options.seed ?? null,
    forceRelay: Boolean(options.forceRelay),
    quiet: Boolean(options.quiet),
    maxClients: options.maxClients ?? DEFAULT_MAX_CLIENTS,
  };
  const allowOrigins = new Set(options.allowOrigins ?? []);

  // An explicit seed makes packet loss and room codes repeatable for tests; otherwise codes are unguessable.
  const rand = makeRng(opts.seed ?? 1337);
  const seededCode = opts.seed === null ? null : makeRng((opts.seed ^ 0x9e3779b9) >>> 0);
  const randomIndex = seededCode ? (n) => Math.floor(seededCode() * n) : (n) => crypto.randomInt(n);
  const rooms = new Map(); // code -> { code, seed, biome, epoch, hostSlot, slots: Map<number, client> }
  const clients = new Set();
  const pendingTimers = new Set();
  const netStats = { forwarded: 0, dropped: 0, reordered: 0, signals: 0, rejected: 0 };
  let nextClientId = 1;

  const impairmentInfo = () => ({
    rttMs: opts.rttMs,
    jitterMs: opts.jitterMs,
    lossPct: opts.lossPct,
    reorderPct: opts.reorderPct,
    forceRelay: opts.forceRelay,
  });

  function unusedRoomCode() {
    for (;;) {
      const code = generateRoomCode(randomIndex);
      if (!rooms.has(code)) return code;
    }
  }

  function leaveCurrentRoom(client) {
    if (!client.roomCode) return;
    const room = rooms.get(client.roomCode);
    const oldSlot = client.slot;
    client.roomCode = null;
    client.slot = -1;
    if (!room) return;
    if (room.slots.get(oldSlot) === client) {
      room.slots.delete(oldSlot);
    }
    const peerCount = room.slots.size;
    // Somebody has to be able to start the next match
    if (oldSlot === room.hostSlot && peerCount > 0) room.hostSlot = Math.min(...room.slots.keys());
    for (const peer of room.slots.values()) {
      wsSendText(peer, {
        type: "peer_left",
        room: room.code,
        slot: oldSlot,
        hostSlot: room.hostSlot,
        peers: peerCount,
      });
    }
    if (peerCount === 0) {
      rooms.delete(room.code);
    }
  }

  function joinOrCreateRoom(client, requestedCode, preferredSeed, preferredBiome) {
    leaveCurrentRoom(client);
    const code = normalizeRoomCode(requestedCode) ?? unusedRoomCode();

    let room = rooms.get(code);
    if (!room) {
      room = {
        code,
        seed: normalizeSeed(preferredSeed, roomCodeSeed(code)),
        biome: normalizeBiome(preferredBiome),
        epoch: 0, // match number (1..255) carried in byte 3 of input bundles; 0 = no match started yet
        hostSlot: 0,
        slots: new Map(),
      };
      rooms.set(code, room);
    }
    // Host-authoritative invariant: non-host joiners NEVER overwrite existing room.seed or room.biome!

    let slot = -1;
    for (let s = 0; s < MAX_PLAYERS; s++) {
      if (!room.slots.has(s)) {
        slot = s;
        break;
      }
    }
    if (slot < 0) {
      wsSendText(client, { type: "error", code: "ROOM_FULL", message: `Room ${code} is full (${MAX_PLAYERS}/${MAX_PLAYERS})` });
      return;
    }

    room.slots.set(slot, client);
    client.roomCode = code;
    client.slot = slot;
    if (room.slots.size === 1) room.hostSlot = slot;

    const peerSlots = Array.from(room.slots.keys()).sort((a, b) => a - b);
    wsSendText(client, {
      type: "room_joined",
      room: code,
      slot,
      hostSlot: room.hostSlot,
      seed: room.seed,
      seed64: String(room.seed),
      biome: room.biome,
      maxPlayers: MAX_PLAYERS,
      peers: room.slots.size,
      peerSlots,
      impairment: impairmentInfo(),
    });

    for (const [, peer] of room.slots.entries()) {
      if (peer === client) continue;
      wsSendText(peer, {
        type: "peer_joined",
        room: code,
        slot,
        hostSlot: room.hostSlot,
        seed: room.seed,
        seed64: String(room.seed),
        biome: room.biome,
        maxPlayers: MAX_PLAYERS,
        peers: room.slots.size,
        peerSlots,
      });
    }
  }

  // Players may only speak for their own slot, and only in the match that is running now.
  function acceptWirePacket(client, room, buf) {
    switch (buf[0]) {
      case WIRE_INPUT_BUNDLE:
        return buf.length >= 12 && buf[1] === client.slot && (room.epoch === 0 || buf[3] === room.epoch);
      case WIRE_CHECKSUM_AUDIT:
        return buf.length === 32 && buf[1] === client.slot && (room.epoch === 0 || buf[3] === room.epoch);
      case WIRE_LEAVE_REPORT:
        return buf.length >= 12 && buf.length <= 396 && buf[1] === client.slot && buf[3] === room.epoch;
      case WIRE_HELLO:
        if (buf.length < 18) return false;
        buf[3] = client.slot;
        return true;
      case WIRE_HELLO_ACK:
        return client.slot === room.hostSlot;
      case WIRE_LEAVE:
        return buf[1] === client.slot;
      case WIRE_PING:
      case WIRE_PONG:
        return true;
      default:
        return false;
    }
  }

  function forwardBinaryWithImpairment(sender, payloadBuf) {
    if (!sender.roomCode) return;
    const room = rooms.get(sender.roomCode);
    if (!room) return;
    if (!acceptWirePacket(sender, room, payloadBuf)) {
      netStats.rejected++;
      return;
    }

    // Everybody, the sender too, gets leave reports in the same order as `peer_left`: that is how they agree.
    if (payloadBuf[0] === WIRE_LEAVE_REPORT) {
      for (const peer of room.slots.values()) wsSendFrame(peer, 0x2, payloadBuf);
      return;
    }

    for (const peer of room.slots.values()) {
      if (peer === sender || peer.closed) continue;

      if (opts.lossPct > 0 && rand() * 100.0 < opts.lossPct) {
        netStats.dropped++;
        continue;
      }

      let delayMs = opts.rttMs * 0.5;
      if (opts.jitterMs > 0) {
        delayMs += (rand() * 2.0 - 1.0) * opts.jitterMs;
      }
      if (opts.reorderPct > 0 && rand() * 100.0 < opts.reorderPct) {
        delayMs += 18.0 + rand() * 34.0;
        netStats.reordered++;
      }
      delayMs = Math.max(0, Math.round(delayMs));
      netStats.forwarded++;

      if (delayMs <= 0) {
        wsSendFrame(peer, 0x2, payloadBuf);
      } else {
        const timer = setTimeout(() => {
          pendingTimers.delete(timer);
          wsSendFrame(peer, 0x2, payloadBuf);
        }, delayMs);
        pendingTimers.add(timer);
      }
    }
  }

  function handleJsonMessage(client, msg) {
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "create_room") {
      joinOrCreateRoom(client, msg.room, msg.seed64 ?? msg.seed, msg.biome);
    } else if (msg.type === "join_room") {
      const code = normalizeRoomCode(msg.room);
      if (!code) {
        wsSendText(client, { type: "error", code: "INVALID_ROOM", message: "Room code must match XXXX-XXXX" });
        return;
      }
      joinOrCreateRoom(client, code, msg.seed64 ?? msg.seed, msg.biome);
    } else if (msg.type === "leave_room") {
      leaveCurrentRoom(client);
      wsSendText(client, { type: "room_left" });
    } else if (msg.type === "signal") {
      if (!client.roomCode) return;
      const room = rooms.get(client.roomCode);
      if (!room) return;
      netStats.signals++;
      for (const [slot, peer] of room.slots.entries()) {
        if (peer === client) continue;
        if (typeof msg.to === "number" && slot !== msg.to) continue;
        wsSendText(peer, {
          type: "signal",
          from: client.slot,
          payload: msg.payload,
        });
      }
    } else if (msg.type === "start_match") {
      if (!client.roomCode) return;
      const room = rooms.get(client.roomCode);
      if (!room) return;
      if (client.slot !== room.hostSlot) {
        wsSendText(client, { type: "error", code: "NOT_HOST", message: "Only the room host may modify seed/biome or start the match" });
        return;
      }
      if (msg.seed64 !== undefined || msg.seed !== undefined) {
        room.seed = normalizeSeed(msg.seed64 ?? msg.seed, room.seed);
      }
      if (msg.biome !== undefined) {
        room.biome = normalizeBiome(msg.biome);
      }
      room.epoch = (room.epoch % 255) + 1;
      const peerSlots = Array.from(room.slots.keys()).sort((a, b) => a - b);
      for (const peer of room.slots.values()) {
        wsSendText(peer, {
          type: "start_match",
          room: room.code,
          epoch: room.epoch,
          hostSlot: room.hostSlot,
          seed: room.seed,
          seed64: String(room.seed),
          biome: room.biome,
          maxPlayers: MAX_PLAYERS,
          peers: room.slots.size,
          peerSlots,
        });
      }
    } else if (msg.type === "set_world") {
      if (!client.roomCode) return;
      const room = rooms.get(client.roomCode);
      if (!room) return;
      if (client.slot !== room.hostSlot) {
        wsSendText(client, { type: "error", code: "NOT_HOST", message: "Only the room host may change room seed or biome" });
        return;
      }
      if (msg.seed64 !== undefined || msg.seed !== undefined) {
        room.seed = normalizeSeed(msg.seed64 ?? msg.seed, room.seed);
      }
      if (msg.biome !== undefined) {
        room.biome = normalizeBiome(msg.biome);
      }
      for (const peer of room.slots.values()) {
        wsSendText(peer, {
          type: "world_updated",
          room: room.code,
          seed: room.seed,
          seed64: String(room.seed),
          biome: room.biome,
        });
      }
    }
  }

  const server = http.createServer((req, res) => {
    let pathname;
    try {
      pathname = decodeURIComponent(new URL(req.url || "/", "http://127.0.0.1").pathname);
    } catch {
      res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Bad Request");
      return;
    }

    if (pathname === "/health") {
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
      res.end(JSON.stringify({
        ok: true,
        rooms: rooms.size,
        clients: clients.size,
        impairment: impairmentInfo(),
        stats: netStats,
      }));
      return;
    }

    if (pathname === "/api/new-room") {
      const code = unusedRoomCode();
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
      res.end(JSON.stringify({ room: code, seed: roomCodeSeed(code) }));
      return;
    }

    if (pathname === "/api/shaders") {
      const shaderDir = path.join(ROOT, "out", "shaders");
      const v4Files = [
        "mega_geometry.slang.wgsl",
        "vsm_shadow.slang.wgsl",
        "hiz_downsample.slang.wgsl",
        "arena_pbr.slang.wgsl",
        "radiance_cascades_gi.slang.wgsl",
        "post_agx_bloom.slang.wgsl",
      ];
      const v8Files = [
        "nanite_cull.slang.wgsl",
        "nanite_raster.slang.wgsl",
        "nanite_shade.slang.wgsl",
        "nanite_tsr.slang.wgsl",
      ];
      const hasFile = (f) => fs.existsSync(path.join(shaderDir, f));
      const v4Ready = v4Files.every(hasFile);
      const hasParticles = hasFile("gpu_particles.slang.wgsl");
      const hasRtSdf = hasFile("rt_sdf_trace.slang.wgsl");
      const hasNaniteCull = hasFile(v8Files[0]);
      const hasNaniteRaster = hasFile(v8Files[1]);
      const hasNaniteShade = hasFile(v8Files[2]);
      const hasNaniteTsr = hasFile(v8Files[3]);
      const hasPcgScatter = hasFile("pcg_scatter.slang.wgsl");
      const v5Ready = v4Ready && hasParticles;
      const v6Ready = v5Ready && hasRtSdf;
      const v8Ready = v6Ready && hasNaniteCull && hasNaniteRaster && hasNaniteShade && hasNaniteTsr;
      const w10Ready = v8Ready && hasPcgScatter;
      const files = v4Ready
        ? [
            ...v4Files,
            ...(hasParticles ? ["gpu_particles.slang.wgsl"] : []),
            ...(hasRtSdf ? ["rt_sdf_trace.slang.wgsl"] : []),
            ...(v8Ready ? v8Files : []),
            ...(w10Ready ? ["pcg_scatter.slang.wgsl"] : []),
          ]
        : [];
      res.writeHead(200, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
      res.end(JSON.stringify({
        v4Ready, v5Ready, v6Ready, v8Ready, w10Ready,
        hasParticles, hasRtSdf,
        hasNaniteCull, hasNaniteRaster, hasNaniteShade, hasNaniteTsr,
        hasPcgScatter,
        files,
      }));
      return;
    }

    let rel = pathname.replace(/^\/+/, "");
    if (!rel || rel === "web" || rel === "web/") rel = "web/index.html";
    const abs = path.resolve(ROOT, rel);
    const allowedPrefixes = [
      path.join(ROOT, "web") + path.sep,
      path.join(ROOT, "shaders") + path.sep,
      path.join(ROOT, "out", "shaders") + path.sep,
    ];
    const allowed = allowedPrefixes.some((p) => abs.startsWith(p));
    if (!allowed || !fs.existsSync(abs) || fs.statSync(abs).isDirectory()) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not found");
      return;
    }

    const ext = path.extname(abs);
    res.writeHead(200, {
      "Content-Type": MIME[ext] || "application/octet-stream",
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cache-Control": "no-store",
    });
    fs.createReadStream(abs).pipe(res);
  });

  server.on("upgrade", (req, socket, head) => {
    socket.on("error", () => socket.destroy());
    if ((req.url || "").split("?")[0] !== "/ws") {
      socket.write("HTTP/1.1 404 Not Found\r\n\r\n");
      socket.destroy();
      return;
    }
    const key = req.headers["sec-websocket-key"];
    if (!key || typeof key !== "string") {
      socket.write("HTTP/1.1 400 Bad Request\r\n\r\n");
      socket.destroy();
      return;
    }

    if (!isOriginAllowed(req, allowOrigins, opts.host)) {
      socket.end("HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
      return;
    }
    if (clients.size >= opts.maxClients) {
      socket.end("HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n");
      return;
    }

    const accept = crypto.createHash("sha1").update(key + WS_MAGIC).digest("base64");
    socket.setNoDelay(true);
    socket.write(
      "HTTP/1.1 101 Switching Protocols\r\n" +
      "Upgrade: websocket\r\n" +
      "Connection: Upgrade\r\n" +
      `Sec-WebSocket-Accept: ${accept}\r\n\r\n`
    );

    const client = {
      id: nextClientId++,
      socket,
      closed: false,
      roomCode: null,
      slot: -1,
    };
    clients.add(client);

    attachWsParser(
      client,
      (opcode, payload) => {
        if (opcode === 0x1) {
          try {
            handleJsonMessage(client, JSON.parse(payload.toString("utf8")));
          } catch {
            wsSendText(client, { type: "error", code: "BAD_JSON", message: "Invalid JSON payload" });
          }
        } else if (opcode === 0x2) {
          forwardBinaryWithImpairment(client, payload);
        }
      },
      () => {
        leaveCurrentRoom(client);
        clients.delete(client);
      }
    );
    if (head.length > 0) socket.unshift(head);
  });

  function close() {
    for (const t of pendingTimers) clearTimeout(t);
    pendingTimers.clear();
    for (const c of clients) {
      c.closed = true;
      c.socket.destroy();
    }
    clients.clear();
    rooms.clear();
    return new Promise((resolve) => server.close(() => resolve()));
  }

  return {
    server,
    close,
    getStats: () => ({ ...netStats, rooms: rooms.size, clients: clients.size }),
    listen: () =>
      new Promise((resolve, reject) => {
        server.on("error", reject);
        server.listen(opts.port, opts.host, () => {
          const addr = server.address();
          resolve({ host: opts.host, port: addr.port, impairment: impairmentInfo() });
        });
      }),
  };
}

// CLI entrypoint
const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const opts = parseArgs(process.argv.slice(2));
  const lobby = createLobbyServer(opts);
  const info = await lobby.listen();
  console.log(`PORA_LOBBY_READY ${JSON.stringify(info)}`);
  if (!opts.quiet) {
    console.log(
      `[pora-lobby] http://${info.host}:${info.port}/web/index.html | ws://${info.host}:${info.port}/ws | ` +
      `impairment: rtt=${opts.rttMs}ms jitter=${opts.jitterMs}ms loss=${opts.lossPct}% reorder=${opts.reorderPct}% relay=${opts.forceRelay}`
    );
  }
  const shutdown = async () => {
    await lobby.close();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}
