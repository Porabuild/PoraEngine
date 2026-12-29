#!/usr/bin/env node
// Pora Engine — Zero-Dependency Play-With-Friends Lobby, WebRTC Signaling & Harsh-Network Impairment Server
// Pure Node.js / Bun built-ins only (0 npm dependencies):
//   - HTTP static host with COOP/COEP headers for WebGPU + AudioWorklet + WASM32
//   - Pure RFC-6455 WebSocket signaling & binary relay endpoint (`/ws`)
//   - Deterministic XXXX-XXXX room codes + WebRTC SDP/ICE signaling + automatic binary relay fallback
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

function normalizeBiome(raw) {
  const n = Number(raw);
  if (Number.isInteger(n) && n >= 0 && n <= 2) return n;
  return 0;
}

function normalizeSeed(raw, fallback) {
  if (typeof raw === "bigint" && raw > 0n) return raw.toString();
  if (typeof raw === "string" && /^\d+$/.test(raw.trim())) {
    const v = BigInt(raw.trim());
    if (v > 0n) return v.toString();
  }
  if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) {
    return String(Math.floor(raw) >>> 0);
  }
  return String(fallback >>> 0);
}

function seedNumberForWire(seedStr) {
  try {
    const bi = BigInt(seedStr);
    if (bi <= BigInt(Number.MAX_SAFE_INTEGER)) return Number(bi);
    return Number(bi & 0xFFFFFFFFn) >>> 0;
  } catch {
    return 2026;
  }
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
    seed: 1337,
    forceRelay: false,
    quiet: false,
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

function generateRoomCode(rand) {
  let out = "";
  for (let i = 0; i < 8; i++) {
    if (i === 4) out += "-";
    out += ROOM_ALPHABET[Math.floor(rand() * ROOM_ALPHABET.length) % ROOM_ALPHABET.length];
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

function wsSendText(client, obj) {
  if (!client || client.closed || client.socket.destroyed || !client.socket.writable) return;
  const payload = Buffer.from(JSON.stringify(obj), "utf8");
  client.socket.write(encodeWsFrame(0x1, payload));
}

function wsSendBinary(client, buf) {
  if (!client || client.closed || client.socket.destroyed || !client.socket.writable) return;
  client.socket.write(encodeWsFrame(0x2, buf));
}

function wsSendControl(client, opcode, payload = Buffer.alloc(0)) {
  if (!client || client.closed || client.socket.destroyed || !client.socket.writable) return;
  client.socket.write(encodeWsFrame(opcode, payload));
}

function attachWsParser(client, onMessage, onClose) {
  let acc = Buffer.alloc(0);
  let fragOpcode = 0;
  let fragChunks = [];

  client.socket.on("data", (chunk) => {
    acc = acc.length === 0 ? chunk : Buffer.concat([acc, chunk]);

    while (acc.length >= 2) {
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
        const hi = acc.readUInt32BE(2);
        const lo = acc.readUInt32BE(6);
        payloadLen = hi * 0x100000000 + lo;
        offset = 10;
      }

      if (payloadLen > 1024 * 1024) {
        client.closed = true;
        client.socket.destroy();
        onClose();
        return;
      }

      const maskBytes = masked ? 4 : 0;
      if (acc.length < offset + maskBytes + payloadLen) return;

      const payload = Buffer.allocUnsafe(payloadLen);
      if (masked) {
        const m0 = acc[offset];
        const m1 = acc[offset + 1];
        const m2 = acc[offset + 2];
        const m3 = acc[offset + 3];
        const start = offset + 4;
        for (let i = 0; i < payloadLen; i++) {
          const m = (i & 3) === 0 ? m0 : (i & 3) === 1 ? m1 : (i & 3) === 2 ? m2 : m3;
          payload[i] = acc[start + i] ^ m;
        }
      } else {
        acc.copy(payload, 0, offset, offset + payloadLen);
      }

      acc = acc.subarray(offset + maskBytes + payloadLen);

      if (opcode === 0x8) {
        wsSendControl(client, 0x8);
        client.closed = true;
        client.socket.end();
        onClose();
        return;
      }
      if (opcode === 0x9) {
        wsSendControl(client, 0xa, payload);
        continue;
      }
      if (opcode === 0xa) continue;

      if (opcode === 0x0) {
        if (fragOpcode === 0) continue;
        fragChunks.push(payload);
        if (fin) {
          const full = Buffer.concat(fragChunks);
          const op = fragOpcode;
          fragOpcode = 0;
          fragChunks = [];
          onMessage(op, full);
        }
      } else if (opcode === 0x1 || opcode === 0x2) {
        if (fin) {
          onMessage(opcode, payload);
        } else {
          fragOpcode = opcode;
          fragChunks = [payload];
        }
      }
    }
  });

  client.socket.on("close", () => {
    if (!client.closed) {
      client.closed = true;
      onClose();
    }
  });
  client.socket.on("error", () => {
    if (!client.closed) {
      client.closed = true;
      onClose();
    }
  });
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
    seed: options.seed ?? 1337,
    forceRelay: Boolean(options.forceRelay),
    quiet: Boolean(options.quiet),
  };

  const rand = makeRng(opts.seed);
  const codeRand = makeRng((opts.seed ^ 0x9e3779b9) >>> 0);
  const rooms = new Map(); // code -> { code, seed, slots: Map<number, client> }
  const clients = new Set();
  const pendingTimers = new Set();
  const netStats = { forwarded: 0, dropped: 0, reordered: 0, signals: 0 };
  let nextClientId = 1;

  const impairmentInfo = () => ({
    rttMs: opts.rttMs,
    jitterMs: opts.jitterMs,
    lossPct: opts.lossPct,
    reorderPct: opts.reorderPct,
    forceRelay: opts.forceRelay,
  });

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
    for (const peer of room.slots.values()) {
      wsSendText(peer, {
        type: "peer_left",
        room: room.code,
        slot: oldSlot,
        peers: peerCount,
      });
    }
    if (peerCount === 0) {
      rooms.delete(room.code);
    }
  }

  function joinOrCreateRoom(client, requestedCode, preferredSeed, preferredBiome) {
    leaveCurrentRoom(client);
    let code = normalizeRoomCode(requestedCode);
    if (!code) {
      for (let attempt = 0; attempt < 32; attempt++) {
        const candidate = generateRoomCode(codeRand);
        if (!rooms.has(candidate)) {
          code = candidate;
          break;
        }
      }
      if (!code) code = generateRoomCode(codeRand);
    }

    let room = rooms.get(code);
    if (!room) {
      room = {
        code,
        seedStr: normalizeSeed(preferredSeed, roomCodeSeed(code)),
        biome: normalizeBiome(preferredBiome),
        hostSlot: 0,
        slots: new Map(),
      };
      rooms.set(code, room);
    }
    // Host-authoritative invariant: non-host joiners NEVER overwrite existing room.seedStr or room.biome!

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
      seed: seedNumberForWire(room.seedStr),
      seed64: room.seedStr,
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
        seed: seedNumberForWire(room.seedStr),
        seed64: room.seedStr,
        biome: room.biome,
        maxPlayers: MAX_PLAYERS,
        peers: room.slots.size,
        peerSlots,
      });
    }
  }

  function forwardBinaryWithImpairment(sender, payloadBuf) {
    if (!sender.roomCode) return;
    const room = rooms.get(sender.roomCode);
    if (!room) return;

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
        wsSendBinary(peer, payloadBuf);
      } else {
        const copy = Buffer.from(payloadBuf);
        const timer = setTimeout(() => {
          pendingTimers.delete(timer);
          wsSendBinary(peer, copy);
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
        room.seedStr = normalizeSeed(msg.seed64 ?? msg.seed, seedNumberForWire(room.seedStr));
      }
      if (msg.biome !== undefined) {
        room.biome = normalizeBiome(msg.biome);
      }
      const peerSlots = Array.from(room.slots.keys()).sort((a, b) => a - b);
      for (const peer of room.slots.values()) {
        wsSendText(peer, {
          type: "start_match",
          room: room.code,
          hostSlot: room.hostSlot,
          seed: seedNumberForWire(room.seedStr),
          seed64: room.seedStr,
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
        room.seedStr = normalizeSeed(msg.seed64 ?? msg.seed, seedNumberForWire(room.seedStr));
      }
      if (msg.biome !== undefined) {
        room.biome = normalizeBiome(msg.biome);
      }
      for (const peer of room.slots.values()) {
        wsSendText(peer, {
          type: "world_updated",
          room: room.code,
          seed: seedNumberForWire(room.seedStr),
          seed64: room.seedStr,
          biome: room.biome,
        });
      }
    }
  }

  const server = http.createServer((req, res) => {
    const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
    let pathname;
    try {
      pathname = decodeURIComponent(reqUrl.pathname);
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
      const code = generateRoomCode(codeRand);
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

  server.on("upgrade", (req, socket) => {
    const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
    if (reqUrl.pathname !== "/ws") {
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
