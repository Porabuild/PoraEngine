// Pora Engine — Browser Play-With-Friends 4-Player WebRTC Mesh Net Client (`web/net_client.js`)
// Supports direct P2P 4-player WebRTC `RTCDataChannel` mesh (`slot 0..3`, `ordered: false, maxRetransmits: 0`)
// via targeted SDP/ICE signaling over `web/lobby_server.mjs` with automatic zero-config WebSocket
// binary relay fallback. Host-authoritative locked u32 `seed` + `biome` propagated across all peers.
// All wire input/ping/pong/audit framing executes in compiled Blood WASM32 (`pora_web.wasm`).

export const TRANSPORT_LOCAL = 0;
export const TRANSPORT_WEBRTC = 1;
export const TRANSPORT_WEBTRANSPORT = 2;
export const TRANSPORT_WS_RELAY = 3;
export const MAX_PLAYERS = 4;

// These packets carry the sender's slot in byte 1 and the match number from `start_match` in byte 3.
const WIRE_INPUT_BUNDLE = 1;
const WIRE_HELLO = 2;
const WIRE_CHECKSUM_AUDIT = 6;
const WIRE_LEAVE = 7;
const WIRE_LEAVE_REPORT = 8;

const isMatchPacket = (b) => b[0] === WIRE_INPUT_BUNDLE || b[0] === WIRE_LEAVE_REPORT || b[0] === WIRE_CHECKSUM_AUDIT;

export class PoraNetClient {
  constructor(opts = {}) {
    const rawWsUrl = typeof opts.wsUrl === "string" ? opts.wsUrl.trim() : "";
    this.wsUrl = rawWsUrl || `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
    this.transportPref = opts.transportPref || "auto"; // "auto" | "webrtc" | "relay"
    this.onStateChange = opts.onStateChange || (() => {});
    this.onBinaryPacket = opts.onBinaryPacket || (() => {});
    this.onMatchStart = opts.onMatchStart || (() => {});
    this.onWorldUpdate = opts.onWorldUpdate || (() => {});
    this.onPeerLeft = opts.onPeerLeft || (() => {});
    this.onDisconnected = opts.onDisconnected || (() => {});
    this.onError = opts.onError || (() => {});

    this.ws = null;
    // Keyed by remote slot (0..3) -> { pc, dc, dcOpen, iceQueue, fallbackTimer }
    this.mesh = new Map();
    this.dcOpen = false;

    this.roomCode = null;
    this.slot = -1;
    this.hostSlot = 0;
    this.seed = 2026;
    this.seed64 = "2026";
    this.biome = 0;
    this.matchEpoch = 0;
    this.peers = 0;
    this.peerSlots = [];
    this.connected = false;
    this.impairment = { rttMs: 0, jitterMs: 0, lossPct: 0, reorderPct: 0, forceRelay: false };
    this.activeTransport = TRANSPORT_WS_RELAY;

    this.packetsSent = 0;
    this.packetsReceived = 0;
    this.bytesSent = 0;
    this.bytesReceived = 0;
    this.disconnectCount = 0;
    this.leaving = false;
  }

  transportName() {
    if (this.activeTransport === TRANSPORT_WEBRTC) return "WebRTC P2P";
    if (this.activeTransport === TRANSPORT_WEBTRANSPORT) return "WebTransport";
    if (this.activeTransport === TRANSPORT_WS_RELAY) return "WS Relay";
    return "Local";
  }

  _recomputeTransport() {
    let openDc = 0;
    for (const entry of this.mesh.values()) {
      if (entry.dcOpen && entry.dc && entry.dc.readyState === "open") openDc++;
    }
    this.dcOpen = openDc > 0;
    this.activeTransport = openDc > 0 ? TRANSPORT_WEBRTC : TRANSPORT_WS_RELAY;
  }

  _emitState() {
    this._recomputeTransport();
    this.onStateChange({
      connected: this.connected,
      roomCode: this.roomCode,
      slot: this.slot,
      hostSlot: this.hostSlot,
      seed: this.seed,
      seed64: this.seed64,
      biome: this.biome,
      maxPlayers: MAX_PLAYERS,
      peers: this.peers,
      peerSlots: [...this.peerSlots],
      transport: this.activeTransport,
      transportName: this.transportName(),
      dcOpen: this.dcOpen,
      impairment: this.impairment,
      packetsSent: this.packetsSent,
      packetsReceived: this.packetsReceived,
      disconnectCount: this.disconnectCount,
    });
  }

  connect() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return Promise.resolve();
    }
    this.leaving = false;
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.wsUrl);
      ws.binaryType = "arraybuffer";
      this.ws = ws;

      const onOpen = () => {
        this.connected = true;
        this._emitState();
        resolve();
      };
      const onError = (ev) => {
        if (!this.connected) reject(new Error("WebSocket signaling connection failed"));
        this.onError(String(ev?.message || "WebSocket error"));
      };

      ws.addEventListener("open", onOpen, { once: true });
      ws.addEventListener("error", onError);
      ws.addEventListener("close", () => {
        const wasConnected = this.connected;
        this.connected = false;
        this._teardownAllPeers();
        if (wasConnected && !this.leaving) {
          this.disconnectCount++;
        }
        this._emitState();
        if (wasConnected && !this.leaving) this.onDisconnected();
      });
      ws.addEventListener("message", (ev) => {
        if (typeof ev.data === "string") {
          this._handleSignalMessage(ev.data);
        } else if (ev.data instanceof ArrayBuffer) {
          this._receiveBinary(new Uint8Array(ev.data), TRANSPORT_WS_RELAY);
        }
      });
    });
  }

  async createRoom(customRoom = null, seed = null, biome = 0) {
    await this.connect();
    const seedStr = seed !== null && seed !== undefined ? String(seed) : undefined;
    this._sendJson({
      type: "create_room",
      room: customRoom || undefined,
      seed: typeof seed === "number" ? seed : undefined,
      seed64: seedStr,
      biome: biome | 0,
    });
  }

  async joinRoom(roomCode, seed = null, biome = 0) {
    await this.connect();
    const seedStr = seed !== null && seed !== undefined ? String(seed) : undefined;
    this._sendJson({
      type: "join_room",
      room: roomCode,
      seed: typeof seed === "number" ? seed : undefined,
      seed64: seedStr,
      biome: biome | 0,
    });
  }

  startMatch(seed = null, biome = null) {
    if (!this.roomCode) return;
    const useSeed = seed !== null && seed !== undefined ? seed : this.seed;
    const useBiome = biome !== null && biome !== undefined ? (biome | 0) : this.biome;
    this._sendJson({
      type: "start_match",
      seed: Number(useSeed) >>> 0,
      seed64: String(useSeed),
      biome: useBiome,
    });
  }

  setWorld(seed, biome) {
    if (!this.roomCode || this.slot !== this.hostSlot) return;
    this._sendJson({
      type: "set_world",
      seed: Number(seed) >>> 0,
      seed64: String(seed),
      biome: biome | 0,
    });
  }

  leaveRoom() {
    this.leaving = true;
    this._teardownAllPeers();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this._sendJson({ type: "leave_room" });
      this.ws.close();
    }
    this.ws = null;
    this.roomCode = null;
    this.slot = -1;
    this.peers = 0;
    this.peerSlots = [];
    this.connected = false;
    this._emitState();
  }

  _receiveBinary(bytes, transport) {
    if (this.matchEpoch > 0 && isMatchPacket(bytes) && bytes[3] !== this.matchEpoch) return;
    this.packetsReceived++;
    this.bytesReceived += bytes.byteLength;
    this.onBinaryPacket(bytes, transport);
  }

  // Writes the match number into match packets, so `uint8View` must be the caller's own copy.
  sendBinary(uint8View) {
    if (!this.roomCode || !uint8View || uint8View.byteLength === 0) return false;
    if (this.matchEpoch > 0 && isMatchPacket(uint8View)) uint8View[3] = this.matchEpoch;
    let sent = false;
    let dcDelivered = 0;
    for (const entry of this.mesh.values()) {
      if (entry.dcOpen && entry.dc && entry.dc.readyState === "open") {
        try {
          entry.dc.send(uint8View);
          dcDelivered++;
          sent = true;
        } catch {
          entry.dcOpen = false;
        }
      }
    }
    const remoteTargets = Math.max(0, this.peers - 1);
    const needRelay = remoteTargets === 0 || dcDelivered < remoteTargets;
    if (needRelay && this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(uint8View);
      sent = true;
    }
    if (sent) {
      this.packetsSent++;
      this.bytesSent += uint8View.byteLength;
    }
    return sent;
  }

  // Through the lobby only: it delivers these to everybody in one order, which a direct channel cannot promise.
  sendLeaveReport(bytes) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(bytes);
  }

  _sendJson(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(obj));
    }
  }

  _shouldAttemptWebRtc() {
    if (this.transportPref === "relay") return false;
    if (this.transportPref === "webrtc") return typeof RTCPeerConnection === "function";
    if (this.impairment.forceRelay) return false;
    return typeof RTCPeerConnection === "function";
  }

  _handleSignalMessage(raw) {
    let msg;
    try {
      msg = JSON.parse(raw);
    } catch {
      return;
    }
    if (msg.type === "error") {
      this.onError(msg.message || msg.code || "Lobby error");
      return;
    }
    if (msg.type === "room_joined") {
      this.matchEpoch = 0;
      this.roomCode = msg.room;
      this.slot = msg.slot | 0;
      this.hostSlot = msg.hostSlot ?? 0;
      this.seed = msg.seed || 2026;
      this.seed64 = msg.seed64 ? String(msg.seed64) : String(this.seed);
      this.biome = msg.biome ?? 0;
      this.peers = msg.peers || 1;
      this.peerSlots = Array.isArray(msg.peerSlots) ? msg.peerSlots : [this.slot];
      this.impairment = msg.impairment || this.impairment;
      this._emitState();
      if (this.peers >= 2 && this.slot === this.hostSlot) {
        this.startMatch(this.seed64, this.biome);
      }
      return;
    }
    if (msg.type === "peer_joined") {
      this.peers = msg.peers || this.peers + 1;
      this.peerSlots = Array.isArray(msg.peerSlots) ? msg.peerSlots : this.peerSlots;
      const remoteSlot = msg.slot | 0;
      this._emitState();
      // Deterministic glare-free mesh: lower slot always initiates offer to higher slot
      if (remoteSlot !== this.slot && this.slot >= 0 && this.slot < remoteSlot && this._shouldAttemptWebRtc()) {
        this._initiateWebRtcOffer(remoteSlot).catch(() => this._fallbackPeerToRelay(remoteSlot));
      }
      if (this.slot === this.hostSlot && this.peers >= 2) {
        this.startMatch(this.seed64, this.biome);
      }
      return;
    }
    if (msg.type === "peer_left") {
      this.peers = msg.peers || 1;
      const leftSlot = msg.slot | 0;
      this.peerSlots = this.peerSlots.filter((s) => s !== leftSlot);
      this.hostSlot = msg.hostSlot ?? this.hostSlot;
      this._teardownPeer(leftSlot);
      this._emitState();
      this.onPeerLeft(leftSlot);
      return;
    }
    if (msg.type === "start_match") {
      this.matchEpoch = msg.epoch | 0;
      this.hostSlot = msg.hostSlot ?? this.hostSlot;
      this.seed = msg.seed || this.seed;
      this.seed64 = msg.seed64 ? String(msg.seed64) : String(this.seed);
      this.biome = msg.biome ?? this.biome;
      this.peers = msg.peers || Math.max(this.peers, 2);
      if (Array.isArray(msg.peerSlots)) this.peerSlots = msg.peerSlots;
      this._emitState();
      this.onMatchStart({
        roomCode: this.roomCode,
        slot: this.slot,
        seed: this.seed,
        seed64: this.seed64,
        biome: this.biome,
        peers: this.peers,
        peerSlots: [...this.peerSlots],
      });
      return;
    }
    if (msg.type === "world_updated") {
      this.seed = msg.seed || this.seed;
      this.seed64 = msg.seed64 ? String(msg.seed64) : String(this.seed);
      this.biome = msg.biome ?? this.biome;
      this._emitState();
      this.onWorldUpdate({ seed: this.seed, seed64: this.seed64, biome: this.biome });
      return;
    }
    if (msg.type === "signal" && msg.payload) {
      if (!this._shouldAttemptWebRtc()) return;
      const fromSlot = typeof msg.from === "number" ? (msg.from | 0) : 0;
      this._handleWebRtcSignal(fromSlot, msg.payload).catch(() => this._fallbackPeerToRelay(fromSlot));
    }
  }

  _createPeerEntry(remoteSlot) {
    this._teardownPeer(remoteSlot);
    const isLocal = location.hostname === "127.0.0.1" || location.hostname === "localhost";
    const pc = new RTCPeerConnection({
      iceServers: isLocal ? [] : [{ urls: "stun:stun.l.google.com:19302" }],
    });
    const entry = { pc, dc: null, dcOpen: false, iceQueue: [], fallbackTimer: null };
    this.mesh.set(remoteSlot, entry);

    pc.addEventListener("icecandidate", (ev) => {
      if (ev.candidate) {
        this._sendJson({ type: "signal", to: remoteSlot, payload: { kind: "ice", candidate: ev.candidate } });
      }
    });
    pc.addEventListener("iceconnectionstatechange", () => {
      if (pc.iceConnectionState === "failed" || pc.iceConnectionState === "disconnected") {
        this._fallbackPeerToRelay(remoteSlot);
      }
    });
    pc.addEventListener("datachannel", (ev) => {
      this._bindDataChannel(remoteSlot, ev.channel);
    });

    // If direct P2P channel doesn't open within 2.5s (strict NAT / offline), stay smoothly on WS binary relay
    entry.fallbackTimer = setTimeout(() => {
      if (!entry.dcOpen) this._fallbackPeerToRelay(remoteSlot);
    }, 2500);

    return entry;
  }

  _bindDataChannel(remoteSlot, dc) {
    const entry = this.mesh.get(remoteSlot);
    if (!entry) return;
    entry.dc = dc;
    dc.binaryType = "arraybuffer";
    dc.addEventListener("open", () => {
      if (entry.fallbackTimer) {
        clearTimeout(entry.fallbackTimer);
        entry.fallbackTimer = null;
      }
      entry.dcOpen = true;
      this._emitState();
    });
    dc.addEventListener("close", () => {
      entry.dcOpen = false;
      this._emitState();
    });
    dc.addEventListener("error", () => this._fallbackPeerToRelay(remoteSlot));
    dc.addEventListener("message", (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const bytes = new Uint8Array(ev.data);
        // The lobby checks slots on the relay path; on a direct channel this client has to.
        const claimed = bytes[0] === WIRE_HELLO ? bytes[3] : isMatchPacket(bytes) || bytes[0] === WIRE_LEAVE ? bytes[1] : remoteSlot;
        if (claimed === remoteSlot && bytes[0] !== WIRE_LEAVE_REPORT) this._receiveBinary(bytes, TRANSPORT_WEBRTC);
      }
    });
  }

  async _initiateWebRtcOffer(remoteSlot) {
    const entry = this._createPeerEntry(remoteSlot);
    const dc = entry.pc.createDataChannel(`pora-net-${this.slot}-${remoteSlot}`, { ordered: false, maxRetransmits: 0 });
    this._bindDataChannel(remoteSlot, dc);
    const offer = await entry.pc.createOffer();
    await entry.pc.setLocalDescription(offer);
    this._sendJson({ type: "signal", to: remoteSlot, payload: { kind: "offer", sdp: offer } });
  }

  async _handleWebRtcSignal(fromSlot, payload) {
    if (payload.kind === "offer") {
      const entry = this._createPeerEntry(fromSlot);
      await entry.pc.setRemoteDescription(new RTCSessionDescription(payload.sdp));
      for (const c of entry.iceQueue) await entry.pc.addIceCandidate(new RTCIceCandidate(c));
      entry.iceQueue = [];
      const answer = await entry.pc.createAnswer();
      await entry.pc.setLocalDescription(answer);
      this._sendJson({ type: "signal", to: fromSlot, payload: { kind: "answer", sdp: answer } });
    } else if (payload.kind === "answer") {
      const entry = this.mesh.get(fromSlot);
      if (!entry) return;
      await entry.pc.setRemoteDescription(new RTCSessionDescription(payload.sdp));
      for (const c of entry.iceQueue) await entry.pc.addIceCandidate(new RTCIceCandidate(c));
      entry.iceQueue = [];
    } else if (payload.kind === "ice" && payload.candidate) {
      const entry = this.mesh.get(fromSlot);
      if (!entry) return;
      if (entry.pc.remoteDescription) {
        await entry.pc.addIceCandidate(new RTCIceCandidate(payload.candidate));
      } else {
        entry.iceQueue.push(payload.candidate);
      }
    }
  }

  _fallbackPeerToRelay(remoteSlot) {
    const entry = this.mesh.get(remoteSlot);
    if (!entry) return;
    if (entry.fallbackTimer) {
      clearTimeout(entry.fallbackTimer);
      entry.fallbackTimer = null;
    }
    entry.dcOpen = false;
    this._emitState();
  }

  _teardownPeer(remoteSlot) {
    const entry = this.mesh.get(remoteSlot);
    if (!entry) return;
    if (entry.fallbackTimer) {
      clearTimeout(entry.fallbackTimer);
      entry.fallbackTimer = null;
    }
    try { entry.dc?.close(); } catch {}
    try { entry.pc?.close(); } catch {}
    this.mesh.delete(remoteSlot);
  }

  _teardownAllPeers() {
    for (const remoteSlot of Array.from(this.mesh.keys())) {
      this._teardownPeer(remoteSlot);
    }
    this._recomputeTransport();
  }
}
