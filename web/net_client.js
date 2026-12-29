// Pora Engine — Browser Play-With-Friends Net Client (`web/net_client.js`)
// Supports direct P2P WebRTC `RTCDataChannel` (`ordered: false, maxRetransmits: 0`) via SDP/ICE
// signaling over `web/lobby_server.mjs` with automatic zero-config WebSocket binary relay fallback.
// All wire input/ping/pong/audit framing executes in compiled Blood WASM32 (`pora_web.wasm`).

export const TRANSPORT_LOCAL = 0;
export const TRANSPORT_WEBRTC = 1;
export const TRANSPORT_WEBTRANSPORT = 2;
export const TRANSPORT_WS_RELAY = 3;

export class PoraNetClient {
  constructor(opts = {}) {
    const rawWsUrl = typeof opts.wsUrl === "string" ? opts.wsUrl.trim() : "";
    this.wsUrl = rawWsUrl || `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
    this.transportPref = opts.transportPref || "auto"; // "auto" | "webrtc" | "relay"
    this.onStateChange = opts.onStateChange || (() => {});
    this.onBinaryPacket = opts.onBinaryPacket || (() => {});
    this.onMatchStart = opts.onMatchStart || (() => {});
    this.onError = opts.onError || (() => {});

    this.ws = null;
    this.pc = null;
    this.dc = null;
    this.dcOpen = false;
    this.dcFallbackTimer = null;

    this.roomCode = null;
    this.slot = -1;
    this.seed = 2026;
    this.peers = 0;
    this.connected = false;
    this.impairment = { rttMs: 0, jitterMs: 0, lossPct: 0, reorderPct: 0, forceRelay: false };
    this.activeTransport = TRANSPORT_WS_RELAY;

    this.packetsSent = 0;
    this.packetsReceived = 0;
    this.bytesSent = 0;
    this.bytesReceived = 0;
    this.disconnectCount = 0;
    this.leaving = false;
    this.iceQueue = [];
  }

  transportName() {
    if (this.activeTransport === TRANSPORT_WEBRTC) return "WebRTC P2P";
    if (this.activeTransport === TRANSPORT_WEBTRANSPORT) return "WebTransport";
    if (this.activeTransport === TRANSPORT_WS_RELAY) return "WS Relay";
    return "Local";
  }

  _emitState() {
    this.onStateChange({
      connected: this.connected,
      roomCode: this.roomCode,
      slot: this.slot,
      seed: this.seed,
      peers: this.peers,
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
        this._teardownPeerConnection();
        if (wasConnected && !this.leaving) {
          this.disconnectCount++;
        }
        this._emitState();
      });
      ws.addEventListener("message", (ev) => {
        if (typeof ev.data === "string") {
          this._handleSignalMessage(ev.data);
        } else if (ev.data instanceof ArrayBuffer) {
          const bytes = new Uint8Array(ev.data);
          this.packetsReceived++;
          this.bytesReceived += bytes.byteLength;
          this.onBinaryPacket(bytes, TRANSPORT_WS_RELAY);
        }
      });
    });
  }

  async createRoom(customRoom = null, seed = null) {
    await this.connect();
    this._sendJson({ type: "create_room", room: customRoom || undefined, seed: seed || undefined });
  }

  async joinRoom(roomCode, seed = null) {
    await this.connect();
    this._sendJson({ type: "join_room", room: roomCode, seed: seed || undefined });
  }

  startMatch(seed = null) {
    if (!this.roomCode) return;
    this._sendJson({ type: "start_match", seed: seed || this.seed });
  }

  leaveRoom() {
    this.leaving = true;
    this._teardownPeerConnection();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this._sendJson({ type: "leave_room" });
      this.ws.close();
    }
    this.ws = null;
    this.roomCode = null;
    this.slot = -1;
    this.peers = 0;
    this.connected = false;
    this._emitState();
  }

  sendBinary(uint8View) {
    if (!this.roomCode || !uint8View || uint8View.byteLength === 0) return false;
    // Prefer direct P2P unreliable unordered RTCDataChannel unless server/pref requests relay
    if (this.activeTransport === TRANSPORT_WEBRTC && this.dc && this.dc.readyState === "open") {
      try {
        this.dc.send(uint8View);
        this.packetsSent++;
        this.bytesSent += uint8View.byteLength;
        return true;
      } catch {
        // Automatic seamless fallback to WS binary relay
        this.dcOpen = false;
        this.activeTransport = TRANSPORT_WS_RELAY;
        this._emitState();
      }
    }
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(uint8View);
      this.packetsSent++;
      this.bytesSent += uint8View.byteLength;
      return true;
    }
    return false;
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
      this.roomCode = msg.room;
      this.slot = msg.slot;
      this.seed = msg.seed || 2026;
      this.peers = msg.peers || 1;
      this.impairment = msg.impairment || this.impairment;
      this.activeTransport = TRANSPORT_WS_RELAY;
      this._emitState();
      if (this.peers >= 2 && this.slot === 0) {
        if (this._shouldAttemptWebRtc()) {
          this._initiateWebRtcOffer().catch(() => this._fallbackToRelay());
        }
        this.startMatch(this.seed);
      }
      return;
    }
    if (msg.type === "peer_joined") {
      this.peers = msg.peers || this.peers + 1;
      this._emitState();
      if (this.slot === 0 && this.peers >= 2) {
        if (this._shouldAttemptWebRtc()) {
          this._initiateWebRtcOffer().catch(() => this._fallbackToRelay());
        }
        // Host auto-starts synchronized co-op match as soon as friend joins!
        this.startMatch(this.seed);
      }
      return;
    }
    if (msg.type === "peer_left") {
      this.peers = msg.peers || 1;
      this._teardownPeerConnection();
      this._emitState();
      return;
    }
    if (msg.type === "start_match") {
      this.seed = msg.seed || this.seed;
      this.peers = msg.peers || Math.max(this.peers, 2);
      this._emitState();
      this.onMatchStart({ roomCode: this.roomCode, slot: this.slot, seed: this.seed, peers: this.peers });
      return;
    }
    if (msg.type === "signal" && msg.payload) {
      if (!this._shouldAttemptWebRtc()) return;
      this._handleWebRtcSignal(msg.payload).catch(() => this._fallbackToRelay());
    }
  }

  _createPeerConnection() {
    this._teardownPeerConnection();
    const isLocal = location.hostname === "127.0.0.1" || location.hostname === "localhost";
    const pc = new RTCPeerConnection({
      iceServers: isLocal ? [] : [{ urls: "stun:stun.l.google.com:19302" }],
    });
    this.pc = pc;
    this.iceQueue = [];

    pc.addEventListener("icecandidate", (ev) => {
      if (ev.candidate) {
        this._sendJson({ type: "signal", payload: { kind: "ice", candidate: ev.candidate } });
      }
    });
    pc.addEventListener("iceconnectionstatechange", () => {
      if (pc.iceConnectionState === "failed" || pc.iceConnectionState === "disconnected") {
        this._fallbackToRelay();
      }
    });
    pc.addEventListener("datachannel", (ev) => {
      this._bindDataChannel(ev.channel);
    });

    // If direct P2P channel doesn't open within 2.5s (strict NAT / offline), stay smoothly on WS binary relay
    this.dcFallbackTimer = setTimeout(() => {
      if (!this.dcOpen) this._fallbackToRelay();
    }, 2500);

    return pc;
  }

  _bindDataChannel(dc) {
    this.dc = dc;
    dc.binaryType = "arraybuffer";
    dc.addEventListener("open", () => {
      if (this.dcFallbackTimer) {
        clearTimeout(this.dcFallbackTimer);
        this.dcFallbackTimer = null;
      }
      this.dcOpen = true;
      this.activeTransport = TRANSPORT_WEBRTC;
      this._emitState();
    });
    dc.addEventListener("close", () => {
      this.dcOpen = false;
      this.activeTransport = TRANSPORT_WS_RELAY;
      this._emitState();
    });
    dc.addEventListener("error", () => this._fallbackToRelay());
    dc.addEventListener("message", (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const bytes = new Uint8Array(ev.data);
        this.packetsReceived++;
        this.bytesReceived += bytes.byteLength;
        this.onBinaryPacket(bytes, TRANSPORT_WEBRTC);
      }
    });
  }

  async _initiateWebRtcOffer() {
    const pc = this._createPeerConnection();
    // Unreliable, unordered UDP-style DataChannel (matches GGPO/Quake netcode semantics!)
    const dc = pc.createDataChannel("pora-net", { ordered: false, maxRetransmits: 0 });
    this._bindDataChannel(dc);
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    this._sendJson({ type: "signal", payload: { kind: "offer", sdp: offer } });
  }

  async _handleWebRtcSignal(payload) {
    if (payload.kind === "offer") {
      const pc = this._createPeerConnection();
      await pc.setRemoteDescription(new RTCSessionDescription(payload.sdp));
      for (const c of this.iceQueue) await pc.addIceCandidate(new RTCIceCandidate(c));
      this.iceQueue = [];
      const answer = await pc.createAnswer();
      await pc.setLocalDescription(answer);
      this._sendJson({ type: "signal", payload: { kind: "answer", sdp: answer } });
    } else if (payload.kind === "answer" && this.pc) {
      await this.pc.setRemoteDescription(new RTCSessionDescription(payload.sdp));
      for (const c of this.iceQueue) await this.pc.addIceCandidate(new RTCIceCandidate(c));
      this.iceQueue = [];
    } else if (payload.kind === "ice" && payload.candidate) {
      if (this.pc && this.pc.remoteDescription) {
        await this.pc.addIceCandidate(new RTCIceCandidate(payload.candidate));
      } else {
        this.iceQueue.push(payload.candidate);
      }
    }
  }

  _fallbackToRelay() {
    if (this.dcFallbackTimer) {
      clearTimeout(this.dcFallbackTimer);
      this.dcFallbackTimer = null;
    }
    this.dcOpen = false;
    this.activeTransport = TRANSPORT_WS_RELAY;
    this._emitState();
  }

  _teardownPeerConnection() {
    if (this.dcFallbackTimer) {
      clearTimeout(this.dcFallbackTimer);
      this.dcFallbackTimer = null;
    }
    try { this.dc?.close(); } catch {}
    try { this.pc?.close(); } catch {}
    this.dc = null;
    this.pc = null;
    this.dcOpen = false;
    this.activeTransport = TRANSPORT_WS_RELAY;
  }
}
