#!/usr/bin/env node
// `web/net_client.js` against a live lobby: a WebRTC peer may only send packets for its own slot, and input
// bundles carry the match number so inputs from before a restart are never applied to the new match.

import assert from "node:assert/strict";
import { createLobbyServer } from "../web/lobby_server.mjs";
import { PoraNetClient } from "../web/net_client.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const lobby = createLobbyServer({ port: 0, quiet: true });
const { port } = await lobby.listen();

function makeClient() {
  const got = [];
  const starts = [];
  const left = [];
  const net = new PoraNetClient({
    wsUrl: `ws://127.0.0.1:${port}/ws`,
    transportPref: "relay",
    onBinaryPacket: (bytes) => got.push(Uint8Array.from(bytes)),
    onMatchStart: (m) => starts.push(m),
    onPeerLeft: (slot) => left.push(slot),
  });
  return { net, got, starts, left };
}
const bundle = (sender, marker) => {
  const p = new Uint8Array(20);
  p.set([1, sender, 1, 1]);
  p[13] = marker;
  return p;
};
// A data channel stand-in, so the test needs no WebRTC stack
function fakeChannel(net, remoteSlot) {
  const dc = new EventTarget();
  net.mesh.set(remoteSlot, { pc: null, dc: null, dcOpen: false, iceQueue: [], fallbackTimer: null });
  net._bindDataChannel(remoteSlot, dc);
  return (bytes) => dc.dispatchEvent(Object.assign(new Event("message"), { data: bytes.buffer.slice(0) }));
}

try {
  const a = makeClient();
  const b = makeClient();
  await a.net.joinRoom("PRAB-2345", 2026);
  await sleep(50);
  await b.net.joinRoom("PRAB-2345", 1);
  await sleep(100);
  assert.deepEqual([a.net.slot, b.net.slot], [0, 1]);
  assert.equal(b.starts.length, 1);

  b.net.sendBinary(bundle(1, 1));
  await sleep(50);
  assert.deepEqual(a.got.map((p) => p[13]), [1], "input for the running match is delivered");

  a.net.startMatch();
  await sleep(50);
  assert.equal(b.starts.length, 2);
  b.net.sendBinary(bundle(1, 2));
  await sleep(50);
  assert.deepEqual(a.got.map((p) => p[13]), [1, 2], "input after a restart is delivered");
  assert.equal(a.got[1][3], 2, "input bundle carries the match number");

  const fromSlot1 = fakeChannel(a.net, 1);
  a.got.length = 0;
  const p2p = (sender, epoch, marker) => { const p = bundle(sender, marker); p[3] = epoch; fromSlot1(p); };
  p2p(1, 2, 10);
  p2p(2, 2, 11); // slot 1 pretends to be slot 2
  p2p(1, 1, 12); // sent before the restart
  fromSlot1(Uint8Array.from([7, 0, 0])); // slot 1 says slot 0 left
  fromSlot1(Uint8Array.from([8, 1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0])); // leave reports count only in the lobby's order
  assert.deepEqual(a.got.map((p) => p[13]), [10]);

  assert.deepEqual(b.starts.at(-1).peerSlots, [0, 1]);
  a.net.leaveRoom();
  await sleep(50);
  assert.deepEqual([b.left, b.net.hostSlot], [[0], 1], "the player who stays becomes the host");
  b.net.leaveRoom();
  console.log("net client: passed");
} finally {
  await lobby.close();
}
process.exit(0);
