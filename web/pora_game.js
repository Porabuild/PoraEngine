// Runs any `pora_game.Game` compiled to WebAssembly. Knows nothing about the game itself.
// Address options: ?game=URL of the .wasm, ?seed=N, ?script=TEXT (played at once, then the game stands still, for tests),
// ?w=&h= for a fixed picture size.
import { createFixedStepClock } from "./fixed_step.js";
import { createMeshPool, createRenderBackend, MAX_INSTANCES, MAX_LIGHTS, MAX_MESH_ASSETS, UNIFORM_FLOATS } from "./pora_renderer.js";
import { createSound } from "./pora_sound.js";

const READ = { uniforms: 0, instances: 1, lights: 2, vertices: 3, indices: 4, meshes: 5, skinWeights: 6, flat: 7, art: 8, bones: 11, meshSizes: 12, lampDraws: 13, lampInstances: 14 };
const TEXT_BYTES = 1 << 20;
// `MAX_FLAT` and `MAX_ART_PIXELS` in `packages/pora_game/flat.blood`
const MAX_FLAT = 16384, MAX_ART_PIXELS = 1 << 20;
// `MAX_LAMP_INSTANCES` in `packages/pora_game/lamps.blood`
const MAX_LAMP_INSTANCES = 16384;
const params = new URLSearchParams(location.search);
const message = document.getElementById("message");
const canvas = document.getElementById("view");

/** Browser key code -> the engine's key name; letters, digits and arrows follow a rule. */
const KEY_NAMES = {
  Space: "Space", Enter: "Enter", Tab: "Tab", ShiftLeft: "Shift", ShiftRight: "Shift", ControlLeft: "Ctrl", ControlRight: "Ctrl",
};
function keyName(code) {
  return KEY_NAMES[code] || /^Key([A-Z])$/.exec(code)?.[1] || code.replace(/^Digit(\d)$/, "Num$1").replace(/^Arrow/, "");
}

/** The game's exports as plain functions. Memory can move when the game allocates, so views are made for each use. */
function bindGame(ex) {
  ex.__wasm_call_ctors?.();
  const enc = new TextEncoder(), dec = new TextDecoder();
  const words = { ptr: 0, len: 0 };
  const textPtr = ex.blood_alloc(TEXT_BYTES, 16) >>> 0;
  const inputPtr = ex.blood_alloc(40, 16) >>> 0;
  let handle = 0n;
  const reserve = (len) => {
    if (len <= words.len) return;
    words.ptr = ex.blood_alloc(len * 4, 16) >>> 0;
    words.len = len;
  };
  reserve(MAX_INSTANCES * 16);
  return {
    create(seed) {
      handle = ex.pora_game_create(seed >>> 0);
      if (!handle) throw new Error("the game did not start");
    },
    /** @returns {boolean} whether the game wants the pointer captured */
    frame(steps, held, mouse, sticks, width, height) {
      const u = new Uint32Array(ex.memory.buffer, inputPtr, 10), f = new Float32Array(ex.memory.buffer, inputPtr, 10);
      u[0] = Number(held & 0xffffffffn); u[1] = Number(held >> 32n);
      f[2] = mouse.dx; f[3] = mouse.dy; f[4] = mouse.x; f[5] = mouse.y;
      f.set(sticks, 6);
      return ex.pora_game_frame(handle, steps, inputPtr, 10, width, height) === 1;
    },
    /** A copy, as the 32-bit words the GPU reads. */
    read(what, most) {
      reserve(most);
      const n = ex.pora_game_read(handle, what, words.ptr, words.len) >>> 0;
      return new Uint32Array(ex.memory.buffer, words.ptr, n).slice();
    },
    command(name, argument = "") {
      const a = enc.encode(name), b = enc.encode(argument);
      if (a.length + b.length > TEXT_BYTES / 2) throw new Error("the text is too long");
      new Uint8Array(ex.memory.buffer, textPtr, a.length).set(a);
      new Uint8Array(ex.memory.buffer, textPtr + a.length, b.length).set(b);
      const at = textPtr + TEXT_BYTES / 2;
      const n = ex.pora_game_command(handle, textPtr, a.length, textPtr + a.length, b.length, at, TEXT_BYTES / 2) >>> 0;
      if (n === 0) throw new Error(`the answer to '${name}' is too long`);
      const answer = dec.decode(new Uint8Array(ex.memory.buffer, at, n).slice());
      if (answer.startsWith("error ")) throw new Error(answer.slice(6));
      return answer.slice(3);
    },
  };
}

// Our name for each button of the browser's standard gamepad
const PAD_BUTTONS = ["PadA", "PadB", "PadX", "PadY", "PadL1", "PadR1", "PadL2", "PadR2", "", "PadStart", "", "", "PadUp", "PadDown", "PadLeft", "PadRight"];

/** Buttons and sticks of the first gamepad, up positive. */
function readGamepad(keyBits) {
  let held = 0n;
  const pad = [...(navigator.getGamepads?.() || [])].find((p) => p?.connected && p.mapping === "standard");
  if (!pad) return { held, sticks: [0, 0, 0, 0] };
  PAD_BUTTONS.forEach((name, i) => { if (name && pad.buttons[i]?.pressed) held |= keyBits.get(name); });
  return { held, sticks: [pad.axes[0], -pad.axes[1], pad.axes[2], -pad.axes[3]] };
}

/** Collects keys and mouse between frames, so a quick tap is never missed. */
function listen(keyBits) {
  let held = 0n, tapped = 0n, wantsPointer = false;
  const mouse = { dx: 0, dy: 0, x: 0, y: 0 };
  const down = (bit) => { held |= bit; tapped |= bit; };
  const bitOf = (e) => keyBits.get(keyName(e.code)) || 0n;
  addEventListener("keydown", (e) => {
    const bit = bitOf(e);
    if (!bit || e.metaKey) return;
    e.preventDefault();
    if (!e.repeat) down(bit);
  });
  addEventListener("keyup", (e) => { held &= ~bitOf(e); });
  // A key released while the page is in the background never reports it
  addEventListener("blur", () => { held = 0n; });
  const buttons = [keyBits.get("MouseLeft"), 0n, keyBits.get("MouseRight")];
  canvas.addEventListener("mousedown", (e) => {
    canvas.focus();
    if (wantsPointer && document.pointerLockElement !== canvas) { canvas.requestPointerLock()?.catch?.(() => {}); return; }
    down(buttons[e.button] || 0n);
  });
  addEventListener("mouseup", (e) => { held &= ~(buttons[e.button] || 0n); });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  addEventListener("mousemove", (e) => {
    if (!wantsPointer || document.pointerLockElement === canvas) { mouse.dx += e.movementX; mouse.dy += e.movementY; }
    mouse.x = (e.clientX / innerWidth) * 2 - 1;
    mouse.y = 1 - (e.clientY / innerHeight) * 2;
  });
  return {
    take() {
      const pad = readGamepad(keyBits);
      const out = { held: held | tapped | pad.held, mouse: { ...mouse }, sticks: pad.sticks };
      tapped = 0n; mouse.dx = 0; mouse.dy = 0;
      return out;
    },
    wantPointer(on) {
      if (!on && wantsPointer && document.pointerLockElement === canvas) document.exitPointerLock();
      wantsPointer = on;
    },
  };
}

/** The renderer draws one mesh at a time, so boxes of the same mesh must follow each other. */
function groupByMesh(instances, meshCount) {
  const f = new Float32Array(instances.buffer), n = instances.length / 16;
  const counts = new Uint32Array(MAX_MESH_ASSETS), offsets = new Uint32Array(MAX_MESH_ASSETS);
  const meshOf = (i) => Math.min(meshCount - 1, Math.max(0, Math.round(f[i * 16 + 7])));
  for (let i = 0; i < n; i++) counts[meshOf(i)]++;
  for (let m = 1; m < meshCount; m++) offsets[m] = offsets[m - 1] + counts[m - 1];
  const next = offsets.slice(), sorted = new Float32Array(f.length);
  for (let i = 0; i < n; i++) sorted.set(f.subarray(i * 16, i * 16 + 16), next[meshOf(i)]++ * 16);
  return { sorted, counts, offsets, n };
}

async function boot() {
  if (!navigator.gpu) throw new Error("This browser has no WebGPU. Use a current Chrome, Edge or Safari.");
  const wasmUrl = params.get("game") || "../out/game.wasm";
  const [wasm, adapter] = await Promise.all([fetch(wasmUrl), navigator.gpu.requestAdapter({ powerPreference: "high-performance" })]);
  if (!wasm.ok) throw new Error(`Cannot load ${wasmUrl} (${wasm.status}). Build the game for the browser first.`);
  if (!adapter) throw new Error("The browser found no graphics device.");
  const device = await adapter.requestDevice();
  let gpuError = "";
  device.addEventListener("uncapturederror", (e) => { gpuError ||= e.error.message; console.error(e.error.message); });
  device.lost.then((info) => { gpuError ||= `the graphics device was lost: ${info.message}`; });

  const { instance } = await WebAssembly.instantiate(await wasm.arrayBuffer(), {});
  const game = bindGame(instance.exports);
  game.create(Number(params.get("seed") || 1));
  const keyBits = new Map(game.command("keys").split(" ").map((name, i) => [name, 1n << BigInt(i)]));
  document.title = JSON.parse(game.command("save")).game;

  const bytes = (what, most) => new Uint8Array(game.read(what, most).buffer);
  const none = new Uint8Array(0);
  /** The meshes as they are now, and the renderer that draws them. A game builds characters while it runs. */
  const makeRenderer = async () => {
    const [version, vertices, indices, meshes, skinWeights] = game.read(READ.meshSizes, 6);
    const meshPool = createMeshPool(device, {
      vertsBytes: bytes(READ.vertices, vertices), idxsBytes: bytes(READ.indices, indices), descsBytes: bytes(READ.meshes, meshes), clustersBytes: none,
      skinWeightsBytes: bytes(READ.skinWeights, skinWeights), naniteClustersBytes: none, naniteTrisBytes: none,
    });
    const backend = await createRenderBackend(device, format, meshPool, null, { v4Ready: true, flatLayer: true });
    if (!backend.isV4 || !backend.flatLayer || !backend.rich) throw new Error("The renderer's shaders are missing or do not fit this browser.");
    return { version, meshPool, backend };
  };
  const ctx = canvas.getContext("webgpu"), format = navigator.gpu.getPreferredCanvasFormat();
  // Draws once without a step, so characters that are there from the start are built before the first picture
  game.frame(0, 0n, { dx: 0, dy: 0, x: 0, y: 0 }, [0, 0, 0, 0], 16, 9);
  let renderer = await makeRenderer(), making = false;
  ctx.configure({ device, format, alphaMode: "opaque" });

  const input = listen(keyBits), sound = createSound(game), clock = createFixedStepClock();
  const script = params.get("script");
  if (script !== null) game.command("play", script);
  const lightWords = new Float32Array(MAX_LIGHTS * 8);
  let last = performance.now(), frames = 0, artLength = 0, sized = null, lighting = "";

  const draw = (now) => {
    const fixed = Number(params.get("w")) > 0 && Number(params.get("h")) > 0;
    const scale = Math.min(devicePixelRatio || 1, 2);
    const width = fixed ? Number(params.get("w")) : Math.max(1, Math.round(innerWidth * scale));
    const height = fixed ? Number(params.get("h")) : Math.max(1, Math.round(innerHeight * scale));
    if (canvas.width !== width || canvas.height !== height || sized !== renderer) {
      sized = renderer;
      canvas.width = width; canvas.height = height;
      if (fixed) { canvas.style.width = `${width}px`; canvas.style.height = `${height}px`; }
      renderer.backend.resize(width, height);
    }
    const steps = script === null ? clock.advance((now - last) / 1000) : 0;
    last = now;
    const { held, mouse, sticks } = input.take();
    input.wantPointer(game.frame(steps, held, mouse, sticks, width, height));
    const sizes = game.read(READ.meshSizes, 6);
    if (sizes[0] !== renderer.version && !making) {
      making = true;
      makeRenderer().then((r) => { renderer = r; making = false; artLength = 0; }, (e) => { gpuError ||= e.message; });
    }
    const { backend, meshPool } = renderer;
    const uniforms = new Float32Array(game.read(READ.uniforms, UNIFORM_FLOATS).buffer);
    const { sorted, counts, offsets, n } = groupByMesh(game.read(READ.instances, MAX_INSTANCES * 16), meshPool.meshCount);
    lightWords.set(new Float32Array(game.read(READ.lights, MAX_LIGHTS * 8).buffer));
    sound.frame();
    const problem = game.command("problem");
    if (problem) { message.textContent = problem; gpuError ||= problem; return; }
    const art = game.read(READ.art, MAX_ART_PIXELS);
    backend.flatLayer.set(game.read(READ.flat, MAX_FLAT * 16), art.length === artLength ? null : art);
    artLength = art.length;
    backend.rich.setLamps(game.read(READ.lampDraws, MAX_LAMP_INSTANCES * 4), game.read(READ.lampInstances, MAX_LAMP_INSTANCES * 16));
    const bones = new Float32Array(game.read(READ.bones, sizes[5]).buffer);
    // The names that the native tools use; browsers have no ray tracing
    lighting = (uniforms[78] & 24) === 24 ? "rich" : "fast";
    backend.render(ctx, uniforms, sorted, n, lightWords, counts, offsets, null, 0, bones, bones.length / 12);
    frames++;
    if (gpuError) { message.textContent = `Drawing failed: ${gpuError}`; return; }
    requestAnimationFrame(draw);
  };
  message.textContent = "";
  canvas.focus();
  requestAnimationFrame(draw);

  // For tests and agents
  window.pora = {
    save: () => game.command("save"),
    load: (text) => { game.command("load", text); },
    play: (text) => { game.command("play", text); },
    status: () => ({ frames, lighting, error: gpuError, sound: sound.status() }),
  };
}

boot().catch((e) => {
  console.error(e);
  message.textContent = e.message;
  window.pora = { status: () => ({ frames: 0, error: e.message }) };
});
