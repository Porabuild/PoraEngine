// Pora Engine — Browser WebGPU + Blood WASM32 Runtime Host
// Runs the exact same compiled Blood game (`pora_web.wasm`) as native macOS Metal.

const MESH_COUNT = 6;
const MAX_INSTANCES = 4096;
const MAX_LIGHTS = 1024;
const UNIFORM_FLOATS = 80;
const UNIFORM_BYTES = 320;

function buildGeometry() {
  const verts = [];
  const indices = [];
  const ranges = [];

  const pushV = (px, py, pz, nx, ny, nz) => {
    const idx = verts.length / 6;
    verts.push(px, py, pz, nx, ny, nz);
    return idx;
  };
  const pushTri = (a, b, c) => indices.push(a, b, c);
  const quad = (p0, p1, p2, p3, n) => {
    const b = pushV(...p0, ...n);
    pushV(...p1, ...n);
    pushV(...p2, ...n);
    pushV(...p3, ...n);
    pushTri(b, b + 1, b + 2);
    pushTri(b, b + 2, b + 3);
  };

  const buildBox = () => {
    const start = indices.length;
    const h = 0.5;
    quad([-h,-h, h], [ h,-h, h], [ h, h, h], [-h, h, h], [ 0, 0, 1]);
    quad([ h,-h,-h], [-h,-h,-h], [-h, h,-h], [ h, h,-h], [ 0, 0,-1]);
    quad([ h,-h, h], [ h,-h,-h], [ h, h,-h], [ h, h, h], [ 1, 0, 0]);
    quad([-h,-h,-h], [-h,-h, h], [-h, h, h], [-h, h,-h], [-1, 0, 0]);
    quad([-h, h, h], [ h, h, h], [ h, h,-h], [-h, h,-h], [ 0, 1, 0]);
    quad([-h,-h,-h], [ h,-h,-h], [ h,-h, h], [-h,-h, h], [ 0,-1, 0]);
    return { first: start, count: indices.length - start };
  };

  const buildColumn = () => {
    const start = indices.length;
    const segs = 24;
    const base = verts.length / 6;
    for (let i = 0; i <= segs; i++) {
      const a = Math.PI * 2 * (i / segs);
      const flute = 1 - 0.055 * (0.5 + 0.5 * Math.cos(a * 12));
      const r = 0.44 * flute;
      const ca = Math.cos(a), sa = Math.sin(a);
      pushV(ca * r, -0.5, sa * r, ca, 0, sa);
      pushV(ca * r * 0.94, 0.5, sa * r * 0.94, ca, 0, sa);
    }
    for (let i = 0; i < segs; i++) {
      const k = base + i * 2;
      pushTri(k, k + 1, k + 2);
      pushTri(k + 1, k + 3, k + 2);
    }
    const topC = pushV(0, 0.5, 0, 0, 1, 0);
    for (let i = 0; i <= segs; i++) {
      const a = Math.PI * 2 * (i / segs);
      pushV(Math.cos(a) * 0.48, 0.5, Math.sin(a) * 0.48, 0, 1, 0);
    }
    for (let i = 0; i < segs; i++) pushTri(topC, topC + 1 + i + 1, topC + 1 + i);
    return { first: start, count: indices.length - start };
  };

  const buildSphere = (rings, sectors, capsule) => {
    const start = indices.length;
    const base = verts.length / 6;
    for (let r = 0; r <= rings; r++) {
      const phi = (r / rings) * Math.PI;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      for (let s = 0; s <= sectors; s++) {
        const theta = (s / sectors) * Math.PI * 2;
        const nx = sp * Math.cos(theta), ny = cp, nz = sp * Math.sin(theta);
        const y = capsule ? (ny * 0.30 + (ny >= 0 ? 0.20 : -0.20)) : (ny * 0.5);
        pushV(nx * 0.5, y, nz * 0.5, nx, ny, nz);
      }
    }
    const stride = sectors + 1;
    for (let r = 0; r < rings; r++) {
      for (let s = 0; s < sectors; s++) {
        const a = base + r * stride + s;
        const b = a + stride;
        pushTri(a, a + 1, b);
        pushTri(b, a + 1, b + 1);
      }
    }
    return { first: start, count: indices.length - start };
  };

  const buildCrystal = () => {
    const start = indices.length;
    const sides = 8;
    for (let i = 0; i < sides; i++) {
      const a0 = Math.PI * 2 * (i / sides), a1 = Math.PI * 2 * ((i + 1) / sides);
      const mid = 0.5 * (a0 + a1);
      const c0 = Math.cos(a0) * 0.5, s0 = Math.sin(a0) * 0.5;
      const c1 = Math.cos(a1) * 0.5, s1 = Math.sin(a1) * 0.5;
      const nx = Math.cos(mid) * 0.85, nz = Math.sin(mid) * 0.85;
      let b = pushV(0, 0.5, 0, nx, 0.52, nz);
      pushV(c1, 0, s1, nx, 0.52, nz);
      pushV(c0, 0, s0, nx, 0.52, nz);
      pushTri(b, b + 1, b + 2);
      b = pushV(0, -0.5, 0, nx, -0.52, nz);
      pushV(c0, 0, s0, nx, -0.52, nz);
      pushV(c1, 0, s1, nx, -0.52, nz);
      pushTri(b, b + 1, b + 2);
    }
    return { first: start, count: indices.length - start };
  };

  ranges.push(buildBox());
  ranges.push(buildColumn());
  ranges.push(buildSphere(14, 20, false));
  ranges.push(buildSphere(16, 20, true));
  ranges.push(buildCrystal());
  ranges.push(buildBox());

  return { verts: new Float32Array(verts), indices: new Uint32Array(indices), ranges };
}

function showError(msg) {
  const el = document.getElementById("error");
  el.style.display = "flex";
  el.innerHTML = `<div><h2>Pora Engine WebGPU</h2><p style="margin-top:8px;color:#f87171">${msg}</p></div>`;
}

async function boot() {
  const params = new URLSearchParams(window.location.search);
  const captureMode = params.get("capture") === "1";
  const seed = Number(params.get("seed") ?? 2026);
  const initialEnemies = Number(params.get("enemies") ?? 260);
  const captureTicks = Number(params.get("ticks") ?? 90);
  const initialDiagMode = Number(params.get("mode") ?? 0);
  const forcedW = Number(params.get("w") ?? 0);
  const forcedH = Number(params.get("h") ?? 0);

  if (captureMode) {
    for (const id of ["hud", "diag", "controls"]) {
      const el = document.getElementById(id);
      if (el) el.style.display = "none";
    }
  }

  if (!navigator.gpu) {
    showError("WebGPU is not available in this browser. Use Chrome 113+, Safari 26+, or Firefox with WebGPU enabled.");
    window.__PORA_CAPTURE_ERROR = "navigator.gpu unavailable";
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    showError("Failed to acquire a WebGPU adapter.");
    window.__PORA_CAPTURE_ERROR = "no WebGPU adapter";
    return;
  }
  const device = await adapter.requestDevice();

  const canvas = document.getElementById("viewport");
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();

  const [wasmRes, wgslSrc] = await Promise.all([
    fetch("./pora_web.wasm"),
    fetch("../shaders/arena_pbr.wgsl").then((r) => r.text()),
  ]);
  const { instance } = await WebAssembly.instantiate(await wasmRes.arrayBuffer(), {});
  const ex = instance.exports;
  if (typeof ex.__wasm_call_ctors === "function") ex.__wasm_call_ctors();

  const game = ex.pora_web_create(seed, initialEnemies);
  if (game === 0n) {
    showError("Failed to initialize Blood ArenaGame in WASM.");
    window.__PORA_CAPTURE_ERROR = "pora_web_create failed";
    return;
  }

  // Allocate persistent WASM scratch transfer buffers once (zero per-frame allocs!)
  const uPtr = ex.blood_alloc(UNIFORM_FLOATS * 4, 16) >>> 0;
  const iPtr = ex.blood_alloc(MAX_INSTANCES * 16 * 4, 16) >>> 0;
  const lPtr = ex.blood_alloc(MAX_LIGHTS * 8 * 4, 16) >>> 0;
  const sPtr = ex.blood_alloc(8 * 4, 16) >>> 0;
  const aPtr = ex.blood_alloc(64 * 4 * 4, 16) >>> 0;

  // WebAudio API procedural spatial synth (matches native miniaudio SFX voices 1:1)
  let audioCtx = null;
  const ensureWebAudio = () => {
    if (captureMode || audioCtx) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) audioCtx = new AC();
  };
  const playWebAudioEvent = (kind, dx, dz, pitch) => {
    if (!audioCtx || audioCtx.state !== "running") return;
    const dist = Math.hypot(dx, dz);
    const atten = 1.0 / (1.0 + 0.085 * dist * dist);
    if (atten < 0.03) return;
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    const pan = audioCtx.createStereoPanner ? audioCtx.createStereoPanner() : null;
    const p = Math.min(2.2, Math.max(0.5, pitch || 1.0));
    const dur = kind === 3 ? 0.15 : (kind === 5 || kind === 6) ? 0.13 : kind === 4 ? 0.10 : 0.07;
    if (kind === 1) { osc.type = "triangle"; osc.frequency.setValueAtTime(880 * p, now); osc.frequency.exponentialRampToValueAtTime(220 * p, now + dur); }
    else if (kind === 2) { osc.type = "square"; osc.frequency.setValueAtTime(240 * p, now); osc.frequency.exponentialRampToValueAtTime(90 * p, now + dur); }
    else if (kind === 3) { osc.type = "sine"; osc.frequency.setValueAtTime(145 * p, now); osc.frequency.exponentialRampToValueAtTime(55 * p, now + dur); }
    else if (kind === 4) { osc.type = "sine"; osc.frequency.setValueAtTime(587 * p, now); osc.frequency.setValueAtTime(880 * p, now + dur * 0.45); }
    else if (kind === 5) { osc.type = "triangle"; osc.frequency.setValueAtTime(180 * p, now); osc.frequency.exponentialRampToValueAtTime(60 * p, now + dur); }
    else { osc.type = "sawtooth"; osc.frequency.setValueAtTime(130 * p, now); osc.frequency.exponentialRampToValueAtTime(55 * p, now + dur); }
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.18 * atten, now + 0.006);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(gain);
    if (pan) {
      pan.pan.value = Math.max(-1, Math.min(1, dx / (dist + 1.5)));
      gain.connect(pan);
      pan.connect(audioCtx.destination);
    } else {
      gain.connect(audioCtx.destination);
    }
    osc.start(now);
    osc.stop(now + dur + 0.01);
  };

  const geom = buildGeometry();
  const vBuf = device.createBuffer({ size: geom.verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(vBuf, 0, geom.verts);
  const idxBuf = device.createBuffer({ size: geom.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(idxBuf, 0, geom.indices);

  const uniformBuf = device.createBuffer({ size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const instBuf = device.createBuffer({ size: MAX_INSTANCES * 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const lightBuf = device.createBuffer({ size: MAX_LIGHTS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

  const shaderMod = device.createShaderModule({ code: wgslSrc });
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuf } },
      { binding: 1, resource: { buffer: instBuf } },
      { binding: 2, resource: { buffer: lightBuf } },
    ],
  });

  const skyPso = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: { module: shaderMod, entryPoint: "sky_vs" },
    fragment: { module: shaderMod, entryPoint: "sky_fs", targets: [{ format }] },
    depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "always" },
    multisample: { count: 4 },
  });

  const meshPso = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: {
      module: shaderMod,
      entryPoint: "arena_vs",
      buffers: [{
        arrayStride: 24,
        attributes: [
          { shaderLocation: 0, offset: 0, format: "float32x3" },
          { shaderLocation: 1, offset: 12, format: "float32x3" },
        ],
      }],
    },
    fragment: { module: shaderMod, entryPoint: "arena_fs", targets: [{ format }] },
    primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
    depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" },
    multisample: { count: 4 },
  });

  let msaaTex = null, depthTex = null, curW = 0, curH = 0;
  const ensureSize = () => {
    const dpr = captureMode ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    const w = forcedW > 0 ? forcedW : Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = forcedH > 0 ? forcedH : Math.max(1, Math.floor(window.innerHeight * dpr));
    if (w !== curW || h !== curH) {
      curW = w; curH = h;
      canvas.width = w; canvas.height = h;
      if (captureMode) {
        canvas.style.width = `${w}px`;
        canvas.style.height = `${h}px`;
      }
      ctx.configure({ device, format, alphaMode: "opaque" });
      msaaTex?.destroy(); depthTex?.destroy();
      msaaTex = device.createTexture({ size: [w, h], sampleCount: 4, format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      depthTex = device.createTexture({ size: [w, h], sampleCount: 4, format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
  };

  const keys = new Set();
  let diagMode = initialDiagMode;
  const setDiag = (m) => {
    diagMode = m;
    document.querySelectorAll("#diag button").forEach((b) => b.classList.toggle("active", Number(b.dataset.mode) === m));
  };
  setDiag(initialDiagMode);
  document.querySelectorAll("#diag button").forEach((b) => b.addEventListener("click", () => setDiag(Number(b.dataset.mode))));
  window.addEventListener("keydown", (e) => {
    ensureWebAudio();
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    keys.add(e.code);
    if (e.key >= "1" && e.key <= "9") setDiag(Number(e.key) - 1);
    else if (e.key === "0") setDiag(9);
  });
  window.addEventListener("pointerdown", () => {
    ensureWebAudio();
    if (audioCtx && audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
  });
  window.addEventListener("keyup", (e) => keys.delete(e.code));

  const sortedScratch = new Float32Array(MAX_INSTANCES * 16);

  const renderCurrentState = () => {
    ex.pora_web_copy_uniforms(game, uPtr, UNIFORM_FLOATS);
    const copiedInst = ex.pora_web_copy_instances(game, iPtr, MAX_INSTANCES * 16) >>> 0;
    const copiedLights = ex.pora_web_copy_lights(game, lPtr, MAX_LIGHTS * 8) >>> 0;
    ex.pora_web_hud_stats(game, sPtr, 8);

    const memBuf = ex.memory.buffer;
    const uView = new Float32Array(memBuf, uPtr, UNIFORM_FLOATS);
    const iView = new Float32Array(memBuf, iPtr, copiedInst * 16);
    const lView = new Float32Array(memBuf, lPtr, Math.max(1, copiedLights) * 8);
    const sView = new Uint32Array(memBuf, sPtr, 8);

    // Group instances by mesh_id (0..5) -> <= 6 WebGPU draw calls!
    const counts = new Uint32Array(MESH_COUNT);
    for (let i = 0; i < copiedInst; i++) {
      let mk = Math.round(iView[i * 16 + 7]);
      if (mk < 0 || mk >= MESH_COUNT) mk = 0;
      counts[mk]++;
    }
    const offsets = new Uint32Array(MESH_COUNT);
    let run = 0;
    for (let m = 0; m < MESH_COUNT; m++) { offsets[m] = run; run += counts[m]; }
    const cursor = new Uint32Array(offsets);
    for (let i = 0; i < copiedInst; i++) {
      let mk = Math.round(iView[i * 16 + 7]);
      if (mk < 0 || mk >= MESH_COUNT) mk = 0;
      const dst = cursor[mk]++ * 16;
      sortedScratch.set(iView.subarray(i * 16, i * 16 + 16), dst);
    }

    device.queue.writeBuffer(uniformBuf, 0, uView);
    if (copiedInst > 0) device.queue.writeBuffer(instBuf, 0, sortedScratch, 0, copiedInst * 16);
    device.queue.writeBuffer(lightBuf, 0, lView);

    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: msaaTex.createView(),
        resolveTarget: ctx.getCurrentTexture().createView(),
        loadOp: "clear",
        storeOp: "discard",
        clearValue: { r: 0.04, g: 0.05, b: 0.09, a: 1.0 },
      }],
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthLoadOp: "clear",
        depthStoreOp: "discard",
        depthClearValue: 1.0,
      },
    });

    pass.setBindGroup(0, bindGroup);
    pass.setPipeline(skyPso);
    pass.draw(3, 1, 0, 0);

    pass.setPipeline(meshPso);
    pass.setVertexBuffer(0, vBuf);
    pass.setIndexBuffer(idxBuf, "uint32");
    for (let m = 0; m < MESH_COUNT; m++) {
      if (counts[m] === 0) continue;
      pass.drawIndexed(geom.ranges[m].count, counts[m], geom.ranges[m].first, 0, offsets[m]);
    }
    pass.end();
    device.queue.submit([enc.finish()]);
    return { copiedInst, copiedLights, sView };
  };

  if (captureMode) {
    ensureSize();
    const dt = Math.fround(1.0 / 60.0);
    for (let t = 0; t < captureTicks; t++) {
      const angle = Math.fround(t * 0.055);
      const sn = Math.fround(Math.sin(angle));
      const cs = Math.fround(Math.cos(angle));
      ex.pora_web_step(game, dt, cs, sn, 0, curW, curH, diagMode);
    }
    if (captureTicks === 0) {
      ex.pora_web_step(game, 0.0, 0.0, 0.0, 0, curW, curH, diagMode);
    }
    const { copiedInst, copiedLights, sView } = renderCurrentState();
    await device.queue.onSubmittedWorkDone();
    window.__PORA_CAPTURE_READY = {
      ok: true,
      width: curW,
      height: curH,
      ticks: captureTicks,
      mode: diagMode,
      instances: copiedInst,
      lights: copiedLights,
      score: sView[0],
      kills: sView[1],
      enemies: sView[4],
      format,
    };
    return;
  }

  let lastT = performance.now(), fpsFrames = 0, fpsLast = lastT;

  const frame = (now) => {
    ensureSize();
    const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
    lastT = now;

    const mx = (keys.has("KeyD") || keys.has("ArrowRight") ? 1 : 0) - (keys.has("KeyA") || keys.has("ArrowLeft") ? 1 : 0);
    const mz = (keys.has("KeyS") || keys.has("ArrowDown") ? 1 : 0) - (keys.has("KeyW") || keys.has("ArrowUp") ? 1 : 0);
    const dash = keys.has("Space") ? 1 : 0;

    ex.pora_web_step(game, dt, mx, mz, dash, curW, curH, diagMode);
    if (audioCtx && audioCtx.state === "running" && typeof ex.pora_web_copy_audio_events === "function") {
      const nEv = ex.pora_web_copy_audio_events(game, aPtr, 64 * 4) >>> 0;
      const aView = new Float32Array(ex.memory.buffer, aPtr, nEv * 4);
      for (let i = 0; i < Math.min(nEv, 8); i++) {
        playWebAudioEvent(Math.round(aView[i * 4]), aView[i * 4 + 1], aView[i * 4 + 2], aView[i * 4 + 3]);
      }
    }
    const { sView } = renderCurrentState();

    fpsFrames++;
    if (now - fpsLast >= 250) {
      document.getElementById("h-fps").textContent = String(Math.round((fpsFrames * 1000) / (now - fpsLast)));
      document.getElementById("h-score").textContent = String(sView[0]);
      document.getElementById("h-kills").textContent = String(sView[1]);
      document.getElementById("h-wave").textContent = String(sView[3]);
      document.getElementById("h-enemies").textContent = String(sView[4]);
      document.getElementById("h-lights").textContent = String(sView[6]);
      document.getElementById("h-hp").textContent = String(sView[7]);
      fpsFrames = 0; fpsLast = now;
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

boot().catch((e) => {
  window.__PORA_CAPTURE_ERROR = String(e);
  showError(String(e));
});
