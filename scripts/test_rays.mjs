#!/usr/bin/env node
// The ray traced lighting of new games, on a Mac with the hardware (M3 or newer) and on Windows: the light in closed rooms against a
// path tracer that shares nothing with the engine, soft shadows, reflections of what the camera does not see, characters
// in their pose, which kind of lighting the game says it uses, and the same with the denoiser of MetalFX.
// Usage: node scripts/test_rays.mjs [folder to keep the pictures in] [part]   (needs out/pora and the shaders)
// Without a part it checks everything. CI on Windows has no graphics card and gives every part a computer of its own.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { readPng } from "./check_render.mjs";
import { PLACES, ROOMS, reference } from "./room_reference.mjs";

if (process.platform !== "darwin" && process.platform !== "win32") { console.log("SKIPPED: ray traced lighting needs a Mac or Windows"); process.exit(0); }
const EXE = process.platform === "win32" ? ".exe" : "";
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), ".."), PORA = path.join(ROOT, "out", `pora${EXE}`);
const tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pora-rays-"))), keep = path.resolve(process.argv[2] || tmp);
fs.mkdirSync(keep, { recursive: true });
const env = { ...process.env };
delete env.PORA_SHADER_DIR;
const W = 1280, H = 720;
const PARTS = ["rooms", "lamp running", "sun running", "shapes", "rest"], part = process.argv[3];
assert.ok(!part || PARTS.includes(part), `the parts are ${PARTS.join(", ")}`);
const checks = (name) => !part || part === name, found = [];

try {
  const dir = path.join(tmp, "game");
  execFileSync(PORA, ["new", dir, "--kind", "action"], { env, stdio: "pipe" });
  fs.copyFileSync(path.join(ROOT, "scripts", "look_probe.blood"), path.join(dir, "game", "game.blood"));
  for (const other of ["powers.blood", "place.blood"]) fs.rmSync(path.join(dir, "game", other));
  execFileSync("blood", ["build", "game.main", "--dev", "-o", `out/game${EXE}`], { cwd: dir, env, stdio: "pipe" });
  // Without a graphics card Windows draws with WARP, and the one in Windows Server 2025 (10.0.26100) runs the
  // optimised `probe_cs` wrongly: without the optimiser, or with a newer WARP, it gives the light of a Mac. A newer one next to the game is taken instead: `.github/actions/windows-tools` fetches it.
  const warp = path.join(ROOT, ".tools", "warp", "build", "native", "bin", "x64", "d3d10warp.dll");
  if (process.platform === "win32" && fs.existsSync(warp)) fs.copyFileSync(warp, path.join(dir, "out", "d3d10warp.dll"));
  const run = (...args) => {
    const r = spawnSync(path.join(dir, "out", `game${EXE}`), args, { cwd: tmp, env, encoding: "utf8", timeout: 1_200_000 });
    return { code: r.status, text: `${r.error ?? ""}${r.stdout}${r.stderr}`, out: r.stdout.startsWith("{") ? JSON.parse(r.stdout) : null };
  };
  const able = run("render", path.join(tmp, "x.png"), "--script", "wait", "--rays", "on");
  if (/no ray tracing hardware/.test(able.text)) {
    console.log("SKIPPED: this GPU has no ray tracing hardware");
    process.exit(0);
  }
  // A processor can trace too when Windows draws without a graphics card, but far too slowly to choose it by itself
  const RAYS = /WARP/.test(able.out?.gpu) ? "on" : "auto";
  if (RAYS === "on") assert.ok(fs.existsSync(warp), `the ray test needs WARP 1.0.23 or newer in ${warp}`);
  if (RAYS === "on") assert.equal(run("render", path.join(tmp, "x.png"), "--script", "wait", "--rays", "auto").out?.lighting, "rich", "WARP must not trace rays unless asked to");
  const draw = (name, script, rays = RAYS, size = `${W}x${H}`, denoiser = "own") => {
    const file = path.join(keep, `rays_${name}.png`), r = run("render", file, "--script", script, "--size", size, "--rays", rays, "--denoiser", denoiser);
    assert.equal(r.out?.ok, true, r.text);
    return Object.assign(readPng(file), { lighting: r.out.lighting, denoiser: r.out.denoiser });
  };
  // Mean light of `wide` x `wide` pixels, before the gamma of the picture
  const light = (p, X, Y, wide) => {
    const sum = [0, 0, 0];
    for (let i = 0; i < wide * wide; i++) {
      const at = ((Math.round(Y) + Math.floor(i / wide) - (wide >> 1)) * p.w + Math.round(X) + i % wide - (wide >> 1)) * p.ch;
      for (let c = 0; c < 3; c++) { const v = p.px[at + c] / 255; sum[c] += (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4) / (wide * wide); }
    }
    return sum;
  };
  const ahead = (p, [x, y, z], [ey, ez], fov, wide = 8) => {
    const k = p.h / 2 / Math.tan(fov * Math.PI / 360) / (ez - z);
    return light(p, p.w / 2 + x * k, p.h / 2 - (y - ey) * k, wide);
  };
  const said = (v) => v.map((c) => c.toFixed(3)).join(", ");

  const film = path.join(tmp, "film");
  if (checks("rooms")) {
    // Which lighting
    const plain = draw("lamp_off", "Q", "off");
    assert.equal(plain.lighting, "rich", "--rays off must keep the lighting that browsers and older hardware get");
    const room = { lamp: draw("lamp", "Q"), sun: draw("sun", "T"), glow: draw("glow", "G") };
    for (const p of Object.values(room)) assert.equal(p.lighting, "traced", "ray tracing hardware is there and not used");

    // Light after every bounce. The ball is blue; nothing but it may shine in the closed room, however bright it is outside.
    const wrong = [];
    let worst = 0;
    for (const [name, places] of Object.entries(PLACES)) {
      for (const [at, out, color] of places) {
        let want = reference(ROOMS[name], at, out, color);
        if (name === "glow") want = want.map((v, c) => v * [0.05, 0.2, 1][c]);
        const got = ahead(room[name], at, [2, 2.9], 75, 12);
        for (let c = 0; c < 3; c++) {
          // Darker than a level or two of the picture says nothing
          const off = Math.abs(got[c] - want[c]) < 0.004 ? 0 : got[c] / want[c] - 1;
          worst = Math.max(worst, Math.abs(off));
          if (Math.abs(off) > 0.15) { wrong.push(`${name} (${at}): ${said(got)} instead of ${said(want)}`); break; }
        }
      }
    }
    assert.deepEqual(wrong, [], "light that bounces is more than 15% off");
    // On the far wall, 2.2 m behind the edge of the roof over the lamp
    let soft = 0;
    for (let y = 2.7; y < 3.4; y += 0.005) { const v = ahead(room.lamp, [0, y, -3], [2, 2.9], 75, 1)[0]; if (v > 0.55 && v < 0.78) soft += 0.005; }
    assert.ok(soft > 0.2, `the edge of a lamp's shadow is only ${soft.toFixed(2)} m wide`);
    assert.equal(room.lamp.denoiser, "own");
    found.push(`light is within ${Math.ceil(worst * 100)}% of a path tracer in ${Object.keys(PLACES).length} rooms, and the tier is right`);
  }

  if (checks("lamp running") || checks("sun running")) {
    // The same in a running game, which remembers earlier pictures instead of collecting one
    const wrong = [];
    let restless = 0;
    for (const [name, key] of [["lamp", "Q"], ["sun", "T"]].filter(([name]) => checks(`${name} running`))) {
      assert.equal(run("film", film, "--script", `${key}*400`, "--size", `${W}x${H}`, "--every", "20", "--rays", RAYS).out?.lighting, "traced");
      const last = fs.readdirSync(film).filter((f) => f.endsWith(".png")).sort().slice(-8).map((f) => readPng(path.join(film, f)));
      for (const [at, out, color] of PLACES[name]) {
        const want = reference(ROOMS[name], at, out, color).reduce((a, b) => a + b), got = last.reduce((s, p) => s + ahead(p, at, [2, 2.9], 75, 12).reduce((a, b) => a + b) / last.length, 0);
        if (Math.abs(got / want - 1) > 0.15) wrong.push(`${name} (${at}): ${got.toFixed(3)} instead of ${want.toFixed(3)}`);
      }
      // Nothing moves, so no pixel may
      for (const [at] of PLACES[name]) {
        const v = last.map((p) => ahead(p, at, [2, 2.9], 75, 2)[0]), mean = v.reduce((a, b) => a + b) / v.length;
        restless = Math.max(restless, Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0) / v.length) / mean);
      }
      fs.rmSync(film, { recursive: true });
    }
    assert.deepEqual(wrong, [], "light that bounces is more than 15% off in a running game");
    assert.ok(restless < 0.08, `still light flickers by ${(restless * 100).toFixed(1)}%`);
    found.push(`in a running game it flickers by ${(restless * 100).toFixed(1)}% at most`);
  }

  if (checks("shapes")) {
    // How many steps of brightness the edge of a shadow has: many far from what casts it, few next to it
    const down = Math.atan2(4.5, 7);
    const ground = (p, x, z) => {
      const far = (7 - z) * Math.cos(down) + 5 * Math.sin(down), up = (7 - z) * Math.sin(down) - 5 * Math.cos(down), k = p.h / 2 / Math.tan(25 * Math.PI / 180) / far;
      return light(p, p.w / 2 + x * k, p.h / 2 - up * k, 1)[1];
    };
    const plates = draw("plates", "Y"), edge = (x0) => {
      const row = Array.from({ length: 200 }, (_, i) => ground(plates, x0 + i * 0.005, 1)), lo = Math.min(...row), hi = Math.max(...row);
      assert.ok(hi > lo * 1.5, `no shadow of the sun at x ${x0}`);
      return row.filter((v) => v > lo + (hi - lo) * 0.15 && v < lo + (hi - lo) * 0.85).length * 0.005;
    };
    const [near, high] = [edge(-2.2), edge(0.4)];
    assert.ok(high > 0.08 && high > near * 2, `the sun's shadow of something 8 m up is ${high.toFixed(3)} m soft, of something 0.3 m up ${near.toFixed(3)} m`);
    // The mirror stands 0.95 m behind the middle: what is at z is seen in it at -1.9 - z
    const mirror = draw("mirror", "M"), fallen = draw("mirror_dead", "M+N"), seen = (p, x, y) => ahead(p, [x, y, -7.9], [1.6, 2], 50, 6);
    const [red, green, sky] = [seen(mirror, -2, 1.5), seen(mirror, 2, 1.9), seen(mirror, -1, 2.6)];
    assert.ok(red[0] > 0.1 && red[0] > red[1] * 3 && red[0] > red[2] * 2, `a red box behind the camera is not red in a mirror (${said(red)})`);
    assert.ok(green[1] > 0.05 && green[1] > green[0] * 2 && green[1] > green[2] * 2, `a green cloth behind the camera is not green in a mirror (${said(green)})`);
    assert.ok(sky[2] > sky[0] * 1.5, `the sky is not in the mirror (${said(sky)})`);

    // Dead, the character lies on the ground: gone from where its chest was, in the mirror and in its shadow
    const chest = [mirror, fallen].map((p) => seen(p, 0, 1.2)[2]);
    assert.ok(chest[1] > chest[0] * 2, `a mirror shows a dead character standing (${chest.map((v) => v.toFixed(3))})`);
    const shade = ["F", "F+N"].map((script) => ground(draw(script === "F" ? "standing" : "dead", script), -0.56, -0.88));
    assert.ok(shade[1] > shade[0] * 1.6, `a dead character casts the shadow of a standing one (${shade.map((v) => v.toFixed(3))})`);
    found.push("soft shadows, reflections and poses are right");
  }

  if (checks("rest")) {
    // At the outline of a character no single pixel may flash; these two sizes had some
    for (const [script, size] of [["F", "1600x900"], ["F+N", "1920x1080"]]) {
      const p = draw("outline", script, "off", size), lone = [];
      const bright = (x, y) => { const i = (y * p.w + x) * p.ch; return p.px[i] * 0.21 + p.px[i + 1] * 0.72 + p.px[i + 2] * 0.07; };
      for (let y = 1; y < p.h - 1; y++) for (let x = 1; x < p.w - 1; x++) {
        const v = bright(x, y);
        if (v < 90) continue;
        let most = 0;
        for (let d = 0; d < 9; d++) if (d !== 4) most = Math.max(most, bright(x + d % 3 - 1, y + Math.floor(d / 3) - 1));
        if (v - most > 60) lone.push(`${x},${y}`);
      }
      assert.deepEqual(lone, [], "single pixels flash at the outline of a character");
    }

    // Frame times count only with the size they were measured at; a Retina screen used to double it
    const played = run("play", "--frames", "3", "--size", "640x360", "--rays", RAYS);
    assert.deepEqual([played.out?.width, played.out?.height, played.out?.denoiser], [640, 360, "own"], played.text);

    // MetalFX: asked for, it is used or refused, and never replaced by the other one without a word
    const wrong = [];
    let apple = "MetalFX is not on this computer";
    assert.match(run("render", path.join(tmp, "x.png"), "--script", "wait", "--rays", "off", "--denoiser", "metalfx").text, /needs ray traced lighting/);
    if (!/this computer has none/.test(run("render", path.join(tmp, "x.png"), "--script", "wait", "--rays", RAYS, "--denoiser", "metalfx").text)) {
      for (const [name, key] of [["lamp", "Q"], ["sun", "T"]]) {
        const p = draw(`${name}_metalfx`, key, RAYS, "1920x1080", "metalfx");
        assert.equal(p.denoiser, "metalfx");
        for (const [at, out, color] of PLACES[name]) {
          const want = reference(ROOMS[name], at, out, color).reduce((a, b) => a + b), got = ahead(p, at, [2, 2.9], 75, 16).reduce((a, b) => a + b);
          if (Math.abs(got / want - 1) > 0.15) wrong.push(`${name} (${at}): ${got.toFixed(3)} instead of ${want.toFixed(3)}`);
        }
      }
      assert.deepEqual(wrong, [], "MetalFX changes the light by more than 15%");
      // It has to know how each limb moves, or the walking character gets blurred
      const still = draw("walk_metalfx", "W*50", RAYS, `${W}x${H}`, "metalfx");
      assert.equal(run("film", film, "--script", "W*50", "--size", `${W}x${H}`, "--every", "1", "--denoiser", "metalfx").out?.denoiser, "metalfx");
      const moving = readPng(path.join(film, fs.readdirSync(film).filter((f) => f.endsWith(".png")).sort().at(-1)));
      const green = (p, x, y) => p.px[(y * p.w + x) * p.ch + 1], detail = [0, 0];
      for (let y = 60; y < 560; y++) for (let x = 300; x < 1100; x++) {
        if ([[0, 0], [-3, 0], [3, 0], [0, -3], [0, 3]].some(([a, b]) => green(still, x + a, y + b) >= 150)) continue;
        [moving, still].forEach((p, i) => { detail[i] += Math.abs(green(p, x, y) - green(p, x + 1, y)); });
      }
      const kept = detail[0] / detail[1];
      assert.ok(detail[1] > 1000 && kept > 0.9, `MetalFX blurs a walking character: ${(kept * 100).toFixed(0)}% of its detail is left`);
      apple = `MetalFX keeps ${(kept * 100).toFixed(0)}% of a walking character's detail`;
    }
    found.push(`outlines and sizes are right, ${apple}`);
  }
  console.log(`ok: ray traced lighting${part ? ` (${part})` : ""}: ${found.join("; ")}`);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
