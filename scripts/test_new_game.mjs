#!/usr/bin/env node
// Does what an agent does with an empty folder: `pora new`, test, build, check, look, save, load and play, on the
// Mac and in the browser, for every starter. The project lives outside the repository and runs from another folder, so nothing may lean on the engine's own.
// Usage: node scripts/test_new_game.mjs [folder to keep the pictures in]   (needs out/pora, shaders, Chrome)
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { meanDiff, readPng } from "./check_render.mjs";
import { loadPlaywright } from "./playwright.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PORA = path.join(ROOT, "out", "pora");
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const { chromium } = loadPlaywright();
const env = { ...process.env };
delete env.PORA_SHADER_DIR;
const tmp = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "pora-new-")));

const hold = async (page, key, ms) => { await page.keyboard.down(key); await page.waitForTimeout(ms); await page.keyboard.up(key); };
const hero = (s) => s.world.bodies.find((b) => b.id === s.hero).pos;
const STARTERS = {
  platformer: {
    script: "wait*30 D*28 D+Space D*45", done: (s) => s.collected === 1 && s.x > 9,
    heard: [[59, "square 260"], [83, "square 988"]], music: true,
    live: async (page) => { await hold(page, "KeyD", 500); await hold(page, "Space", 60); }, liveDone: (s) => s.x > 4 && s.facing === 1 && s.jumps === 1,
    padDone: (a, b) => b.x < a.x - 0.5 && b.jumps > a.jumps,
  },
  fps: {
    // One target, then three shots that shake the crates: the browser must work out the same physics to the last bit
    script: "W*20 mouse:4,-2*4 MouseLeft wait*12 mouse:-38,3.5*10 MouseLeft*24 wait*50",
    done: (s) => s.hits === 1 && s.shots === 4 && s.knocks > 0 && hero(s).z < 4,
    heard: [[25, "noise"], [25, "triangle"], [48, "noise 7000"], [48, "noise 900"], [59, "noise 7000"], [70, "noise 7000"]], music: false,
    // The first click only captures the mouse, the second one shoots
    live: async (page) => {
      await page.mouse.click(320, 180);
      await page.waitForFunction(() => document.pointerLockElement !== null);
      await page.mouse.move(340, 180);
      await hold(page, "KeyW", 300);
      await page.mouse.down(); await page.waitForTimeout(60); await page.mouse.up();
      await page.waitForTimeout(60);
    },
    liveDone: (s) => hero(s).z < 4.5 && s.shots === 1 && s.yaw !== 0,
    padDone: (a, b) => hero(b).x < hero(a).x - 0.5 && hero(b).y > hero(a).y + 0.2,
  },
  action: {
    // Waits for the first ghouls and cuts down the one in front
    script: "wait*330 S*20 wait*40 MouseLeft*2 wait*26 MouseLeft*2 wait*30 MouseLeft*2 wait*40 MouseLeft*2 wait*20", done: (s) => s.swings >= 3 && s.hits >= 2,
    heard: null, music: true,
    live: async (page) => {
      await page.mouse.click(320, 180);
      await page.waitForFunction(() => document.pointerLockElement !== null);
      await hold(page, "KeyW", 500);
      await page.mouse.down(); await page.waitForTimeout(60); await page.mouse.up();
      await page.waitForTimeout(60);
    },
    liveDone: (s) => s.hero.pos.z < 3.5 && s.swings === 1,
    padDone: (a, b) => b.hero.pos.x < a.hero.pos.x - 0.5,
  },
};

// The finished games in `examples/`: `win.txt` plays each from start to end.
const EXAMPLES = {
  "acorn-moon": (s) => s.phase === "Win" && s.level === 2,
  "dead-orbit": (s) => s.ending === "Won",
};

// Runs a program that prints one JSON object; `ok` is what the object must say.
function json(file, args, cwd, ok = true) {
  const r = spawnSync(file, args, { cwd, env, encoding: "utf8", timeout: 60_000 });
  let out;
  try { out = JSON.parse(r.stdout); } catch { throw new Error(`${path.basename(file)} ${args.join(" ")}: not JSON: ${r.stdout}${r.stderr}`); }
  assert.equal(out.ok, ok, `${path.basename(file)} ${args.join(" ")}: ${r.stdout}`);
  assert.equal(r.status === 0, ok, "the exit code must agree with `ok`");
  return out;
}

// Share of pixels that clearly differ between two pictures.
function changed(fileA, fileB) {
  const a = readPng(fileA), b = readPng(fileB);
  assert.deepEqual([a.w, a.h], [b.w, b.h]);
  let n = 0;
  for (let i = 0; i < a.w * a.h; i++) {
    let d = 0;
    for (let k = 0; k < 3; k++) d += Math.abs(a.px[i * a.ch + k] - b.px[i * b.ch + k]);
    if (d > 24) n++;
  }
  return n / (a.w * a.h);
}

// Serves the project folder like any plain web server would.
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm" };
let served = "";
const server = http.createServer((q, r) => {
  const file = path.join(served, path.normalize(decodeURIComponent(new URL(q.url, "http://x").pathname)));
  fs.readFile(file.endsWith("/") ? `${file}index.html` : file, (e, b) => {
    r.writeHead(e ? 404 : 200, { "content-type": TYPES[path.extname(file)] || (file.endsWith("/") ? "text/html" : "text/plain") });
    r.end(b);
  });
});

/** The same script must give the same game and nearly the same picture as on the Mac; then real keys must play it. */
async function browserPart(kind, dir, full, half, nativePicture, want) {
  served = dir;
  const page = await (await browser.newContext({ viewport: { width: 640, height: 360 } })).newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  const open = async (query) => {
    await page.goto(`http://127.0.0.1:${server.address().port}/web/?w=640&h=360${query}`);
    await page.waitForFunction(() => window.pora && (window.pora.status().frames > 5 || window.pora.status().error), null, { timeout: 30_000 });
    assert.equal(await page.evaluate(() => window.pora.status().error), "", kind);
  };
  const state = () => page.evaluate(() => JSON.parse(window.pora.save()));

  await open(`&script=${encodeURIComponent(want.script)}`);
  const there = await state();
  assert.deepEqual([there.step, there.state], [full.step, full.state], `${kind}: the browser plays the same game`);
  const shot = path.join(process.argv[2] || tmp, `${kind}_web.png`);
  await page.screenshot({ path: shot });
  const off = meanDiff(readPng(shot), readPng(nativePicture));
  assert.ok(off < 1, `${kind}: the browser picture is ${off.toFixed(2)} levels away from the native one`);

  // A save made on the Mac goes on in the browser
  await open("&script=wait");
  await page.evaluate(([text, rest]) => { window.pora.load(text); window.pora.play(rest); }, [half.save, half.rest]);
  const resumed = await state();
  assert.deepEqual([resumed.step, resumed.state], [full.step, full.state], `${kind}: a save from the Mac goes on in the browser`);

  await open("");
  await want.live(page);
  const played = await state();
  assert.ok(want.liveDone(played.state), `${kind}: real keys did nothing: ${JSON.stringify(played.state)}`);
  const { sound } = await page.evaluate(() => window.pora.status());
  assert.ok(sound.started >= 1 && sound.music === want.music && sound.peak > 0.02 && sound.peak <= 1, `${kind}: sound: ${JSON.stringify(sound)}`);
  await page.evaluate(() => {
    const buttons = Array.from({ length: 17 }, (_, i) => ({ pressed: i === 0 }));
    navigator.getGamepads = () => [null, { connected: true, mapping: "standard", buttons, axes: [-1, 0, 0, 0] }];
  });
  let padded = null;
  for (let i = 0; i < 40 && !(padded && want.padDone(played.state, padded.state)); i++) { await page.waitForTimeout(50); padded = await state(); }
  assert.ok(want.padDone(played.state, padded.state), `${kind}: a gamepad did nothing: ${JSON.stringify(padded.state)}`);
  await page.evaluate(() => { navigator.getGamepads = () => []; });
  // The clock, not the display, sets the speed
  const t0 = Date.now(), s0 = (await state()).step;
  await page.waitForTimeout(1500);
  const rate = ((await state()).step - s0) / ((Date.now() - t0) / 1000);
  assert.ok(rate > 50 && rate < 66, `${kind}: runs at ${rate.toFixed(0)} steps a second`);
  assert.deepEqual(errors, []);
  await page.context().close();
  return off;
}

function allPass(kind, blood) {
  const tests = /picked=(\d+) executed=(\d+) passed=(\d+) failed=(\d+) skipped=\d+ refused=(\d+)/.exec(blood(["test", "game", "--guard"]));
  assert.ok(tests && +tests[1] >= 1 && tests[1] === tests[3] && tests[4] === "0" && tests[5] === "0", `${kind}: ${tests?.[0]}`);
}

/** A finished game made into a new project can be won, on the Mac and in the browser with the same end. */
async function examplePart(kind, won) {
  const dir = path.join(tmp, kind), game = path.join(dir, "out", "game");
  json(PORA, ["new", dir, "--kind", kind], tmp);
  const blood = (args) => execFileSync("blood", args, { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
  allPass(kind, blood);
  blood(["build", "game.main", "--release", "-o", "out/game"]);
  const script = fs.readFileSync(path.join(dir, "game", "win.txt"), "utf8").trim();
  const full = json(game, ["run", "--script", script], tmp);
  assert.ok(won(full.state), `${kind}: the recorded game is not won any more`);
  if (browser) {
    const file = path.join(process.argv[2] || tmp, `${kind}.png`);
    assert.equal(json(game, ["render", file, "--script", script, "--size", "640x360", "--rays", "off"], tmp).dropped, 0);
    if (kind === "acorn-moon") assert.equal(json(game, ["render", path.join(tmp, "bare.png"), "--script", "wait", "--hud", "off"], tmp).flat, 0, "--hud off leaves flat shapes in the picture");
    blood(["build", "game", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "--release", "--opt", "3", "--lto", "full", "-o", "out/game.wasm"]);
    served = dir;
    const page = await (await browser.newContext({ viewport: { width: 640, height: 360 } })).newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/web/?w=640&h=360&script=wait`);
    await page.waitForFunction(() => window.pora && (window.pora.status().frames > 5 || window.pora.status().error), null, { timeout: 30_000 });
    // The page has already played "wait"
    const there = await page.evaluate((s) => { window.pora.play(s); return JSON.parse(window.pora.save()); }, script);
    const here = json(game, ["run", "--script", `wait ${script}`], tmp);
    assert.deepEqual([there.step, there.state], [here.step, here.state], `${kind}: the browser plays the same game`);
    await page.context().close();
  }
  console.log(`ok ${kind}: made, tested, won at step ${full.step}${browser ? ", same end in the browser" : ""}`);
}

// Color at a place in the world of `look_probe.blood`, seen by its camera.
function colorAt(p, [x, y, z]) {
  const down = Math.atan2(4.5, 7), dy = y - 5, dz = z - 7;
  const far = -dz * Math.cos(down) - dy * Math.sin(down), up = -dz * Math.sin(down) + dy * Math.cos(down);
  const k = p.h / 2 / Math.tan(25 * Math.PI / 180) / far;
  const at = (Math.round(p.h / 2 - up * k) * p.w + Math.round(p.w / 2 + x * k)) * p.ch;
  return [...p.px.slice(at, at + 3)];
}

/** Boxes turned by quarters must look like boxes of that shape, shadows too, and the ground must have the color it got.
 *  A character casts its shadow, and a shine in the air is seen in front of a box but not through it.
 *  At night a box casts a shadow in the light of a lamp, the ground at its foot is darker, and a bright ball glows.
 *  Under the moon a statue stands on wet ground that mirrors a lamp. The Mac draws without rays, which browsers do not
 *  have; `test_rays.mjs` looks at those. */
async function lookPart(dir, blood) {
  fs.copyFileSync(path.join(ROOT, "scripts", "look_probe.blood"), path.join(dir, "game", "game.blood"));
  for (const other of ["powers.blood", "place.blood"]) fs.rmSync(path.join(dir, "game", other)); // belong to the game this replaces
  blood(["build", "game.main", "--dev", "-o", "out/game"]);
  blood(["build", "game", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "--release", "--opt", "3", "--lto", "full", "-o", "out/game.wasm"]);
  served = dir;
  const page = await (await browser.newContext({ viewport: { width: 640, height: 360 } })).newPage();
  const looks = [];
  for (const where of ["mac", "web"]) {
    const [plain, turned, people, night, rain, room, sunny] = ["wait", "Space", "F", "R", "E", "Q", "T"].map((script) => path.join(process.argv[2] || tmp, `look_${script}_${where}.png`));
    for (const [script, file] of [["wait", plain], ["Space", turned], ["F", people], ["R", night], ["E", rain], ["Q", room], ["T", sunny]]) {
      if (where === "mac") json(path.join(dir, "out", "game"), ["render", file, "--script", script, "--size", "640x360", "--rays", "off"], tmp);
      else {
        await page.goto(`http://127.0.0.1:${server.address().port}/web/?w=640&h=360&script=${script}`);
        await page.waitForFunction(() => window.pora && (window.pora.status().frames > 5 || window.pora.status().error), null, { timeout: 30_000 });
        assert.equal(await page.evaluate(() => window.pora.status().error), "");
        assert.equal(await page.evaluate(() => window.pora.status().lighting), "rich", "web: the kind of lighting in use");
        await page.screenshot({ path: file });
      }
    }
    const off = meanDiff(readPng(plain), readPng(turned));
    assert.ok(off < 0.2, `${where}: turned boxes look ${off.toFixed(2)} levels different from boxes of the same shape`);
    const p = readPng(plain), at = (340 * p.w + 320) * p.ch, got = [...p.px.slice(at, at + 3)], want = [63, 149, 89];
    assert.ok(got.every((c, i) => Math.abs(c - want[i]) <= 12), `${where}: the ground should be ${want} and is ${got}`);
    // Where the sun would meet the ground through the chest of the character
    const f = readPng(people), [shade, open] = [[-0.56, 0, -0.88], [-0.56, 0, 1.6]].map((at) => colorAt(f, at)[1]);
    assert.ok(open > 120 && shade < open - 35, `${where}: a character casts no shadow (${shade} there, ${open} next to it)`);
    const [front, behind] = [-3, 3].map((x) => colorAt(f, x < 0 ? [x, 0.75, 1] : [x, 1.05, 0.2])[2]);
    assert.ok(front > 150 && behind < 60, `${where}: a shine is ${front} in front of a box and ${behind} behind it`);
    const n = readPng(night), [lit, behindBox, foot, shine] = [[-2, 0, 3.5], [1.6, 0, 0], [0.2, 0, 0.92], [2.7, 0.6, 2.6]].map((at) => colorAt(n, at));
    assert.ok(lit[0] > 90 && behindBox[0] < lit[0] * 0.8, `${where}: a box casts no shadow in the light of a lamp (${behindBox[0]} behind it, ${lit[0]} as far from the lamp without it)`);
    assert.ok(foot[0] <= behindBox[0] - 4, `${where}: the corner at the foot of a box is not darker (${foot[0]}, ${behindBox[0]} away from it)`);
    assert.ok(shine[2] > shine[0] + 40, `${where}: a bright blue ball does not shine into the air around it (${shine})`);
    // Straight ahead from 1.6 m above the ground: the moon in its direction, the chest of a statue, a lamp in the water
    const r = readPng(rain), k = r.h / 2 / Math.tan(25 * Math.PI / 180);
    const seen = (x, y, far) => { const at = (Math.round(r.h / 2 - y / far * k) * r.w + Math.round(r.w / 2 + x / far * k)) * r.ch; return [...r.px.slice(at, at + 3)]; };
    const [moon, sky, stone, mirror, beside] = [[0, 0.25, 1], [-0.6, 0.25, 1], [1.6, 0.1, 6], [-0.6, -1.6, 5], [0.6, -1.6, 5]].map((v) => seen(...v));
    assert.ok(moon[0] > sky[0] + 80, `${where}: the moon is not where the light comes from (${moon} there, ${sky} elsewhere)`);
    assert.ok(stone[0] < 40 && stone[0] < sky[0] - 10, `${where}: the statue is missing or has lost its paint (${stone})`);
    assert.ok(mirror[0] > beside[0] + 60, `${where}: water does not mirror a lamp (${mirror} there, ${beside} next to it)`);
    let leak = 0;
    for (let x = 0; x <= 0.7; x += 0.01) for (let far = 5; far <= 6.8; far += 0.02) leak = Math.max(leak, seen(x, -1.6, far)[2]);
    assert.ok(leak < 105, `${where}: water mirrors the moon through cracks in a wall (${leak})`);
    // Places no lamp reaches; the wanted light comes from tracing 60,000 rays from each
    let q = readPng(room);
    const scale = q.h / 2 / Math.tan(37.5 * Math.PI / 180);
    // The mean of 8x8 pixels, because colors are spread over a 4x4 pattern of half the picture's size
    const inRoom = (x, y, z, wide = 8) => {
      const sum = [0, 0, 0], X = Math.round(q.w / 2 + x / (2.9 - z) * scale), Y = Math.round(q.h / 2 - (y - 2) / (2.9 - z) * scale);
      for (let i = 0; i < wide * wide; i++) {
        const at = ((Y + Math.floor(i / wide) - (wide >> 1)) * q.w + X + i % wide - (wide >> 1)) * q.ch;
        for (let c = 0; c < 3; c++) sum[c] += ((q.px[at + c] / 255 + 0.055) / 1.055) ** 2.4 / (wide * wide);
      }
      return sum;
    };
    for (const [x, y, z, wanted] of [[-2, 4, -1, 0.177], [2, 4, -1, 0.178], [-2, 3.4, -3, 0.096], [0, 3.4, -3, 0.107], [2, 3.4, -3, 0.094]]) {
      const got = inRoom(x, y, z)[0];
      assert.ok(Math.abs(got / wanted - 1) < 0.2, `${where}: light that bounces to (${x}, ${y}, ${z}) is ${got.toFixed(3)} and should be ${wanted}`);
    }
    const tint = [-2, 2].map((x) => { const c = inRoom(x, 4, -1); return c[0] / c[1]; });
    assert.ok(tint[0] > tint[1] + 0.05, `${where}: a red wall does not color the ceiling next to it (${tint.map((v) => v.toFixed(2))})`);
    // The edge of the roof's shadow on the far wall is 2 m behind the roof, so it is wide; every row is a step of it
    let steps = 0;
    for (let y = 2.7; y < 3.3; y += 0.005) { const v = inRoom(0, y, -3, 1)[0]; if (v > 0.13 && v < 0.4) steps++; }
    assert.ok(steps >= 6, `${where}: a shadow far from what casts it has a hard edge (${steps} steps)`);
    // The same for the sun, which comes in through a hole in the ceiling
    q = readPng(sunny);
    for (const [x, y, z, ...wanted] of [[-2, 4, -1.6, 0.136, 0.132], [0, 4, -2, 0.083, 0.078], [2, 4, -1.6, 0.041, 0.038], [-2, 3, -3, 0.082, 0.079], [0, 3, -3, 0.055, 0.051], [-1, 1.2, -3, 0.093, 0.083]]) {
      const got = inRoom(x, y, z);
      assert.ok(wanted.every((v, c) => Math.abs(got[c] / v - 1) < 0.25), `${where}: sunlight that bounces to (${x}, ${y}, ${z}) is ${got.map((v) => v.toFixed(3))} and should be ${wanted}`);
    }
    // The ceiling and the wall on the right are 0.2 m thick and keep the sun out up to their edges
    for (const at of [[-2.99, 3.8, -1, 0], [2.93, 0.01, -1, 1]]) {
      const got = inRoom(...at.slice(0, 3), 2)[at[3]];
      assert.ok(got < 0.2, `${where}: the sun shines through a wall at (${at.slice(0, 3)}): ${got.toFixed(2)}`);
    }
    looks.push([people, night, rain, room, sunny]);
  }
  for (const i of [0, 1, 2, 3, 4]) {
    const apart = meanDiff(readPng(looks[0][i]), readPng(looks[1][i]));
    assert.ok(apart < 1, `${["characters look", "a lamp looks", "rain, grass and a statue look", "light that bounces looks", "sunlight that bounces looks"][i]} ${apart.toFixed(2)} levels different in the browser`);
  }
  await page.context().close();
}

/** A pipeline cache from an older engine lacks pipelines that this one needs. That must cost a slow start, never a crash. */
function oldCachePart(dir, blood) {
  const cache = path.join(dir, "out", "shaders", "pora_metal_pso_cache.bin"), source = path.join(dir, "engine", "pora_metal", "mac", "pora_metal.m");
  const now = fs.readFileSync(source, "utf8"), picture = path.join(tmp, "old_cache.png");
  const older = now.replace(/^.*(?:smooth_pso\[\d\] = build_render_pso|&& ctx\.sky_smooth_pso).*\n/gm, "").replace(/is_smooth = \(is_esports/, "is_smooth = (false");
  assert.equal(now.split("\n").length - older.split("\n").length, 5, "the older engine is this one without the four smooth pipelines");
  const draw = () => {
    blood(["build", "game.main", "--dev", "-o", "out/game"]);
    for (let i = 0; i < 3; i++) json(path.join(dir, "out", "game"), ["render", picture, "--script", "wait", "--size", "320x180"], tmp);
    return fs.statSync(cache);
  };
  fs.rmSync(cache, { force: true });
  fs.writeFileSync(source, older);
  const old = draw();
  fs.writeFileSync(source, now);
  const fresh = draw();
  assert.ok(fresh.size > old.size, "the old cache must be replaced with a complete one");
  json(path.join(dir, "out", "game"), ["render", picture, "--script", "wait", "--size", "320x180"], tmp);
  assert.equal(fs.statSync(cache).mtimeMs, fresh.mtimeMs, "a complete cache is not written again");
}

let browser = null;
try {
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  if (process.platform === "darwin") {
    browser = await chromium.launch({
      headless: true, executablePath: fs.existsSync(CHROME) ? CHROME : undefined,
      args: ["--headless=new", "--enable-unsafe-webgpu", "--use-angle=metal", "--ignore-gpu-blocklist"],
    });
  }
  for (const [kind, want] of Object.entries(STARTERS)) {
    const dir = path.join(tmp, kind);
    json(PORA, ["new", dir, "--kind", kind], tmp);
    const blood = (args) => execFileSync("blood", args, { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
    allPass(kind, blood);
    blood(["build", "game.main", "--dev", "-o", "out/game"]);

    const game = path.join(dir, "out", "game");
    json(game, ["check", "--script", want.script], tmp);
    const full = json(game, ["run", "--script", want.script], tmp);
    assert.ok(want.done(full.state), `${kind}: the script did not play the game: ${JSON.stringify(full.state)}`);

    // Without drawing or a sound card: what a player would hear, and when
    const wav = path.join(tmp, `${kind}.wav`), sound = json(game, ["sound", wav, "--script", want.script], tmp);
    if (want.heard) assert.deepEqual(sound.heard.map((h, i) => [h.step, h.sound.startsWith(want.heard[i]?.[1])]), want.heard.map(([step]) => [step, true]));
    assert.ok(sound.peak > 0.1 && sound.peak < 0.95 && (sound.music !== "") === want.music, JSON.stringify(sound));
    assert.equal(fs.statSync(wav).size, 44 + (full.step + 60) * 735 * 4);

    // Half, save, load, the other half must end in the same place
    const parts = want.script.split(" "), save = path.join(tmp, `${kind}.json`);
    json(game, ["run", "--script", parts.slice(0, 2).join(" "), "--save", save], tmp);
    const resumed = json(game, ["run", "--load", save, "--script", parts.slice(2).join(" ")], tmp);
    assert.deepEqual([resumed.step, resumed.state], [full.step, full.state]);

    let match = "";
    if (process.platform === "darwin") {
      const shots = ["wait", want.script].map((script, i) => {
        const file = path.join(process.argv[2] || tmp, `${kind}_${i}.png`);
        const r = json(game, ["render", file, "--script", script, "--size", "640x360", "--rays", "off"], tmp);
        assert.ok(r.boxes + r.flat > 5 && r.dropped === 0);
        return file;
      });
      const share = changed(...shots);
      assert.ok(share > 0.02, `${kind}: playing changes the picture (${(share * 100).toFixed(1)}% of it)`);
      const film = json(game, ["film", path.join(tmp, `${kind}_film`), "--script", parts.slice(0, 2).join(" "), "--every", "10", "--size", "320x180"], tmp);
      const pictures = fs.readdirSync(path.join(tmp, `${kind}_film`));
      assert.ok(film.pictures >= 2 && pictures.length === film.pictures && pictures.includes("00001.png"), JSON.stringify(film));
      const played = json(game, ["play", "--frames", "40", "--size", "320x180"], tmp);
      assert.deepEqual([played.frames, played.step], [40, 40]);
      assert.ok(played.frame_ms.average > 0 && played.frame_ms.slowest >= played.frame_ms.average && played.frame_ms.slowest_frame > 1);
      blood(["build", "game", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "--release", "--opt", "3", "--lto", "full", "-o", "out/game.wasm"]);
      const off = await browserPart(kind, dir, full, { save: fs.readFileSync(save, "utf8"), rest: parts.slice(2).join(" ") }, shots[1], want);
      match = `, same game in the browser (picture ${off.toFixed(2)} levels off, ${Math.ceil(fs.statSync(path.join(dir, "out/game.wasm")).size / 1024)} KB)`;
    }
    assert.match(json(game, ["run", "--script", "Spce"], tmp, false).error, /did you mean 'Space'/);
    console.log(`ok ${kind}: made, tested, played to step ${full.step}, saved and loaded${match}`);
  }
  for (const [kind, won] of Object.entries(EXAMPLES)) await examplePart(kind, won);
  if (browser) {
    const dir = path.join(tmp, "action");
    const blood = (args) => execFileSync("blood", args, { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
    await lookPart(dir, blood);
    oldCachePart(dir, blood);
    console.log("ok look: turned boxes and colors are right on the Mac and in the browser, an old pipeline cache is replaced");
  }
  // Never write over somebody's folder
  const before = fs.readdirSync(path.join(tmp, "fps")).sort();
  assert.match(json(PORA, ["new", path.join(tmp, "fps")], tmp, false).error, /not an empty folder/);
  assert.deepEqual(fs.readdirSync(path.join(tmp, "fps")).sort(), before);
  assert.match(json(PORA, ["new", path.join(tmp, "x"), "--kind", "fsp"], tmp, false).error, /did you mean 'fps'/);
  assert.ok(!fs.existsSync(path.join(tmp, "x")));
  assert.match(json(game(tmp), ["run", "--load", path.join(tmp, "fps.json")], tmp, false).error, /save of 'FPS room'/);
  console.log("new game: passed");
} finally {
  await browser?.close();
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
}
function game(dir) { return path.join(dir, "platformer", "out", "game"); }
