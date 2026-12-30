// Browser solo play must advance 60 simulation ticks per second at every display refresh rate.
import assert from "node:assert/strict";
import fs from "node:fs";
import { createFixedStepClock } from "../web/fixed_step.js";

for (const hz of [20, 30, 50, 59.94, 60, 75, 90, 120, 144, 165, 240]) {
  const clock = createFixedStepClock();
  let ticks = 0;
  const frames = Math.round(hz * 10);
  for (let i = 0; i < frames; i++) ticks += clock.advance(1 / hz);
  const perSecond = ticks / (frames / hz);
  assert.ok(Math.abs(perSecond - 60) < 0.3, `${hz} Hz display ran ${perSecond.toFixed(2)} ticks/s`);
}

// 60 Hz with realistic timestamp jitter: exactly one step per frame, no judder
{
  const clock = createFixedStepClock();
  for (let i = 0; i < 600; i++) assert.equal(clock.advance(1 / 60 + (i % 2 ? 1 : -1) * 0.0003), 1);
}

// A long hitch is dropped, not fast-forwarded
{
  const clock = createFixedStepClock();
  assert.equal(clock.advance(5), 3);
  assert.equal(clock.advance(0.001), 0);
  assert.equal(clock.advance(NaN), 0);
}

// The live solo loop must use the clock and never pass display time into the simulation
const src = fs.readFileSync(new URL("../web/pora_webgpu.js", import.meta.url), "utf8");
assert.ok(/soloClock\.advance\(/.test(src), "solo loop does not use the fixed-step clock");
assert.ok(!/pora_web_step\(game, dt, mx/.test(src), "solo loop passes display dt into the simulation");
console.log("ok fixed-step clock: 60 ticks/s at 20-240 Hz");
