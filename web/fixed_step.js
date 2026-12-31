// Fixed-rate simulation clock: converts variable display-frame time into whole 60 Hz simulation steps,
// so the game runs at the same speed on a 30, 60, 144 or 240 Hz display.
export const FIXED_DT = 1.0 / 60.0;
const SNAP_S = 0.0004; // a ~60 Hz display steps exactly once per frame instead of beating 0/1/2 against the clock
const EPS_S = 1e-9;

export function createFixedStepClock(maxSteps = 3) {
  let accum = 0;
  return {
    /** Adds `elapsedS` of wall time and returns how many fixed steps to run now (`0..maxSteps`). */
    advance(elapsedS) {
      if (!(elapsedS > 0)) return 0;
      accum += Math.abs(elapsedS - FIXED_DT) < SNAP_S ? FIXED_DT : elapsedS;
      const due = Math.floor((accum + EPS_S) / FIXED_DT);
      const steps = Math.min(due, maxSteps);
      // Time we cannot catch up on (background tab, long hitch) is dropped, never replayed as fast-forward
      accum = due > maxSteps ? 0 : Math.max(0, accum - steps * FIXED_DT);
      return steps;
    },
    reset() { accum = 0; },
  };
}
