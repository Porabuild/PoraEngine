// What the tests of new games share: a project made and built the way a person does it.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const EXE = process.platform === "win32" ? ".exe" : "";
export const PORA = path.join(ROOT, "out", `pora${EXE}`);
/** Without the engine's own shader folder: a project has to find its own. */
export const env = { ...process.env };
delete env.PORA_SHADER_DIR;

/** Puts the world of `look_probe.blood` in place of the game that `pora new --kind action` made. */
export function useLookProbe(dir) {
  fs.copyFileSync(path.join(ROOT, "scripts", "look_probe.blood"), path.join(dir, "game", "game.blood"));
  for (const other of ["powers.blood", "place.blood"]) fs.rmSync(path.join(dir, "game", other)); // belong to the game this replaces
}

/** Makes a game of `kind`, or the look probe with "look", in the new folder `dir`. Returns the path of its program. */
export function makeGame(dir, kind) {
  execFileSync(PORA, ["new", dir, "--kind", kind === "look" ? "action" : kind], { env, stdio: "pipe" });
  if (kind === "look") useLookProbe(dir);
  const built = spawnSync("blood", ["build", "game.main", "--dev", "-o", `out/game${EXE}`], { cwd: dir, env, encoding: "utf8" });
  assert.equal(built.status, 0, `${kind} does not build: ${built.stdout}${built.stderr}${built.error ?? ""}`);
  return path.join(dir, "out", `game${EXE}`);
}
