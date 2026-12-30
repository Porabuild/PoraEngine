// The browser driver every browser check uses: `PLAYWRIGHT_PATH`, or `node_modules/playwright` in the engine folder.
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const PLAYWRIGHT = process.env.PLAYWRIGHT_PATH || path.join(ROOT, "node_modules", "playwright");

export function loadPlaywright() {
  if (!fs.existsSync(PLAYWRIGHT)) {
    throw new Error(`no Playwright at ${PLAYWRIGHT}: run \`npm install --no-save playwright\` in the engine folder, or set PLAYWRIGHT_PATH to an installed one`);
  }
  return createRequire(import.meta.url)(PLAYWRIGHT);
}
