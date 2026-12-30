#!/usr/bin/env node
// Compiles and runs every ```blood example in the agent skills in a throwaway workspace. The starter games are
// covered by test_new_game.mjs.
// Skills teach a language models barely know, so an example that stops compiling is a bug.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SKILLS = path.join(ROOT, ".agents/skills");
const names = fs.readdirSync(SKILLS).filter((n) => fs.existsSync(path.join(SKILLS, n, "SKILL.md")));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pora-skills-"));

function blood(args) {
  try {
    return execFileSync("blood", args, { cwd: tmp, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
  } catch (e) {
    throw new Error(`blood ${args.join(" ")} failed:\n${e.stdout || ""}${e.stderr || ""}`);
  }
}
// `blood test` can skip tests that do not compile, so the counts are the result
function testAll(pkg, atLeast) {
  const out = blood(["test", pkg, "--guard"]);
  const m = /picked=(\d+) executed=(\d+) passed=(\d+) failed=(\d+) skipped=\d+ refused=(\d+)/.exec(out);
  if (!m || +m[1] < atLeast || m[1] !== m[3] || m[4] !== "0" || m[5] !== "0") throw new Error(`${pkg}: tests did not all run and pass:\n${out}`);
  return +m[3];
}

try {
  for (const f of ["workspace.blood", "package.lock"]) fs.copyFileSync(path.join(ROOT, f), path.join(tmp, f));
  fs.cpSync(path.join(ROOT, "packages"), path.join(tmp, "packages"), { recursive: true, mode: fs.constants.COPYFILE_FICLONE });
  fs.cpSync(path.join(ROOT, "sim_fuzz"), path.join(tmp, "sim_fuzz"), { recursive: true });

  const ex = path.join(tmp, "packages/skill_examples");
  fs.mkdirSync(ex);
  fs.writeFileSync(path.join(ex, "package.blood"), 'Package {\n    name: "skill_examples"\n    version: "0.1.0"\n}\n');
  let blocks = 0;
  for (const n of names) {
    const md = fs.readFileSync(path.join(SKILLS, n, "SKILL.md"), "utf8");
    const wrapper = path.join(ROOT, ".claude/skills", n, "SKILL.md");
    const head = (s) => s.split("---")[1];
    if (head(md) !== head(fs.readFileSync(wrapper, "utf8"))) throw new Error(`.claude/skills/${n} header differs from .agents/skills/${n}`);
    for (const m of md.matchAll(/```blood\n([\s\S]*?)```/g)) {
      if (!/^test "/m.test(m[1])) throw new Error(`${n}: a blood example has no test`);
      fs.writeFileSync(path.join(ex, `ex${blocks++}.blood`), m[1]);
    }
  }
  if (blocks === 0) throw new Error("no examples found");
  const passed = testAll("skill_examples", blocks);
  console.log(`ok skills: ${blocks} examples, ${passed} example tests`);
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
