// The blind comparison: no picture says where it is from, a page in Chrome gives a usable file, and the rule is applied as written.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { make, RULE, score } from "./blind_review.mjs";
import { loadPlaywright } from "./playwright.mjs";

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pora-blind-"));
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
let browser = null;
try {
  const folders = ["ours", "poe2", "diablo4"].map((g, k) => {
    const dir = path.join(tmp, g);
    fs.mkdirSync(dir);
    for (let i = 0; i < RULE.pictures; i++) execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", `color=c=0x${(0x203040 + k * 0x301000 + i * 9).toString(16)}:s=${[1920, 2560, 3840][k]}x${[1080, 1440, 2160][k]}`, "-frames:v", "1", "-metadata", `title=${g}`, path.join(dir, `${g}_${i}.png`)]);
    return dir;
  });
  const out = path.join(tmp, "review");
  assert.equal(make(folders, out).pictures, RULE.pictures * 3);
  const html = fs.readFileSync(path.join(out, "review.html"), "utf8"), key = JSON.parse(fs.readFileSync(path.join(out, "key.json"), "utf8"));
  const plain = html.replace(/base64,[^"]*/g, (s) => Buffer.from(s.slice(7), "base64").toString("latin1"));
  assert.ok(!/poe2|diablo|ours|pora/i.test(plain), "the page says which game a picture is from");
  assert.throws(() => make(folders, path.resolve("docs/review")), /out\//);
  fs.rmSync(path.join(folders[1], "poe2_0.png"));
  assert.throws(() => make(folders, out), /same number/);

  browser = await loadPlaywright().chromium.launch({ headless: true, executablePath: fs.existsSync(CHROME) ? CHROME : undefined });
  const web = await browser.newPage();
  await web.goto(pathToFileURL(path.join(out, "review.html")).href);
  await web.click("#go");
  for (let i = 0; i < RULE.pictures * 3; i++) {
    await web.check('input[name=yes][value="1"]');
    // Without a rating it does not go on
    if (i === 0) { await web.click("#ask button"); assert.match(await web.textContent("#count"), /^1 of/); }
    await web.fill("input[name=rating]", "7");
    await web.click("#ask button");
  }
  const [saved] = await Promise.all([web.waitForEvent("download"), web.click("#save")]);
  const sheet = JSON.parse(fs.readFileSync(await saved.path(), "utf8"));
  assert.equal(score(key, [sheet]).verdict, "not enough answers");

  // Five reviewers who say yes to the first `yes` of our pictures and rate them `rating`; the others get yes and 8
  const five = (yes, rating, known = false) => {
    let sheets = [];
    for (let r = 0; r < RULE.reviewers; r++) {
      let mine = 0;
      sheets.push({ review: key.review, reviewer: `r${r}`, answers: Object.fromEntries(Object.entries(key.pictures).map(([n, g]) => [n, g === "ours" ? { yes: mine++ < yes, rating, known: false } : { yes: true, rating: 8, known }])) });
    }
    return score(key, sheets).verdict;
  };
  assert.equal(five(5, 7), "same class");
  assert.equal(five(4, 7), "not yet the same class");
  assert.equal(five(6, 6), "not yet the same class");
  assert.equal(five(6, 8, true), "not enough answers");
  assert.throws(() => score(key, [sheet, sheet]), /same reviewer/);
  assert.throws(() => score(key, [{ ...sheet, review: "x" }]), /another review/);
  console.log("blind review: passed");
} finally { await browser?.close(); fs.rmSync(tmp, { recursive: true, force: true }); }
