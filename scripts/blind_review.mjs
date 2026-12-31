#!/usr/bin/env node
// Do people rate pictures of our game like those of the games it is measured against? They judge numbered pictures
// without knowing which is which, and the rule for passing is written down before anybody answers.
//   node scripts/blind_review.mjs make OURS POE2 DIABLO4 OUT    three folders of pictures -> OUT/review.html, OUT/key.json
//   node scripts/blind_review.mjs score OUT ANSWERS.json...     the files that reviewers saved from the page
// Pictures of other games belong to their makers: use screenshots you may use, keep them out of the repository, and give
// the page only to the reviewers. Leave out pictures with text, bars or logos (ours: `./out/game render --hud off`).
import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

/** Agreed before the first answer; `make` writes it into the key. */
export const RULE = { reviewers: 5, pictures: 6, yesShare: 0.7, ratingGap: 1.0 };
const GAMES = ["ours", "poe2", "diablo4"];
const SIZE = [1920, 1080];

const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;

/** Ours passes against a game when it gets at least `yesShare` of that game's "yes" and is rated at most `ratingGap` lower. */
export function score(key, sheets) {
  const { rule, pictures } = key;
  const ids = new Set(sheets.map((s) => s.reviewer));
  if (ids.size !== sheets.length) throw new Error("two files are from the same reviewer");
  const got = Object.fromEntries(GAMES.map((g) => [g, { yes: [], rating: [], known: 0 }]));
  for (const s of sheets) {
    if (s.review !== key.review) throw new Error(`the answers of ${s.reviewer} belong to another review`);
    for (const [n, game] of Object.entries(pictures)) {
      const a = s.answers[n];
      if (!a || typeof a.yes !== "boolean" || typeof a.known !== "boolean" || !(a.rating >= 1 && a.rating <= 10)) throw new Error(`${s.reviewer} has not finished picture ${n}`);
      // Who knows the game is not blind any more
      if (a.known) { got[game].known++; continue; }
      got[game].yes.push(a.yes ? 1 : 0);
      got[game].rating.push(a.rating);
    }
  }
  const table = Object.fromEntries(GAMES.map((g) => [g, { judged: got[g].yes.length, known: got[g].known, yes: got[g].yes.length ? mean(got[g].yes) : null, rating: got[g].yes.length ? mean(got[g].rating) : null }]));
  const problems = [];
  if (sheets.length < rule.reviewers) problems.push(`${sheets.length} reviewers, ${rule.reviewers} are needed`);
  for (const g of GAMES) if (table[g].judged < rule.reviewers * rule.pictures / 2) problems.push(`only ${table[g].judged} blind answers for ${g}`);
  const against = Object.fromEntries(GAMES.slice(1).map((g) => [g, table.ours.judged > 0 && table[g].judged > 0
    && table.ours.yes >= rule.yesShare * table[g].yes && table.ours.rating >= table[g].rating - rule.ratingGap]));
  return { verdict: problems.length ? "not enough answers" : Object.values(against).every(Boolean) ? "same class" : "not yet the same class", against, table, problems, rule };
}

const page = (review, shots) => `<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Picture review</title>
<style>body{margin:0;background:#16171a;color:#e8e6e1;font:17px/1.5 system-ui}main{max-width:1500px;margin:auto;padding:16px}img{width:100%;display:block}
.row{display:flex;flex-wrap:wrap;gap:12px 32px;align-items:center;margin:14px 0}label{padding:6px 4px}button{font:inherit;padding:8px 20px}input[type=range]{width:220px}[hidden]{display:none}</style>
<main><div id="intro"><h1>Picture review</h1><p>You will see ${shots.length} pictures from games, one at a time and in no special order. Judge only how the picture looks: light, materials, characters, detail. Go with your first impression; it takes about five minutes. Nothing is sent anywhere: at the end you save a small file and give it back.</p><button id="go">Start</button></div>
<form id="ask" hidden><p id="count"></p><img id="shot" alt="">
<div class="row"><span>Could this be from a big-budget action RPG of the last three years?</span><label><input type="radio" name="yes" value="1" required> Yes</label><label><input type="radio" name="yes" value="0"> No</label></div>
<div class="row"><label>How good does it look? <input type="range" name="rating" min="1" max="10" step="1" value="5"> <output id="r">not set</output></label><label><input type="checkbox" name="known"> I recognise this game</label><button>Next</button></div></form>
<div id="end" hidden><h1>Thank you</h1><p>Save your answers and give the file back.</p><a id="save"><button>Save answers</button></a></div></main>
<script>
const SHOTS=${JSON.stringify(shots)},REVIEW=${JSON.stringify(review)},$=(i)=>document.getElementById(i),f=$("ask");
const order=SHOTS.map((s)=>[crypto.getRandomValues(new Uint32Array(1))[0],s]).sort((a,b)=>a[0]-b[0]).map((v)=>v[1]);
const answers={};let i=0,rated=false;
function show(){f.reset();rated=false;$("r").textContent="not set";$("shot").src=order[i].src;$("count").textContent=(i+1)+" of "+order.length;scrollTo(0,0)}
$("go").onclick=()=>{$("intro").hidden=true;f.hidden=false;show()};
f.rating.oninput=()=>{rated=true;$("r").textContent=f.rating.value+" of 10"};
f.rating.onclick=f.rating.oninput;
f.onsubmit=(e)=>{e.preventDefault();if(!rated){$("r").textContent="please choose";return}
answers[order[i].n]={yes:f.yes.value==="1",rating:+f.rating.value,known:f.known.checked};
if(++i<order.length)return show();f.hidden=true;$("end").hidden=false;
const id=crypto.randomUUID().slice(0,8),a=$("save");a.download="answers-"+id+".json";
a.href=URL.createObjectURL(new Blob([JSON.stringify({review:REVIEW,reviewer:id,answers})],{type:"application/json"}))};
</script>`;

export function make(folders, out) {
  const root = path.resolve(new URL("..", import.meta.url).pathname), rel = path.relative(root, path.resolve(out));
  if (!rel.startsWith("..") && rel !== "out" && !rel.startsWith(`out${path.sep}`)) throw new Error("the review holds pictures of other games: put it into out/ or outside the repository");
  const shots = [], key = { review: crypto.randomUUID(), made: new Date().toISOString().slice(0, 10), rule: RULE, pictures: {} };
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pora-review-"));
  try {
    const list = GAMES.map((g, i) => fs.readdirSync(folders[i]).filter((f) => /\.(png|jpe?g|webp)$/i.test(f)).sort().map((f) => [g, path.join(folders[i], f)]));
    const count = list[0].length;
    if (list.some((l) => l.length !== count) || count < RULE.pictures) throw new Error(`every game needs the same number of pictures, at least ${RULE.pictures}: ours ${list[0].length}, poe2 ${list[1].length}, diablo4 ${list[2].length}`);
    const all = list.flat();
    for (let i = all.length - 1; i > 0; i--) { const j = crypto.randomInt(i + 1); [all[i], all[j]] = [all[j], all[i]]; }
    all.forEach(([game, file], i) => {
      const [w, h] = execFileSync("ffprobe", ["-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", file], { encoding: "utf8" }).trim().split(",").map(Number);
      if (w < SIZE[0] || h < SIZE[1]) throw new Error(`${file} is ${w}x${h}; smaller pictures than ${SIZE.join("x")} would give themselves away`);
      // The same size, format and quality for all, and nothing written inside the file
      const jpg = path.join(tmp, `${i}.jpg`);
      execFileSync("ffmpeg", ["-v", "error", "-y", "-i", file, "-frames:v", "1", "-map_metadata", "-1", "-vf", `scale=${SIZE.join(":")}:force_original_aspect_ratio=increase:flags=lanczos,crop=${SIZE.join(":")},format=yuvj420p`, "-q:v", "2", jpg]);
      const n = String(i + 1);
      key.pictures[n] = game;
      shots.push({ n, src: `data:image/jpeg;base64,${fs.readFileSync(jpg).toString("base64")}` });
    });
  } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
  fs.mkdirSync(out, { recursive: true });
  fs.writeFileSync(path.join(out, "review.html"), page(key.review, shots));
  fs.writeFileSync(path.join(out, "key.json"), JSON.stringify(key, null, 1));
  return { pictures: shots.length, page: path.join(out, "review.html"), key: path.join(out, "key.json") };
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const [cmd, ...rest] = process.argv.slice(2);
  try {
    if (cmd === "make" && rest.length === 4) console.log(JSON.stringify(make(rest.slice(0, 3), rest[3])));
    else if (cmd === "score" && rest.length >= 2) {
      const read = (f) => JSON.parse(fs.readFileSync(f, "utf8"));
      console.log(JSON.stringify(score(read(path.join(rest[0], "key.json")), rest.slice(1).map(read)), null, 1));
    } else throw new Error("usage: make OURS POE2 DIABLO4 OUT | score OUT ANSWERS.json...");
  } catch (e) { console.error(`blind review: ${e.message}`); process.exit(1); }
}
