"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const app = fs.readFileSync("src/fizgig/web/static/app.js", "utf8");
const source = app.match(/function sampleLightboxNeighbor\(pics, at, key\) \{[\s\S]*?\n\}/);
assert.ok(source, "Sample navigation helper must exist");
const neighbor = vm.runInNewContext("(" + source[0] + ")");
let cases = 0;
for (const scale of [1, 220]) {
  const pics = Array.from({length: 9}, (_, i) => ({
    sampleNav: {x: (i % 3) * scale, y: Math.floor(i / 3) * scale, tolerance: scale === 1 ? 0 : 2}
  }));
  for (let i = 0; i < pics.length; i++) {
    for (const [key, dx, dy] of [["ArrowLeft", -1, 0], ["ArrowRight", 1, 0], ["ArrowUp", 0, -1], ["ArrowDown", 0, 1]]) {
      const x = i % 3 + dx, y = Math.floor(i / 3) + dy;
      const expected = x < 0 || x > 2 || y < 0 || y > 2 ? -1 : y * 3 + x;
      assert.equal(neighbor(pics, i, key), expected, key + " from " + i);
      cases++;
    }
  }
  const sparse = pics.filter((_, i) => i !== 1 && i !== 3);
  assert.equal(neighbor(sparse, 0, "ArrowRight"), 1);
  assert.equal(neighbor(sparse, 0, "ArrowDown"), 4);
  cases += 2;
}
assert.match(app, /i\.closest\("#gallery"\)/);
assert.match(app, /sampleLightboxNeighbor\(S\.lb\.list, S\.lb\.at, e\.key\)/);
console.log("Sample lightbox navigation: " + cases + " direction and sparse-grid cases passed");


 // Exercise the real keydown handler for caption cards, not only the spatial helper.
const listener = app.match(/  document\.addEventListener\("keydown", \(e\) => \{\n    if \(\$\("lightbox"\)\.style\.display === "none"\) return;[\s\S]*?\n  \}\);/);
assert.ok(listener);
let handler, moved, prevented;
const captionText = {};
const S = {lb: {list: [], at: 0}};
const document = {activeElement: {tagName: "BODY"}, addEventListener: (_, fn) => { handler = fn; }};
const box = {style: {display: ""}};
const $ = id => id === "lightbox" ? box : captionText;
const ownership=app.match(/function captionTextOwnsKeys\(event, focused\) \{[\s\S]*?\n\}/);
assert.ok(ownership);
const captionTextOwnsKeys=vm.runInNewContext("("+ownership[0]+")");
vm.runInNewContext(listener[0], {S, document, $, sampleLightboxNeighbor: neighbor,captionTextOwnsKeys,
  lightboxStep: i => { moved = i; }, lightboxClose: () => {}});
let captionCases = 0;
for (const cols of [1, 3, 5]) {
  const pics = Array.from({length: cols * 3}, (_, i) => ({
    captionGrid: true, sampleNav: {x: i % cols * 220, y: Math.floor(i / cols) * 300, tolerance: 2}
  }));
  S.lb.list = pics;
  for (let i = 0; i < pics.length; i++) {
    for (const [key, delta] of [["ArrowUp", -cols], ["ArrowDown", cols], ["ArrowLeft", -1], ["ArrowRight", 1]]) {
      S.lb.at = i;
      moved = -1; prevented = false;
      handler({key, target: {}, preventDefault: () => { prevented = true; }});
      const across = key === "ArrowLeft" || key === "ArrowRight";
      const expected = across || (i + delta >= 0 && i + delta < pics.length) ? i + delta : -1;
      assert.equal(moved, expected, key + " from " + i + " in " + cols + " columns");
      assert.equal(prevented, true);
      captionCases++;
    }
  }
}
for (const key of ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]) {
  moved = -1; prevented = false;
  handler({key, target: captionText, preventDefault: () => { prevented = true; }});
  assert.equal(moved, -1);
  assert.equal(prevented, false);
  captionCases++;
}
assert.match(app, /const captionGrid = !!\(fig && fig\._cap && i\.closest\("\.captions-grid"\)\)/);
console.log("Caption lightbox navigation: " + captionCases + " keyboard cases passed");
