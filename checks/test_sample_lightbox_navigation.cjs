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
