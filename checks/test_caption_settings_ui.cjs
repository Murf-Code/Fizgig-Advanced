"use strict";
// The global checkbox switch has flex-basis:32px. A column-form label in
// Settings must override that basis or the switch becomes tall and sideways.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const css=fs.readFileSync("src/fizgig/web/static/style.css","utf8");
const app=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const html=fs.readFileSync("src/fizgig/web/static/index.html","utf8");
const checkbox=css.match(/\.caption-settings-field input\[type=checkbox\]\{([^}]*)\}/);
assert(checkbox,"missing Settings switch override");
assert.match(checkbox[1],/flex\s*:\s*0 0 auto/);
assert.match(checkbox[1],/width\s*:\s*34px\s*;\s*height\s*:\s*20px/);
assert.match(checkbox[1],/align-self\s*:\s*flex-start/);
const caret=css.match(/\.caption-settings-advanced>summary::after\{([^}]*)\}/);
assert(caret,"missing Advanced disclosure arrow");
assert.match(caret[1],/border-right:\s*2px solid/);
assert.match(caret[1],/transform:rotate\(45deg\)/);
assert.match(app,/Caption generation & batch tools/);
assert.match(app,/AI captioning models, trigger words, and batch caption actions/);
assert.match(html,/id="meDialogWindow"/);
// Image Prep moved to a full-window glass editor with an explanatory header
// and contextual tools in the Advanced disclosure; the retired quick-note
// and old guide dropdown are no longer required.
assert.match(html,/All edits use Fizgig's existing editor/);
assert.match(html,/class="me-advanced-panel" id="meAdvancedPanel"/);
assert.match(html,/Mask, view &amp; watermark options/);
assert.doesNotMatch(html,/class="me-dialog-guide"/);
// The launcher is intentionally unnumbered in the layered Image Prep UI.
assert.match(html,/<details class="mask-edit" id="maskEdit">\s*<summary[^>]*>\s*<span class="me-sum-title">Open Image Editor<\/span>/);
assert.equal((html.match(/id="meCanvas"/g)||[]).length,1);
console.log("Settings switch orientation, advanced label, and glass editor guidance passed");
