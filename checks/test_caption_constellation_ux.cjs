const assert=require("node:assert/strict"),fs=require("node:fs");
const app=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const css=fs.readFileSync("src/fizgig/web/static/style.css","utf8");
const viz=fs.readFileSync("src/fizgig/web/static/caption_studio_viz.js","utf8");
const graph=viz.slice(viz.indexOf("  function tagbenchConstellation("));
assert.doesNotMatch(graph,/svg\.replaceChildren/);
assert.match(graph,/if\(camera\|\|settling\|\|pulse\|\|focusMotion\)wake\(\)/);
assert.match(graph,/cancelAnimationFrame\(frame\)/);
assert.match(graph,/model\.all\.filter/);
assert.match(graph,/options\.relationsForTag/);
assert.match(app,/savePref\("constellation",constellation\)/);
assert.match(app,/elasticity\.value="20"/);
assert.match(app,/setPreferences\?\.\(constellation\)/);
assert.match(css,/studio-tb-constellation\.no-celestial::before/);
console.log("Constellation UX integration checks passed");

assert.match(graph,/paintAttr\(path,"d",glowing\.routePath\)/);
assert.match(graph,/setAttribute\("visibility",show/);
assert.match(graph,/prefs\.glassNodes\?/);
assert.match(graph,/button\(item,String\(w\),"Preview "/);
// Hover is an approved read-only relationship preview; it must not change selection.
const hover=graph.slice(graph.indexOf("function setHoverPeer("),graph.indexOf("function setHoverPeer(")+680);
assert.match(hover,/hoveredPeer=peer/);
assert.doesNotMatch(hover,/\bchoose\(/);
assert.match(graph,/cursorCaptionPosition\(cursor,bounds/);
assert.match(graph,/paintAttr\(edge\.line,"stroke-width",style\.width\)/);
