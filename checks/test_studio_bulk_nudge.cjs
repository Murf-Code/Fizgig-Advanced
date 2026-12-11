"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs");
const app=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const html=fs.readFileSync("src/fizgig/web/static/index.html","utf8");
assert.match(html,/data-bulk="invert"[^\n]*\n\s*<button[^\n]+data-bulk="up"[^\n]*\n\s*<button[^\n]+data-bulk="down"/);
const calls=[];
const st={layout:{},ready:true,locks:new Set(["locked","frozen"]),primaryBlocks:new Set(["on","off","locked","frozen","limit","negative","bad"]),
  blocks:{on:{pe:true,ps:1,ds:.3},off:{pe:false,ps:.5},locked:{ps:.2},frozen:{ps:.1},absent:{ps:1},limit:{ps:3},negative:{ps:-.05},bad:{ps:NaN}}};
let frank=false;
const a=app.indexOf("function studioNudgeBlocks("),z=app.indexOf("function studioPresetSaveOpen(",a);
const code=new Function("S","studioFrankAsked","studioSync","studioCommit","studioSchedule","stRemember",
  app.slice(a,z)+"\nreturn {studioBulk,studioNudgeBlocks};")({st},()=>frank,...["sync","undo","preview","remember"].map(x=>()=>calls.push(x)));
const {studioBulk,studioNudgeBlocks}=code;
studioBulk("up");
assert.deepEqual(st.blocks.on,{pe:true,ps:1.05,ds:.3});
assert.deepEqual(st.blocks.off,{pe:false,ps:.55});
assert.equal(st.blocks.locked.ps,.2);assert.equal(st.blocks.frozen.ps,.1);assert.equal(st.blocks.absent.ps,1);
assert.equal(st.blocks.limit.ps,3);assert.equal(st.blocks.negative.ps,0);assert.ok(Number.isNaN(st.blocks.bad.ps));
assert.deepEqual(calls,["sync","undo","preview","remember"]);
studioBulk("down");
assert.equal(st.blocks.on.ps,1);assert.equal(st.blocks.off.ps,.5);assert.equal(st.blocks.negative.ps,-.05);
const capped={a:{ps:1},b:{ps:1}};assert.equal(studioNudgeBlocks(capped,new Set(),null,.05,0,1),false);
assert.deepEqual(capped,{a:{ps:1},b:{ps:1}});
frank=true;st.blocks.on.ps=.98;st.blocks.off.ps=.01;studioBulk("up");
assert.equal(st.blocks.on.ps,1);assert.equal(st.blocks.off.ps,.05);
studioBulk("down");studioBulk("down");
assert.equal(st.blocks.off.ps,0);assert.equal(st.blocks.absent.ps,1);
console.log("Studio all-block nudge keeps locks, enable states, donor, undo, and active slider bounds");
