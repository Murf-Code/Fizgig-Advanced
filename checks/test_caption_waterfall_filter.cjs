"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs");
const Tags=require("../src/fizgig/web/static/caption_studio_tags.js");
const app=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const css=fs.readFileSync("src/fizgig/web/static/style.css","utf8");
const from=app.indexOf("  const waterfallQuery=");
const to=app.indexOf("  const mapReturn=",from);
const query=new Function("CaptionStudioTags",app.slice(from,to)+"return waterfallQuery;")(Tags);
const state={tag:"lion",peer:"blue eyes",branchTrail:["feline","lion"]};
const predicate=Tags.compileSearch(query(state));
assert.equal(predicate(["feline","lion","blue eyes"]),true);
assert.equal(predicate(["lion","blue eyes"]),false);
assert.equal(Tags.compileSearch(query(state,null))(["feline","lion"]),true);
assert.ok(app.includes("directWaterfall:true"));
assert.ok(app.includes('S.cap.studioExploreMode="waterfall"'));
assert.ok(app.includes("network.resumeMap("));
const head=app.slice(app.indexOf("const header=el(\"header\",{class:\"studio-waterfall-filter"),app.indexOf("actionBar.insertBefore(header,waterfallScaleControl);",app.indexOf("const header=el(\"header\",{class:\"studio-waterfall-filter")));
assert.ok(head.includes("studio-waterfall-tag-heading"));
assert.ok(!head.includes("Filter by related tag"));
assert.ok(head.includes("...(mapState.peer?[mapState.peer]:[])"));
assert.ok(head.includes("Back to Tags"));
assert.ok(head.includes("Open in Constellation"));
assert.ok(head.includes("focusOnOpen:!mapState"),"only a new focus animates; a saved camera is restored");
assert.ok(head.includes("if(!mapState)S.cap.studioConstellationRefresh=null"));
assert.ok(head.includes("picked:focusTag"));
assert.ok(head.includes('openView("list")'));
assert.ok(head.includes('openView("constellation")'));
assert.ok(!head.includes("mapReturn()"));
assert.ok(!head.includes("preventDefault()"));
assert.ok(!head.includes('addEventListener("wheel"'));
assert.ok(!head.includes('btn("← Back to map"'));
assert.ok(!head.slice(head.indexOf('btn("← Back to Tags"'),head.indexOf("const heading=")).includes("S.cap.studioQuery="));
assert.ok(!head.includes("createTagFilterBar"));
assert.ok(app.includes('if(view==="waterfall"&&commitTagFilter())'));
assert.ok(app.includes("actionBar.insertBefore(header,waterfallScaleControl);"));
assert.ok(!app.includes("fullStage.append(header);"));
assert.ok(app.includes('actionBar.querySelector(".studio-waterfall-filter")?.remove();'));
assert.ok(!app.includes('header.addEventListener("wheel",wheel,{capture:true,passive:false});'));
assert.ok(!app.includes('header.removeEventListener("wheel",wheel,true);'));
assert.ok(css.includes('.studio-top-actions>.studio-waterfall-filter'));
assert.ok(!css.includes('.studio-tb-explore.is-filtered-waterfall'));
assert.ok(css.includes('height:36px;min-height:36px;margin:0;'));
assert.ok(css.includes('order:4;flex:1 1 100%;padding:0;border:0;'));
console.log("Shared Waterfall collection header, cumulative tag filtering, and real view navigation checks passed");

 // The toolbar back action follows the mounted view and retains its existing
 // map-return behavior from Tags after editing a Constellation image.
 {
   const start=app.indexOf("  const mapReturn=");
   const end=app.indexOf("  const returnToCollection=btn",start);
   assert(start>=0&&end>start);
   const nav=new Function("S","mountedExploreView","openView","waterfallQuery",
     app.slice(start,end)+"return mapReturn;");
   const cap={studioConstellationReturn:state,studioQuery:"keep this"};
   const calls=[];
   nav({cap},"constellation",v=>calls.push(v),query)();
   assert.deepEqual(calls,["list"]);
   assert.equal(cap.studioQuery,"keep this");
   nav({cap},"list",v=>calls.push(v),query)();
   assert.deepEqual(calls,["list","constellation"]);
   assert.equal(cap.studioQuery,query(state,null));
   const labelStart=app.indexOf("    returnToCollection.textContent=");
   const labelEnd=app.indexOf("    const showWaterfallScale=",labelStart);
   assert(labelStart>=0&&labelEnd>labelStart);
   const update=new Function("view","S","returnToCollection",app.slice(labelStart,labelEnd));
   const button={};
   update("constellation",{cap:{}},button);
   assert.deepEqual(button,{textContent:"← Back to Tags",hidden:false});
   update("list",{cap},button);
   assert.deepEqual(button,{textContent:"← Back to map",hidden:false});
   update("list",{cap:{}},button);assert.equal(button.hidden,true);
   update("waterfall",{cap},button);assert.equal(button.hidden,true);
   assert.ok(!app.includes("S.cap.studioConstellationReturn=null;\n              returnToCollection.hidden=true;"),
     "asynchronous map resume must not hide the Back to Tags button");
 }
