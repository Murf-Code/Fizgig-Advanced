"use strict";
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const rail=require("../src/fizgig/web/static/caption_thumb_rail.js");
const viz=require("../src/fizgig/web/static/caption_studio_viz.js");
const app=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const server=fs.readFileSync("src/fizgig/web/server.py","utf8");
const worker=fs.readFileSync("src/fizgig/web/static/caption_studio_graph_worker.js","utf8");

// The saved preview-height preference determines thumbnail resolution,
// including a portrait's tall display, while landscape images stay small.
const portrait=[400,1400],landscape=[1800,750];
assert.equal(rail.imageSizeForRow(160,landscape,1,360),160);
assert(rail.imageSizeForRow(160,portrait,1,360)>rail.imageSizeForRow(160,landscape,1,360));
assert(rail.imageSizeForRow(180,portrait,1,720)>=rail.imageSizeForRow(180,portrait,1,160));
assert([160,224,320,384].includes(rail.imageSizeForRow(600,portrait,2,720)));
for(const w of [60,140,300,700])for(const dpr of [1,1.5,2])
  assert([160,224,320,384].includes(rail.imageSizeForRow(w,[700,700],dpr,360)));
assert.match(app,/function studioThumbGeometry\(items,railWidth,gap=14,previewHeight=360\)/);
assert.match(app,/geometry=studioThumbGeometry\(items,width,14,previewHeight\)/);
assert.match(app,/imageSizeForRow\(railWidthForThumb,it\.size/);
assert.match(app,/row\("Image preview max height \(px\)",preview,/);
assert.doesNotMatch(app,/Math\.min\(306,width\*ratio\)/);
assert.match(app,/function captionStageMediaFor\(it\)/);
assert.match(app,/\/api\/preview\?path=/);
assert.match(app,/class:"studio-preview"\},captionStageMediaFor\(current\)/);
assert.match(server,/if path == "\/api\/preview":/);
assert.match(server,/size=1600/);
assert.match(server,/if path == "\/api\/thumb":/);
assert.match(server,/min\(384, requested\)/);
assert.match(server,/def _thumb_disk_path\(key\):/);
assert.match(server,/st\.st_mtime_ns/);
assert.match(server,/threading\.BoundedSemaphore\(3\)/);
assert.match(app,/const redraw=\(\)=>\{/);
assert.match(app,/if\(previousTagKeys&&keys\.length===previousTagKeys\.length/);
assert.match(app,/tags\.scrollTop=previousScroll;/);
assert.match(app,/S\.cap\.studioStageDispose\?\.\(\);/);
assert.match(app,/clearExploreStage\(\);/);
assert.match(app,/S\.cap\.studioGraphPending\?\.cancel\?\.\(\);/);
assert.match(app,/const generation=exploreGeneration;/);
assert.match(app,/if\(mountedExploreView===view\)return;/);
assert.match(app,/new Worker\("\/caption_studio_graph_worker\.js"\)/);
assert.match(app,/cancel:\(\)=>work\.cancel\?\.\(\)/);
assert.match(worker,/importScripts\("\/caption_studio_viz\.js"\)/);
assert.match(worker,/self\.onmessage=event=>/);
assert(viz.tagbenchModel([{tags:["lion","blue"]}]).nodes.length>0);

// Verify worker produces the *same* model as the existing TagBench algorithm
// when invoked with multiple tags and category-color mappings.
const items=[{tags:["lion","blue","smiling"]},{tags:["lion","red"]},
             {tags:["blue","smiling","lion"]},{tags:["red","tree"]}];
let last;
const sandbox={self:{postMessage(msg){last=msg;}},importScripts(path){
  assert.equal(path,"/caption_studio_viz.js");
  sandbox.self.CaptionStudioViz=viz;
}};
vm.runInNewContext(worker,sandbox);
sandbox.self.onmessage({data:{items,categories:{tags:{}}}});
assert(!last.error, String(last.error));
const expected=viz.tagbenchModel(items,{tags:{}});
assert.equal(last.model.nodes.length,expected.nodes.length);
assert.deepEqual([...last.model.colors], [...expected.colors]);
assert.deepEqual(last.model.edges,expected.edges);
assert.deepEqual(last.model.nodes.map(n=>[n.tag,n.x,n.y]),
  expected.nodes.map(n=>[n.tag,n.x,n.y]));
console.log("Caption CPU perf: adaptive thumbnails, preview cache, tag-button reuse and view cancellation OK");


// Compare the bounded pair counter against the original string-key
// implementation. Repeated tags, case/whitespace, ties and the 120-tag
// cutoff must not change the frequency, edge weights or ordering.
function referencePairs(rows,top){
  const keep=new Set(top.map(n=>n.tag)),pairs=new Map();
  for(const row of rows){
    const tags=[...new Set((row.tags||[]).map(t=>String(t).trim().toLocaleLowerCase()).filter(t=>keep.has(t)))];
    for(let i=0;i<tags.length;i++)for(let j=i+1;j<tags.length;j++){
      const a=tags[i],b=tags[j],key=a<b?a+"\0"+b:b+"\0"+a;
      pairs.set(key,(pairs.get(key)||0)+1);
    }
  }
  return [...pairs].map(([key,w])=>{const [a,b]=key.split("\0");return {a,b,w};})
    .sort((a,b)=>b.w-a.w||a.a.localeCompare(b.a)||a.b.localeCompare(b.b));
}
let seed=71291;
const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed;};
const dense=Array.from({length:1500},(_,i)=>({
  tags:["common"," COMMON ","", "café","cafe\u0301",
    ...Array.from({length:52},()=> "tag_"+(random()%153)),
    "rare_"+i],
  coverIndex:i
}));
for(const rows of [[],[{tags:[]}],[{tags:["ONE","one"," one "]}],items,dense]){
  const model=viz.tagbenchModel(rows);
  assert.deepEqual(model.edges,referencePairs(rows,model.top));
  const links=new Map();
  for(const {a,b} of model.edges){
    links.set(a,(links.get(a)||0)+1);links.set(b,(links.get(b)||0)+1);
  }
  assert.deepEqual(model.linkCounts,links);
}
console.log("Caption pair counting: exact reference parity including dense captions and vocabulary cutoff");


// The hot label-placement path must choose the exact same candidate as
// exhaustive scoring, including tied scores, clipping and touching bounds.
const viewport={left:0,right:100,top:0,bottom:100};
const rect=()=>{const x=(random()%140)-20,y=(random()%140)-20;
  return {left:x,right:x+random()%40,top:y,bottom:y+random()%40};};
const oldScore=(box,boxes,discs,tag)=>
  (box.left<viewport.left||box.right>viewport.right||box.top<viewport.top||box.bottom>viewport.bottom?20:0)+
  boxes.filter(b=>b.left<box.right&&box.left<b.right&&b.top<box.bottom&&box.top<b.bottom).length*4+
  discs.filter(d=>d.tag!==tag&&d.x+d.r>box.left&&d.x-d.r<box.right&&d.y+d.r>box.top&&d.y-d.r<box.bottom).length;
for(let trial=0;trial<300;trial++){
  const boxes=Array.from({length:trial%120},rect);
  const discs=Array.from({length:trial%121},(_,i)=>({tag:String(i),x:random()%100,y:random()%100,r:random()%20}));
  const candidates=Array.from({length:4},rect),tag=String(trial%120);
  let oldBest=Infinity,newBest=Infinity,oldIndex=-1,newIndex=-1;
  for(const [i,box] of candidates.entries()){
    const score=oldScore(box,boxes,discs,tag);
    assert.equal(viz.labelCollisionScore(box,boxes,discs,tag,viewport),score);
    const fast=viz.labelCollisionScore(box,boxes,discs,tag,viewport,newBest);
    if(score<oldBest){oldBest=score;oldIndex=i;}
    if(fast<newBest){newBest=fast;newIndex=i;}
  }
  assert.equal(newIndex,oldIndex);assert.equal(newBest,oldBest);
}
console.log("Caption label placement: exact candidate parity with bounded collision scoring");
