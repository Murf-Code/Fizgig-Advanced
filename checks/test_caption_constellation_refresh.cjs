"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),vm=require("node:vm");
const app=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const viz=fs.readFileSync("src/fizgig/web/static/caption_studio_viz.js","utf8");
const refresh=app.slice(app.indexOf("function captionLearningRefresh()"),app.indexOf("function renderCaptions()"));
async function check(mode,sort,filter,expected){
  const calls=[];
  const S={imageFolder:"dataset",cap:{studioExploreMode:mode,studioLearningFilter:filter}};
  const ctx={S,capFolder:()=>S.imageFolder,Date,CAP_LEARNING_REFRESH_MS:1000,captionLearningEnsureFolder(){},
    api:async()=>({images:[]}),CaptionStudioLearning:{index:()=>new Map(),shouldAutoEnable:()=>false},
    $:()=>({value:sort}),document:{activeElement:null},renderCaptions:()=>calls.push("rebuild"),
    captionLearningUpdateMounted:()=>calls.push("update")};
  vm.runInNewContext(refresh+"\ncaptionLearningRefresh();",ctx);
  await S.cap.learningRequest;
  assert.deepEqual(calls,[expected]);
}
(async()=>{
  await check("constellation","loss-high","all","update");
  await check("constellation","name","stuck","update");
  await check("constellation","loss-low","stuck","update");
  await check("list","loss-high","all","rebuild");
  await check("waterfall","name","stuck","rebuild");
  await check("list","name","all","update");
  assert.match(app,/snapshot=network\?\.snapshotMap\?\.\(\)/);
  assert.match(app,/snapshot\.picked===\(S\.cap\.studioExplorePickedTag\|\|null\)/);
  assert.match(app,/\}:explicitResume\|\|refreshResume/);
  assert.match(app,/if\(mountedExploreView===view\)return;\s*\/\/[^\n]*\n\s*rememberTagScroll\(\);\s*rememberConstellation\(\)/);
  assert.doesNotMatch(app,/if\(view!=="constellation"\)S\.cap\.studioConstellationRefresh=null/);
  const save=app.slice(app.indexOf("  const rememberConstellation=()=>{"),app.indexOf("  S.cap.studioStageDispose=()=>{"));
  const items=[],network={dataset:{mapKey:"dataset|.txt"},mapRevision:3,mapItems:items,
    snapshotMap:()=>({picked:"anchor",zoom:4,pan:{x:12,y:34}})};
  const S={imageFolder:"dataset",cap:{studioExplorePickedTag:"anchor"}};
  const capture=new Function("S","fullStage","captionMapKey","mountedExploreView",
    save+"\nrememberConstellation();");
  capture(S,{querySelector:()=>network},()=>S.imageFolder+"|.txt","constellation");
  assert.equal(S.cap.studioConstellationRefresh.zoom,4);
  const saved=S.cap.studioConstellationRefresh;
  capture(S,{querySelector:()=>null},()=>S.imageFolder+"|.txt","waterfall");
  assert.equal(S.cap.studioConstellationRefresh,saved);
  S.imageFolder="other";
  capture(S,{querySelector:()=>network},()=>S.imageFolder+"|.txt","constellation");
  assert.equal(S.cap.studioConstellationRefresh,saved);
  assert.match(app,/resume\.items===datasetItems/);
  assert.match(viz,/stage\.snapshotMap=\(\)=>\(\{/);
  assert.match(viz,/cameraTo\(state\.zoom,\{\.\.\.state\.pan\},false\)/);
  console.log("Constellation refresh and camera restoration regression checks passed");
})().catch(error=>{console.error(error);process.exitCode=1;});
