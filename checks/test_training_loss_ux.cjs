const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const app=fs.readFileSync(path.resolve(__dirname,"../src/fizgig/web/static/app.js"),"utf8");
const css=fs.readFileSync(path.resolve(__dirname,"../src/fizgig/web/static/style.css"),"utf8");
new Function(app);
const start=app.indexOf("/* TRAINING_LOSS_UX_BEGIN"),end=app.indexOf("/* TRAINING_LOSS_UX_END");
function el(tag,props={},...children){return {tag,props,children,attrs:{...props},setAttribute(k,v){this.attrs[k]=v},addEventListener(k,fn){this[k]=fn}}}
const keyStart=app.indexOf("function validationKey("),keyEnd=app.indexOf("\n",keyStart);
assert.ok(keyStart>=0&&keyEnd>keyStart);
const api=new Function("el",app.slice(keyStart,keyEnd)+"\n"+app.slice(start,end)+"\nreturn {trainingLossLegendButton,trainingLossStats,trainingEpochHover,trainingHoverFields,trainingSavedCheckpointMarker};")(el);
const input={checked:true}; let redraws=0;
const button=api.trainingLossLegendButton("Validation",{},"Fixed validation loss",input,()=>{redraws++;button._sync()});
assert.equal(button.attrs["aria-pressed"],"true");
button.click();assert.equal(input.checked,false);assert.equal(redraws,1);assert.equal(button.attrs["aria-pressed"],"false");
button.click();assert.equal(input.checked,true);assert.equal(redraws,2);
const stats=api.trainingLossStats({steps:120,stride:2,stop:{step:120,best_step:100,best_epoch:2}},[[100,2,.0922,9.77e-5],[120,3,.0911,8e-5]],[.094,.093],[[50,1,.095],[100,2,.0908]],[[50,1,.123],[100,2,.1225,null,1]],[[100,2,[.1253,.1165,.1257],0],[100,2,[.1254,.1166,null],1]],3);
assert.deepEqual(stats.rows.map(r=>r[1]),["0.0911","0.0930","0.0908","0.1225","8.00e-5"]);
assert.deepEqual(stats.groups,[["Group 1","0.1254"],["Group 2","0.1166"],["Group 3","—"]]);
assert.ok(stats.detail.includes("every 2th step"));
assert.ok(stats.stopped.includes("final LoRA: step 100"));
assert.equal(api.trainingLossStats({},[[1,1,.1]],[.1],[],[],[],0).rows.length,2);
assert.deepEqual(api.trainingHoverFields([2511,9,.1347,.00313]),[["Step","2511"],["Epoch","9"],["Loss","0.1347"]]);
assert.ok(app.includes("const fields=trainingHoverFields(pts[i]);"));
assert.ok(css.includes("flex:1 1 0; min-width:0; max-width:100%; min-height:0; height:1.4em"));

for(const anchor of ['rawOn.checked','smoothOn.checked','settingsPanel.open=false','document.removeEventListener("pointerdown",dismissSettings,true)','graph?.querySelector(".lg-settings[open]")','vgSwatch(s.group)','else box.append(el("div", {class: "field-row loss-graph-ctl"}'])assert.ok(app.includes(anchor),anchor);
assert.ok(!app.includes('class:"lg-settings-note"'));
assert.ok(!app.includes('class:"lg-settings-footer"'));
assert.ok(app.includes('if(e.key==="Escape"&&settingsPanel.open)'));
assert.ok(app.includes('aria-label":"Close graph settings"'));
assert.ok(css.includes("backdrop-filter:blur(14px)"));assert.ok(css.includes("prefers-reduced-motion:reduce"));
console.log("Loss graph UX: legend toggles, accurate metric values, validation group segment matching, optional series, settings cleanup and legacy layout checks passed.");

// Full-screen graph uses native top layer, shared data and per-view responsive axes.
for(const anchor of ['dialog.showModal()','aria-haspopup','updateTrainingGraph(host._categoryState,d)','splitTrainingGraphs(data,state,current.title)','host._fgResizeObserver=observer','current.grid?._disposeExpanded?.()','dashboard.refreshCategories?.()','if (onlyTitle && title !== onlyTitle) return'])assert.ok(app.includes(anchor),anchor);
for(const anchor of ['.fg-graph-dialog::backdrop','width:min(calc(100vw - 24px),max(65vw,520px))','height:min(calc(100dvh - 24px),max(65dvh,360px))','max-height:none','position:absolute; inset:0; width:100%; height:100%'])assert.ok(css.includes(anchor),anchor);
assert.ok(!app.includes('classList.toggle("fg-chart-expanded"'));

// Graph dialogs leave the workspace visible at desktop sizes, with a viewport-safe minimum on small windows.
{
  const size=(viewport,floor)=>Math.min(viewport-24,Math.max(viewport*.65,floor));
  assert.equal(size(1920,520),1248);
  assert.equal(size(1080,360),702);
  assert.equal(size(1280,520),832);
  assert.equal(size(720,360),468);
  assert.equal(size(480,520),456);
  assert.equal(size(320,360),296);
  assert.ok(!css.includes('.fg-graph-dialog { width:calc(100vw - 12px)'));
}

 // Equal-size dashboard plots, with responsive redraws and observer cleanup.
assert.ok(css.includes('.fg-category-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); grid-auto-rows:1fr;'));
assert.ok(!css.includes('.fg-chart-wide'));
assert.ok(!app.includes('fg-validation-card fg-chart-wide'));
assert.ok(css.includes('height:var(--fg-category-plot-height)'));
assert.ok(css.includes('.fg-category-grid:not(.fg-category-fullscreen) .loss-graph-svg { position:absolute; inset:0; width:100%; height:100%; max-height:none; }'));
assert.ok(app.includes('const W = host.clientWidth, H = host.clientHeight;'));
assert.ok(app.includes('if(W<100 || H<100)return;'));
assert.ok(app.includes('plot._fgResizeObserver?.disconnect()'));
assert.ok(app.includes('old._fgResizeObserver?.disconnect()'));
assert.ok(app.includes('externalHeading:!onlyTitle'));
assert.ok(app.includes('fg-card-heading fg-validation-heading'));
assert.ok(css.includes('@container training-leaf (max-width:560px) { #tab-training .fg-category-grid { grid-template-columns:minmax(0,1fr); } }'));

// Remove idle instructional chrome without removing the live step inspector.
assert.ok(!app.includes("Move across the graph to inspect a step. Validation markers show their exact values."));
assert.ok(app.includes('read.replaceChildren(...fields.map'));
assert.ok(css.includes('.training-loss-compact .loss-graph-read:empty { display:none; }'));
assert.ok(app.includes('class:"lg-summary-row"},metadata'));
assert.ok(app.includes('metadata.parentElement.hidden=!stats.stopped'));
assert.ok(app.includes('stepDetail:trainingStepDetail(data,pts[pts.length-1][0])'));
assert.ok(app.includes('groupValues:trainingValidationGroupValues(val,vgRows,nGroups)'));
assert.ok(css.includes('.lg-step-detail { margin-left:auto;'));
assert.ok(!app.includes('text:"Latest validation groups"'));
assert.ok(css.includes('.lg-summary-row { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap;'));

// Category graphs snap to actual completed epoch ends, even when epoch sizes differ.
// Disabled snapping and the pre-first-epoch view retain continuous step inspection.
{
  const ends=[[1,110],[2,290],[3,345]];
  assert.deepEqual(api.trainingEpochHover(ends,195,true),{step:110,epoch:1});
  assert.deepEqual(api.trainingEpochHover(ends,200,true),{step:110,epoch:1});
  assert.deepEqual(api.trainingEpochHover(ends,201,true),{step:290,epoch:2});
  assert.deepEqual(api.trainingEpochHover(ends,340,true),{step:345,epoch:3});
  assert.deepEqual(api.trainingEpochHover(ends,0,true),{step:110,epoch:1});
  assert.deepEqual(api.trainingEpochHover(ends,500,true),{step:345,epoch:3});
  assert.deepEqual(api.trainingEpochHover(ends,201,false),{step:201,epoch:null});
  assert.deepEqual(api.trainingEpochHover([],20,true),{step:20,epoch:null});
  const combined=app.slice(app.indexOf("function lossGraph("),app.indexOf("function splitTrainingGraphs("));
  const categories=app.slice(app.indexOf("function splitTrainingGraphs("),app.indexOf("function trainingLossDashboard("));
  assert.ok(!combined.includes("trainingEpochHover("));
  assert.ok(combined.includes('ctl("Snap to epochs",snapOn)'));
  assert.ok(combined.includes('set.snapEpochs=snapOn.checked;lgSave(set);onSettingsChange?.();'));
  assert.ok(categories.includes("trainingEpochHover(ends,rawStep,settings.snapEpochs!==false)"));
  assert.ok(categories.includes('hoverLabel.style.display = "none"; base();'));
  assert.ok(categories.includes('name+" "+fmt(point[1],options.rate)'));
  assert.ok(!categories.includes('epochText.textContent = "Epoch "'));
  assert.ok(categories.includes("nearest(a, step)"));
}

/* Startup and log-follow state, using the real helpers (no synthetic progress). */
{
  const start=app.indexOf("/* TRAINING_STARTUP_BEGIN */"),end=app.indexOf("/* TRAINING_STARTUP_END */");
  const S={run:{state:"running",lora:"new",stage:"Cache Preparation",progress:{note:"Caching pictures: 266 of 279"}}};
  const nodes={console:{scrollTop:0,clientHeight:100,scrollHeight:500},trainingLeaves:{dataset:{leaf:"training"}},trainingLogDetail:{hidden:false},trainingLogBadge:{dataset:{}},trainingLogFollowStatus:{},trainingLogLatest:{}};
  const f=new Function("S","$","activeTab","document",app.slice(start,end)+"\nreturn {trainingGraphKey,trainingHasLoss,trainingStartupInfo,trainingLogAtEnd,trainingLogJump,trainingLogStatus};")(S,id=>nodes[id],()=>"training",{hidden:false});
  assert.equal(f.trainingStartupInfo(S.run,null).note,"Caching pictures: 266 of 279");
  assert.equal(f.trainingStartupInfo(S.run,null).title,"Cache Preparation");
  assert.equal(f.trainingStartupInfo({lora:"x",state:"failed"},null).failed,true);
  const idle=f.trainingStartupInfo({state:"idle"},null);
  assert.equal(idle.idle,true);assert.equal(idle.live,false);assert.equal(idle.title,"Ready to train");
  assert.equal(f.trainingStartupInfo({},null).idle,true);
  assert.equal(f.trainingHasLoss({points:[[1,1,.2]]}),false);
  assert.equal(f.trainingHasLoss({points:[[1,1,null],[2,1,.1]]}),false);
  assert.equal(f.trainingHasLoss({points:[[1,1,.2],[2,1,.1]]}),true);
  assert.notEqual(f.trainingGraphKey({lora:"x",started_at:1}),f.trainingGraphKey({lora:"x",started_at:2}));
  assert.equal(f.trainingLogAtEnd(nodes.console),false);
  S.logFollowing=false;S.logUnread=true;f.trainingLogStatus();
  assert.equal(nodes.trainingLogLatest.hidden,false);
  f.trainingLogJump();assert.equal(nodes.console.scrollTop,500);assert.equal(S.logUnread,false);
  assert.equal(nodes.trainingLogLatest.hidden,true);
  S.run.state="failed";f.trainingLogStatus();assert.equal(nodes.trainingLogBadge.dataset.state,"failed");
}
for(const anchor of ['fetch("/pigeon-frames.json")','trainingGraphKey(S.run)!==key','trainingStartupRun(r)','trainingOpenLog(true)','S.logFollowing=trainingLogAtEnd'])assert.ok(app.includes(anchor),anchor);
assert.ok(css.includes(".fg-wait-pigeon"));assert.ok(css.includes(".fg-log-badge[data-state=failed]"));
console.log("Startup placeholder, real run stages, run identity and log-follow regressions passed.");

{
  const html=fs.readFileSync(path.resolve(__dirname,"../src/fizgig/web/static/index.html"),"utf8");
  assert.ok(html.indexOf('id="trainingMonitorSecondary"')<html.indexOf('id="runLoss"'),"Log remains above the graph as data arrives");
  assert.equal((html.match(/id="runLoss"/g)||[]).length,1);
  assert.ok(html.includes('id="trainingLogLatest"'));
}
(async()=>{
  const S={run:{history_id:"old",lora:"old",started_at:1}};
  const pending=[],rendered=[],sparks=[];
  const begin=app.indexOf("function trainingGraphKey("),end=app.indexOf("function trainingHasLoss(",begin);
  const from=app.indexOf("function applyLiveLossResponse("),to=app.indexOf("// a form value",from);
  const tick=new Function("S","api","drawTrainingLoss","sideSpark","document","activeTab","sideSparkVisible",app.slice(begin,end)+app.slice(from,to)+"\nreturn runLossTick;")(S,(url,_options,signal)=>new Promise(resolve=>pending.push({url,signal,resolve})),d=>rendered.push(d),d=>sparks.push(d),{hidden:false},()=>"training",()=>true);
  const old=tick(true);
  S.run={history_id:"new",lora:"new",started_at:2};
  const fresh=tick(true);
  assert.equal(pending[0].signal.aborted,true,"Switching runs cancels the old request");
  assert.equal(pending[1].signal.aborted,false,"The new run owns its own live request");
  pending[0].resolve({loss_protocol:1,revision:"a".repeat(64),data:{points:[[1,1,.9],[2,1,.8]]}});await old;
  assert.equal(S.trainingLossData,null,"Old request cannot overwrite a new run");
  const data={points:[[1,1,.2],[2,1,.1]]};
  assert.equal(S.lossRequest?.controller.signal,pending[1].signal,"Old completion must not clear the active request");
  const revision="b".repeat(64);
  pending[1].resolve({loss_protocol:1,revision,data});await fresh;
  assert.equal(S.trainingLossRevision,revision);
  assert.equal(S.lossRequest,null);
  assert.equal(S.trainingLossData,data);assert.equal(rendered.at(-1),data);
  assert.equal(sparks.at(-1),data);
  console.log("In-flight previous-run loss cannot overwrite fresh-run graphs.");
})().catch(e=>{console.error(e);process.exitCode=1;});

// Placeholder geometry: same cards and controls; decorative glyphs are not data.
for(const anchor of ["trainingMetricSlots(stats.rows)","...trainingMetricSlots()","fg-signal-field","fg-validation-heading","lg-summary-row"])assert.ok(app.includes(anchor),anchor);
assert.ok(css.includes("animation-duration:24.43s"));
assert.ok(css.includes("animation-duration:4.2s"));
assert.ok(css.includes("animation-duration:19.33s"));
{
  const a=app.indexOf("const TRAINING_SIGNAL_STYLES="),b=app.indexOf("function trainingSignalField(",a);
  const shuffle=new Function(app.slice(a,b)+"\nreturn trainingSignalStyles;")();
  const expected=["digital-waterfall","digital-waveform","matrix-breathing","signal-field"];
  const low=Object.values(shuffle(()=>0)),high=Object.values(shuffle(()=>.999));
  assert.deepEqual([...low].sort(),expected);
  assert.deepEqual([...high].sort(),expected);
  assert.notDeepEqual(low,high);
}
assert.ok(!css.includes(".fg-wait-content::before"));
assert.ok(!css.includes(".fg-wait-content::after"));


// Confirmed Stop must preserve the current view and dashboard while termination is outstanding.
(async()=>{
  const a=app.indexOf("const STOP_CONFIRM ="),b=app.indexOf("const RUN_LABELS =",a);
  const h=app.indexOf("function responseOrder()"),p=app.indexOf("async function pollRun(signal)"),q=app.indexOf("  trainingLiveIndicator();",p);
  assert.ok(h>=0&&p>h&&q>p);
  const S={run:{state:"running",lora:"mine"},editQueue:{id:"q"},viewJob:{lora:"another"}};
  const nodes=new Map(),requests=[],applied=[];
  const $=id=>{if(!nodes.has(id))nodes.set(id,{dataset:{},textContent:"",disabled:false});return nodes.get(id);};
  const api=path=>new Promise(resolve=>requests.push({path,resolve}));
  const f=new Function("S","$","api","clearTimeout","applied",app.slice(a,b)+app.slice(h,p)+app.slice(p,q)+"applied.push(S.run);}\nreturn {stopRun,pollRun};")(S,$,api,()=>{},applied);
  const stale=f.pollRun();
  const stopping=f.stopRun();
  assert.equal($("btnStop").textContent,"Stopping…");
  assert.equal($("btnStop").disabled,true);
  assert.equal($("btnStart").disabled,true);
  assert.equal(S.run.state,"running");
  assert.deepEqual(S.editQueue,{id:"q"});
  assert.deepEqual(S.viewJob,{lora:"another"});
  requests[0].resolve({state:"idle"});await stale;
  assert.equal(applied.length,0,"A pre-Stop status response must not replace the dashboard");
  const during=f.pollRun();requests[2].resolve({state:"stopped",stopping:true});await during;
  assert.equal(S.run.state,"running");
  assert.equal(applied.length,0);
  requests[1].resolve({ok:true});
  await Promise.resolve();
  requests[3].resolve({state:"stopped",stopping:true});await stopping;
  assert.equal(S.stopPending,true);
  const final=f.pollRun();requests[4].resolve({state:"stopped",stopping:false});await final;
  assert.equal(S.stopPending,false);
  assert.equal(S.run.state,"stopped");
  assert.equal(applied.length,1);
  assert.deepEqual(S.editQueue,{id:"q"});
  assert.deepEqual(S.viewJob,{lora:"another"});
  console.log("Stop pending: retained context, ignored stale poll, deferred dashboard refresh until acknowledgement.");
})().catch(e=>{console.error(e);process.exitCode=1;});


// Run history details are bounded, applied progressively, and stop on supersession.
(async()=>{
  const a=app.indexOf("async function loadRunDetails("),b=app.indexOf("async function loadRuns()",a);
  const load=new Function(app.slice(a,b)+"\nreturn loadRunDetails;")();
  const runs=Array.from({length:17},(_,i)=>({id:String(i)})),calls=[],applied=[];
  let current=true;
  await load(runs,(id,d)=>applied.push([id,d]),()=>current,async path=>{
    const ids=new URLSearchParams(path.split("?")[1]).getAll("id");
    calls.push(ids);
    if(calls.length===2)current=false;
    return {runs:ids.map(id=>({id,continue:null}))};
  });
  assert.deepEqual(calls.map(c=>c.length),[8,8]);
  assert.equal(applied.length,8);
  assert.ok(app.includes('api("/api/runs?summary=1")'));
  assert.ok(app.includes("host.replaceChildren(fragment)"));
  console.log("Run history detail batches and superseded requests passed.");
})().catch(e=>{console.error(e);process.exitCode=1;});

{
  const mk=(tag,attrs)=>({tag,attrs,children:[],append(n){this.children.push(n)}});
  const saved={mode:"train",step:2511,epoch:9,score:.092134,filename:"run-best-train-step0002511.safetensors"};
  const X=s=>s/10,Y=s=>100-s*100,VY=s=>200-s*100;
  const marker=s=>api.trainingSavedCheckpointMarker(s,0,3030,X,Y,VY,true,240,mk);
  assert.equal(marker(null),null);
  assert.equal(marker({...saved,step:4000}),null);
  assert.equal(marker({...saved,score:NaN}),null);
  const star=marker(saved);
  assert.equal(star.tag,"polygon");
  assert.equal(star.attrs.class,"lg-best-checkpoint");
  assert.equal(star.attrs.points.split(" ").length,10);
  assert.equal(star.attrs.points.split(" ")[0],"251.10,82.39");
  assert.ok(star.children[0].textContent.includes("0.092134 · Step 2511 · Epoch 9"));
  assert.ok(star.children[0].textContent.includes(saved.filename));
  assert.notEqual(marker({...saved,step:2600}).attrs.points,star.attrs.points);
  const val=marker({...saved,mode:"validation",score:.1234});
  assert.equal(val.attrs.points.split(" ")[0],"251.10,179.26");
  const hidden=api.trainingSavedCheckpointMarker({...saved,mode:"validation"},0,3030,X,Y,VY,false,240,mk);
  assert.equal(hidden.attrs.points.split(" ")[0],"251.10,231.60");
  assert.ok(hidden.children[0].textContent.includes("Validation series hidden"));
  assert.ok(app.includes("trainingSavedCheckpointMarker(data.best_checkpoint,x0,x1,X,Y,VY,set.val&&hasVal,H-B,mk)"));
  assert.ok(css.includes(".lg-best-checkpoint { fill:#E8E8E8; stroke:#303038;"));
  console.log("Retained checkpoint star: precise step, saved score, validation axis, hidden series and missing metadata.");
}
