const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const app=fs.readFileSync(path.resolve(__dirname,"../src/fizgig/web/static/app.js"),"utf8");
const css=fs.readFileSync(path.resolve(__dirname,"../src/fizgig/web/static/style.css"),"utf8");
const html=fs.readFileSync(path.resolve(__dirname,"../src/fizgig/web/static/index.html"),"utf8");
new Function(app);
const src=app.slice(app.indexOf("/* TRAINING_BENTO_BEGIN"),app.indexOf("/* TRAINING_BENTO_END"));
const cards=new Function(src+"\nreturn TRAINING_CORE_CARDS;")();
const keys=cards.flatMap(c=>c.keys);
assert.equal(keys.length,new Set(keys).size);
for(const k of ["NETWORK_DIM","DATASET_MEGAPIXELS","MAX_TRAIN_EPOCHS","BATCH_SIZE","OPTIMIZER_TYPE","LEARNING_RATE","FAMILY_EMA","KREA2_TRAINING_METHOD","FAMILY_PRECISION","BLOCKS_SWAP","TIMESTEP_SPREAD"])assert.ok(keys.includes(k),k);
assert.ok(src.includes("slot.append(node);body.append(slot)"));
assert.ok(src.includes("folder.append(n)"));
assert.ok(src.includes("owner?.style.display"));
assert.ok(app.includes("trainingCoreSync();"));
assert.ok(app.includes('dataset.trainingOrigin===card.id'));
assert.ok(css.includes("bottom:22px; height:auto"));
assert.ok(css.includes("training-find-pulse 620ms ease-in-out 3"));
assert.ok(html.includes('class="training-edge-track"'));
for(const id of ["trainingLogDetail","trainingSummaryDetail","trainingCheckpointsDetail","trainingPreviewsDetail"])assert.ok(html.includes('id="'+id+'"'),id);
assert.ok(html.indexOf('id="btnPause"')<html.indexOf('id="runLoss"'));
assert.ok(app.includes("advanced.append(...secondary)"));
assert.ok(app.includes("detail.append(compactLaunchDetails(plan,plannerSummary))"));
assert.ok(app.includes("detail.append(advanced);"));
assert.ok(app.includes("c.freeHeadroom<0?node=>summary.append(node):diagnostic"));
assert.ok(!src.includes("cloneNode"));
console.log("Bento core mapping, original row ownership, full-height leaf target and search reveal checks passed.");

// File-folder tabs retain the same four headers and mutually exclusive panels.
{
  const ids=["trainingLogDetail","trainingSummaryDetail","trainingCheckpointsDetail","trainingPreviewsDetail"];
  const buttons=ids.map(id=>({expanded:"false",getAttribute:()=>id,setAttribute(k,v){this.expanded=v;}}));
  const details=ids.map(id=>({id,hidden:true}));
  const panel={hidden:true,querySelectorAll:()=>details};
  const host={dataset:{},querySelector:()=>panel,querySelectorAll:()=>buttons};
  const select=new Function(app.slice(app.indexOf("function trainingMonitorSelect("),app.indexOf("function wireTrainingWorkspace("))+"\nreturn trainingMonitorSelect;")();
  for(const id of ids){assert.equal(select(host,id),id);assert.deepEqual(details.filter(d=>!d.hidden).map(d=>d.id),[id]);assert.equal(buttons.filter(b=>b.expanded==="true").length,1);assert.equal(panel.hidden,false);}
  assert.equal(select(host,ids[3]),"");assert.ok(panel.hidden);assert.ok(details.every(d=>d.hidden));
  const row=html.slice(html.indexOf('class="training-monitor-tabs"'),html.indexOf('id="trainingMonitorPanel"'));
  for(const id of ids)assert.ok(row.includes('aria-controls="'+id+'"'));
  assert.ok(css.includes(".training-monitor-tab[aria-expanded=true]"));
}

assert.ok(app.includes('S.outputDirectoryRow=host.querySelector(\'.form-row[data-key="LORA_OUTPUT_DIR"]\')'));
assert.ok(app.includes('modelOutput.append(S.outputDirectoryRow)'));
assert.ok(app.includes('trainingCoreSlot(host,"LORA_NAME"'));
assert.ok(css.includes('#sec-output:not(:has(.form-row[data-key]))'));

// Responsive bento uses the same real setting nodes and planner, with a distinct estimate area.
assert.ok(!src.includes('id:"trainingBlockMemoryEstimate"'));
assert.ok(app.includes('const target = note;'));
assert.ok(app.includes('target.append(live);'));
assert.ok(css.includes('@container training-leaf (min-width:1150px)'));
assert.ok(css.includes('grid-template-columns:minmax(0,1.15fr) minmax(0,1fr) minmax(0,1fr)'));
assert.ok(css.includes('timestep-map-plot { max-height:none; width:100%; height:auto; }'));
assert.ok(css.includes('@container training-workspace (min-width:1250px)'));

// The shared toolbar uses one wrapping row: metrics left, controls right, no fixed wide-window gate.
{
  const row=html.slice(html.indexOf('class="training-control-row"'),html.indexOf('id="resumeChoice"'));
  assert.ok(row.includes('id="runPerf"')&&row.includes('id="btnStop"'));
  assert.ok(css.includes('.training-control-row { display:flex; flex-wrap:wrap;'));
  assert.ok(css.includes('margin-left:auto; justify-content:flex-end; align-self:flex-start;'));
}

// Advanced folders preserve original schema cards and suppress empty categories.
{
  const {folders,folderFor,visible}=new Function(src+"\\nreturn {folders:TRAINING_MORE_FOLDERS,folderFor:trainingMoreFolderFor,visible:trainingMoreCardVisible};".replace("\\n","\n"))();
  assert.equal(folders.length,3);
  assert.equal(folderFor("captions"),"data");
  assert.equal(folderFor("subjects"),"data");
  assert.equal(folderFor("memory"),"training");
  assert.equal(folderFor("other"),"files");
  assert.equal(folderFor("refmod"),"training");
  assert.equal(folderFor("future"),"training");
  assert.equal(visible({style:{display:"none"},querySelectorAll:()=>[]}),false);
  assert.equal(visible({style:{},querySelectorAll:()=>[]}),false);
  assert.equal(visible({style:{},querySelectorAll:()=>[{style:{display:"none"},dataset:{key:"X"}}]}),false);
  assert.equal(visible({style:{},querySelectorAll:()=>[{style:{},dataset:{key:"X"}}]}),true);
  assert.ok(app.includes('const folder=node.closest(".training-more-folder")'));
  assert.ok(app.includes('S.trainingMoreFolder=folder.dataset.folder'));
  assert.ok(css.includes('.training-more-folder[hidden]'));
}

assert.ok(src.includes('const more=el("div",{class:"training-more-settings"'));
assert.ok(!src.includes('const more=el("details"'));
assert.ok(!src.includes('more.open='));
assert.ok(app.includes('S.trainingMoreFolder===folder.dataset.folder?"":folder.dataset.folder'));
assert.ok(app.includes('more.querySelector(".training-more-panels").hidden=!selected'));
assert.ok(css.includes('.training-more-panels[hidden] { display:none!important; }'));

 // The training folder is now modal-only: existing schema nodes remain in the form.
assert.ok(src.includes('if(id!=="training"&&id!=="data")panels.append(folder)'));
assert.ok(src.includes('host.append(more,dialog,dataDialog)'));
assert.ok(src.includes('id:"trainingModelOpen"'));
assert.ok(src.includes('id:"trainingModelDialog"'));
assert.ok(src.includes('dialog.addEventListener("close"'));
assert.ok(app.includes('if(!openTrainingModelDialog())return'));
assert.ok(app.includes('if(on)$("trainingModelDialog")?.close()'));
assert.ok(css.includes('training-more-tabs { grid-template-columns:minmax(0,1fr); }'));
assert.ok(css.includes('.training-model-dialog::backdrop'));
{
  const dialog={open:false,showModal(){this.open=true;}};
  const button={hidden:false,disabled:false,setAttribute(k,v){this[k]=v;}};
  const nodes={trainingModelDialog:dialog,trainingModelOpen:button,trainingForm:{inert:false},
    trainingSettingsLeaf:{inert:false},"tab-training":{classList:{contains:()=>true}},
    trainingModelClose:{focus(){}}};
  const open=new Function("$",app.slice(app.indexOf("function openTrainingModelDialog("),app.indexOf("function trainingSettingsLinks("))+"\nreturn openTrainingModelDialog;")(id=>nodes[id]);
  assert.equal(open(),true);assert.equal(dialog.open,true);assert.equal(button["aria-expanded"],"true");
  dialog.open=false;nodes.trainingForm.inert=true;assert.equal(open(),false);assert.equal(dialog.open,false);
  nodes.trainingForm.inert=false;button.hidden=true;assert.equal(open(),false);
  button.hidden=false;nodes.trainingSettingsLeaf.inert=true;assert.equal(open(),false);
}
console.log("Training & model popup placement, search routing and lock checks passed.");

// Compact model dialog shares the viewport sizing policy but does not stretch to fill it.
{
  const rule=css.match(/#tab-training \.training-model-dialog \{ position:fixed;[^}]+\}/)?.[0]||"";
  assert.ok(rule.includes('width:min(943px,calc(100vw - 24px),max(74.75vw,598px))'));
  assert.ok(rule.includes('height:auto; max-height:min(977.5px,calc(100dvh - 24px),max(74.75dvh,414px))'));
  assert.ok(css.includes('.training-model-dialog-body { flex:0 1 auto; min-height:0; overflow:auto;'));
  assert.ok(!css.includes('.training-model-dialog { width:calc(100vw - 16px)'));
  const size=(v,floor,cap)=>Math.min(cap,v-24,Math.max(v*.7475,floor));
  assert.ok(Math.abs(size(1920,598,943)-943)<1e-8);
  assert.ok(Math.abs(size(1080,414,977.5)-807.3)<1e-8);
  assert.ok(Math.abs(size(1280,598,943)-943)<1e-8);
  assert.ok(Math.abs(size(720,414,977.5)-538.2)<1e-8);
  assert.ok(Math.abs(size(480,598,943)-456)<1e-8);
  assert.ok(Math.abs(size(320,414,977.5)-296)<1e-8);
}

// Launch actions share the persistent training control bar, not the setup leaf footer.
{
  const row=html.slice(html.indexOf('class="training-control-row"'),html.indexOf('id="resumeChoice"'));
  for(const id of ["btnStart","btnQueue","btnPause","btnStop"])assert.ok(row.includes('id="'+id+'"'),id);
  assert.ok(!html.includes('class="training-settings-footer"'));
  assert.ok(!html.includes("Live progress, diagnostics and saved outputs."));
}

// Memory visualization is independent of optimizer schema rows and optional folders.
{
 const source=app.slice(app.indexOf("function buildTrainingBento("),app.indexOf("/* TRAINING_BENTO_END"));
 assert.ok(source.includes('if(def.id==="memory"){'));
 assert.ok(source.includes('body.append(buildVramVisualizer())'));
 assert.equal((app.match(/body\.append\(buildVramVisualizer\(\)\)/g)||[]).length,1);
 assert.ok(!app.includes('if (sec.id === "optimizer" && r && r.key === "OPTIMIZER_ARGS")'));
 assert.ok(app.includes('document.querySelector("#trainingMemoryVisualizer")'));
 assert.ok(css.includes('#sec-core-memory .optimizer-vram { grid-column:2/-1; grid-row:1/span 2; }'));
 assert.ok(css.includes('#sec-core-memory .optimizer-vram { order:1; grid-column:1/-1; }'));
}

assert.ok(css.includes('#tab-training .form-row.row-resume .field-label::after { display:block; width:max-content; margin:3px 0 0; white-space:nowrap;'));

// Important model settings have a prominent full-width entry before the optimizer controls.
assert.ok(src.includes('body.prepend(el("button",{type:"button",id:"trainingModelOpen"'));
assert.ok(src.includes('text:"Training & model settings"'));
assert.ok(app.includes('count.textContent=modelCount+" additional "'));
assert.ok(css.includes(':is(#sec-core-learning,#sec-core-parameters) .training-model-open { display:flex; grid-column:1/-1;'));
assert.ok(css.includes('.training-model-open-copy strong { font-size:13px;'));

// Setup and Training use the same folder button, panel surface, and responsive sizing.
assert.ok(css.includes(':is(.training-monitor-tabs,.training-more-tabs) { display:grid; gap:5px; align-items:stretch; margin:0; }'));
assert.ok(css.includes(':is(.training-monitor-panel,.training-more-panels) { position:relative; margin-top:-1px;'));
assert.ok(css.includes('.training-section-links:not(.training-more-tabs) button {'));
assert.ok(!css.includes('.training-more-tabs .training-monitor-tab {'));
assert.ok(!css.includes('.training-more-tabs .training-monitor-tab[aria-expanded=true]'));
assert.ok(app.includes('type:"button",class:"training-monitor-tab",disabled:locked'));

// The primary visualizer owns the full planner disclosure, not a second card.
assert.ok(!app.includes('id:"trainingBlockMemoryEstimate"'));
assert.ok(!css.includes('.training-block-estimate'));
assert.ok(app.includes('advanced.append(memoryPlannerDetails(plan,plannerSummary,{consolidated:true}))'));
assert.ok(app.includes('!plan.optimizer_only && !consolidated'));
assert.ok(app.includes('S.state?.kind !== "finetune"'));
for(const anchor of ['Launch budget (with allowances)','Launch budget breakdown','Maximum staged transfer pool','Modeled CPU replay snapshots','Insufficient system RAM'])assert.ok(app.includes(anchor));

// Sideways layered training mode selector preserves real schema radio values.
assert.ok(app.includes('r.kind === "radio" && r.key === "FAMILY_KIND"'));
assert.ok(app.includes('class:"training-mode-pages",role:"radiogroup","aria-label":r.label'));
assert.ok(app.includes('name:"f_"+r.key,value:c,"aria-label":c,onchange:()=>{set(c);'));
assert.ok(app.includes('for(const c of r.choices)'));
assert.ok(app.includes('lab.title = off[rb.value] || lab.dataset.choiceHelp || ""'));
assert.ok(css.includes('.training-mode-page:has(input:checked) { flex:1 1 35px;'));
assert.ok(css.includes('rotate(-90deg)'));
assert.ok(css.includes('.training-mode-page:has(input:focus-visible)'));
assert.ok(css.includes('.training-mode-page:has(input:disabled)'));
assert.ok(css.includes(':is(.training-mode-page,.training-mode-edge,.training-mode-face) { transition:none!important; }'));

// Data and captions use the existing modal idiom, with a mask-only label when appropriate.
assert.ok(src.includes('body.append(el("button",{type:"button",id:"trainingDataOpen"'));
assert.ok(!src.includes('body.prepend(el("button",{type:"button",id:"trainingDataOpen"'));
assert.ok(src.indexOf('for(const key of def.keys)trainingCoreSlot(host,key,body);') <
          src.indexOf('body.append(el("button",{type:"button",id:"trainingDataOpen"'));
assert.ok(src.includes('id:"trainingDataDialog"'));
assert.ok(app.includes('if(!openTrainingDataDialog())return;'));
assert.ok(app.includes('if(on)$("trainingDataDialog")?.close()'));
assert.ok(app.includes('dataCards.length===1&&dataCards[0].id==="sec-masks"'));
assert.ok(app.includes('masksOnly?"Masked training":"Data & captions"'));
assert.ok(app.includes('dataFolder.querySelectorAll(".section-card[data-section]")'));
{
 const dialog={open:false,showModal(){this.open=true;}};
 const button={hidden:false,disabled:false,setAttribute(k,v){this[k]=v;}};
 const nodes={trainingDataDialog:dialog,trainingDataOpen:button,trainingForm:{inert:false},trainingSettingsLeaf:{inert:false},"tab-training":{classList:{contains:()=>true}},trainingDataClose:{focus(){}}};
 const open=new Function("$",app.slice(app.indexOf("function openTrainingDataDialog("),app.indexOf("function trainingSettingsLinks("))+"\nreturn openTrainingDataDialog;")(id=>nodes[id]);
 assert.equal(open(),true);assert.equal(button["aria-expanded"],"true");
 dialog.open=false; nodes.trainingForm.inert=true;assert.equal(open(),false);assert.equal(dialog.open,false);
 nodes.trainingForm.inert=false;button.hidden=true;assert.equal(open(),false);
 button.hidden=false;nodes.trainingSettingsLeaf.inert=true;assert.equal(open(),false);
}


// Data & captions shares the model dialog's responsive dimensions and uses
// only local presentation rules; all three original schema cards remain.
assert.ok(!/\.training-data-dialog\s*\{[^}]*\b(?:width|max-height):/.test(css));
assert.match(css,/\.training-data-dialog \.training-model-dialog-body\s*\{\s*container:training-data \/ inline-size/);
assert.match(css,/\.training-data-dialog \.training-more-folder > \.section-card\s*\{[^}]*border-left:1px solid var\(--border\)/);
assert.match(css,/@container training-data \(max-width:540px\)\s*\{[\s\S]*?grid-template-columns:minmax\(0,1fr\)/);
assert.match(css,/\.training-data-dialog[^\n]*\.form-row\.kind-check:has\(input:checked\)\s*\{[^}]*border-color:var\(--accent-border\)/);
assert.ok(src.includes('sections:["subjects","masks","captions"]'));
assert.ok(src.includes('class:"training-model-dialog training-data-dialog"'));


 // Batch-aware stage estimates use image throughput, not steps or VRAM.
{
  const src=app.slice(app.indexOf("function stageExpectedMP("),app.indexOf("function renderStageRehearsal("));
  const {stageBatchThroughput,stageWorkloadEstimate}=new Function(src+"\nreturn {stageBatchThroughput,stageWorkloadEstimate};")();
  assert.deepEqual([1,2,3,4,5,6,7,8,16].map(stageBatchThroughput),[1,1.15,1.25,1.35,1.4,1.45,1.5,1.55,1.55]);
  assert.equal(stageBatchThroughput(0),null);
  assert.equal(stageBatchThroughput(1.5),null);
  const rows=[{mp:1,epochs:12,batch:1},{mp:.5,epochs:15,batch:1},{mp:.25,epochs:15,batch:2}];
  assert.deepEqual(stageWorkloadEstimate(rows,0),{savedPixels:45,savedTime:46,hasBatchGain:true});
  assert.deepEqual(stageWorkloadEstimate(rows.map(s=>({...s,batch:1})),0),{savedPixels:45,savedTime:45,hasBatchGain:false});
  assert.deepEqual(stageWorkloadEstimate([{mp:1,epochs:10,batch:2}],0),{savedPixels:0,savedTime:13,hasBatchGain:true});
  assert.deepEqual(stageWorkloadEstimate([{mp:1,epochs:1,batch:1},{mp:.5,epochs:1,batch:2}],100),{savedPixels:0,savedTime:7,hasBatchGain:true});
  assert.equal(stageWorkloadEstimate([{mp:1,epochs:10,batch:0}],0),null);
  assert.ok(app.includes("stageWorkloadEstimate(rows,mix.rehearsal)"));
  assert.ok(app.includes("base training time"));
  assert.ok(app.includes("hasBatchGain&&savedTime>0"));
  const equalBatches=[{mp:1,epochs:10,batch:2},{mp:1,epochs:10,batch:2}];
  assert.deepEqual(stageWorkloadEstimate(equalBatches,0),{savedPixels:0,savedTime:13,hasBatchGain:true});
  assert.deepEqual(stageWorkloadEstimate([{mp:1,epochs:10,batch:2},{mp:1,epochs:10,batch:1}],0),{savedPixels:0,savedTime:7,hasBatchGain:true});
  assert.deepEqual(stageWorkloadEstimate([{mp:1,epochs:10,batch:1},{mp:1,epochs:10,batch:1}],0),{savedPixels:0,savedTime:0,hasBatchGain:false});
}

// Crop controls stay in their owning switch tile, with their original DOM identity.
{
  const source=app.slice(app.indexOf("function groupDetailCropControls("),app.indexOf("// Frequency-based order for the remaining settings"));
  const makeNode=(key)=>({key,children:[],parent:null,contains(n){return this.children.some(c=>c===n||c.contains(n));},append(n){if(n.parent)n.parent.children.splice(n.parent.children.indexOf(n),1);this.children.push(n);n.parent=this;}});
  const body=makeNode("body");
  const keys=["DETAIL_CROPPING","RARE_TARGETING","VERIFY_CROPS","CONCEPT_LOSS","DETAIL_PERCENT","RARE_CROP_LEVEL"];
  const nodes=Object.fromEntries(keys.map(k=>[k,makeNode(k)]));
  for(const k of keys)body.append(nodes[k]);
  body.querySelector=s=>nodes[s.split('"')[1]]||null;
  const group=new Function("el",source+"\nreturn groupDetailCropControls;")((tag,attrs)=>makeNode(attrs.class));
  group(body);group(body);
  assert.deepEqual(body.children.map(n=>n.key),keys.slice(0,4));
  assert.equal(nodes.DETAIL_CROPPING.children[0].children[0],nodes.DETAIL_PERCENT);
  assert.equal(nodes.RARE_TARGETING.children[0].children[0],nodes.RARE_CROP_LEVEL);
  assert.ok(app.includes("groupDetailCropControls(body);"));
  assert.ok(css.includes(".crop-tile-fields[hidden]"));
}
