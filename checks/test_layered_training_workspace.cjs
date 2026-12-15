// Lightweight regression suite for the real Training workspace, without trainer/GPU dependencies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const root = path.resolve(__dirname,"../src/fizgig/web/static");
const app = fs.readFileSync(path.join(root,"app.js"),"utf8");
const html = fs.readFileSync(path.join(root,"index.html"),"utf8");
const css = fs.readFileSync(path.join(root,"style.css"),"utf8");
new Function(app);
const section = html.slice(html.indexOf('<section id="tab-training"'),html.indexOf('</section>',html.indexOf('<section id="tab-training"')));
const ids = [...section.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(new Set(ids).size,ids.length);
const original = ["tab-training","trainHelper","presets","presetSave","presetNote","presetSaveRow","trainingForm","runCardBadge","runName","runWhen","runBar","runTiles","runPerf","runHelper","runPodNote","runLoss","runImageLoss","runTrainMaps","startResumeNote","btnStart","btnQueue","btnPause","btnSampleNow","btnImageLoss","btnTrainMaps","btnSaveNow","btnReclaimNow","btnResume","btnMove","btnStop","runStatus","resumeChoice","runMove","runNowSay","sliderLive","slBase","slPos","slNeg","slAnchors","slGuidance","slApply","slReset","slSay","problems","runUpNext","console","runSummary","checkpointsInfo","checkpoints","btnViewPreviews"];
for(const id of original) assert.equal(ids.filter(x=>x===id).length,1,"Existing Training element: "+id);
const settings = section.slice(section.indexOf('id="trainingSettingsLeaf"'),section.indexOf('id="trainingMonitorLeaf"'));
const training = section.slice(section.indexOf('id="trainingMonitorLeaf"'));
for(const id of ["trainingForm","presets","startResumeNote"]) assert.ok(settings.includes('id="'+id+'"'),id);
for(const id of ["runLoss","runImageLoss","runTrainMaps","runTiles","runSummary","console","checkpoints"]) assert.ok(training.includes('id="'+id+'"'),id);
const shared=section.slice(section.indexOf('<header'),section.indexOf('</header>'));
for(const id of ["runPerf","btnResume","btnPause","btnSaveNow","btnStop","btnImageLoss","btnTrainMaps","btnSampleNow","btnReclaimNow","btnMove","resumeChoice","runNowSay","runStatus"]) assert.ok(shared.includes('id="'+id+'"'),id);
assert.ok(!section.includes('class="training-leaf-switch"'));
assert.ok(!app.includes('$("trainingSettingsTab")'));
assert.ok(!app.includes('$("trainingMonitorTab")'));
assert.ok(css.includes(".training-leaves .training-leaf-edge { display:flex; position:relative;"));
assert.ok(app.includes('if(wasSetup) trainingLeaf("training",{restore:false})'));
assert.ok(section.includes('data-leaf="settings"'));
assert.ok(section.includes('aria-hidden="true" inert'));
assert.ok(css.includes("prefers-reduced-motion:reduce"));
assert.ok(css.includes("@container training-workspace (max-width:640px)"));
assert.ok(app.includes('body.append(buildVramVisualizer())'));
assert.ok(app.includes('id:"trainingMemoryVisualizer"'));
assert.ok(!app.includes('memory.append(graph)'));
assert.ok(app.includes('buildTimestepMap(r.timestep_map)'));
assert.ok(app.includes('if (r.ok && path === "/api/start") trainingLeaf("training",{restore:false})'));
const nodes = {};
const document = {activeElement:null,querySelector:()=>pane};
const pane = {scrollTop:120};
const window = {scrollY:0,scrollTo(x,y){this.scrollY=y}};
for(const id of ["trainingLeaves","tab-training","trainingSettingsLeaf","trainingMonitorLeaf","trainingSettingsTab","trainingMonitorTab","trainingEdgeLabel","trainingLeafEdge","trainingEdgeProgress"]){
  const n=nodes[id]={id,dataset:{},attrs:{},inert:false,hidden:false,textContent:"",classList:{contains:()=>true},
    contains(el){return el===this.child},setAttribute(k,v){this.attrs[k]=v},removeAttribute(k){delete this.attrs[k]},
    focus(){document.activeElement=this},querySelector(){return this.arrow||(this.arrow={})}};
}
nodes.trainingLeaves.dataset.leaf="settings";
nodes.trainingMonitorLeaf.inert=true;
const S={values:{rank:32}};
const start=app.indexOf("function trainingLeaf("),end=app.indexOf("function trainingReveal(",start);
const pickerClosures=[];
const leaf=new Function("$","document","window","S","closeChoicePicker",app.slice(start,end)+"\nreturn trainingLeaf;")(id=>nodes[id],document,window,S,options=>pickerClosures.push(options));
nodes.trainingSettingsLeaf.child={}; document.activeElement=nodes.trainingSettingsLeaf.child;
leaf("training");
assert.equal(nodes.trainingLeaves.dataset.leaf,"training");
assert.equal(nodes.trainingMonitorLeaf.inert,false);
assert.equal(nodes.trainingSettingsLeaf.inert,true);
assert.equal(nodes.trainingSettingsLeaf.attrs["aria-hidden"],"true");
assert.equal(document.activeElement,nodes.trainingLeafEdge);
assert.equal(pane.scrollTop,0);
assert.equal(nodes.trainingLeafEdge.attrs["aria-controls"],"trainingSettingsLeaf");
assert.equal(nodes.trainingEdgeProgress.hidden,true);
pane.scrollTop=45;
leaf("settings");
assert.equal(nodes.trainingLeaves.dataset.leaf,"settings");
assert.equal(nodes.trainingSettingsLeaf.inert,false);
assert.equal(nodes.trainingMonitorLeaf.inert,true);
assert.equal(pane.scrollTop,120);
assert.equal(nodes.trainingEdgeProgress.hidden,false);
assert.equal(S.values.rank,32);
assert.deepEqual(pickerClosures,[{immediate:true}]);
leaf("training",{restore:false});
assert.equal(pane.scrollTop,0);
console.log("Layered workspace: all "+original.length+" original IDs, placement, focus, scroll, and state checks passed.");

// The view selector is owned by the queue, which vanishes without paused or queued work.
{
  const visibility=new Function(app.slice(app.indexOf("function sideQueueVisible("),app.indexOf("function queueSummary("))+"\\nreturn sideQueueVisible;".replace("\\n","\n"))();
  assert.equal(visibility({items:[]},{state:"idle"}),false);
  assert.equal(visibility({items:[]},{state:"running",lora:"active"}),false);
  assert.equal(visibility({items:[]},{state:"paused",lora:"paused"}),true);
  assert.equal(visibility({items:[{id:"one"}]},{state:"idle"}),true);
  assert.equal(visibility({items:[{id:"one"}]},{state:"paused",lora:"paused"}),true);
  assert.equal(visibility({items:[]},{state:"finished",lora:"done"}),false);
  const markup=html.slice(html.indexOf('id="sideQueue"'),html.indexOf('id="statusBar"'));
  assert.ok(markup.includes('id="jobPill"'));
  assert.ok(markup.includes('id="sideQueueOpen"'));
  assert.ok(!html.includes('id="jobPillGrip"'));
  assert.ok(css.includes(".side-queue[hidden] { display:none !important; }"));
}

// Launch controls remain accessible in either leaf without duplicating their IDs.
for(const id of ["btnStart","btnQueue"]){
  assert.ok(shared.includes('id="'+id+'"'),id);
  assert.ok(!settings.includes('id="'+id+'"'),id);
}

// Queue selector uses one status label for paused-only runs and stable native controls.
assert.ok(app.includes('state==="paused"&&!items.length?"":state'));
assert.ok(app.includes('if(button.dataset.viewSig!==signature)'));
assert.ok(app.includes('class:"job-pill-name",text:displayName'));
assert.ok(app.includes('"aria-current": on?"true":null'));
assert.ok(css.includes('.side-queue-list:empty { display:none; }'));
assert.ok(html.includes('<span>Manage queue</span>'));

// Long queue names stay on one line; full names remain available in hover titles.
assert.ok(css.includes('.job-pill-name { display:block; font-weight:600; line-height:1.35; min-width:0; max-width:100%; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }'));
assert.ok(css.includes('.side-queue :is(.job-pill-row-v,.job-pill-row-k,.job-pill-state) { min-width:0; max-width:100%; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }'));
assert.ok(app.includes('text: name || label, title: name || label'));

// Primary learning settings retain schema help, including current training-method choice notes.
{
  const begin=app.indexOf("const COMPACT_SETTING_FALLBACKS"),end=app.indexOf("function compactLearningHelp(",begin);
  const {help,reference}=new Function(app.slice(begin,end)+"\nreturn {help:compactLearningHelpText,reference:compactSettingReferenceNote};")();
  const adaptive=help({key:"ADAPTIVE_LR",label:"Adaptive LR (auto-adjust based on loss)",hint:"Starts at your Learning Rate."},true);
  assert.ok(adaptive.includes("Auto-adjust based on loss."));
  assert.ok(adaptive.includes("Starts at your Learning Rate."));
  const method={key:"KREA2_TRAINING_METHOD",label:"Training method",default:"Standard",hint:"Normal",choice_notes:{Standard:"Normal","Global replay":"Replay blocks"}};
  assert.equal(help(method,"Standard"),"Normal");
  assert.equal(help(method,"Global replay"),"Replay blocks");
  assert.equal(help({key:"FAMILY_EMA",label:"Weight averaging (EMA)",hint:"Running average"}),"Running average");
  assert.ok(app.includes('lab.querySelector(".compact-setting-label-text") || lab'));
  assert.ok(app.includes('if (!i.classList.contains("compact-setting-help"))'));
  assert.ok(app.includes('if (compactHelp) wrap.append(compactHelp.box)'));
  assert.ok(css.includes('#tab-training .compact-setting-help-box[hidden] { display:none; }'));
}

{
  const begin=app.indexOf("const COMPACT_SETTING_FALLBACKS"),end=app.indexOf("function compactLearningHelp(",begin);
  const {help,reference}=new Function(app.slice(begin,end)+"\nreturn {help:compactLearningHelpText,reference:compactSettingReferenceNote};")();
  const pure="PureSOAP: tested LR 0.00025, EMA 0.98. FP32 matrix factors; no full-model fine-tuning.";
  assert.equal(reference("OPTIMIZER_TYPE",pure),true);
  assert.equal(reference("OPTIMIZER_TYPE","Optimizer incompatible with selected training method"),false);
  assert.equal(reference("OPTIMIZER_TYPE","prodigy estimates its own learning rate"),false);
  assert.equal(reference("LEARNING_RATE","Invalid learning rate"),false);
  const informational=[
    ["OPTIMIZER_TYPE","Vesper-ME uses compact Round 13 on ordinary LoRA factors. EMA 0.98 recommended, not required. Supports Standard and, on Krea 2, Global/Selective Replay. Pause at an epoch boundary. Starting LR is not calibrated for every family."],
    ["OPTIMIZER_TYPE","Vesper-ME uses compact Round 13 on ordinary LoRA factors, with EMA 0.98. Supports Standard and, on Krea 2, Global/Selective Replay. Pause at an epoch boundary. Starting LR is not calibrated for every family."],
    ["ADAPTIVE_LR","Vesper-ME supports epoch-level Adaptive LR; keep the original mode and loss signal on resume."],
    ["ADAPTIVE_LR","PoLoRA / Polaris-ME adapts its real learning rate from the starting rate; magnitude_scale stays as set."],
    ["ADAPTIVE_LR","LoRA-TSD adapts its real learning rate; magnitude_scale stays as set, and each step's change stays capped by max_delta_norm times magnitude_scale."],
    ["LEARNING_RATE","Vesper-ME: 0.005 suggested, editable before Start; unchanged on resume."]
  ];
  for(const [key,note] of informational){
    assert.equal(reference(key,note),true,key+" guidance belongs in help");
    assert.ok(help({key,label:key},null,note).includes(note));
    assert.equal(reference(key,note+" Caution: incompatible configuration."),false);
  }
  assert.equal(reference("ADAPTIVE_LR","Adaptive LR is unavailable for this configuration."),false);
  assert.equal(reference("LEARNING_RATE","Vesper-ME: 0.005 suggested, editable before Start; unchanged on resume. Caution: unusually high starting LR for this optimizer. Check before training; your value is unchanged."),false);
  assert.equal(reference("FAMILY_KIND","Normal LoRA"),true);
  assert.equal(reference("TIMESTEP_SPREAD","Model default"),true);
  assert.ok(help({key:"OPTIMIZER_TYPE",label:"Optimizer",tip:"Optimizer details"},"puresoap",pure).includes(pure));
  assert.ok(help({key:"NETWORK_DIM",label:"Network Dim (Rank)"},32).includes("capacity"));
  assert.ok(css.includes('[data-key="DATASET_MEGAPIXELS"],[data-key="CLIP_MEGAPIXELS"]) > .field-row::after'));
}

{
  const begin=app.indexOf("const COMPACT_SETTING_FALLBACKS"),end=app.indexOf("function compactLearningHelp(",begin);
  const {help,reference}=new Function(app.slice(begin,end)+"\nreturn {help:compactLearningHelpText,reference:compactSettingReferenceNote};")();
  const reason="Fizgig LoRA Isolation is greyed out because it needs two or more subjects. Pick 2 subjects above to use it.";
  assert.equal(reference("FAMILY_PEOPLE_MODE",reason),true);
  assert.equal(reference("FAMILY_PEOPLE_MODE","Moved to another isolation mode"),false);
  assert.equal(reference("TAG_DROPOUT","A percentage from 0 to 100."),false);
  assert.equal(reference("TAG_VARIANTS","Estimated cache cost"),false);
  assert.ok(help({key:"FAMILY_PEOPLE_MODE",label:"Subject isolation",hint:"Modes explained"},"Off",reason).includes(reason));
  assert.ok(app.includes('new Set(["masks","captions","subjects","memory","optimizer","checkpoint-state"])'));
  assert.ok(app.includes('if (link && !compactHelp)'));
  assert.ok(app.includes('class:"compact-help-link"') || app.includes('class:"inline-link compact-help-link"'));
  assert.ok(css.includes('.training-more-folder > #sec-subjects { grid-column:1/-1; }'));
}

{
  const begin=app.indexOf("const TRAINING_MORE_FOLDERS="),end=app.indexOf("function trainingMoreCardVisible(",begin);
  const {sections,folder}=new Function("S",app.slice(begin,end)+"\nreturn {sections:trainingUiSections,folder:trainingMoreFolderFor};")({family:"krea2"});
  const original=[{id:"memory",title:"Memory & Precision",tab:"training",rows:[
    {key:"FAMILY_PRECISION"},{key:"BLOCKS_SWAP"},{key:"COMPILE_BLOCKS"},{key:"RESUME_TRAINING"},
    {key:"SAVE_STATE",group:"states"},{key:"SAVE_STATE_ON_TRAIN_END",group:"states"},{key:"KEEP_LAST_N_STATES",group:"states"}]},
    {id:"optimizer",tab:"training",rows:[{key:"OPTIMIZER_TYPE"},{key:"OPTIMIZER_ARGS"}]}];
  const result=sections(original);
  assert.equal(result.length,3);
  assert.equal(result[0].rows.map(r=>r.key).join(","),"FAMILY_PRECISION,BLOCKS_SWAP,COMPILE_BLOCKS");
  assert.equal(result[1].rows.map(r=>r.key).join(","),"RESUME_TRAINING,SAVE_STATE,SAVE_STATE_ON_TRAIN_END,KEEP_LAST_N_STATES");
  assert.equal(result[1].rows[1],original[0].rows[4]);
  assert.equal(original[0].rows.length,7);
  assert.equal(folder("optimizer"),"training");
  assert.equal(folder("memory"),"training");
  assert.equal(folder("checkpoint-state"),"files");
  assert.ok(app.includes("trainingUiSections(S.fam?.form?.sections || []).filter"));
  assert.ok(app.includes("trainingUiSections(S.fam.form.sections).filter"));
}

{
  const begin=app.indexOf("const TRAINING_CORE_CARDS ="),end=app.indexOf("function trainingCoreSlot(",begin);
  const cards=new Function(app.slice(begin,end)+"\nreturn TRAINING_CORE_CARDS;")();
  const keys=cards.find(c=>c.id==="learning").keys;
  assert.equal(keys.slice(-6).join(","),"FAMILY_EMA,KREA2_TRAINING_METHOD,RESOLUTION_STAGING,KREA2_SELECTIVE_BLOCK_CHECK,KREA2_DIRECTION_EDIT,KREA2_DIRECTION_TARGET_TAGS");
  assert.ok(!keys.includes("KREA2_SELECTIVE_COMPENSATION"));
  assert.equal(keys[keys.indexOf("POLORA_MAGNITUDE")+1],"PURESOAP_BOUND");
  assert.equal(cards.flatMap(c=>c.keys).filter(k=>k==="PURESOAP_BOUND").length,1);
  for(const k of ["KREA2_SELECTIVE_BLOCK_CHECK","KREA2_DIRECTION_EDIT","KREA2_DIRECTION_TARGET_TAGS"])
    assert.equal(cards.flatMap(c=>c.keys).filter(x=>x===k).length,1);
  assert.ok(app.includes('TRAINING_CORE_CARDS.filter(card => card.id !== "memory").flatMap(card => card.keys)'));
  assert.ok(app.includes('slot.hidden=!!(owner?.style.display==="none"||!row||row.style.display==="none"||slot.firstElementChild?.hidden)'));
  assert.ok(css.includes('[data-training-key="KREA2_SELECTIVE_BLOCK_CHECK"],[data-training-key="KREA2_DIRECTION_EDIT"]'));
}

{
  const begin=app.indexOf("const TRAINING_MORE_FOLDERS="),end=app.indexOf("function trainingMoreCardVisible(",begin);
  const sections=new Function("S",app.slice(begin,end)+"\nreturn trainingUiSections;")({family:"krea2"});
  const original=[{id:"other",tab:"training",rows:[{key:"ENABLE_BUCKET",group:"buckets"},{key:"BUCKET_NO_UPSCALE",group:"buckets"},{key:"METADATA_TITLE"},{key:"ENABLE_CACHE",kind:"check"}]}];
  const rows=sections(original)[0].rows;
  assert.equal(rows.map(r=>r.key).join(","),"ENABLE_BUCKET,BUCKET_NO_UPSCALE,ENABLE_CACHE,METADATA_TITLE");
  assert.equal(rows[2].group,"buckets");
  assert.equal(rows[2].kind,"check");
  assert.equal(original[0].rows[3].group,undefined);
  assert.equal(sections([{id:"other",tab:"training",rows:[{key:"ENABLE_CACHE"}]}])[0].rows.length,1);
  assert.ok(css.includes('border-left:1px solid var(--border); border-radius:0; padding:4px 0 4px 14px'));
}

{
  const begin=app.indexOf("function trainingLossRevealFraction("),end=app.indexOf("function trainingMotionEntrance(",begin);
  let svg, nextFrame=0, clock=0;
  const frames=new Map();
  const clip=s=>s._fgRevealRect;
  const mkSvg=width=>({viewBox:{baseVal:{width}},_fgRevealRect:{width:width,setAttribute(k,v){this[k]=v;}},classList:{remove(){},add(){}},getBoundingClientRect(){}});
  const node={querySelector:()=>svg};
  const {fraction,start,paint,stop}=new Function("trainingLossClip","performance","requestAnimationFrame","cancelAnimationFrame","trainingMotionAllowed",app.slice(begin,end)+"\nreturn {fraction:trainingLossRevealFraction,start:trainingLossRevealStart,paint:trainingLossRevealPaint,stop:trainingLossRevealStop};")(
    clip,{now:()=>clock},fn=>{frames.set(++nextFrame,fn);return nextFrame;},id=>frames.delete(id),()=>true);
  const step=now=>{clock=now;const current=[...frames];frames.clear();for(const [,fn] of current)fn(now);};
  assert.equal(fraction(0),0);
  assert.equal(fraction(285),0.5);
  assert.equal(fraction(525),1);
  svg=mkSvg(100);start(node);
  assert.equal(svg._fgRevealRect.width,0);
  step(285);assert.equal(svg._fgRevealRect.width,50);
  svg=mkSvg(200);paint(node,285);assert.equal(svg._fgRevealRect.width,100);
  step(525);assert.equal(svg._fgRevealRect.width,200);
  assert.equal(node._trainingReveal,null);
  start(node);assert.equal(svg._fgRevealRect.width,0);
  step(810);assert.equal(svg._fgRevealRect.width,100);
  stop(node);assert.equal(svg._fgRevealRect.width,200);
  assert.equal(frames.size,0);
  assert.ok(app.includes("trainingLossRevealStop(node);\n    node._trainingEntered=false"));
  assert.ok(app.includes("if(svgHost._trainingReveal) trainingLossRevealPaint(svgHost,performance.now())"));
  assert.ok(app.includes("if (host._trainingReveal) trainingLossRevealPaint(host,performance.now())"));
}

{
  const body=app.slice(app.indexOf("function trainingLossDashboard("),app.indexOf("function drawTrainingLoss("));
  assert.ok(body.includes("root.append(combined,categories)"));
  assert.ok(!body.includes("Category graphs"));
  assert.ok(body.includes("requestAnimationFrame(trainingMotionScan)"));
}

{
  const body=app.slice(app.indexOf("function lossGraph("),app.indexOf("function fgExpandButton("));
  assert.ok(body.includes('read.classList.add("lg-header-inspector")'));
  assert.ok(body.includes('class:"lg-compact-header"},legend,read,settingsPanel)'));
  assert.ok(body.includes('legend.setAttribute("aria-label","Training loss series")'));
  assert.ok(!body.includes('el("h3",{text:"Training loss"'));
  assert.ok(body.includes("svgHost,metrics,"));
  assert.ok(css.includes(".lg-compact-header > .lg-legend {"));
  assert.ok(css.includes("flex:0 1 auto; min-width:0; max-width:100%; flex-wrap:wrap; overflow:visible;"));
  assert.ok(css.includes(".lg-compact-header > .lg-legend > * { flex:none; white-space:nowrap; }"));
  assert.ok(!css.includes(".lg-compact-header h3"));
  assert.ok(!css.includes(".lg-compact-header > .lg-header-inspector { grid-column:"));
  assert.ok(body.includes("read.replaceChildren(...fields.map"));
  assert.ok(css.includes(".lg-compact-header > .lg-settings { margin-left:auto; flex:none; }"));
}

// Optimizer-specific Adaptive LR guidance must not linger after switching optimizers.
{
  const filter=new Function(app.slice(app.indexOf("function optimizerScopedNote("),app.indexOf("function compactSettingReferenceNote("))+"\nreturn optimizerScopedNote;")();
  const note="PoLoRA / Polaris-ME adapts its real learning rate from the starting rate; magnitude_scale stays as set.";
  for(const opt of ["polora","polaris_me"," PoLoRA "])assert.equal(filter("ADAPTIVE_LR",note,opt),note);
  for(const opt of ["muon","muon_me","adamw","puresoap","vesper_me","lora_tsd",""])assert.equal(filter("ADAPTIVE_LR",note,opt),"");
  assert.equal(filter("ADAPTIVE_LR","Other warning","muon"),"Other warning");
  assert.ok(app.includes('optimizerScopedNote(k,S.state.notes[k] || "",S.values.OPTIMIZER_TYPE)'));
  assert.ok(app.includes('optimizerScopedNote("ADAPTIVE_LR",adaptiveNote.textContent,S.values.OPTIMIZER_TYPE)'));
}

// Search for an optimizer should open its actual selector, not the advanced section.
{
  const rank=new Function(app.slice(app.indexOf("function trainingSearchRank("),app.indexOf("function trainingSearch("))+"\nreturn trainingSearchRank;")();
  const candidates=[
    {label:"Optimizer",section:"Settings section"},
    {label:"Optimizer Args",key:"OPTIMIZER_ARGS"},
    {label:"Optimizer Type",key:"OPTIMIZER_TYPE",primary:true},
    {label:"Fine-tune optimizer",key:"FT_OPTIMIZER"},
    {label:"Advanced optimization",section:"Settings section"},
  ];
  const ordered=candidates.slice().sort((a,b)=>rank(a,["optimizer"])-rank(b,["optimizer"]));
  assert.equal(ordered[0].key,"OPTIMIZER_TYPE");
  assert.ok(rank(candidates[1],["optimizer","args"])<rank(candidates[2],["optimizer","args"]));
  assert.ok(rank(candidates[3],["fine-tune","optimizer"])<rank(candidates[2],["fine-tune","optimizer"]));
  const begin=app.indexOf("const TRAINING_MORE_FOLDERS="),end=app.indexOf("function trainingMoreCardVisible(",begin);
  const sections=new Function("S",app.slice(begin,end)+"\nreturn trainingUiSections;")({family:"krea2"});
  const original={id:"optimizer",title:"Optimizer",tab:"training",rows:[{key:"OPTIMIZER_TYPE"}]};
  const renamed=sections([original])[0];
  assert.equal(renamed.title,"Advanced optimization");
  assert.equal(original.title,"Optimizer");
  assert.equal(renamed.rows,original.rows);
  assert.ok(app.includes('target:placedControl||(control&&row.contains(control)?control:null)'));
  assert.ok(app.includes('section:core?.querySelector(":scope > .card-title")?.textContent||sec.title'));
}

// The improved Selective default is a fresh web-form choice, not a saved-run migration.
{
  const decide=new Function(app.slice(app.indexOf("function selectiveCompensationDefault("),app.indexOf("function onValue("))+"\nreturn selectiveCompensationDefault;")();
  const base={OPTIMIZER_TYPE:"muon",KREA2_TRAINING_METHOD:"Global replay",KREA2_SELECTIVE_BLOCK_CHECK:true,
    KREA2_SELECTIVE_COMPENSATION:false,FAMILY_KIND:"Standard LoRA",NETWORK_TYPE:"LoRA (standard)",OPTIMIZER_ARGS:"adjust_lr_fn=match_rms_adamw"};
  const d=(change={},key="KREA2_SELECTIVE_BLOCK_CHECK",prev=false,fresh=true)=>decide({...base,...change},key,prev,fresh);
  assert.equal(d(),true);
  assert.equal(d({OPTIMIZER_ARGS:""}),true);
  for(const opt of ["muon_me","polora","polaris_me","lora_tsd","vesper_me","adamw","puresoap"])assert.equal(d({OPTIMIZER_TYPE:opt}),false);
  assert.equal(d({OPTIMIZER_ARGS:"adjust_lr_fn=original"}),false);
  assert.equal(d({NETWORK_TYPE:"LoKR (Kronecker)"}),false);
  assert.equal(d({KREA2_DIRECTION_EDIT:true}),false);
  assert.equal(d({RESUME_TRAINING:"checkpoint"}),undefined);
  assert.equal(d({},"KREA2_SELECTIVE_BLOCK_CHECK",false,false),undefined);
  assert.equal(d({},"KREA2_SELECTIVE_BLOCK_CHECK",true),undefined);
  assert.equal(d({},"KREA2_SELECTIVE_COMPENSATION",true),undefined);
  assert.equal(d({},"OPTIMIZER_TYPE","adamw"),true);
  assert.equal(d({OPTIMIZER_TYPE:"adamw"},"OPTIMIZER_TYPE","muon"),false);
  assert.equal(d({KREA2_SELECTIVE_BLOCK_CHECK:false}),undefined);
  assert.equal(d({KREA2_TRAINING_METHOD:"Standard"}),undefined);
  const begin=app.indexOf("const TRAINING_MORE_FOLDERS="),end=app.indexOf("function trainingMoreCardVisible(",begin);
  const sections=new Function("S",app.slice(begin,end)+"\nreturn trainingUiSections;")({family:"krea2"});
  const row={key:"KREA2_SELECTIVE_COMPENSATION",kind:"check",default:false};
  const input=[{id:"optimizer",tab:"training",rows:[]},{id:"other",tab:"training",rows:[row,{key:"KREA2_SELECTIVE_BLOCK_CHECK"}]}];
  const output=sections(input);
  assert.equal(output[0].rows[0].key,row.key);
  assert.equal(output[0].rows[0].default,false);
  assert.equal(output[1].rows.length,1);
  assert.equal(input[1].rows.length,2);
  assert.ok(app.includes('ctxKind()==="draft"&&!ctxIsLiveRun()'));
}

const uxStart=app.indexOf("// TRAINING_ACTION_UX_BEGIN"),uxEnd=app.indexOf("// TRAINING_ACTION_UX_END");
const ux=new Function("RUN_LABELS",app.slice(uxStart,uxEnd)+"\nreturn {trainingStatusText,trainingLogTone,trainingActionUnavailable};")({idle:"Idle"});
assert.deepEqual(ux.trainingStatusText({running:true,state:"running",stage:"Training",progress:{step:12,total_steps:100,epoch:1,total_epochs:3}}),["success","Training · Epoch 1 / 3 · Step 12 / 100"]);
assert.deepEqual(ux.trainingStatusText({running:true,state:"running",stage:"Training",validation_active:true,progress:{step:12,total_steps:100}}),["success","Validating · Step 12 / 100"]);
assert.deepEqual(ux.trainingStatusText({running:true,state:"running",stage:"Cache Preparation",progress:{note:"Caching latents: 3 of 8"}}),["success","Caching latents: 3 of 8"]);
assert.equal(ux.trainingStatusText({state:"failed"})[0],"error");
assert.deepEqual(ux.trainingStatusText({state:"paused",resume:true}),["success","Paused · Restore point saved"]);
assert.deepEqual(ux.trainingStatusText({state:"paused",resume:false}),["warning","Paused"]);
assert.equal(ux.trainingLogTone("ERROR:__main__:failed to load"),"error");
assert.equal(ux.trainingLogTone("WARNING:__main__:cache mismatch"),"warning");
assert.equal(ux.trainingLogTone("INFO:__main__:previous errors: 0"),"");
assert.equal(ux.trainingActionUnavailable({disabled:false,getAttribute:()=> "true"}),true);
assert.equal(ux.trainingActionUnavailable({disabled:false,getAttribute:()=> "false"}),false);
assert.ok(css.includes(".fg-training-action-slot[data-open=true]"));

for(const [activity,label] of [["sampling","Sampling previews"],["checkpoint","Saving checkpoint"],["restore-save","Saving restore point"],["restore-load","Restoring training state"],["reclaim","Reclaiming VRAM"],["helper","Waiting for / combining helper weights"],["final-save","Saving final weights"]]){
  assert.deepEqual(ux.trainingStatusText({state:"running",running:true,stage:"Training",activity,progress:{step:12,total_steps:100}}),[["reclaim","helper"].includes(activity)?"warning":"success",label+" · Step 12 / 100"]);
}
