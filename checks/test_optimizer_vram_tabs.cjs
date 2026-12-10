// Run the actual tab builder and optimizer renderer with a small DOM test double.
const assert = require("node:assert/strict");
const fs = require("node:fs"), vm = require("node:vm"), path = require("node:path");
const source = fs.readFileSync(path.join(__dirname,"../src/fizgig/web/static/app.js"),"utf8");
const extract = (start,end) => source.slice(source.indexOf(start),source.indexOf(end,source.indexOf(start)));
class Node {
  constructor(tag,props={},children=[]) {
    this.tag=tag; this.props=props; this.children=children; this.style={}; this.hidden=false;
    this.textContent=props.text||""; this.classList={toggle() {},remove() {}};
    this.onclick=props.onclick; this.attrs={};
  }
  append(...children){this.children.push(...children);}
  setAttribute(k,v){this.attrs[k]=v;}
  querySelectorAll(selector) {
    return this.children.flatMap(n=>[...(selector==="button"&&n.tag==="button"?[n]:[]),...(n.querySelectorAll?.(selector)||[])]);
  }
  querySelector(selector) {
    for (const n of this.children) {
      if (n.props?.class?.split(" ").includes(selector.slice(1))) return n;
      const match=n.querySelector?.(selector); if(match)return match;
    }
    return null;
  }
}
const el = (tag,props,...children)=>new Node(tag,props,children);
const S={}; let panel;
const context={el,S,document:{querySelector:()=>panel},
  renderTotalVram(host,plan){
    host.lastPlan=plan;
    // Simulate the real over-budget recommendations appearing first in the DOM.
    host.children=[];
    if(plan?.over) host.append(el("div",{class:"optimizer-vram-content"}));
  },
  renderSystemRam(host,plan){host.lastPlan=plan;}};
const code=extract("function segmentedMoveGlow(","// VRAM_SLIDE_MATH_BEGIN")+
  extract("function memoryEstimateIdentity(","async function refreshState()")+
  "\n({buildVramVisualizer,renderOptimizerVram})";
const {buildVramVisualizer,renderOptimizerVram}=vm.runInNewContext(code,context);
panel=buildVramVisualizer();
const [tabs,total,optimizer,ram]=panel.children;
const [totalButton,optButton,ramButton]=tabs.children;
assert.equal(total.hidden,false); assert.equal(optimizer.hidden,true);
const components={optimizer:"muon_me",rank:32,exact_targets:true,weights_gib:.4,gradients_gib:.4,state_gib:.4,workspace_gib:.1,compile_gib:0,resident_gib:1.2};
renderOptimizerVram({over:true,optimizer_components:components},"standard");
assert.ok(optimizer._view?.valid,"optimizer renderer must target the actual view even when Total VRAM has a nested matching class");
assert.equal(total.children[0]._view,undefined);
optButton.onclick();
assert.equal(optimizer.hidden,false);assert.equal(total.hidden,true);assert.equal(ram.hidden,true);
assert.equal(optButton.attrs["aria-pressed"],"true");
const view=optimizer._view, width=view.items.workspace.fill.style.width;
renderOptimizerVram({pending:true},"standard");
assert.equal(view.notice.hidden,false);assert.equal(view.rows.hidden,false);
renderOptimizerVram({over:true,optimizer_components:{...components,optimizer:"adamw",rank:64,workspace_gib:.8}},"standard");
assert.equal(optimizer._view,view);
assert.ok(parseFloat(view.items.workspace.fill.style.width)>parseFloat(width));
assert.match(view.subtitle.textContent,/AdamW.*Rank 64/);
renderOptimizerVram({unavailable:true,reason:"Missing archive",optimizer_components:components},"standard");
assert.equal(view.rows.hidden,false);assert.match(view.footer.textContent,/estimate only/);
ramButton.onclick();assert.equal(ram.hidden,false);assert.equal(optimizer.hidden,true);
totalButton.onclick();assert.equal(total.hidden,false);
optButton.onclick();panel=buildVramVisualizer();assert.equal(panel.children[2].hidden,false);
// Starting training freezes a matching estimate, not an empty panel.
{
  S.family="anima";S.values={OPTIMIZER_TYPE:"vesper_me",BATCH_SIZE:4};S.imageFolder="dataset";
  const estimate={optimizer_components:components,over:true};
  const busy={busy:true,unavailable:true,reason:"Memory estimate paused during training"};
  renderOptimizerVram(estimate,"standard");
  const view=panel.children[2]._view;
  renderOptimizerVram({pending:true},"standard");
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,estimate);
  assert.equal(panel.children[3].lastPlan,estimate);
  assert.equal(view.rows.hidden,false);
  assert.equal(panel._retainedMemoryNote.hidden,false);
  // Form reconstruction must retain the same plan and selected tab.
  panel=buildVramVisualizer();
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,estimate);
  assert.equal(panel.children[2]._view.rows.hidden,false);
  assert.equal(panel._retainedMemoryNote.hidden,false);
  // Unrelated preview timing and prompt text do not invalidate a valid plan.
  S.values.SAMPLE_SEED=42;
  S.values.SAMPLE_EVERY_N_EPOCHS=3;
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,estimate);
  S.values.SAMPLE_ENABLED=true;
  S.values.SAMPLE_PROMPT="first prompt";
  const withPreview={optimizer_components:components,over:true};
  renderOptimizerVram(withPreview,"standard");
  S.values.SAMPLE_PROMPT="different prompt";
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,withPreview);
  // A changed batch size must never present the old graph as current.
  S.values.BATCH_SIZE=8;
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,busy);
  assert.equal(panel.children[2]._view.rows.hidden,true);
  assert.equal(panel._retainedMemoryNote.hidden,true);
  const fresh={optimizer_components:{...components,rank:64}};
  renderOptimizerVram(fresh,"standard");
  assert.equal(panel.children[1].lastPlan,fresh);
  assert.equal(panel.children[2]._view.rows.hidden,false);
  assert.equal(panel._retainedMemoryNote.hidden,true);
  S.values.OPTIMIZER_TYPE="adamw";
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,busy);
  assert.equal(panel.children[2]._view.rows.hidden,true);
  S.fam={model_keys:["base","training_adapter"]};
  S.prefs={base:"dit",training_adapter:"adapter-a",unrelated_model:"other"};
  renderOptimizerVram(fresh,"standard");
  S.prefs.unrelated_model="new unrelated";
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,fresh);
  S.prefs.training_adapter="adapter-b";
  renderOptimizerVram(busy,"standard");
  assert.equal(panel.children[1].lastPlan,busy);
  delete S.fam;
  delete S.prefs;
}
console.log("Optimizer tab ownership, over-budget rendering, refresh, unavailable base, switching and retained training estimates passed.");

// The physical track must not shrink when a job exceeds dedicated VRAM.
const stackCode=extract("// VRAM_SLIDE_MATH_BEGIN","// VRAM_SWAP_MATH_BEGIN")+"\nupdateVramStack";
const updateStack=vm.runInNewContext(stackCode,{el});
const stack=el("div",{});
const rows=(a,b,free=0)=>[{color:"model",label:"Model",value:a},{color:"runtime",label:"Runtime",value:b},...(free?[{color:"headroom",label:"Unused",value:free}]:[])];
const approx=(a,b)=>assert.ok(Math.abs(parseFloat(a)-b)<1e-8, a+" vs "+b);
updateStack(stack,rows(6,3.6,2.4),12,12,0);
const retained=stack._segments.model;
assert.equal(stack._track.children.includes(retained),true);
approx(retained.style.width,50);
approx(stack._segments.headroom.style.width,20);
assert.equal(stack._overflow.style.width,"0%");
updateStack(stack,rows(6,7.2),13.2,12,1.2);
assert.equal(stack._segments.model,retained);
approx(retained.style.width,50);
assert.equal(stack._overflow.style.left,"100%");
assert.equal(stack._limit.style.left,"100%");
approx(stack._overflow.style.width,10);
assert.equal(stack._limit.hidden,false);
assert.match(stack.attrs["aria-label"],/1.20 GiB estimated beyond/);
updateStack(stack,rows(6,18),24,12,12);
approx(stack._overflow.style.width,100);
updateStack(stack,rows(6,6),12,12,0);
assert.equal(stack._limit.hidden,true);
assert.equal(stack._overflow.style.width,"0%");
updateStack(stack,rows(6,3),9,null,null);
approx(retained.style.width,100*6/9);
assert.equal(stack._limit.hidden,true);
const style=fs.readFileSync(path.join(__dirname,"../src/fizgig/web/static/style.css"),"utf8");
assert.match(style,/\.total-vram-bar\s*\{[^}]*width:85%[^}]*overflow:visible/);
assert.match(style,/\.total-vram-track\s*\{[^}]*background:#000[^}]*overflow:hidden/);
assert.match(style,/\.total-vram-viewport\s*\{[^}]*overflow-x:auto/);
console.log("Fixed-capacity VRAM stack, black headroom, literal spillover, and retained nodes passed.");

// Shared memory is an exception row, not a permanent sidebar meter.
const sharedVisible=vm.runInNewContext(extract("function showSharedGpuRam(", "async function pollStats(")+"\nshowSharedGpuRam");
const GiB=2**30;
assert.equal(sharedVisible({vram:[11*GiB,12*GiB],shared_gpu_bytes:1.1*GiB}),true);
assert.equal(sharedVisible({vram:[6*GiB,12*GiB],shared_gpu_bytes:1.1*GiB}),false);
assert.equal(sharedVisible({vram:[11.8*GiB,12*GiB],shared_gpu_bytes:0}),false);
assert.equal(sharedVisible({vram:[11.8*GiB,12*GiB],shared_gpu_bytes:.2*GiB}),false);
assert.equal(sharedVisible({vram:[11.8*GiB,12*GiB],shared_gpu_bytes:null}),false);
assert.equal(sharedVisible({vram:[0,0],shared_gpu_bytes:GiB}),false);
assert.equal(sharedVisible({vram:[10.8*GiB,12*GiB],shared_gpu_bytes:.5*GiB}),true);
console.log("Shared GPU RAM visibility: pressure-only exception row passed.");

// System RAM separates the planner budget from already unavailable memory and unknown measurements.
const ramBudget=vm.runInNewContext(extract("// SYSTEM_RAM_BUDGET_BEGIN","// SYSTEM_RAM_BUDGET_END")+"\nsystemRamBudget");
{
 const plan={host_total_gib:63.90,host_available_gib:49.06,host_peak_gib:20.76,host_margin_gib:2,host_fit:true,preview_enabled:true,
  phase_peaks:{load:{host_gib:18.08},train:{host_gib:17.67},preview:{host_gib:18.76}}};
 const s=ramBudget(plan);
 approx(s.occupied,14.84);approx(s.peak,18.76);approx(s.remaining,28.30);
 assert.equal(s.phaseConsistent,true);assert.equal(s.fit,true);
 const disabled=ramBudget({...plan,preview_enabled:false,host_peak_gib:20.08});
 assert.equal(disabled.phases.length,2);approx(disabled.peak,18.08);assert.equal(disabled.phaseConsistent,true);
 const over=ramBudget({...plan,host_available_gib:10,host_fit:false});
 approx(over.remaining,-10.76);assert.equal(over.fit,false);
 const unknown=ramBudget({host_total_gib:64,host_available_gib:40,host_components:{cpu_master_gib:6}});
 assert.equal(unknown.budget,null);assert.equal(unknown.fit,null);assert.equal(unknown.peak,null);
 assert.equal(ramBudget({...plan,host_available_gib:null}).remaining,null);
 assert.equal(ramBudget({...plan,host_peak_gib:25}).phaseConsistent,false);
}
console.log("System RAM budget, unknown telemetry, disabled preview, and over-budget arithmetic passed.");

assert.ok(source.includes("if (S.fam) refreshStateSoon();"),"Refresh estimate across run lifecycle transitions");
assert.ok(source.includes("Could not refresh training settings:"),"Expose form refresh failure instead of an unexplained blank graph");

 // Exercise the real capacity calculation for invalid telemetry, missing
 // component lists, over-budget cards and both packed/native precision.
 const capacity = vm.runInNewContext(extract("// VRAM_CAPACITY_MATH_BEGIN","// VRAM_CAPACITY_MATH_END")+"\nvramCapacityBreakdown");
 let matrixCount=0;
 for(const card of [8,12,16,24,48,null])
 for(const free of [0,4,8,12,16,24,48,null])
 for(const peak of [0,.1,4,8,12,24,64])
 for(const breakdown of [undefined,[["Base",peak]],[["Base",peak+1],["Rank adjustment",-1]],[["Base",peak+1]]]){
   const c=capacity({card_gb:card,free_gb:free,total_gb:peak+2,margin_gb:2,
     display_peak_gb:peak,display_breakdown:breakdown});
   approx(c.total,peak);
   assert.ok(c.rows.every(r=>Number.isFinite(r.value)&&r.value>=0));
   approx(c.rows.reduce((a,b)=>a+b.value,0),Math.max(card||0,c.combined));
   if(card&&free>card){assert.equal(c.launchFree,null);assert.equal(c.freeHeadroom,null);}
   matrixCount++;
 }
 console.log(matrixCount+" capacity arithmetic cases passed.");
 const joint=capacity({card_gb:11.99,free_gb:10.8,total_gb:10.55,margin_gb:.3,
   launch_budget_display:true,display_peak_gb:8.5,display_breakdown:[["Physical reference",8.5]],
   breakdown:[["Provisional estimated peak",10.25],["Safety margin",.3]]});
 approx(joint.total,10.55);
 approx(joint.combined,11.74);
 approx(joint.freeHeadroom,.25);
 approx(joint.launchOver,0);
 approx(joint.rows.filter(r=>r.label==="Safety margin").reduce((s,r)=>s+r.value,0),.3);
 const jointTight=capacity({card_gb:12,free_gb:10.8,total_gb:10.9,margin_gb:.3,
   launch_budget_display:true,breakdown:[["Provisional estimated peak",10.6],["Safety margin",.3]]});
 approx(jointTight.launchOver,.1);
 approx(jointTight.spillEstimate,0);
 // Synthetic payloads test rendering, not optimizer memory formula accuracy.
 const opts=["adamw","adamw8bit","pagedadamw8bit","muon","muon_me","polora","polaris_me",
   "puresoap","soap","lora_tsd","adafactor","prodigy","automagic3","automagic4",
   "ademamix8bit","pagedademamix8bit","lion8bit","custom.Optimizer"];
 let renderCount=0;
 for(const opt of opts)for(const rank of [4,16,32,64,128])for(const mode of ["normal","pending","unavailable","optimizer_only"]){
   panel=buildVramVisualizer();
   const c={optimizer:opt,rank,exact_targets:true,weights_gib:rank/100,gradients_gib:rank/100,
     state_gib:rank/50,workspace_gib:rank/200,compile_gib:opt==="polora"?.5:0,resident_gib:rank/25,
     ...(opt==="lora_tsd"?{optimizer_variant:"Vesper-ME"}:{})};
   renderOptimizerVram({optimizer_components:c},"standard");
   const v=panel._memoryViews.optimizer._view;
   assert.ok(v.valid);
   assert.match(v.subtitle.textContent,new RegExp("Rank "+rank+" "));
   if(opt==="lora_tsd")assert.match(v.subtitle.textContent,/Vesper-ME/);
   for(const item of Object.values(v.items))assert.ok(parseFloat(item.fill.style.width)>=0&&parseFloat(item.fill.style.width)<=100);
   if(mode==="pending"){
     renderOptimizerVram({pending:true},"standard");assert.equal(v.rows.hidden,false);assert.equal(v.notice.hidden,false);
   }else if(mode==="unavailable"){
     renderOptimizerVram({unavailable:true,reason:"No GPU",optimizer_components:c},"standard");
     assert.equal(v.rows.hidden,false);assert.match(v.footer.textContent,/estimate only/);
   }else if(mode==="optimizer_only"){
     renderOptimizerVram({optimizer_only:true,optimizer_components:c},"standard");assert.equal(v.rows.hidden,false);
   }
   renderCount++;
 }
 console.log(renderCount+" synthetic optimizer render scenarios passed.");


// Actual form refresh fragments: preserve first-match labels and group visibility,
// without traversing the schema and the same DOM group once per row.
{
  const indexing = extract("  const rowDefs = new Map();",
    '  document.querySelectorAll(".form-row[data-key]").forEach((row) => {');
  const groupCheck = extract("    if (grp && !checkedGroups.has(grp))", "    // a label the state renumbers");
  const formIndex = new Function("S", "groups", "hidden", indexing +
    "\nfor (const grp of groups) {" + groupCheck + "}\nreturn rowDefs;");
  let scenarios = 0;
  for (let n = 1; n <= 128; n++) {
    const rows = Array.from({length:n}, (_,i) => ({key:"k"+i, label:"Label "+i}));
    const sections = [{rows:[null,...rows]}, {rows:[{key:"k0",label:"Duplicate"}]}];
    for (let mask=0; mask<8; mask++) {
      const hidden = new Set(rows.filter((_,i) => ((i+mask)%3!==0)||mask===7).map(x=>x.key));
      let queries = 0;
      const group = {style:{},querySelectorAll() {
        queries++;
        return rows.map(row=>({dataset:{key:row.key}}));
      }};
      const index = formIndex({fam:{form:{sections}}},Array(n).fill(group),hidden);
      for (const row of rows)
        assert.equal(index.get(row.key),sections.flatMap(s=>s.rows).find(r=>r&&r.key===row.key));
      assert.equal(queries,1);
      assert.equal(group.style.display,rows.some(x=>!hidden.has(x.key))?"":"none");
      scenarios++;
    }
  }
  console.log(scenarios+" training form indexing and group visibility cases passed.");
}

 // Compact disclosure renders the actual launch budget separately from
 // training estimates, including shortfalls and unknown telemetry.
 {
   const compact = vm.runInNewContext(extract("function compactLaunchDetails(", "function launchAdvancedDetails(")+"\ncompactLaunchDetails",
     {el,vramPlanLabel:()=> "Auto: INT8 · Block swap: Auto (26 blocks)"});
   const flatten=n=>[n.textContent,...n.children.flatMap(flatten)].join(" ");
   const plan={margin_gb:.3};
   const info={peak:9.85,free:10.8,budget:10.74,hostPeak:32.07,hostFree:49.04,
     rows:[],warnings:[{text:"Tight VRAM fit — usage may vary",tone:"caution"}]};
   let view=compact(plan,info);
   assert.match(flatten(view),/9\.85 GiB \/ 10\.80 GiB available/);
   assert.match(flatten(view),/Remaining launch headroom 0\.06 GiB/);
   assert.match(flatten(view),/32\.07 GiB \/ 49\.04 GiB available/);
   assert.match(flatten(view),/Tight VRAM fit/);
   view=compact(plan,{...info,budget:11.2});
   assert.match(flatten(view),/Launch budget shortfall 0\.40 GiB/);
   view=compact(plan,{...info,free:null,hostFree:null});
   assert.doesNotMatch(flatten(view),/Remaining launch headroom|NaN/);
   assert.ok(source.includes("detail.append(advanced);"));
   assert.ok(source.includes("advanced.append(residency);"));
   console.log("Compact launch summary and retained advanced diagnostics passed.");
 }

// During debounce, never present a previous configuration as a current fit.
{
  let renders=0, notes=0;
  const state={state:{kind:"standard",vram_plan:{fits:true,total_gb:8}}};
  const pending=vm.runInNewContext(
    extract("function markVramPending()","async function refreshState()")+"\nmarkVramPending",
    {S:state,$:()=>({}),showVramPlan:(_note,plan)=>{assert.equal(plan.pending,true);notes++;},
      renderOptimizerVram:(plan,kind)=>{assert.equal(plan.pending,true);assert.equal(kind,"standard");renders++;}});
  pending();
  assert.equal(state.state.vram_plan.pending,true);
  assert.equal(state.state.vram_plan.fits,undefined);
  pending();
  assert.equal(renders,1);assert.equal(notes,1);
  state.state.vram_plan={fits:false,total_gb:15};
  pending();
  assert.equal(renders,2);assert.equal(notes,2);
  console.log("Immediate VRAM estimate invalidation and repeated-edit coalescing passed.");
}

// Fine-tune and LoRA reuse the same graph without leaking ranks or unknown bars.
{
  panel=buildVramVisualizer();
  renderOptimizerVram({finetune:true,ft_window_count:3,ft_optimizer:"adamw",
    ft_window_weights_gib:4,ft_state_gib:8},"finetune");
  const view=panel.children[2]._view;
  assert.equal(panel.hidden,false);
  assert.equal(view.items.weights.name.textContent,"Active window weights");
  assert.equal(view.items.weights.value.textContent,"4.00 GiB");
  assert.equal(view.items.state.value.textContent,"8.00 GiB");
  assert.equal(view.items.gradients.line.hidden,true);
  assert.equal(view.items.workspace.line.hidden,true);
  renderOptimizerVram({finetune:true,ft_window_count:0,ft_optimizer:"adafactor",
    ft_window_weights_gib:1,ft_state_gib:null},"finetune");
  assert.equal(view.items.weights.name.textContent,"Minimum window reference");
  assert.equal(view.items.state.line.hidden,true);
  renderOptimizerVram({optimizer_components:components},"standard");
  assert.equal(view.items.weights.name.textContent,"LoRA weights");
  assert.equal(view.items.gradients.line.hidden,false);
  assert.equal(view.items.workspace.line.hidden,false);
  assert.equal(view.items.state.line.hidden,false);
  console.log("Fine-tune window graph and LoRA transition passed.");
}


{
  const capacity = vm.runInNewContext(extract("// VRAM_CAPACITY_MATH_BEGIN","// VRAM_CAPACITY_MATH_END")+"\nvramCapacityBreakdown");
  const status = vm.runInNewContext(extract("// VRAM_LABEL_MATH_BEGIN","// VRAM_LABEL_MATH_END")+"\nvramSpillStatus");
  for(const free of [10.8,10.3,10.1]){
    const plan={launch_budget_display:true,card_gb:11.99,free_gb:free,peak_gb:10.26,total_gb:10.56,margin_gb:.3,
      breakdown:[["Provisional estimated peak (including runtime allowances)",10.26],["Safety margin",.3]],
      display_peak_gb:9.5,display_breakdown:[["Training reference",9.5]],fits:free>=10.56,auto_no_fit:free<10.56};
    const c=capacity(plan);
    assert.ok(Math.abs(c.total-plan.total_gb)<1e-8);
    assert.ok(Math.abs(c.combined-(11.99-free+10.56))<1e-8);
    assert.ok(Math.abs(c.rows.reduce((n,r)=>n+(r.color==="headroom"?0:r.value),0)-c.combined)<1e-8);
    assert.equal(c.launchOver>0,c.over>0);
    assert.equal(status(plan,c).tone==="good"||status(plan,c).text.startsWith("Tight VRAM fit"),plan.fits);
  }
  console.log("Krea 2 shared launch graph, configured margin and admission parity passed.");
}
