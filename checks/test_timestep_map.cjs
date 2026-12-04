// Read the actual browser math; no external dependencies, no training or GPU.
const assert = require("node:assert/strict");
const fs = require("node:fs"), vm = require("node:vm"), path = require("node:path");
const source = fs.readFileSync(path.join(__dirname, "../src/fizgig/web/static/app.js"), "utf8");
const math = source.split("// TIMESTEP_MAP_MATH_BEGIN")[1].split("// TIMESTEP_MAP_MATH_END")[0];
const draw = vm.runInNewContext(math + "\ntimestepMapDistribution");
const base = {kind:"flow", window:true, native_shift:1, bucket_step:16,
  shift:{default:1, detail:.4, balanced:1, composition:2.5}, width:{default:1, detail:1, balanced:1.6, composition:1}};
const check = r => {
  assert.equal(r.error, undefined);
  for (const a of [r.selected,r.baseline,r.shares]) {
    assert.ok(a.every(x=>Number.isFinite(x)&&x>=0));
    assert.ok(Math.abs(a.reduce((x,y)=>x+y,0)-1)<1e-10);
  }
};
const mean = a=>a.reduce((s,v,i)=>s+v*(i+.5)/20,0);
const run=(spec,focus,v={})=>draw(spec,{TIMESTEP_SPREAD:focus,...v});
for (const spec of [base,{...base,native_shift:6.93},{...base,kind:"ddpm"},
  {...base,dynamic:{base_tokens:256,base_mu:.5,max_tokens:6400,max_mu:1.15,pixels_per_token_side:16}}]) {
  const d=run(spec,"Model default"), l=run(spec,"Detail (clean end)"), r=run(spec,"Composition (noisy end)");
  [d,l,r].forEach(check);
  assert.ok(mean(l.selected)<mean(d.selected)&&mean(d.selected)<mean(r.selected));
  assert.deepEqual(d.selected,d.baseline);
  const narrow=run(spec,"Detail",{MIN_TIMESTEP:200,MAX_TIMESTEP:600}); check(narrow);
  assert.ok(narrow.selected.slice(0,4).every(v=>v===0));
  assert.ok(narrow.selected.slice(12).every(v=>v===0));
}
const uniform=run({...base,kind:"ddpm"},"default"); check(uniform);
assert.ok(uniform.selected.every(v=>Math.abs(v-.05)<1e-10));
const b=run(base,"balanced"), d=run(base,"default");
assert.ok(b.selected[0]>d.selected[0]&&b.selected[19]>d.selected[19]);
assert.ok(run(base,"detail",{MIN_TIMESTEP:900,MAX_TIMESTEP:100}).error);
assert.ok(run(base,"detail",{MIN_TIMESTEP:"x"}).error);
const ft=run({...base,finetune_label:"Fine-tune"},"default",{FAMILY_KIND:"Fine-tune",MIN_TIMESTEP:900});
assert.equal(ft.lo,0);
const dyn={...base,dynamic:{base_tokens:256,base_mu:.5,max_tokens:6400,max_mu:1.15,pixels_per_token_side:16}};
assert.ok(mean(run(dyn,"default",{DATASET_MEGAPIXELS:1}).selected)>mean(run(dyn,"default",{DATASET_MEGAPIXELS:.25}).selected));
assert.ok(source.includes('buildTimestepMap(r.timestep_map)'));
assert.ok(source.includes('timestepMapKeys.includes(r.key)'));
assert.ok(source.includes('keys.some(k => timestepMapKeys.includes(k))'));
console.log("Timestep map: sampling distributions, windows, resolution, invalid inputs and UI wiring passed.");

// Total VRAM uses physical capacity, not the launch budget.
const capacityMath = source.split("// VRAM_CAPACITY_MATH_BEGIN")[1].split("// VRAM_CAPACITY_MATH_END")[0];
const capacity = vm.runInNewContext(capacityMath + "\nvramCapacityBreakdown");
const memory = {total_gb:10,free_gb:11,card_gb:12,exact_targets:true,
  breakdown:[["Measured family baseline (includes reference LoRA)",9],["Optimizer workspace adjustment",-1],["EMA",1],["Safety margin",1]]};
let budget = capacity(memory);
assert.equal(budget.total,9);
assert.equal(budget.rows.find(r=>r.color==="base").value,8);
assert.equal(budget.reductions.length,1);
assert.ok(!budget.rows.some(r=>r.color==="margin"));
assert.equal(budget.rows.find(r=>r.color==="existing").value,1);
assert.equal(budget.rows.find(r=>r.color==="headroom").value,2);
assert.equal(budget.rows.reduce((s,r)=>s+r.value,0),budget.scale);
budget = capacity({...memory,free_gb:8});
assert.equal(budget.over,1);
assert.equal(budget.launchOver,2);
assert.equal(budget.scale,13);
assert.equal(budget.combined,13);
assert.equal(budget.rows.find(r=>r.color==="existing").value,4);
assert.ok(!budget.rows.some(r=>r.color==="headroom"));
assert.equal(capacity({optimizer_only:true,total_gb:2}),null);
assert.equal(capacity({pending:true}),null);
assert.equal(capacity({total_gb:null}),null);
budget = capacity({total_gb:4,free_gb:null,breakdown:[["baseline",1],["negative",-2],["extra",5]]});
assert.equal(budget.aggregate,true);
assert.equal(budget.scale,4);
assert.equal(budget.over,null);
assert.equal(capacity({...memory,card_gb:8}).over,1);
assert.equal(capacity({...memory,card_gb:8}).scale,9);
assert.equal(capacity({...memory,card_gb:12,free_gb:null}).card,12);
budget = capacity({total_gb:5,free_gb:8,card_gb:12,provisional:true,breakdown:[["Provisional estimated peak (including runtime allowances)",4],["Safety margin",1]]});
assert.equal(budget.rows.find(r=>r.color==="base").value,4);
assert.ok(!budget.rows.some(r=>r.color==="margin"));
const modeled = capacity({total_gb:14,free_gb:11,card_gb:12,margin_gb:1,provisional:true,
  display_peak_gb:11.5,display_breakdown:[["Provisional reference training peak",13],["LoRA, gradients and optimizer state adjustment",-1],["Optimizer workspace adjustment",-.5]]});
assert.equal(modeled.total,11.5);
assert.equal(modeled.launchOver,3);
assert.equal(modeled.over,.5);
assert.equal(modeled.reductions.length,2);
assert.equal(modeled.rows.find(r=>r.color==="base").value,11.5);
assert.ok(source.includes("Refined INT4 optimizer has no supported LoRA memory model"));
const packed = capacity({total_gb:12.45,free_gb:10.8,card_gb:11.99,margin_gb:.75,provisional:true,
  breakdown:[["Provisional estimated peak",11.7],["Safety margin",.75]],
  display_storage_components:{main_weights_gib:6.02,gpu_main_weights_gib:1.29}});
assert.ok(packed.splitWeights);
assert.equal(packed.rows.find(r=>r.color==="model").value,1.29);
assert.ok(Math.abs(packed.rows.find(r=>r.color==="runtime").value-10.41)<1e-9);
assert.ok(Math.abs(packed.rows.filter(r=>!["headroom","existing"].includes(r.color)).reduce((s,r)=>s+r.value,0)-11.7)<1e-9);
const native = capacity({total_gb:12.57,free_gb:10.8,card_gb:11.99,margin_gb:.75,
  breakdown:[["Measured family baseline",9.8],["LoRA, gradients and optimizer state adjustment",.7],["Optimizer workspace adjustment",.12],["EMA",.4],["12 GB card reserve",.8],["Safety margin",.75]],
  display_storage_components:{main_weights_gib:11.32,gpu_main_weights_gib:2.43}});
assert.equal(native.rows.find(r=>r.color==="model").value,2.43);
assert.ok(Math.abs(native.total-11.02)<1e-9);
assert.ok(!capacity({total_gb:2,margin_gb:0,storage_components:{gpu_main_weights_gib:3}}).splitWeights);
const example={total_gb:10.99,free_gb:10.8,card_gb:11.99,margin_gb:.75,
  breakdown:[["Measured family baseline",8.12],["LoRA, gradients and optimizer state adjustment",.76],["Optimizer workspace adjustment",.12],["EMA",.44],["12 GB card reserve",.8],["Safety margin",.75]]};
const shown=capacity(example);
assert.ok(Math.abs(shown.total-9.44)<1e-9);
assert.ok(Math.abs(shown.rows.find(r=>r.color==="headroom").value-1.36)<1e-9);
assert.ok(Math.abs(shown.launchOver-.19)<1e-9);
assert.equal(shown.over,0);
assert.ok(!shown.rows.some(r=>/card reserve|Safety margin|Already occupied/i.test(r.label)));
assert.ok(source.includes('renderTotalVram(views.total, plan)'));
const spillFixture = capacity({total_gb:11.59,free_gb:10.8,card_gb:11.99,
  display_peak_gb:9.64,display_breakdown:[["Provisional reference",9.64]],
  display_storage_components:{main_weights_gib:6.01,gpu_main_weights_gib:.43},
  optimizer_components:{exact_targets:true,weights_gib:.1,gradients_gib:.1,state_gib:.1,workspace_gib:.125},
  ema_storage_gib:.1,runtime_allowance_gib:2});
assert.ok(spillFixture.partitioned);
assert.ok(Math.abs(spillFixture.freeHeadroom-1.16)<1e-9);
assert.ok(Math.abs(spillFixture.launchOver-.79)<1e-9);
assert.equal(spillFixture.spillEstimate,0);
assert.equal(spillFixture.rows.find(r=>r.color==="weights").value,.1);
assert.equal(spillFixture.rows.find(r=>r.color==="state").value,.1);
assert.equal(spillFixture.rows.find(r=>r.color==="reserve").value,2);
assert.ok(Math.abs(spillFixture.rows.reduce((s,r)=>s+r.value,0)-11.99)<1e-9);
assert.ok(!spillFixture.rows.some(r=>r.color==="workspace"));
assert.equal(spillFixture.rows.filter(r=>r.value>0).map(r=>r.color).join(),
  "runtime,reserve,existing,model,weights,gradients,state,ema,headroom");
assert.ok(Math.abs(spillFixture.occupied-1.19)<1e-9);
assert.ok(Math.abs(spillFixture.combined-10.83)<1e-9);
assert.ok(Math.abs(spillFixture.rows.find(r=>r.color==="headroom").value-1.16)<1e-9);
const occupiedOverflow=capacity({total_gb:13.74,free_gb:10.8,card_gb:11.99,
  display_peak_gb:11.78,display_breakdown:[["Training",11.78]]});
assert.ok(Math.abs(occupiedOverflow.combined-12.97)<1e-9);
assert.ok(Math.abs(occupiedOverflow.over-.98)<1e-9);
assert.ok(Math.abs(occupiedOverflow.scale-12.97)<1e-9);
assert.ok(!occupiedOverflow.rows.some(r=>r.color==="headroom"));
assert.ok(Math.abs(occupiedOverflow.rows.reduce((s,r)=>s+r.value,0)-occupiedOverflow.scale)<1e-9);
const unknownOccupied=capacity({...memory,free_gb:null});
assert.equal(unknownOccupied.occupied,null);
assert.ok(!unknownOccupied.rows.some(r=>r.color==="existing"));
assert.match(unknownOccupied.rows.find(r=>r.color==="headroom").label,/unknown/);
const used = spillFixture.rows.filter(r=>r.color!=="headroom");
assert.ok(used.every((r,i)=>i===0||r.value<=used[i-1].value));
console.log("Total VRAM: physical capacity, signed adjustments, absolute tensor partition and separate launch budget passed.");

const actionMath=source.split("// VRAM_RECOMMENDATIONS_BEGIN")[1].split("// VRAM_RECOMMENDATIONS_END")[0];
const recommend=vm.runInNewContext(actionMath+"\nvramReductionActions");
const keys=["NETWORK_DIM","NETWORK_ALPHA","BATCH_SIZE","KREA2_TRAINING_METHOD"];
const values={NETWORK_DIM:"32",NETWORK_ALPHA:"16",KREA2_TRAINING_METHOD:"Standard",NETWORK_TYPE:"LoRA (standard)"};
const labels=(plan,c,v=values,k=keys)=>recommend(plan,c,v,k).map(a=>a.label).join("|");
assert.equal(labels({pictures:1},shown),"Use Global replay|Lower rank to 16");
assert.equal(recommend({pictures:1},shown,values,keys)[1].values.NETWORK_ALPHA,"8");
assert.equal(labels({pictures:4},shown),"Lower rank to 16|Lower batch to 1");
assert.equal(labels({pictures:1},shown,{...values,KREA2_TRAINING_METHOD:"Global replay"}),"Lower rank to 16");
assert.equal(labels({pictures:1},shown,{...values,RESUME_TRAINING:"checkpoint"}),"");
assert.equal(labels({pictures:1},shown,values,["NETWORK_DIM"]),"Lower rank to 16");
assert.equal(labels({pictures:1},{over:0,launchOver:0}),"");
assert.equal(labels({pictures:1},shown,{...values,NETWORK_DIM:"4"}),"Use Global replay");
assert.equal(labels({pictures:1,batch_auto:true},shown),"Lower rank to 16");
const swapKeys=[...keys,"BLOCKS_SWAP"];
const fixedSwap={precision_auto:true,swap_auto:false,swap:22,pictures:1,auto_no_fit:true};
const fixedValues={...values,BLOCKS_SWAP:"22",KREA2_TRAINING_METHOD:"Global replay"};
assert.equal(recommend(fixedSwap,shown,fixedValues,swapKeys)[0].label,"Use Auto block swap");
assert.equal(recommend(fixedSwap,shown,fixedValues,swapKeys)[0].values.BLOCKS_SWAP,"Auto (detect from GPU)");
assert.ok(!recommend({...fixedSwap,swap:26},shown,fixedValues,swapKeys).some(a=>a.label==="Use Auto block swap"));
assert.ok(!recommend({...fixedSwap,swap_auto:true},shown,fixedValues,swapKeys).some(a=>a.label==="Use Auto block swap"));
assert.ok(!recommend({...fixedSwap,host_fit:false},shown,fixedValues,swapKeys).some(a=>a.label==="Use Auto block swap"));
const warningMath=source.split("// VRAM_LABEL_MATH_BEGIN")[1].split("// VRAM_LABEL_MATH_END")[0];
const launchWarning=vm.runInNewContext(warningMath+"\nvramLaunchWarning");
const spillStatus=vm.runInNewContext(warningMath+"\nvramSpillStatus");
assert.equal(spillStatus({auto_no_fit:true},spillFixture).tone,"caution");
assert.match(spillStatus({auto_no_fit:true},spillFixture).text,/Estimated to fit/);
assert.equal(spillStatus({}, {...spillFixture,freeHeadroom:-.25,spillEstimate:.25}).tone,"danger");
assert.equal(spillStatus({}, {...spillFixture,freeHeadroom:null}).tone,"muted");
assert.equal(spillStatus({}, {...spillFixture,launchOver:0}).tone,"good");
const screenshotBudget=capacity({total_gb:12.57,free_gb:10.80,card_gb:11.99,margin_gb:.75,
  breakdown:[["Measured family baseline",9.8],["LoRA, gradients and optimizer state adjustment",.7],["Optimizer workspace adjustment",.12],["EMA",.4],["12 GB card reserve",.8],["Safety margin",.75]]});
assert.ok(Math.abs(screenshotBudget.total-11.02)<1e-9);
assert.ok(Math.abs(screenshotBudget.launchOver-1.77)<1e-9);
assert.equal(launchWarning(fixedSwap,screenshotBudget),"Auto precision: no fit at 22 fixed swap blocks. 1.77 GiB launch-budget shortfall.");
assert.equal(screenshotBudget.launchRequired,12.57);
assert.equal(screenshotBudget.launchFree,10.8);
console.log("VRAM suggestions: eligible replay, rank/alpha, fixed batch, resume and fit gates passed.");

const slideMath = source.split("// VRAM_SLIDE_MATH_BEGIN")[1].split("// VRAM_SLIDE_MATH_END")[0];
const slide = vm.runInNewContext(slideMath + "\nvramSlideSegments");
const first = slide([{color:"base",value:8},{color:"headroom",value:4}],12);
const second = slide([{color:"base",value:6},{color:"adapter",value:1},{color:"headroom",value:5}],12);
assert.equal(first.map(x=>x.color).join(),second.map(x=>x.color).join());
assert.equal(first.find(x=>x.color==="adapter").width,0);
assert.ok(second.find(x=>x.color==="adapter").width>0);
assert.ok(second.find(x=>x.color==="headroom").left<first.find(x=>x.color==="headroom").left);
assert.ok(Math.abs(second.reduce((s,x)=>s+x.width,0)-100)<1e-9);
const ranked = slide(spillFixture.rows,spillFixture.scale).filter(s=>s.width>0).sort((a,b)=>a.left-b.left);
assert.equal(ranked.map(s=>s.color).join(),spillFixture.rows.filter(r=>r.value>0).map(r=>r.color).join());
const changed = slide([{color:"model",value:6},{color:"runtime",value:2},{color:"headroom",value:4}],12);
assert.equal(changed.find(s=>s.color==="model").left,0);
assert.ok(changed.find(s=>s.color==="runtime").left>0);
assert.ok(changed.find(s=>s.color==="headroom").left>changed.find(s=>s.color==="runtime").left);
const grouped=slide([{color:"other",value:1},{color:"other",value:2}],4);
assert.equal(grouped.find(x=>x.color==="other").width,75);
// Execute the actual retained-node updater with minimal DOM stand-ins.
const mockEl=(tag,attrs)=>({tag,attrs,style:{},children:[],append(x){this.children.push(x)},setAttribute(k,v){this.attrs[k]=v}});
const updateSource=source.slice(source.indexOf("function updateVramStack("),source.indexOf("function renderTotalVram("));
const update=vm.runInNewContext(slideMath+"\n"+updateSource+"\nupdateVramStack",{el:mockEl});
const bar=mockEl("div",{});
update(bar,[{color:"base",label:"base",value:8}],12,12,0);
const retained=bar._segments.base;
update(bar,[{color:"base",label:"base",value:6},{color:"adapter",label:"adapter",value:1}],12,12,0);
assert.equal(bar._segments.base,retained);
assert.equal(retained.style.width,"50%");
assert.equal(bar.children.length,3);
assert.equal(bar._track.children.length,16);
assert.equal(bar._overflow.style.width,"0%");
assert.equal(bar._limit.hidden,true);
update(bar,[{color:"base",label:"Training",value:12},{color:"existing",label:"Existing",value:1}],13,12,1);
assert.equal(bar._overflow.style.left,"100%");
assert.ok(Math.abs(parseFloat(bar._overflow.style.width)-100/12)<1e-9);
assert.equal(bar._limit.hidden,false);
assert.match(bar._overflow.title,/1.00 GiB/);
update(bar,[{color:"base",label:"Training",value:10},{color:"headroom",label:"Unused",value:2}],12,12,0);
assert.equal(bar._overflow.style.width,"0%");
assert.equal(bar._limit.hidden,true);
assert.equal(bar._segments.base,retained);
assert.ok(source.includes("body.append(buildVramVisualizer())"));
assert.ok(source.includes("if (!host._view)"));
console.log("VRAM views: stable segment ordering, retained DOM and slide geometry passed.");

const swapMath=source.split("// VRAM_SWAP_MATH_BEGIN")[1].split("// VRAM_SWAP_MATH_END")[0];
const residency=vm.runInNewContext(swapMath+"\nvramWeightResidency");
const noSwap={total_gb:16,swap:0,storage_components:{main_weights_gib:12,gpu_main_weights_gib:12,host_masters_gib:0}};
const swapped={total_gb:7,swap:21,storage_components:{main_weights_gib:12,gpu_main_weights_gib:3,host_masters_gib:10}};
assert.equal(residency(noSwap).offloaded,0);
assert.equal(residency(swapped).offloaded,9);
assert.equal(residency(swapped).gpu+residency(swapped).offloaded,12);
assert.equal(residency(swapped).hostMasters,10);
assert.equal(capacity(swapped).total,7); // no double subtraction
assert.equal(residency({storage_components:{main_weights_gib:2,gpu_main_weights_gib:3}}),null);
assert.equal(residency({}),null);
assert.ok(source.includes("updateVramResidency(residency,plan)"));
console.log("VRAM block swap: separate storage view and unchanged planner total passed.");

const labelMath=source.split("// VRAM_LABEL_MATH_BEGIN")[1].split("// VRAM_LABEL_MATH_END")[0];
const planLabel=vm.runInNewContext(labelMath+"\nvramPlanLabel");
assert.equal(planLabel({precision:"refined_int4",swap:22,swap_auto:true,precision_auto:true}),"Auto: Refined INT4 · Block swap: Auto (22 blocks)");
assert.equal(planLabel({precision:"int8",swap:0,swap_auto:true}),"INT8 · Block swap: Auto (0 blocks)");
assert.equal(planLabel({precision:"int8",swap:26,swap_auto:false}),"INT8 · Block swap: 26 blocks");
assert.equal(planLabel({precision:"int8",swap:-1,swap_auto:true}),"INT8 · Block swap: Auto (unresolved)");
console.log("VRAM labels: resolved Auto and manual swap counts passed.");

const batchPlan = {total_gb:9,free_gb:12,card_gb:12,pictures:4,
  breakdown:[["Measured family baseline",6],["Additional batch memory",2],["Safety margin",1]]};
const batchBudget = capacity(batchPlan);
assert.equal(batchBudget.rows.find(r=>r.color==="batch").value,2);
assert.ok(Math.abs(slide(batchBudget.rows,batchBudget.scale).find(r=>r.color==="batch").width-100/6)<1e-10);
assert.equal(batchBudget.rows.reduce((s,r)=>s+r.value,0),12);
console.log("VRAM batch memory: separate animated segment conserves total budget.");

assert.equal(planLabel({precision:"int8",swap:26,swap_auto:true,auto_no_fit:true}),"INT8 · Block swap: Auto (no fit; 26-block candidate)");

const setupStart=source.indexOf("function refinedInt4NeedsSetup(");
const setupEnd=source.indexOf('// "Download models for me"',setupStart);
const needsSetup=vm.runInNewContext(source.slice(setupStart,setupEnd)+"\nrefinedInt4NeedsSetup");
assert.equal(needsSetup("krea2",{FAMILY_PRECISION:"Refined INT4"},{},null),true);
assert.equal(needsSetup("krea2",{FAMILY_PRECISION:"Refined INT4"},{krea2_refined_int4:"local"},null),false);
assert.equal(needsSetup("krea2",{FAMILY_PRECISION:"Refined INT4"},{krea2_refined_int4:"local"},{archive_download_required:true}),true);
assert.equal(needsSetup("krea2",{FAMILY_PRECISION:"Auto"},{},null),false);
assert.equal(needsSetup("klein",{FAMILY_PRECISION:"Refined INT4"},{},null),false);
assert.ok(source.includes('api("/api/fetch",{family:f.key,refined:true})'));
assert.ok(!source.includes('accepted:accepted.checked'));
const refinedStart=source.indexOf("function refinedInt4DownloadButton(");
const refinedEnd=source.indexOf("function refinedInt4NeedsSetup(",refinedStart);
const refinedSnippet=source.slice(refinedStart,refinedEnd);
assert.ok(refinedSnippet.includes('class:"btn",text:"Download"'));
assert.ok(!refinedSnippet.includes("licence") && !refinedSnippet.includes("License"));
assert.ok(!refinedSnippet.includes("btn-accent") && !refinedSnippet.includes("type:\"password\""));
assert.ok(source.includes('row.append(refinedInt4DownloadButton(f))'));
const statusKey=vm.runInNewContext(refinedSnippet+"\nfetchStatusKey");
assert.equal(statusKey({family:"krea2",refined:true}),"krea2_refined_int4");
assert.equal(statusKey({family:"krea2",refined:false}),"krea2");
assert.ok(source.includes('m.repo && m.path && m.bulk_fetch !== false'));
console.log("Refined INT4 first-use prompt and separate download wiring passed.");
