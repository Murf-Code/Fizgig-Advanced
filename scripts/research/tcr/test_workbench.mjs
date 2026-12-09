import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";
import {planTCR} from "./planner.mjs";
import {unifiedSchedule} from "./unified.mjs";
const root="src/fizgig/web/static/";
const source=fs.readFileSync(root+"caption_balance.js","utf8"),storage=new Map(),context={localStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v)}};
vm.runInNewContext(source+"\nthis.balance=CaptionBalance",context);
const b=context.balance;
b.set("a","Red_fur","boost");b.set("a","anthro","suppress");
assert.equal(b.state("a").marks.get("red fur"),"boost");
const reload={localStorage:context.localStorage};
vm.runInNewContext(source+"\nthis.balance=CaptionBalance",reload);
assert.equal(reload.balance.state("a").marks.get("red fur"),"boost");
assert.equal(reload.balance.state("a").marks.get("anthro"),"suppress");
assert.match(source,/btn\("Apply"/);
assert.doesNotMatch(source,/Export recipe|Download review template|type:"file"/);
assert.equal(b.state("b").marks.size,0);
const settings=b.state("b");
assert.equal(b.options(settings).mode,"control");
settings.crop=true;settings.rotation=true;settings.flip=true;
assert.equal(b.options(settings).mode,"combined");
assert.equal(JSON.stringify(b.options(settings).geometry),JSON.stringify({crop:true,rotation:true,jitter:false}));
assert.equal(b.options(settings).flip,true);
settings.crop=false;settings.rotation=false;settings.flip=false;
settings.exposure=true;
assert.equal(b.options(settings).mode,"photometric");
assert.equal(JSON.stringify(b.options(settings).photometric),JSON.stringify({exposure:true,contrast:false}));
settings.exposure=false;settings.contrast=true;
assert.equal(JSON.stringify(b.options(settings).photometric),JSON.stringify({exposure:false,contrast:true}));
settings.exposure=true;
assert.equal(JSON.stringify(b.options(settings).photometric),JSON.stringify({exposure:true,contrast:true}));
b.set("a","red fur","suppress");assert.equal(b.state("a").marks.get("red fur"),"suppress");
b.set("a","red fur","reset");assert.equal(b.state("a").marks.has("red fur"),false);
const items=[{name:"a.png",path:"C:/test/a.png",caption:"trigger, anthro"}],manifest={images:[{id:"a.png",group:"a",tags:["trigger","anthro"],optionalTags:["anthro"],eligible:true}]};
assert.equal(b.reviewedInput(manifest,items,"C:/test",".txt",false).images[0].eligible,true);
assert.equal(b.reviewedInput(manifest,items,"C:/test",".txt",true).images[0].eligible,false);
assert.throws(()=>b.reviewedInput(manifest,[{...items[0],caption:"changed"}],"C:/test",".txt",false),/matches/);
assert.throws(()=>b.reviewedInput({...manifest,images:[{...manifest.images[0],group:""}]},items,"C:/test",".txt",false),/group/);
const review=b.draftReview(items,new Map([["anthro","suppress"],["trigger","suppress"]]),true);
assert.equal(review.images[0].optionalTags.join(","),"anthro");
assert.equal(review.images[0].photometricApproved,true);
assert.equal(review.images[0].group,"a.png");
const messy=[{...items[0],caption:"trigger,trigger,  anthro,\n anthro, " }]; 
const cleaned=b.draftReview(messy,new Map(),false);
assert.equal(cleaned.images[0].tags.join(", "),"trigger, anthro");
assert.equal(cleaned.images[0].normalized,true);
assert.equal(b.reviewedInput(cleaned,messy,"C:/test",".txt",false).images[0].eligible,true);
assert.throws(()=>b.reviewedInput(cleaned,[{...messy[0],caption:"trigger, anthro"}],"C:/test",".txt",false),/matches/);
const blanks=b.draftReview([{...items[0],caption:" , "},{...items[0],name:"b.png",caption:""}],new Map(),false);
assert.equal(blanks.images.filter(r=>r.issue).length,2);
assert.equal(blanks.images[0].split,"train");
const data={images:Array.from({length:300},(_,i)=>{const tags=["trigger",i%5===0?"fox":"wolf",i<30?"feral":"anthro",i%7===0?"blue eyes":"brown eyes",i%11===0?"red fur":"gray fur",i%17===0?"snow":"forest"];return {id:"img"+i,tags,optionalTags:tags.slice(1),eligible:true}})};
assert.equal(planTCR(data,{strength:100,targetTags:[]}).allocated,0);
const manual={images:Array.from({length:240},(_,i)=>({id:"m"+i,tags:i<200?["anthro",...(i<5?["fox"]:[])]:["feral"],optionalTags:[],eligible:true}))};
for(const strength of [0,25,60,100]){
  const plan=planTCR(manual,{budgetMode:"max-tag",strength,targetTags:["fox"]});
  assert.equal(plan.maximumBudget,200);assert.equal(plan.requested,2*strength);assert.equal(plan.allocated,2*strength);
  assert.ok(plan.additions.every(a=>a.tags.includes("fox")&&a.tags.includes("anthro")));
  const counts=plan.sourceCounts.map(x=>x[1]);if(counts.length)assert.ok(Math.max(...counts)-Math.min(...counts)<=1);
  unifiedSchedule(manual,plan,{strength:0,epochs:2});
}
assert.equal(planTCR(manual,{budgetMode:"max-tag",strength:100,targetTags:[]}).allocated,0);
assert.equal(planTCR(manual,{budgetMode:"max-tag",strength:60,targetTags:["fox","feral"]}).allocated,120);
const full=planTCR(manual,{budgetMode:"max-tag",strength:100,targetTags:["fox"]});
const axis=full.tags.reduce((m,t)=>Math.max(m,t.baseline+t.visualProxyAdded),1);
for(const strength of [25,90]){
  const plan=planTCR(manual,{budgetMode:"max-tag",strength,targetTags:["fox"]});
  const schedule=unifiedSchedule(manual,plan,{strength:0,epochs:2});
  const view=b.exposureView(plan,schedule,{plan:{targetTags:["fox"]},suppression:{tags:[]}},1,axis);
  assert.equal(view.max,axis);assert.equal(view.rows[0].tag,"anthro");
  assert.equal(view.rows.find(r=>r.tag==="fox").added,2*strength);
}
// Prefer clean boost sources without silently changing the requested repeat budget.
const conflictData={images:[
  {id:"a",tags:["context","rare"],optionalTags:[],eligible:true},
  {id:"b",tags:["trigger","rare","context"],optionalTags:["context"],eligible:true},
  {id:"c",tags:["trigger","rare"],optionalTags:[],eligible:true},
  {id:"d",tags:["context","other"],optionalTags:[],eligible:true}
]};
for(const strength of [0,50,100]){
  const opts={budgetMode:"max-tag",strength,targetTags:["rare"],suppressionTags:["context"]};
  const preferred=planTCR(conflictData,opts);
  assert.equal(preferred.allocated,Math.floor(3*strength/100));
  assert.ok(preferred.additions.every(a=>a.source!=="a"&&!a.tags.includes("context")));
  const scheduled=unifiedSchedule(conflictData,preferred,{tags:["context"],scope:"prepared-all",strength:100,epochs:3});
  for(const ep of scheduled.snapshots){
    const r=b.exposureView(preferred,scheduled,{plan:opts,suppression:{tags:["context"]}},ep.epoch).rows.find(r=>r.tag==="context");
    assert.equal(r.added,0);assert.equal(r.retained,2);
    assert.equal(r.retained+r.added+r.omitted+r.repeatOmitted,r.visual);
  }
}
const both=planTCR(conflictData,{budgetMode:"max-tag",strength:100,targetTags:["rare","other"],suppressionTags:["context"]});
assert.ok(both.additions.some(a=>a.target==="other"));assert.equal(both.allocated,3);
const unavoidable=planTCR({images:[conflictData.images[0]]},{budgetMode:"max-tag",strength:100,targetTags:["rare"],suppressionTags:["context"]});
assert.equal(unavoidable.allocated,1);assert.ok(unavoidable.additions[0].tags.includes("context"));
const off=planTCR(conflictData,{budgetMode:"max-tag",strength:100,targetTags:["rare"],suppressionTags:[]});
assert.ok(off.additions.some(a=>a.source==="a"));
// Equalizer overrides are absolute, survive reload, and share the repeat ceiling.
b.setTarget("equalizer","rare",5,3);b.setTarget("equalizer","context",1,3);
const eq=b.state("equalizer");eq.rep=0;
const eqOptions=b.options(eq);
assert.equal(JSON.stringify(eqOptions.plan.boostTargets),JSON.stringify([["rare",5]]));
assert.equal(JSON.stringify(eqOptions.suppression.exposureTargets),JSON.stringify([["context",1]]));
const equalized=planTCR(conflictData,eqOptions.plan);
assert.equal(equalized.allocated,2);assert.ok(equalized.allocated<=equalized.maximumBudget);
const eqlSchedule=unifiedSchedule(conflictData,equalized,{...eqOptions.suppression,epochs:3});
for(const ep of eqlSchedule.snapshots){
  const view=b.exposureView(equalized,eqlSchedule,eqOptions,ep.epoch);
  const rare=view.rows.find(r=>r.tag==="rare"),ctx=view.rows.find(r=>r.tag==="context");
  assert.equal(rare.target,5);assert.equal(rare.retained+rare.added,5);
  assert.equal(ctx.target,1);assert.ok(ctx.retained+ctx.added>=1);
}
const reloadEqualizer={localStorage:context.localStorage};vm.runInNewContext(source+"\nthis.balance=CaptionBalance",reloadEqualizer);
assert.equal(reloadEqualizer.balance.state("equalizer").overrides.get("context"),1);
b.clearTarget("equalizer","context");assert.equal(eq.overrides.has("context"),false);
// Meeting one manual request must not accidentally overshoot a satisfied
// co-target when a cleaner source for the remaining request is available.
const overlap={images:[
  {id:"a",tags:["trigger","alpha","beta"],eligible:true},
  {id:"b",tags:["trigger","alpha"],eligible:true},
  {id:"c",tags:["trigger","beta"],eligible:true},
  {id:"d",tags:["trigger"],eligible:true}
]};
const exact=planTCR(overlap,{budgetMode:"max-tag",strength:0,targetTags:["alpha","beta"],boostTargets:[["alpha",3],["beta",5]]});
assert.equal(exact.allocated,3);
assert.equal(exact.tags.find(t=>t.tag==="alpha").captionAdded,1);
assert.equal(exact.tags.find(t=>t.tag==="beta").captionAdded,3);
const p=planTCR(data,{strength:100,targetTags:["feral"]});assert(p.targets.every(t=>t==="feral")&&p.additions.every(a=>a.target==="feral"));
const opts={plan:{targetTags:["feral"]},suppression:{tags:["anthro"]}};
const schedule=unifiedSchedule(data,p,{tags:["anthro"],scope:"prepared-all",strength:30,epochs:3});
for(const ep of schedule.snapshots){
  const view=b.exposureView(p,schedule,opts,ep.epoch);
  assert.equal(view.total,p.baseline+p.allocated);
  for(const r of view.rows){
    const count=kind=>schedule.entries.filter((e,i)=>e.kind===kind&&e.variants[ep.assignment[i]].tags.includes(r.tag)).length;
    assert.equal(r.retained,count("original"));assert.equal(r.added,count("derived"));
    assert.equal(r.omitted,r.original-r.retained);
  }
  for(const g of view.examples)for(const r of g.repeats)assert.equal(r.variant,r.entry.variants[ep.assignment[schedule.entries.indexOf(r.entry)]]);
}
assert.match(source,/Traditional repetition/);assert.match(source,/Resulting additional caption exposures/);
const app=fs.readFileSync(root+"app.js","utf8"),css=fs.readFileSync(root+"caption_balance.css","utf8");
for(const action of ["Reset Balance","Boost Tag","Suppress Tag"])assert.equal(app.split('"'+action+'",()=>balanceAction').length-1,2);
assert.match(source,/d\.body\.append\(dialog\)/);assert.match(source,/dialog\.showModal\(\)/);
assert.match(css,/\.dataset-balance-popup\{position:fixed/);
// Exercise the actual draft activation code against active and paused runs,
// including a values object shared with the live run before the draft diverges.
const draftCode=app.split("// DATASET_BALANCE_DRAFT_BEGIN")[1].split("// DATASET_BALANCE_DRAFT_END")[0];
const getDraftOps=new Function("S","$","ctxKind","ctxSetupIsRun","Event","renderAll","refreshStateSoon","saveStateSoon","showTab","jobPillShow",draftCode+"\nreturn {balanceDraftAdmission,activateBalancedDraft,balanceResumeUsesForm,balancePreparedCopy,returnToBalanceSource};");
for(const state of ["running","paused","finished"]){
  const shared={LORA_NAME:"test",MAX_TRAIN_EPOCHS:"99",DATASET_MEGAPIXELS:"1"};
  const live={state,running:state==="running",family:"krea2",image_folder:"/original",lora:"test",values:shared};
  const S={run:live,ctx:{kind:"draft",ended:true},family:"krea2",imageFolder:"/original",values:shared,cap:{}};
  const before=JSON.stringify(live),events=[];
  const folder={value:S.imageFolder,dispatchEvent:e=>{assert.equal(e.type,"change");S.imageFolder=folder.value;}};
  const ops=getDraftOps(S,()=>folder,()=>S.ctx.kind,()=>S.imageFolder===S.run.image_folder,class {constructor(type){this.type=type;}},()=>{},()=>{},()=>events.push("save"),t=>events.push(t),()=>{});
  const admission=ops.balanceDraftAdmission();
  const r={root:"/balanced",train:"/balanced/train",source:"/original",readySha256:"a".repeat(64),baseline:100,added:20,epochs:5};
  ops.activateBalancedDraft(r,admission);
  assert.equal(JSON.stringify(live),before);
  assert.notEqual(S.values,shared);
  assert.equal(S.imageFolder,r.train);
  assert.equal(S.values.DATASET_BALANCE_ENABLED,true);
  assert.equal(S.values.DATASET_BALANCE_PLAN.readySha256,r.readySha256);
  assert.equal(S.values.MAX_TRAIN_EPOCHS,"5");
  assert.equal(S.ctx.kind,"draft");assert.equal(Boolean(S.ctx.ended),false);
  assert.deepEqual(events,["save","start"]);
  assert.equal(ops.balanceResumeUsesForm(live),false);
  assert.throws(()=>ops.activateBalancedDraft(r,admission),/draft changed/);
  const copy=ops.balancePreparedCopy(r.train,S.values.DATASET_BALANCE_PLAN);
  assert.equal(copy.source,"/original");
  assert.equal(ops.balancePreparedCopy("/other",S.values.DATASET_BALANCE_PLAN),null);
  const sep=String.fromCharCode(92);
  assert.equal(ops.balancePreparedCopy(["H:","data","balanced-0123456789abcdef0123456789abcdef","train"].join(sep),null).source,null);
  assert.equal(ops.balancePreparedCopy("H:/Data/train",{train:["h:","data","train"].join(sep),source:"H:/original"}).source,"H:/original");
  assert.throws(()=>ops.returnToBalanceSource({source:null}),/Original dataset path/);
  ops.returnToBalanceSource(copy);
  assert.equal(S.imageFolder,"/original");
  assert.equal(S.values.DATASET_BALANCE_PLAN,null);
  assert.equal(S.values.DATASET_BALANCE_REPLACEMENT.root,r.root);
  assert.equal(S.values.DATASET_BALANCE_REPLACEMENT.readySha256,r.readySha256);
  assert.equal(S.cap.balanceOpenAfterLoad.folder,"/original");
  assert.equal(JSON.stringify(live),before);
  assert.deepEqual(events,["save","start","save","captions"]);
  S.ctx={kind:"run"};assert.throws(()=>ops.balanceDraftAdmission(),/editable draft/);
  assert.equal(ops.balanceResumeUsesForm(live),true);
  S.ctx={kind:"queue"};assert.throws(()=>ops.balanceDraftAdmission(),/editable draft/);
  assert.equal(ops.balanceResumeUsesForm(live),false);
  S.ctx={kind:"draft"};S.starting=true;assert.throws(()=>ops.balanceDraftAdmission(),/Start or Resume/);
}
console.log("Balance actions, dataset isolation, reviewed input, selected target filter, modal contract and independent active-run draft activation passed");
