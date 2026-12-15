// Exercise the actual async functions with deterministic out-of-order responses.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const source = fs.readFileSync(path.join(__dirname,"../src/fizgig/web/static/app.js"),"utf8");
function extract(start,end) {
  const a=source.indexOf(start), b=source.indexOf(end,a+start.length);
  assert.ok(a>=0&&b>a, start);
  return source.slice(a,b);
}
const helpers=extract("function nonOverlappingPoll(fn)","const runResponse = responseOrder()");
const viewHelpers=extract("function beginViewRead(","function nonOverlappingPoll(fn)");
const deferred=()=>{let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};};
function node() {
  return {style:{},classList:{toggle(){}},children:[],writes:0,
    set innerHTML(v){this.children=[];this.writes++;},get innerHTML(){return "";},
    append(...xs){this.children.push(...xs);},replaceChildren(...xs){this.children=xs;},
    querySelectorAll(){return [];},checked:true};
}
function fixture() {
  const nodes=new Map(), calls=[];
  const S={run:{output_dir:"A",lora:"same"},values:{},fam:{key:"krea2"},schema:{families:[]},galleryRun:"",galleryFor:""};
  const $=id=>{if(!nodes.has(id))nodes.set(id,node());return nodes.get(id);};
  const api=(url,body,signal)=>{const d=deferred();calls.push({...d,url,signal});return d.promise;};
  const el=(tag,props,...kids)=>({tag,props,kids});
  const doc={hidden:false,createTextNode:s=>s,querySelectorAll:()=>[]};
  return {S,$,api,el,doc,calls};
}

async function main(){
  let timers=[],cancelled=0, invocations=0;
  class Controller { constructor(){this.signal={aborted:false};} abort(){this.signal.aborted=true;} }
  const {nonOverlappingPoll,responseOrder}=new Function("AbortController","setTimeout","clearTimeout",helpers+
    "\nreturn {nonOverlappingPoll,responseOrder};")(Controller,fn=>{timers.push(fn);return timers.length;},()=>cancelled++);
  const order=responseOrder(), older=order(), newer=order();
  assert.equal(newer(),true);assert.equal(older(),false);
  const order2=responseOrder(), first=order2(), second=order2();
  assert.equal(first(),true);assert.equal(second(),true);
  const calls=[];
  const tick=nonOverlappingPoll(signal=>{invocations++;const d=deferred();calls.push({...d,signal});return d.promise;});
  const a=tick();await tick();assert.equal(invocations,1);
  timers[0]();assert.equal(calls[0].signal.aborted,true);
  calls[0].resolve();await a;assert.equal(cancelled,1);
  const b=tick();calls[1].reject(new Error("test failure"));
  await assert.rejects(b,/test failure/);
  const c=tick();calls[2].resolve();await c;assert.equal(invocations,3);

  const f=fixture();
  const loadOutputs=new Function("S","$","api","renderOutputs",extract("async function loadOutputs()","function renderOutputs()")+"\nreturn loadOutputs;")(f.S,f.$,f.api,()=>{});
  const p1=loadOutputs();f.$("outFizgigOnly").checked=false;const p2=loadOutputs();
  f.calls[1].resolve({runs:["new"]});await p2;
  f.calls[0].resolve({runs:["old"]});await p1;assert.deepEqual(f.S.outputs,{runs:["new"]});
  const p3=loadOutputs();const p4=loadOutputs();f.calls[3].resolve({runs:["latest"]});await p4;
  f.calls[2].reject(new Error("stale error"));await p3;
  assert.notEqual(f.$("outSummary").textContent,"stale error");

  const k=fixture();
  const checkpoints=new Function("S","$","api","el","document","TOKEN","currentRunName","training","ckptName","studioButton","activeTab",
    viewHelpers+extract("async function loadCheckpoints(","// the Previews so far card")+"\nreturn loadCheckpoints;")(
      k.S,k.$,k.api,k.el,k.doc,"test",()=>k.S.run.lora,()=>!!k.S.run.running,it=>it.name,()=>null,()=>"training");
  const old=checkpoints();await checkpoints(true);assert.equal(k.calls.length,1);
  k.S.run.output_dir="B";const current=checkpoints();assert.equal(k.calls[0].signal.aborted,true);
  const items=[{name:"same.safetensors",run:"same",path:"B/same.safetensors",time:1,size:1,kind:"lora"}];
  k.calls[1].resolve({items});await current;
  const host=k.$("checkpoints"), before=host.writes;
  k.calls[0].resolve({items:[]});await old;assert.equal(host.writes,before);
  const unchanged=checkpoints();k.calls[2].resolve({items});await unchanged;assert.equal(host.writes,before);
  k.S.run.running=true;const running=checkpoints();k.calls[3].resolve({items});await running;assert.equal(host.writes,before+1);
  k.S.run.output_dir="";const empty=checkpoints();await empty;
  k.S.run.output_dir="B";const back=checkpoints();k.calls[4].resolve({items});await back;assert.equal(host.children.length,1);

  const hidden=checkpoints(true);k.doc.hidden=true;k.calls[5].resolve({items:[]});await hidden;
  assert.equal(host.children.length,1);k.doc.hidden=false;

  const g=fixture();
  const gallery=new Function("S","$","api","el","document","training","currentRunName","previewMode","likenessShow","styleShow","jobPillShow","activeTab",
    viewHelpers+extract("function clearPreviewGallery(host)","// the 15 s refresh")+extract("async function loadGallery(","// ---- the job the tabs show")+"\nreturn loadGallery;")(
      g.S,g.$,g.api,g.el,g.doc,()=>false,()=>g.S.run.lora,()=>{},()=>{},()=>{},()=>{},()=>"samples");
  const g1=gallery();assert.equal(await gallery(true),false);assert.equal(g.calls.length,1);
  g.S.run.output_dir="B";const g2=gallery();assert.equal(g.calls[0].signal.aborted,true);
  const data={items:[],runs:["same"],prompts:[]};
  g.calls[1].resolve(data);await g2;assert.equal(g.S.gal.dir,"B/sample");
  g.calls[0].resolve(data);await g1;assert.equal(g.S.gal.dir,"B/sample");
  g.S.run.output_dir="C";g.$("gallery").querySelectorAll=()=>[{paused:false}];
  let disposed=0;g.$("gallery").children.push({_disposePreviewGrid:()=>disposed++});
  const g3=gallery();g.calls[2].resolve(data);await g3;assert.equal(g.S.gal.dir,"C/sample");assert.equal(disposed,1);
  g.$("gallery").children.push({_disposePreviewGrid:()=>disposed++});g.S.run.output_dir="";await gallery();
  assert.equal(disposed,2);assert.equal(g.S.gal,null);assert.equal(g.$("gallery").children.length,0);
  const v=fixture();let clock=[],clears=0,tab="samples";
  const view=new Function("S","$","document","activeTab","AbortController","setTimeout","clearTimeout",
    viewHelpers+"\nreturn {beginViewRead,currentViewRead,finishViewRead};")(v.S,v.$,v.doc,()=>tab,Controller,fn=>{clock.push(fn);return clock.length},()=>clears++);
  const read1=view.beginViewRead("gallery",true);assert.equal(view.beginViewRead("gallery",true),null);
  const read2=view.beginViewRead("gallery",false);assert.equal(read1.signal.aborted,true);
  view.finishViewRead("gallery",read1);assert.equal(view.currentViewRead("gallery",read2,"samples"),true);
  clock[1]();assert.equal(read2.signal.aborted,true);assert.equal(read2.timedOut,true);
  assert.equal(view.currentViewRead("gallery",read2,"samples"),false);view.finishViewRead("gallery",read2);
  const read3=view.beginViewRead("gallery",true);tab="start";assert.equal(view.currentViewRead("gallery",read3,"samples"),false);
  tab="samples";assert.equal(view.currentViewRead("gallery",read3,"samples"),true);view.finishViewRead("gallery",read3);assert.equal(clears,3);

  const box=node(),card={visible:false,getClientRects(){return this.visible?[{}]:[]}},doc={hidden:false,createElementNS:()=>({setAttribute(){},append(){}})};
  let draws=0;box.replaceChildren=(...xs)=>{draws++;box.children=xs;};
  const spark=new Function("$","document",extract("function sideSparkVisible()","// Prefer the trainer's actual completed steps")+"\nreturn sideSpark;")(id=>id==="sideRun"?card:box,doc);
  const graph={points:[[1,1,3],[2,1,2],[3,1,1]]};
  spark(graph);assert.equal(draws,0);card.visible=true;spark(graph);assert.equal(draws,1);
  spark(graph);assert.equal(draws,1);doc.hidden=true;spark(null);assert.equal(draws,1);
  doc.hidden=false;spark(null);assert.equal(draws,2);
  // Live history: a same-revision response preserves object identity; tail
  // replacements may modify/truncate old points and remove metadata fields.
  const rev1="a".repeat(64), rev2="b".repeat(64), rev3="c".repeat(64);
  const loss=fixture(), drawn=[];
  const lossKey=r=>JSON.stringify([r.output_dir,r.lora]);
  const code=extract("function applyLiveLossResponse(","// a form value as the tab shows it");
  const {applyLiveLossResponse,runLossTick}=new Function("S","api","document","activeTab","sideSparkVisible","sideSpark","drawTrainingLoss","trainingGraphKey",
    code+"\nreturn {applyLiveLossResponse,runLossTick};")(loss.S,loss.api,loss.doc,()=>"training",()=>true,()=>{},d=>drawn.push(d),lossKey);
  const original={points:[[1,1,.4],[2,1,.3]],epoch_mean:[[2,1,.35]],epochs:[[1,1]],steps:2,stop:{step:2}};
  let request=runLossTick(true);
  assert.match(loss.calls[0].url,/loss_protocol=1$/);
  loss.calls[0].resolve({loss_protocol:1,revision:rev1,data:original});await request;
  assert.equal(loss.S.trainingLossData,original);
  loss.S.lossAt=0;request=runLossTick(true);assert.match(loss.calls[1].url,new RegExp(rev1+"$"));
  loss.calls[1].resolve({loss_protocol:1,revision:rev1,unchanged:true});await request;
  assert.equal(loss.S.trainingLossData,original);
  const patch={loss_protocol:1,revision:rev2,base:rev1,tails:{points:[1,[[2,1,.2],[3,2,.1]]],epoch_mean:[0,[[2,1,.3]]],epochs:[1,[[2,3]]]},meta:{steps:3}};
  loss.S.lossAt=0;request=runLossTick(true);loss.calls[2].resolve(patch);await request;
  assert.deepEqual(loss.S.trainingLossData,{points:[[1,1,.4],[2,1,.2],[3,2,.1]],epoch_mean:[[2,1,.3]],epochs:[[1,1],[2,3]],steps:3});
  assert.equal(loss.S.trainingLossRevision,rev2);assert.equal(original.points.length,2);
  const previous=loss.S.trainingLossData;
  for(const invalid of [{...patch,base:rev3},{...patch,base:rev2,tails:{points:[99,[]]}},
      {...patch,base:rev2,tails:{unknown:[0,[]]}},{loss_protocol:1,revision:rev3,unchanged:true}]) {
    assert.equal(applyLiveLossResponse(invalid,rev2,previous),null);
  }
  loss.S.lossAt=0;request=runLossTick(true);loss.calls[3].resolve({...patch,base:rev3});await request;
  assert.equal(loss.S.trainingLossData,previous);assert.equal(loss.S.trainingLossRevision,"");
  request=runLossTick(true);assert.match(loss.calls[4].url,/loss_protocol=1$/);
  loss.S.run.output_dir="B";const newerLoss=runLossTick(true);assert.equal(loss.calls[4].signal.aborted,true);
  loss.calls[5].resolve({loss_protocol:1,revision:rev3,data:{points:[],epochs:[],steps:0}});await newerLoss;
  loss.calls[4].resolve({loss_protocol:1,revision:rev1,data:original});await request;
  assert.equal(loss.S.trainingLossRevision,rev3);assert.deepEqual(loss.S.trainingLossData.points,[]);
  loss.S.lossAt=0;request=runLossTick(true);loss.calls[6].resolve(original);await request;
  assert.equal(loss.S.trainingLossData,original);assert.equal(loss.S.trainingLossRevision,""); // legacy server
  const progressNodes=new Map();
  const progressNode=id=>{
    if(!progressNodes.has(id)) progressNodes.set(id,{style:{setProperty(k,v){this[k]=v;}},
      dataset:{},parentElement:{dataset:{}},classList:{toggle(){}},
      setAttribute(k,v){this[k]=v;}});
    return progressNodes.get(id);
  };
  const progress=new Function("$","trainingMotionWatch","epochStepsLeft","trainingKeyedTiles",
    extract("function showProgress(","// The CPU / GPU / disk readout")+"\nreturn showProgress;")(
      progressNode,()=>{},()=>null,()=>{});
  progress({percent:42.5,step:25,total_steps:100,epoch:1,total_epochs:4},"running","test");
  assert.equal(progressNode("runBar").style.width,"42.5%");
  assert.equal(progressNode("trainingFlatProgress").dataset.percent,"42.5");
  progress({step:25,total_steps:100,epoch:1,total_epochs:4},"running","test");
  assert.equal(progressNode("runBar").style.width,"25.0%");
  assert.equal(progressNode("sideRunText").textContent,"Epoch 1/4 · 25%");
  assert.equal(progressNode("trainingProgressPercent").textContent,"25%");
  for(const p of [{}, {percent:NaN,step:5,total_steps:0},null]){
    progress(p,"running","test");
    assert.equal(progressNode("runBar").style.width,"0.0%");
    assert.equal(progressNode("trainingProgressPercent").textContent,"0%");
  }
  progress(null,"completed","test");
  assert.equal(progressNode("runBar").style.width,"100.0%");
  // The real retry transition preserves the editable draft and doesn't touch another job.
  const r=fixture(), transitions=[];
  r.S.family="krea2";r.S.imageFolder="A";r.S.values={LORA_NAME:"test",NETWORK_DIM:"48"};
  r.S.ctx={kind:"draft",key:"one"};
  const retry=new Function("S","runKey","ctxSwitch","ctxLock","activeTab","trainingLeaf","saveStateSoon",
    extract("async function returnEmptyRunToSetup(","async function pollRun(")+"return returnEmptyRunToSetup;")(
      r.S,x=>x.history_id,async x=>{r.S.ctx=x;transitions.push("switch");},()=>transitions.push("unlock"),
      ()=>"training",x=>transitions.push(x),()=>transitions.push("save"));
  const stopped={retry_setup:true,state:"stopped",history_id:"one",family:"krea2",image_folder:"A",lora:"test"};
  assert.equal(await retry({...stopped,stopping:true}),false);
  assert.equal(await retry({...stopped,retry_setup:false}),false);
  assert.equal(await retry(stopped),true);
  assert.deepEqual(r.S.values,{LORA_NAME:"test",NETWORK_DIM:"48"});
  assert.deepEqual(transitions,["unlock","settings","save"]);
  assert.equal(await retry(stopped),false);
  r.S.ctx={kind:"queue",id:"other"};
  assert.equal(await retry({...stopped,history_id:"two"}),false);
  r.S.ctx={kind:"run",key:"two"};
  assert.equal(await retry({...stopped,history_id:"two"}),true);
  assert.deepEqual(transitions.slice(3),["switch","unlock","settings","save"]);
  console.log("Poll cancellation/recovery, stale ordering, view deadlines, checkpoint and gallery identity, hidden sparkline, partial progress, and empty run retry passed.");
}
main().catch(e=>{console.error(e);process.exitCode=1;});
