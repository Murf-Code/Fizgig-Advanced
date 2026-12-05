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
  const api=url=>{const d=deferred();calls.push({...d,url});return d.promise;};
  const el=(tag,props,...kids)=>({tag,props,kids});
  const doc={createTextNode:s=>s,querySelectorAll:()=>[]};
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
  const checkpoints=new Function("S","$","api","el","document","TOKEN","currentRunName","training","ckptName","studioButton",
    extract("async function loadCheckpoints()","// the Previews so far card")+"\nreturn loadCheckpoints;")(
      k.S,k.$,k.api,k.el,k.doc,"test",()=>k.S.run.lora,()=>!!k.S.run.running,it=>it.name,()=>null);
  const old=checkpoints();k.S.run.output_dir="B";const current=checkpoints();
  const items=[{name:"same.safetensors",run:"same",path:"B/same.safetensors",time:1,size:1,kind:"lora"}];
  k.calls[1].resolve({items});await current;
  const host=k.$("checkpoints"), before=host.writes;
  k.calls[0].resolve({items:[]});await old;assert.equal(host.writes,before);
  const unchanged=checkpoints();k.calls[2].resolve({items});await unchanged;assert.equal(host.writes,before);
  k.S.run.running=true;const running=checkpoints();k.calls[3].resolve({items});await running;assert.equal(host.writes,before+1);
  k.S.run.output_dir="";const empty=checkpoints();await empty;
  k.S.run.output_dir="B";const back=checkpoints();k.calls[4].resolve({items});await back;assert.equal(host.children.length,1);

  const g=fixture();
  const gallery=new Function("S","$","api","el","document","training","currentRunName","previewMode","likenessShow","styleShow","jobPillShow",
    extract("function clearPreviewGallery(host)","// the 15 s refresh")+extract("async function loadGallery()","// ---- the job the tabs show")+"\nreturn loadGallery;")(
      g.S,g.$,g.api,g.el,g.doc,()=>false,()=>g.S.run.lora,()=>{},()=>{},()=>{},()=>{});
  const g1=gallery();g.S.run.output_dir="B";const g2=gallery();
  const data={items:[],runs:["same"],prompts:[]};
  g.calls[1].resolve(data);await g2;assert.equal(g.S.gal.dir,"B/sample");
  g.calls[0].resolve(data);await g1;assert.equal(g.S.gal.dir,"B/sample");
  g.S.run.output_dir="C";g.$("gallery").querySelectorAll=()=>[{paused:false}];
  let disposed=0;g.$("gallery").children.push({_disposePreviewGrid:()=>disposed++});
  const g3=gallery();g.calls[2].resolve(data);await g3;assert.equal(g.S.gal.dir,"C/sample");assert.equal(disposed,1);
  g.$("gallery").children.push({_disposePreviewGrid:()=>disposed++});g.S.run.output_dir="";await gallery();
  assert.equal(disposed,2);assert.equal(g.S.gal,null);assert.equal(g.$("gallery").children.length,0);
  console.log("Poll cancellation/recovery, response ordering, output filters, checkpoint identity and gallery folder identity passed.");
}
main().catch(e=>{console.error(e);process.exitCode=1;});
