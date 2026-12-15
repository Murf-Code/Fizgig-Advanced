// Conservative UI polling and detached-view lifecycle regressions; run with Node.
const assert=require("node:assert/strict"),fs=require("node:fs");
const src=fs.readFileSync("src/fizgig/web/static/app.js","utf8");
const cut=(a,b)=>{const i=src.indexOf(a),j=src.indexOf(b,i+a.length);assert.ok(i>=0&&j>i,a);return src.slice(i,j);};
function node(tag,attrs={},...children){
  const n={tag,children,className:attrs.class||"",title:attrs.title||"",textContent:attrs.text||"",style:{},isConnected:true,onclick:attrs.onclick,
    addEventListener(name,cb){this["on"+name]=cb;},setAttribute(k,v){this[k]=v;},
    append(...c){for(const x of c.filter(Boolean)){x.parentNode=this;this.children.push(x);}},
    contains(x){return this===x||this.children.some(c=>c&&c.contains?.(x));},
    remove(){const p=this.parentNode;if(p){p.children=p.children.filter(c=>c!==this);this.parentNode=null;}},
    replaceWith(x){const p=this.parentNode;if(p){p.children[p.children.indexOf(this)]=x;x.parentNode=p;this.parentNode=null;}},
    replaceChildren(...c){for(const x of this.children.filter(Boolean))x.parentNode=null;this.children=[];this.append(...c);this.rebuilds=(this.rebuilds||0)+1;},
    get firstElementChild(){return this.children[0];},get firstChild(){return this.children[0];},get classList(){return {contains:x=>this.className.split(" ").includes(x)};}};
  for(const c of children.filter(Boolean))if(typeof c==="object")c.parentNode=n;
  return n;
}
const taps=[];
const stats=new Function("el","showTab","showSharedGpuRam","fxSync",cut("function statusRows(","// ---- the Training tab's Run summary")+"return {statusRows,renderStatusRows};")(node,x=>taps.push(x),s=>!!s.shared_gpu_bytes,()=>{});
const host=node("div");
const base={device_name:"GPU",util:10,temp:60,vram:[1,2],ram:[2,4],disk:{total:100*2**30,used:30*2**30,free:70*2**30,path:"disk"},loaded:[{tab:"studio",what:"Studio"}],jobs:[{tab:"prep",what:"Masking",done:1,total:8}]};
stats.renderStatusRows(host,stats.statusRows(base,false));
const original=[...host.children];
for(let i=0;i<100;i++)stats.renderStatusRows(host,stats.statusRows({...base,util:i,jobs:[{...base.jobs[0],done:i%8}]},false));
assert.equal(host.rebuilds,1);assert.deepEqual(host.children,original);
assert.equal(host.children[1].children[0].children[1].textContent,"99% · 60°C");
assert.equal(host.children[1].children[1].children[0].style.width,"99.0%");
host.children.at(-1).onclick();assert.deepEqual(taps,["prep"]);
stats.renderStatusRows(host,stats.statusRows({...base,shared_gpu_bytes:2**30},false));assert.equal(host.rebuilds,2);
assert.equal(host.children[3].children[0].children[1].textContent,"1.0 GB");
stats.renderStatusRows(host,stats.statusRows({...base,loaded:[{tab:"royale",what:"Royale"}]},false));host.children.at(-2).onclick();assert.deepEqual(taps,["prep","royale"]);
console.log("Telemetry row identity, changing values, structure and click routes passed.");
let now=0, next=0, tasks=new Map(), calls=0;
const S={_formRequestId:1};
const timers=new Function("S","Date","setTimeout","clearTimeout","refreshStateSoon",cut("let formRefreshTimer = null;","async function refreshState()")+"return {scheduleFormRefresh,cancelFormRefresh};")(S,{now:()=>now},(cb,delay)=>{const id=++next;tasks.set(id,{cb,delay});return id;},id=>tasks.delete(id),()=>calls++);
timers.scheduleFormRefresh(1,2000);timers.scheduleFormRefresh(1,2500);assert.equal(tasks.size,1);
timers.scheduleFormRefresh(1,500);assert.equal(tasks.size,1);assert.equal([...tasks.values()][0].delay,500);
const stale=[...tasks.values()][0].cb;S._formRequestId=2;timers.scheduleFormRefresh(2,2000);stale();assert.equal(calls,0);assert.equal(tasks.size,1);
[...tasks.values()][0].cb();assert.equal(calls,1);
timers.cancelFormRefresh();timers.scheduleFormRefresh(1,500);assert.equal(calls,1);
console.log("Form retry coalescing, earlier deadline and stale generation passed.");
(async()=>{
  let pending=[], disposed=0, rendered=[];
  const view=new Function("el","api","lossGraph","trainMapsPanel",cut("function closeHistoryLoss(","async function loadRuns()")+cut("function closeTrainMaps(","function trainMapsPanel(")+"return {openHistoryLoss,closeHistoryLoss,openTrainMaps,closeTrainMaps};")(node,()=>new Promise(r=>pending.push(r)),data=>({_disposeLoss:()=>disposed++,data}),(box,meta)=>{rendered.push(meta);box._tmDispose=()=>disposed++;});
  const box=node("div");let a=view.openHistoryLoss(box,"a");view.closeHistoryLoss(box);let b=view.openHistoryLoss(box,"b");
  pending[1]("new");await b;pending[0]("old");await a;assert.equal(box.firstElementChild.data,"new");view.closeHistoryLoss(box);assert.equal(disposed,1);
  const map=node("div"), load=()=>new Promise(r=>pending.push(r));
  a=view.openTrainMaps(map,{id:"a"},load);view.closeTrainMaps(map);b=view.openTrainMaps(map,{id:"b"},load);
  pending[3]("new");await b;pending[2]("old");await a;assert.deepEqual(rendered,["new"]);view.closeTrainMaps(map);assert.equal(disposed,2);
  console.log("Closed and superseded history/map viewer responses cannot recreate content; disposal passed.");
})().catch(e=>{console.error(e);process.exitCode=1;});

(async()=>{
  const st={key:"a",t:"all",i:0},d={timesteps:[.25,.5],epochs:[]},stage={isConnected:true};
  const scrub={},scales=new Map(),floors=new Map(),requests=[];let draws=0;
  const f=new Function("st","d","stage","scrub","scales","floors","load","draw",
    "let disposed=false,fetchRevision=0;"+cut("  const fetchOne = async () => {","  const tKey = (t) =>")+"return {fetchOne,dispose:()=>{disposed=true}};");
  const panel=f(st,d,stage,scrub,scales,floors,(key,t)=>new Promise((resolve,reject)=>requests.push({key,t,resolve,reject})),()=>draws++);
  const response=(key,t,n)=>({epochs:[{epoch:n,maps:{[key]:{[t]:{v:[n]}}}}],live:true});
  const a=panel.fetchOne();st.key="b";st.t="0.5";const b=panel.fetchOne();
  requests[2].resolve(response("b","0.5",2));await b;
  requests[0].resolve(response("a","0.25",1));requests[1].resolve(response("a","0.5",1));await a;
  assert.equal(draws,1);assert.equal(d.epochs[0].epoch,2);assert.ok(d.epochs[0].maps.b["0.5"]);
  const c=panel.fetchOne();panel.dispose();requests[3].resolve(response("b","0.5",3));await c;assert.equal(draws,1);
  console.log("Actual map data merge rejects stale picture/level and disposed-view responses.");
})().catch(e=>{console.error(e);process.exitCode=1;});

(async()=>{
  // Exercise the actual folder-trigger read/write code with out-of-order reads,
  // independent folder timers and serialized writes to the same folder.
  const S={imageFolder:"A",values:{}},requests=[],tasks=new Map(),shown={value:""};let timer=0;
  const f=new Function("S","api","$","syncInputs","setTimeout","clearTimeout",
    cut("let triggerReadRevision=0;","function defaults()")+"return {loadTrigger,saveTriggerSoon};");
  const p=f(S,(path,body)=>new Promise(resolve=>requests.push({path,body,resolve})),()=>shown,()=>{},
    (cb)=>{const id=++timer;tasks.set(id,cb);return id;},id=>tasks.delete(id));
  const tick=()=>{const [id,cb]=tasks.entries().next().value;tasks.delete(id);cb();};
  const a=p.loadTrigger();S.imageFolder="B";const b=p.loadTrigger();
  requests[1].resolve({word:"B"});await b;requests[0].resolve({word:"A"});await a;assert.equal(shown.value,"B");
  const read=p.loadTrigger();p.saveTriggerSoon("B-new");requests[2].resolve({word:"stale"});await read;assert.equal(shown.value,"B");
  S.imageFolder="A";p.saveTriggerSoon("A-new");assert.equal(tasks.size,2);
  tick();tick();assert.deepEqual(requests[3].body,{folder:"B",word:"B-new"});assert.deepEqual(requests[4].body,{folder:"A",word:"A-new"});
  p.saveTriggerSoon("A-latest");tick();assert.equal(requests.length,5);
  requests[4].resolve({ok:true});await Promise.resolve();assert.deepEqual(requests[5].body,{folder:"A",word:"A-latest"});
  await p.loadTrigger();assert.equal(shown.value,"A-latest");requests[3].resolve({ok:true});requests[5].resolve({ok:true});
  console.log("Trigger reads, folder-bound debounce and same-folder write ordering passed.");
})().catch(e=>{console.error(e);process.exitCode=1;});
(async()=>{
  const S={st:{}},nodes=Object.fromEntries(["stRender","stFamily","ryRenderChoice","ryFamily","pfRenderChoice","pfFamily"].map(k=>[k,{value:"krea2"}]));
  const requests=[],drawn=[];
  const refresh=new Function("S","$","api","renderChoiceDraw",cut("async function renderChoiceRefresh()","// ---- moving a run")+"return renderChoiceRefresh;")(
    S,k=>nodes[k],path=>new Promise(resolve=>requests.push({path,resolve})),(id,r)=>drawn.push([id,r.render_choice]));
  let a=refresh();requests[0].resolve({key:"krea2",render_choice:"one"});await a;assert.equal(requests.length,1);assert.equal(drawn.length,3);
  a=refresh();const b=refresh();requests[2].resolve({key:"krea2",render_choice:"new"});await b;requests[1].resolve({key:"krea2",render_choice:"stale"});await a;
  assert.equal(drawn.length,6);assert.ok(drawn.slice(3).every(x=>x[1]==="new"));
  console.log("Shared workbench render-choice refresh uses one request per model and ignores superseded responses.");
})().catch(e=>{console.error(e);process.exitCode=1;});

(()=>{
  const S={run:{lora:"test",family:"krea2",state:"completed",started_at:1,training_at:2,ended_at:10,
      values:{OPTIMIZER_TYPE:"muon",NETWORK_DIM:32},progress:{epoch:1,total_epochs:1,loss:0.2}},schema:{families:[{key:"krea2",display_name:"Krea 2"}]},stats:{}};
  let now=20000;
  const box=node("div"),empty=node("div");
  const document={createElementNS:(_ns,tag)=>node(tag)};
  const render=new Function("S","$","el","Date","epochStepsLeft","trainingMotionWatch","document",cut("function runSummary()","// the sidebar run card's loss line")+"return runSummary;")(
    S,id=>id==="runSummary"?box:empty,node,{now:()=>now},()=>"",()=>{},document);
  render();const first=box.firstElementChild,body=box._summaryView.body;
  for(let i=0;i<10;i++){now+=2000;render();}
  assert.equal(box.rebuilds,1);assert.equal(box.firstElementChild,first);
  S.rsSpec=true;render();const full=box._summaryView.full,pre=full.children[0],copy=full.children[1];
  assert.ok(box.contains(full));assert.equal(pre.style.userSelect,"text");assert.equal(typeof copy.onclick,"function");
  const time=box._summaryView.liveSections[0];
  S.rsShut={Time:true};render();assert.notEqual(box._summaryView.liveSections[0],time);
  S.run.progress.loss=.1;render();assert.equal(box._summaryView.full,full);
  S.run.state="running";S.run.running=true;render();
  now+=2000;render();assert.equal(box._summaryView.full,full);assert.equal(full.children[0],pre);
  assert.equal(box._summaryView.body,body);assert.equal(box.rebuilds,1);
  S.rsSpec=false;render();assert.ok(!box.contains(full));
  S.rsSpec=true;render();assert.notEqual(box._summaryView.full,full);
  Object.assign(S.run.values,{FAPS_PROGRESSIVE:true,BLOCKS_SWAP:26,DATASET_MEGAPIXELS:1});
  S.run.progressive_step={stage:"3",mp:"0.25",optimizer:"Muon-ME",lr:"0.00045",swap:"19"};
  render();
  const cells=()=>box._summaryView.liveSections[2].children[1].children.map(c=>c.children[1].textContent);
  assert.match(cells()[2],/Stage 3 · 0.25 MP/);
  assert.equal(cells()[3],"Muon-ME · LR 0.00045");
  assert.equal(cells()[5],"block swap 19");
  S.run.progressive_step.swap="18";
  render();
  assert.equal(cells()[5],"block swap 18");
  assert.equal(S.run.values.BLOCKS_SWAP,26);
  S.run.lora="another";render();assert.equal(box.rebuilds,2);assert.notEqual(box._summaryView.body,body);
  console.log("Run summary preserves full spec and selection nodes across live refresh, fold and elapsed changes.");
})();
(()=>{
  const S={},timers=[],pane={scrollTop:0};let max=0,positions=[];
  const window={scrollY:0,scrollTo:(x,y)=>{positions.push(y);window.scrollY=Math.min(y,max);}};
  const restore=new Function("S","window","$","setTimeout",cut("function restoreTabScroll(","function showTab(name,")+"return restoreTabScroll;")(
    S,window,()=>({classList:{contains:()=>true}}),cb=>timers.push(cb));
  restore("training",pane,0,100);const old=timers.shift();
  restore("samples",pane,0,0);restore("training",pane,0,200);max=500;
  old();assert.deepEqual(positions,[100,0,200]); // old visit cannot scroll the new visit
  timers[1]();assert.deepEqual(positions,[100,0,200,200]);
  console.log("Rapid tab revisit cannot reactivate an earlier scroll restoration.");
})();


(async()=>{
  const S={prep:{logSize:0},imageFolder:"A"},requests=[],nodes={},timers=[];
  const get=id=>nodes[id]??={textContent:"",style:{}};
  const api=path=>new Promise(resolve=>requests.push({path,resolve}));
  const make=new Function("S","$","api","renderDatasets","clearTimeout","setTimeout",
    cut("function responseOrder()","const runResponse =")+cut("const datasetResponse=responseOrder();","// a dataset's pictures")+
    cut("async function maskInfo()","// Who's in your pictures")+
    cut("async function pollPrep()","async function prepRun()")+
    cut("async function lookPoll()","const LOOK_PAGE =")+"return {loadDatasets,maskInfo,pollPrep,lookPoll};");
  let draws=0;
  const f=make(S,get,api,()=>draws++,()=>{},(cb,delay)=>timers.push({cb,delay}));
  let a=f.loadDatasets(),b=f.loadDatasets();
  requests[1].resolve({root:"new",total:1});await b;
  requests[0].resolve({root:"old",total:10});await a;
  assert.equal(S.datasets.root,"new");assert.equal(draws,1);
  a=f.maskInfo();S.imageFolder="";await f.maskInfo();
  requests[2].resolve({kinds:{}});await a;
  assert.equal(S.prep.maskOpts,undefined);
  a=f.pollPrep();b=f.pollPrep();
  requests[4].resolve(null);await b;requests[3].resolve({log:"stale",size:7,state:"running"});await a;
  assert.equal(S.prep.logSize,0);assert.equal(get("prepLog").textContent,"");assert.equal(timers.length,0);
  a=f.lookPoll();b=f.lookPoll();
  requests[6].resolve(null);await b;requests[5].resolve({state:"running"});await a;
  assert.equal(S.prep.look,undefined);assert.equal(timers.length,0);
  S.prep.lookRunning=true;const c=f.lookPoll();requests[7].resolve(null);await c;
  assert.equal(timers.length,1);assert.equal(timers[0].delay,1000);
  console.log("Dataset, mask, preparation log and look polling reject superseded responses; running look poll retries.");
})().catch(e=>{console.error(e);process.exitCode=1;});
(()=>{
  let observer,disconnected=0;
  class ResizeObserver {
    constructor(cb){this.cb=cb;observer=this;}
    observe(node){this.target=node;}
    disconnect(){disconnected++;}
  }
  const makeNode=(...args)=>{const n=node(...args);n.append=(...c)=>n.children.push(...c);return n;};
  const f=new Function("el","ResizeObserver",cut("function previewGrid(","// the 15 s refresh")+"return {previewGrid,clearPreviewGallery};")(makeNode,ResizeObserver);
  const grid=f.previewGrid([],[],new Set()),host=node("div",{},grid);
  observer.target.scrollWidth=300;grid.children[1].clientWidth=200;observer.cb();
  assert.equal(grid.children[0].children[0].style.width,"300px");assert.equal(grid.children[0].hidden,false);
  grid.children[1].clientWidth=400;observer.cb();assert.equal(grid.children[0].hidden,true);
  f.clearPreviewGallery(host);assert.equal(disconnected,1);assert.equal(host.children.length,0);
  console.log("Preview grid scrollbar stays responsive and observer disconnects before replacement.");
})();

(async()=>{
  const index=fs.readFileSync("src/fizgig/web/static/index.html","utf8");
  assert.ok(!index.includes('id="streamPinCard"'));
  assert.ok(!index.includes('src="/stream_prefs.js"'));
  const state={set:{}},requests=[],nodes=new Map();
  const make=(tag,attrs={},...children)=>{
    const n=node(tag,attrs,...children);
    if(attrs.id)nodes.set(attrs.id,n);
    return n;
  };
  const api=(path,body)=>new Promise((resolve,reject)=>requests.push({path,body,resolve,reject}));
  const render=new Function("S","el","api","$","RECLAIM_ROWS","marginRow",
    cut("function vramReclaimCard()","// the workbench tools' memory and speed")+"return vramReclaimCard;")(
      state,make,api,id=>nodes.get(id),[],()=>make("div"));
  let card=render(),pin=nodes.get("streamPin"),send=nodes.get("prefSendOnlySwap"),force=nodes.get("prefSendOnlyForce");
  assert.ok(card.contains(pin));assert.ok(card.contains(send));assert.ok(card.contains(force));
  assert.equal(pin.checked,false);assert.equal(send.checked,true);assert.equal(force.checked,false);
  assert.equal(requests.length,0);
  pin.checked=true;let saved=pin.onchange();
  assert.equal(pin.disabled,true);assert.deepEqual(requests[0].body,{changes:{pin_block_swap:"1"}});
  // A Preferences redraw while saving must not create another request or allow a second write.
  card=render();pin=nodes.get("streamPin");assert.equal(pin.disabled,true);
  requests[0].resolve({ok:true});await saved;
  assert.equal(pin.checked,true);assert.equal(pin.disabled,false);assert.equal(state.set.pin_block_swap,"1");
  pin.checked=false;saved=pin.onchange();requests[1].reject(new Error("Save failed"));await saved;
  assert.equal(pin.checked,true);assert.equal(pin.disabled,false);assert.equal(nodes.get("streamPinStatus").textContent,"Save failed");
  state.set.send_only_block_swap="0";card=render();
  assert.equal(nodes.get("prefSendOnlySwap").checked,false);assert.equal(nodes.get("prefSendOnlyForce").disabled,true);
  assert.equal(nodes.get("streamPin").checked,true);assert.equal(nodes.get("streamPin").disabled,false);
  console.log("Training memory consolidates pinning, preserves defaults, saves once and survives redraw or failure.");
})().catch(e=>{console.error(e);process.exitCode=1;});

(()=> {
  const S={family:"krea2",state:{kind:"standard"},values:{DATASET_MEGAPIXELS:"1",MAX_TRAIN_EPOCHS:"10",OPTIMIZER_TYPE:"polaris_me",LEARNING_RATE:".02",NETWORK_DIM:"32",NETWORK_ALPHA:"32",BATCH_SIZE:"1",FAMILY_EMA:"0.98 (recommended)"}};
  const api=new Function("S","syncInputs",cut('const STAGE_PLAN_KEY=', 'function stageLegacy(')+"return {stageEnabled,stageToggle,stageRows,stageLaunchValues,stageBegin,stageSelected,stageMove,stageRemove};")(S,()=>{});
  assert.equal(api.stageEnabled(),false);
  S.values.RESOLUTION_STAGING=true;api.stageToggle(true);
  assert.equal(api.stageSelected(),0);
  assert.equal(api.stageLaunchValues().RESOLUTION_STAGING,false);
  S.values.MAX_TRAIN_EPOCHS="12";
  assert.equal(api.stageBegin(1),true);
  S.values.DATASET_MEGAPIXELS=".25";S.values.MAX_TRAIN_EPOCHS="4";S.values.OPTIMIZER_TYPE="muon_me";S.values.LEARNING_RATE=".00045";S.values.NETWORK_DIM="16";S.values.NETWORK_ALPHA="16";S.values.FAMILY_EMA="Off";S.values.BATCH_SIZE="2";
  assert.equal(api.stageBegin(0),true);
  assert.equal(S.values.DATASET_MEGAPIXELS,"1");assert.equal(S.values.MAX_TRAIN_EPOCHS,"12");
  assert.equal(S.values.OPTIMIZER_TYPE,"polaris_me");assert.equal(S.values.LEARNING_RATE,".02");assert.equal(S.values.NETWORK_DIM,"32");assert.equal(S.values.NETWORK_ALPHA,"32");assert.equal(S.values.FAMILY_EMA,"0.98 (recommended)");assert.equal(S.values.BATCH_SIZE,"1");
  S.values.MAX_TRAIN_EPOCHS="15";
  assert.equal(api.stageBegin(1),true);
  assert.equal(S.values.DATASET_MEGAPIXELS,".25");assert.equal(S.values.MAX_TRAIN_EPOCHS,"4");assert.equal(S.values.OPTIMIZER_TYPE,"muon_me");assert.equal(S.values.LEARNING_RATE,".00045");assert.equal(S.values.NETWORK_DIM,"16");assert.equal(S.values.NETWORK_ALPHA,"16");assert.equal(S.values.FAMILY_EMA,"Off");assert.equal(S.values.BATCH_SIZE,"2");
  assert.equal(api.stageLaunchValues().MAX_TRAIN_EPOCHS,"15");
  assert.equal(api.stageBegin(2),true);S.values.DATASET_MEGAPIXELS=".5";
  assert.equal(api.stageBegin(1),true);assert.equal(S.values.DATASET_MEGAPIXELS,".25");
  assert.equal(api.stageMove(1,2),true);assert.equal(api.stageSelected(),2);assert.equal(api.stageRows()[2].mp,".25");
  assert.equal(api.stageRemove(1),true);assert.equal(api.stageSelected(),1);
  S.values.MAX_TRAIN_EPOCHS="7";
  S.values.RESOLUTION_STAGING=false;api.stageToggle(false);
  assert.equal(api.stageEnabled(),false);assert.equal(S.values.DATASET_MEGAPIXELS,"1");
  S.values.MAX_TRAIN_EPOCHS="20";
  S.values.RESOLUTION_STAGING=true;api.stageToggle(true);
  assert.equal(api.stageRows()[0].epochs,"20");assert.equal(api.stageRows()[1].epochs,"7");
  assert.equal(api.stageBegin(1),true);assert.equal(api.stageRemove(1),true);
  assert.equal(api.stageSelected(),0);assert.equal(S.values.DATASET_MEGAPIXELS,"1");
  assert.equal(api.stageLaunchValues().RESOLUTION_STAGING,false);
  S.state.kind="finetune";assert.equal(api.stageEnabled(),false);
  console.log("Stage selection: automatic snapshots, direct switching, reorder, removal and toggle passed.");
})();

(()=> {
  const cards=new Function(cut("const TRAINING_CORE_CARDS = [","function trainingCoreSlot(")+"return TRAINING_CORE_CARDS;")();
  const learning=cards.find(c=>c.id==="learning").keys;
  assert.equal(cards.find(c=>c.id==="parameters").keys.includes("RESOLUTION_STAGING"),false);
  assert.equal(learning.filter(k=>k==="RESOLUTION_STAGING").length,1);
  assert.equal(learning.indexOf("RESOLUTION_STAGING")+1,learning.indexOf("KREA2_SELECTIVE_BLOCK_CHECK"));
  assert.equal(learning.indexOf("KREA2_SELECTIVE_BLOCK_CHECK")+1,learning.indexOf("KREA2_DIRECTION_EDIT"));
})();

(()=> {
  const metrics=new Function(cut("function stageMetricData(","function stageMetricIcon(")+"return stageMetricData;")();
  const first={mp:"1.0",optimizer:"polaris_me",epochs:"10",rank:"32",batch:"1",ema:"0.98 (recommended)"};
  const second={...first,mp:"0.75",optimizer:"muon_me",epochs:"30",rank:"16"};
  const a=metrics(first,null),b=metrics(second,first),c=metrics({...first,mp:"1.00",ema:"0.98"},first);
  assert.deepEqual(a.map(m=>m.key),["mp","optimizer","epochs","rank","batch","ema"]);
  assert.deepEqual(a.map(m=>m.value),["1.0 MP","Polaris-ME","10 ep","r32","B1","EMA 0.98"]);
  assert.equal(a.some(m=>m.changed),false);
  assert.deepEqual(b.filter(m=>m.changed).map(m=>m.key),["mp","optimizer","epochs","rank"]);
  assert.equal(c.some(m=>m.changed),false);
})();

(async()=> {
  const S={family:"krea2",state:{kind:"standard"},values:{RESOLUTION_STAGING:true,DATASET_MEGAPIXELS:"1",MAX_TRAIN_EPOCHS:"10",OPTIMIZER_TYPE:"polaris_me",LEARNING_RATE:".02",NETWORK_DIM:"32",NETWORK_ALPHA:"32",BATCH_SIZE:"1",FAMILY_EMA:"0.98 (recommended)"}};
  let confirmations=[],allow=false, duringConfirm=null;
  const api=new Function("S","syncInputs","captionConfirmRemoval",cut("const STAGE_PLAN_KEY=","function stageLegacy(")+cut("const STAGE_PRESETS=","function renderStagePresets(")+"return {stageSnapshot,stageRows,stageBegin,stageSelected,stageApplyPreset,stagePresetRows,stagePresetMatches,stageLaunchValues};")(S,()=>{},async options=>{confirmations.push(options);duringConfirm?.();return allow;});
  const first=api.stageSnapshot();
  for(const [id,expected] of [["gentle",[["0.75","3"],["0.5","3"]]],["balanced",[["0.5","3"],["0.25","3"]]],["fast",[["0.25","6"]]]]){
    const candidate=api.stagePresetRows(first,id);
    assert.deepEqual(candidate[0],first);
    assert.deepEqual(candidate.slice(1).map(r=>[r.mp,r.epochs]),expected);
    assert.ok(candidate.every(r=>r.optimizer===first.optimizer&&r.lr===first.lr&&r.rank===first.rank));
  }
  const unchanged=JSON.stringify(S.values);
  assert.equal(await api.stageApplyPreset("gentle"),false);
  assert.equal(JSON.stringify(S.values),unchanged);
  assert.equal(confirmations[0].confirmLabel,"Confirm");
  assert.match(confirmations[0].detail,/Stage 1 will remain unchanged/);
  allow=true;
  assert.equal(await api.stageApplyPreset("gentle"),true);
  allow=false;
  const gentle=JSON.stringify(S.values);
  assert.equal(await api.stageApplyPreset("balanced"),false);
  assert.equal(JSON.stringify(S.values),gentle);
  assert.match(confirmations.at(-1).detail,/discard their current settings/);
  allow=true;
  assert.equal(await api.stageApplyPreset("balanced"),true);
  assert.equal(confirmations.length,4);
  assert.equal(await api.stageApplyPreset("balanced"),false);
  assert.equal(confirmations.length,4);
  assert.equal(api.stageBegin(1),true);S.values.NETWORK_DIM="16";
  allow=false;
  const customized=JSON.stringify(S.values);
  assert.equal(await api.stageApplyPreset("fast"),false);
  assert.equal(JSON.stringify(S.values),customized);
  assert.equal(api.stageRows()[1].rank,"16");
  assert.equal(api.stageSelected(),1);
  allow=true;
  duringConfirm=()=>{S.values.NETWORK_DIM="24";};
  assert.equal(await api.stageApplyPreset("fast"),false);
  assert.equal(api.stageRows()[1].rank,"24");
  duringConfirm=null;
  assert.equal(await api.stageApplyPreset("fast"),true);
  assert.equal(confirmations.length,7);assert.equal(api.stageSelected(),0);
  assert.deepEqual(api.stageLaunchValues().RESOLUTION_STAGE_PLAN[0],first);
  assert.equal(api.stagePresetRows({...first,mp:".25"},"fast"),null);
  assert.equal(api.stagePresetRows({...first,epochs:"10000"},"fast"),null);
  const floor=api.stagePresetRows({...first,mp:".3",epochs:"1"},"balanced");
  assert.deepEqual(floor.slice(1).map(r=>[r.mp,r.epochs]),[["0.25","1"]]);
  const limit=api.stagePresetRows({...first,epochs:"9999"},"gentle");
  assert.deepEqual(limit.slice(1).map(r=>[r.mp,r.epochs]),[["0.5","1"]]);
})().catch(e=>{console.error(e);process.exitCode=1;});


(()=> {
  const S={family:"krea2",state:{kind:"standard"},values:{RESOLUTION_STAGING:true,DATASET_MEGAPIXELS:"1",MAX_TRAIN_EPOCHS:"10",OPTIMIZER_TYPE:"polaris_me",LEARNING_RATE:".02",ADAPTIVE_LR:true,MAX_GRAD_NORM:"1"}};
  const api=new Function("S","syncInputs",cut("const STAGE_PLAN_KEY=","function stageLegacy(")+"return {stageRows,stageBegin,stageLaunchValues};")(S,()=>{});
  assert.equal(api.stageBegin(1),true);
  S.values.OPTIMIZER_TYPE="prodigyplus";S.values.ADAPTIVE_LR=false;S.values.MAX_GRAD_NORM="0";
  assert.equal(api.stageBegin(0),true);
  assert.equal(S.values.ADAPTIVE_LR,true);assert.equal(S.values.MAX_GRAD_NORM,"1");
  assert.equal(api.stageBegin(1),true);
  assert.equal(S.values.ADAPTIVE_LR,false);assert.equal(S.values.MAX_GRAD_NORM,"0");
  assert.equal(api.stageLaunchValues().ADAPTIVE_LR,true);
})();


(async()=>{
  const S={family:"krea2",state:{kind:"standard"},values:{RESOLUTION_STAGING:true,DATASET_MEGAPIXELS:"1",MAX_TRAIN_EPOCHS:"10",OPTIMIZER_TYPE:"polaris_me",LEARNING_RATE:".02",NETWORK_DIM:"32",NETWORK_ALPHA:"32",BATCH_SIZE:"1",FAMILY_EMA:"0.98 (recommended)",ADAPTIVE_LR:true}};
  const row=(mp,optimizer="polaris_me")=>({mp,epochs:"10",optimizer,lr:".02",args:"",rank:"32",alpha:"32",batch:"1",ema:"0.98 (recommended)",ema_cpu:false,adaptive:true,clip:"1"});
  const original=[row("1"),row(".5","puresoap"),row(".25","puresoap")];
  const run={family:"krea2",running:true,stage:"Training",history_id:"r",values:{...S.values,RESOLUTION_STAGE_PLAN:original},progressive_step:{stage:1,available:[],on_demand:true},progress:{epoch:3,step:120,total_steps:1440,total_epochs:30}};
  S.run=run;
  let calls=[], refreshes=0;
  const api=new Function("S","syncInputs","ctxKind","runKey","jobAlive","paused","$","stageEditorChanged","renderStagePreview","api","pollRun",
    cut("const STAGE_PLAN_KEY=","function stageLegacy(")+cut("// Live stage edits reuse the normal Setup editor.","// ---- the Training tab's Run summary:")+
    "return {stageRows,stageBegin,stageSelected,liveStageFollow,liveStageProgress,liveStageAvailable,tickLiveStageEditor,applyLiveStageEdits,cancelLiveStageEdits};"
  )(S,()=>{},()=>"run",r=>r.history_id,()=>true,()=>false,()=>null,()=>refreshes++,()=>{},async(path,body)=>{calls.push(body);return {ok:true};},()=>{});
  S.liveStageEditor={key:"r",rows:[],active:0,edit:null,pending:false,message:""};
  api.liveStageFollow(run);
  assert.equal(api.stageSelected(),0);
  assert.equal(api.liveStageProgress(original,1),.25);
  assert.equal(api.stageBegin(0),false);
  assert.equal(api.stageBegin(1),true);
  S.values.DATASET_MEGAPIXELS=".75";
  assert.equal(api.stageRows()[1].mp,".75");
  assert.equal(original[1].mp,".5");
  assert.equal(api.stageBegin(2),true);
  S.values.NETWORK_DIM="8";
  assert.equal(api.stageRows()[1].mp,".75");
  assert.equal(api.stageRows()[2].rank,"8");
  await api.applyLiveStageEdits();
  assert.equal(calls.length,1);
  assert.deepEqual(calls[0].rows[0],original[0]);
  assert.equal(calls[0].rows[1].mp,".75");
  assert.equal(calls[0].rows[2].rank,"8");
  api.tickLiveStageEditor(); // stale status cannot unlock a submitted edit
  assert.equal(S.liveStageEditor.pending,true);
  S.run={...run,stage_edit:{id:"new",pending:true}};
  api.tickLiveStageEditor();
  assert.equal(api.stageBegin(1),false);
  S.run={...run,values:{...run.values,RESOLUTION_STAGE_PLAN:calls[0].rows},stage_edit:{id:"new",ok:true}};
  api.tickLiveStageEditor();
  assert.equal(api.stageBegin(1),true);
  S.values.DATASET_MEGAPIXELS=".25";
  S.run={...S.run,progressive_step:{...run.progressive_step,stage:2}};
  api.tickLiveStageEditor();
  assert.equal(api.stageSelected(),1);
  assert.equal(S.values.DATASET_MEGAPIXELS,".75");
  assert.equal(api.stageBegin(1),false);
  assert.equal(api.stageBegin(2),true);
  S.values.NETWORK_DIM="16";
  api.cancelLiveStageEdits();
  assert.equal(api.stageSelected(),1);
  assert.equal(api.stageRows()[2].rank,"8");
  assert.equal(original[1].mp,".5");
  console.log("Live stage Setup: locked current stage, isolated draft, pending acknowledgement, stage boundary, cancel passed.");
})().catch(e=>{console.error(e);process.exitCode=1;});



(()=> {
  const row=(mp,epochs)=>({mp,epochs,optimizer:"polaris_me",lr:".02",args:"",rank:"32",alpha:"32",batch:"1",ema:"0.98",ema_cpu:false,adaptive:true,clip:"1"});
  const original=[row("1","10"),row(".5","10"),row(".25","10")];
  const S={family:"krea2",state:{kind:"standard"},values:{RESOLUTION_STAGING:true},liveStageEditor:{active:1,edit:null,pending:false,rows:original}};
  const api=new Function("S","syncInputs",cut("const STAGE_PLAN_KEY=","function stageLegacy(")+"return {stageRows,stageBegin,stageRemove,liveStageSplitIndex};")(S,()=>{});
  assert.equal(api.stageBegin(3),true);
  assert.deepEqual(api.stageRows().map(r=>r.epochs),["10","10","5","5"]);
  assert.equal(original[2].epochs,"10");
  assert.equal(api.stageRemove(0),false);
  assert.equal(api.stageRemove(3),true);
  assert.deepEqual(api.stageRows().map(r=>r.epochs),["10","10","10"]);
  assert.equal(api.stageRemove(1),true);
  assert.deepEqual(api.stageRows().map(r=>r.epochs),["10","20"]);
  assert.equal(api.stageRemove(1),false);
  S.liveStageEditor.pending=true;
  assert.equal(api.stageBegin(2),false);
  assert.equal(api.stageRemove(1),false);
  S.liveStageEditor.pending=false;S.liveStageEditor.active=2;S.liveStageEditor.edit=null;
  assert.equal(api.stageBegin(2),false);
  console.log("Live stage add/remove: split, transfer, immutable started stages, fixed clock and pending lock passed.");
})();


(()=>{
  const api=new Function(cut("function stageRehearsalMix(","function renderStageRehearsal(")+"return {stageRehearsalMix,stageExpectedMP};")();
  assert.deepEqual(api.stageRehearsalMix(0,false),{rehearsal:0,whole:100,crop:0});
  assert.deepEqual(api.stageRehearsalMix(10,true,50),{rehearsal:10,whole:45,crop:45});
  assert.deepEqual(api.stageRehearsalMix(100,true,50),{rehearsal:100,whole:0,crop:0});
  assert.equal(api.stageRehearsalMix(101,false),null);
  assert.equal(api.stageRehearsalMix("bad",false),null);
  assert.equal(api.stageExpectedMP(.5,1,10),.55);
  assert.equal(api.stageExpectedMP(.25,1,20),.4);
  assert.equal(api.stageExpectedMP(1,1,100),1);
  assert.equal(api.stageExpectedMP(.25,1,100),1);
  console.log("High-res rehearsal: endpoints, crop share and nominal pixel estimates passed.");
})();


(()=>{
  const S={family:"krea2",set:{},values:{STAGE_REINFORCE:"70"}};
  const api=new Function("S",cut("function stageRehearsalEnabled(","function stageLaunchValues(")+"return {stageRehearsalEnabled,stageRehearsalValue};")(S);
  assert.equal(api.stageRehearsalEnabled(),false);
  assert.equal(api.stageRehearsalValue(S.values),0);
  assert.equal(api.stageRehearsalValue(S.values,S.set,true),"70");
  S.set.experimental_high_res_rehearsal="1";
  assert.equal(api.stageRehearsalEnabled(),true);
  assert.equal(api.stageRehearsalValue(S.values),"70");
  S.set.experimental_high_res_rehearsal="0";
  assert.equal(api.stageRehearsalValue(S.values),0);
  assert.equal(S.values.STAGE_REINFORCE,"70");
  console.log("Experimental rehearsal opt-in and recorded run preservation passed.");
})();

(()=>{
  const api=new Function(cut("const TRAINING_STAGE_COLORS=","function lossGraph(")+"return {trainingGraphStages,trainingGraphStageAt,trainingGraphStageText,renderTrainingStageBands};")();
  const rows=[[1,"Stage 1 · 1 MP","polaris_me",32],[101,"Stage 2 · 0.5 MP","muon_me",8],[250,"Stage 3 · 0.25 MP","muon_me",4]];
  assert.deepEqual(api.trainingGraphStages(rows,100),[]);
  const stages=api.trainingGraphStages(rows,200);
  assert.equal(stages.length,2);
  assert.equal(api.trainingGraphStageAt(stages,100).number,1);
  assert.equal(api.trainingGraphStageAt(stages,101).number,2);
  assert.equal(api.trainingGraphStageText(stages[1]),"Stage 2 · 0.5 MP · Rank 8 · muon_me");
  assert.equal(api.trainingGraphStages([[1,"Stage 1 · 1 MP","polaris_me"],[101,"Stage 2 · 0.5 MP","muon_me"]],200)[1].rank,null);
  const mk=(tag,attrs)=>({tag,attrs,children:[],append(...v){this.children.push(...v);}});
  const svg=mk("svg",{});
  api.renderTrainingStageBands(svg,mk,stages,1,200,x=>x,12,100);
  assert.deepEqual(svg.children[0].children.map(n=>[n.tag,n.attrs.x??n.attrs.x1,n.attrs.width??null]),[["rect",1,100],["rect",101,99],["line",101,null]]);
  const clipped=mk("svg",{});
  api.renderTrainingStageBands(clipped,mk,stages,120,200,x=>x,12,100);
  assert.deepEqual(clipped.children[0].children.map(n=>[n.tag,n.attrs.x,n.attrs.width]),[["rect",120,80]]);
  console.log("Actual stage bands, hover metadata, legacy logs and clipping passed.");
})();

(()=>{
  const api=new Function(cut("function valSections(","// each group's mark")+cut("function validationHandoffPairs(","const TRAINING_STAGE_COLORS=")+"return {valSections,valGroupParts,validationHandoffPairs,renderValidationHandoffs};")();
  const val=[[432,9,.151265,[]],[480,10,.151701,[]],[480,10,.151098,[],0,"stage_baseline"],[528,11,.15109,[]]];
  assert.deepEqual(api.valSections(val).map(p=>p.length),[2,2]);
  assert.equal(api.valSections(val,false).length,1);
  assert.equal(api.validationHandoffPairs(val)[0].previous[2],.151701);
  assert.equal(api.validationHandoffPairs([[480,10,.151701,[],1],[480,10,.151098,[],2,"stage_baseline"]])[0].previous,null);
  const groups=[[480,10,[.149514],0],[480,10,[.149069],0,"stage_baseline"]];
  assert.deepEqual(api.valGroupParts(val,groups,0).map(p=>p[0][2]),[.149514,.149069]);
  const mk=(tag,attrs)=>({tag,attrs,children:[],append(...v){this.children.push(...v);}});
  const svg=mk("svg",{});
  api.renderValidationHandoffs(svg,mk,val,x=>x,y=>y);
  assert.deepEqual(svg.children.map(n=>n.tag),["line","path"]);
  console.log("Handoff validation split, groups, marker and snapshot separation passed.");
})();

(()=>{
  const api=new Function(cut("function difficultImageParts(","function splitTrainingGraphs(")+"return {difficultImageParts,difficultImageCoverage};")();
  const rows=[{step:48,epoch:1,stage:1,difficult:{value:1.8}},{step:96,epoch:2,stage:1,difficult:{value:1.6}},
    {step:144,epoch:3,stage:2,difficult:{value:1.7}},{step:192,epoch:4,stage:2,difficult:{value:null}},
    {step:240,epoch:5,stage:2,difficult:{value:1.2}}];
  assert.deepEqual(api.difficultImageParts(rows,"difficult"),[[[48,1.8],[96,1.6]],[[144,1.7]],[[240,1.2]]]);
  assert.equal(api.difficultImageCoverage([{baseline_epoch:2,difficult:{observed:8,total:12},easy:{observed:11,total:12}}]),"Difficult 8/12 · Easy 11/12 observed · Cohorts fixed at e2");
  assert.deepEqual(api.difficultImageParts([],"easy"),[]);
  console.log("Difficult-image chart stage gaps, missing coverage and fixed cohort readout passed.");
})();

// Prepared crop controls must not reuse a previously selected dataset's revision.
(async()=>{
  const S={imageFolder:"A",family:"krea2",prep:{},cap:{}};
  const nodes=new Map(),$=id=>{if(!nodes.has(id))nodes.set(id,{});return nodes.get(id);};
  const requests=[],views=[];
  const api=()=>new Promise(resolve=>requests.push(resolve));
  const a=src.indexOf("async function prepTrainingCropsStatus("),b=src.indexOf("function wirePrep(",a);
  assert.ok(a>=0&&b>a);
  const f=new Function("S","$","api","showTab",src.slice(a,b)+"\nreturn {prepTrainingCropsStatus,prepTrainingCropsReview};")(S,$,api,v=>views.push(v));
  const payload={prepared:true,revision:"r",count:3,folder:"A/crops",settings:{detail:true,rare:true,verify:false,level:4,mp:.5}};
  let p=f.prepTrainingCropsStatus();requests.shift()(payload);await p;
  assert.equal(S.prep.trainingCrops.source,"A");assert.equal($("prepTrainLevel").value,"4");
  p=f.prepTrainingCropsReview();S.imageFolder="B";requests.shift()(payload);await p;
  assert.equal(views.length,0,"A stale review cannot open the prior dataset");
  S.imageFolder="";await f.prepTrainingCropsStatus();
  assert.equal(S.prep.trainingCrops,null);assert.equal($("prepTrainGenerate").disabled,true);
  assert.equal($("prepTrainReview").disabled,true);
  S.imageFolder="B";p=f.prepTrainingCropsStatus();requests.shift()({...payload,folder:"B/crops",settings:{...payload.settings,level:2}});await p;
  assert.equal(S.prep.trainingCrops.source,"B");assert.equal($("prepTrainLevel").value,"2");
  p=f.prepTrainingCropsReview();requests.shift()({...payload,folder:"B/crops"});await p;
  assert.deepEqual(views,["captions"]);assert.equal(S.cap.preparedCrops.source,"B");
})().catch(e=>{console.error(e);process.exitCode=1;});
