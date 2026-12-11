// Reconstructed, deterministic renderer resource workload. It uses the real UI
// and HTTP server but a simulated trainer, no CUDA, and no native compositor.
// Run against identical baseline/candidate servers in fresh browser processes.
// Never interpret RSS alone as a leak, or call this the original audit harness.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { chromium } = require("playwright");
const crypto = require("node:crypto");
const path = require("node:path");

const url = process.env.FIZGIG_STRESS_URL || "http://127.0.0.1:18947/";
const capture = require("./bounded_playwright_capture.cjs").boundPlaywrightCapture();
const output = process.env.FIZGIG_STRESS_OUTPUT || "renderer-profile.json";
const variant = process.env.FIZGIG_STRESS_VARIANT || "rotating";
const ticks = Number(process.env.FIZGIG_STRESS_TICKS || 721);
const quietSeconds = Number(process.env.FIZGIG_STRESS_QUIET || 60);
// Optional bounded steady-state workload: warm up for 721 ticks, then
// repeat a finite 720-tick set of loss/preview inputs at constant size.
// Leave the original matched profile unchanged unless explicitly selected.
const steady = process.env.FIZGIG_STRESS_STEADY === "1";
const warmTicks = 721, cycleTicks = 720;
assert.ok(["rotating","fixed","graph-only","preview-only","graph-no-log","log-only","graph-fixed-payload"].includes(variant));
assert.ok(Number.isInteger(ticks) && ticks >= 10 && ticks <= 10000);
assert.ok(Number.isFinite(quietSeconds) && quietSeconds >= 0 && quietSeconds <= 600);
if(steady)assert.ok(ticks >= warmTicks+3*cycleTicks && (ticks-warmTicks)%cycleTicks===0,
  "steady test requires at least three complete cycles after warmup");
const withGraph = !["preview-only","log-only"].includes(variant);
const fixedLossPayload = variant === "graph-fixed-payload";
const withPreview = !["graph-only","graph-no-log","log-only","graph-fixed-payload"].includes(variant);
const withLog = process.env.FIZGIG_STRESS_DISABLE_LOG!=="1" && !["graph-no-log","graph-fixed-payload"].includes(variant);
const runName = "renderer-profile-fixture";
const folder = "/tmp/fizgig-renderer-profile";
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAY0lEQVR4nO3PQQ3AIADAQEANElGHtongcVnSU9DOs+/4s6UDXjWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgfTlQAd69vSEoAAAAAElFTkSuQmCC", "base64");
// Opt-in realistic preview fixture: identical finite image set for both
// revisions. The original 64px workload is unchanged when unset.
const previewDir=process.env.FIZGIG_STRESS_PREVIEW_DIR;
const previewSize=previewDir?Number(process.env.FIZGIG_STRESS_PREVIEW_SIZE||1024):64;
assert.ok([64,1024].includes(previewSize));
const previewImages=previewDir?fs.readdirSync(previewDir).filter(n=>n.endsWith(".png")).sort().map(n=>fs.readFileSync(path.join(previewDir,n))):[];
if(previewDir)assert.ok(previewImages.length>=12,"missing realistic preview fixture");
const fullBrowser=process.env.FIZGIG_STRESS_FULL_BROWSER==="1";
const MiB = n => Math.round(n / 1048576 * 100) / 100;
let tick = 0;
const counts = {loss:0,samples:0,checkpoints:0,media:0,logLines:0};
const memoryTraceCategory = "disabled-by-default-memory-infra";
const errors = [];
const samples = [];
const measurements = {variant,ticks,quietSeconds,steady,warmTicks:steady?warmTicks:null,cycleTicks:steady?cycleTicks:null,counts,errors,samples,
  networkCapture:capture.evidence,previewSize,previewFixtureImages:previewImages.length,fullBrowser,withLog,withGraph,withPreview,
  scope:"reconstructed synthetic browser workload; not original Chromium 158 test, not native Linux or CUDA; Playwright routing disables HTTP cache"};

function lossPayload(i) {
  const n = 2400 + Math.floor(1600 * Math.min(i,(steady?warmTicks:ticks)-1) / ((steady?warmTicks:ticks)-1));
  const step0 = (steady&&i>=warmTicks?warmTicks+(i-warmTicks)%cycleTicks:i) * 5;
  const points = Array.from({length:n}, (_,j) => {
    const s = step0+j+1, e = Math.ceil(s/100);
    return [s,e,.25+.1*Math.exp(-s/2000)+.015*Math.sin(s/23),j%20===0?.00045*(1-j/(n*2)):null];
  });
  const epochs = [], epoch_mean = [], val = [], val_groups = [];
  let e = -1;
  for (let j=0; j<points.length; j++) {
    const p=points[j];
    if(p[1]!==e){e=p[1];epochs.push([e,p[0]]);}
    if(j===points.length-1 || points[j+1][1]!==e) {
      const v=.22+.08*Math.exp(-p[0]/2000)+.006*Math.cos(e/7);
      epoch_mean.push([p[0],e,p[2]]);
      val.push([p[0],e,v,[v-.01,v+.01,v,v]]);
      val_groups.push([p[0],e,[v-.01,v+.01],0]);
    }
  }
  return {points,epochs,steps:step0+n,stride:1,epoch_mean,
    running_avg:points.map(p=>[p[0],.25+.1*Math.exp(-p[0]/2000)]),
    val,val_groups,stop:null,polora:[]};
}
function previews(i) {
  const inputTick = steady&&i>=warmTicks?warmTicks+(i-warmTicks)%cycleTicks:i;
  const newest = variant==="fixed" ? 24 : 24+Math.floor(inputTick/3);
  const items=[];
  for(let e=newest;e>newest-12;e--) for(let j=0;j<3;j++) {
    const name=runName+"-e"+e+"-"+j+".png";
    items.push({run:runName,name,path:folder+"/sample/"+name,time:100000+e,
      epoch:e,idx:j,starred:false,size:[previewSize,previewSize]});
  }
  return {items,runs:[runName],prompts:["Fixture A","Fixture B","Fixture C"],
    epoch_prompts:{},loras:{},preview_labels:{}};
}
function linuxMemory(pid) {
  const fields={rss:null,pss:null,private:null};
  try {
    const txt=fs.readFileSync("/proc/"+pid+"/smaps_rollup","utf8");
    const get=k=>{const match=txt.match(new RegExp("^"+k+":\\s+(\\d+)\\s+kB","m"));return match?Number(match[1])*1024:null;};
    fields.rss=get("Rss");fields.pss=get("Pss");
    const a=get("Private_Clean"),b=get("Private_Dirty");
    if(a!==null&&b!==null)fields.private=a+b;
  } catch (_) {}
  if(fields.rss===null)try {
    const m=fs.readFileSync("/proc/"+pid+"/status","utf8").match(/^VmRSS:\s+(\d+)\s+kB/m);
    if(m)fields.rss=Number(m[1])*1024;
  }catch(_){}
  return fields;
}
function summarizeProcesses(info) {
  const groups={};
  for(const p of info) {
    const group=String(p.type).toLowerCase(), mem=linuxMemory(p.id);
    (groups[group] ||= []).push({pid:p.id,...mem});
  }
  return Object.fromEntries(Object.entries(groups).map(([type,ps])=>[type,{
    count:ps.length,pids:ps.map(p=>p.pid),
    ...Object.fromEntries(["rss","pss","private"].map(k=>[k+"MiB",
      ps.every(p=>p[k]!==null)?MiB(ps.reduce((a,p)=>a+p[k],0)):null]))
  }]));
}

async function main(){
  const browser=await chromium.launch({headless:true,...(fullBrowser?{channel:"chromium"}:{}),args:["--disable-gpu",...(fullBrowser?["--disable-features=SpareRendererForSitePerProcess,SpareRendererForSitePerProcessOnDesktop"]:[])]});
  measurements.browser=browser.version();
  const page=await browser.newPage({viewport:{width:1440,height:1000},reducedMotion:"reduce"});
  page.on("pageerror",e=>{const entry={tick,message:e.message,stack:e.stack};errors.push(entry);console.error("PROFILE PAGE EXCEPTION",JSON.stringify(entry));});
  const cdp=await page.context().newCDPSession(page), browserCDP=await browser.newBrowserCDPSession();
  let nativeSampling=false, tracing=false;
  const dumpEvents=[];
  const {summarize,isMemoryTraceEvent}=require("./renderer_memory_trace.cjs");
  let traceDone;
  browserCDP.on("Tracing.dataCollected",event=>{
    for(const entry of event.value||[]) {
      if(isMemoryTraceEvent(entry) || entry.cat===memoryTraceCategory || entry.ph==="M") dumpEvents.push(entry);
    }
  });
  browserCDP.on("Tracing.tracingComplete",event=>traceDone?.(event));
  try {
    // No wall-clock polling: the driver below supplies deterministic work.
    // Keep animation and other timers; suppress only the boot's run/stats and
    // scheduled preview/checkpoint intervals. This is a test-only injection.
    await page.addInitScript(()=>{
      const set=window.setInterval.bind(window);
      window.setInterval=(fn,ms,...args)=>[2000,15000].includes(ms)?0:set(fn,ms,...args);
      const real=window.EventSource;
      window.EventSource=class extends EventTarget{
        constructor(url,options){
          super();if(!String(url).startsWith("/api/log?"))return new real(url,options);
          window.profileLogSource=this;
        }
        close(){}
      };
    });
    await page.route("**/api/run",async route=>{
      const response=await route.fetch();
      const run=await response.json();
      await route.fulfill({response,json:{...run,state:"running",running:true,stage:"Training",
        lora:runName,family:"klein",history_id:null,started_at:1,output_dir:folder,values:{LORA_NAME:runName},
        progress:{step:2400+tick,total_steps:100000,percent:100*(2400+tick)/100000,epoch:Math.floor(tick/100)+1,total_epochs:100}}});
    });
    // Isolation arm: serve a full-sized, identical response at boot and on
    // every refresh. Normal UI dedup should skip all repeated SVG rebuilds.
    const fixedLoss = fixedLossPayload ? lossPayload(Math.min(ticks, warmTicks)-1) : null;
    await page.route("**/api/runs/loss?*",r=>{counts.loss++;return r.fulfill({json:fixedLoss||lossPayload(tick)});});
    await page.route("**/api/samples?*",r=>{
      counts.samples++;
      return r.fulfill({json:!withPreview?{items:[],runs:[runName],prompts:[]}:previews(tick)});
    });
    await page.route("**/api/checkpoints?*",r=>{counts.checkpoints++;return r.fulfill({json:{items:[]}});});
    await page.route("**/api/media?*",r=>{
      counts.media++;
      const body=previewImages.length?previewImages[crypto.createHash("sha256").update(r.request().url()).digest().readUInt32LE(0)%previewImages.length]:png;
      return r.fulfill({body,contentType:"image/png",headers:{"Cache-Control":"public,max-age=3600"}});
    });
    await page.route("**/api/stats",r=>r.fulfill({json:{device_name:"Fixture GPU",util:85,temp:71,
      vram:[22*2**30,24*2**30],ram:[24*2**30,64*2**30],jobs:[]}}));
    await page.goto(url);
    capture.verify();
    await page.waitForSelector("#bootCover.done",{state:"attached",timeout:30000});
    await page.waitForFunction(name=>S.run?.lora===name,runName,{timeout:15000});
    await page.evaluate(()=>{
      showTab("training");trainingLeaf("training",{restore:false});
      document.getElementById("trainingLeafEdge").blur();
      window.profileLogIndex=0;
      window.profileHidden=false;
      Object.defineProperty(document,"hidden",{configurable:true,get:()=>window.profileHidden});
      Object.defineProperty(document,"visibilityState",{configurable:true,get:()=>window.profileHidden?"hidden":"visible"});
      // Stop UI focus/hover from pinning an old graph.
      document.activeElement?.blur();
    });
    await page.mouse.move(1,1);
    await page.waitForFunction(()=>!S.lossRequest && !!S.trainingLossData,{timeout:15000});
    try {await cdp.send("Memory.startSampling",{samplingInterval:65536});nativeSampling=true;}
    catch(e){measurements.nativeSamplingUnavailable=e.message;}
    // Native heap sampling can be empty on Chromium builds/allocators that do
    // not expose sampled stacks. Detailed memory-infra dumps are independent
    // allocator evidence; retain raw per-process dumps for offline attribution.
    try {
      await browserCDP.send("Tracing.start",{
        ...(fullBrowser?{categories:"-*,"+memoryTraceCategory}:{traceConfig:{
          includedCategories:[memoryTraceCategory],
          excludedCategories:["*"],
          recordMode:"recordUntilFull",
          traceBufferSizeInKb:32768,
          // No scheduled dumps; the explicit snapshot calls below sample
          // identical workload phases in both comparison arms.
          memoryDumpConfig:{allowed_dump_modes:["detailed"],triggers:[]},
        }}),
        transferMode:"ReportEvents",
      });
      tracing=true;
    } catch(e){measurements.memoryTracingUnavailable=e.message;}
    const snapshot=async phase=>{
      await cdp.send("HeapProfiler.collectGarbage");
      const [dom,heap,procs,ui]=await Promise.all([
        cdp.send("Memory.getDOMCounters"),cdp.send("Runtime.getHeapUsage"),
        browserCDP.send("SystemInfo.getProcessInfo"),page.evaluate(size=>({
          graphCount:S.runtimeGraphPerf?.count||0,graphMeanMs:S.runtimeGraphPerf?.count?S.runtimeGraphPerf.total/S.runtimeGraphPerf.count:0,
          graphMaxMs:S.runtimeGraphPerf?.max||0,logChars:document.getElementById("console")?.textContent.length||0,
          graphSvgs:document.querySelectorAll("#runLoss svg").length,
          graphShapeChars:[...document.querySelectorAll("#runLoss svg polyline,#runLoss svg path")]
            .reduce((n,node)=>n+(node.getAttribute("points")||node.getAttribute("d")||"").length,0),
          images:document.images.length,loadedImages:[...document.images].filter(x=>x.complete&&x.naturalWidth).length,
          loadedPreviews:[...document.querySelectorAll("#gallery img,#trainingLatestPreviews img")].filter(x=>x.complete&&x.naturalWidth===size&&x.naturalHeight===size).length,
          decodedPixelEstimate:[...document.images].reduce((n,x)=>n+x.naturalWidth*x.naturalHeight*4,0)
        }),previewSize)
      ]);
      let native=null;
      if(nativeSampling)try{
        const {profile}=await cdp.send("Memory.getSamplingProfile");
        native={samples:profile.samples.length,totalMiB:MiB(profile.samples.reduce((n,x)=>n+x.total,0)),usable:profile.samples.length>0};
        if(!native.usable) native.note="No sampled allocations; not evidence of zero native usage";
      }catch(e){native={unavailable:e.message};}
      let memoryDump=null;
      if(tracing)try{memoryDump=await browserCDP.send("Tracing.requestMemoryDump",{deterministic:false,levelOfDetail:"detailed"});}
      catch(e){memoryDump={success:false,error:e.message};}
      const row={phase,tick,memoryDump,heapMiB:MiB(heap.usedSize),heapCapacityMiB:MiB(heap.totalSize),dom,ui,
        processes:summarizeProcesses(procs.processInfo),native,counts:{...counts}};
      samples.push(row);console.log(JSON.stringify(row));
    };
    await snapshot("initial");
    const started=Date.now();
    // 721 ticks and 40 log records each correspond to the audit's 28,840
    // records. We measure actual requests and renders rather than forcing a
    // particular count; tab transitions and the candidate's skip logic differ.
    for(tick=0;tick<ticks;tick++){
      const galleryVisit=withPreview && tick%12===6;
      const hidden=tick%60===59;
      counts.logLines += await page.evaluate(async ({i,galleryVisit,hidden,withGraph,withPreview,withLog})=>{
        window.profileHidden=hidden;
        if(galleryVisit){
          showTab("samples");
          S.galleryView=(Math.floor(i/12)%2)?"grid":"list";
          await loadGallery();
          showTab("training");
          trainingLeaf("training",{restore:false});
        }
        if(i%6===0 && withPreview){
          const host=document.getElementById("trainingMonitorSecondary");
          if(host.dataset.openDetail!=="trainingPreviewsDetail")trainingMonitorSelect(host,"trainingPreviewsDetail");
          await loadTrainingLatestPreviews();
        }
        // Explicit refresh, including hidden calls to exercise skip behavior.
        if(withGraph){
          S.lossAt=0;await runLossTick(true);
        }
        const source=window.profileLogSource;
        let accepted=0;
        if(withLog && typeof source?.onmessage==="function")for(let j=0;j<40;j++){
          const id=++window.profileLogIndex;
          source.onmessage({lastEventId:String(id),
            data:JSON.stringify("step "+id+" loss="+(.2+.01*Math.sin(j)).toFixed(6)+" fixture training update\n")});
          // S.logSince belongs to the production subscriber, not the fixture.
          if(S.logSince===id)accepted++;
        }
        window.profileHidden=false;
        return accepted;
      },{i:tick,galleryVisit,hidden,withGraph,withPreview,withLog});
      if(tick%6===0)await page.waitForTimeout(55);
      if(steady && tick+1>=warmTicks && (tick+1-warmTicks)%cycleTicks===0){
        await snapshot(tick+1===warmTicks?"warmup-end":"steady-cycle-end");
      } else if([30,90,180,360].includes(tick+1) || tick+1===ticks)await snapshot("workload");
    }
    measurements.workloadWallSeconds=(Date.now()-started)/1000;
    assert.equal(counts.logLines,withLog?40*ticks:0,"fixture log entries were not accepted by the app");
    if(withLog){
      // Receipt and rendering are separate: the app batches rendering and
      // trims old text. Require the final fixture entry, not every old line.
      await page.waitForFunction(id=>document.getElementById("console")?.textContent
        .includes("step "+id+" loss="),40*ticks,{timeout:5000});
    }
    if(steady){
      const endpoints=samples.filter(s=>s.phase==="warmup-end"||s.phase==="steady-cycle-end");
      const renderers=endpoints.map(s=>s.processes.renderer);
      const sameRenderer=renderers.every(r=>r?.count===1 && r.pids[0]===renderers[0]?.pids[0]);
      const deltas={};
      for(const key of ["rssMiB","pssMiB","privateMiB"]){
        const values=renderers.map(r=>r?.[key]);
        deltas[key]=values.every(Number.isFinite)?values.slice(1).map((v,i)=>Math.round((v-values[i])*100)/100):null;
      }
      measurements.steadyState={sameRenderer,cycleDeltasMiB:deltas,
        heapDeltasMiB:endpoints.slice(1).map((s,i)=>Math.round((s.heapMiB-endpoints[i].heapMiB)*100)/100),
        note:"Compare all cycle endpoints and native dumps; a single quiet period or a successful test is not proof of stability."};
      console.log("STEADY STATE",JSON.stringify(measurements.steadyState));
      assert.ok(sameRenderer,"renderer changed during steady-state measurement");
      assert.ok(deltas.rssMiB&&deltas.privateMiB,"missing renderer memory measurements");
      assert.ok(endpoints.length>=4,"missing steady-state cycle measurements");
    }
    await page.waitForTimeout(150);
    await snapshot("quiet-start");
    if(quietSeconds>0){await wait(quietSeconds*1000);await snapshot("quiet-end");}
    // Test-only teardown: isolate retained page objects from allocations
    // that remain after view DOM and observer disposal. No production change.
    await page.evaluate(()=>{
      const host=document.getElementById("runLoss");
      host?.firstElementChild?._disposeLoss?.();host?.replaceChildren();
      const gallery=document.getElementById("gallery");
      if(gallery)clearPreviewGallery(gallery);
      document.getElementById("trainingLatestPreviews")?.replaceChildren();
      S.trainingLossData=null;S.gal=null;
      if(host){host._lossData=null;host._lossSignature=null;}
      showTab("start");
    });
    await wait(2000);await snapshot("disposed");
    if(withGraph){
      assert.ok(counts.loss>0,"no real loss polling exercised");
      assert.ok(samples.some(s=>s.ui.graphCount>0),"no real graphs rendered");
    }
    if(fixedLossPayload){
      assert.ok(counts.loss >= ticks-Math.ceil(ticks/60),"fixed payload arm did not exercise repeated loss responses");
      assert.ok(samples.every(s=>s.ui.graphCount<=3),"fixed payload arm repeatedly rebuilt the graph");
    }
    if(withPreview){
      assert.ok(counts.samples>0,"no previews exercised");
      assert.ok(samples.some(s=>s.ui.loadedPreviews>0),"fixture previews were not decoded");
    }
    capture.verify();
    assert.equal(errors.length,0,"page exceptions during workload: "+JSON.stringify(errors.slice(0,8)));
  } finally {
    if(nativeSampling)await cdp.send("Memory.stopSampling").catch(()=>{});
    let traceCompletion=null;
    if(tracing){
      let timer;
      try{
        const completed=new Promise(resolve=>{traceDone=resolve;});
        await browserCDP.send("Tracing.end");
        traceCompletion=await Promise.race([completed,new Promise((_,reject)=>{timer=setTimeout(()=>reject(new Error("trace completion timed out")),15000);})]);
      }catch(e){measurements.memoryTracingError=e.message;}finally{clearTimeout(timer);}
      fs.writeFileSync(output+".memory-trace.json",JSON.stringify({traceEvents:dumpEvents}));
    }
    const rendererPids=new Set(samples.flatMap(s=>s.processes.renderer?.pids||[]));
    const rendererAllocators=dumpEvents.filter(e=>rendererPids.has(e.pid)&&Object.keys(e.args?.dumps?.allocators||{}).length);
    measurements.memoryDumpEvents=dumpEvents.filter(e=>e.args?.dumps).length;
    measurements.memoryTrace={
      requested:samples.filter(s=>s.memoryDump!==null).length,
      accepted:samples.filter(s=>s.memoryDump?.success===true).length,
      traceCompleted:traceCompletion!==null,
      traceDataLost:traceCompletion?.dataLossOccurred??null,
      rendererAllocatorEvents:rendererAllocators.length,
      rendererAllocatorPids:[...new Set(rendererAllocators.map(e=>e.pid))],
      status:!tracing?"unavailable":!traceCompletion||traceCompletion.dataLossOccurred?"incomplete":
        rendererAllocators.length?"renderer_allocator_data_present":"no_renderer_allocator_data",
    };
    console.log("MEMORY TRACE",JSON.stringify(measurements.memoryTrace));
    if(fullBrowser){
      measurements.allocatorAttribution=summarize(dumpEvents,samples);
      console.log("ALLOCATOR ATTRIBUTION",JSON.stringify({
        matched:measurements.allocatorAttribution.matchedSamples,samples:samples.length,
        unmatched:measurements.allocatorAttribution.unmatched,roots:measurements.allocatorAttribution.rows.map(r=>({phase:r.phase,tick:r.tick,roots:r.roots}))
      }));
    }
    console.log("NETWORK CAPTURE",JSON.stringify(capture.evidence));
    fs.writeFileSync(output,JSON.stringify(measurements,null,2)+"\n");
    await browser.close();
  }
  if(fullBrowser)assert.ok(measurements.memoryTrace.traceCompleted&&!measurements.memoryTrace.traceDataLost&&
    measurements.allocatorAttribution?.matchedSamples===samples.length,
    "full-browser allocator attribution missing or incomplete");
}
main().catch(e=>{console.error(e);process.exitCode=1;});
