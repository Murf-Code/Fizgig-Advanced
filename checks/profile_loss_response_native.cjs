"use strict";
// Independent native-allocator control: no app, SVG, preview, or Playwright
// response fulfillment. Identical real HTTP bytes across consumption modes.
const assert=require("node:assert/strict");
const http=require("node:http");
const fs=require("node:fs");
const {chromium}=require("playwright");
const {summarize,isMemoryTraceEvent}=require("./renderer_memory_trace.cjs");
const mode=process.env.FIZGIG_RESPONSE_MODE||"json";
const capture = require("./bounded_playwright_capture.cjs").boundPlaywrightCapture();
const output=process.env.FIZGIG_STRESS_OUTPUT||"response-native.json";
assert.ok(["bytes","text","json","local-parse","discard-stream"].includes(mode));
const pts=Array.from({length:4000},(_,i)=>[i+1,Math.ceil((i+1)/100),
  .25+.1*Math.exp(-(i+1)/2000)+.015*Math.sin((i+1)/23),i%20===0?.00045*(1-i/8000):null]);
const payload=Buffer.from(JSON.stringify({points:pts,running_avg:pts.map(p=>[p[0],.25+.1*Math.exp(-p[0]/2000)]),
  epochs:Array.from({length:40},(_,i)=>[i+1,i*100+1]),val:[],epoch_mean:[]}));
let requests=0;
const server=http.createServer((req,res)=>{
  const loss=req.url==="/loss";
  const body=loss?payload:Buffer.from("<!doctype html><title>Loss response control</title><body>Native allocator control</body>");
  if(loss)requests++;
  res.writeHead(200,{"Content-Type":loss?"application/json":"text/html","Cache-Control":"no-store","Content-Length":body.length});
  res.end(body);
});
const MiB=n=>Math.round(n/1048576*100)/100;
function osMemory(pid){
  const content=fs.readFileSync("/proc/"+pid+"/smaps_rollup","utf8");
  const get=k=>{const match=content.match(new RegExp("^"+k+":\\s+(\\d+)\\s+kB","m"));return match?Number(match[1])*1024:null;};
  const clean=get("Private_Clean"),dirty=get("Private_Dirty");
  return {pids:[pid],rssMiB:MiB(get("Rss")),privateMiB:clean===null||dirty===null?null:MiB(clean+dirty),
    pssMiB:MiB(get("Pss")),anonymousMiB:MiB(get("Anonymous"))};
}
async function main(){
  await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
  let browser,bc,tracing=false,completion=null,traceDone;
  const samples=[],events=[],result={mode,networkCapture:capture.evidence,payloadBytes:payload.length,cycles:4,iterationsPerCycle:180,samples};
  try{
    // Full Chromium rather than the separate headless shell; allocator
    // instrumentation is build-dependent. Keep GPU disabled for this control.
    browser=await chromium.launch({channel:"chromium",headless:true,args:["--disable-gpu","--disable-features=SpareRendererForSitePerProcess,SpareRendererForSitePerProcessOnDesktop"]});
    result.browser=browser.version();
    const page=await browser.newPage();
    await page.goto("http://127.0.0.1:"+server.address().port+"/");
    capture.verify();
    const cdp=await page.context().newCDPSession(page);
    bc=await browser.newBrowserCDPSession();
    bc.on("Tracing.dataCollected",e=>events.push(...(e.value||[]).filter(isMemoryTraceEvent)));
    bc.on("Tracing.tracingComplete",e=>traceDone?.(e));
    await bc.send("Tracing.start",{categories:"-*,disabled-by-default-memory-infra",transferMode:"ReportEvents"});
    tracing=true;
    try{await cdp.send("Memory.startSampling",{samplingInterval:32768});}catch(e){result.samplingError=e.message;}
    if(mode==="local-parse")await page.evaluate(async()=>{window.fixture=await (await fetch("/loss")).text();});
    const snapshot=async phase=>{
      await cdp.send("HeapProfiler.collectGarbage");
      const info=await bc.send("SystemInfo.getProcessInfo");
      const renderers=info.processInfo.filter(p=>p.type.toLowerCase()==="renderer");
      // Full Chromium can have a spare renderer. Identify the page renderer
      // from the trace by disabling spare process creation at launch below,
      // or fail explicitly rather than mixing unrelated processes.
      assert.equal(renderers.length,1,"ambiguous renderer identity");
      const renderer=osMemory(renderers[0].id);
      const browserPids=info.processInfo.filter(p=>p.type.toLowerCase()==="browser").map(p=>p.id);
      const heap=await cdp.send("Runtime.getHeapUsage");
      const memoryDump=await bc.send("Tracing.requestMemoryDump",{deterministic:false,levelOfDetail:"detailed"});
      let native=null;
      try{const {profile}=await cdp.send("Memory.getSamplingProfile");native={samples:profile.samples.length,totalMiB:MiB(profile.samples.reduce((n,x)=>n+x.total,0))};}catch(e){native={error:e.message};}
      const row={phase,tick:requests,processes:{renderer,browser:{pids:browserPids}},heapMiB:MiB(heap.usedSize),memoryDump,native};
      samples.push(row);console.log("RESPONSE MEMORY",JSON.stringify(row));
    };
    await snapshot("initial");
    for(let i=0;i<4;i++){
      const count=await page.evaluate(async ({mode,n})=>{
        for(let j=0;j<n;j++){
          if(mode==="local-parse"){if(JSON.parse(window.fixture).points.length!==4000)throw Error("bad parse");continue;}
          const r=await fetch("/loss",{cache:"no-store"});
          if(!r.ok)throw Error("bad response");
          if(mode==="discard-stream"){
            const reader=r.body.getReader();let count=0;
            try{while(true){const p=await reader.read();if(p.done)break;count+=p.value.byteLength;}}finally{reader.releaseLock();}
            if(!count)throw Error("empty body");
          }else if(mode==="bytes"){if(!(await r.arrayBuffer()).byteLength)throw Error("empty bytes");}
          else if(mode==="text"){if(!(await r.text()).length)throw Error("empty text");}
          else if((await r.json()).points.length!==4000)throw Error("bad JSON");
        }return n;
      },{mode,n:180});
      assert.equal(count,180);
      await snapshot("cycle-"+(i+1));
    }
    capture.verify();
    assert.equal(requests,mode==="local-parse"?1:720);
    await page.waitForTimeout(60000);
    await snapshot("quiet");
    assert.ok(samples.every(s=>s.processes.renderer.pids[0]===samples[0].processes.renderer.pids[0]),"renderer restarted");
  }finally{
    if(tracing){
      let timer;
      try{const done=new Promise(resolve=>traceDone=resolve);await bc.send("Tracing.end");
        completion=await Promise.race([done,new Promise((_,reject)=>timer=setTimeout(()=>reject(Error("trace completion timeout")),15000))]);
      }catch(e){result.traceError=e.message;}finally{clearTimeout(timer);}
    }
    result.requests=requests;result.traceCompletion=completion;
    result.attribution=summarize(events,samples);
    console.log("NETWORK CAPTURE",JSON.stringify(capture.evidence));
    fs.writeFileSync(output,JSON.stringify(result,null,2));
    fs.writeFileSync(output+".memory-trace.json",JSON.stringify({traceEvents:events}));
    console.log("RESPONSE ATTRIBUTION",JSON.stringify({mode,matched:result.attribution.matchedSamples,samples:samples.length,traceDataLost:completion?.dataLossOccurred,unmatched:result.attribution.unmatched,
      roots:result.attribution.rows.map(r=>({phase:r.phase,roots:r.roots}))}));
    await browser?.close();server.close();
  }
  assert.ok(completion&&!completion.dataLossOccurred&&result.attribution.matchedSamples===samples.length,
    "native allocator attribution missing or incomplete; inspect raw trace");
}
main().catch(e=>{console.error(e);server.close();process.exitCode=1;});
