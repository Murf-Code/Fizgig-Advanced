"use strict";
// No Playwright automation session, no CDP Network.enable, no memory
// sampling/tracing, no forced GC. Chromium visits a real localhost page;
// /proc is sampled externally when the page reports its workload phase.
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const http=require("node:http");
const {spawn,execFileSync}=require("node:child_process");
const {chromium}=require("playwright"); // executable discovery only
const mode=process.env.FIZGIG_RESPONSE_MODE||"json";
const output=process.env.FIZGIG_STRESS_OUTPUT||"response-uninstrumented.json";
assert.ok(["bytes","text","json","local-parse","discard-stream","conditional"].includes(mode));
const pts=Array.from({length:4000},(_,i)=>[i+1,Math.ceil((i+1)/100),
  .25+.1*Math.exp(-(i+1)/2000)+.015*Math.sin((i+1)/23),i%20===0?.00045*(1-i/8000):null]);
const payload=Buffer.from(JSON.stringify({points:pts,running_avg:pts.map(p=>[p[0],.25+.1*Math.exp(-p[0]/2000)]),
  epochs:Array.from({length:40},(_,i)=>[i+1,i*100+1]),val:[],epoch_mean:[]}));
const token="fixture-revision";
const ack=Buffer.from(JSON.stringify({unchanged:true,revision:token}));
const samples=[];
let requests=0,fullResponses=0,responseBytes=0,browser,done;
const completion=new Promise(resolve=>done=resolve);
const page=Buffer.from(`<!doctype html><title>Uninstrumented response control</title><body>
<script>
(async()=>{
  const mode=${JSON.stringify(mode)};
  const report=async phase=>{const r=await fetch("/phase?name="+phase,{method:"POST"});if(!r.ok)throw Error("snapshot failed");};
  let local,revision="";
  if(mode==="local-parse")local=await (await fetch("/loss",{cache:"no-store"})).text();
  await report("initial");
  for(let cycle=1;cycle<=4;cycle++){
    for(let j=0;j<180;j++){
      if(mode==="local-parse"){if(JSON.parse(local).points.length!==4000)throw Error("bad local parse");continue;}
      const r=await fetch("/loss"+(mode==="conditional"&&revision?"?revision="+revision:""),{cache:"no-store"});
      if(!r.ok)throw Error("bad response");
      if(mode==="discard-stream"){
        const reader=r.body.getReader();let n=0;
        try{while(true){const p=await reader.read();if(p.done)break;n+=p.value.byteLength;}}finally{reader.releaseLock();}
        if(!n)throw Error("empty stream");
      }else if(mode==="bytes"){if(!(await r.arrayBuffer()).byteLength)throw Error("empty bytes");}
      else if(mode==="text"){if(!(await r.text()).length)throw Error("empty text");}
      else {
        const data=await r.json();
        if(mode==="conditional"&&revision){if(!data.unchanged||data.revision!==revision)throw Error("bad revision");}
        else {if(data.points.length!==4000)throw Error("bad JSON");if(mode==="conditional")revision=r.headers.get("X-Fixture-Revision");}
      }
    }
    await report("cycle-"+cycle);
  }
  await new Promise(resolve=>setTimeout(resolve,60000));
  await report("quiet");
  await fetch("/done",{method:"POST"});
})().catch(e=>fetch("/error",{method:"POST",body:String(e)}));
</script></body>`);
function memory(pid){
  const content=fs.readFileSync("/proc/"+pid+"/smaps_rollup","utf8");
  const get=k=>{const m=content.match(new RegExp("^"+k+":\\s+(\\d+)\\s+kB","m"));return m?Number(m[1])/1024:null;};
  const clean=get("Private_Clean"),dirty=get("Private_Dirty");
  return {rssMiB:get("Rss"),pssMiB:get("Pss"),privateMiB:clean===null||dirty===null?null:clean+dirty,anonymousMiB:get("Anonymous")};
}
function renderer(){
  const table=execFileSync("ps",["-eo","pid=,ppid=,args="],{encoding:"utf8"}).trim().split("\n")
    .map(line=>line.trim().match(/^(\d+)\s+(\d+)\s+(.*)$/)).filter(Boolean)
    .map(m=>({pid:Number(m[1]),parent:Number(m[2]),args:m[3]}));
  const owned=new Set([browser.pid]);
  for(let changed=true;changed;){changed=false;for(const p of table)if(owned.has(p.parent)&&!owned.has(p.pid)){owned.add(p.pid);changed=true;}}
  const list=table.filter(p=>owned.has(p.pid)&&/(?:^|\s)--type=renderer(?:\s|$)/.test(p.args));
  assert.equal(list.length,1,"ambiguous standalone renderer identity");
  return {pids:[list[0].pid],...memory(list[0].pid)};
}
const server=http.createServer((req,res)=>{
  const u=new URL(req.url,"http://127.0.0.1");
  function send(body,type="text/plain",headers={}){
    res.writeHead(200,{"Content-Type":type,"Cache-Control":"no-store","Content-Length":body.length,...headers});res.end(body);
  }
  try{
    if(u.pathname==="/loss"){
      requests++;
      const unchanged=mode==="conditional"&&u.searchParams.get("revision")===token;
      const body=unchanged?ack:payload;
      if(!unchanged)fullResponses++;
      responseBytes+=body.length;
      return send(body,"application/json",{"X-Fixture-Revision":token});
    }
    if(u.pathname==="/phase"){
      const phase=u.searchParams.get("name");
      const expected=["initial","cycle-1","cycle-2","cycle-3","cycle-4","quiet"][samples.length];
      assert.equal(phase,expected);
      const row={phase,requests,fullResponses,responseBytes,processes:{renderer:renderer()}};
      samples.push(row);console.log("UNINSTRUMENTED MEMORY",JSON.stringify(row));return send(Buffer.from("ok"));
    }
    if(u.pathname==="/done"){send(Buffer.from("ok"));done(null);return;}
    if(u.pathname==="/error"){let s="";req.on("data",d=>s+=d);req.on("end",()=>{send(Buffer.from("ok"));done(Error(s));});return;}
    return send(page,"text/html");
  }catch(e){res.writeHead(500);res.end();done(e);}
});
async function main(){
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"fizgig-no-cdp-"));
  let timer;
  try{
    await new Promise(resolve=>server.listen(0,"127.0.0.1",resolve));
    const executable=chromium.executablePath();
    browser=spawn(executable,["--headless=new","--disable-gpu","--no-sandbox","--disable-dev-shm-usage",
      "--no-first-run","--no-default-browser-check","--disable-background-networking",
      "--disable-features=SpareRendererForSitePerProcess,SpareRendererForSitePerProcessOnDesktop",
      "--user-data-dir="+dir,"http://127.0.0.1:"+server.address().port+"/"],{stdio:"ignore"});
    browser.on("error",e=>done(e));browser.on("exit",code=>done(Error("browser exited "+code)));
    timer=setTimeout(()=>done(Error("standalone browser deadline exceeded")),180000);
    const error=await completion;if(error)throw error;
    assert.equal(samples.length,6);
    assert.ok(samples.every(s=>s.processes.renderer.pids[0]===samples[0].processes.renderer.pids[0]),"renderer changed");
    assert.equal(requests,mode==="local-parse"?1:720);
    assert.equal(fullResponses,["local-parse","conditional"].includes(mode)?1:720);
  }finally{
    clearTimeout(timer);
    fs.writeFileSync(output,JSON.stringify({mode,requests,fullResponses,responseBytes,payloadBytes:payload.length,samples,
      instrumentation:"external /proc only; no browser automation or CDP session"},null,2));
    if(browser&&browser.exitCode===null){
      browser.kill("SIGTERM");
      await Promise.race([new Promise(resolve=>browser.once("exit",resolve)),new Promise(resolve=>setTimeout(resolve,2000))]);
      if(browser.exitCode===null)browser.kill("SIGKILL");
    }
    server.close();fs.rmSync(dir,{recursive:true,force:true,maxRetries:3,retryDelay:100});
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
