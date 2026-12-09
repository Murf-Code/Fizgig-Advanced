"use strict";
const {chromium}=require("playwright");
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),http=require("node:http");
const root=path.resolve(__dirname,"../../.."),staticDir=path.join(root,"src/fizgig/web/static");
const read=f=>fs.readFileSync(f,"utf8");
const fixture=`<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/style.css"><link rel="stylesheet" href="/caption_balance.css">
<main id="fixture" style="position:fixed;top:10px;left:10px;width:200px;height:100px"><button id="launch">Dataset Balance</button></main>
<script src="/caption_balance.js"></script><script>
const items=Array.from({length:300},(_,i)=>({name:"img"+i+".png",path:"/fixture/img"+i+".png",caption:(i<15?["context","trigger","feral"]:i<30?["trigger","feral","context"]:["trigger","anthro"]).join(", ")}));
const key="/fixture|.txt";
CaptionBalance.set(key,"feral","boost");CaptionBalance.set(key,"context","suppress");
CaptionBalance.state(key).rep=100;CaptionBalance.state(key).epochs=3;
window.applied=[];window.activationFails=false;
document.getElementById("launch").onclick=()=>CaptionBalance.open({key,folder:"/fixture",ext:".txt",launcher:document.getElementById("launch"),items:()=>items,tags:i=>i.caption.split(", "),valid:()=>true,signature:()=>JSON.stringify(items),
  onPrepared:r=>{if(window.activationFails)throw Error("Fixture activation failed");window.applied.push(r);}});
</script>`;
const files={"/style.css":path.join(staticDir,"style.css"),"/caption_balance.css":path.join(staticDir,"caption_balance.css"),"/caption_balance.js":path.join(staticDir,"caption_balance.js"),"/caption_balance_worker.js":path.join(staticDir,"caption_balance_worker.js"),"/tcr-planner.js":path.join(__dirname,"planner.mjs"),"/tcr-unified.js":path.join(__dirname,"unified.mjs"),"/tcr-schedule.js":path.join(__dirname,"schedule.mjs")};
const server=http.createServer((req,res)=>{if(req.url==="/"){res.setHeader("Content-Type","text/html; charset=utf-8");return res.end(fixture);}const file=files[req.url];if(!file){res.statusCode=404;return res.end();}res.setHeader("Content-Type",req.url.endsWith(".css")?"text/css; charset=utf-8":"text/javascript; charset=utf-8");res.end(read(file));});
(async()=>{
 await new Promise(r=>server.listen(0,"127.0.0.1",r));
 const browser=await chromium.launch({headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1100,height:850}});page.setDefaultTimeout(20000);
  const errors=[];page.on("pageerror",e=>errors.push(e.message));
  await page.goto("http://127.0.0.1:"+server.address().port+"/");
  const bounds=await page.locator("#fixture").boundingBox();
  await page.locator("#launch").click();
  assert.deepEqual(await page.locator("#fixture").boundingBox(),bounds);
  const dialog=page.locator(".dataset-balance-popup");
  const live=dialog.locator(".balance-config-panel");
  await live.locator(".balance-stack-row[data-tag=feral]").waitFor();
  assert.ok(await live.locator(".balance-stack-row[data-tag=feral] .balance-stack-added").isVisible());
  assert.match(await live.locator(".balance-exposure-totals").innerText(),/Additional workload/);
  assert.equal(await live.locator("output").innerText(),"100%");
  assert.equal(await live.locator(".balance-repeat-total strong").innerText(),"300 / 300");
  const bar=live.locator(".balance-stack-row[data-tag=feral] .balance-stack-added");
  const baselineBar=live.locator(".balance-stack-row[data-tag=trigger] .balance-stack-original");
  const suppressionRow=live.locator(".balance-stack-row[data-tag=context]");
  const incidental=suppressionRow.locator(".balance-stack-incidental");
  assert.equal(await incidental.isVisible(),false);
  const red=suppressionRow.locator(".balance-stack-omitted");
  assert.equal(await red.evaluate(el=>getComputedStyle(el).backgroundColor),"rgb(214, 92, 101)");
  assert.equal(await red.evaluate(el=>getComputedStyle(el).height),"16px");
  assert.equal(await red.locator(".balance-segment-label").textContent(),"−307");
  assert.match(await suppressionRow.innerText(),/Suppress[\s\S]*30 → 23[\s\S]*300 repeat omissions[\s\S]*0 incidental repeats[\s\S]*net decrease/);
  const fullWidth=await suppressionRow.locator(".balance-stack-track").evaluate(el=>[...el.children].filter(c=>c.tagName==="SPAN").reduce((n,c)=>n+parseFloat(c.style.width),0));
  assert.ok(Math.abs(fullWidth-55)<0.001);
  assert.equal(await live.locator(".balance-stack-row[data-tag=trigger] .balance-stack-incidental").count(),1);
  assert.equal(await live.locator(".balance-stack-row[data-tag=feral] .balance-stack-incidental").count(),0);
  assert.match(await live.locator(".balance-chart-legend").innerText(),/Boosted repeats[\s\S]*Incidental repeats/);
  const originalWidth=await baselineBar.evaluate(el=>el.style.width);
  const maxWidth=await bar.evaluate(el=>parseFloat(el.style.width));
  assert.equal(await baselineBar.locator(".balance-segment-label").textContent(),"300");
  assert.equal(await bar.locator(".balance-segment-label").textContent(),"+300");
  assert.ok(await bar.locator(".balance-segment-label").isVisible());
  assert.equal(await live.locator(".balance-stack-track").first().evaluate(el=>getComputedStyle(el).height),"16px");
  assert.equal(await live.getByRole("slider",{name:"Repetition Strength",exact:true}).evaluate(el=>getComputedStyle(el).height),"24px");
  assert.equal(await live.locator(".balance-preview-slider").evaluate(el=>!!(el.compareDocumentPosition(el.parentElement.querySelector(".balance-live-graph"))&Node.DOCUMENT_POSITION_FOLLOWING)),true);
  for(const strength of [25,90]){
    await live.getByRole("slider",{name:"Repetition Strength",exact:true}).evaluate((el,v)=>{el.value=v;el.dispatchEvent(new Event("input",{bubbles:true}));},String(strength));
    await page.waitForFunction(()=>!document.querySelector(".balance-live-graph").classList.contains("balance-graph-pending"));
    assert.equal(await baselineBar.evaluate(el=>el.style.width),originalWidth);
    assert.ok(Math.abs(await bar.evaluate(el=>parseFloat(el.style.width))-maxWidth*strength/100)<0.001);
    assert.equal(await live.locator("output").innerText(),strength+"%");
    assert.equal(await live.locator(".balance-repeat-total strong").innerText(),(3*strength)+" / 300");
    assert.equal(await bar.locator(".balance-segment-label").textContent(),"+"+(3*strength));
    assert.equal(await baselineBar.locator(".balance-segment-label").textContent(),"300");
  }
  await live.getByRole("slider",{name:"Repetition Strength",exact:true}).focus();
  await page.keyboard.press("Home");
  await page.waitForFunction(()=>document.querySelector(".balance-config-panel .balance-exposure-totals")?.textContent.includes("+0%")&&!document.querySelector(".balance-live-graph").classList.contains("balance-graph-pending"));
  assert.equal(await bar.locator(".balance-segment-label").textContent(),"");
  assert.equal(await bar.locator(".balance-segment-label").isVisible(),false);
  await live.getByRole("slider",{name:"Repetition Strength",exact:true}).focus();
  await page.keyboard.press("End");
  await page.waitForFunction(()=>{const graph=document.querySelector(".balance-live-graph");return !graph.classList.contains("balance-graph-pending")&&parseFloat(graph.querySelector('[data-tag=feral] .balance-stack-added').style.width)>0;});
  const boostIndividual=live.getByRole("slider",{name:"Exposure target for feral",exact:true});
  await boostIndividual.evaluate(el=>{el.value="70";el.dispatchEvent(new Event("input",{bubbles:true}));el.dispatchEvent(new Event("change",{bubbles:true}));});
  await page.waitForFunction(()=>!document.querySelector(".balance-live-graph").classList.contains("balance-graph-pending"));
  assert.equal(await live.locator(".balance-repeat-total strong").innerText(),"40 / 300");
  assert.match(await live.locator(".balance-stack-row[data-tag=feral]").innerText(),/30 → 70/);
  await live.locator(".balance-stack-row[data-tag=feral]").getByRole("button",{name:"Reset",exact:true}).click();
  await page.waitForFunction(()=>!document.querySelector(".balance-live-graph").classList.contains("balance-graph-pending"));
  assert.equal(await live.locator(".balance-repeat-total strong").innerText(),"300 / 300");
  const individual=live.getByRole("slider",{name:"Exposure target for context",exact:true});
  await individual.evaluate(el=>{el.value="10";el.dispatchEvent(new Event("input",{bubbles:true}));el.dispatchEvent(new Event("change",{bubbles:true}));});
  await page.waitForFunction(()=>!document.querySelector(".balance-live-graph").classList.contains("balance-graph-pending"));
  assert.match(await suppressionRow.innerText(),/30 → 10/);
  assert.match(await suppressionRow.innerText(),/Target 10/);
  await suppressionRow.getByRole("button",{name:"Reset",exact:true}).click();
  await page.waitForFunction(()=>!document.querySelector(".balance-live-graph").classList.contains("balance-graph-pending"));
  assert.match(await suppressionRow.innerText(),/30 → 23/);
  await dialog.getByRole("button",{name:"Preview Changes",exact:true}).click();
  const preview=dialog.locator(".balance-exposure-panel:not(.balance-config-panel)");
  await preview.locator(".balance-stack-row").first().waitFor();
  await page.waitForFunction(()=>!Array.from(document.querySelectorAll(".balance-footer button")).find(b=>b.textContent==="Apply").disabled);
  assert.equal(await preview.locator(".balance-stack-row:visible").count(),3);
  assert.ok(await preview.locator(".balance-stack-row[data-tag=feral] .balance-stack-added").isVisible());
  assert.equal(await preview.locator(".balance-stack-row[data-tag=context] .balance-stack-incidental").isVisible(),false);
  assert.equal(await preview.locator(".balance-stack-row[data-tag=context] .balance-stack-omitted .balance-segment-label").textContent(),"−307");
  assert.match(await preview.locator(".balance-stack-row[data-tag=context]").innerText(),/net decrease/);
  assert.match(await preview.locator(".balance-exposure-totals").innerText(),/Training exposures per epoch/);
  assert.equal(await preview.locator(".balance-preview-slider output").first().innerText(),"100%");
  assert.equal(await preview.locator(".balance-repeat-total strong").innerText(),"300 / 300");
  assert.equal(await preview.locator(".balance-stack-row[data-tag=feral] .balance-stack-added .balance-segment-label").textContent(),"+300");
  assert.ok(await dialog.locator(".balance-caption-exposure .balance-segment-label").first().isVisible());
  assert.match(await dialog.locator(".balance-caption-panel").innerText(),/Traditional repetition[\s\S]*Targeted repetition[\s\S]*Resulting additional caption exposures/);
  await dialog.getByRole("combobox",{name:"Preview epoch"}).selectOption("2");
  assert.equal(await dialog.getByRole("combobox",{name:"Preview epoch"}).inputValue(),"2");
  await dialog.getByRole("slider",{name:"Repetition Strength preview"}).focus();
  await page.keyboard.press("Home");
  await page.waitForFunction(()=>document.querySelector(".balance-exposure-panel:not(.balance-config-panel) .balance-preview-slider output")?.textContent.startsWith("0%")&&!Array.from(document.querySelectorAll(".balance-footer button")).find(b=>b.textContent==="Apply").disabled);
  assert.match(await preview.locator(".balance-exposure-totals").innerText(),/300[\s\S]*\+0%/);
  assert.equal(await preview.locator(".balance-repeat-total strong").innerText(),"0 / 300");
  // The real preview UI must request only one sample initially and only
  // request another after a click. CPU integration tests cover actual image transforms.
  await page.evaluate(()=>{
    window.previewRequests=[];
    window.api=async(path,body)=>{
      if(path!=="/api/dataset_balance/preview_augmentation")return {ok:true};
      window.previewRequests.push(body.previewIndex);
      const pixel="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==";
      return {ok:true,total:3,index:body.previewIndex,planned:false,digest:null,
        sample:{source:"fixture"+body.previewIndex+".png",before:pixel,after:pixel,applied:["exposure"],skipped:[]}};
    };
  });
  await dialog.getByRole("button",{name:"Configure",exact:true}).click();
  await dialog.getByRole("checkbox",{name:"Exposure",exact:true}).check();
  await dialog.getByRole("button",{name:"Preview Changes",exact:true}).click();
  const aug=dialog.locator(".balance-augmentation-preview");
  await aug.getByRole("button",{name:"Augmented image; next example"}).waitFor();
  assert.deepEqual(await page.evaluate(()=>window.previewRequests),[0]);
  assert.equal(await aug.locator("img").count(),2);
  assert.match(await aug.innerText(),/No targeted repeats were allocated/);
  await aug.getByRole("button",{name:"Augmented image; next example"}).click();
  await page.waitForFunction(()=>document.querySelector(".balance-augmentation-preview")?.textContent.includes("2 / 3"));
  assert.deepEqual(await page.evaluate(()=>window.previewRequests),[0,1]);
  assert.equal(await aug.locator("img").count(),2);
  await aug.getByRole("button",{name:"Previous",exact:true}).click();
  await page.waitForFunction(()=>document.querySelector(".balance-augmentation-preview")?.textContent.includes("1 / 3"));
  assert.deepEqual(await page.evaluate(()=>window.previewRequests),[0,1,0]);
  // Actual Apply click path, not just an enabled-button assertion.
  await page.evaluate(()=>{
    const previous=window.api;window.prepareCalls=0;window.activationFails=true;
    window.api=async(path,body)=>{
      if(path==="/api/dataset_balance/settings")return new Promise(()=>{});
      if(path==="/api/dataset_balance/prepare"){
        window.prepareCalls++;
        if(window.prepareCalls===1)throw Error("Fixture disk full");
        return await new Promise(resolve=>{window.finishPrepare=()=>resolve({ok:true,root:"/balanced",source:"/fixture",train:"/balanced/train",readySha256:"a".repeat(64),baseline:300,added:0,epochs:3});});
      }
      return previous(path,body);
    };
  });
  const apply=dialog.getByRole("button",{name:"Apply",exact:true});
  await apply.click();
  await dialog.getByText("Apply failed: Fixture disk full",{exact:true}).waitFor();
  assert.equal(await apply.isEnabled(),true);
  await apply.click();
  await dialog.getByRole("button",{name:"Preparing…",exact:true}).waitFor();
  assert.equal(await dialog.getByRole("progressbar",{name:"Preparing Dataset Balance"}).isVisible(),true);
  assert.equal(await dialog.getByRole("button",{name:"Preparing…",exact:true}).isEnabled(),false);
  assert.equal(await dialog.getByRole("button",{name:"Preview Changes",exact:true}).isEnabled(),false);
  assert.equal(await page.evaluate(()=>document.querySelector(".balance-body").inert),true);
  await page.evaluate(()=>window.finishPrepare());
  await dialog.getByText(/Dataset prepared, but activation failed: Fixture activation failed/).waitFor();
  assert.equal(await apply.isEnabled(),true);
  assert.equal(await page.evaluate(()=>window.prepareCalls),2);
  await page.evaluate(()=>{window.activationFails=false;});
  await apply.click();
  await dialog.waitFor({state:"detached"});
  assert.equal(await page.evaluate(()=>window.prepareCalls),2);
  assert.equal(await page.evaluate(()=>window.applied.length),1);
  assert.equal(await page.evaluate(()=>window.applied[0].train),"/balanced/train");
  assert.deepEqual(errors,[]);
  console.log("Real browser: stacked bars, caption comparison, epoch selector, strength replanning, non-reflowing overlay and Apply recovery passed");
 }finally{await browser.close();server.close();}
})().catch(e=>{console.error(e);server.close();process.exitCode=1;});
