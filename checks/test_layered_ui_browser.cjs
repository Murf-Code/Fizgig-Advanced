// Exercise actual UI source in Chromium, without a running trainer.
// Minimal fixture, real picker, graph renderer and stylesheet.
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {chromium}=require("playwright");
const dir=path.resolve(__dirname,"../src/fizgig/web/static");
const source=fs.readFileSync(path.join(dir,"app.js"),"utf8");
const css=fs.readFileSync(path.join(dir,"style.css"),"utf8");
const slice=(a,b)=>{const start=source.indexOf(a),end=source.indexOf(b,start+1);assert.ok(start>=0&&end>start,a);return source.slice(start,end);};
const picker=slice("const el = (tag","const S = {");
const graph=slice("// TIMESTEP_MAP_MATH_BEGIN","function updateTimestepMap(");
const spec={kind:"flow",window:true,native_shift:1,bucket_step:16,shift:{default:1,detail:.4,balanced:1,composition:2.5},width:{default:1,detail:1,balanced:1.6,composition:1}};
(async()=>{
 const browser=await chromium.launch({headless:true});
 try{
  const page=await browser.newPage({viewport:{width:900,height:800},reducedMotion:"reduce"});
  page.setDefaultTimeout(5000);
  const errors=[];page.on("pageerror",e=>errors.push(e.message));
  await page.setContent('<style>'+css+'</style><style>body{display:block!important;padding:24px;overflow:auto!important;height:auto!important} #fixture{display:block!important;width:340px} #fixture select{width:300px;height:34px;display:block;margin:8px 0} #graph{width:340px} #tab-captions{display:block!important}</style><main id="fixture"><label for="method">Training method</label><select id="method"><option value="standard">Standard</option><option value="replay">Global replay</option><option value="off" disabled>Disabled</option></select><label for="f_OPTIMIZER_TYPE">Optimizer</label><select id="f_OPTIMIZER_TYPE"><option value="adamw8bit">AdamW8bit</option><option value="muon">Muon</option><option value="muon_me">Muon-ME</option><option value="vesper_me">Vesper-ME</option></select><button id="next">Next</button><select id="multiple" multiple><option>One</option><option>Two</option></select><section id="tab-captions"><select id="captionChoice"><option>Original</option><option>Other</option></select></section><div id="graph"></div></main>');
  await page.addScriptTag({content:picker+'\nconst S={values:{TIMESTEP_SPREAD:"default"}};\n'+graph+'\nwindow.mountGraph=(spec)=>document.getElementById("graph").append(buildTimestepMap(spec));window.syncPicker=syncChoicePicker;window.testEligibility=choicePickerEligible;'});
  await page.evaluate(()=>{window.changes=[];document.querySelectorAll("select").forEach(s=>s.addEventListener("change",()=>window.changes.push([s.id,s.value])));});
  // Actual sidebar rendering with stable meter identities, all existing themes and narrow/desktop widths.
  await page.addScriptTag({content:slice("function showSharedGpuRam(","async function pollStats(")+slice("function statusRows(","// ---- the Training tab's Run summary")+'\nwindow.fxSync=()=>{};window.showTab=t=>window.statusTab=t;window.renderStats=s=>renderStatusRows(document.getElementById("statsFixture"),statusRows(s,false));'});
  await page.evaluate(()=>{const h=document.createElement("aside");h.id="statsFixture";h.style.width="220px";document.body.append(h);});
  const stats={device_name:"RTX test",util:50,temp:70,vram:[11*2**30,12*2**30],ram:[32*2**30,64*2**30],shared_gpu_bytes:2**30,disk:{total:100*2**30,used:30*2**30,free:70*2**30,path:"test"},jobs:[{tab:"prep",what:"Masking",done:1,total:10}]};
  await page.evaluate(s=>{window.renderStats(s);window.oldMeter=document.querySelector("#statsFixture .meter");},stats);
  for(const theme of ["","light-orange","seventies","synthwave","cosmic-pigeon","deep-space","graphite","colour-safe","high-contrast","dim"]){
    await page.evaluate(t=>{if(t)document.documentElement.dataset.theme=t;else delete document.documentElement.dataset.theme;},theme);
    for(const width of [340,900]){
      await page.setViewportSize({width,height:800});
      await page.evaluate(s=>window.renderStats({...s,util:51,temp:86,jobs:[{...s.jobs[0],done:5}]}),stats);
      assert.equal(await page.evaluate(()=>window.oldMeter===document.querySelector("#statsFixture .meter")),true);
      assert.equal(await page.locator("#statsFixture .meter-head").first().textContent(),"GPU51% · 86°C");
      assert.equal(await page.locator("#statsFixture .meter").first().evaluate(n=>n.classList.contains("warn")),true);
      assert.equal(await page.locator("#statsFixture .side-job .meter-head").textContent(),"Masking5 of 10");
    }
  }
  await page.locator("#statsFixture .side-job").click();assert.equal(await page.evaluate(()=>window.statusTab),"prep");
  await page.evaluate(()=>{document.getElementById("statsFixture").remove();delete document.documentElement.dataset.theme;});
  await page.setViewportSize({width:900,height:800});
  // Real CSS: normal words and numeric tokens wrap as units, even at narrow
  // widths; oversized unbroken paths can still wrap rather than overflow.
  await page.evaluate(()=>{
    const log=document.createElement("pre");log.id="console";log.className="console-terminal";
    log.style.cssText="width:16ch;box-sizing:content-box";
    log.textContent="12345678901234 avg\nxxxxxxxxxx 2.19258907\n"+"x".repeat(100);
    document.body.append(log);
  });
  const logWrap=await page.locator("#console").evaluate(n=>{
    const text=n.firstChild,range=document.createRange(),str=text.nodeValue;
    const rects=word=>{const i=str.indexOf(word);range.setStart(text,i);range.setEnd(text,i+word.length);return range.getClientRects().length;};
    return {word:rects("avg"),number:rects("2.19258907"),long:rects("x".repeat(100)),
      wordBreak:getComputedStyle(n).wordBreak,overflowWrap:getComputedStyle(n).overflowWrap};
  });
  assert.equal(logWrap.word,1);assert.equal(logWrap.number,1);assert.ok(logWrap.long>1);
  assert.equal(logWrap.wordBreak,"normal");assert.equal(logWrap.overflowWrap,"anywhere");
  await page.locator("#console").evaluate(n=>n.remove());
  // Exercise the actual action toolbar with reduced motion, including a
  // transient disabled state that must not hide a newly usable control.
  await page.evaluate(()=>{
    const section=document.createElement("section");section.id="tab-training";section.style.display="block";
    section.innerHTML='<div class="training-workspace-header"><div class="field-row training-live-actions"><button class="btn" id="motionStart">Start Training</button><button class="btn" id="motionPause">Pause</button><button class="btn" id="motionLoss" aria-disabled="true">Per-image loss</button><button class="btn" id="motionSample" style="display:none">Sample now</button></div><div id="runStatus"></div><div id="runNowSay"></div></div><button disabled id="outsideAction">Outside</button>';
    document.body.append(section);
  });
  await page.addScriptTag({content:"(()=>{"+slice("// TRAINING_ACTION_UX_BEGIN","// TRAINING_ACTION_UX_END")+"\nconst $=id=>document.getElementById(id);const RUN_LABELS={idle:'Idle'};window.drawTrainingStatus=trainingStatusDraw;window.trainingActionNotice=trainingActionNotice;trainingActionMotion(document.querySelector('.training-live-actions'));})();"});
  const actionSlot=id=>page.locator("#"+id).locator("..");
  assert.equal(await actionSlot("motionStart").getAttribute("data-open"),"true");
  assert.equal(await actionSlot("motionLoss").getAttribute("data-open"),"false");
  assert.equal(await actionSlot("motionSample").getAttribute("data-open"),"false");
  assert.equal(await page.locator("#outsideAction").evaluate(n=>n.parentElement.classList.contains("fg-training-action-slot")),false);
  await page.locator("#motionStart").evaluate(n=>n.disabled=true);
  assert.equal(await actionSlot("motionStart").getAttribute("data-open"),"true");
  await page.locator("#motionStart").evaluate(n=>n.disabled=false);
  await page.waitForTimeout(850);
  assert.equal(await actionSlot("motionStart").getAttribute("data-open"),"true");
  await page.locator("#motionStart").evaluate(n=>n.disabled=true);
  await page.waitForFunction(()=>document.querySelector("#motionStart").parentElement.dataset.open==="false");
  assert.equal(await actionSlot("motionStart").evaluate(n=>n.getBoundingClientRect().width),0);
  assert.equal(await actionSlot("motionStart").evaluate(n=>n.inert),true);
  await page.locator("#motionStart").evaluate(n=>n.disabled=false);
  await page.waitForFunction(()=>document.querySelector("#motionStart").parentElement.dataset.open==="true");
  assert.ok(await actionSlot("motionStart").evaluate(n=>n.getBoundingClientRect().width)>0);
  await page.locator("#motionLoss").evaluate(n=>n.setAttribute("aria-disabled","false"));
  await page.waitForFunction(()=>document.querySelector("#motionLoss").parentElement.dataset.open==="true");
  await page.locator("#motionSample").evaluate(n=>n.style.display="");
  await page.waitForFunction(()=>document.querySelector("#motionSample").parentElement.dataset.open==="true");
  assert.equal(await actionSlot("motionSample").evaluate(n=>getComputedStyle(n).overflow),"visible");
  await page.evaluate(()=>window.drawTrainingStatus({running:true,state:"running",stage:"Training",validation_active:true,progress:{step:15,total_steps:25}}));
  assert.equal(await page.locator("#runStatus").textContent(),"Validating · Step 15 / 25");
  assert.equal(await page.locator("#runStatus").getAttribute("data-tone"),"success");
  await page.evaluate(()=>window.drawTrainingStatus({state:"failed"}));
  assert.equal(await page.locator("#runStatus").getAttribute("data-tone"),"error");
  await page.evaluate(()=>window.trainingActionNotice("Failed to save","error"));
  assert.equal(await page.locator("#runNowSay").getAttribute("data-tone"),"error");
  await page.locator("#tab-training").evaluate(n=>n.remove());
  const panel=page.locator(".fg-choice-panel");
  const closed=()=>page.waitForFunction(()=>!document.querySelector(".fg-choice-panel"));
  const value=id=>page.locator(id).inputValue();
  await page.locator("#method").click();await panel.waitFor();
  assert.equal(await panel.locator(".fg-choice-option").count(),3);
  assert.equal(await panel.locator(".fg-choice-search").count(),0);
  assert.equal(await panel.locator('[aria-selected="true"] .fg-choice-check').textContent(),"✓");
  await panel.getByRole("option",{name:"Global replay"}).click();await closed();
  assert.equal(await value("#method"),"replay");
  assert.deepEqual(await page.evaluate(()=>window.changes),[["method","replay"]]);
  await page.locator("#method").focus();await page.keyboard.press("Enter");
  await panel.waitFor();await page.keyboard.press("Home");await page.keyboard.press("Escape");await closed();
  assert.equal(await value("#method"),"replay");
  await page.keyboard.press("s");await panel.waitFor();await page.keyboard.press("Enter");await closed();
  assert.equal(await value("#method"),"standard");
  await page.locator("#f_OPTIMIZER_TYPE").click();await panel.waitFor();
  const search=panel.locator(".fg-choice-search");
  assert.equal(await search.evaluate(el=>el===document.activeElement),true);
  await search.fill("round 13");
  assert.equal(await panel.locator(".fg-choice-option").count(),1);
  assert.match(await panel.locator(".fg-choice-option").textContent(),/Vesper-ME/);
  await page.keyboard.press("Enter");await closed();
  assert.equal(await value("#f_OPTIMIZER_TYPE"),"vesper_me");
  await page.locator("#f_OPTIMIZER_TYPE").click();await panel.waitFor();
  await search.fill("nonexistent");assert.equal(await panel.locator(".fg-choice-option").count(),0);
  await page.keyboard.press("Escape");await closed();
  assert.equal(await value("#f_OPTIMIZER_TYPE"),"vesper_me");
  await page.locator("#method").click();await panel.waitFor();
  await page.evaluate(()=>{document.getElementById("method").value="replay";window.syncPicker();});await closed();
  assert.equal(await value("#method"),"replay");
  assert.equal(await page.locator("#captionChoice").evaluate(s=>window.testEligibility(s)),false);
  assert.equal(await page.locator("#multiple").evaluate(s=>window.testEligibility(s)),false);
  await page.evaluate(spec=>window.mountGraph(spec),spec);
  const bars=page.locator(".tm-bar");
  assert.equal(await bars.count(),20);
  for(const [stage,count] of [[0,7],[1,6],[2,7]])assert.equal(await page.locator('.tm-bar[data-tm-stage="'+stage+'"]').count(),count);
  assert.equal(await page.locator(".tm-stage-divider").count(),2);
  const shares=await page.locator(".tm-zone b").allTextContents();
  assert.ok(Math.abs(shares.reduce((sum,x)=>sum+parseFloat(x),0)-100)<.2);
  const colors=await bars.evaluateAll(nodes=>[0,7,13].map(i=>getComputedStyle(nodes[i]).fill));
  assert.equal(new Set(colors).size,3);
  await page.locator(".tm-zone").nth(1).click();
  assert.equal(await page.locator(".tm-zone").nth(1).getAttribute("aria-pressed"),"true");
  // Serve the real local ASCII asset in the isolated browser fixture.
  await page.evaluate(data=>{
    const original=window.fetch;
    window.fetch=(url,...args)=>url==="/pigeon-frames.json"?Promise.resolve({ok:true,json:async()=>data}):original(url,...args);
  },JSON.parse(fs.readFileSync(path.join(dir,"pigeon-frames.json"),"utf8")));
  // Exercise the shared startup renderer with network and embedded inputs,
  // reduced motion and corrupt data. The desktop path must never fetch.
  {
    const renderer=fs.readFileSync(path.join(dir,"startup-pigeon.js"),"utf8");
    await page.addStyleTag({content:fs.readFileSync(path.join(dir,"startup-pigeon.css"),"utf8")});
    const addHost=()=>{const host=document.createElement("div");host.id="startupPigeon";host.className="boot-pigeon";
      host.innerHTML='<pre class="boot-pigeon-fallback">ASCII fallback</pre>';document.body.append(host);};
    // Real renderer and canvas, with a deterministic clock local to its timers.
    await page.evaluate(()=>{
      window.pigeonClock={now:0,pending:[]};
      window.advancePigeon=ms=>{
        const clock=window.pigeonClock;
        clock.now+=ms;
        clock.pending.splice(0).forEach(fn=>fn());
        return clock.pending.length;
      };
    });
    const mountPigeon=()=>page.addScriptTag({content:
      "((setTimeout,performance)=>{"+renderer+"\n})(fn=>window.pigeonClock.pending.push(fn),{now:()=>window.pigeonClock.now});"});
    const waitCanvas=()=>page.waitForFunction(()=>document.querySelectorAll("#startupPigeon canvas").length===1);
    const pixels=()=>page.locator("#startupPigeon canvas").evaluate(n=>n.toDataURL());
    await page.evaluate(addHost);
    await mountPigeon();
    await waitCanvas();
    const frames=page.locator("#startupPigeon canvas");
    assert.equal(await frames.count(),1);
    assert.equal(await frames.first().evaluate(n=>getComputedStyle(n).animationName),"none");
    assert.equal(await frames.first().evaluate(n=>getComputedStyle(n).opacity),"1");
    assert.deepEqual(await frames.first().evaluate(n=>[n.width,n.height]),[612,702]);
    assert.equal(await page.locator("#startupPigeon .boot-pigeon-fallback").count(),0);
    const first=await pixels();
    await page.evaluate(()=>{window.firstPigeonCanvas=document.querySelector("#startupPigeon canvas");});
    assert.equal(await page.evaluate(()=>window.advancePigeon(250)),1);
    assert.equal(await pixels(),first,"reduced motion stays on the first frame");
    await page.emulateMedia({reducedMotion:"no-preference"});
    assert.equal(await page.evaluate(()=>window.advancePigeon(250)),1);
    assert.notEqual(await pixels(),first,"animation advances");
    assert.equal(await page.evaluate(()=>window.firstPigeonCanvas===document.querySelector("#startupPigeon canvas")),true);
    assert.equal(await frames.count(),1);
    await page.emulateMedia({reducedMotion:"reduce"});
    assert.equal(await page.evaluate(()=>window.advancePigeon(250)),1);
    assert.equal(await pixels(),first,"reduced motion restores the first frame");
    await page.locator("#startupPigeon").evaluate(n=>n.remove());
    assert.equal(await page.evaluate(()=>window.advancePigeon(250)),0,"removed host stops its animation");
    await page.evaluate(addHost);
    await page.evaluate(data=>{
      const embedded=document.createElement("script");embedded.type="application/json";embedded.id="startupPigeonData";
      embedded.textContent=JSON.stringify(data);document.body.append(embedded);
      window.savedPigeonFetch=window.fetch;window.fetch=()=>{throw Error("desktop must not fetch");};
    },JSON.parse(fs.readFileSync(path.join(dir,"pigeon-frames.json"),"utf8")));
    await mountPigeon();
    await waitCanvas();
    assert.equal(await pixels(),first);
    await page.locator("#startupPigeon").evaluate(n=>{n.hidden=true;});
    assert.equal(await page.evaluate(()=>window.advancePigeon(250)),0,"hidden host stops its animation");
    await page.locator("#startupPigeon").evaluate(n=>n.remove());
    await page.evaluate(addHost);
    await page.evaluate(()=>{document.getElementById("startupPigeonData").textContent="malformed";});
    await mountPigeon();
    await page.evaluate(()=>Promise.resolve());
    assert.equal(await page.locator("#startupPigeon .boot-pigeon-fallback").count(),1);
    assert.equal(await page.locator("#startupPigeon canvas").count(),0);
    assert.equal(await page.evaluate(()=>window.pigeonClock.pending.length),0);
    await page.evaluate(()=>{delete window.pigeonClock;delete window.advancePigeon;delete window.firstPigeonCanvas;});
    await page.evaluate(()=>{document.getElementById("startupPigeonData").remove();document.getElementById("startupPigeon").remove();
      window.fetch=window.savedPigeonFetch;delete window.savedPigeonFetch;});
  }
  // Exercise the actual empty-chart renderer for idle, first cache stage and run failure.
  await page.addScriptTag({content:"(()=>{"+slice("/* TRAINING_STARTUP_BEGIN */","/* TRAINING_STARTUP_END */")+slice("function drawTrainingLoss(","async function runLossTick(")+"\nconst S={run:{state:'idle'}};const $=id=>document.getElementById(id);const activeTab=()=> 'training';const closeTrainingGraph=()=>{};window.testStartup=(run)=>{S.run=run;drawTrainingLoss(null);};})();"});
  await page.evaluate(()=>{
    const tab=document.createElement("section");tab.id="tab-training";tab.className="active";tab.style.cssText="display:block;width:800px";
    const host=document.createElement("div");host.id="runLoss";tab.append(host);document.body.append(tab);
    window.testStartup({state:"idle"});
  });
  const shells=page.locator("#runLoss .fg-wait-plot");
  assert.equal(await shells.count(),5);
  assert.equal(await page.locator("#runLoss .fg-wait-message").first().textContent(),"Ready to train");
  assert.equal(await page.locator("#runLoss .fg-signal-field").count(),4);
  assert.equal(await page.locator("#runLoss .fg-signal-field.is-live").count(),0);
  assert.equal(await page.locator("#runLoss .fg-signal-column").count(),116);
  const signalStyles=()=>page.locator("#runLoss .fg-signal-field").evaluateAll(nodes=>nodes.map(n=>n.dataset.signalStyle));
  const expectedStyles=["digital-waterfall","digital-waveform","matrix-breathing","signal-field"];
  assert.deepEqual((await signalStyles()).sort(),expectedStyles);
  assert.equal(await page.locator("#runLoss .fg-wait-pigeon").count(),0);
  assert.ok((await shells.first().boundingBox()).height>100);
  await page.evaluate(()=>window.testStartup({state:"running",lora:"new",stage:"Cache Preparation",progress:{note:"Caching pictures: 2 of 5"}}));
  assert.equal(await shells.count(),5);
  assert.equal(await page.locator("#runLoss .fg-wait-pigeon").count(),1);
  await page.waitForFunction(()=>document.querySelectorAll("#runLoss .fg-pigeon-frame").length===8);
  assert.equal(await page.locator("#runLoss img.fg-wait-pigeon").count(),0);
  assert.equal(await page.locator("#runLoss .fg-wait-message").first().textContent(),"Waiting for training data");
  assert.equal(await page.locator("#runLoss .fg-startup-note,.fg-startup-detail,.fg-startup-log-link").count(),0);
  assert.equal(await page.locator("#runLoss .fg-signal-field.is-live").count(),4);
  const firstStyles=await signalStyles();
  assert.deepEqual([...firstStyles].sort(),expectedStyles);
  await page.evaluate(()=>window.testStartup({state:"running",lora:"new",stage:"Training"}));
  assert.deepEqual(await signalStyles(),firstStyles,"Stage changes must not reshuffle the loaders");
  assert.equal(await page.locator("#runLoss .fg-signal-column > span").first().evaluate(n=>getComputedStyle(n).animationName),"none","Reduced motion must stop all ASCII loaders");
  await page.emulateMedia({reducedMotion:"no-preference"});
  const periods=await page.locator("#runLoss .fg-signal-field").evaluateAll(nodes=>Object.fromEntries(nodes.map(n=>[n.dataset.signalStyle,getComputedStyle(n.querySelector(".fg-signal-column > span")).animationDuration])));
  assert.deepEqual(periods,{"matrix-breathing":"24.43s","signal-field":"24.43s","digital-waterfall":"4.2s","digital-waveform":"19.33s"});
  // Fill the actual data rectangle and place the text over the animation.
  for(const width of [800,420]){
    await page.locator("#tab-training").evaluate((n,w)=>n.style.width=w+"px",width);
    const geometry=await page.locator("#runLoss .fg-signal-field").evaluateAll(nodes=>nodes.map(field=>{
      const f=field.getBoundingClientRect(),p=field.closest(".fg-wait-plot").getBoundingClientRect();
      const label=field.parentElement.querySelector(".fg-wait-message"),l=label.getBoundingClientRect();
      return {width:f.width,height:f.height,plotWidth:p.width,plotHeight:p.height,
        centered:Math.abs(l.x+l.width/2-f.x-f.width/2)<2 && Math.abs(l.y+l.height/2-f.y-f.height/2)<2,
        overlay:getComputedStyle(label).zIndex==="1"};
    }));
    for(const g of geometry){
      assert.ok(Math.abs(g.width-(g.plotWidth-78))<3,JSON.stringify(g));
      assert.ok(Math.abs(g.height-(g.plotHeight-41))<3,JSON.stringify(g));
      assert.ok(g.centered&&g.overlay,JSON.stringify(g));
    }
  }
  await page.locator("#tab-training").evaluate(n=>n.style.width="800px");
  // The combined graph now gives the mascot the whole right half, with the
  // waiting message centered independently in the left half.
  for (const width of [800,420]) {
    await page.locator("#tab-training").evaluate((n,w)=>n.style.width=w+"px",width);
    const pigeon=await page.locator("#runLoss .fg-wait-pigeon").evaluate(n=>{
      const r=n.getBoundingClientRect(),p=n.closest(".fg-wait-plot").getBoundingClientRect();
      const c=n.parentElement.getBoundingClientRect(),l=n.parentElement.querySelector(".fg-wait-message").getBoundingClientRect();
      const frames=[...n.querySelectorAll(".fg-pigeon-frame")].map(f=>{
        const b=f.getBoundingClientRect();
        return Math.abs(b.x-r.x)<1&&Math.abs(b.y-r.y)<1&&Math.abs(b.width-r.width)<1&&Math.abs(b.height-r.height)<1&&getComputedStyle(f).objectFit==="contain";
      });
      return {width:r.width,height:r.height,plotWidth:p.width,plotHeight:p.height,contentWidth:c.width,contentHeight:c.height,
        right:Math.abs(r.x-(c.x+c.width/2))<1,top:Math.abs(r.y-c.y)<1,
        labelCentered:Math.abs(l.x+l.width/2-(c.x+c.width/4))<2&&Math.abs(l.y+l.height/2-(c.y+c.height/2))<2,
        frames:frames.length===8&&frames.every(Boolean)};
    });
    assert.ok(pigeon.width>0&&pigeon.height>0,JSON.stringify(pigeon));
    assert.ok(Math.abs(pigeon.contentWidth-pigeon.plotWidth)<3&&Math.abs(pigeon.contentHeight-pigeon.plotHeight)<3,JSON.stringify(pigeon));
    assert.ok(Math.abs(pigeon.width-pigeon.contentWidth/2)<1&&Math.abs(pigeon.height-pigeon.contentHeight)<1,JSON.stringify(pigeon));
    assert.ok(pigeon.right&&pigeon.top&&pigeon.labelCentered&&pigeon.frames,JSON.stringify(pigeon));
  }
  await page.locator("#tab-training").evaluate(n=>n.style.width="800px");
  await page.emulateMedia({reducedMotion:"reduce"});
  assert.equal(await page.locator("#runLoss .lg-metric").count(),5);
  assert.deepEqual(await page.locator("#runLoss .lg-metric b").allTextContents(),["","","","",""]);
  await page.evaluate(()=>window.testStartup({state:"failed",lora:"new"}));
  assert.equal(await shells.count(),5);
  assert.equal(await page.locator("#runLoss .fg-wait-pigeon").count(),0);
  await page.evaluate(()=>window.testStartup({state:"idle"}));
  assert.equal(await shells.count(),5);
  // The console's default uses the same responsive size as the main plot,
  // reserving room for the log tabs, toolbar and panel padding. An existing
  // manually resized or restored inline height wins at every viewport.
  await page.evaluate(()=>{
    const tab=document.getElementById("tab-training");
    const card=document.createElement("div");
    card.className="training-log-card";
    card.innerHTML='<pre class="console-terminal" id="console">Training output</pre>';
    tab.prepend(card);
  });
  for(const height of [1000,800,600]){
    await page.setViewportSize({width:1000,height});
    const sizes=await page.evaluate(()=>{
      const log=document.getElementById("console"),plot=document.querySelector("#runLoss .training-loss-compact > .loss-graph-plot");
      return {log:log.getBoundingClientRect().height,plot:plot.getBoundingClientRect().height,inline:log.style.height};
    });
    assert.ok(Math.abs(sizes.plot-Math.min(240,Math.max(145,height*.26)))<1,JSON.stringify(sizes));
    assert.ok(Math.abs(sizes.log-Math.max(130,sizes.plot-72))<1,JSON.stringify(sizes));
    assert.equal(sizes.inline,"");
  }
  await page.locator("#console").evaluate(n=>n.style.height="220px");
  for(const height of [800,1000]){
    await page.setViewportSize({width:1000,height});
    assert.ok(Math.abs((await page.locator("#console").boundingBox()).height-220)<1);
  }
  await page.locator("#console").evaluate(n=>{n.style.height="";n.parentElement.remove();});
  // Measure the two actual vertical gaps with the monitor grid, open log,
  // and real combined graph shell at both desktop and compact widths.
  await page.evaluate(()=>{
    const host=document.getElementById("runLoss");
    const grid=document.createElement("div");grid.className="training-monitor-grid";
    host.before(grid);
    const secondary=document.createElement("div");secondary.id="trainingMonitorSecondary";secondary.className="training-monitor-secondary";
    secondary.innerHTML='<div class="training-monitor-tabs"><button class="training-monitor-tab">Training log</button></div><div class="training-monitor-panel"><div id="trainingLogDetail" class="training-monitor-detail">Training output</div></div>';
    grid.append(secondary,host);
  });
  for(const width of [800,420]){
    await page.locator("#tab-training").evaluate((n,w)=>n.style.width=w+"px",width);
    const gaps=await page.evaluate(()=>{
      const log=document.getElementById("trainingMonitorSecondary").getBoundingClientRect();
      const header=document.querySelector("#runLoss .lg-compact-header").getBoundingClientRect();
      const plot=document.querySelector("#runLoss .training-loss-compact > .loss-graph-plot").getBoundingClientRect();
      return {above:header.top-log.bottom,below:plot.top-header.bottom};
    });
    assert.ok(Math.abs(gaps.above-gaps.below)<1,JSON.stringify(gaps));
    assert.ok(gaps.below>=3,JSON.stringify(gaps));
  }
  await page.locator("#trainingLogDetail").evaluate(n=>n.hidden=true);
  assert.equal(await page.locator("#runLoss").evaluate(n=>getComputedStyle(n).marginTop),"0px");
  // Actual category renderer: only plotted groups have colored legend values;
  // the step total is attached to the right-hand epoch legend, not above it.
  await page.addScriptTag({content:"(()=>{"+slice("const LG_KEY =","// PoLoRA's factor size lines")+slice("function validationHandoffPairs(","function lossGraph(")+slice("/* TRAINING_LOSS_UX_BEGIN */","/* TRAINING_LOSS_UX_END */")+slice("/* TRAINING_STARTUP_BEGIN */","/* TRAINING_STARTUP_END */")+slice("function segmentedMoveGlow(","function buildVramVisualizer()")+slice("// One top-layer dialog, independent","// Category charts are supplementary")+"\nlet lgClipN=0;const S={run:{}};const trainingMotionObserver=null;const trainingLossRevealStop=()=>{};const trainingAnimate=()=>{};const trainingMotionWatch=()=>{};let categoryState;window.testHoverFields=trainingHoverFields;window.testCheckpointMarker=trainingSavedCheckpointMarker;window.mountCategories=(data,signalStyles,live=false)=>{try{localStorage.removeItem(TRAIN_VALIDATION_MODE);}catch(_){};S.run.running=live;categoryState={seen:new Set(['Validation loss','Epoch & running averages','Training loss','Learning rate']),signalStyles};document.querySelector('#runLoss').append(splitTrainingGraphs(data,categoryState));};window.refreshExpanded=data=>updateTrainingGraph(categoryState,data);})();"});
  await page.locator("#tab-training").evaluate(n=>n.style.width="1000px");
  await page.evaluate(()=>window.mountCategories({steps:3030,stride:2,points:[[1,1,.1,.001],[3030,2,.09,.001]],epochs:[[1,1],[2,1515]],epoch_mean:[[1514,1,.1],[3030,2,.09]],running_avg:[[1,.1],[3030,.09]],val:[[1514,1,.125],[3030,2,.1236]],val_groups:[[1514,1,[.127,.12,.128]],[3030,2,[.126,.1171,.1276]]]}));
  const categories=page.locator("#runLoss > .fg-category-grid");
  const validation=categories.locator(".fg-validation-card");
  await validation.locator(".loss-graph-svg").waitFor();
  const values=()=>validation.locator(".lg-group-latest").allTextContents();

  // Inspect the actual floating badges, not just the text below each plot.
  const inspectCategory=async(scope,title,labels)=>{
    const svg=scope.locator('svg.loss-graph-svg[aria-label="'+title+'"]');
    await svg.waitFor();
    await svg.evaluate(n=>{
      const r=n.getBoundingClientRect();
      n.dispatchEvent(new PointerEvent("pointermove",{clientX:r.left+r.width*.5,clientY:r.top+r.height*.5,bubbles:true}));
    });
    const badge=svg.locator(".lg-hover-values");
    assert.ok(await badge.isVisible(),title);
    const text=await badge.locator("text").allTextContents();
    for(const label of labels)assert.ok(text.some(t=>t.startsWith(label+" ")),title+": "+text.join(" | "));
    assert.ok(text.every(t=>!/^Epoch \d+$/.test(t)));
    if(title==="Learning rate")assert.equal(text[0],"Learning rate 1.00e-3");
    // A stationary real mouse may re-enter after a responsive layout change.
    const dismissed=await svg.evaluate(n=>{
      n.dispatchEvent(new PointerEvent("pointerleave"));
      return getComputedStyle(n.querySelector(".lg-hover-values")).display;
    });
    assert.equal(dismissed,"none");
  };
  await inspectCategory(categories,"Learning rate",["Learning rate"]);
  await inspectCategory(categories,"Training loss",["Step loss","Smoothed"]);
  await inspectCategory(categories,"Epoch & running averages",["Epoch average","Running average"]);
  await inspectCategory(categories,"Validation loss",["Average","Group 1","Group 2","Group 3"]);

  assert.deepEqual(await values(),["0.1260","0.1171","0.1276"]);

  // The real validation selector uses the same animated, pointer-local fill as
  // the memory selector without replacing its sliding selection indicator.
  await page.emulateMedia({reducedMotion:"no-preference"});
  const averageButton=validation.getByRole("button",{name:"Avg. validation"});
  await averageButton.hover({position:{x:10,y:8}});
  // The startup placeholder has its own disabled validation selector.
  // Inspect the actual hovered live button, not the first matching card.
  const averageHandle=await averageButton.elementHandle();
  try {
    await page.waitForFunction(n=>getComputedStyle(n).getPropertyValue("--vram-hover-fill").trim()==="100%"&&
      n.style.getPropertyValue("--vram-hover-x")!=="",averageHandle);
  } finally { await averageHandle.dispose(); }
  assert.match(await averageButton.evaluate(n=>getComputedStyle(n).backgroundImage),/radial-gradient/);
  assert.equal(await averageButton.getAttribute("aria-pressed"),"false");
  assert.equal(await validation.getByRole("button",{name:"All",exact:true}).getAttribute("aria-pressed"),"true");
  await page.emulateMedia({reducedMotion:"reduce"});
  await validation.getByRole("button",{name:"Avg. validation"}).click();
  await validation.locator(".loss-graph-svg").waitFor();
  assert.deepEqual(await values(),[]);
  assert.deepEqual(await validation.locator(".lg-key").allTextContents(),["Average"]);
  await inspectCategory(categories,"Validation loss",["Average"]);
  await validation.getByRole("button",{name:"Groups",exact:true}).click();
  await validation.locator(".loss-graph-svg").waitFor();
  assert.deepEqual(await values(),["0.1260","0.1171","0.1276"]);
  assert.equal(await validation.locator(".lg-key").count(),3);
  await inspectCategory(categories,"Validation loss",["Group 1","Group 2","Group 3"]);
  const stepDetail=categories.locator(".lg-step-detail");
  assert.equal(await stepDetail.count(),1);
  assert.equal(await stepDetail.textContent(),"3030 steps · every 2th step drawn");
  assert.ok(await stepDetail.evaluate(n=>Math.abs(n.getBoundingClientRect().right-n.parentElement.getBoundingClientRect().right)<1));
  await categories.evaluate(n=>{n._disposeExpanded();n.remove();});
  // Exercise the real top-layer dialog, not a clone inside #tab-training.
  // Each ASCII variant must retain its plot insets, glyph grid, overlay and
  // motion policy when expanded. Real data must replace the placeholder.
  const dialog=page.locator(".fg-graph-dialog");
  const titles=["Validation loss","Epoch & running averages","Training loss","Learning rate"];
  const variants=["matrix-breathing","signal-field","digital-waterfall","digital-waveform"];
  const sparse={points:[[1,1,.1,null],[2,1,.09,null]],epochs:[[1,1]],val:[]};
  const complete={...sparse,points:[[1,1,.1,.001],[2,1,.09,.001]],epoch_mean:[[2,1,.095]],running_avg:[[1,.1],[2,.095]],val:[[2,1,.12]]};
  const measureField=locator=>locator.evaluate(field=>{
    const f=field.getBoundingClientRect(),p=field.closest(".fg-wait-plot").getBoundingClientRect();
    const label=field.parentElement.querySelector(".fg-wait-message"),l=label.getBoundingClientRect();
    const col=field.firstElementChild,glyph=col.firstElementChild,s=getComputedStyle(glyph),fs=getComputedStyle(field),cs=getComputedStyle(col);
    return {w:f.width,h:f.height,pw:p.width,ph:p.height,dx:f.x-p.x,dy:f.y-p.y,
      centered:Math.abs(l.x+l.width/2-f.x-f.width/2)<2&&Math.abs(l.y+l.height/2-f.y-f.height/2)<2,
      overlay:getComputedStyle(label).zIndex==="1",grid:getComputedStyle(field.closest(".fg-wait-plot"),"::before").content!=="none",
      layout:fs.display==="flex"&&cs.display==="flex"&&s.display==="grid",
      columns:field.children.length,rows:col.children.length,rowDirection:cs.flexDirection,
      animation:s.animationName,duration:s.animationDuration,direction:s.animationDirection};
  });
  function assertField(g,variant,live){
    assert.ok(g.w>0&&g.h>0&&Math.abs(g.w-(g.pw-78))<3&&Math.abs(g.h-(g.ph-41))<3,JSON.stringify(g));
    assert.ok(Math.abs(g.dx-63)<2&&Math.abs(g.dy-13)<2&&g.centered&&g.overlay&&g.grid&&g.layout,JSON.stringify(g));
    assert.equal(g.columns,29);assert.equal(g.rows,9);
    assert.equal(g.rowDirection,variant==="digital-waterfall"?"column-reverse":"column");
    if(live){
      assert.notEqual(g.animation,"none");
      assert.equal(g.duration,{"matrix-breathing":"24.43s","signal-field":"24.43s","digital-waterfall":"4.2s","digital-waveform":"19.33s"}[variant]);
      assert.equal(g.direction,"reverse");
    }else assert.equal(g.animation,"none");
  }
  for(const variant of variants){
    await page.evaluate(({data,variant})=>window.mountCategories(data,{"Validation loss":variant},true),{data:sparse,variant});
    const mini=categories.locator(".fg-validation-card .fg-signal-field");
    assertField(await measureField(mini),variant,false);
    const trigger=categories.getByRole("button",{name:"Expand Validation loss",exact:true});
    await trigger.evaluate(n=>n.click());await dialog.waitFor();
    assert.equal(await dialog.locator(".fg-signal-field").getAttribute("data-signal-style"),variant);
    assert.equal(await dialog.locator(".fg-wait-message").textContent(),"No validation checks recorded yet.");
    for(const width of [1200,520]){
      await page.setViewportSize({width,height:800});
      assertField(await measureField(dialog.locator(".fg-signal-field")),variant,false);
      await page.emulateMedia({reducedMotion:"no-preference"});
      assertField(await measureField(dialog.locator(".fg-signal-field")),variant,true);
      await page.emulateMedia({reducedMotion:"reduce"});
    }
    await dialog.getByRole("button",{name:"Avg. validation"}).click();
    assertField(await measureField(dialog.locator(".fg-signal-field")),variant,false);
    await page.evaluate(data=>window.refreshExpanded(data),complete);
    await dialog.locator(".loss-graph-svg").waitFor();
    assert.equal(await dialog.locator(".fg-signal-field").count(),0);
    await page.keyboard.press("Escape");await dialog.waitFor({state:"detached"});
    assert.equal(await trigger.evaluate(n=>n===document.activeElement),true);
    await categories.evaluate(n=>{n._disposeExpanded();n.remove();});
  }
  await page.setViewportSize({width:1200,height:800});
  await page.evaluate(({data,titles,variants})=>window.mountCategories(data,Object.fromEntries(titles.map((t,i)=>[t,variants[i]])),true),{data:sparse,titles,variants});
  // With training points present the training-loss chart is necessarily live.
  // Epoch averages and LR can still be empty; verify those paths as well.
  for(const [title,variant] of [[titles[1],variants[1]],[titles[3],variants[3]]]){
    await categories.getByRole("button",{name:"Expand "+title,exact:true}).evaluate(n=>n.click());
    await dialog.waitFor();
    assertField(await measureField(dialog.locator(".fg-signal-field")),variant,false);
    await page.evaluate(data=>window.refreshExpanded(data),complete);
    await dialog.locator(".loss-graph-svg").waitFor();
    assert.equal(await dialog.locator(".fg-signal-field").count(),0);
    await dialog.getByRole("button",{name:"Restore graph",exact:true}).click();
    await dialog.waitFor({state:"detached"});
  }
  await categories.getByRole("button",{name:"Expand Training loss",exact:true}).evaluate(n=>n.click());
  await dialog.locator(".loss-graph-svg").waitFor();
  assert.equal(await dialog.locator(".fg-signal-field").count(),0);
  await page.keyboard.press("Escape");await dialog.waitFor({state:"detached"});
  await categories.evaluate(n=>{n._disposeExpanded();n.remove();});
  // The real placeholder uses the same compact toolbar as the live graph.
  // Populate its reserved hover slot with the actual main-graph field helper.
  for(const width of [1600,1000,700,420]){
    await page.setViewportSize({width:Math.max(width+60,900),height:800});
    await page.locator("#tab-training").evaluate((n,w)=>n.style.width=w+"px",width);
    const measure=()=>page.evaluate(()=>{
      const box=document.querySelector("#runLoss .training-loss-compact");
      return [".lg-compact-header",".lg-settings",".loss-graph-plot"].map(sel=>{
        const r=box.querySelector(sel).getBoundingClientRect();return [r.x,r.y,r.width,r.height];
      });
    });
    const before=await measure();
    await page.evaluate(()=>{
      const read=document.querySelector("#runLoss .lg-header-inspector");
      for(const [k,v] of window.testHoverFields([2511,9,.1347,.00313])){
        const span=document.createElement("span");span.className="lg-inspector-value";
        const label=document.createElement("span");label.textContent=k;
        const b=document.createElement("b");b.textContent=v;span.append(label,b);read.append(span);
      }
    });
    assert.deepEqual(await page.locator("#runLoss .lg-inspector-value").allTextContents(),["Step2511","Epoch9","Loss0.1347"]);
    assert.deepEqual(await measure(),before,"Hover must not move the graph or settings at width "+width);
    await page.locator("#runLoss .lg-header-inspector").evaluate(n=>n.replaceChildren());
    assert.deepEqual(await measure(),before,"Clearing hover must not move the graph");
  }
  await page.evaluate(()=>{
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");svg.setAttribute("class","loss-graph-svg");svg.setAttribute("id","checkpointMarkerFixture");svg.setAttribute("viewBox","0 0 300 120");
    const mk=(tag,attrs)=>{const n=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n;};
    svg.append(window.testCheckpointMarker({mode:"train",step:250,epoch:2,score:.09},0,300,s=>s,s=>100-s*100,s=>s,true,100,mk));
    document.body.append(svg);
  });
  const star=page.locator("#checkpointMarkerFixture .lg-best-checkpoint");
  assert.equal(await star.count(),1);
  // The retained-checkpoint star is 75% larger in both radii, with its center unchanged.
  const radii=await star.evaluate(n=>Array.from(n.points,p=>Math.hypot(p.x-250,p.y-91)));
  radii.forEach((r,i)=>assert.ok(Math.abs(r-(i%2?3.675:8.4))<.02));
  const markerStyle=await star.evaluate(n=>({fill:getComputedStyle(n).fill,stroke:getComputedStyle(n).stroke,animation:getComputedStyle(n).animationName}));
  assert.deepEqual(markerStyle,{fill:"rgb(232, 232, 232)",stroke:"rgb(48, 48, 56)",animation:"none"});
  assert.ok((await star.locator("title").textContent()).includes("Step 250 · Epoch 2"));
  await page.locator("#checkpointMarkerFixture").evaluate(n=>n.remove());


  // The real progress card collapses only when all optional details are empty or hidden.
  {
    const markup=fs.readFileSync(path.join(dir,"index.html"),"utf8");
    const start=markup.indexOf('<div class="section-card accent-card run-card">');
    const end=markup.indexOf('<div class="training-monitor-secondary"',start);
    assert.ok(start>=0&&end>start);
    await page.setViewportSize({width:1400,height:800});
    await page.evaluate(card=>{
      const tab=document.getElementById("tab-training");
      tab.style.width="1200px";
      const host=document.createElement("div");
      host.id="progressCardFixture";host.className="training-leaf";
      host.innerHTML='<div class="training-monitor-grid">'+card+'</div>';
      tab.append(host);
      host.querySelector("#runName").textContent="Ferwilder_Anima_v1";
      host.querySelector("#runCardBadge").textContent="Running";
    },markup.slice(start,end));
    const card=page.locator("#progressCardFixture .run-card"),body=card.locator(":scope > .card-content");
    const compact=async()=>{
      assert.equal(await body.isVisible(),false);
      assert.equal(await card.evaluate(n=>getComputedStyle(n).paddingBottom),"0px");
      assert.deepEqual(await card.locator(".training-run-heading").evaluate(n=>[getComputedStyle(n).paddingTop,getComputedStyle(n).paddingBottom]),["7px","7px"]);
    };
    await compact();
    const compactHeight=(await card.boundingBox()).height;
    await body.locator("#runWhen").evaluate(n=>n.textContent="Run note");
    assert.ok(await body.isVisible());
    assert.ok((await card.boundingBox()).height>compactHeight);
    await body.locator("#runWhen").evaluate(n=>n.textContent="");
    await compact();
    for(const id of ["runHelper","runPodNote","runImageLoss","runTrainMaps","sliderLive","runUpNext"]){
      const detail=body.locator("#"+id);
      await detail.evaluate(n=>{if(!n.hasChildNodes())n.textContent="Optional detail";n.style.display="";});
      assert.ok(await body.isVisible(),id+" must remain available");
      assert.ok(await detail.isVisible(),id);
      await detail.evaluate(n=>n.style.display="none");
      await compact();
    }
    await page.locator("#progressCardFixture").evaluate(n=>n.remove());
  }


  // Training metrics reuse the real proximity effect at half the field intensity.
  {
    const hoverPage=await browser.newPage({viewport:{width:1000,height:600},reducedMotion:"no-preference"});
    try{
      await hoverPage.setContent('<style>'+css+'</style><style>body{display:block!important;padding:20px;overflow:auto!important;height:auto!important} #tab-training{display:block;width:800px} .hover-fixture{display:flex;gap:20px;margin:20px} .hover-fixture>*{width:180px;height:60px;box-sizing:border-box}</style><section id="tab-training" class="active"><div class="training-monitor-leaf"><div class="hover-fixture"><div class="run-tile"><span>Epoch</span><b>3 / 30</b></div><div class="lg-metric"><span>Loss</span><b>0.1</b></div><input type="text" value="Field"></div></div></section>');
      // The gradient must retain the opaque fill required by the proximity painter.
      const tileStyle=await hoverPage.locator(".run-tile").evaluate(n=>{
        const s=getComputedStyle(n);return [s.backgroundColor,s.backgroundImage];
      });
      assert.notEqual(tileStyle[0],"rgba(0, 0, 0, 0)");
      assert.match(tileStyle[1],/linear-gradient/);
      await hoverPage.addScriptTag({content:slice("function installFieldProximityBorders(","// Shared choice picker.")});
      for(const [selector,expected] of [[".run-tile","50%"],[".lg-metric","50%"],["input","100%"]]){
        const node=hoverPage.locator(selector);
        await node.hover();
        await hoverPage.waitForFunction(({selector,expected})=>{
          const n=document.querySelector(selector);
          return n.classList.contains("fg-field-proximity")&&n.style.getPropertyValue("--fg-near-alpha")===expected&&getComputedStyle(n).getPropertyValue("--fg-near-hover").trim()===expected;
        },{selector,expected});
        if(selector!=="input"){
          assert.equal(await node.evaluate(n=>getComputedStyle(n).cursor),"auto");
          assert.equal(await node.getAttribute("tabindex"),null);
        }
      }
      await hoverPage.mouse.move(950,550);
      await hoverPage.waitForFunction(()=>!document.querySelector(".fg-field-proximity"));
      await hoverPage.emulateMedia({reducedMotion:"reduce"});
      await hoverPage.locator(".run-tile").hover();
      assert.equal(await hoverPage.locator(".fg-field-proximity").count(),0);
    }finally{await hoverPage.close();}
  }

  // Only Setup's settings search has a tight halo; hovering Start never lights it.
  {
    const searchPage=await browser.newPage({viewport:{width:1000,height:600},reducedMotion:"no-preference"});
    try{
      await searchPage.setContent('<style>'+css+'</style><style>body{display:block!important;padding:20px;height:auto!important} #tab-training{display:block!important} .search-fixture{position:relative;width:800px;height:400px} .search-fixture input{position:absolute;width:180px!important;height:42px!important;border:1px solid #555;background-color:#262235} #trainingSettingSearch{left:80px;top:80px} #otherSearch{left:400px;top:80px} #btnStart{position:absolute;left:80px;top:128px;width:180px;height:32px}</style><section id="tab-training" class="active"><div class="search-fixture"><input id="trainingSettingSearch" type="search"><input id="otherSearch" type="search"><button id="btnStart">Start</button></div></section>');
      await searchPage.addScriptTag({content:slice("function installFieldProximityBorders(","// Shared choice picker.")});
      const setup=searchPage.locator("#trainingSettingSearch"),other=searchPage.locator("#otherSearch");
      const box=await setup.boundingBox(),otherBox=await other.boundingBox();
      const paint=()=>searchPage.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
      const lit=n=>n.evaluate(e=>e.classList.contains("fg-field-proximity"));
      await searchPage.mouse.move(box.x-30,box.y+box.height/2);await paint();
      assert.equal(await lit(setup),false);
      await searchPage.mouse.move(box.x-6,box.y+box.height/2);await paint();
      assert.equal(await lit(setup),true);
      await setup.hover();await paint();
      assert.equal(await setup.evaluate(e=>e.style.getPropertyValue("--fg-near-alpha")),"100%");
      const start=await searchPage.locator("#btnStart").boundingBox();
      await searchPage.mouse.move(start.x+start.width/2,start.y+2);await paint();
      assert.equal(await lit(setup),false,"Start hover must not activate Setup search");
      await searchPage.mouse.click(start.x+start.width/2,start.y+2);await paint();
      assert.equal(await lit(setup),false);
      await searchPage.mouse.move(otherBox.x-30,otherBox.y+otherBox.height/2);await paint();
      assert.equal(await lit(other),true,"Other searches retain the standard 60px halo");
    }finally{await searchPage.close();}
  }

  // Caption Workbench opts out while an adjacent field in another tab keeps
  // the same pointer-driven styling. Caption dialogs live outside the tab.
  {
    const captionPage=await browser.newPage({viewport:{width:900,height:480},reducedMotion:"no-preference"});
    try{
      await captionPage.setContent('<style>'+css+'</style><style>'+
        'body{display:block!important;padding:20px;height:auto!important} '+
        '#tab-captions,#tab-training{display:block!important} .proximity-test{display:flex;gap:20px;margin:20px} '+
        '.proximity-test input,.proximity-test select,.proximity-test textarea{width:180px;height:42px;border:1px solid #555;background-color:#262235} '+
        '.caption-find-backdrop{position:static!important;display:block!important}</style>'+
        '<section id="tab-training" class="active"><div class="proximity-test"><input id="trainingField" type="text"></div></section>'+
        '<section id="tab-captions" class="active"><div class="proximity-test">'+
        '<input type="search" aria-label="Search All Tags"><select aria-label="Sort All Tags by"><option>Frequency</option></select>'+
        '<textarea aria-label="Caption text"></textarea></div></section>'+
        '<div class="caption-settings-backdrop caption-find-backdrop"><div class="proximity-test"><input type="text" aria-label="Find exact text"></div></div>');
      await captionPage.addScriptTag({content:slice("function installFieldProximityBorders(","// Shared choice picker.")});
      const training=captionPage.locator("#trainingField");
      await training.hover();
      await captionPage.waitForFunction(()=>document.querySelector("#trainingField").classList.contains("fg-field-proximity"));
      const nextPaint=()=>captionPage.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
      const search=captionPage.getByRole("searchbox",{name:"Search All Tags"});
      for(const field of [search,captionPage.getByLabel("Sort All Tags by"),captionPage.getByLabel("Caption text"),captionPage.getByLabel("Find exact text")]){
        const before=await field.evaluate(n=>getComputedStyle(n).backgroundImage);
        const box=await field.boundingBox();
        await captionPage.mouse.move(box.x-8,box.y+box.height/2);
        await nextPaint();
        assert.equal(await field.evaluate(n=>n.classList.contains("fg-field-proximity")),false);
        await field.hover();
        await nextPaint();
        assert.equal(await field.evaluate(n=>n.classList.contains("fg-field-proximity")),false);
        assert.equal(await field.evaluate(n=>n.style.getPropertyValue("--fg-near-alpha")),"");
        assert.equal(await field.evaluate(n=>getComputedStyle(n).backgroundImage),before);
      }
      await search.focus();
      await captionPage.keyboard.type("portrait");
      assert.equal(await search.inputValue(),"portrait");
      assert.equal(await search.evaluate(n=>n===document.activeElement),true);
    }finally{await captionPage.close();}
  }

  // Actual layered-leaf geometry and pointer interaction, independent of the trainer.
  {
    const resizePage=await browser.newPage({viewport:{width:1500,height:800},reducedMotion:"reduce"});
    const resizeErrors=[];resizePage.on("pageerror",e=>resizeErrors.push(e.message));
    try{
      // Use an origin with working localStorage; no server or trainer calls.
      await resizePage.route("http://fizgig-resize.test/**",r=>r.fulfill({contentType:"text/html",body:"<!doctype html><body></body>"}));
      await resizePage.goto("http://fizgig-resize.test/");
      const mount=async()=>{
        await resizePage.setContent('<style>'+css+'</style><style>body{display:block!important;padding:0;overflow:auto!important;height:auto!important} #tab-training{width:100%;min-height:0!important}</style><section id="tab-training" class="active"><div id="trainingLeaves" class="training-leaves" data-leaf="training"><div id="trainingSettingsLeaf" class="training-leaf training-settings-leaf" inert aria-hidden="true">Setup</div><div id="trainingMonitorLeaf" class="training-leaf training-monitor-leaf"><input id="resizeValue" value="keep"><div style="height:420px"></div></div><button id="trainingLeafEdge" class="training-leaf-edge"><span class="training-edge-handle">Setup</span></button></div></section>');
        await resizePage.addScriptTag({content:"(()=>{const $=id=>document.getElementById(id);"+slice("/* TRAINING_LEAF_RESIZE_BEGIN */","/* TRAINING_LEAF_RESIZE_END */")+"wireTrainingLeafResize();})();"});
      };
      await mount();
      const front=resizePage.locator("#trainingMonitorLeaf"), rear=resizePage.locator("#trainingSettingsLeaf");
      const grip=resizePage.locator(".training-leaf-resize");
      const width=async n=>(await n.boundingBox()).width;
      const initial=await width(front), rearInitial=await width(rear);
      const dragBy=async dx=>{
        const r=await grip.boundingBox(),x=r.x+r.width/2,y=r.y+r.height/2;
        await resizePage.mouse.move(x,y);
        assert.ok(await grip.evaluate((n,{x,y})=>document.elementFromPoint(x,y)===n,{x,y}),"Drag starts on the resize grip");
        assert.equal(await grip.evaluate(n=>getComputedStyle(n).cursor),"ew-resize");
        await resizePage.mouse.down();
        await resizePage.mouse.move(x+dx,y,{steps:6});
        await resizePage.mouse.up();
      };
      await dragBy(160);
      assert.ok(Math.abs(await width(front)-(initial-160))<2);
      assert.equal(await width(rear),rearInitial);
      assert.equal(await front.locator("input").inputValue(),"keep");
      assert.equal(await resizePage.locator("#trainingLeaves").getAttribute("data-leaf"),"training");
      const saved=await width(front);
      await resizePage.reload();
      await mount();
      assert.ok(Math.abs(await width(front)-saved)<2,"Persisted width restores");
      await dragBy(700);
      assert.ok(await width(front)>=700 && await width(front)<saved);
      await dragBy(-550);
      assert.ok(await width(front)>initial);
      const widest=await width(front);
      const g=await grip.boundingBox();
      await resizePage.mouse.move(g.x+5,g.y+100);
      await resizePage.mouse.down();
      await resizePage.mouse.move(g.x+105,g.y+100,{steps:5});
      await resizePage.keyboard.press("Escape");
      await resizePage.mouse.up();
      assert.ok(Math.abs(await width(front)-widest)<2,"Escape restores previous width");
      await grip.dblclick();
      assert.ok(Math.abs(await width(front)-initial)<2,"Double click restores default");
      await resizePage.evaluate(()=>{
        const l=document.getElementById("trainingLeaves"),s=document.getElementById("trainingSettingsLeaf"),t=document.getElementById("trainingMonitorLeaf");
        l.dataset.leaf="settings";s.inert=false;s.removeAttribute("aria-hidden");t.inert=true;t.setAttribute("aria-hidden","true");
      });
      const setupInitial=await width(rear);
      await dragBy(-120);
      assert.ok(Math.abs(await width(rear)-(setupInitial-120))<2,"Setup resizes in the opposite direction");
      await resizePage.setViewportSize({width:700,height:800});
      assert.equal(await grip.isVisible(),false);
      assert.ok(await resizePage.locator("#trainingLeafEdge").isVisible());
      await resizePage.setViewportSize({width:1500,height:800});
      assert.ok(Math.abs(await width(rear)-(setupInitial-120))<2,"Desktop width restores after narrow mode");
      assert.deepEqual(resizeErrors,[]);
    }finally{await resizePage.close();}
  }
  assert.deepEqual(errors,[]);
  console.log("Chromium: picker mouse/keyboard, filter aliases, Escape, native exclusions, restored values, three-zone graph and computed colors passed.");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
