/* Research-only Dataset Balance; no source writes. */
const CaptionBalance=(()=>{
  const norm=t=>String(t).trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ");
  const states=new Map(),savedSettings=new Map(),saveTimers=new Map(),saveChains=new Map();
  function restore(saved){
    if(saved&&typeof saved==="object")for(const [key,value] of Object.entries(saved))savedSettings.set(key,value);
  }
  const storageKey=key=>"fizgig.datasetBalance.v1:"+key;
  const state=key=>{
    if(!states.has(key)){
      const s={marks:new Map(),overrides:new Map(),rep:30,sup:25,epochs:20,slots:4,exposure:false,contrast:false,crop:false,rotation:false,jitter:false,flip:false,manifest:null};
      try{
        const saved=savedSettings.has(key)?savedSettings.get(key):JSON.parse(localStorage.getItem(storageKey(key))||"null");
        if(saved){
          for(const [k,min,max] of [["rep",0,100],["sup",0,100],["epochs",1,100],["slots",1,32]])
            if(Number.isInteger(saved[k])&&saved[k]>=min&&saved[k]<=max)s[k]=saved[k];
          for(const k of ["exposure","contrast","crop","rotation","jitter","flip"])if(typeof saved[k]==="boolean")s[k]=saved[k];
          if(Array.isArray(saved.marks))for(const pair of saved.marks)
            if(Array.isArray(pair)&&typeof pair[0]==="string"&&["boost","suppress"].includes(pair[1]))
              s.marks.set(norm(pair[0]),pair[1]);
          if(Array.isArray(saved.overrides))for(const pair of saved.overrides)if(Array.isArray(pair)&&typeof pair[0]==="string"&&Number.isSafeInteger(pair[1])&&pair[1]>=0&&s.marks.has(norm(pair[0])))s.overrides.set(norm(pair[0]),pair[1]);
        }
      }catch(_){}
      states.set(key,s);
    }
    return states.get(key);
  };
  function persist(key){
    const s=state(key);
    const value={marks:[...s.marks],overrides:[...s.overrides],rep:s.rep,sup:s.sup,epochs:s.epochs,slots:s.slots,
      exposure:s.exposure,contrast:s.contrast,crop:s.crop,rotation:s.rotation,jitter:s.jitter,flip:s.flip};
    const previous=savedSettings.get(key);
    if(JSON.stringify(previous)===JSON.stringify(value))return;
    savedSettings.set(key,value);
    try{localStorage.setItem(storageKey(key),JSON.stringify(value));}catch(_){}
    if(typeof api==="function"){
      clearTimeout(saveTimers.get(key));
      saveTimers.set(key,setTimeout(()=>flush(key).catch(()=>{}),250));
    }
  }
  function flush(key){
    clearTimeout(saveTimers.get(key));saveTimers.delete(key);
    if(typeof api!=="function"||!savedSettings.has(key))return Promise.resolve();
    const value=savedSettings.get(key);
    const pending=(saveChains.get(key)||Promise.resolve()).catch(()=>{}).then(()=>api("/api/dataset_balance/settings",{key,value}));
    saveChains.set(key,pending);
    pending.then(()=>{if(saveChains.get(key)===pending)saveChains.delete(key);},()=>{if(saveChains.get(key)===pending)saveChains.delete(key);});
    return pending;
  }
  function icon(){
    const s=document.createElementNS("http://www.w3.org/2000/svg","svg");
    for(const [k,v] of Object.entries({viewBox:"0 0 24 24",width:"18",height:"18",fill:"none",stroke:"currentColor","stroke-width":"1.6","stroke-linecap":"round","stroke-linejoin":"round","aria-hidden":"true"}))s.setAttribute(k,v);
    const p=document.createElementNS(s.namespaceURI,"path");
    p.setAttribute("d","M12 3v17M8 21h8M4 7h16M12 4l-8 3m8-3 8 3M4 7 1 14h6L4 7Zm16 0-3 7h6l-3-7ZM1 14c1 4 5 4 6 0m10 0c1 4 5 4 6 0");
    s.append(p);return s;
  }
  function mark(b,t,key){
    b.dataset.balanceTag=norm(t);
    b.dataset.balanceMode=state(key).marks.get(norm(t))||"";
    if(b.dataset.balanceMode)b.setAttribute("aria-description",b.dataset.balanceMode==="boost"?"Boosted tag":"Suppressed tag");
    else b.removeAttribute("aria-description");
  }
  let active=null;
  function set(key,tag,mode){
    const s=state(key),t=norm(tag);
    if(!t)return;
    s.overrides.delete(t);
    if(mode==="reset")s.marks.delete(t);
    else if(mode==="boost"||mode==="suppress")s.marks.set(t,mode);
    else throw Error("Invalid balance action");
    persist(key);
    if(typeof document!=="undefined")document.querySelectorAll("#captionsGrid [data-balance-tag]").forEach(b=>mark(b,b.dataset.balanceTag,key));
    if(active?.key===key){active.invalidate();active.chips();}
  }
  function setTarget(key,tag,count,baseline){
    const s=state(key),t=norm(tag);
    if(!t||!Number.isSafeInteger(count)||count<0||!Number.isSafeInteger(baseline)||baseline<0)throw Error("Invalid exposure target");
    s.marks.set(t,count>baseline?"boost":"suppress");s.overrides.set(t,count);persist(key);
    if(typeof document!=="undefined")document.querySelectorAll("#captionsGrid [data-balance-tag]").forEach(b=>mark(b,b.dataset.balanceTag,key));
    if(active?.key===key){active.invalidate();active.chips();}
  }
  function clearTarget(key,tag){
    const s=state(key);s.overrides.delete(norm(tag));persist(key);
    if(active?.key===key){active.invalidate();active.chips();}
  }
  function options(s){
    const targetTags=[...s.marks].filter(([,v])=>v==="boost").map(([t])=>t),tags=[...s.marks].filter(([,v])=>v==="suppress").map(([t])=>t);
    const overrides=s.overrides??new Map(),boostTargets=targetTags.filter(t=>overrides.has(t)).map(t=>[t,overrides.get(t)]),exposureTargets=tags.filter(t=>overrides.has(t)).map(t=>[t,overrides.get(t)]);
    const releaseFirstTags=exposureTargets.map(([t])=>t);
    return {plan:{strength:s.rep,budgetMode:"max-tag",targetTags,suppressionTags:tags.filter(t=>s.sup>0||overrides.has(t)),boostTargets,releaseFirstTags},
      suppression:{strength:s.sup,tags,exposureTargets,finalExposure:true,releaseFirstTags,scope:"prepared-all",epochs:s.epochs,maxVariants:s.slots,reserveEmpty:false},
      mode:(s.crop||s.rotation||s.jitter||s.flip)?"combined":(s.exposure||s.contrast)?"photometric":"control",photometric:{exposure:!!s.exposure,contrast:!!s.contrast},geometry:{crop:!!s.crop,rotation:!!s.rotation,jitter:!!s.jitter},flip:!!s.flip,epochs:s.epochs};
  }
  // Explicit bulk approval: selected suppression tags are optional, not
  // every rare tag. Each source remains individually editable in Review.
  function captionTags(caption){
    const tags=[],seen=new Set();
    for(const part of caption.split(/[,\r\n]+/)){
      const tag=part.trim();
      if(!tag)continue;
      const key=norm(tag);
      if(!seen.has(key)){seen.add(key);tags.push(tag);}
    }
    return tags;
  }
  function draftReview(items,marks,photo,releaseFirstTags=[]){
    const released=new Set(releaseFirstTags);
    const suppressed=new Set([...marks].filter(([,mode])=>mode==="suppress").map(([tag])=>norm(tag)));
    return {images:items.map(it=>{
      const caption=typeof it.caption==="string"?it.caption.trim():"";
      const tags=captionTags(caption);
      const issue=!tags.length?"Missing or empty caption":tags.length>256?"More than 256 distinct tags":"";
      return {id:it.name,tags,sourceCaption:caption,issue,normalized:!!tags.length&&caption!==tags.join(", "),
        optionalTags:tags.filter((t,i)=>suppressed.has(norm(t))&&(i>0||tags.length>1&&released.has(norm(t)))),
        eligible:!issue,group:it.name,split:"train",photometricApproved:photo===true,centerSafe:false,mirrorSafe:false};
    })};
  }
  function reviewedInput(manifest,items,folder,ext,photo){
    if(ext!==".txt"||!Array.isArray(manifest?.images))throw Error("Dataset Balance requires .txt image captions.");
    const paths=new Map(),root=String(folder).replace(/\\/g,"/").replace(/\/+$/,"");
    for(const it of items){
      const p=String(it.path).replace(/\\/g,"/"),n=String(it.name);
      if(n.includes("/")||n.includes("\\")||p!==root+"/"+n||!/\.(png|jpe?g|bmp|webp|avif|jxl)$/i.test(n)||paths.has(n))throw Error("Pilot requires one flat still-image folder.");
      paths.set(n,it);
    }
    if(manifest.images.length!==paths.size)throw Error("Manifest must cover the entire folder.");
    const seen=new Set(),groups=new Map();
    const images=manifest.images.map(r=>{
      const it=paths.get(r.id),split=r.split??"train";
      if(!it||seen.has(r.id))throw Error("Missing or duplicate reviewed entry: "+r.id);
      seen.add(r.id);
      if(!["train","holdout","excluded"].includes(split)||typeof r.group!=="string"||!r.group.trim())throw Error("Explicit reviewed source group required: "+r.id);
      if(split!=="excluded"){
        if(groups.has(r.group)&&groups.get(r.group)!==split)throw Error("Source group crosses holdout boundary");
        groups.set(r.group,split);
        const raw=typeof it.caption==="string"?it.caption.trim():"";
        if(!Array.isArray(r.tags)||!r.tags.length||r.tags.length>256||!Array.isArray(r.optionalTags)||
           raw!==(r.sourceCaption??r.tags.join(", "))||JSON.stringify(captionTags(raw))!==JSON.stringify(r.tags))
          throw Error("Caption no longer matches reviewed manifest: "+r.id);
      }
      return {...r,eligible:r.eligible===true&&(!photo||r.photometricApproved===true)};
    });
    return {...manifest,images};
  }
  // All charts use the same actual epoch assignment that the trainer consumes.
  // A repeat is not another caption slot, and an omitted tag is not a removed image.
  function exposureView(plan,schedule,opts,epoch=1,axisMax=0){
    const snap=schedule.snapshots[epoch-1], counts=new Map(),groups=new Map();
    const get=t=>{if(!counts.has(t))counts.set(t,{tag:t,original:0,retained:0,added:0,visual:0});return counts.get(t);};
    for(const stat of plan.tags){const r=get(stat.tag);r.original=stat.baseline;r.visual=stat.baseline+stat.visualProxyAdded;}
    for(const [i,entry] of schedule.entries.entries()){
      const variant=entry.variants[snap.assignment[i]], row={entry,variant};
      if(!groups.has(entry.source))groups.set(entry.source,{source:entry.source,original:null,repeats:[]});
      const g=groups.get(entry.source);
      if(entry.kind==="original")g.original=row;else g.repeats.push(row);
      for(const t of variant.tags)get(t)[entry.kind==="original"?"retained":"added"]++;
    }
    const boost=new Set(opts.plan.targetTags),suppress=new Set(opts.suppression.tags);
    const reference=[...counts.values()].sort((a,b)=>b.original-a.original||a.tag.localeCompare(b.tag))[0];
    const chosen=new Set([...(reference?[reference.tag]:[]),...boost,...suppress]);
    const targets=new Map([...(opts.plan.boostTargets??[]),...(opts.suppression.exposureTargets??[])]);
    const makeRow=r=>({...r,omitted:r.original-r.retained,repeatOmitted:Math.max(0,r.visual-r.original-r.added),manual:targets.has(r.tag),target:targets.get(r.tag)??(suppress.has(r.tag)&&opts.suppression.finalExposure?r.original-Math.floor(r.original*opts.suppression.strength/100):null),mode:boost.has(r.tag)?"boost":suppress.has(r.tag)?"suppress":"reference"});
    const rows=[...chosen].map(t=>makeRow(get(t)));
    const others=[...counts.values()].filter(r=>!chosen.has(r.tag)&&(r.added||r.retained!==r.original)).sort((a,b)=>b.added-a.added||b.original-a.original||a.tag.localeCompare(b.tag)).map(makeRow);
    const examples=[...groups.values()].filter(g=>g.original&&(g.repeats.length||g.original.variant.tags.length!==g.original.entry.baseTags.length)).sort((a,b)=>b.repeats.length-a.repeats.length||a.source.localeCompare(b.source));
    return {rows,others,examples,total:plan.baseline+plan.allocated,max:Math.max(1,axisMax,...[...counts.values()].map(r=>Math.max(r.original,r.retained+r.added,suppress.has(r.tag)?r.visual:0))),epoch};
  }
  function open(c){
    if(active?.dialog.open)active.dialog.close();
    const s=state(c.key),d=document;
    function e(tag,attrs={},...kids){
      const n=d.createElement(tag);
      for(const [k,v] of Object.entries(attrs)){
        if(k==="text")n.textContent=v;else if(k==="class")n.className=v;else n.setAttribute(k,v);
      }
      n.append(...kids);return n;
    }
    function btn(label,fn,cls="btn btn-sm"){
      const b=e("button",{type:"button",class:cls,text:label});b.addEventListener("click",fn);return b;
    }
    const dialog=e("dialog",{class:"dataset-balance-popup",role:"dialog","aria-labelledby":"datasetBalanceTitle"});
    const close=btn("×",()=>{if(!preparing)dialog.close();});close.setAttribute("aria-label","Close Dataset Balance");
    const title=e("h2",{id:"datasetBalanceTitle",text:"Dataset Balance"});
    const tabs=e("nav",{class:"balance-tabs","aria-label":"Dataset balance views"});
    const body=e("div",{class:"balance-body"});
    const config=e("section"),preview=e("section"),review=e("section");
    const views={Configure:config,Preview:preview,Review:review};
    function show(name){
      for(const [k,v] of Object.entries(views))v.hidden=k!==name;
      for(const b of tabs.children)b.setAttribute("aria-pressed",String(b.textContent===name));
      if(name==="Review"){try{ensureReview();reviewRows();}catch(err){status.textContent=err.message;}}
      if(name==="Configure")queueLive();else cancelLive();
    }
    for(const name of Object.keys(views))tabs.append(btn(name,()=>show(name)));
    const status=e("p",{class:"balance-muted balance-apply-status",role:"status","aria-live":"polite","aria-atomic":"true",text:"Choose your tags and augmentations, then preview."});
    const applyProgress=e("div",{class:"balance-apply-progress",hidden:"",role:"progressbar","aria-label":"Preparing Dataset Balance"});
    function applyStatus(t,tone="neutral"){status.textContent=t;status.dataset.tone=tone;}
    const out=e("div"),report=e("p",{class:"balance-muted"});
    let worker=null,result=null,serial=0,preparing=false,previewingImages=false;
    let preparedCopy=null;
    let liveWorker=null,liveTimer=null,liveSerial=0;
    const recipe=r=>({schema:"tcr-workbench-recipe-v2",sourceFolder:c.folder,input:r.input,options:r.opts,plan:r.plan,schedule:r.schedule,legacy:r.legacy,previewProofs:r.previewProofs});
    const prepareBtn=btn("Apply",async()=>{
      if(preparing||previewingImages)return;
      if(!result||!c.valid()||result.signature!==c.signature()){invalidate();applyStatus("Dataset changed or preview is out of date. Preview Changes before applying.","error");return;}
      try{c.beforeApply?.();}catch(err){applyStatus("Cannot apply: "+(err.message||String(err)),"error");return;}
      const preparedResult=result;
      preparing=true;prepareBtn.disabled=true;previewBtn.disabled=true;close.disabled=true;
      body.inert=true;tabs.inert=true;
      cancelLive();
      dialog.setAttribute("aria-busy","true");
      prepareBtn.textContent="Preparing…";applyProgress.hidden=false;
      const started=Date.now(),planned=preparedResult.plan.baseline+preparedResult.plan.allocated;
      applyStatus("Preparing "+planned.toLocaleString()+" training images and captions. Original files are unchanged.","busy");
      let phase="preparing";
      // Do not invent a percentage: the native materialization request
      // currently returns only once its verified inventory is complete.
      const timer=setInterval(()=>{
        const seconds=Math.floor((Date.now()-started)/1000);
        applyStatus(phase==="preparing"?"Preparing "+planned.toLocaleString()+" training images and captions… "+seconds+"s elapsed. Original files are unchanged.":"Dataset prepared. Activating training settings… "+seconds+"s elapsed.","busy");
      },3000);
      try{
        let r=preparedCopy?.preview===preparedResult?preparedCopy.response:null;
        if(!r){
          r=await api("/api/dataset_balance/prepare",{...recipe(preparedResult),replacePrepared:c.replacePrepared?.()||null});
          if(!r?.ok||!r.root||!r.train||!r.source||!r.readySha256)throw Error(r?.error||"Preparation returned no verified dataset.");
          preparedCopy={preview:preparedResult,response:r};
        }
        if(!c.valid()||preparedResult.signature!==c.signature())throw Error("Dataset changed during preparation. No training settings were changed.");
        phase="activating";prepareBtn.textContent="Applying…";
        applyStatus("Dataset prepared. Activating training settings…","busy");
        // Preferences are independent of the materialized dataset. They
        // must not block the handoff, even if their request stalls.
        persist(c.key);
        flush(c.key).catch(err=>console.warn("Dataset Balance preferences could not be saved:",err));
        await c.onPrepared(r);
        applyStatus("Dataset Balance applied successfully.","success");
        dialog.close();
      }catch(err){
        const message=err?.message||String(err);
        applyStatus(preparedCopy?.preview===preparedResult?"Dataset prepared, but activation failed: "+message+" — Apply again to retry activation without creating another copy.":"Apply failed: "+message,"error");
      }
      finally{
        clearInterval(timer);applyProgress.hidden=true;dialog.removeAttribute("aria-busy");
        preparing=false;prepareBtn.textContent="Apply";prepareBtn.disabled=!result;previewBtn.disabled=false;close.disabled=false;
        body.inert=false;tabs.inert=false;
      }
    },"btn btn-accent");
    function invalidate(){
      persist(c.key);serial++;worker?.terminate();worker=null;result=null;preparedCopy=null;prepareBtn.disabled=true;out.replaceChildren();report.textContent="Preview required.";
      if(dialog.open&&!preparing)applyStatus("Preview Changes to update the plan and enable Apply.");
      if(dialog.open&&!config.hidden&&!preparing)queueLive();
    }
    const boost=e("div",{class:"balance-chips"}),sup=e("div",{class:"balance-chips"});
    function chips(){
      for(const [mode,box] of [["boost",boost],["suppress",sup]]){
        box.replaceChildren();
        for(const [tag,m] of s.marks)if(m===mode){
          const chip=btn(tag+" ×",()=>set(c.key,tag,"reset"),"balance-chip "+mode);
          chip.title="Reset Balance: "+tag;box.append(chip);
        }
        if(!box.children.length)box.append(e("span",{class:"balance-muted",text:"No tags selected"}));
      }
    }
    const vocabulary=()=>new Set(c.items().flatMap(it=>c.tags(it).map(norm)));

    function slider(label,prop){
      const val=e("output",{text:s[prop]+"%"});
      const r=e("input",{type:"range",min:"0",max:"100",value:String(s[prop]),"aria-label":label});
      r.addEventListener("input",()=>{s[prop]=Number(r.value);val.textContent=r.value+"%";invalidate();});
      return e("div",{class:"balance-slider balance-preview-slider"},e("div",{class:"balance-line"},e("strong",{text:label}),val),r,e("div",{class:"balance-scale-axis"},e("span",{text:"Off"}),e("span",{text:"Moderate"}),e("span",{text:"Maximum"})));
    }
    function addTag(mode){
      const f=e("input",{type:"search",placeholder:"Enter a tag","aria-label":mode==="boost"?"Tag to boost":"Tag to suppress"});
      const add=()=>{const t=norm(f.value);if(!vocabulary().has(t)){status.textContent="Tag not found in this dataset.";return;}set(c.key,t,mode);f.value="";status.textContent="Tag assignment updated.";};
      f.addEventListener("keydown",ev=>{if(ev.key==="Enter"){ev.preventDefault();add();}});
      return e("div",{class:"balance-line"},f,btn("Add",add));
    }
    const liveGraph=e("div",{class:"balance-live-graph","aria-live":"polite"});
    const liveTotals=e("div",{class:"balance-exposure-totals"});
    const liveOther=e("details",{class:"balance-other-tags",hidden:""}),liveOtherSummary=e("summary"),liveOtherGraph=e("div");
    liveOther.append(liveOtherSummary,liveOtherGraph);
    const liveNote=e("p",{class:"balance-muted",text:"Calculating actual exposure counts…"});
    const legend=()=>e("div",{class:"balance-chart-legend"},
      e("span",{},e("i",{class:"original"}),"Retained originals"),e("span",{},e("i",{class:"added"}),"Boosted repeats"),
      e("span",{},e("i",{class:"incidental"}),"Incidental repeats"),e("span",{},e("i",{class:"omitted"}),"Omitted from captions"));
    const fmt=n=>n.toLocaleString();
    function metric(label,value){return e("div",{},e("span",{class:"balance-muted",text:label}),e("strong",{text:value}));}
    function setSegmentLabel(segment,count,added=false,incidental=false,omitted=false){
      const label=(omitted?"−":added&&!incidental?"+":"")+fmt(count);
      segment.title=label+(omitted?" omitted caption occurrences":incidental?" incidental retained repeat exposures":added?" boosted repeat caption exposures":" retained original caption exposures");
      let text=segment.querySelector(".balance-segment-label");
      if(!text){text=e("span",{class:"balance-segment-label","aria-hidden":"true"});segment.append(text);}
      text.textContent=count?label:"";
      text.dataset.chars=String(Math.min(12,label.length));
    }
    function drawExposure(host,view,editable=true){
      const old=new Map([...host.children].map(n=>[n.dataset.tag,n]));
      const ordered=[];
      for(const row of view.rows){
        const incidental=row.mode!=="boost",total=row.retained+row.added,net=total-row.original;
        const loss=row.omitted+(row.mode==="suppress"?row.repeatOmitted:0);
        const retained=e("span",{class:"balance-stack-original"}),added=e("span",{class:"balance-stack-added"+(incidental?" balance-stack-incidental":"")}),omitted=e("span",{class:"balance-stack-omitted"});
        retained.style.width=100*row.retained/view.max+"%";added.style.width=100*row.added/view.max+"%";
        setSegmentLabel(retained,row.retained);setSegmentLabel(added,row.added,true,incidental);
        omitted.style.width=100*loss/view.max+"%";setSegmentLabel(omitted,loss,false,false,true);
        const track=e("div",{class:"balance-stack-track","aria-label":row.tag+": "+row.retained+" retained originals, "+row.added+(incidental?" incidental repeats":" boosted repeats")+", "+loss+" omitted, "+total+" scheduled captions out of "+(total+loss)+" potential"},retained,added,omitted);
        const target=row.target??total;
        const handle=e("input",{class:"balance-tag-range",type:"range",min:"0",max:String(view.max),step:"1",value:String(Math.min(view.max,target)),"aria-label":"Exposure target for "+row.tag,title:"Drag to set an individual exposure target. Double-click to reset to global strength."});
        handle.disabled=!editable;
        const requested=e("span",{class:"balance-tag-request",text:row.manual?"Target "+fmt(target):""});
        const updateTarget=()=>{requested.textContent="Target "+fmt(Number(handle.value));handle.setAttribute("aria-valuetext",fmt(Number(handle.value))+" requested exposures");};
        handle.oninput=()=>{updateTarget();prepareBtn.disabled=true;result=null;};
        const commitTarget=()=>{if(!editable||preparing||previewingImages)return;const wasPreview=config.hidden;setTarget(c.key,row.tag,Number(handle.value),row.original);if(wasPreview)run();};
        handle.onchange=commitTarget;
        handle.ondblclick=ev=>{ev.preventDefault();if(!editable||preparing||previewingImages)return;const wasPreview=config.hidden;clearTarget(c.key,row.tag);if(wasPreview)run();};
        track.append(handle);
        const reset=btn("Reset",()=>{const wasPreview=config.hidden;clearTarget(c.key,row.tag);if(wasPreview)run();},"balance-tag-reset");
        reset.hidden=!row.manual;reset.disabled=!editable;reset.title="Use global strength for "+row.tag;
        const number=fmt(row.original)+" → "+fmt(total);
        const tagLabel=row.tag+(row.mode==="boost"?" · Boost":row.mode==="suppress"?" · Suppress":"");
        let node=old.get(row.tag);
        if(node){
          node.querySelector(".balance-stack-count").textContent=number;
          node.querySelector(".balance-stack-name").textContent=tagLabel;
          const bar=node.querySelector(".balance-stack-track");
          bar.setAttribute("aria-label",track.getAttribute("aria-label"));
          // Keep the focused native slider in place during live recalculation.
          const existing=bar.querySelector(".balance-tag-range");
          if(existing){existing.max=handle.max;existing.value=handle.value;}
          if(existing){existing.disabled=!editable;existing.setAttribute("aria-valuetext",fmt(target)+" requested exposures");
            existing.oninput=()=>{node.querySelector(".balance-tag-request").textContent="Target "+fmt(Number(existing.value));existing.setAttribute("aria-valuetext",fmt(Number(existing.value))+" requested exposures");prepareBtn.disabled=true;result=null;};
            existing.onchange=()=>{if(!editable||preparing||previewingImages)return;const wasPreview=config.hidden;setTarget(c.key,row.tag,Number(existing.value),row.original);if(wasPreview)run();};
            existing.ondblclick=handle.ondblclick;
          }
          node.querySelector(".balance-tag-request").textContent=requested.textContent;
          const oldReset=node.querySelector(".balance-tag-reset");oldReset.hidden=!row.manual;oldReset.disabled=!editable;
          bar.querySelector(".balance-stack-original").style.width=retained.style.width;
          bar.querySelector(".balance-stack-added").style.width=added.style.width;
          setSegmentLabel(bar.querySelector(".balance-stack-original"),row.retained);
          bar.querySelector(".balance-stack-added").classList.toggle("balance-stack-incidental",incidental);
          setSegmentLabel(bar.querySelector(".balance-stack-added"),row.added,true,incidental);
          const red=bar.querySelector(".balance-stack-omitted");
          red.style.width=omitted.style.width;setSegmentLabel(red,loss,false,false,true);
          node.querySelectorAll(".balance-tag-detail").forEach(n=>n.remove());
        }else node=e("div",{class:"balance-stack-row","data-tag":row.tag},e("div",{class:"balance-line"},e("span",{class:"balance-stack-name",text:tagLabel}),e("span",{class:"balance-stack-count",text:number})),track,e("div",{class:"balance-tag-target-line"},requested,reset));
        node.dataset.mode=row.mode;
        if(row.target!==null&&total!==row.target)node.append(e("div",{class:"balance-muted balance-tag-detail",text:"Requested "+fmt(row.target)+" · achievable "+fmt(total)+" ("+fmt(Math.abs(total-row.target))+(total>row.target?" above":" below")+" target)"}));
        if(row.mode==="suppress"){
          const delta=net===0?"No net change":fmt(Math.abs(net))+" net "+(net>0?"increase":"decrease");
          node.append(e("div",{class:"balance-muted balance-tag-detail",text:fmt(row.omitted)+" original omissions · "+fmt(row.repeatOmitted)+" repeat omissions · "+fmt(row.added)+" incidental repeats · "+delta+(net>0?" (protected or unreviewed tags remain)":"")}));
          node.append(e("div",{class:"balance-muted balance-tag-detail",text:fmt(row.visual)+" source-tag image exposures (estimate)"}));
        }
        ordered.push(node);
      }
      for(const node of [...host.children])if(!ordered.includes(node))node.remove();
      for(const [i,node] of ordered.entries())if(host.children[i]!==node)host.insertBefore(node,host.children[i]||null);
      if(!ordered.length)host.append(e("p",{class:"balance-muted",text:"No tags to display."}));
    }
    function repeatMetric(value){return e("div",{class:"balance-repeat-total"},e("span",{class:"balance-muted",text:"Additional repeats"}),e("strong",{text:value}));}
    function drawTotals(host,plan){
      const pct=plan.baseline?100*plan.allocated/plan.baseline:0;
      const values=[fmt(plan.baseline+plan.allocated),"+"+pct.toFixed(1).replace(/\.0$/,"")+"%",fmt(plan.allocated)+" / "+fmt(plan.maximumBudget)];
      if(host.children.length!==3)host.replaceChildren(metric("Training exposures per epoch",values[0]),metric("Additional workload",values[1]),repeatMetric(values[2]));
      else for(const [i,v] of values.entries())host.children[i].querySelector("strong").textContent=v;
    }
    function drawOther(details,summary,graph,view,editable=true){
      details.hidden=!view.others.length;
      summary.textContent="Other affected tags ("+fmt(view.others.length)+")";
      drawExposure(graph,{...view,rows:view.others},editable);
    }
    function cancelLive(){
      liveSerial++;clearTimeout(liveTimer);liveTimer=null;liveWorker?.terminate();liveWorker=null;
    }
    function queueLive(){
      cancelLive();
      liveGraph.classList.add("balance-graph-pending");liveNote.textContent="Updating exposure counts…";
      const token=liveSerial;
      liveTimer=setTimeout(()=>{
        if(!dialog.open||config.hidden||token!==liveSerial)return;
        try{
          if(!c.valid())throw Error("Dataset changed. Reopen Dataset Balance.");
          ensureReview();
          const issues=s.manifest.images.filter(r=>r.issue&&r.split!=="excluded");
          if(issues.length)throw Error(issues.length+" captions need attention in Review.");
          const opts=options(s),input=reviewedInput(s.manifest,c.items(),c.folder,c.ext,s.exposure||s.contrast);
          const signature=c.signature();
          const current=new Worker("/caption_balance_worker.js",{type:"module"});liveWorker=current;
          const fail=message=>{if(token!==liveSerial)return;current.terminate();liveWorker=null;liveGraph.replaceChildren();liveTotals.replaceChildren();liveGraph.classList.remove("balance-graph-pending");liveNote.textContent=message;};
          current.onerror=()=>fail("Exposure planner could not load.");
          current.onmessage=({data})=>{
            if(token!==liveSerial)return;
            current.terminate();liveWorker=null;
            if(data.error)return fail(data.error);
            if(!c.valid()||signature!==c.signature())return fail("Dataset changed. Reopen Dataset Balance.");
            const view=exposureView(data.plan,data.schedule,opts,1,data.axisMax);
            drawExposure(liveGraph,view);drawOther(liveOther,liveOtherSummary,liveOtherGraph,view);drawTotals(liveTotals,data.plan);
            liveGraph.classList.remove("balance-graph-pending");
            liveNote.textContent="Maximum based on "+(data.plan.referenceTag||"highest tag count")+" ("+fmt(data.plan.maximumBudget)+"). "+(data.plan.unused?fmt(data.plan.requested)+" requested · "+fmt(data.plan.unused)+" unallocated. ":"")+(data.plan.diagnostics?.reason||"");
          };
          current.postMessage({input,options:opts,live:true});
        }catch(err){liveGraph.replaceChildren();liveTotals.replaceChildren();liveGraph.classList.remove("balance-graph-pending");liveNote.textContent=err.message;}
      },250);
    }
    config.append(e("div",{class:"balance-section balance-exposure-panel balance-config-panel"},
      e("h3",{text:"Targeted Concept Repetition"}),slider("Repetition Strength","rep"),e("p",{class:"balance-muted",text:"Drag a tag bar to set its individual exposure target. Double-click or Reset to use global strength."}),
      e("div",{class:"balance-chart-divider"}),liveGraph,legend(),liveOther,
      e("div",{class:"balance-chart-divider"}),liveTotals,liveNote),
      e("div",{class:"balance-section balance-tag-controls"},e("strong",{text:"Target concepts"}),boost,addTag("boost"),
        e("div",{class:"balance-chart-divider"}),slider("Suppression Strength","sup"),e("strong",{text:"Suppressed tags"}),sup,addTag("suppress")));
    const photoBox=e("div",{class:"balance-augment-options"});
    for(const [prop,label] of [["exposure","Exposure"],["contrast","Contrast"],["crop","Crop / zoom"],["rotation","Rotation"],["jitter","Crop jitter"],["flip","Horizontal flip"]]){
      const check=e("input",{type:"checkbox","aria-label":label});check.checked=s[prop];
      check.addEventListener("change",()=>{s[prop]=check.checked;invalidate();});
      photoBox.append(e("label",{},check,e("span",{text:label})));
    }
    config.append(e("div",{class:"balance-section"},e("strong",{text:"Augmentation"}),photoBox,
      e("p",{class:"balance-muted",text:"Applied only to added repetitions. Rotation and jitter include a bounded crop. Approve crop-safe or mirror-safe sources in Review; text detection blocks uncertain flips. Skipped operations leave the image unchanged."})));
    const advanced=e("details",{},e("summary",{text:"Advanced Options"}));
    for(const [label,prop,min,max] of [["Planned epochs","epochs",1,100],["Total caption slots per image","slots",1,32]]){
      const n=e("input",{type:"number",min:String(min),max:String(max),value:String(s[prop])});
      n.addEventListener("change",()=>{s[prop]=Math.max(min,Math.min(max,Math.round(Number(n.value)||min)));n.value=s[prop];invalidate();});
      advanced.append(e("label",{class:"balance-line"},e("span",{text:label}),n));
    }
    config.append(advanced);
    const reviewList=e("div"),reviewNote=e("p",{class:"balance-muted"});
    let page=0;
    const reviewKey=()=>JSON.stringify([c.signature(),[...s.marks].sort(),options(s).suppression.releaseFirstTags.slice().sort(),s.exposure,s.contrast]);
    function ensureReview(){
      if(!s.manifest||s.reviewKey!==reviewKey()){
        const next=draftReview(c.items(),s.marks,s.exposure||s.contrast,options(s).suppression.releaseFirstTags);
        // Keep review edits when only the tag targets change.
        const prior=s.manifest&&s.reviewSignature===c.signature()?new Map(s.manifest.images.map(r=>[r.id,r])):null;
        const oldAuto=s.reviewAuto??new Map();
        if(prior)for(const r of next.images){const old=prior.get(r.id);if(!old)continue;
          const before=new Set((oldAuto.get(r.id)??[]).map(norm)),after=new Set(r.optionalTags.map(norm)),manual=new Set(old.optionalTags.map(norm));
          const merged=r.tags.filter(t=>{const k=norm(t);return before.has(k)===after.has(k)?manual.has(k):after.has(k);});
          for(const k of ["group","split","eligible","centerSafe","mirrorSafe"])r[k]=old[k];
          if(s.reviewPhoto===(s.exposure||s.contrast))r.photometricApproved=old.photometricApproved;
          r.optionalTags=merged;
        }
        s.reviewAuto=new Map(draftReview(c.items(),s.marks,s.exposure||s.contrast,options(s).suppression.releaseFirstTags).images.map(r=>[r.id,r.optionalTags]));
        s.manifest=next;s.reviewSignature=c.signature();s.reviewPhoto=s.exposure||s.contrast;s.reviewKey=reviewKey();page=0;
      }
    }
    function reviewRows(){
      reviewList.replaceChildren();
      const rows=s.manifest?.images||[];
      const describe=()=>rows.length?rows.length+" sources · "+rows.filter(r=>r.normalized).length+" captions to normalize in prepared copy · "+rows.filter(r=>r.issue&&r.split!=="excluded").length+" unresolved caption issues":"No source review yet.";
      reviewNote.textContent=describe();
      const issues=rows.filter(r=>r.issue);
      if(issues.length){
        const details=e("details",{open:""},e("summary",{text:issues.length+" caption issues"}));
        for(const r of issues)details.append(e("p",{class:"balance-muted",text:r.id+" — "+r.issue+(r.split==="excluded"?" (excluded)":"")}));
        details.append(btn("Exclude all unresolved captions",()=>{
          for(const r of issues){r.split="excluded";r.eligible=false;}
          invalidate();reviewRows();
        }));
        reviewList.append(details);
      }
      if(!rows.length)return;
      const selected=new Set([...s.marks].filter(([,v])=>v==="boost").map(([t])=>t));
      const visible=(s.crop||s.rotation||s.jitter||s.flip)&&selected.size?rows.filter(r=>r.issue||r.tags.some(t=>selected.has(norm(t)))):rows;
      const pages=Math.max(1,Math.ceil(visible.length/40));
      page=Math.max(0,Math.min(page,pages-1));
      const change=()=>{invalidate();reviewNote.textContent=describe();};
      const items=new Map(c.items().map(it=>[it.name,it]));
      for(const r of visible.slice(page*40,(page+1)*40)){
        const group=e("input",{type:"text","aria-label":"Source group for "+r.id,value:r.group||""});
        group.addEventListener("change",()=>{r.group=group.value.trim();change();});
        const eligible=e("input",{type:"checkbox","aria-label":"Eligible "+r.id});eligible.checked=r.eligible===true;
        eligible.addEventListener("change",()=>{r.eligible=eligible.checked;change();});
        const split=e("select",{"aria-label":"Split for "+r.id},...["train","holdout","excluded"].map(v=>e("option",{value:v,text:v})));
        split.value=r.split||"train";split.addEventListener("change",()=>{r.split=split.value;change();});
        const photoOk=e("input",{type:"checkbox","aria-label":"Photometric approval "+r.id});photoOk.checked=r.photometricApproved===true;
        photoOk.addEventListener("change",()=>{r.photometricApproved=photoOk.checked;change();});
        const optional=e("input",{type:"text","aria-label":"Optional tags for "+r.id,value:(r.optionalTags||[]).join(", ")});
        optional.addEventListener("change",()=>{r.optionalTags=optional.value.split(",").map(t=>t.trim()).filter(Boolean);change();});
        const protection=e("div",{class:"balance-protection"});
        if((s.crop||s.rotation||s.jitter||s.flip)&&c.thumbnail&&items.has(r.id))
          protection.append(e("img",{src:c.thumbnail(items.get(r.id).path),loading:"lazy",alt:r.id}));
        if(s.crop||s.rotation||s.jitter){
          const safe=e("input",{type:"checkbox","aria-label":"Crop safe "+r.id});safe.checked=r.centerSafe===true;
          safe.addEventListener("change",()=>{r.centerSafe=safe.checked;change();});
          protection.append(e("label",{class:"balance-line"},e("span",{text:"All important content is inside central 76%"}),safe));
        }
        if(s.flip){
          const safe=e("input",{type:"checkbox","aria-label":"Mirror safe "+r.id});safe.checked=r.mirrorSafe===true;
          safe.addEventListener("change",()=>{r.mirrorSafe=safe.checked;change();});
          protection.append(e("label",{class:"balance-line"},e("span",{text:"Reviewed text-free and mirror-safe"}),safe));
        }
        reviewList.append(e("div",{class:"balance-review-row"},e("strong",{text:r.id}),e("p",{class:"balance-muted",text:(r.tags||[]).join(", ")}),protection,
          e("label",{class:"balance-line"},e("span",{text:"Optional tags"}),optional),
          e("label",{class:"balance-line"},e("span",{text:"Source group"}),group),
          e("label",{class:"balance-line"},e("span",{text:"Split"}),split),
          e("label",{class:"balance-line"},e("span",{text:"Eligible"}),eligible),
          e("label",{class:"balance-line"},e("span",{text:"Exposure / contrast approved"}),photoOk)));
      }
      const back=btn("Previous",()=>{page--;reviewRows();}),next=btn("Next",()=>{page++;reviewRows();});
      back.disabled=page===0;next.disabled=page===pages-1;
      reviewList.append(e("div",{class:"balance-line"},back,e("span",{text:(page+1)+" / "+pages}),next));
    }
    const approve=btn("Approve selected tags and sources",()=>{
      try{
        if(!c.valid())throw Error("Dataset changed. Reopen Dataset Balance.");
        const draft=draftReview(c.items(),s.marks,s.exposure||s.contrast,options(s).suppression.releaseFirstTags);
        reviewedInput(draft,c.items(),c.folder,c.ext,s.exposure||s.contrast);
        s.manifest=draft;s.reviewSignature=c.signature();s.reviewPhoto=s.exposure||s.contrast;s.reviewAuto=new Map(draft.images.map(r=>[r.id,[...r.optionalTags]]));s.reviewKey=reviewKey();page=0;invalidate();reviewRows();
        status.textContent="Review created. Correct groups, splits and source permissions as needed, then preview.";
      }catch(err){status.textContent=err.message;}
    });
    review.append(e("div",{class:"balance-section"},e("strong",{text:"Optional source review"}),
      e("p",{class:"balance-muted",text:"Preview treats selected suppressed tags as optional. The first tag is protected unless you explicitly set its individual suppression target; single-tag captions remain protected. Each image initially has its own source group. Use this review only to correct eligibility, group near-duplicates, or exclude pictures."}),
      approve,reviewNote,reviewList,report));
    reviewRows();
    preview.append(out);
    function run(){
      if(previewingImages||preparing)return;
      invalidate();show("Preview");const token=serial;
      try{
        if(!c.valid())throw Error("Dataset changed. Reopen Dataset Balance.");
        ensureReview();reviewRows();
        const issues=s.manifest.images.filter(r=>r.issue&&r.split!=="excluded");
        if(issues.length){show("Review");status.textContent=issues.length+" captions need attention. Fix them in Caption Workbench or explicitly exclude them in Review.";return;}
        const opts=options(s),input=reviewedInput(s.manifest,c.items(),c.folder,c.ext,s.exposure||s.contrast),vocab=vocabulary();
        if([...opts.plan.targetTags,...opts.suppression.tags].some(t=>!vocab.has(t)))throw Error("Selected tag no longer exists.");
        const signature=c.signature();status.textContent="Calculating feasible allocation…";
        worker=new Worker("/caption_balance_worker.js",{type:"module"});
        const current=worker;
        current.onerror=()=>{if(token===serial){invalidate();status.textContent="Planner worker could not load.";}};
        current.onmessage=async({data})=>{
          if(token!==serial)return;
          current.terminate();worker=null;
          if(data.error){status.textContent=data.error;return;}
          if(!c.valid()||signature!==c.signature()){status.textContent="Dataset changed; preview again.";return;}
          const {plan,schedule,legacy,axisMax}=data;
          const pending={input,opts,signature,plan,schedule,legacy,previewProofs:{}};
          const total=plan.baseline+plan.allocated,slots=schedule.entries.reduce((n,x)=>n+x.variants.length,0);
          const chart=e("div",{class:"balance-section balance-exposure-panel"});
          const details=e("div",{class:"balance-section balance-caption-panel"});
          const epochSelect=e("select",{"aria-label":"Preview epoch"},...schedule.snapshots.map(ep=>e("option",{value:String(ep.epoch),text:"Epoch "+ep.epoch})));
          const graph=e("div"),comparison=e("div");
          const other=e("details",{class:"balance-other-tags",hidden:""}),otherSummary=e("summary"),otherGraph=e("div");other.append(otherSummary,otherGraph);
          const selectedBoost=new Set(opts.plan.targetTags),selectedSuppress=new Set(opts.suppression.tags);
          const fmt=n=>n.toLocaleString();
          const pct=plan.baseline?100*plan.allocated/plan.baseline:0;
          const metric=(label,value)=>e("div",{},e("span",{class:"balance-muted",text:label}),e("strong",{text:value}));
          function strengthControl(label,prop){
            const value=e("output",{text:s[prop]+"%"});
            const r=e("input",{type:"range",min:"0",max:"100",value:String(s[prop]),"aria-label":label+" preview"});
            r.addEventListener("input",()=>{value.textContent=r.value+"%";prepareBtn.disabled=true;result=null;});
            r.addEventListener("change",()=>{
              s[prop]=Number(r.value);
              const original=config.querySelector('input[aria-label="'+label+'"]');
              if(original){original.value=r.value;original.dispatchEvent(new Event("input"));}
              run();
            });
            return e("div",{class:"balance-slider balance-preview-slider"},e("div",{class:"balance-line"},e("strong",{text:label}),value),r,e("div",{class:"balance-scale-axis"},e("span",{text:"Off"}),e("span",{text:"Moderate"}),e("span",{text:"Maximum"})));
          }
          const controls=e("div",{},strengthControl("Repetition Strength","rep"),strengthControl("Suppression Strength","sup"));
          // A costly image preview must finish before changing the plan again.
          controls.inert=opts.mode!=="control";
          chart.append(e("h3",{text:"Targeted Concept Repetition"}),controls,e("div",{class:"balance-chart-divider"}),
            e("div",{class:"balance-line"},e("span",{class:"balance-muted",text:"Caption exposures per epoch"}),epochSelect),graph,
            legend(),
            other,e("div",{class:"balance-chart-divider"}),
            e("div",{class:"balance-exposure-totals"},metric("Training exposures per epoch",fmt(total)),metric("Additional workload","+"+pct.toFixed(1).replace(/\.0$/,"")+"%"),repeatMetric(fmt(plan.allocated)+" / "+fmt(plan.maximumBudget))),
            e("p",{class:"balance-muted",text:fmt(plan.baseline)+" originals · "+fmt(plan.allocated)+" repeats · "+fmt(slots)+" caption slots · "+fmt(plan.unused)+" unused repeats · maximum based on "+(plan.referenceTag||"highest tag count")+". Counts are planned, not learned strength."}));
          const tagChips=(caption,baseTags=null)=>{
            const container=e("div",{class:"balance-caption-tags"}),tags=captionTags(caption),present=new Set(tags.map(norm));
            for(const t of tags){const k=norm(t);container.append(e("span",{class:"balance-caption-tag"+(selectedBoost.has(k)?" boost":selectedSuppress.has(k)?" suppress":""),text:t}));}
            if(baseTags)for(const t of baseTags)if(!present.has(norm(t)))container.append(e("span",{class:"balance-caption-tag omitted",text:t,title:"Omitted from this scheduled caption"}));
            return container;
          };
          const captionRow=(label,caption,omitted=null)=>e("div",{class:"balance-caption-row"},e("span",{class:"balance-caption-label",text:label}),tagChips(caption,omitted));
          let sourceChoice="";
          function draw(){
            const view=exposureView(plan,schedule,opts,Number(epochSelect.value)||1,axisMax);
            drawExposure(graph,view,opts.mode==="control");drawOther(other,otherSummary,otherGraph,view,opts.mode==="control");
            comparison.replaceChildren();
            if(!view.examples.length){comparison.append(e("p",{class:"balance-muted",text:"No repeated or changed captions in this epoch. The current allocation has not produced a caption comparison."}));return;}
            const group=view.examples.find(g=>g.source===sourceChoice)||view.examples[0];sourceChoice=group.source;
            const select=e("select",{"aria-label":"Example source image"},...view.examples.map(g=>e("option",{value:g.source,text:g.source+" ("+g.repeats.length+" repeats)"})));
            select.value=sourceChoice;select.addEventListener("change",()=>{sourceChoice=select.value;draw();});
            const original=group.original.entry.variants[0].caption,base=captionTags(original);
            comparison.append(select,e("p",{class:"balance-muted",text:"Original image caption"}),tagChips(original),e("div",{class:"balance-chart-divider"}),
              e("h4",{text:"Traditional repetition"}),captionRow("Original",original));
            for(let i=0;i<group.repeats.length;i++)comparison.append(captionRow("Repeat "+(i+1),original));
            comparison.append(e("div",{class:"balance-chart-divider"}),e("h4",{text:"Targeted repetition"}),captionRow("Original",group.original.variant.caption,base));
            for(const [i,r] of group.repeats.entries())comparison.append(captionRow("Repeat "+(i+1),r.variant.caption,base));
            comparison.append(e("div",{class:"balance-chart-divider"}),e("h4",{text:"Resulting additional caption exposures"}));
            const counts=new Map();
            for(const r of group.repeats)for(const t of r.variant.tags)counts.set(t,(counts.get(t)||0)+1);
            const max=Math.max(1,...counts.values());
            for(const t of base){const n=counts.get(norm(t))||0;if(!n)continue;const targeted=selectedBoost.has(norm(t));const fill=e("span",{class:"balance-stack-added"+(targeted?"":" balance-stack-incidental")});fill.style.width=100*n/max+"%";setSegmentLabel(fill,n,true,!targeted);
              comparison.append(e("div",{class:"balance-caption-exposure"},e("span",{text:t}),e("div",{class:"balance-stack-track"},fill),e("span",{text:targeted?"+"+n:fmt(n)+" incidental"})));}
            if(!counts.size)comparison.append(e("p",{class:"balance-muted",text:"No added repeats for this source; the scheduled original caption above shows suppression."}));
          }
          epochSelect.addEventListener("change",draw);
          details.append(e("h3",{text:"Caption comparison"}),e("p",{class:"balance-muted",text:"Actual scheduled captions for a source image and the selected epoch."}),comparison);
          out.append(chart,details,e("p",{class:"balance-muted",text:input.images.filter(r=>r.normalized&&r.split==="train").length+" captions normalized in prepared copy · "+input.images.filter(r=>r.split==="excluded").length+" images explicitly excluded."}));
          draw();
          const shortfall=schedule.snapshots.reduce((n,ep)=>n+ep.quotas.reduce((a,q)=>a+q.shortfall,0),0);
          report.textContent=shortfall+" unmet suppression occurrences across the planned schedule.";
          if(opts.mode!=="control"){
            const section=e("div",{class:"balance-section balance-augmentation-preview"},e("strong",{text:"Image augmentation preview"}));
            const note=e("p",{class:"balance-muted",text:plan.allocated?"Only the selected repeat is rendered. Click either image to see the next.":"No targeted repeats were allocated. These examples demonstrate the selected operations only; they will not be added to training."});
            const frame=e("div"),counter=e("span",{class:"balance-muted",text:""});
            let index=0,count=0;
            const prev=btn("Previous",()=>load((index+count-1)%count)),next=btn("Next",()=>load((index+1)%count));
            prev.disabled=next.disabled=true;
            section.append(note,frame,e("div",{class:"balance-line"},prev,counter,next));out.append(section);
            async function load(wanted){
              if(previewingImages||preparing||token!==serial)return false;
              previewingImages=true;previewBtn.disabled=true;prepareBtn.disabled=true;prev.disabled=next.disabled=true;controls.inert=true;
              counter.textContent="Loading image…";
              try{
                const images=await api("/api/dataset_balance/preview_augmentation",{...recipe(pending),previewIndex:wanted});
                if(token!==serial||!c.valid()||signature!==c.signature())return false;
                if(!images.ok)throw Error(images.error||"Augmentation preview failed.");
                count=images.total;
                frame.replaceChildren();
                if(!count){counter.textContent="";frame.append(e("p",{class:"balance-muted",text:images.reason}));return true;}
                index=images.index;
                if(images.planned)pending.previewProofs[String(index)]=images.digest;
                const sample=images.sample,proposal=sample.proposal;
                const row=pending.input.images.find(r=>r.id===sample.source);
                const pair=e("div",{class:"balance-image-pair"});
                for(const [label,url] of [["Original",sample.before],[proposal?"Proposed — not approved":"Augmented",proposal?.after||sample.after]]){
                  const image=btn("",()=>{if(count>1)load((index+1)%count);},"balance-image-next");
                  image.title="Click to view next image";image.setAttribute("aria-label",label+" image; next example");
                  image.append(e("img",{src:url,alt:label+" "+sample.source}),e("span",{text:label}));
                  pair.append(image);
                }
                frame.append(e("p",{class:"balance-muted",text:sample.source}),pair,
                  e("p",{class:"balance-muted",text:sample.applied.length?"Applied: "+sample.applied.join(", "):"No selected operations could be applied to this image."}));
                if(proposal)frame.append(e("p",{class:"balance-muted",text:"Proposed preview: "+proposal.applied.join(", ")+". Crop, rotation and jitter shown here are not yet included in training."}));
                if(row){
                  const manifestRow=s.manifest?.images.find(r=>r.id===sample.source);
                  async function changePermission(key,value){
                    if(previewingImages||preparing||token!==serial||!manifestRow)return;
                    row[key]=value;manifestRow[key]=value;
                    // Permission changes affect every repeat of this source.
                    // Invalidate its old proofs, but preserve other reviewed sources.
                    for(const k of Object.keys(pending.previewProofs))
                      if(plan.additions[Number(k)]?.source===sample.source)delete pending.previewProofs[k];
                    result=null;prepareBtn.disabled=true;
                    if(await load(index)&&token===serial&&c.valid()&&signature===c.signature()){
                      result=pending;prepareBtn.disabled=false;
                      status.textContent="Image review updated. Apply uses only approved transformations.";
                    }
                  }
                  const permissions=e("div",{class:"balance-section"});
                  if(opts.geometry?.crop||opts.geometry?.rotation||opts.geometry?.jitter){
                    const check=e("input",{type:"checkbox","aria-label":"Approve crop for this image"});check.checked=row.centerSafe===true;
                    check.addEventListener("change",()=>changePermission("centerSafe",check.checked));
                    permissions.append(e("label",{class:"balance-line"},e("span",{text:"Approve crop, rotation and jitter for this image (important content stays within central 76%)"}),check));
                  }
                  if(opts.flip){
                    const check=e("input",{type:"checkbox","aria-label":"Approve flip for this image"});check.checked=row.mirrorSafe===true;
                    check.addEventListener("change",()=>changePermission("mirrorSafe",check.checked));
                    permissions.append(e("label",{class:"balance-line"},e("span",{text:"Confirm this image is text-free and mirror-safe"}),check));
                  }
                  if(permissions.children.length)frame.append(permissions);
                }
                if(sample.skipped.length){
                  const reasons=e("details",{},e("summary",{text:"Skipped training operations ("+sample.skipped.length+")"}));
                  for(const item of sample.skipped)reasons.append(e("p",{class:"balance-muted",text:item.operation+": "+item.reason}));
                  frame.append(reasons,btn("Review other sources",()=>show("Review")));
                }
                counter.textContent=(index+1)+" / "+count;
                return true;
              }catch(err){
                if(token===serial){counter.textContent="Preview failed";status.textContent=err.message;}
                return false;
              }finally{
                previewingImages=false;previewBtn.disabled=false;controls.inert=false;
                if(token===serial){prev.disabled=next.disabled=count<2;prepareBtn.disabled=!result;}
              }
            }
            status.textContent="Loading one augmentation example…";
            if(!await load(0))return;
          }
          if(token!==serial||!c.valid()||signature!==c.signature())return;
          result=pending;prepareBtn.disabled=false;
          applyStatus(plan.allocated===0&&opts.mode!=="control"?"Preview ready. Apply will use the caption schedule only; demonstration augmentations are not included.":"Preview ready. Apply prepares the dataset, activates its schedule and returns to Start.","ready");
        };
        current.postMessage({input,options:opts});
      }catch(err){status.textContent=err.message;}
    }
    const previewBtn=btn("Preview Changes",run);
    body.append(config,preview,review);
    dialog.append(e("header",{class:"balance-heading"},icon(),title,close),e("p",{class:"balance-muted",text:"Targeted repetition and randomized tag suppression."}),tabs,body,status,applyProgress,e("footer",{class:"balance-footer"},previewBtn,prepareBtn),e("p",{class:"balance-muted",text:"Original dataset is always preserved."}));
    d.body.append(dialog);active={key:c.key,dialog,invalidate,chips};
    dialog.addEventListener("cancel",ev=>{if(preparing)ev.preventDefault();});
    dialog.addEventListener("close",()=>{cancelLive();invalidate();flush(c.key).catch(()=>{});dialog.remove();if(active?.dialog===dialog)active=null;c.launcher?.focus({preventScroll:true});});
    dialog.addEventListener("keydown",ev=>{if(ev.key!=="Escape")ev.stopPropagation();});
    invalidate();chips();show("Configure");dialog.showModal();queueLive();
  }
  return {state,restore,persist,flush,set,setTarget,clearTarget,mark,options,captionTags,exposureView,draftReview,reviewedInput,icon,open,isOpen:()=>!!active?.dialog.open};
})();
