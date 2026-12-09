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
      const s={marks:new Map(),rep:30,sup:25,epochs:20,slots:4,exposure:false,contrast:false,crop:false,rotation:false,jitter:false,flip:false,manifest:null};
      try{
        const saved=savedSettings.has(key)?savedSettings.get(key):JSON.parse(localStorage.getItem(storageKey(key))||"null");
        if(saved){
          for(const [k,min,max] of [["rep",0,100],["sup",0,100],["epochs",1,100],["slots",1,32]])
            if(Number.isInteger(saved[k])&&saved[k]>=min&&saved[k]<=max)s[k]=saved[k];
          for(const k of ["exposure","contrast","crop","rotation","jitter","flip"])if(typeof saved[k]==="boolean")s[k]=saved[k];
          if(Array.isArray(saved.marks))for(const pair of saved.marks)
            if(Array.isArray(pair)&&typeof pair[0]==="string"&&["boost","suppress"].includes(pair[1]))
              s.marks.set(norm(pair[0]),pair[1]);
        }
      }catch(_){}
      states.set(key,s);
    }
    return states.get(key);
  };
  function persist(key){
    const s=state(key);
    const value={marks:[...s.marks],rep:s.rep,sup:s.sup,epochs:s.epochs,slots:s.slots,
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
    if(mode==="reset")s.marks.delete(t);
    else if(mode==="boost"||mode==="suppress")s.marks.set(t,mode);
    else throw Error("Invalid balance action");
    persist(key);
    if(typeof document!=="undefined")document.querySelectorAll("#captionsGrid [data-balance-tag]").forEach(b=>mark(b,b.dataset.balanceTag,key));
    if(active?.key===key){active.invalidate();active.chips();}
  }
  function options(s){
    return {plan:{strength:s.rep,targetTags:[...s.marks].filter(([,v])=>v==="boost").map(([t])=>t)},
      suppression:{strength:s.sup,tags:[...s.marks].filter(([,v])=>v==="suppress").map(([t])=>t),scope:"prepared-all",epochs:s.epochs,maxVariants:s.slots,reserveEmpty:false},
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
  function draftReview(items,marks,photo){
    const suppressed=new Set([...marks].filter(([,mode])=>mode==="suppress").map(([tag])=>norm(tag)));
    return {images:items.map(it=>{
      const caption=typeof it.caption==="string"?it.caption.trim():"";
      const tags=captionTags(caption);
      const issue=!tags.length?"Missing or empty caption":tags.length>256?"More than 256 distinct tags":"";
      return {id:it.name,tags,sourceCaption:caption,issue,normalized:!!tags.length&&caption!==tags.join(", "),
        optionalTags:tags.slice(1).filter(t=>suppressed.has(norm(t))),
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
    }
    for(const name of Object.keys(views))tabs.append(btn(name,()=>show(name)));
    const status=e("p",{class:"balance-muted",role:"status",text:"Choose your tags and augmentations, then preview."});
    const out=e("div"),report=e("p",{class:"balance-muted"});
    let worker=null,result=null,serial=0,preparing=false,previewingImages=false;
    const recipe=r=>({schema:"tcr-workbench-recipe-v2",sourceFolder:c.folder,input:r.input,options:r.opts,plan:r.plan,schedule:r.schedule,legacy:r.legacy,previewDigest:r.previewDigest});
    const prepareBtn=btn("Apply",async()=>{
      if(preparing||previewingImages||!result||!c.valid()||result.signature!==c.signature()){invalidate();status.textContent="Dataset changed; preview again.";return;}
      try{c.beforeApply?.();}catch(err){status.textContent=err.message;return;}
      const preparedResult=result;
      preparing=true;prepareBtn.disabled=true;previewBtn.disabled=true;close.disabled=true;
      config.inert=true;review.inert=true;tabs.inert=true;
      status.textContent="Preparing a separate dataset. Source files are unchanged.";
      try{
        const r=await api("/api/dataset_balance/prepare",recipe(preparedResult));
        if(!r.ok)throw Error(r.error||"Preparation failed.");
        if(!c.valid()||preparedResult.signature!==c.signature())throw Error("Dataset changed during preparation. No training settings were changed.");
        persist(c.key);
        await flush(c.key);
        c.onPrepared(r);
        dialog.close();
      }catch(err){status.textContent=err.message;}
      finally{
        preparing=false;prepareBtn.disabled=!result;previewBtn.disabled=false;close.disabled=false;
        config.inert=false;review.inert=false;tabs.inert=false;
      }
    },"btn btn-accent");
    function invalidate(){
      persist(c.key);serial++;worker?.terminate();worker=null;result=null;prepareBtn.disabled=true;out.replaceChildren();report.textContent="Preview required.";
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
      return e("div",{class:"balance-slider"},e("div",{class:"balance-line"},e("strong",{text:label}),val),r);
    }
    function addTag(mode){
      const f=e("input",{type:"search",placeholder:"Enter a tag","aria-label":mode==="boost"?"Tag to boost":"Tag to suppress"});
      const add=()=>{const t=norm(f.value);if(!vocabulary().has(t)){status.textContent="Tag not found in this dataset.";return;}set(c.key,t,mode);f.value="";status.textContent="Tag assignment updated.";};
      f.addEventListener("keydown",ev=>{if(ev.key==="Enter"){ev.preventDefault();add();}});
      return e("div",{class:"balance-line"},f,btn("Add",add));
    }
    config.append(e("div",{class:"balance-section"},slider("Repetition Strength","rep"),e("p",{class:"balance-muted",text:"Targeted repetitions within exposure limits."}),e("strong",{text:"Target concepts"}),boost,addTag("boost")));
    config.append(e("div",{class:"balance-section"},slider("Suppression Strength","sup"),e("p",{class:"balance-muted",text:"Omit eligible tag occurrences across epochs."}),e("strong",{text:"Suppressed tags"}),sup,addTag("suppress")));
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
    const reviewKey=()=>JSON.stringify([c.signature(),[...s.marks].sort(),s.exposure,s.contrast]);
    function ensureReview(){
      if(!s.manifest||s.reviewKey!==reviewKey()){
        s.manifest=draftReview(c.items(),s.marks,s.exposure||s.contrast);
        s.reviewKey=reviewKey();page=0;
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
        const draft=draftReview(c.items(),s.marks,s.exposure||s.contrast);
        reviewedInput(draft,c.items(),c.folder,c.ext,s.exposure||s.contrast);
        s.manifest=draft;s.reviewKey=reviewKey();page=0;invalidate();reviewRows();
        status.textContent="Review created. Correct groups, splits and source permissions as needed, then preview.";
      }catch(err){status.textContent=err.message;}
    });
    review.append(e("div",{class:"balance-section"},e("strong",{text:"Optional source review"}),
      e("p",{class:"balance-muted",text:"Preview treats your selected suppressed tags as optional, except the first tag. Each image initially has its own source group. Use this review only to correct eligibility, group near-duplicates, or exclude pictures."}),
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
          const {plan,schedule,legacy}=data;
          const pending={input,opts,signature,plan,schedule,legacy};
          const total=plan.baseline+plan.allocated,slots=schedule.entries.reduce((n,x)=>n+x.variants.length,0);
          const metric=(label,value)=>e("div",{},e("strong",{text:String(value)}),e("span",{class:"balance-muted",text:label}));
          out.append(e("div",{class:"balance-metrics"},metric("Original images",plan.baseline),metric("Prepared images",total),metric("Added repeats",plan.allocated),metric("Caption slots",slots)),
            e("p",{class:"balance-muted",text:input.images.filter(r=>r.normalized&&r.split==="train").length+" captions normalized in prepared copy · "+input.images.filter(r=>r.split==="excluded").length+" images explicitly excluded."}),
            e("p",{class:"balance-muted",text:plan.unused+" unused repeat budget · "+schedule.epochs+" planned epochs. Counts are planned, not learned model strength."}));
          function scale(label,lo,hi,color,detail){
            const bar=e("span",{class:"balance-scale-fill "+color});
            bar.style.width=Math.max(0,Math.min(100,hi))+"%";
            const range=e("span",{class:"balance-scale-range"});
            range.style.left=Math.max(0,Math.min(100,lo))+"%";
            range.style.width=Math.max(0,Math.min(100,hi)-Math.min(100,lo))+"%";
            const fmt=n=>n.toFixed(1).replace(/\.0$/,"")+"%";
            return e("div",{class:"balance-scale-row"},e("div",{class:"balance-line"},e("span",{text:label}),e("span",{text:fmt(lo)+(hi!==lo?"–"+fmt(hi):"")})),
              e("div",{class:"balance-scale-track",role:"img","aria-label":label+": "+fmt(lo)+(hi!==lo?" to "+fmt(hi):"")},bar,range),
              e("div",{class:"balance-muted",text:detail}));
          }
          for(const tag of new Set([...opts.plan.targetTags,...opts.suppression.tags])){
            const stat=plan.tags.find(x=>x.tag===tag);
            const before=stat?.baseline??0,counts=schedule.snapshots.map(ep=>ep.assignment.reduce((n,j,i)=>n+Number(schedule.entries[i].variants[j].tags.includes(tag)),0));
            const min=Math.min(...counts),max=Math.max(...counts),visual=before+(stat?.visualProxyAdded??0);
            const frac=(n,d)=>d?100*n/d:0,mode=opts.plan.targetTags.includes(tag)?"boost":"suppress";
            const card=e("div",{class:"balance-section balance-tag-preview"},
              e("div",{class:"balance-line"},e("strong",{text:tag}),e("span",{class:"balance-preview-mode "+mode,text:mode==="boost"?"Boost":"Suppress"})),
              scale("Original caption exposure",frac(before,plan.baseline),frac(before,plan.baseline),"before",before+" / "+plan.baseline+" images"),
              scale("Planned caption exposure",frac(min,total),frac(max,total),mode,min+"–"+max+" / "+total+" per epoch"),
              scale("Image exposure estimate",frac(visual,total),frac(visual,total),"visual",visual+" / "+total+" (source-tag proxy)"));
            card.append(e("div",{class:"balance-scale-axis"},e("span",{text:"0%"}),e("span",{text:"25%"}),e("span",{text:"50%"}),e("span",{text:"75%"}),e("span",{text:"100%"})));
            out.append(card);
          }
          const shortfall=schedule.snapshots.reduce((n,ep)=>n+ep.quotas.reduce((a,q)=>a+q.shortfall,0),0);
          report.textContent=shortfall+" unmet suppression occurrences across the planned schedule.";
          if(opts.mode!=="control"){
            previewingImages=true;previewBtn.disabled=true;
            status.textContent="Rendering the actual planned repetitions…";
            try{
              const images=await api("/api/dataset_balance/preview_augmentation",recipe(pending));
              if(token!==serial||!c.valid()||signature!==c.signature())return;
              if(!images.ok)throw Error(images.error||"Augmentation preview failed.");
              pending.previewDigest=images.digest;
              const section=e("div",{class:"balance-section"},e("strong",{text:"Image augmentation preview"}));
              section.append(e("p",{class:"balance-muted",text:Object.entries(images.applied).map(([k,n])=>k+": "+n).join(" · ")||"No image operations applied."}));
              if(Object.keys(images.skipped).length){
                section.append(e("p",{class:"balance-muted",text:"Skipped: "+Object.entries(images.skipped).map(([k,n])=>k+": "+n).join(" · ")}));
                const reasons=e("details",{},e("summary",{text:"Why transformations were skipped"}));
                for(const [reason,n] of Object.entries(images.reasons))reasons.append(e("p",{class:"balance-muted",text:n+" × "+reason}));
                section.append(reasons,btn("Review crop / flip permissions",()=>show("Review")));
              }
              for(const sample of images.examples){
                section.append(e("p",{class:"balance-muted",text:sample.source+" · "+(sample.applied.join(", ")||"unchanged")}),
                  e("div",{class:"balance-image-pair"},
                    e("div",{},e("img",{src:sample.before,alt:"Original "+sample.source}),e("span",{text:"Original"})),
                    e("div",{},e("img",{src:sample.after,alt:"Prepared "+sample.source}),e("span",{text:"Prepared"}))));
              }
              out.append(section);
            }catch(err){
              if(token===serial)status.textContent=err.message;
              return;
            }finally{previewingImages=false;previewBtn.disabled=false;}
          }
          if(token!==serial||!c.valid()||signature!==c.signature())return;
          result=pending;prepareBtn.disabled=false;
          status.textContent="Apply creates a separate prepared dataset, enables the schedule and returns to Start. Validation holdout will be off for this fixed schedule.";
        };
        current.postMessage({input,options:opts});
      }catch(err){status.textContent=err.message;}
    }
    const previewBtn=btn("Preview Changes",run);
    body.append(config,preview,review);
    dialog.append(e("header",{class:"balance-heading"},icon(),title,close),e("p",{class:"balance-muted",text:"Targeted repetition and randomized tag suppression."}),tabs,body,status,e("footer",{class:"balance-footer"},previewBtn,prepareBtn),e("p",{class:"balance-muted",text:"Original dataset is always preserved."}));
    d.body.append(dialog);active={key:c.key,dialog,invalidate,chips};
    dialog.addEventListener("cancel",ev=>{if(preparing)ev.preventDefault();});
    dialog.addEventListener("close",()=>{invalidate();flush(c.key).catch(()=>{});dialog.remove();if(active?.dialog===dialog)active=null;c.launcher?.focus({preventScroll:true});});
    dialog.addEventListener("keydown",ev=>{if(ev.key!=="Escape")ev.stopPropagation();});
    invalidate();chips();show("Configure");dialog.showModal();
  }
  return {state,restore,persist,flush,set,mark,options,captionTags,draftReview,reviewedInput,icon,open,isOpen:()=>!!active?.dialog.open};
})();
