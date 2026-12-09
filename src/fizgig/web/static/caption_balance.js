/* Research-only Dataset Balance; no source writes. */
const CaptionBalance=(()=>{
  const norm=t=>String(t).trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ");
  const states=new Map();
  const state=key=>{
    if(!states.has(key))states.set(key,{marks:new Map(),rep:30,sup:25,epochs:20,slots:4,exposure:false,contrast:false,manifest:null});
    return states.get(key);
  };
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
    if(typeof document!=="undefined")document.querySelectorAll("#captionsGrid [data-balance-tag]").forEach(b=>mark(b,b.dataset.balanceTag,key));
    if(active?.key===key){active.invalidate();active.chips();}
  }
  function options(s){
    return {plan:{strength:s.rep,targetTags:[...s.marks].filter(([,v])=>v==="boost").map(([t])=>t)},
      suppression:{strength:s.sup,tags:[...s.marks].filter(([,v])=>v==="suppress").map(([t])=>t),scope:"prepared-all",epochs:s.epochs,maxVariants:s.slots,reserveEmpty:false},
      mode:(s.exposure||s.contrast)?"photometric":"control",photometric:{exposure:!!s.exposure,contrast:!!s.contrast},epochs:s.epochs};
  }
  function reviewedInput(manifest,items,folder,ext,photo){
    if(ext!==".txt"||!Array.isArray(manifest?.images))throw Error("Import a reviewed .txt image manifest.");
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
        if(!Array.isArray(r.tags)||!r.tags.length||!Array.isArray(r.optionalTags)||typeof it.caption!=="string"||it.caption.trim()!==r.tags.join(", "))throw Error("Caption no longer matches reviewed manifest: "+r.id);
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
    const close=btn("×",()=>dialog.close());close.setAttribute("aria-label","Close Dataset Balance");
    const title=e("h2",{id:"datasetBalanceTitle",text:"Dataset Balance"});
    const tabs=e("nav",{class:"balance-tabs","aria-label":"Dataset balance views"});
    const body=e("div",{class:"balance-body"});
    const config=e("section"),preview=e("section"),review=e("section");
    const views={Configure:config,Preview:preview,Review:review};
    function show(name){
      for(const [k,v] of Object.entries(views))v.hidden=k!==name;
      for(const b of tabs.children)b.setAttribute("aria-pressed",String(b.textContent===name));
    }
    for(const name of Object.keys(views))tabs.append(btn(name,()=>show(name)));
    const status=e("p",{class:"balance-muted",role:"status",text:"Import a reviewed manifest in Review before previewing."});
    const out=e("div"),report=e("p",{class:"balance-muted"});
    let worker=null,result=null,serial=0;
    const save=(name,data)=>{
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+"\n"],{type:"application/json"}));
      e("a",{href:url,download:name}).click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    };
    const exportBtn=btn("Export recipe",()=>{
      if(!result||!c.valid()||result.signature!==c.signature()){invalidate();status.textContent="Dataset changed; preview again.";return;}
      save("tcr-preparation-recipe.json",{schema:"tcr-workbench-recipe-v1",sourceFolder:c.folder,input:result.input,options:result.opts});
      status.textContent="Recipe exported. Original images and captions unchanged.";
    },"btn btn-accent");
    function invalidate(){
      serial++;worker?.terminate();worker=null;result=null;exportBtn.disabled=true;out.replaceChildren();report.textContent="Preview required.";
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
    for(const [prop,label] of [["exposure","Exposure"],["contrast","Contrast"]]){
      const check=e("input",{type:"checkbox","aria-label":label});check.checked=s[prop];
      check.addEventListener("change",()=>{s[prop]=check.checked;invalidate();});
      photoBox.append(e("label",{},check,e("span",{text:label})));
    }
    for(const [label,reason] of [["Crop / zoom","Needs protected-region review"],["Rotation","Needs protected-region review"],["Position jitter","Needs protected-region review"],["Horizontal flip","Needs verified text and mirror-safety review"]]){
      const check=e("input",{type:"checkbox",disabled:"","aria-label":label});
      photoBox.append(e("label",{class:"balance-augment-unavailable",title:reason},check,e("span",{text:label})));
    }
    config.append(e("div",{class:"balance-section"},e("strong",{text:"Augmentation"}),photoBox,
      e("p",{class:"balance-muted",text:"Exposure and contrast apply independently to approved repetitions. Disabled options require additional review integration. No active options uses identical-image repeats."})));
    const advanced=e("details",{},e("summary",{text:"Advanced Options"}));
    for(const [label,prop,min,max] of [["Planned epochs","epochs",1,100],["Total caption slots per image","slots",1,32]]){
      const n=e("input",{type:"number",min:String(min),max:String(max),value:String(s[prop])});
      n.addEventListener("change",()=>{s[prop]=Math.max(min,Math.min(max,Math.round(Number(n.value)||min)));n.value=s[prop];invalidate();});
      advanced.append(e("label",{class:"balance-line"},e("span",{text:label}),n));
    }
    config.append(advanced);
    const file=e("input",{type:"file",accept:".json,application/json","aria-label":"Reviewed manifest"});
    file.addEventListener("change",async()=>{
      invalidate();const token=serial;s.manifest=null;
      try{const data=file.files[0]?JSON.parse(await file.files[0].text()):null;if(token!==serial)return;s.manifest=data;status.textContent=data?"Manifest loaded. Preview validates it.":"No manifest loaded.";}
      catch(err){if(token===serial)status.textContent=err.message;}
    });
    const template=btn("Download review template",()=>{
      save("tcr-review-template.json",{images:c.items().map(it=>({id:it.name,tags:c.tags(it),optionalTags:[],eligible:false,group:"",split:"train",photometricApproved:false}))});
    });
    review.append(e("div",{class:"balance-section"},e("strong",{text:"Source review"}),e("p",{class:"balance-muted",text:"Review optional tags, source groups, eligibility and holdout splits before preparation."}),file,template,report));
    preview.append(out);
    function run(){
      invalidate();show("Preview");const token=serial;
      try{
        if(!c.valid())throw Error("Dataset changed. Reopen Dataset Balance.");
        const opts=options(s),input=reviewedInput(s.manifest,c.items(),c.folder,c.ext,s.exposure||s.contrast),vocab=vocabulary();
        if([...opts.plan.targetTags,...opts.suppression.tags].some(t=>!vocab.has(t)))throw Error("Selected tag no longer exists.");
        const signature=c.signature();status.textContent="Calculating feasible allocation…";
        worker=new Worker("/caption_balance_worker.js",{type:"module"});
        const current=worker;
        current.onerror=()=>{if(token===serial){invalidate();status.textContent="Planner worker could not load.";}};
        current.onmessage=({data})=>{
          if(token!==serial)return;
          current.terminate();worker=null;
          if(data.error){status.textContent=data.error;return;}
          if(!c.valid()||signature!==c.signature()){status.textContent="Dataset changed; preview again.";return;}
          const {plan,schedule}=data;
          result={input,opts,signature};exportBtn.disabled=false;
          out.append(e("strong",{text:plan.baseline+" → "+(plan.baseline+plan.allocated)+" images"}));
          out.append(e("p",{class:"balance-muted",text:plan.allocated+" repetitions · "+plan.unused+" unused budget · "+schedule.entries.reduce((n,x)=>n+x.variants.length,0)+" planned caption slots"}));
          for(const tag of new Set([...opts.plan.targetTags,...opts.suppression.tags])){
            const stat=plan.tags.find(x=>x.tag===tag);
            const counts=schedule.snapshots.map(ep=>ep.assignment.reduce((n,j,i)=>n+Number(schedule.entries[i].variants[j].tags.includes(tag)),0));
            out.append(e("div",{class:"balance-line"},e("span",{text:tag}),e("span",{text:(stat?.baseline??0)+" → "+Math.min(...counts)+"–"+Math.max(...counts)+" / epoch"})));
          }
          const shortfall=schedule.snapshots.reduce((n,ep)=>n+ep.quotas.reduce((a,q)=>a+q.shortfall,0),0);
          report.textContent=shortfall+" unmet suppression occurrences across the planned schedule.";
          status.textContent="Preview ready. Export recipe for the research preparation CLI.";
        };
        current.postMessage({input,options:opts});
      }catch(err){status.textContent=err.message;}
    }
    body.append(config,preview,review);
    dialog.append(e("header",{class:"balance-heading"},icon(),title,close),e("p",{class:"balance-muted",text:"Targeted repetition and randomized tag suppression."}),tabs,body,status,e("footer",{class:"balance-footer"},btn("Preview Changes",run),exportBtn),e("p",{class:"balance-muted",text:"Original dataset is always preserved."}));
    d.body.append(dialog);active={key:c.key,dialog,invalidate,chips};
    dialog.addEventListener("close",()=>{invalidate();dialog.remove();if(active?.dialog===dialog)active=null;c.launcher?.focus({preventScroll:true});});
    dialog.addEventListener("keydown",ev=>{if(ev.key!=="Escape")ev.stopPropagation();});
    invalidate();chips();show("Configure");dialog.showModal();
  }
  return {state,set,mark,options,reviewedInput,icon,open,isOpen:()=>!!active?.dialog.open};
})();
