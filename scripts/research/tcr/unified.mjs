// Offline suppression, deterministic capped caption assignments.
export function unifiedSchedule(input,plan,options={}){
  // Offline, fixed-image, bounded caption pool preview. No trainer or encoder calls.
  const norm=x=>{if(typeof x!=="string"||!x.trim()||/[\r\n,]/.test(x))throw Error("Expected atomic tag");return x.trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ")};
  const cmp=(a,b)=>a<b?-1:a>b?1:0;
  const integer=(x,l,h,n)=>{if(!Number.isSafeInteger(x)||x<l||x>h)throw Error("Invalid "+n);return x};
  const epochs=integer(options.epochs??12,1,100,"epochs"),seed=integer(options.seed??42,0,0xffffffff,"seed"),maxVariants=integer(options.maxVariants??4,1,32,"maxVariants"),strength=integer(options.strength??0,0,100,"suppression strength");
  const scope=options.scope??"derived",rotate=options.rotate!==false;
  if(!["derived","prepared-all"].includes(scope))throw Error("Invalid suppression scope");
  const tags=[...new Set((options.tags??[]).map(norm))].sort(cmp),tagSet=new Set(tags);
  const protectedGlobal=new Set((options.protectedTags??[]).map(norm)),keepFirst=integer(options.keepFirst??1,1,256,"keepFirst");
  const sources=new Map(),entries=[];
  function rowInfo(r){
    const labels=new Map();
    for(const t of r.tags){const k=norm(t);if(!labels.has(k))labels.set(k,t.trim())}
    const keys=[...labels.keys()],optional=new Set((r.optionalTags??[]).map(norm));
    const released=new Set((options.releaseFirstTags??[]).map(norm));
    const core=new Set([...keys.filter(t=>!optional.has(t)),...keys.slice(0,keepFirst).filter((t,i)=>i>0||keys.length===1||!released.has(t)||!tagSet.has(t)),...keys.filter(t=>protectedGlobal.has(t))]);
    return {labels,keys,core};
  }
  for(const r of input.images){
    if(sources.has(r.id))throw Error("Duplicate source");
    sources.set(r.id,r);
    if((r.split??"train")!=="train")continue;
    const {labels,keys,core}=rowInfo(r);
    entries.push({id:"original:"+r.id,source:r.id,kind:"original",base:keys,labels,core,reviewed:r.eligible===true&&scope==="prepared-all"});
  }
  entries.sort((a,b)=>cmp(a.id,b.id));
  const targetSet=new Set(plan.targets);
  for(const [i,a] of plan.additions.entries()){
    const r=sources.get(a.source);
    if(!r||r.eligible!==true||(r.split??"train")!=="train")throw Error("Invalid derivative");
    const {labels,core}=rowInfo(r),base=[...a.tags];
    core.add(a.target);
    for(const t of base)if(targetSet.has(t))core.add(t);
    if(!base.length||!base.every(k=>labels.has(k))||![...core].every(k=>base.includes(k)))throw Error("Derivative conflicts with protected tags");
    entries.push({id:"derived:"+String(i+1).padStart(6,"0"),source:a.source,kind:"derived",base,labels,core,all:[...labels.keys()],reviewed:true});
  }
  if(entries.length*epochs>1500000)throw Error("Preview exceeds research schedule size limit");
  const hash=s=>{let h=2166136261;for(let i=0;i<s.length;i++)h=Math.imul(h^s.charCodeAt(i),16777619);return h>>>0};
  const key=ts=>JSON.stringify(ts),render=(e,ts)=>ts.map(t=>e.labels.get(t)).join(", ");
  // Conservative total pool size counts base and reserved empty caption.
  const reserve=options.reserveEmpty===true?1:0,capacity=maxVariants-reserve;
  if(capacity<1)throw Error("No capacity for original caption");
  const pools=entries.map(e=>new Map([[key(e.base),0]])),poolKeys=entries.map(e=>[e.base]);
  const eligible=new Map(tags.map(t=>[t,[]])),totals=new Map(tags.map(t=>[t,0]));
  for(const [i,e] of entries.entries())for(const t of e.base)if(tagSet.has(t)){
    totals.set(t,totals.get(t)+1);
    if(e.reviewed&&!e.core.has(t)&&e.base.length>1)eligible.get(t).push(i);
  }
  const finalTargets=new Map((options.exposureTargets??[]).map(([t,n])=>[norm(t),integer(n,0,Number.MAX_SAFE_INTEGER,"exposure target")]));
  if([...finalTargets.keys()].some(t=>!tagSet.has(t)))throw Error("Unknown suppression target");
  const baseline=new Map(plan.tags.map(t=>[t.tag,t.baseline]));
  const quotas=new Map(tags.map(t=>{
    if(!options.finalExposure&&!finalTargets.has(t))return [t,Math.floor(eligible.get(t).length*strength/100)];
    const b=baseline.get(t)??0,desired=finalTargets.get(t)??(b-Math.floor(b*strength/100));
    return [t,Math.max(0,totals.get(t)-desired)];
  }));
  const caps=new Map(plan.tags.map(t=>[t.tag,t.cap])),conjs=plan.conjunctions;
  const hit=keys=>{const set=new Set(keys);return conjs.filter(c=>c.tags.every(t=>set.has(t))).map(c=>c.key)};
  const pairCaps=new Map(conjs.map(c=>[c.key,c.cap]));
  const usage=new Map(),snapshots=[],pairId=(i,t)=>JSON.stringify([i,t]);
  let previous=entries.map(e=>key(e.base));
  for(let epoch=1;epoch<=epochs;epoch++){
    const current=entries.map(e=>[...e.base]),removed=new Map(tags.map(t=>[t,0]));
    const order=[...tags].sort((a,b)=>hash(seed+"|"+epoch+"|tag|"+a)-hash(seed+"|"+epoch+"|tag|"+b)||cmp(a,b));
    for(const t of order){
      const candidates=[...eligible.get(t)].sort((i,j)=>(usage.get(pairId(i,t))??0)-(usage.get(pairId(j,t))??0)||
        hash(seed+"|"+epoch+"|"+entries[i].id+"|"+t)-hash(seed+"|"+epoch+"|"+entries[j].id+"|"+t)||i-j);
      for(const i of candidates){
        if(removed.get(t)>=quotas.get(t))break;
        const next=current[i].filter(k=>k!==t);
        if(!next.length||next.length===current[i].length)continue;
        const k=key(next),pool=pools[i];
        if(!pool.has(k)&&pool.size>=capacity)continue;
        current[i]=next;removed.set(t,removed.get(t)+1);
      }
    }
    // Suppression fixes the selected-tag membership for this epoch. Rotate
    // supporting tags on derivatives only, using the SAME pool and joint budgets.
    const ec=new Map(),pc=new Map(),at=(m,k)=>m.get(k)??0;
    const bump=(m,k,d)=>m.set(k,at(m,k)+d);
    const account=(ts,d)=>{for(const t of ts)bump(ec,t,d);for(const k of hit(ts))bump(pc,k,d)};
    for(const [i,e] of entries.entries())if(e.kind==="derived")account(current[i],1);
    for(const [t,n] of ec)if(n>caps.get(t))throw Error("Initial derivative cap violated");
    for(const [k,n] of pc)if(n>pairCaps.get(k))throw Error("Initial conjunction cap violated");
    const feasible=ts=>ts.every(t=>caps.has(t)&&at(ec,t)<caps.get(t))&&hit(ts).every(k=>at(pc,k)<pairCaps.get(k));
    if(rotate){
      const derived=entries.map((e,i)=>({e,i})).filter(x=>x.e.kind==="derived").sort((a,b)=>hash(seed+"|"+epoch+"|"+a.e.id)-hash(seed+"|"+epoch+"|"+b.e.id)||a.i-b.i);
      for(const {e,i} of derived){
        const old=current[i],oldSet=new Set(old);account(old,-1);
        const choices=[],seen=new Set(),offer=ts=>{
          const set=new Set(ts),keys=e.all.filter(t=>set.has(t)),k=key(keys);
          if(seen.has(k)||keys.length>=e.all.length||![...e.core].every(t=>set.has(t))||tags.some(t=>set.has(t)!==oldSet.has(t))||!feasible(keys))return;
          if(!pools[i].has(k)&&pools[i].size>=capacity)return;
          seen.add(k);choices.push(keys);
        };
        offer(old);
        for(const ts of poolKeys[i])offer(ts);
        const missing=e.all.filter(t=>!oldSet.has(t)&&!tagSet.has(t)).slice(0,16);
        const removable=old.filter(t=>!e.core.has(t)&&!tagSet.has(t)).slice(0,16);
        for(const t of missing)offer([...old,t]);
        for(const t of removable){const rest=old.filter(k=>k!==t);offer(rest);for(const u of missing)offer([...rest,u])}
        const score=ts=>ts.reduce((a,t)=>a+(e.core.has(t)?0:1-at(ec,t)/Math.max(1,caps.get(t))),0);
        choices.sort((a,b)=>Number(key(a)===previous[i])-Number(key(b)===previous[i])||score(b)-score(a)||hash(seed+"|"+epoch+"|"+e.id+"|"+key(a))-hash(seed+"|"+epoch+"|"+e.id+"|"+key(b))||cmp(key(a),key(b)));
        const next=choices[0]??old;
        if(!feasible(next))throw Error("No feasible derivative fallback");
        current[i]=next;account(next,1);
      }
    }
    const assignment=current.map((ts,i)=>{
      const k=key(ts),pool=pools[i];
      if(!pool.has(k)){if(pool.size>=capacity)throw Error("Pool capacity invariant");pool.set(k,pool.size);poolKeys[i].push(ts)}
      for(const t of tags)if(entries[i].base.includes(t)&&!ts.includes(t)){
        const p=pairId(i,t);usage.set(p,(usage.get(p)??0)+1);
      }
      return pool.get(k);
    });
    const changed=current.filter((ts,i)=>key(ts)!==previous[i]).length;
    previous=current.map(key);
    snapshots.push({epoch,changed,assignment,captionAdded:[...ec].filter(([,n])=>n>0).sort(([a],[b])=>cmp(a,b)),conjunctionAdded:[...pc].filter(([,n])=>n>0).sort(([a],[b])=>cmp(a,b)),quotas:tags.map(tag=>({tag,baselineOccurrences:totals.get(tag),eligible:eligible.get(tag).length,requested:quotas.get(tag),omitted:removed.get(tag),shortfall:quotas.get(tag)-removed.get(tag)}))});
  }
  return {schema:"tcr-unified-pool-v1",mode:"offline-preview-only",scope,strength,rotate,seed,epochs,maxVariants,reserveEmpty:reserve,selected:tags,entries:entries.map((e,i)=>({id:e.id,source:e.source,kind:e.kind,baseTags:e.base,sourceTags:e.all??e.base,protectedTags:[...e.core].sort(cmp),variants:poolKeys[i].map(tags=>({tags,caption:render(e,tags)}))})),snapshots,limitations:["No cache writes or runtime integration; assignment indices are not Fizgig cache indices.","Prepared-all scope is explicit preview only; source captions never change.","Pool includes base caption and optional reserved empty slot; actual cache accounting needs adapter validation.","Suppression only omits reviewed tags; fixed visual exposure is unchanged.","Derivative rotation preserves suppression membership and shares the same pool and caps."]};
}
