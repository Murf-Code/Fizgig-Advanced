// Offline suppression, deterministic capped caption assignments.
export function suppressionSchedule(input,plan,options={}){
  // Offline, fixed-image, bounded caption pool preview. No trainer or encoder calls.
  const norm=x=>{if(typeof x!=="string"||!x.trim()||/[\r\n,]/.test(x))throw Error("Expected atomic tag");return x.trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ")};
  const cmp=(a,b)=>a<b?-1:a>b?1:0;
  const integer=(x,l,h,n)=>{if(!Number.isSafeInteger(x)||x<l||x>h)throw Error("Invalid "+n);return x};
  const epochs=integer(options.epochs??12,1,100,"epochs"),seed=integer(options.seed??42,0,0xffffffff,"seed"),maxVariants=integer(options.maxVariants??4,1,32,"maxVariants"),strength=integer(options.strength??0,0,100,"suppression strength");
  const scope=options.scope??"derived";
  if(!["derived","prepared-all"].includes(scope))throw Error("Invalid suppression scope");
  const tags=[...new Set((options.tags??[]).map(norm))].sort(cmp),tagSet=new Set(tags);
  const protectedGlobal=new Set((options.protectedTags??[]).map(norm)),keepFirst=integer(options.keepFirst??1,1,256,"keepFirst");
  const sources=new Map(),entries=[];
  function rowInfo(r){
    const labels=new Map();
    for(const t of r.tags){const k=norm(t);if(!labels.has(k))labels.set(k,t.trim())}
    const keys=[...labels.keys()],optional=new Set((r.optionalTags??[]).map(norm));
    const core=new Set([...keys.filter(t=>!optional.has(t)),...keys.slice(0,keepFirst),...keys.filter(t=>protectedGlobal.has(t))]);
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
    entries.push({id:"derived:"+String(i+1).padStart(6,"0"),source:a.source,kind:"derived",base,labels,core,reviewed:true});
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
  const quotas=new Map(tags.map(t=>[t,Math.floor(eligible.get(t).length*strength/100)]));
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
    snapshots.push({epoch,changed,assignment,quotas:tags.map(tag=>({tag,baselineOccurrences:totals.get(tag),eligible:eligible.get(tag).length,requested:quotas.get(tag),omitted:removed.get(tag),shortfall:quotas.get(tag)-removed.get(tag)}))});
  }
  return {schema:"tcr-suppression-pool-v1",mode:"offline-preview-only",scope,strength,seed,epochs,maxVariants,reserveEmpty:reserve,selected:tags,entries:entries.map((e,i)=>({id:e.id,source:e.source,kind:e.kind,baseTags:e.base,protectedTags:[...e.core].sort(cmp),variants:poolKeys[i].map(tags=>({tags,caption:render(e,tags)}))})),snapshots,limitations:["No cache writes or runtime integration; assignment indices are not Fizgig cache indices.","Prepared-all scope is explicit preview only; source captions never change.","Pool includes base caption and optional reserved empty slot; actual cache accounting needs adapter validation.","Suppression only omits reviewed tags; fixed visual exposure is unchanged.","No simultaneous supporting-tag rotation in this suppression arm."]};
}
