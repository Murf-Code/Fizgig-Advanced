// Deterministic, offline caption schedule; no trainer imports.
export function captionSchedule(input, plan, options={}) {
  const epochs=options.epochs??8,seed=options.seed??42,maxVariants=options.maxVariants??8;
  if(!Number.isSafeInteger(maxVariants)||maxVariants<1||maxVariants>32)throw Error("maxVariants must be 1–32");
  if(!Number.isSafeInteger(epochs)||epochs<1||epochs>100)throw Error("epochs must be 1–100");
  if(!Number.isSafeInteger(seed)||seed<0||seed>0xffffffff)throw Error("seed must be uint32");
  if(plan.allocated!==plan.additions.length||epochs*plan.allocated>250000)throw Error("schedule exceeds 250,000 entry-epochs");
  const norm=x=>x.trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ");
  const cmp=(a,b)=>a<b?-1:a>b?1:0;
  const rows=new Map(input.images.map(x=>[x.id,x]));
  const caps=new Map(plan.tags.map(x=>[x.tag,x.cap]));
  const targets=new Set(plan.targets);
  const conjs=plan.conjunctions;
  const byTag=new Map();
  for(const c of conjs){
    const t=c.tags[0];
    if(!byTag.has(t))byTag.set(t,[]);
    byTag.get(t).push(c);
  }
  const hit=keys=>{
    const set=new Set(keys),out=[];
    for(const k of keys)for(const c of byTag.get(k)??[])if(c.tags.every(t=>set.has(t)))out.push(c);
    return out;
  };
  const entries=plan.additions.map((a,i)=>{
    const r=rows.get(a.source);
    if(!r||r.eligible!==true||(r.split??"train")!=="train")throw Error("Unreviewed source");
    const labels=new Map();
    for(const t of r.tags)if(!labels.has(norm(t)))labels.set(norm(t),t.trim());
    const keys=[...labels.keys()],optional=new Set((r.optionalTags??[]).map(norm));
    if(keys.length===1||!(plan.options?.releaseFirstTags??[]).map(norm).includes(keys[0]))optional.delete(keys[0]);
    // Retain every initial co-target, not only the designated primary target.
    const core=new Set([...keys.filter(t=>!optional.has(t)),a.target,...a.tags.filter(t=>targets.has(t))]);
    if(!a.tags.every(t=>labels.has(t))||![...core].every(t=>a.tags.includes(t)))throw Error("Invalid initial variant");
    return {id:"tcr_"+String(i+1).padStart(6,"0"),source:a.source,target:a.target,keys,labels,core,initial:[...a.tags]};
  });
  function hash(s){
    let h=2166136261;for(let i=0;i<s.length;i++)h=Math.imul(h^s.charCodeAt(i),16777619);return h>>>0;
  }
  const variant=(e,keys)=>({id:e.id,source:e.source,target:e.target,tags:keys,caption:keys.map(k=>e.labels.get(k)).join(", ")});
  const counts=new Map(),pairs=new Map();
  const get=(m,k)=>m.get(k)??0,adjust=(m,k,d)=>m.set(k,get(m,k)+d);
  const account=(keys,d)=>{for(const k of keys)adjust(counts,k,d);for(const c of hit(keys))adjust(pairs,c.key,d)};
  const feasible=keys=>keys.every(k=>caps.has(k)&&get(counts,k)<caps.get(k))&&hit(keys).every(c=>get(pairs,c.key)<c.cap);
  const previous=entries.map(e=>e.initial);
  const pools=entries.map(e=>new Set([JSON.stringify(e.initial)]));
  for(const keys of previous){if(!feasible(keys))throw Error("Initial plan exceeds caption ceiling");account(keys,1)}
  const snapshots=[];
  for(let epoch=1;epoch<=epochs;epoch++){
    let changed=0;
    if(epoch>1){
      // Keep images fixed. Rotate only explicitly optional supporting tags.
      // Seeded visitation prevents fixed filename order from dominating scarce budgets.
      const order=entries.map((e,i)=>({i,h:hash(seed+"|"+epoch+"|"+e.id)})).sort((a,b)=>a.h-b.h||a.i-b.i);
      for(const {i} of order){
        const e=entries[i],old=previous[i],oldKey=JSON.stringify(old),set=new Set(old);
        account(old,-1);
        const choices=[],seen=new Set();
        const offer=s=>{
          const keys=e.keys.filter(k=>s.has(k));
          if(keys.length>=e.keys.length||![...e.core].every(k=>s.has(k)))return;
          const key=JSON.stringify(keys);
          if(key===oldKey||seen.has(key)||!feasible(keys)||(!pools[i].has(key)&&pools[i].size>=maxVariants))return;
          seen.add(key);choices.push({keys,key});
        };
        // Bounded single additions/removals plus swaps (max 16x16).
        const missing=e.keys.filter(k=>!set.has(k)).sort((a,b)=>hash(seed+"|"+epoch+"|"+e.id+"|"+a)-hash(seed+"|"+epoch+"|"+e.id+"|"+b)||cmp(a,b)).slice(0,16);
        const removable=old.filter(k=>!e.core.has(k)).slice(0,16);
        for(const a of missing)offer(new Set([...old,a]));
        for(const b of removable){offer(new Set(old.filter(k=>k!==b)));for(const a of missing)offer(new Set([...old.filter(k=>k!==b),a]))}
        // Prefer underused supporting tags, then deterministic seeded diversity.
        const score=x=>x.keys.reduce((s,k)=>s+(e.core.has(k)?0:(1-get(counts,k)/Math.max(1,caps.get(k)))),0);
        choices.sort((a,b)=>score(b)-score(a)||hash(seed+"|"+epoch+"|"+e.id+"|"+a.key)-hash(seed+"|"+epoch+"|"+e.id+"|"+b.key)||cmp(a.key,b.key));
        const next=choices[0]?.keys??old;
        if(!feasible(next))throw Error("No feasible fallback");
        previous[i]=next;pools[i].add(JSON.stringify(next));account(next,1);
        if(JSON.stringify(next)!==oldKey)changed++;
      }
    }
    snapshots.push({epoch,changed,entries:entries.map((e,i)=>variant(e,previous[i])),captionAdded:[...counts].filter(([,v])=>v>0).sort(([a],[b])=>cmp(a,b)),conjunctionAdded:[...pairs].filter(([,v])=>v>0).sort(([a],[b])=>cmp(a,b))});
  }
  return {schema:"tcr-caption-schedule-v1",mode:"offline-preview-only",seed,epochs,maxVariants,entries:entries.length,snapshots,pools:entries.map((e,i)=>({id:e.id,variants:[...pools[i]].map(k=>variant(e,JSON.parse(k)))})),limitations:["Only extra entries vary; original captions and image identities remain fixed.","Ceilings apply per prepared dataset snapshot, not actual training sampler exposures.","No runtime refresh or caption writes are performed by the schedule."]};
}
