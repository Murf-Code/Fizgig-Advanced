// CPU-only TCR planner. Research, not a trainer module.
export function prefixPlanTCR(input, options = {}) {
  // CPU-only, pre-training dataset plan. No trainer dependency.
  const cmp=(a,b)=>a<b?-1:a>b?1:0;
  const norm=x=>{if(typeof x!=="string"||!x.trim()||/[\r\n,]/.test(x))throw Error("Expected nonempty single tag");return x.trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ")};
  const integer=(x,name,min,max)=>{if(!Number.isSafeInteger(x)||x<min||x>max)throw Error("Invalid "+name);return x};
  const strength=integer(options.strength??30,"strength",0,100),maxPercent=integer(options.maxExtraPercent??20,"maxExtraPercent",0,100),perSource=integer(options.perSource??2,"perSource",1,10),minSupport=integer(options.minSupport??3,"minSupport",2,100);
  const scoring=options.scoring??"hybrid",relativeGuard=options.relativeGuard??true;
  if(!["legacy","cabs","hybrid"].includes(scoring)||typeof relativeGuard!=="boolean")throw Error("Invalid research scoring");
  if(!Array.isArray(input.images))throw Error("images array required");
  // A known duplicate/source family must never straddle training and holdout.
  const splits=new Map();
  for(const x of input.images){
    const g=x.group??x.id, split=x.split??"train";
    if(typeof g!=="string"||!g.trim())throw Error("Invalid source group");
    if(split==="excluded")continue;
    if(splits.has(g)&&splits.get(g)!==split)throw Error("Source group crosses train/holdout: "+g);
    splits.set(g,split);
  }
  const ids=new Set(),rows=[];
  for(const x of input.images){
    if(typeof x.id!=="string"||!x.id.trim()||ids.has(x.id))throw Error("Unique image id required");
    ids.add(x.id);
    if(!["train","holdout","excluded"].includes(x.split??"train"))throw Error("Invalid split");
    if((x.split??"train")!=="train")continue;
    if(!Array.isArray(x.tags)||!x.tags.length||x.tags.length>256)throw Error("Require 1–256 reviewed tags: "+x.id);
    const labels=new Map();
    for(const t of x.tags){const k=norm(t);if(!labels.has(k))labels.set(k,t.trim())}
    const keys=[...labels.keys()],optional=new Set((x.optionalTags??[]).map(norm));
    if([...optional].some(t=>!labels.has(t)))throw Error("Optional tag absent: "+x.id);
    optional.delete(keys[0]);
    const group=x.group??x.id;
    if(typeof group!=="string"||!group.trim())throw Error("Invalid source group");
    rows.push({id:x.id,group,labels,keys,optional,eligible:x.eligible===true});
  }
  rows.sort((a,b)=>cmp(a.id,b.id));
  const n=rows.length,budget=Math.floor(n*maxPercent/100),limit=Math.floor(budget*strength/100);
  const posts=new Map(),groups=new Map();
  for(const r of rows)for(const t of r.keys){
    if(!posts.has(t)){posts.set(t,new Set());groups.set(t,new Set())}
    posts.get(t).add(r.id);groups.get(t).add(r.group);
  }
  const count=t=>posts.get(t)?.size??0,prevalence=t=>n?count(t)/n:0;
  // SCUMBLE: log-domain geometric/arithmetic mean ratio of imbalance ratios.
  // The adjusted diagnostic uses distinct source groups and excludes ubiquitous tags;
  // it is deliberately not the published raw SCUMBLE metric.
  const maxSupport=[...posts.values()].reduce((m,x)=>Math.max(m,x.size),1);
  const maxGroups=[...groups.values()].reduce((m,x)=>Math.max(m,x.size),1);
  const concurrence=(keys,adjusted=false)=>{
    if(adjusted)keys=keys.filter(t=>prevalence(t)<0.95);
    if(keys.length<2)return 0;
    const ratios=keys.map(t=>adjusted?maxGroups/groups.get(t).size:maxSupport/count(t));
    return Math.max(0,Math.min(1,1-Math.exp(ratios.reduce((a,b)=>a+Math.log(b),0)/ratios.length)/(ratios.reduce((a,b)=>a+b,0)/ratios.length)));
  };
  const rawByTag=new Map(),adjustedByTag=new Map();
  for(const r of rows){
    r.scumble=concurrence(r.keys);r.adjusted=concurrence(r.keys,true);
    for(const t of r.keys){rawByTag.set(t,(rawByTag.get(t)??0)+r.scumble);adjustedByTag.set(t,(adjustedByTag.get(t)??0)+r.adjusted)}
  }
  // Provisional caps, not established learning or safety limits.
  const capFor=k=>{const p=n?k/n:0;return Math.min(budget,Math.max(Math.floor(budget*p),p<0.5?Math.floor(k*(1-p)*0.5):0))};
  const caps=new Map([...posts].map(([t,s])=>[t,capFor(s.size)]));
  const targets=new Map([...posts].filter(([t])=>groups.get(t).size>=minSupport&&prevalence(t)<=0.2&&caps.get(t)>0).map(([t])=>[t,caps.get(t)]));
  const conjunctions=new Map(),pairKey=ts=>JSON.stringify([...new Set(ts)].sort(cmp));
  function register(ts){
    const key=pairKey(ts),tags=JSON.parse(key);
    if(tags.length<2||tags.length>4)throw Error("Conjunction must have 2–4 distinct tags");
    if(!conjunctions.has(key)){
      const sorted=[...tags].sort((a,b)=>count(a)-count(b)||cmp(a,b));
      let k=0;for(const id of posts.get(sorted[0])??[])if(sorted.every(t=>posts.get(t)?.has(id)))k++;
      conjunctions.set(key,{key,tags,baseline:k,cap:capFor(k)});
    }
    return key;
  }
  for(const ts of input.conjunctions??[])register(ts.map(norm));
  const conditional=new Map(),candidates=[];
  for(const r of rows){
    if(!r.eligible||!r.optional.size)continue;
    const context=r.keys.filter(t=>prevalence(t)>=0.25&&prevalence(t)<0.95).sort((a,b)=>count(b)-count(a)||cmp(a,b))[0];
    const info=[];
    for(const t of r.keys){
      if(groups.get(t).size<minSupport||!caps.get(t)||prevalence(t)>=0.8)continue;
      let cp=prevalence(t),cohort=null;
      if(context&&t!==context&&count(context)>=10){
        const k=pairKey([t,context]);
        if(!conditional.has(k)){
          let joint=0;for(const id of posts.get(t))if(posts.get(context).has(id))joint++;
          conditional.set(k,joint);
        }
        cp=conditional.get(k)/count(context);cohort=context;
      }
      if(prevalence(t)>0.2&&!(cohort&&cp<=0.2))continue;
      targets.set(t,caps.get(t));info.push({t,cp,cohort});
    }
    info.sort((a,b)=>a.cp-b.cp||prevalence(a.t)-prevalence(b.t)||cmp(a.t,b.t));
    const required=r.keys.filter(t=>!r.optional.has(t)),seen=new Set();
    for(const {t,cp,cohort} of info.slice(0,4)){
      const partner=info.find(x=>x.t!==t&&r.optional.has(x.t));
      for(const extra of [[],partner?[partner.t]:[]]){
        const keep=new Set([...required,t,...extra]),keys=r.keys.filter(k=>keep.has(k));
        if(keys.length===r.keys.length)continue;
        const sig=JSON.stringify(keys);if(seen.has(sig))continue;seen.add(sig);
        if(cohort)register([t,cohort]);
        candidates.push({r,keys,target:t,cp,cohort,order:candidates.length});
      }
    }
  }
  const indexed=new Map();
  for(const item of conjunctions.values()){
    const first=[...item.tags].sort((a,b)=>count(a)-count(b)||cmp(a,b))[0];
    if(!indexed.has(first))indexed.set(first,[]);
    indexed.get(first).push(item);
  }
  function present(keys){
    const set=new Set(keys),out=[];
    for(const t of set)for(const item of indexed.get(t)??[])if(item.tags.every(k=>set.has(k)))out.push(item.key);
    return out;
  }
  for(const c of candidates){c.expPairs=present(c.keys);c.visPairs=present(c.r.keys)}
  const explicit=new Map(),visual=new Map(),ep=new Map(),vp=new Map(),source=new Map(),selected=[];
  const get=(m,k)=>m.get(k)??0,inc=(m,k)=>m.set(k,get(m,k)+1);
  const feasible=c=>get(source,c.r.group)<perSource&&c.keys.every(t=>get(explicit,t)<caps.get(t))
    &&c.r.keys.every(t=>get(visual,t)<caps.get(t))
    &&c.expPairs.every(k=>get(ep,k)<conjunctions.get(k).cap)
    &&c.visPairs.every(k=>get(vp,k)<conjunctions.get(k).cap)
    &&get(explicit,c.target)<targets.get(c.target);
  const score=c=>{
    let gain=0;
    for(const t of c.keys)if(targets.has(t)){
      const rarity=scoring==="legacy"?1-prevalence(t):Math.min(4,Math.sqrt(maxSupport/count(t)));
      gain+=rarity*Math.max(0,1-get(explicit,t)/targets.get(t));
    }
    const context=scoring==="legacy"?0.25*(1-c.cp):0.35*(1-c.cp);
    const concurrenceBonus=scoring==="hybrid"?0.5*c.r.adjusted:0;
    return (gain+context+concurrenceBonus)/(1+get(source,c.r.group))-0.05*c.keys.reduce((s,t)=>s+prevalence(t),0);
  };
  // Scores only decrease as exposure rises; lazy heap stores upper bounds.
  const heap=[],better=(a,b)=>a.s>b.s||(a.s===b.s&&a.c.order<b.c.order);
  function push(x){let i=heap.length;heap.push(x);while(i){const p=(i-1)>>1;if(!better(heap[i],heap[p]))break;[heap[i],heap[p]]=[heap[p],heap[i]];i=p}}
  function pop(){const top=heap[0],last=heap.pop();if(heap.length){heap[0]=last;let i=0;for(;;){let j=i*2+1;if(j>=heap.length)break;if(j+1<heap.length&&better(heap[j+1],heap[j]))j++;if(!better(heap[j],heap[i]))break;[heap[i],heap[j]]=[heap[j],heap[i]];i=j}}return top}
  const dominant=[...posts].filter(([,ids])=>ids.size*2>=n).map(([t,ids])=>[t,ids.size]);
  const dominantPairs=[...conjunctions.values()].filter(c=>c.baseline*2>=n);
  // A prefix is admissible only if actual added entries do not raise the prevalence
  // of any dominant tag/conjunction, in either caption or source-tag proxy counts.
  // Integer cross-products avoid rounding at equality. A shortfall is acceptable.
  const safePrefix=k=>!relativeGuard||(
    dominant.every(([t,b])=>get(explicit,t)*n<=b*k&&get(visual,t)*n<=b*k)&&
    dominantPairs.every(c=>get(ep,c.key)*n<=c.baseline*k&&get(vp,c.key)*n<=c.baseline*k));
  let lastSafe=0;
  if(limit)for(const c of candidates)if(feasible(c))push({c,s:score(c)});
  while(selected.length<limit&&heap.length){
    const {c}=pop();if(!feasible(c))continue;
    const s=score(c);if(heap.length&&better(heap[0],{c,s})){push({c,s});continue}
    if(s<=0)continue;
    for(const t of c.keys)inc(explicit,t);for(const t of c.r.keys)inc(visual,t);
    for(const k of c.expPairs)inc(ep,k);for(const k of c.visPairs)inc(vp,k);
    inc(source,c.r.group);
    selected.push({source:c.r.id,group:c.r.group,target:c.target,caption:c.keys.map(t=>c.r.labels.get(t)).join(", "),tags:c.keys,visualProxyTags:c.r.keys,context:c.cohort,contextPrevalence:c.cp,augmentation:{status:"not-qualified",flip:false,materialized:false}});
    if(safePrefix(selected.length))lastSafe=selected.length;
  }
  const beforeGuard=selected.length;
  // Roll back to the longest feasible prefix. Prefix semantics retain monotonic strength,
  // although a feasible non-prefix solution could exist (not a global optimum).
  while(selected.length>lastSafe){
    const a=selected.pop();
    for(const t of a.tags)explicit.set(t,get(explicit,t)-1);
    for(const t of a.visualProxyTags)visual.set(t,get(visual,t)-1);
    for(const k of present(a.tags))ep.set(k,get(ep,k)-1);
    for(const k of present(a.visualProxyTags))vp.set(k,get(vp,k)-1);
    source.set(a.group,get(source,a.group)-1);
  }
  const stats=[...posts].sort(([a],[b])=>cmp(a,b)).map(([tag,ids])=>({tag,baseline:ids.size,distinctGroups:groups.get(tag).size,cap:relativeGuard&&ids.size*2>=n?Math.min(caps.get(tag),Math.floor(ids.size*selected.length/n)):caps.get(tag),rawScumble:rawByTag.get(tag)/ids.size,adjustedConcurrence:adjustedByTag.get(tag)/ids.size,captionAdded:get(explicit,tag),visualProxyAdded:get(visual,tag),beforeFraction:prevalence(tag),afterCaptionFraction:(ids.size+get(explicit,tag))/(n+selected.length),afterVisualProxyFraction:(ids.size+get(visual,tag))/(n+selected.length)}));
  return {schema:"tcr-pretraining-plan-v1",mode:"plan-only",...(options.exactAudit===true?{exactModel:{baseline:n,budget:limit,perSource,relativeGuard,targets:[...targets.keys()].sort(cmp),tagCaps:[...caps].map(([tag,cap])=>({tag,cap,baseline:count(tag)})),conjunctions:[...conjunctions.values()],candidates:candidates.map(c=>({source:c.r.id,group:c.r.group,target:c.target,tags:c.keys,visualProxyTags:c.r.keys,explicitPairs:c.expPairs,visualPairs:c.visPairs}))}}:{}),options:{strength,maxExtraPercent:maxPercent,perSource,minSupport,scoring,relativeGuard},diagnostics:{beforeGuard,guardRemoved:beforeGuard-selected.length,meanScumble:n?rows.reduce((a,r)=>a+r.scumble,0)/n:0,meanAdjustedConcurrence:n?rows.reduce((a,r)=>a+r.adjusted,0)/n:0},baseline:n,maximumBudget:budget,requested:limit,allocated:selected.length,unused:limit-selected.length,candidateCount:candidates.length,eligibleSources:rows.filter(r=>r.eligible&&r.optional.size).length,targets:[...targets.keys()].sort(cmp),additions:selected,tags:stats,conjunctions:[...conjunctions.values()].sort((a,b)=>cmp(a.key,b.key)).map(x=>({...x,cap:relativeGuard&&x.baseline*2>=n?Math.min(x.cap,Math.floor(x.baseline*selected.length/n)):x.cap,captionAdded:get(ep,x.key),visualProxyAdded:get(vp,x.key)})),sourceCounts:[...source].filter(([,n])=>n>0).sort(([a],[b])=>cmp(a,b)),limitations:["Counts are per prepared entry, not trainer sampling or learned weights.","Visual exposure is a proxy from reviewed source tags, not measured pixels.","Only reviewed optional tags may be omitted; only explicitly eligible sources may be repeated.","Only supplied and candidate-context conjunctions are tracked.","No image operations or export; flips disabled pending qualified text detection and review.","All ceilings and rarity rules are provisional CPU research settings."]};
}
