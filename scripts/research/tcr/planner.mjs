// CPU-only TCR planner. Research, not a trainer module.
export function planTCR(input, options = {}) {
  // CPU-only, pre-training dataset plan. No trainer dependency.
  const cmp=(a,b)=>a<b?-1:a>b?1:0;
  const norm=x=>{if(typeof x!=="string"||!x.trim()||/[\r\n,]/.test(x))throw Error("Expected nonempty single tag");return x.trim().toLowerCase().replace(/_/g," ").replace(/\s+/g," ")};
  const integer=(x,name,min,max)=>{if(!Number.isSafeInteger(x)||x<min||x>max)throw Error("Invalid "+name);return x};
  const strength=integer(options.strength??30,"strength",0,100),maxPercent=integer(options.maxExtraPercent??20,"maxExtraPercent",0,100),perSource=integer(options.perSource??2,"perSource",1,10),minSupport=integer(options.minSupport??3,"minSupport",2,100);
  const scoring=options.scoring??"hybrid",relativeGuard=options.relativeGuard??true,complementary=options.complementary??true;
  if(!["legacy","cabs","hybrid"].includes(scoring)||typeof relativeGuard!=="boolean"||typeof complementary!=="boolean")throw Error("Invalid research scoring");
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
    if(options.budgetMode!=="max-tag"||keys.length===1||!(options.releaseFirstTags??[]).map(norm).includes(keys[0]))optional.delete(keys[0]);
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
  if(options.budgetMode==="max-tag"){
    if(!Array.isArray(options.targetTags))throw Error("Explicit boost targets required");
    const targets=new Set(options.targetTags.map(norm));
    const maximumBudget=[...posts.values()].reduce((m,s)=>Math.max(m,s.size),0);
    const manual=new Map((options.boostTargets??[]).map(([t,n])=>[norm(t),integer(n,"boost exposure target",0,Number.MAX_SAFE_INTEGER)]));
    if([...manual].some(([t,n])=>!targets.has(t)||n<count(t)))throw Error("Invalid individual boost target");
    const globalTargets=new Set([...targets].filter(t=>!manual.has(t)));
    const globalBudget=Math.floor(maximumBudget*strength/100);
    const manualBudget=[...manual].reduce((n,[t,v])=>Math.min(maximumBudget,n+v-count(t)),0);
    const requested=manual.size?Math.min(maximumBudget,(globalTargets.size?globalBudget:0)+manualBudget):globalBudget;
    const eligibleCandidates=rows.filter(r=>r.eligible&&r.keys.some(t=>targets.has(t)));
    // Selected suppression tags that are protected/unreviewed cannot be
    // removed from derivatives. Prefer the lowest unavoidable count for each
    // boost target, preserving group round-robin and the shared repeat budget.
    const suppressed=new Set((options.suppressionTags??[]).map(norm));
    const conflict=r=>r.keys.reduce((n,t)=>n+Number(suppressed.has(t)&&!r.optional.has(t)&&!targets.has(t)),0);
    const costs=new Map(eligibleCandidates.map(r=>[r,conflict(r)])),minByTarget=new Map();
    for(const r of eligibleCandidates)for(const t of r.keys)if(targets.has(t))
      minByTarget.set(t,Math.min(minByTarget.get(t)??Infinity,costs.get(r)));
    const candidates=eligibleCandidates.filter(r=>r.keys.some(t=>targets.has(t)&&costs.get(r)===minByTarget.get(t)));
    const byGroup=new Map();
    for(const r of candidates){
      if(!byGroup.has(r.group))byGroup.set(r.group,[]);
      byGroup.get(r.group).push(r);
    }
    const buckets=[...byGroup].sort(([a],[b])=>cmp(a,b));
    const additions=[],explicit=new Map(),visual=new Map(),sourceCounts=new Map();
    const inc=(map,k)=>map.set(k,(map.get(k)??0)+1);
    const referenceTag=[...posts].filter(([,v])=>v.size===maximumBudget).map(([t])=>t).sort(cmp)[0]??null;
    // Per-target pools are only built for equalizer overrides; the original
    // global-only round-robin remains unchanged.
    const pools=new Map(),cursor=new Map();
    if(manual.size)for(const t of targets){
      const pool=buckets.map(([g,rs])=>[g,rs.filter(r=>r.keys.includes(t)&&costs.get(r)===minByTarget.get(t))]).filter(([,rs])=>rs.length);
      if(pool.length)pools.set(t,pool);
    }
    // Re-evaluate co-target preference only when the set of unmet manual
    // targets changes. Avoid overfilling a satisfied target if alternatives
    // exist, and favor sources that advance multiple still-unmet targets.
    const deficit=t=>Math.max(0,(manual.get(t)??0)-count(t)-(explicit.get(t)??0));
    let poolGeneration="",preferredPools=new Map();
    function preferredPool(t){
      const pending=[...manual.keys()].filter(k=>deficit(k)>0).sort(cmp),generation=JSON.stringify(pending);
      if(generation!==poolGeneration){poolGeneration=generation;preferredPools=new Map();}
      if(preferredPools.has(t))return preferredPools.get(t);
      const unmet=new Set(pending);
      const base=pools.get(t);
      let bestOver=Infinity,bestGain=-1;
      const scored=base.map(([g,rs])=>[g,rs.map(r=>{
        let over=0,gain=0;
        for(const k of r.keys)if(manual.has(k)){if(unmet.has(k))gain++;else over++;}
        if(over<bestOver||over===bestOver&&gain>bestGain){bestOver=over;bestGain=gain;}
        return {r,over,gain};
      })]);
      const preferred=scored.map(([g,rs])=>[g,rs.filter(x=>x.over===bestOver&&x.gain===bestGain).map(x=>x.r)]).filter(([,rs])=>rs.length);
      preferredPools.set(t,preferred);return preferred;
    }
    let globalUsed=0;
    if(buckets.length)for(let i=0;i<requested;i++){
      let group,r,target;
      if(manual.size){
        const pending=[...manual.keys()].filter(t=>pools.has(t)&&deficit(t)>0).sort((a,b)=>deficit(b)-deficit(a)||cmp(a,b));
        const globals=[...globalTargets].filter(t=>pools.has(t)).sort((a,b)=>(explicit.get(a)??0)-(explicit.get(b)??0)||cmp(a,b));
        target=pending[0]??(globalUsed<globalBudget?globals[0]:null);
        if(!target)break;
        if(!pending.length)globalUsed++;
        const pool=preferredPool(target),j=cursor.get(target)??0;cursor.set(target,j+1);
        const bucket=pool[j%pool.length];group=bucket[0];r=bucket[1][Math.floor(j/pool.length)%bucket[1].length];
      }else{
        const bucket=buckets[i%buckets.length];group=bucket[0];r=bucket[1][Math.floor(i/buckets.length)%bucket[1].length];
        target=r.keys.filter(t=>targets.has(t)).sort((a,b)=>(explicit.get(a)??0)-(explicit.get(b)??0)||cmp(a,b))[0];
      }
      const keys=r.keys.filter(t=>!r.optional.has(t)||targets.has(t));
      additions.push({source:r.id,group,target,caption:keys.map(t=>r.labels.get(t)).join(", "),tags:keys,visualProxyTags:r.keys,context:null,contextPrevalence:prevalence(target),augmentation:{status:"not-qualified",flip:false,materialized:false}});
      for(const t of keys)inc(explicit,t);
      for(const t of r.keys)inc(visual,t);
      inc(sourceCounts,group);
    }
    const tags=[...posts].sort(([a],[b])=>cmp(a,b)).map(([tag,ids])=>({
      tag,baseline:ids.size,distinctGroups:groups.get(tag).size,cap:requested,
      captionAdded:explicit.get(tag)??0,visualProxyAdded:visual.get(tag)??0,
      beforeFraction:prevalence(tag),afterCaptionFraction:(ids.size+(explicit.get(tag)??0))/(n+additions.length),
      afterVisualProxyFraction:(ids.size+(visual.get(tag)??0))/(n+additions.length)
    }));
    return {schema:"tcr-pretraining-plan-v1",mode:"plan-only",options:{strength,budgetMode:"max-tag",releaseFirstTags:options.releaseFirstTags??[]},
      baseline:n,maximumBudget,referenceTag,requested,allocated:additions.length,unused:requested-additions.length,
      candidateCount:eligibleCandidates.length,eligibleSources:candidates.length,targets:[...targets].sort(cmp),additions,tags,conjunctions:[],
      sourceCounts:[...sourceCounts].sort(([a],[b])=>cmp(a,b)),
      diagnostics:{reason:!targets.size?"No boost tags selected":!candidates.length?"No eligible sources contain selected boost tags":null,suppressionPreferenceExcluded:eligibleCandidates.length-candidates.length},
      limitations:["Shared additional-image budget equals the highest original tag count at 100% strength.","Only selected or reviewed optional tags can be omitted; other co-occurring concepts may gain exposure.","Counts are not learned model strength."]};
  }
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
  if(options.targetTags!=null&&!Array.isArray(options.targetTags))throw Error("targetTags must be an array");
  const selectedTargets=options.targetTags==null?null:new Set(options.targetTags.map(norm));
  const allowed=t=>selectedTargets===null||selectedTargets.has(t);
  const targets=new Map([...posts].filter(([t])=>allowed(t)&&groups.get(t).size>=minSupport&&prevalence(t)<=0.2&&caps.get(t)>0).map(([t])=>[t,caps.get(t)]));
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
      if(!allowed(t)||groups.get(t).size<minSupport||!caps.get(t)||prevalence(t)>=0.8)continue;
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
  const get=(m,k)=>m.get(k)??0,adjust=(m,k,d)=>m.set(k,get(m,k)+d);
  const account=(c,d)=>{
    for(const t of c.keys)adjust(explicit,t,d);
    for(const t of c.r.keys)adjust(visual,t,d);
    for(const k of c.expPairs)adjust(ep,k,d);
    for(const k of c.visPairs)adjust(vp,k,d);
    adjust(source,c.r.group,d);
  };
  const toAddition=c=>({source:c.r.id,group:c.r.group,target:c.target,caption:c.keys.map(t=>c.r.labels.get(t)).join(", "),tags:c.keys,visualProxyTags:c.r.keys,context:c.cohort,contextPrevalence:c.cp,augmentation:{status:"not-qualified",flip:false,materialized:false}});
  const chosen=[];
  const append=c=>{account(c,1);chosen.push(c);selected.push(toAddition(c))};
  const undo=()=>{account(chosen.pop(),-1);selected.pop()};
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
  // Compute a canonical maximum-strength plan; lower strengths cut only at
  // safe boundaries. Zero strength never runs selection or repair.
  const planningLimit=limit?(complementary?budget:limit):0;
  let lastSafe=0, safeBoundaries=[0];
  if(planningLimit)for(const c of candidates)if(feasible(c))push({c,s:score(c)});
  while(selected.length<planningLimit&&heap.length){
    const {c}=pop();if(!feasible(c))continue;
    const s=score(c);if(heap.length&&better(heap[0],{c,s})){push({c,s});continue}
    if(s<=0)continue;
    append(c);
    if(safePrefix(selected.length)){lastSafe=selected.length;safeBoundaries.push(lastSafe)}
  }
  const beforeGuard=selected.length;
  // Retain the last safe greedy prefix, then search jointly feasible additions.
  while(selected.length>lastSafe)undo();
  const greedyRetained=selected.length;
  let repairGroups=0,repairAdded=0,repairEvaluations=0,repairStop="not-needed";
  const relativeDebt=k=>{
    if(!relativeGuard)return 0;
    let debt=0;
    for(const [t,b] of dominant)debt+=Math.max(0,get(explicit,t)*n-b*k)+Math.max(0,get(visual,t)*n-b*k);
    for(const c of dominantPairs)debt+=Math.max(0,get(ep,c.key)*n-c.baseline*k)+Math.max(0,get(vp,c.key)*n-c.baseline*k);
    return debt;
  };
  // Bounded deterministic beam search. Candidate groups are provisional until
  // every absolute and relative constraint is satisfied. No unbalanced group
  // is committed. A diverse shortlist avoids filling the beam with near-
  // identical dominant-tag signatures. This is a heuristic, not exact.
  const shortlistSize=32,beamWidth=16,maxDepth=6,maxRepairs=32;
  const signature=c=>JSON.stringify([
    dominant.filter(([t])=>c.keys.includes(t)).map(([t])=>t),
    dominant.filter(([t])=>c.r.keys.includes(t)).map(([t])=>t),
    dominantPairs.filter(x=>c.expPairs.includes(x.key)).map(x=>x.key),
    dominantPairs.filter(x=>c.visPairs.includes(x.key)).map(x=>x.key)]);
  const signatures=new Map();
  const sig=c=>{if(!signatures.has(c.order))signatures.set(c.order,signature(c));return signatures.get(c.order)};
  if(complementary&&relativeGuard&&planningLimit>selected.length){
    repairStop="no-feasible-group";
    for(let attempt=0;attempt<maxRepairs&&selected.length<planningLimit;attempt++){
      const ranked=candidates.filter(feasible).map(c=>({c,s:score(c)})).filter(x=>x.s>0)
        .sort((a,b)=>b.s-a.s||a.c.order-b.c.order);
      if(!ranked.length){repairStop="no-absolute-feasible-candidate";break}
      const pool=[],used=new Set(),seenSig=new Set();
      for(const x of ranked){
        const k=sig(x.c);
        if(seenSig.has(k))continue;
        seenSig.add(k);used.add(x.c.order);pool.push(x.c);
        if(pool.length===shortlistSize)break;
      }
      for(const x of ranked){if(pool.length===shortlistSize)break;if(!used.has(x.c.order)){used.add(x.c.order);pool.push(x.c)}}
      pool.sort((a,b)=>a.order-b.order);
      const baseSize=selected.length;
      const baseCoverage=new Set([...targets.keys()].filter(t=>get(explicit,t)>0));
      const baseGroups=new Set([...source].filter(([,v])=>v>0).map(([g])=>g));
      // Compare lexicographically with exact reference: coverage, target
      // occurrences, distinct groups, additions. Score is a stable tie-break.
      function objective(ids){
        const ts=new Set(),gs=new Set();let occ=0,weight=0;
        for(const i of ids){const c=pool[i];if(!baseGroups.has(c.r.group))gs.add(c.r.group);
          for(const t of c.keys)if(targets.has(t)){occ++;if(!baseCoverage.has(t))ts.add(t)}
          weight+=c.cp;
        }
        return [ts.size,occ,gs.size,ids.length,-weight];
      }
      function cmpObj(a,b){for(let i=0;i<a.length;i++)if(a[i]!==b[i])return b[i]-a[i];return 0}
      const tie=(a,b)=>{for(let i=0;i<Math.min(a.ids.length,b.ids.length);i++)if(a.ids[i]!==b.ids[i])return a.ids[i]-b.ids[i];return a.ids.length-b.ids.length};
      let beam=[{ids:[],debt:0,o:[0,0,0,0,0]}],best=null;
      for(let depth=1;depth<=Math.min(maxDepth,planningLimit-baseSize);depth++){
        const next=[];
        for(const state of beam){
          for(const i of state.ids)account(pool[i],1);
          // Nondecreasing indices enumerate multisets; repeated source caps
          // still apply even for the exact same candidate.
          for(let i=state.ids.at(-1)??0;i<pool.length;i++){
            const c=pool[i];if(!feasible(c))continue;
            account(c,1);repairEvaluations++;
            const ids=[...state.ids,i],debt=relativeDebt(baseSize+ids.length),o=objective(ids);
            const node={ids,debt,o};
            if(debt===0&&(!best||cmpObj(o,best.o)<0||(cmpObj(o,best.o)===0&&tie(node,best)<0)))best=node;
            next.push(node);account(c,-1);
          }
          for(let j=state.ids.length-1;j>=0;j--)account(pool[state.ids[j]],-1);
        }
        next.sort((a,b)=>a.debt-b.debt||cmpObj(a.o,b.o)||tie(a,b));
        beam=next.slice(0,beamWidth);
        if(!beam.length)break;
      }
      if(!best){repairStop="no-feasible-group";break}
      // Commit the complete complementary group, recording only safe prefixes.
      for(const i of best.ids){const c=pool[i];if(!feasible(c))throw Error("Complementary group absolute constraint");append(c);if(safePrefix(selected.length))safeBoundaries.push(selected.length)}
      if(!safePrefix(selected.length))throw Error("Complementary group relative constraint");
      repairGroups++;repairAdded+=best.ids.length;
      repairStop=selected.length===planningLimit?"budget-filled":"search-limit";
    }
  }
  const canonicalAllocated=selected.length;
  const requestedBoundary=safeBoundaries.reduce((m,k)=>k<=limit?Math.max(m,k):m,0);
  while(selected.length>requestedBoundary)undo();
  if(!safePrefix(selected.length))throw Error("Final allocation relative constraint");
  const stats=[...posts].sort(([a],[b])=>cmp(a,b)).map(([tag,ids])=>({tag,baseline:ids.size,distinctGroups:groups.get(tag).size,cap:relativeGuard&&ids.size*2>=n?Math.min(caps.get(tag),Math.floor(ids.size*selected.length/n)):caps.get(tag),rawScumble:rawByTag.get(tag)/ids.size,adjustedConcurrence:adjustedByTag.get(tag)/ids.size,captionAdded:get(explicit,tag),visualProxyAdded:get(visual,tag),beforeFraction:prevalence(tag),afterCaptionFraction:(ids.size+get(explicit,tag))/(n+selected.length),afterVisualProxyFraction:(ids.size+get(visual,tag))/(n+selected.length)}));
  return {schema:"tcr-pretraining-plan-v1",mode:"plan-only",...(options.exactAudit===true?{exactModel:{baseline:n,budget:limit,perSource,relativeGuard,targets:[...targets.keys()].sort(cmp),tagCaps:[...caps].map(([tag,cap])=>({tag,cap,baseline:count(tag)})),conjunctions:[...conjunctions.values()],candidates:candidates.map(c=>({source:c.r.id,group:c.r.group,target:c.target,tags:c.keys,visualProxyTags:c.r.keys,explicitPairs:c.expPairs,visualPairs:c.visPairs}))}}:{}),options:{strength,maxExtraPercent:maxPercent,perSource,minSupport,scoring,relativeGuard,complementary},diagnostics:{beforeGuard,guardRemoved:beforeGuard-greedyRetained,greedyRetained,canonicalAllocated,repairGroups,repairAdded,repairEvaluations,repairStop,meanScumble:n?rows.reduce((a,r)=>a+r.scumble,0)/n:0,meanAdjustedConcurrence:n?rows.reduce((a,r)=>a+r.adjusted,0)/n:0},baseline:n,maximumBudget:budget,requested:limit,allocated:selected.length,unused:limit-selected.length,candidateCount:candidates.length,eligibleSources:rows.filter(r=>r.eligible&&r.optional.size).length,targets:[...targets.keys()].sort(cmp),additions:selected,tags:stats,conjunctions:[...conjunctions.values()].sort((a,b)=>cmp(a.key,b.key)).map(x=>({...x,cap:relativeGuard&&x.baseline*2>=n?Math.min(x.cap,Math.floor(x.baseline*selected.length/n)):x.cap,captionAdded:get(ep,x.key),visualProxyAdded:get(vp,x.key)})),sourceCounts:[...source].filter(([,n])=>n>0).sort(([a],[b])=>cmp(a,b)),limitations:["Counts are per prepared entry, not trainer sampling or learned weights.","Visual exposure is a proxy from reviewed source tags, not measured pixels.","Only reviewed optional tags may be omitted; only explicitly eligible sources may be repeated.","Only supplied and candidate-context conjunctions are tracked.","No image operations or export; flips disabled pending qualified text detection and review.","Complementary search is bounded and may miss feasible groups; strength cuts only at safe prefixes of a canonical plan.","All ceilings and rarity rules are provisional CPU research settings."]};
}
