import { planTCR } from "./planner.mjs";
function verifyTCR(planTCR) {
  const assert=(v,m)=>{if(!v)throw Error(m)};
  const fixture=(n=300)=>({images:Array.from({length:n},(_,i)=>{const tags=["trigger",i<n*0.8?"wolf":"fox",i<Math.max(4,n*.04)?"feral":"anthro",i%9===0?"blue eyes":"brown eyes",i%13===0?"red fur":"gray fur","forest"];return {id:"img"+String(i).padStart(5,"0"),tags,optionalTags:tags.slice(1),eligible:true}}),conjunctions:[["wolf","feral"]]});
  function audit(p,input){
    const rows=new Map(input.images.map(r=>[r.id,r])),counts=new Map(),visual=new Map(),sources=new Map(),inc=(m,k)=>m.set(k,(m.get(k)??0)+1);
    assert(p.allocated===p.additions.length&&p.allocated<=p.requested,"total budget");
    for(const a of p.additions){
      const r=rows.get(a.source);assert(r.eligible===true,"eligibility");
      assert(a.tags.includes(a.target)&&a.tags.includes(r.tags[0]),"target or first tag lost");
      assert(a.tags.every(t=>r.tags.includes(t)),"invented tag");
      assert(r.tags.filter(t=>!r.optionalTags.includes(t)).every(t=>a.tags.includes(t)),"required tag lost");
      assert(a.tags.length<r.tags.length,"not targeted");
      assert(!a.augmentation.flip&&!a.augmentation.materialized,"unsafe transform");
      a.tags.forEach(t=>inc(counts,t));r.tags.forEach(t=>inc(visual,t));inc(sources,r.group??r.id);
    }
    for(const t of p.tags){assert(t.captionAdded===(counts.get(t.tag)??0)&&t.visualProxyAdded===(visual.get(t.tag)??0),"count conservation");assert(t.captionAdded<=t.cap&&t.visualProxyAdded<=t.cap,"tag ceiling")}
    for(const v of sources.values())assert(v<=p.options.perSource,"source cap");
    for(const c of p.conjunctions){assert(c.captionAdded===p.additions.filter(a=>c.tags.every(t=>a.tags.includes(t))).length,"conjunction explicit count");assert(c.visualProxyAdded===p.additions.filter(a=>c.tags.every(t=>a.visualProxyTags.includes(t))).length,"conjunction proxy count");assert(c.captionAdded<=c.cap&&c.visualProxyAdded<=c.cap,"conjunction ceiling")}
  }
  const input=fixture(),before=JSON.stringify(input),zero=planTCR(input,{strength:0}),half=planTCR(input,{strength:50}),full=planTCR(input,{strength:100});
  assert(zero.allocated===0&&zero.baseline===300,"zero");audit(full,input);audit(half,input);
  assert(full.allocated>0&&half.allocated<=full.allocated,"nontrivial monotonicity");
  assert(JSON.stringify(half.additions)===JSON.stringify(full.additions.slice(0,half.allocated)),"strength prefix");
  assert(JSON.stringify(input)===before,"input changed");
  assert(JSON.stringify(full)===JSON.stringify(planTCR({...input,images:[...input.images].reverse()},{strength:100})),"order determinism");
  const singleton={images:input.images.map((x,i)=>({...x,tags:[...x.tags,...(i===0?["unique"]:[])],optionalTags:[...x.optionalTags,...(i===0?["unique"]:[])]}))};
  assert(!planTCR(singleton,{strength:100}).targets.includes("unique"),"singleton target");
  const locked={images:input.images.map(x=>({...x,eligible:false}))};assert(planTCR(locked,{strength:100}).allocated===0,"review lock");
  const required={images:input.images.map(x=>({...x,optionalTags:[]}))};assert(planTCR(required,{strength:100}).allocated===0,"no unreviewed omissions");
  const held={images:[...input.images,{id:"holdout",split:"holdout",tags:["unique"],eligible:true}]};assert(planTCR(held,{strength:100}).baseline===300,"holdout isolation");
  const grouped={images:input.images.map(x=>({...x,group:"same"}))};assert(planTCR(grouped,{strength:100}).allocated===0,"duplicate cluster not independent");
  const duplicate={images:[...input.images,input.images[0]]};let rejected=false;try{planTCR(duplicate)}catch{rejected=true}assert(rejected,"duplicate id accepted");
  const large=fixture(15000),start=Date.now(),lp=planTCR(large,{strength:100}),ms=Date.now()-start;
  assert(lp.baseline===15000&&lp.allocated<=lp.requested&&lp.tags.every(t=>t.captionAdded<=t.cap&&t.visualProxyAdded<=t.cap),"large bounds");
  return {small:{baseline:full.baseline,requested:full.requested,allocated:full.allocated,halfAllocated:half.allocated,candidates:full.candidateCount,tags:full.tags.filter(x=>["wolf","feral","blue eyes","red fur"].includes(x.tag))},large:{baseline:lp.baseline,requested:lp.requested,allocated:lp.allocated,candidates:lp.candidateCount,elapsedMs:ms},checks:"Invariant suite passed: zero, accounting, strength prefix, determinism, no mutation, singleton, review eligibility, holdout, duplicate group, duplicate id, large bounds"};
}
console.log(JSON.stringify(verifyTCR(planTCR),null,2));
