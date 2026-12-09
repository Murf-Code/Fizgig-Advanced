import { planTCR } from "./planner.mjs";
import { prefixPlanTCR } from "./planner_v2.mjs";
import { exactSmall } from "./exact.mjs";
function compareGroups(plan,old,exact){
 const assert=(x,m)=>{if(!x)throw Error(m)};
 const original=seed=>({images:Array.from({length:30},(_,i)=>{const tags=["trigger",i%2?"wolf":"fox",i<6?"feral":"anthro",((i+seed)%7<3)?"blue":"brown",((i*3+seed)%11<4)?"red":"gray"];return {id:"img"+i,tags,optionalTags:tags.slice(1),eligible:i<8}}),conjunctions:[["wolf","feral"]]});
 const random=seed=>{let s=seed+1;const rng=()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296};return {images:Array.from({length:30},(_,i)=>{const tags=["trigger",rng()<.55?"wolf":"fox",rng()<.22?"feral":"anthro",rng()<.2?"blue":"brown",rng()<.18?"red":"gray",rng()<.3?"snow":"forest"];return {id:"img"+i,tags,optionalTags:tags.slice(1),eligible:i<9}}),conjunctions:[["wolf","feral"],["anthro","forest"]]}};
 const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const cmp=(a,b)=>{for(let i=0;i<a.length;i++)if(a[i]!==b[i])return Math.sign(a[i]-b[i]);return 0};
 function audit(data,p){
  assert(p.allocated===p.additions.length&&p.allocated<=p.requested,"dataset budget");
  const byId=new Map(data.images.map(r=>[r.id,r])),e=new Map(),v=new Map(),g=new Map(),inc=(m,k)=>m.set(k,(m.get(k)??0)+1);
  for(const a of p.additions){const r=byId.get(a.source);assert(r?.eligible&&a.tags.includes(a.target)&&a.tags.includes(r.tags[0])&&a.tags.every(t=>r.tags.includes(t)),"source or target");assert(r.tags.filter(t=>!r.optionalTags.includes(t)).every(t=>a.tags.includes(t)),"required tag");a.tags.forEach(t=>inc(e,t));r.tags.forEach(t=>inc(v,t));inc(g,r.group??r.id)}
  assert([...g.values()].every(n=>n<=p.options.perSource),"source cap");
  for(const t of p.tags){assert((e.get(t.tag)??0)===t.captionAdded&&(v.get(t.tag)??0)===t.visualProxyAdded,"counts");assert(t.captionAdded<=t.cap&&t.visualProxyAdded<=t.cap,"tag cap");if(t.baseline*2>=p.baseline)assert(t.captionAdded*p.baseline<=t.baseline*p.allocated&&t.visualProxyAdded*p.baseline<=t.baseline*p.allocated,"relative tag guard")}
  for(const c of p.conjunctions){const ex=p.additions.filter(a=>c.tags.every(t=>a.tags.includes(t))).length,vi=p.additions.filter(a=>c.tags.every(t=>a.visualProxyTags.includes(t))).length;assert(ex===c.captionAdded&&vi===c.visualProxyAdded&&ex<=c.cap&&vi<=c.cap,"pair cap");if(c.baseline*2>=p.baseline)assert(ex*p.baseline<=c.baseline*p.allocated&&vi*p.baseline<=c.baseline*p.allocated,"relative pair guard")}
 }
 const results=[];
 for(const [kind,count,maker] of [["original",12,original],["random",60,random]])for(let seed=0;seed<count;seed++){
  const data=maker(seed),opts={strength:100,maxExtraPercent:20,exactAudit:true},a=old(data,opts),b=plan(data,opts);
  audit(data,b);
  assert(b.candidateCount<=30,"fixture escaped exact audit size");
  const x=exact(a.exactModel,a.additions),y=exact(b.exactModel,b.additions);
  assert(eq(x.optimum,y.optimum),"changed exact universe");
  assert(cmp(y.greedy,x.greedy)>=0,"regressed objective at full strength");
  assert(eq(y.greedy,y.optimum),"qualified fixture no longer optimal");
  let last=0;
  for(const strength of [0,10,20,35,50,65,80,100]){
   const q=plan(data,{...opts,strength});audit(data,q);assert(q.allocated>=last,"nonmonotonic strength");last=q.allocated;assert(eq(q.additions,b.additions.slice(0,q.allocated)),"strength prefix");
  }
  assert(eq(b,plan({...data,images:[...data.images].reverse()},opts)),"order determinism");
  results.push({kind,seed,old:x.greedy,new:y.greedy,optimum:y.optimum,repair:b.diagnostics.repairAdded});
 }
 const impossible={images:Array.from({length:300},(_,i)=>{const tags=["trigger",i<240?"wolf":"fox",i<36?"feral":"anthro","forest"];return {id:"i"+i,tags,optionalTags:tags.slice(1),eligible:i<240}})};
 const no=plan(impossible,{strength:100});assert(no.allocated===0,"unsafe wolf-only repair");audit(impossible,no);
 const large={images:Array.from({length:15000},(_,i)=>{const tags=["trigger",i<12000?"wolf":"fox",i<600?"feral":"anthro",i%9===0?"blue eyes":"brown eyes",i%13===0?"red fur":"gray fur","forest"];return {id:"i"+String(i).padStart(5,"0"),tags,optionalTags:tags.slice(1),eligible:true}}),conjunctions:[["wolf","feral"]]};
 const t0=Date.now(),lp=old(large,{strength:100}),t1=Date.now(),rp=plan(large,{strength:100}),t2=Date.now();
 assert(lp.allocated<=rp.allocated,"large allocation regressed");assert(rp.tags.every(t=>t.captionAdded<=t.cap&&t.visualProxyAdded<=t.cap),"large caps");
 const summarize=rs=>({cases:rs.length,oldOptimal:rs.filter(x=>eq(x.old,x.optimum)).length,newOptimal:rs.filter(x=>eq(x.new,x.optimum)).length,improved:rs.filter(x=>cmp(x.new,x.old)>0).length,misses:rs.filter(x=>!eq(x.new,x.optimum)).length});
 return {original:summarize(results.filter(x=>x.kind==="original")),random:summarize(results.filter(x=>x.kind==="random")),large:{oldMs:t1-t0,newMs:t2-t1,oldAllocated:lp.allocated,newAllocated:rp.allocated,diagnostics:rp.diagnostics},impossible:{allocated:no.allocated,diagnostics:no.diagnostics},misses:results.filter(x=>!eq(x.new,x.optimum)).slice(0,12)};
}
console.log(JSON.stringify(compareGroups(planTCR,prefixPlanTCR,exactSmall),null,2));
