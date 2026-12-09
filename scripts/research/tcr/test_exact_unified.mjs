import { planTCR } from "./planner.mjs";
import { exactSmall } from "./exact.mjs";
import { unifiedSchedule } from "./unified.mjs";
function testExactUnified(planTCR,exactSmall,unifiedSchedule){
 const assert=(v,m)=>{if(!v)throw Error(m)};
 const samples=[];
 for(let seed=0;seed<12;seed++){
  const images=Array.from({length:30},(_,i)=>{const tags=["trigger",i%2?"wolf":"fox",i<6?"feral":"anthro",((i+seed)%7<3)?"blue":"brown",((i*3+seed)%11<4)?"red":"gray"];return {id:"img"+i,tags,optionalTags:tags.slice(1),eligible:i<8}});
  const data={images,conjunctions:[["wolf","feral"]]};
  const p=planTCR(data,{strength:100,maxExtraPercent:20,exactAudit:true});
  const result=exactSmall(p.exactModel,p.additions);
  samples.push({seed,candidates:p.candidateCount,...result});
 }
 // Construct a counterexample to a greedy prefix with a valid nonprefix plan:
 // budget 2, baseline dominant wolf at 50%; two wolf candidates and one non-wolf.
 const m={baseline:10,budget:2,perSource:1,relativeGuard:true,targets:["rare"],tagCaps:[{tag:"rare",cap:2,baseline:2},{tag:"wolf",cap:2,baseline:5}],conjunctions:[],candidates:[0,1,2].map(i=>({source:String(i),group:String(i),target:"rare",tags:["rare"],visualProxyTags:i<2?["wolf","rare"]:["rare"],explicitPairs:[],visualPairs:[]}))};
 const counter=exactSmall(m,[]);assert(counter.optimum[1]===2&&counter.optimum[3]===2,"exact reference misses complementary candidates");
 const images=Array.from({length:300},(_,i)=>{const tags=["trigger",i%5===0?"fox":"wolf",i<30?"feral":"anthro",i%7===0?"blue eyes":"brown eyes",i%11===0?"red fur":"gray fur",i%17===0?"snow":"forest"];return {id:"img"+i,tags,optionalTags:tags.slice(1),eligible:true}});
 const data={images,conjunctions:[["wolf","feral"],["anthro","wolf"]]},p=planTCR(data,{strength:100});
 const opts={tags:["anthro","wolf"],strength:30,scope:"prepared-all",epochs:20,maxVariants:4,reserveEmpty:true,seed:42};
 const s=unifiedSchedule(data,p,opts);
 assert(JSON.stringify(s)===JSON.stringify(unifiedSchedule(data,p,opts)),"non deterministic");
 let rotated=0;
 for(const e of s.entries){assert(e.variants.length+s.reserveEmpty<=s.maxVariants,"pool cap");for(const v of e.variants){assert(v.tags.every(t=>e.sourceTags.includes(t))&&e.protectedTags.every(t=>v.tags.includes(t)),"invalid caption");if(e.kind==="derived"&&v.tags.some(t=>!e.baseTags.includes(t)))rotated++}}
 for(const ep of s.snapshots){
  const tags=new Map(),pairs=new Map();
  for(const [i,j] of ep.assignment.entries()){const e=s.entries[i],v=e.variants[j];if(e.kind!=="derived")continue;for(const t of v.tags)tags.set(t,(tags.get(t)??0)+1);for(const c of p.conjunctions)if(c.tags.every(t=>v.tags.includes(t)))pairs.set(c.key,(pairs.get(c.key)??0)+1)}
  for(const t of p.tags)assert((tags.get(t.tag)??0)<=t.cap,"tag cap");
  for(const c of p.conjunctions)assert((pairs.get(c.key)??0)<=c.cap,"pair cap");
  for(const q of ep.quotas){const actual=ep.assignment.reduce((n,j,i)=>n+Number(s.entries[i].baseTags.includes(q.tag)&&!s.entries[i].variants[j].tags.includes(q.tag)),0);assert(actual===q.omitted&&q.omitted<=q.requested,"quota")}
 }
 assert(rotated>0,"no unified rotation");
 return {exact:{cases:samples.length,optimal:samples.filter(x=>JSON.stringify(x.greedy)===JSON.stringify(x.optimum)).length,visited:samples.reduce((n,x)=>n+x.visited,0),nonoptimal:samples.filter(x=>JSON.stringify(x.greedy)!==JSON.stringify(x.optimum)),counter},unified:{entries:s.entries.length,derived:p.allocated,epochs:s.epochs,rotatedVariants:rotated,totalSlots:s.entries.reduce((n,e)=>n+e.variants.length,0),shortfall:s.snapshots.reduce((n,e)=>n+e.quotas.reduce((a,q)=>a+q.shortfall,0),0),distinctAssignments:new Set(s.snapshots.map(x=>JSON.stringify(x.assignment))).size}};
}
console.log(JSON.stringify(testExactUnified(planTCR,exactSmall,unifiedSchedule),null,2));
