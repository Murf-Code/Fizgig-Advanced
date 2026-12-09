import { planTCR } from "./planner.mjs";
import { legacyPlanTCR } from "./planner_v1.mjs";
import { captionSchedule } from "./schedule.mjs";
import { suppressionSchedule } from "./suppression.mjs";
function verifyResearch(planTCR,legacyPlanTCR,captionSchedule,suppressionSchedule){
  const assert=(x,m)=>{if(!x)throw Error(m)};
  const make=(n,mode)=>({images:Array.from({length:n},(_,i)=>{
    let tags;
    if(mode==="dominant")tags=["trigger",i<Math.floor(n*.8)?"wolf":"fox",i<Math.floor(n*.12)?"feral":"anthro","forest"];
    else if(mode==="overlap")tags=["trigger",i%5===0?"fox":"wolf",i<Math.floor(n*.1)?"feral":"anthro",i%7===0?"blue eyes":"brown eyes",i%11===0?"red fur":"gray fur",i%17===0?"snow":"forest"];
    else tags=["trigger","wolf","anthro",i%10===0?"blue eyes":"brown eyes",i%13===0?"red fur":"gray fur"];
    return {id:"img"+String(i).padStart(5,"0"),tags,optionalTags:tags.slice(1),eligible:mode!=="dominant"||i<Math.floor(n*.8)};
  }),conjunctions:[["wolf","feral"],["anthro","wolf"]]});
  const comparisons=[];
  for(const mode of ["dominant","overlap","homogeneous"]){
    const data=make(300,mode);
    for(const strength of [10,30,50,100]){
      for(const [method,p] of [["v1",legacyPlanTCR(data,{strength})],...["legacy","cabs","hybrid"].map(scoring=>[scoring,planTCR(data,{strength,scoring})])]){
        const violations=p.tags.filter(t=>t.beforeFraction>=.5&&(t.afterCaptionFraction>t.beforeFraction+1e-12||t.afterVisualProxyFraction>t.beforeFraction+1e-12)).map(t=>t.tag);
        if(method!=="v1"){
          assert(!violations.length,"dominant prevalence guard");
          for(const c of p.conjunctions)if(c.baseline*2>=p.baseline)assert(c.visualProxyAdded*p.baseline<=c.baseline*p.allocated&&c.captionAdded*p.baseline<=c.baseline*p.allocated,"conjunction prevalence guard");
        }
        comparisons.push({mode,strength,method,allocated:p.allocated,covered:p.tags.filter(t=>p.targets.includes(t.tag)&&t.captionAdded>0).length,boost:p.tags.filter(t=>p.targets.includes(t.tag)).reduce((s,t)=>s+t.captionAdded,0),sources:p.sourceCounts.length,violations,guardRemoved:p.diagnostics?.guardRemoved??0});
      }
    }
  }
  assert(comparisons.some(x=>x.method==="v1"&&x.violations.length),"adversarial fixture did not reproduce regression");
  const data=make(300,"overlap"),p=planTCR(data,{strength:100}),schedule=captionSchedule(data,p,{epochs:24,maxVariants:4});
  assert(schedule.pools.every(x=>x.variants.length<=4),"rotation pool cap");
  const opts={tags:["anthro"],strength:30,scope:"prepared-all",epochs:20,maxVariants:4,seed:42};
  const fixed=suppressionSchedule(data,p,opts);
  assert(JSON.stringify(fixed)===JSON.stringify(suppressionSchedule(data,p,opts)),"suppression deterministic");
  assert(JSON.stringify(fixed)===JSON.stringify(suppressionSchedule({...data,images:[...data.images].reverse()},p,opts)),"input order invariance");
  const inspect=s=>{
    for(const e of s.entries){assert(e.variants.length+s.reserveEmpty<=s.maxVariants,"suppression pool cap");for(const v of e.variants)assert(v.tags.length>0&&v.tags.every(t=>e.baseTags.includes(t))&&e.protectedTags.every(t=>v.tags.includes(t)),"invalid suppression caption")}
    for(const ep of s.snapshots)for(const q of ep.quotas){
      const actual=ep.assignment.reduce((n,j,i)=>n+(s.entries[i].baseTags.includes(q.tag)&&!s.entries[i].variants[j].tags.includes(q.tag)?1:0),0);
      assert(actual===q.omitted&&q.omitted<=q.requested&&q.shortfall===q.requested-actual,"quota accounting");
    }
  };
  inspect(fixed);
  assert(fixed.snapshots.every(x=>x.quotas[0].shortfall===0),"single-tag quota unmet");
  assert(new Set(fixed.snapshots.map(x=>JSON.stringify(x.assignment))).size===20,"epoch variation");
  const zero=suppressionSchedule(data,p,{...opts,strength:0,epochs:2,maxVariants:1});inspect(zero);assert(zero.snapshots.every(x=>x.changed===0),"zero suppression");
  const constrained=suppressionSchedule(data,p,{...opts,tags:["anthro","wolf","trigger"],strength:100,epochs:3,maxVariants:1});inspect(constrained);assert(constrained.snapshots.every(x=>x.quotas.every(q=>q.omitted===0)),"one-slot pool");
  const multi=suppressionSchedule(data,p,{...opts,tags:["anthro","wolf","trigger"],strength:40,reserveEmpty:true});inspect(multi);
  assert(multi.snapshots.every(x=>x.quotas.find(q=>q.tag==="trigger").eligible===0),"trigger suppressed");
  const derived=suppressionSchedule(data,p,{tags:["anthro","wolf"],strength:100,epochs:3});inspect(derived);
  assert(derived.entries.filter(e=>e.kind==="original").every(e=>e.variants.length===1),"default scope changed originals");
  const noRepeat=planTCR(data,{strength:0}),independent=suppressionSchedule(data,noRepeat,{...opts,epochs:3});inspect(independent);assert(independent.snapshots.every(x=>x.quotas[0].omitted>0),"suppression not independent");
  const full=suppressionSchedule(data,noRepeat,{...opts,strength:100,epochs:2});inspect(full);assert(full.snapshots.every(x=>x.quotas[0].shortfall===0),"full suppression");
  return {comparisons,rotation:{entries:schedule.entries,maxPool:Math.max(0,...schedule.pools.map(x=>x.variants.length)),epochs:schedule.epochs},suppression:{epochs:fixed.epochs,quota:fixed.snapshots[0].quotas[0],totalOmissions:fixed.snapshots.reduce((n,x)=>n+x.quotas[0].omitted,0),distinctAssignments:new Set(fixed.snapshots.map(x=>JSON.stringify(x.assignment))).size,totalVariants:fixed.entries.reduce((n,x)=>n+x.variants.length,0),naiveEncodings:fixed.entries.length*fixed.epochs,multiTagShortfall:multi.snapshots.reduce((n,x)=>n+x.quotas.reduce((m,q)=>m+q.shortfall,0),0)},checks:"dominant and conjunction relative guards, variant cap, suppression quotas and pool limits, protected/target retention, zero/full, independent suppression, order-independent seeded epochs"};
}
console.log(JSON.stringify(verifyResearch(planTCR,legacyPlanTCR,captionSchedule,suppressionSchedule),null,2));
