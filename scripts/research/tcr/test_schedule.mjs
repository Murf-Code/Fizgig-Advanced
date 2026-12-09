import { planTCR } from "./planner.mjs";
import { captionSchedule } from "./schedule.mjs";
function testSchedule(planTCR,captionSchedule){
  const assert=(x,m)=>{if(!x)throw Error(m)};
  const data={images:Array.from({length:300},(_,i)=>{const tags=["trigger",i<240?"wolf":"fox",i<18?"feral":"anthro",i%8===0?"blue eyes":"brown eyes",i%11===0?"red fur":"gray fur","forest"];return {id:"img"+String(i).padStart(4,"0")+".png",tags,optionalTags:tags.slice(1),eligible:true}}),conjunctions:[["wolf","feral"],["feral","blue eyes"]]};
  const p=planTCR(data,{strength:100}),s=captionSchedule(data,p,{epochs:12,seed:42});
  assert(p.allocated>0,"empty fixture");
  assert(JSON.stringify(s)===JSON.stringify(captionSchedule(data,p,{epochs:12,seed:42})),"determinism");
  const rows=new Map(data.images.map(x=>[x.id,x]));
  let changes=0;
  for(const e of s.snapshots){
    assert(e.entries.length===p.allocated,"changed image count");
    changes+=e.changed;
    const counts=new Map();
    e.entries.forEach((v,i)=>{
      assert(v.source===p.additions[i].source&&v.target===p.additions[i].target,"source or target changed");
      const row=rows.get(v.source);
      assert(v.tags.includes(v.target)&&v.tags.includes("trigger"),"required target lost");
      assert(v.tags.every(t=>row.tags.includes(t))&&v.tags.length<row.tags.length,"invented/full caption");
      assert(p.additions[i].tags.filter(t=>p.targets.includes(t)).every(t=>v.tags.includes(t)),"co-target lost");
      for(const t of v.tags)counts.set(t,(counts.get(t)??0)+1);
    });
    for(const t of p.tags)assert((counts.get(t.tag)??0)<=t.cap,"tag ceiling");
    for(const c of p.conjunctions)assert(e.entries.filter(v=>c.tags.every(t=>v.tags.includes(t))).length<=c.cap,"conjunction ceiling");
    assert(JSON.stringify([...counts].sort(([a],[b])=>a<b?-1:a>b?1:0))===JSON.stringify(e.captionAdded),"count conservation");
  }
  assert(changes>0,"no caption variation");
  const zero=captionSchedule(data,planTCR(data,{strength:0}),{epochs:2});
  assert(zero.entries===0&&zero.snapshots.every(x=>x.entries.length===0),"zero equivalence");
  let failed=false;try{planTCR({images:[{id:"a",group:"same",tags:["a"]},{id:"b",group:"same",split:"holdout"}]})}catch{failed=true}
  assert(failed,"cross-split group accepted");
  return {entries:p.allocated,epochs:s.epochs,changedByEpoch:s.snapshots.map(x=>x.changed),totalChanges:changes,checks:"fixed source/target/required and co-target tags, exact counts, ceilings, deterministic replay, zero strength, holdout-family rejection"};
}
console.log(JSON.stringify(testSchedule(planTCR,captionSchedule),null,2));
