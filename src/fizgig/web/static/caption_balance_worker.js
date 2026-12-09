import {planTCR} from "/tcr-planner.js";
import {unifiedSchedule} from "/tcr-unified.js";
import {captionSchedule} from "/tcr-schedule.js";
self.onmessage=({data})=>{
  try{
    const plan=planTCR(data.input,data.options.plan);
    const full=data.options.plan.strength===100?plan:planTCR(data.input,{...data.options.plan,strength:100});
    const axisMax=full.tags.reduce((m,t)=>Math.max(m,t.baseline+t.visualProxyAdded),Math.max(1,2*plan.maximumBudget));
    const schedule=unifiedSchedule(data.input,plan,data.live?{...data.options.suppression,epochs:1}:data.options.suppression);
    const legacy=data.live?null:captionSchedule(data.input,plan,{epochs:schedule.epochs,seed:schedule.seed});
    self.postMessage({plan,schedule,legacy,axisMax});
  }catch(e){self.postMessage({error:e.message})}
};
